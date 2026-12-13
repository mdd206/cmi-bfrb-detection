"""Evaluate sensor routing from two tree OOF runs, without touching holdout predictions."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from metric import competition_score
from tree.routing import missing_all, route_probabilities
from tree.train import validate_folds


def load_run(prefix, dev, classes, with_tof):
    summary = pd.read_csv(f"{prefix}_summary.csv")
    # IMU-only runs created before --with-tof have no sensor flag.
    if ("with_tof" not in summary and with_tof) or (
        "with_tof" in summary and not summary["with_tof"].eq(with_tof).all()
    ):
        raise ValueError(f"Unexpected sensor configuration for {prefix}")
    oof = pd.read_csv(f"{prefix}_oof.csv").set_index("sequence_id", verify_integrity=True)
    if set(oof.index) != set(dev.index):
        raise ValueError(f"Development sequence mismatch for {prefix}")
    if not oof.loc[dev.index, ["fold", "gesture"]].equals(dev[["fold", "gesture"]]):
        raise ValueError(f"Fold or gesture mismatch for {prefix}")
    order = oof.index.get_indexer(dev.index)

    def read_probs(kind):
        probs = np.load(f"{prefix}_{kind}_probs.npy")
        if (probs.shape != (len(dev), len(classes)) or not np.allclose(probs.sum(axis=1), 1)
                or (probs < 0).any()):
            raise ValueError(f"Invalid probabilities for {prefix}")
        return probs[order]

    probs = read_probs("oof")
    if not np.array_equal(classes[probs.argmax(axis=1)], oof.loc[dev.index, "pred"]):
        raise ValueError(f"Unexpected probability order for {prefix}")
    masked = read_probs("masked") if with_tof and Path(f"{prefix}_masked_probs.npy").exists() else None
    return summary.iloc[0], probs, masked


def evaluate(dev, tof, imu_run, full_run, out_dir):
    classes = np.array(sorted(dev["gesture"].unique()))
    imu_cfg, imu, _ = load_run(imu_run, dev, classes, False)
    full_cfg, full, masked = load_run(full_run, dev, classes, True)
    keys = ["model", "feature_set", "seed", "max_features", "max_depth",
            "min_samples_leaf", "class_weight"]
    if imu_cfg.model == "rf":
        keys.append("n_estimators")
    else:
        keys.extend(["max_iter", "lr", "max_leaf_nodes", "max_bins", "l2", "early_stopping"])
    if "sklearn_version" in imu_cfg and "sklearn_version" in full_cfg:
        keys.append("sklearn_version")
    for key in keys:
        if pd.isna(imu_cfg[key]) and pd.isna(full_cfg[key]):
            continue
        if imu_cfg[key] != full_cfg[key]:
            raise ValueError(f"Mismatched {key} between runs")
    tof = tof.loc[dev.index]
    missing = missing_all(tof)
    routed = route_probabilities(tof, imu, full)
    predictions = {"imu": imu, "full": full, "routed": routed}
    if masked is not None:
        predictions["full_masked"] = masked
        # Compare only sequences with real auxiliary data before masking.
        subjects = []
        for subject, pos in dev.groupby("subject").indices.items():
            pos = pos[~missing[pos]]
            if not len(pos):
                continue
            y = dev["gesture"].to_numpy()[pos]
            score_imu = competition_score(y, classes[imu[pos].argmax(axis=1)])[0]
            score_masked = competition_score(y, classes[masked[pos].argmax(axis=1)])[0]
            subjects.append(dict(subject=subject, sequences=len(pos), imu=score_imu,
                                 full_masked=score_masked, gain=score_imu - score_masked))

    rows = []
    for name, probs in predictions.items():
        pred = classes[probs.argmax(axis=1)]
        for group, idx in [("all", np.ones(len(dev), dtype=bool)), ("missing", missing),
                           ("available", ~missing)]:
            if not idx.any():
                continue
            score, binary, macro = competition_score(dev.loc[idx, "gesture"], pred[idx])
            rows.append(dict(model=name, group=group, sequences=int(idx.sum()),
                             subjects=dev.loc[idx, "subject"].nunique(),
                             score=score, binary_f1=binary, macro_f1=macro))

    oof = dev[["fold", "gesture"]].copy()
    oof["pred"] = classes[routed.argmax(axis=1)]
    folds = []
    for k, group in oof.groupby("fold"):
        score, binary, macro = competition_score(group["gesture"], group["pred"])
        folds.append(dict(fold=k, val_score=score, val_binary_f1=binary, val_macro_f1=macro,
                          n_imu=int(missing[dev["fold"].to_numpy() == k].sum())))
    summary = pd.DataFrame(folds)
    metrics = pd.DataFrame(rows)
    prefix = out_dir / f"{imu_cfg.model}_routed_s{imu_cfg.seed}_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(exist_ok=True, parents=True)
    summary.assign(imu_run=imu_run.name, full_run=full_run.name).to_csv(f"{prefix}_summary.csv", index=False)
    metrics.to_csv(f"{prefix}_metrics.csv", index=False)
    if masked is not None and subjects:
        by_subject = pd.DataFrame(subjects)
        by_subject.to_csv(f"{prefix}_masked_subjects.csv", index=False)
        print(f"IMU wins after masking: {(by_subject.gain > 0).sum()}/{len(by_subject)} subjects")
    oof.to_csv(f"{prefix}_oof.csv")
    np.save(f"{prefix}_oof_probs.npy", routed)
    print(metrics.to_string(index=False))
    print(f"Routed CV {summary.val_score.mean():.4f} +/- {summary.val_score.std():.4f} | {prefix}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("imu_run", type=Path, help="IMU run prefix without _oof.csv")
    parser.add_argument("full_run", type=Path, help="ToF/THM run prefix without _oof.csv")
    args = parser.parse_args()
    folds = pd.read_csv(ROOT / "folds/folds.csv")
    validate_folds(folds)
    dev = folds[folds["split"] == "train"].set_index("sequence_id")
    tof = pd.read_parquet(ROOT / "data/processed/tof_tabular.parquet").set_index(
        "sequence_id", verify_integrity=True
    )
    evaluate(dev, tof, args.imu_run, args.full_run, ROOT / "outputs/tree")


if __name__ == "__main__":
    main()
