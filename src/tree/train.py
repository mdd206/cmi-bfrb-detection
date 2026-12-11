"""Train and evaluate tree-based models on IMU with optional ToF and thermal features.

Follows the team's evaluation protocol in docs/task_models.md:
- 5-fold StratifiedGroupKFold on split == "train" (folds/folds.csv)
- Metric: src/metric.py (competition_score)
- Saves _oof.csv (sequence_id, fold, gesture, pred), _oof_probs.npy (and _test_probs.npy if --holdout)
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 8))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "src"))

from metric import competition_score

log = logging.getLogger("tree")

ROT_RAW_KEYS = ("rot_w", "rot_x", "rot_y", "rot_z")
ROT_EULER_KEYS = ("rot_roll", "rot_pitch", "rot_yaw", "rot_ang_vel")
ANGVEL_KEYS = ("angvel_x", "angvel_y", "angvel_z", "angvel_mag")
JERK_ACC_KEYS = ("acc_jerk", "acc_mag", "acc_dyn_mag", "acc_mag_roll")


def _has_channel(col, keys):
    """Return True if column name corresponds to any exact channel in keys."""
    for k in keys:
        if col == k or col.endswith(f"_{k}") or f"_{k}_" in col:
            return True
    return False


def select_features(all_cols, feature_set):
    """Select feature subset for controlled ablation experiments."""
    cols = [c for c in all_cols if c != "sequence_id"]

    if feature_set == "all":
        return cols
    if feature_set == "no_rot":
        return [c for c in cols if not _has_channel(c, ROT_RAW_KEYS)]
    if feature_set == "no_rot_euler":
        drop = ROT_RAW_KEYS + ROT_EULER_KEYS
        return [c for c in cols if not _has_channel(c, drop)]
    if feature_set == "no_rot_euler_yaw_only":
        drop = ROT_RAW_KEYS + ("rot_yaw",)
        return [c for c in cols if not _has_channel(c, drop)]
    if feature_set == "full_only":
        drop = ROT_RAW_KEYS + ROT_EULER_KEYS
        return [
            c for c in cols
            if (c in ("seq_len", "rot_missing") or c.startswith("full_"))
            and not _has_channel(c, drop)
        ]
    if feature_set == "no_angvel":
        drop = ROT_RAW_KEYS + ROT_EULER_KEYS + ANGVEL_KEYS
        return [c for c in cols if not _has_channel(c, drop)]
    if feature_set == "no_jerk_acc":
        drop = ROT_RAW_KEYS + ROT_EULER_KEYS + JERK_ACC_KEYS
        return [c for c in cols if not _has_channel(c, drop)]
    if feature_set == "no_spectral":
        drop = ROT_RAW_KEYS + ROT_EULER_KEYS
        return [
            c for c in cols
            if not _has_channel(c, drop) and "_fft_" not in c and "_zcr_" not in c
        ]
    if feature_set == "no_corr":
        drop = ROT_RAW_KEYS + ROT_EULER_KEYS
        return [
            c for c in cols
            if not _has_channel(c, drop) and "_corr_" not in c and "_eratio_" not in c
        ]
    if feature_set == "cnn_like_11":
        # Same 11 core signals as CNN1D (lin_acc, grav, angvel, rot_missing) + seq_len
        keep = (
            "seq_len", "rot_missing",
            "lin_acc_x", "lin_acc_y", "lin_acc_z", "lin_acc_mag",
            "grav_x", "grav_y", "grav_z",
            "angvel_x", "angvel_y", "angvel_z", "angvel_mag",
        )
        return [c for c in cols if _has_channel(c, keep)]
    raise ValueError(f"Unknown feature_set: {feature_set}")


def make_model(cfg):
    """Instantiate RandomForestClassifier or HistGradientBoostingClassifier from cfg."""
    cw = None if cfg["class_weight"] == "none" else cfg["class_weight"]
    if cfg["model"] == "rf":
        max_feat = cfg["max_features"]
        if max_feat not in ("sqrt", "log2"):
            max_feat = float(max_feat)
        return RandomForestClassifier(
            n_estimators=cfg["n_estimators"],
            max_depth=cfg["max_depth"],
            min_samples_leaf=cfg["min_samples_leaf"],
            max_features=max_feat,
            class_weight=cw,
            random_state=cfg["seed"],
            n_jobs=-1,
        )
    if cfg["model"] == "gb":
        return HistGradientBoostingClassifier(
            max_iter=cfg["max_iter"],
            learning_rate=cfg["lr"],
            max_leaf_nodes=cfg["max_leaf_nodes"],
            max_depth=cfg["max_depth"],
            min_samples_leaf=cfg["min_samples_leaf"],
            l2_regularization=cfg["l2"],
            max_bins=cfg.get("max_bins", 255),
            max_features=float(cfg["max_features"]),
            class_weight=cw,
            early_stopping=cfg["early_stopping"],
            n_iter_no_change=20,
            validation_fraction=0.1,
            random_state=cfg["seed"],
        )
    raise ValueError(f"Unknown model: {cfg['model']}")


def run_cv(table, folds, feature_cols, cfg):
    dev = folds[folds["split"] == "train"].reset_index(drop=True)
    test = folds[folds["split"] == "test"].reset_index(drop=True)
    gestures = sorted(dev["gesture"].unique())
    g2i = {g: i for i, g in enumerate(gestures)}

    idx_table = table.set_index("sequence_id")
    X_dev = idx_table.loc[dev["sequence_id"], feature_cols].to_numpy(dtype=np.float32)
    y_dev = dev["gesture"].map(g2i).to_numpy()
    fold_ids = dev["fold"].to_numpy()

    X_test = idx_table.loc[test["sequence_id"], feature_cols].to_numpy(dtype=np.float32)
    test_probs = np.zeros((len(test), len(gestures)), dtype=np.float64)
    oof_probs = np.zeros((len(dev), len(gestures)), dtype=np.float64)

    rows = []
    for k in sorted(np.unique(fold_ids)):
        start = time.time()
        tr, va = fold_ids != k, fold_ids == k
        model = make_model(cfg)
        model.fit(X_dev[tr], y_dev[tr])

        tr_pred = model.predict(X_dev[tr])
        tr_score, _, _ = competition_score(
            [gestures[i] for i in y_dev[tr]], [gestures[i] for i in tr_pred]
        )

        va_probs = model.predict_proba(X_dev[va])
        oof_probs[va] = va_probs
        va_pred = va_probs.argmax(axis=1)
        va_score, va_bin, va_mac = competition_score(
            [gestures[i] for i in y_dev[va]], [gestures[i] for i in va_pred]
        )

        if cfg["holdout"]:
            test_probs += model.predict_proba(X_test) / 5.0

        elapsed = time.time() - start
        rows.append(
            {
                "fold": k,
                "train_score": tr_score,
                "val_score": va_score,
                "val_binary_f1": va_bin,
                "val_macro_f1": va_mac,
                "seconds": round(elapsed, 1),
            }
        )
        log.info(
            f"Fold {k} | train {tr_score:.4f} | val {va_score:.4f} "
            f"(binary {va_bin:.4f}, macro {va_mac:.4f}) | {elapsed:.1f}s"
        )

    summary = pd.DataFrame(rows)
    oof_pred = oof_probs.argmax(axis=1)
    oof_score, oof_bin, oof_mac = competition_score(
        [gestures[i] for i in y_dev], [gestures[i] for i in oof_pred]
    )
    log.info(
        f"CV val score: {summary['val_score'].mean():.4f} +/- {summary['val_score'].std():.4f} "
        f"| train: {summary['train_score'].mean():.4f}"
    )
    log.info(f"OOF: score {oof_score:.4f} (binary {oof_bin:.4f}, macro {oof_mac:.4f})")

    if cfg["holdout"]:
        test_pred = test_probs.argmax(axis=1)
        t_score, t_bin, t_mac = competition_score(
            test["gesture"], [gestures[i] for i in test_pred]
        )
        log.info(f"Holdout: score {t_score:.4f} (binary {t_bin:.4f}, macro {t_mac:.4f})")

    oof_df = pd.DataFrame(
        {
            "sequence_id": dev["sequence_id"],
            "fold": fold_ids,
            "gesture": dev["gesture"],
            "pred": [gestures[i] for i in oof_pred],
        }
    )
    return summary, oof_df, oof_probs, test_probs


def main():
    parser = argparse.ArgumentParser(description="Train RF / HistGradientBoosting on sensor features")
    parser.add_argument("--model", choices=["rf", "gb"], required=True)
    parser.add_argument("--feature-set", default="no_rot_euler", help="Select the IMU feature subset")
    parser.add_argument(
        "--with-tof", action="store_true", help="Add ToF and thermal features from tof_tabular.parquet"
    )
    parser.add_argument("--n-estimators", type=int, default=400, help="RF trees")
    parser.add_argument("--max-iter", type=int, default=300, help="GB boosting iterations")
    parser.add_argument("--lr", type=float, default=0.05, help="GB learning rate")
    parser.add_argument("--max-leaf-nodes", type=int, default=31, help="GB max leaves")
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--min-samples-leaf", type=int, default=20)
    parser.add_argument("--l2", type=float, default=1.0, help="GB L2 regularization")
    parser.add_argument("--max-bins", type=int, default=255, help="GB histogram bins")
    parser.add_argument("--max-features", default="0.5")
    parser.add_argument("--class-weight", default="none", choices=["none", "balanced"])
    parser.add_argument("--early-stopping", action="store_true")
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name", default=None)
    cfg = vars(parser.parse_args())
    if cfg["name"] is None:
        suffix = "_tof_thm" if cfg["with_tof"] else ""
        cfg["name"] = f"{cfg['model']}_{cfg['feature_set']}{suffix}"

    processed = ROOT / "data" / "processed"
    table = pd.read_parquet(processed / "imu_tabular.parquet")
    feature_cols = select_features(table.columns.tolist(), cfg["feature_set"])
    if cfg["with_tof"]:
        tof = pd.read_parquet(processed / "tof_tabular.parquet")
        if set(table["sequence_id"]) != set(tof["sequence_id"]):
            raise ValueError("The IMU and ToF/thermal tables must contain the same sequence_id values")
        table = table.join(tof.set_index("sequence_id"), on="sequence_id", validate="one_to_one")
        feature_cols.extend(tof.columns.drop("sequence_id"))

    out_dir = ROOT / "outputs" / "tree"
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = out_dir / f"{cfg['name']}_{time.strftime('%Y%m%d_%H%M%S')}"

    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(f"{prefix}.log", encoding="utf-8")],
    )

    folds = pd.read_csv(ROOT / "folds" / "folds.csv")
    log.info(f"{cfg} | n_features={len(feature_cols)}")

    summary, oof_df, oof_probs, test_probs = run_cv(table, folds, feature_cols, cfg)

    cfg_cols = {k: str(v) for k, v in cfg.items()}
    summary.assign(**cfg_cols).to_csv(f"{prefix}_summary.csv", index=False)
    oof_df.to_csv(f"{prefix}_oof.csv", index=False)
    np.save(f"{prefix}_oof_probs.npy", oof_probs)
    if cfg["holdout"]:
        np.save(f"{prefix}_test_probs.npy", test_probs)
    log.info(f"Saved {prefix}.log, _summary.csv, _oof.csv, _oof_probs.npy")


if __name__ == "__main__":
    main()
