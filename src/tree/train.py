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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 8))

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from metric import competition_score
from tree.build_features import CORR_PAIRS
from tree.routing import missing_template

log = logging.getLogger("tree")

ROT_RAW_KEYS = ("rot_w", "rot_x", "rot_y", "rot_z")
ROT_EULER_KEYS = ("rot_roll", "rot_pitch", "rot_yaw", "rot_ang_vel")
ANGVEL_KEYS = ("angvel_x", "angvel_y", "angvel_z", "angvel_mag")
JERK_ACC_KEYS = ("acc_jerk", "acc_mag", "acc_dyn_mag", "acc_mag_roll_mean_5", "acc_mag_roll_std_5")
CORR_CHANNELS = {f"tail32_corr_{a}_{b}": (a, b) for a, b in CORR_PAIRS}


def _has_channel(col, keys):
    """Return True if column name corresponds to any exact channel in keys."""
    if col in CORR_CHANNELS:
        return any(channel in keys for channel in CORR_CHANNELS[col])
    # Remove the statistic prefix first. Matching suffixes would confuse
    # acc_mag with lin_acc_mag and remove 24 unrelated features.
    if col.startswith("delta_tail_head_"):
        channel = col.removeprefix("delta_tail_head_")
    elif col.startswith("tail32_fft_"):
        channel = col.split("_", 3)[-1]
    elif col.startswith(("full_", "tail32_", "tail16_")):
        channel = col.split("_", 2)[-1]
    else:
        channel = col
    return channel in keys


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
        # CNN1D core signals plus lin_acc_mag and sequence length.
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
            n_jobs=1 if cfg.get("fold_jobs", 1) > 1 else -1,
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


def validate_folds(folds):
    if folds["sequence_id"].duplicated().any() or folds[["sequence_id", "subject", "fold"]].isna().any().any():
        raise ValueError("Expected unique sequence IDs and complete subject/fold assignments")
    if not folds["split"].isin(["train", "test"]).all():
        raise ValueError("Unknown split")
    if (folds.groupby("subject")[["split", "fold"]].nunique() > 1).any().any():
        raise ValueError("A subject occurs in more than one split or fold")
    dev = folds.loc[folds["split"] == "train"]
    if dev["fold"].nunique() < 2 or (dev["fold"] < 0).any() or dev["gesture"].isna().any():
        raise ValueError("Expected labelled development rows with at least two folds")


def run_cv(table, folds, feature_cols, cfg, *, output_prefix=None):
    validate_folds(folds)
    dev = folds[folds["split"] == "train"].reset_index(drop=True)
    test = folds[folds["split"] == "test"].reset_index(drop=True)
    gestures = sorted(dev["gesture"].unique())
    g2i = {g: i for i, g in enumerate(gestures)}

    idx_table = table.set_index("sequence_id", verify_integrity=True)
    X_dev = idx_table.loc[dev["sequence_id"], feature_cols].to_numpy(dtype=np.float32)
    y_dev = dev["gesture"].map(g2i).to_numpy()
    fold_ids = dev["fold"].to_numpy()

    if cfg["holdout"]:
        X_test = idx_table.loc[test["sequence_id"], feature_cols].to_numpy(dtype=np.float32)
    test_probs = np.zeros((len(test), len(gestures)), dtype=np.float64)
    oof_probs = np.full((len(dev), len(gestures)), np.nan)
    simulate = cfg.get("simulate_missing", False)
    save_models = cfg.get("save_models", False)
    if (simulate or save_models) and output_prefix is None:
        raise ValueError("Output prefix required for simulated predictions or saved models")
    if simulate:
        template = missing_template()
        aux_idx = pd.Index(feature_cols).get_indexer(template.index)
        if (aux_idx < 0).any():
            raise ValueError("Missing ToF/thermal columns for simulation")
        masked_probs = np.full_like(oof_probs, np.nan)

    rows = []
    unique_folds = np.unique(fold_ids)

    def fit_fold(k):
        start = time.time()
        tr, va = fold_ids != k, fold_ids == k
        if np.unique(y_dev[tr]).size != len(gestures):
            raise ValueError(f"Training subset of fold {k} is missing a class")
        model = make_model(cfg)
        model.fit(X_dev[tr], y_dev[tr])
        if save_models:
            import joblib
            joblib.dump(dict(model=model, features=feature_cols, gestures=gestures,
                             fold=int(k), sklearn=sklearn.__version__),
                        f"{output_prefix}_fold{k}.joblib", compress=3)

        tr_pred = model.predict(X_dev[tr])
        tr_score, _, _ = competition_score(
            [gestures[i] for i in y_dev[tr]], [gestures[i] for i in tr_pred]
        )

        va_probs = model.predict_proba(X_dev[va])
        if simulate:
            # Boolean indexing creates a copy. Never change the training or original validation data.
            masked = X_dev[va]
            masked[:, aux_idx] = template.to_numpy(dtype=np.float32)
            masked_probs[va] = model.predict_proba(masked)
        va_pred = va_probs.argmax(axis=1)
        va_score, va_bin, va_mac = competition_score(
            [gestures[i] for i in y_dev[va]], [gestures[i] for i in va_pred]
        )

        holdout_probs = model.predict_proba(X_test) if cfg["holdout"] else None

        elapsed = time.time() - start
        row = {
            "fold": k,
            "train_score": tr_score,
            "val_score": va_score,
            "val_binary_f1": va_bin,
            "val_macro_f1": va_mac,
            "seconds": round(elapsed, 1),
        }
        log.info(
            f"Fold {k} | train {tr_score:.4f} | val {va_score:.4f} "
            f"(binary {va_bin:.4f}, macro {va_mac:.4f}) | {elapsed:.1f}s"
        )
        return row, va, va_probs, holdout_probs

    jobs = min(len(unique_folds), cfg.get("fold_jobs", 1))
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for row, va, va_probs, holdout_probs in pool.map(fit_fold, unique_folds):
            rows.append(row)
            oof_probs[va] = va_probs
            if holdout_probs is not None:
                test_probs += holdout_probs / len(unique_folds)

    if not np.isfinite(oof_probs).all() or not np.allclose(oof_probs.sum(axis=1), 1.0):
        raise ValueError("Missing or invalid OOF probabilities")
    if simulate:
        if not np.allclose(masked_probs.sum(axis=1), 1.0):
            raise ValueError("Invalid masked OOF probabilities")
        np.save(f"{output_prefix}_masked_probs.npy", masked_probs)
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
    parser.add_argument("--simulate-missing", action="store_true",
                        help="Also predict validation rows with all ToF/THM sensors masked")
    parser.add_argument("--save-models", action="store_true", help="Save each fold model and its schema")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fold-jobs", type=int, default=1,
                        help="Parallel folds. Set OMP_NUM_THREADS=1 for parallel GB fits.")
    parser.add_argument("--name", default=None)
    cfg = vars(parser.parse_args())
    if cfg["simulate_missing"] and not cfg["with_tof"]:
        parser.error("--simulate-missing requires --with-tof")
    if cfg["fold_jobs"] < 1:
        parser.error("--fold-jobs must be positive")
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

    summary, oof_df, oof_probs, test_probs = run_cv(
        table, folds, feature_cols, cfg, output_prefix=prefix
    )

    cfg_cols = {k: str(v) for k, v in cfg.items()}
    summary.assign(**cfg_cols, sklearn_version=sklearn.__version__).to_csv(f"{prefix}_summary.csv", index=False)
    oof_df.to_csv(f"{prefix}_oof.csv", index=False)
    np.save(f"{prefix}_oof_probs.npy", oof_probs)
    if cfg["holdout"]:
        np.save(f"{prefix}_test_probs.npy", test_probs)
    log.info(f"Saved {prefix}.log, _summary.csv, _oof.csv, _oof_probs.npy")


if __name__ == "__main__":
    main()
