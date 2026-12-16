"""Train and evaluate Logistic Regression on the IMU table, optionally with ToF/thermal features.

Same protocol as src/tree/train.py:
- 5-fold CV on split == "train" (folds/folds.csv), metric from src/metric.py
- Saves _oof.csv (sequence_id, fold, gesture, pred), _oof_probs.npy (and _test_probs.npy if --holdout)
  in outputs/logistic/
- --save-models also saves each fold model as _fold<k>.joblib (same format as src/tree/train.py)
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, RobustScaler, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "src"))

from metric import competition_score
from tree.train import select_features  # same feature sets as the tree models

log = logging.getLogger("logistic")


def make_model(cfg):
    """Build preprocessing + L2 LogisticRegression pipeline (fit inside each training fold)."""
    cw = None if cfg["class_weight"] == "none" else cfg["class_weight"]
    clf = LogisticRegression(
        C=cfg["C"],
        class_weight=cw,
        max_iter=cfg["max_iter"],
        random_state=cfg["seed"],
    )
    prep = cfg["preprocess"]
    if prep == "none":
        return clf
    if prep == "standard":
        return make_pipeline(StandardScaler(), clf)
    if prep == "robust":
        return make_pipeline(RobustScaler(), clf)
    if prep == "quantile":
        return make_pipeline(
            QuantileTransformer(output_distribution="normal", random_state=cfg["seed"]),
            StandardScaler(),
            clf,
        )
    raise ValueError(f"Unknown preprocess: {prep}")


def run_cv(table, folds, feature_cols, cfg, output_prefix=None):
    dev = folds[folds["split"] == "train"].reset_index(drop=True)
    test = folds[folds["split"] == "test"].reset_index(drop=True)
    gestures = sorted(dev["gesture"].unique())

    table = table.set_index("sequence_id")
    X = table.loc[dev["sequence_id"], feature_cols].to_numpy(dtype=np.float64)
    y = dev["gesture"].to_numpy()
    fold_ids = dev["fold"].to_numpy()
    oof_probs = np.zeros((len(dev), len(gestures)))
    X_test = table.loc[test["sequence_id"], feature_cols].to_numpy(dtype=np.float64)
    test_probs = np.zeros((len(test), len(gestures)))

    rows = []
    for k in sorted(np.unique(fold_ids)):
        start = time.time()
        tr, va = fold_ids != k, fold_ids == k
        model = make_model(cfg)
        model.fit(X[tr], y[tr])
        if cfg["save_models"]:
            joblib.dump(dict(model=model, features=list(feature_cols), gestures=gestures,
                             fold=int(k), sklearn=sklearn.__version__),
                        f"{output_prefix}_fold{k}.joblib", compress=3)

        tr_score, _, _ = competition_score(y[tr], model.predict(X[tr]))
        # classes_ is sorted, so the columns match the order of gestures
        oof_probs[va] = model.predict_proba(X[va])
        va_pred = np.array(gestures)[oof_probs[va].argmax(axis=1)]
        va_score, va_bin, va_mac = competition_score(y[va], va_pred)
        if cfg["holdout"]:
            # average the 5 fold models on the untouched test subjects
            test_probs += model.predict_proba(X_test) / 5

        elapsed = time.time() - start
        rows.append({"fold": k, "train_score": tr_score, "val_score": va_score,
                     "val_binary_f1": va_bin, "val_macro_f1": va_mac, "seconds": round(elapsed, 1)})
        log.info(f"Fold {k} | train {tr_score:.4f} | val {va_score:.4f} "
                 f"(binary {va_bin:.4f}, macro {va_mac:.4f}) | {elapsed:.1f}s")

    summary = pd.DataFrame(rows)
    oof_pred = np.array(gestures)[oof_probs.argmax(axis=1)]
    oof_score, oof_bin, oof_mac = competition_score(y, oof_pred)
    log.info(f"CV val score: {summary['val_score'].mean():.4f} +/- {summary['val_score'].std():.4f} "
             f"| train: {summary['train_score'].mean():.4f}")
    log.info(f"OOF: score {oof_score:.4f} (binary {oof_bin:.4f}, macro {oof_mac:.4f})")

    if cfg["holdout"]:
        test_pred = np.array(gestures)[test_probs.argmax(axis=1)]
        t_score, t_bin, t_mac = competition_score(test["gesture"], test_pred)
        log.info(f"Holdout: score {t_score:.4f} (binary {t_bin:.4f}, macro {t_mac:.4f})")

    oof_df = pd.DataFrame({"sequence_id": dev["sequence_id"], "fold": fold_ids,
                           "gesture": y, "pred": oof_pred})
    return summary, oof_df, oof_probs, test_probs


def main():
    parser = argparse.ArgumentParser(description="Train Logistic Regression on IMU tabular features")
    parser.add_argument("--feature-set", default="all")
    parser.add_argument("--preprocess", default="standard", choices=["none", "standard", "robust", "quantile"])
    parser.add_argument("--C", type=float, default=1.0, help="inverse regularization strength")
    parser.add_argument("--class-weight", default="none", choices=["none", "balanced"])
    parser.add_argument("--max-iter", type=int, default=2000)
    # only for the final, chosen config: score the untouched test subjects once
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument(
        "--with-tof", action="store_true", help="Add ToF and thermal features from tof_tabular.parquet"
    )
    parser.add_argument("--save-models", action="store_true", help="Save each fold model and its schema")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--name", default="logistic_base")
    cfg = vars(parser.parse_args())

    out_dir = ROOT / "outputs" / "logistic"
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = out_dir / f"{cfg['name']}_{time.strftime('%Y%m%d_%H%M%S')}"

    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(f"{prefix}.log", encoding="utf-8")],
    )

    table = pd.read_parquet(ROOT / "data" / "processed" / "imu_tabular.parquet")
    folds = pd.read_csv(ROOT / "folds" / "folds.csv")
    feature_cols = select_features(table.columns.tolist(), cfg["feature_set"])
    if cfg["with_tof"]:
        # same join as src/tree/train.py: one row per sequence_id in both tables
        tof = pd.read_parquet(ROOT / "data" / "processed" / "tof_tabular.parquet")
        if set(table["sequence_id"]) != set(tof["sequence_id"]):
            raise ValueError("The IMU and ToF/thermal tables must contain the same sequence_id values")
        table = table.join(tof.set_index("sequence_id"), on="sequence_id", validate="one_to_one")
        feature_cols.extend(tof.columns.drop("sequence_id"))
    log.info(f"{cfg} | n_features={len(feature_cols)}")

    summary, oof_df, oof_probs, test_probs = run_cv(table, folds, feature_cols, cfg, output_prefix=prefix)

    summary.assign(**{k: str(v) for k, v in cfg.items()}, sklearn_version=sklearn.__version__).to_csv(
        f"{prefix}_summary.csv", index=False)
    oof_df.to_csv(f"{prefix}_oof.csv", index=False)
    np.save(f"{prefix}_oof_probs.npy", oof_probs)
    if cfg["holdout"]:
        np.save(f"{prefix}_test_probs.npy", test_probs)
    log.info(f"Saved {prefix}.log, _summary.csv, _oof.csv, _oof_probs.npy")


if __name__ == "__main__":
    main()
