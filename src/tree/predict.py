"""Predict new sequences with trusted tree models saved by train.py --save-models."""

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from features_imu import add_imu_features
from features_tof import add_tof_thm_features
from preprocess import THM_COLS, TOF_COLS, preprocess
from tof.build_features import build_tof_table
from tree.build_features import build_imu_table
from tree.routing import missing_all


def predict_folds(prefix, table, with_tof):
    """Use the training schema and average probabilities across all saved folds."""
    summary = pd.read_csv(f"{prefix}_summary.csv")
    if not summary["with_tof"].eq(with_tof).all() or not summary["fold"].is_unique:
        raise ValueError(f"Unexpected fold or sensor configuration for {prefix}")
    if not summary["sklearn_version"].eq(sklearn.__version__).all():
        raise ValueError(f"Use the scikit-learn version recorded for {prefix}")
    total = None
    for k in summary["fold"]:
        bundle = joblib.load(f"{prefix}_fold{k}.joblib")
        if bundle["fold"] != k or bundle["sklearn"] != sklearn.__version__:
            raise ValueError(f"Incompatible fold {k} for {prefix}")
        if total is None:
            features, gestures = bundle["features"], bundle["gestures"]
            X = table[features].to_numpy(dtype=np.float32)
            total = np.zeros((len(X), len(gestures)))
        elif features != bundle["features"] or gestures != bundle["gestures"]:
            raise ValueError(f"Inconsistent model schema for {prefix}")
        total += bundle["model"].predict_proba(X)
    return np.asarray(gestures)[total.argmax(axis=1)]


def predict(raw, demo, imu_run, full_run):
    """Route using only failure fractions. Missing auxiliary columns count as missing readings."""
    columns = raw.columns.union(THM_COLS + TOF_COLS, sort=False)
    clean = preprocess(raw.reindex(columns=columns), demo)
    imu = build_imu_table(pd.concat([clean, add_imu_features(clean)], axis=1))
    tof = build_tof_table(pd.concat([clean, add_tof_thm_features(clean)], axis=1))
    table = imu.join(tof.set_index("sequence_id"), on="sequence_id", validate="one_to_one")
    missing = missing_all(table)
    result = table[["sequence_id"]].copy()
    result["source"] = np.where(missing, "imu", "full")
    result["pred"] = ""
    for use, prefix, with_tof in [(missing, imu_run, False), (~missing, full_run, True)]:
        if use.any():
            result.loc[use, "pred"] = predict_folds(prefix, table.loc[use], with_tof)
    return result.set_index("sequence_id").loc[raw["sequence_id"].unique()].reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("imu_run", type=Path)
    parser.add_argument("full_run", type=Path)
    parser.add_argument("--data", default=ROOT / "data/raw/test.csv")
    parser.add_argument("--demo", default=ROOT / "data/raw/test_demographics.csv")
    args = parser.parse_args()
    result = predict(pd.read_csv(args.data), pd.read_csv(args.demo), args.imu_run, args.full_run)
    print(result.to_csv(index=False), end="")


if __name__ == "__main__":
    main()
