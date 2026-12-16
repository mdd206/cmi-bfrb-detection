"""Shared helpers of the prediction scripts.

Two modes:
- test (default): saved models on the holdout test subjects of folds/folds.csv, from data/processed.
- predict (--data, --demo): new raw sensor data in the competition format (e.g. data/raw/test.csv).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from features_imu import add_imu_features
from features_tof import add_tof_thm_features
from metric import competition_score
from preprocess import THM_COLS, TOF_COLS, preprocess


def add_mode_args(parser):
    parser.add_argument("--data", type=Path, help="raw sensor CSV to predict (default: holdout test subjects)")
    parser.add_argument("--demo", type=Path, help="demographics CSV of --data")
    parser.add_argument("--out", type=Path, help="output CSV (default: outputs/predictions/<run>_<data>.csv)")


def check_mode(parser, args):
    if (args.data is None) != (args.demo is None):
        parser.error("--data and --demo go together")


def holdout_ids():
    """sequence_id and gesture of the holdout test subjects."""
    folds = pd.read_csv(ROOT / "folds" / "folds.csv")
    return folds.loc[folds["split"] == "test", ["sequence_id", "gesture"]].reset_index(drop=True)


def raw_steps(data_path, demo_path):
    """Per-step features of raw data, same pipeline as src/preprocess.py.

    Missing ToF/thermal columns (IMU-only data) are added as NaN, i.e. broken sensors.
    """
    raw = pd.read_csv(data_path)
    raw = raw.reindex(columns=raw.columns.union(THM_COLS + TOF_COLS, sort=False))
    clean = preprocess(raw, pd.read_csv(demo_path))
    return pd.concat([clean, add_imu_features(clean), add_tof_thm_features(clean)], axis=1)


def sequence_labels(steps):
    """One row per sequence (first-seen order) with its gesture if the data has labels."""
    cols = ["sequence_id"] + (["gesture"] if "gesture" in steps else [])
    return steps.drop_duplicates("sequence_id")[cols].reset_index(drop=True)


def save_predictions(sequences, pred, run, args, extra=None):
    """Write sequence_id, gesture (+ extra columns) and print the score when labels are known."""
    out = pd.DataFrame({"sequence_id": sequences["sequence_id"], "gesture": pred, **(extra or {})})
    path = args.out or ROOT / "outputs" / "predictions" / f"{Path(run).name}_{args.data.stem if args.data else 'holdout'}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    print(f"Saved {len(out)} predictions to {path}")
    if "gesture" in sequences:
        score, binary, macro = competition_score(sequences["gesture"], np.asarray(pred))
        print(f"Score {score:.4f} (binary F1 {binary:.4f}, macro F1 {macro:.4f})")
