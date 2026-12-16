"""Test or predict with saved Logistic Regression / Random Forest / HistGradientBoosting models.

A run is the prefix of the files saved with --save-models (<run>_fold<k>.joblib, <run>_summary.csv);
the 5 fold models are averaged. With --imu-run, sequences that lost every ToF and thermal
sensor use the IMU-only run instead (Section 5.1.1).

    python src/predict/tabular.py models/tree/<imu_run>
    python src/predict/tabular.py models/tree/<full_run> \
        --imu-run models/tree/<imu_run>
    python src/predict/tabular.py models/logistic/<full_run> \
        --imu-run models/logistic/<imu_run> \
        --data data/raw/test.csv --demo data/raw/test_demographics.csv
"""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from common import ROOT, add_mode_args, check_mode, holdout_ids, raw_steps, save_predictions, sequence_labels
from tof.build_features import build_tof_table
from tree.build_features import build_imu_table
from tree.routing import missing_all


def load_run(run):
    """The 5 fold models of a run; they must come from the installed scikit-learn version."""
    bundles = [joblib.load(f"{run}_fold{k}.joblib") for k in range(5)]
    versions = {b["sklearn"] for b in bundles}
    if versions != {sklearn.__version__}:
        raise ValueError(f"{run} was saved with scikit-learn {versions}, installed {sklearn.__version__}")
    return bundles


def predict_proba(bundles, table):
    """Mean probability of the fold models; columns follow bundles[0]["gestures"]."""
    probs = 0.0
    for b in bundles:
        probs = probs + b["model"].predict_proba(table[b["features"]].to_numpy(dtype=np.float64)) / len(bundles)
    return probs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="run prefix, e.g. models/tree/<run>")
    parser.add_argument("--imu-run", help="IMU-only run for sequences without any ToF/thermal data")
    add_mode_args(parser)
    args = parser.parse_args()
    check_mode(parser, args)

    if args.data is None:
        sequences = holdout_ids()
        processed = ROOT / "data" / "processed"
        imu = pd.read_parquet(processed / "imu_tabular.parquet").set_index("sequence_id")
        tof = pd.read_parquet(processed / "tof_tabular.parquet").set_index("sequence_id")
    else:
        steps = raw_steps(args.data, args.demo)
        sequences = sequence_labels(steps)
        imu = build_imu_table(steps).set_index("sequence_id")
        tof = build_tof_table(steps).set_index("sequence_id")
    table = imu.join(tof, validate="one_to_one").loc[sequences["sequence_id"]]

    bundles = load_run(args.run)
    gestures = np.asarray(bundles[0]["gestures"])
    probs = predict_proba(bundles, table)
    source = np.full(len(table), "main", dtype=object)
    if args.imu_run:
        imu_bundles = load_run(args.imu_run)
        if imu_bundles[0]["gestures"] != bundles[0]["gestures"]:
            raise ValueError("The two runs use a different class order")
        missing = missing_all(table)
        if missing.any():
            probs[missing] = predict_proba(imu_bundles, table[missing])
            source[missing] = "imu"
        print(f"{missing.sum()} of {len(table)} sequences have no ToF/thermal data -> IMU-only run")
    save_predictions(sequences, gestures[probs.argmax(axis=1)], args.run, args, {"model": source})


if __name__ == "__main__":
    main()
