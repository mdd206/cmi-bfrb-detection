"""Check the learning curve and grouped permutation importance of a saved full GB run."""

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from metric import competition_score
from tree.train import validate_folds


def analyze(prefix):
    folds = pd.read_csv(ROOT / "folds/folds.csv")
    validate_folds(folds)
    dev = folds[folds.split == "train"].set_index("sequence_id")
    processed = ROOT / "data/processed"
    imu = pd.read_parquet(processed / "imu_tabular.parquet").set_index("sequence_id")
    tof = pd.read_parquet(processed / "tof_tabular.parquet").set_index("sequence_id")
    data = imu.loc[dev.index].join(tof.loc[dev.index], validate="one_to_one")
    oof = pd.read_csv(f"{prefix}_oof.csv").set_index("sequence_id", verify_integrity=True)
    if not oof.loc[dev.index, ["fold", "gesture"]].equals(dev[["fold", "gesture"]]):
        raise ValueError("Fold assignments have changed")
    rng = np.random.default_rng(42)
    curve, importance = [], []
    for k in sorted(dev.fold.unique()):
        print(f"Checking fold {k}", flush=True)
        saved = joblib.load(f"{prefix}_fold{k}.joblib")
        if saved["sklearn"] != sklearn.__version__ or saved["fold"] != k:
            raise ValueError("Model version or fold mismatch")
        model = saved["model"]
        classes = np.array(saved["gestures"])
        cols = pd.Index(saved["features"])
        X = data[cols].to_numpy(dtype=np.float32)
        val = (dev.fold == k).to_numpy()
        for split, idx in [("train", ~val), ("validation", val)]:
            y = dev.gesture.to_numpy()[idx]
            for n, pred in enumerate(model.staged_predict(X[idx]), start=1):
                if n in (25, 50, 100, 150, 200, model.n_iter_):
                    score = competition_score(y, classes[pred])[0]
                    curve.append(dict(fold=k, split=split, iteration=n, score=score))

        X_val = X[val]
        y_val = dev.gesture.to_numpy()[val]
        original = classes[model.predict(X_val)]
        if not np.array_equal(original, oof.loc[dev.index[val], "pred"]):
            raise ValueError(f"Saved model does not reproduce OOF predictions for fold {k}")
        baseline = competition_score(y_val, original)[0]
        groups = {"IMU": cols.isin(imu.columns), "ToF": cols.str.contains("tof_"),
                  "THM": cols.str.contains("thm_")}
        if not np.all(sum(groups.values()) == 1) or not all(mask.any() for mask in groups.values()):
            raise ValueError("Expected complete, disjoint IMU, ToF and THM groups")
        for repeat in range(3):
            permutation = rng.permutation(len(X_val))
            for name, mask in groups.items():
                shuffled = X_val.copy()
                shuffled[:, mask] = X_val[permutation][:, mask]
                score = competition_score(y_val, classes[model.predict(shuffled)])[0]
                importance.append(dict(fold=k, repeat=repeat, group=name, drop=baseline-score))

    curve = pd.DataFrame(curve)
    importance = pd.DataFrame(importance)
    curve.to_csv(f"{prefix}_curve.csv", index=False)
    importance.to_csv(f"{prefix}_importance.csv", index=False)
    print(curve.groupby(["iteration", "split"]).score.mean().unstack().round(5))
    print(importance.groupby("group")["drop"].agg(["mean", "min", "max"]).round(5))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path, help="Trusted full GB run prefix from --save-models")
    analyze(parser.parse_args().prefix)
