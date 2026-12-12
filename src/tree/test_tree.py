"""Run with python -m unittest discover -s src/tree."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tree.predict import predict
from tree.route_oof import load_run
from tree.routing import BROKEN_COLS, missing_all, missing_template, route_probabilities
from tree.train import run_cv, select_features, validate_folds


class TreeTests(unittest.TestCase):
    def test_exact_channel_selection(self):
        keep = ["full_mean_lin_acc_mag", "tail32_fft_low_lin_acc_mag",
                "tail32_corr_angvel_mag_lin_acc_mag", "delta_tail_head_lin_acc_mag"]
        drop = ["full_mean_acc_mag", "full_mean_acc_mag_roll_mean_5",
                "tail32_std_acc_mag_roll_std_5", "delta_tail_head_acc_dyn_mag",
                "tail32_fft_mid_acc_dyn_mag", "tail32_mean_acc_jerk"]
        self.assertEqual(select_features(keep + drop, "no_jerk_acc"), keep)
        self.assertNotIn(keep[2], select_features(keep, "no_angvel"))
        self.assertEqual(select_features(keep + drop, "cnn_like_11"), keep)

    def test_only_complete_loss_routes_to_imu(self):
        flags = pd.DataFrame(1.0, index=range(4), columns=BROKEN_COLS)
        flags.iloc[1, 0] = 0.99
        flags.iloc[2, 5:] = 0
        flags.iloc[3] = 0
        imu = np.tile([1., 0.], (4, 1))
        full = 1 - imu
        routed = route_probabilities(flags, imu, full)
        np.testing.assert_array_equal(routed[:, 0], [1, 0, 0, 0])
        flags.iloc[3, 1] = np.nan
        with self.assertRaises(ValueError):
            missing_all(flags)

    def test_predict_raw_mixed_sequences(self):
        raw = pd.DataFrame({"sequence_id": ["z", "z", "a", "a"], "sequence_counter": [0, 1, 0, 1],
                            "subject": "s", "acc_x": 0., "acc_y": 0., "acc_z": 9.81,
                            "rot_w": 1., "rot_x": 0., "rot_y": 0., "rot_z": 0.,
                            "thm_1": [26., 27., np.nan, np.nan]})
        demo = pd.DataFrame({"subject": ["s"], "handedness": [1]})
        with patch("tree.predict.predict_folds", side_effect=[["i"], ["f"]]) as models:
            result = predict(raw, demo, "imu", "full")
            self.assertEqual(result.to_dict("list"), {"sequence_id": ["z", "a"],
                                                     "source": ["full", "imu"], "pred": ["f", "i"]})
            template = missing_template()
            np.testing.assert_array_equal(models.call_args_list[0].args[1][template.index].iloc[0], template)

    def test_subject_isolation_and_parallel_cv(self):
        folds = pd.DataFrame({"sequence_id": list("abcdef"), "subject": list("aabbcc"),
                              "fold": [0, 0, 1, 1, -1, -1], "split": ["train"]*4 + ["test"]*2,
                              "gesture": ["Forehead - scratch", "Wave hello"]*3})
        table = folds[["sequence_id"]].assign(x=[0, 1]*3)
        cfg = dict(model="rf", class_weight="none", max_features="sqrt", n_estimators=4,
                   max_depth=None, min_samples_leaf=1, seed=42, fold_jobs=2, holdout=True)
        _, _, probs, test_probs = run_cv(table, folds, ["x"], cfg)
        np.testing.assert_allclose(probs.sum(axis=1), 1.)
        np.testing.assert_allclose(test_probs.sum(axis=1), 1.)
        folds.loc[4, "subject"] = "a"
        with self.assertRaises(ValueError):
            validate_folds(folds)
        folds.loc[4, "subject"] = "c"
        folds.loc[2, "subject"] = "a"
        with self.assertRaises(ValueError):
            validate_folds(folds)

    def test_oof_alignment_and_wrong_fold(self):
        dev = pd.DataFrame({"sequence_id": ["a", "b"], "fold": [0, 1],
                            "gesture": ["x", "y"]}).set_index("sequence_id")
        with tempfile.TemporaryDirectory() as folder:
            prefix = Path(folder) / "run"
            pd.DataFrame({"with_tof": [False]}).to_csv(f"{prefix}_summary.csv", index=False)
            dev.iloc[::-1].assign(pred=["y", "x"]).to_csv(f"{prefix}_oof.csv")
            np.save(f"{prefix}_oof_probs.npy", np.eye(2)[::-1])
            classes = np.array(["x", "y"])
            _, probs, _ = load_run(prefix, dev, classes, False)
            np.testing.assert_array_equal(probs, np.eye(2))
            with self.assertRaises(ValueError):
                load_run(prefix, dev.assign(fold=0), classes, False)
