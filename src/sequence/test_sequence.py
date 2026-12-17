"""Run with python -m unittest discover -s src/sequence."""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sequence.data import (
    IMU_CHANNELS, THM_CHANNELS, TOF_FEAT_CHANNELS, TOF_RAW_CHANNELS, pad_sequences, sensor_present,
    tof_proximity,
)
from sequence.models import EarlyFusionCNN, IMUModel, ProbeCNN1D, ThreeBranchCNN


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def multi(**kw):
    tof = TOF_RAW_CHANNELS if kw.get("tof_mode", "raw2d") == "raw2d" else TOF_FEAT_CHANNELS
    return ThreeBranchCNN(len(IMU_CHANNELS), len(tof), len(THM_CHANNELS), 18, **kw)


class ParameterCounts(unittest.TestCase):
    """Parameter counts quoted in the report."""

    def test_imu_models(self):
        cases = [
            (ProbeCNN1D(14, 18, pool="gap"), 7826),                 # Table 4.3
            (ProbeCNN1D(14, 18, pool="head_tail"), 10130),
            (ProbeCNN1D(14, 18, pool="head_mid_tail"), 12434),     # Table B.2
            (ProbeCNN1D(14, 18, kernel_size=1), 6546),
            (ProbeCNN1D(14, 18, kernel_size=15), 31634),
            (IMUModel(14, 18, [512], block_dropout=0), 40466),      # Table 4.4
            (IMUModel(14, 18), 113298),                             # Figure 4.1
            (IMUModel(14, 18, [128, 128, 256]), 162578),
            (IMUModel(14, 18, bilstm_hidden=32), 180626),           # Section 4.2.4
        ]
        for model, expected in cases:
            self.assertEqual(n_params(model), expected)

    def test_multi_models(self):
        self.assertEqual(n_params(multi()), 133578)                 # Figure 5.1
        thousands = [
            (EarlyFusionCNN(14, 47, 16, 18), 137),                 # Table 5.3
            (multi(tof_mode="feat", tof_channels=[64, 128]), 162),
            (multi(tof_mode="feat", tof_channels=[32, 64]), 136),
            (multi(tof_conv2d=[8, 16], tof_channels=[32, 64]), 140),  # Table 5.4
            (multi(tof_conv2d=[16, 32], tof_channels=[32, 64]), 150),
            (multi(tof_conv2d=[32, 64], tof_channels=[32, 64]), 177),
            (multi(tof_conv2d=[8, 16]), 127),
            (multi(bilstm_hidden=16), 179),                         # Section 5.2.3
        ]
        for model, expected in thousands:
            self.assertEqual(round(n_params(model) / 1000), expected)


class Shapes(unittest.TestCase):
    def test_forward_with_padding(self):
        x = torch.randn(3, 14, 128)
        x[:, :, :100] = 0  # 28 real steps, shorter than the 32-step Tail
        for model in [IMUModel(14, 18), IMUModel(14, 18, maxpool=True), IMUModel(14, 18, bilstm_hidden=8),
                      ProbeCNN1D(14, 18, pool="avg_max")]:
            self.assertEqual(tuple(model.eval()(x).shape), (3, 18))

        mask = torch.zeros(3, 1, 128)
        mask[:, :, 100:] = 1
        tof = torch.rand(3, 325, 128) * mask
        args = (torch.randn(3, 14, 128) * mask, tof, torch.randn(3, 16, 128) * mask, mask,
                torch.tensor([1.0, 0.0, 1.0]), torch.ones(3))
        for model in [multi(), multi(bilstm_hidden=8), multi(tof_valid_mask=True)]:
            self.assertEqual(tuple(model.eval()(*args).shape), (3, 18))


class Data(unittest.TestCase):
    def test_padding_presence_and_proximity(self):
        import pandas as pd
        cols = ["a"] + [f"f{i}" for i in range(5)]
        df = pd.DataFrame({"sequence_id": ["s"] * 3 + ["t"] * 2, "a": [1., 2., 3., 4., 5.]})
        df[cols[1:]] = [[1] * 5] * 3 + [[1, 1, 1, 1, 0], [1] * 5]
        X, mask = pad_sequences(df, ["t", "s"], [cols], max_len=4)
        np.testing.assert_array_equal(X[0, :, 0], [np.nan, np.nan, 4, 5])
        np.testing.assert_array_equal(X[1, :, 0], [np.nan, 1, 2, 3])
        np.testing.assert_array_equal(mask[:, 0], [[0, 0, 1, 1], [0, 1, 1, 1]])
        np.testing.assert_array_equal(sensor_present(X, mask), [1, 0])

        raw = np.full((1, 2, 325), np.nan, dtype=np.float32)
        raw[0, 1, :320], raw[0, 1, 320:] = 0.0, [0, 1, 0, 0, 0]
        prox = tof_proximity(raw)
        self.assertTrue((prox[0, 0] == 0).all())               # padding
        self.assertTrue((prox[0, 1, 64:128] == 0).all())       # broken sensor 2
        self.assertTrue((prox[0, 1, :64] == 1).all())          # distance 0 -> proximity 1


if __name__ == "__main__":
    unittest.main()
