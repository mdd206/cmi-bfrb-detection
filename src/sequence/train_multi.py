"""Multi-sensor models (IMU + ToF + thermal) with Modality Dropout (Section 5.2, Tables 5.3-5.5, 6.1).

Each model is scored with all sensors ("CV Full") and with ToF and thermal off ("CV IMU", files
prefixed imu_). With --mod-drop > 0 the best epoch uses the mean of the two scores.

Final model (Figure 5.1, 133,578 parameters):
    python src/sequence/train_multi.py --holdout

Table 5.3 (47 engineered ToF channels):
    python src/sequence/train_multi.py --arch early --tof-mode feat --mod-drop 0
    python src/sequence/train_multi.py --tof-mode feat --tof-channels 64 128 --mod-drop 0   # also 0.25, 0.5
    python src/sequence/train_multi.py --tof-mode feat --tof-channels 32 64
Table 5.4 (2D CNN on the raw ToF grid):
    python src/sequence/train_multi.py --tof-conv2d 8 16 --tof-channels 32 64               # also 16 32, 32 64
    python src/sequence/train_multi.py --tof-conv2d 8 16
Section 5.2.3 (shared BiLSTM instead of head_tail):
    python src/sequence/train_multi.py --bilstm-hidden 16                                   # also 32
Appendix B.3:
    python src/sequence/train_multi.py --tof-mode feat --tof-channels 32 64 --mod-drop 0.6
    python src/sequence/train_multi.py --tof-channels 32 64 --tof-valid-mask
    python src/sequence/train_multi.py --tof-conv2d 16 32 64 --seeds 42
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sequence.data import (
    IMU_CHANNELS, THM_CHANNELS, TOF_FEAT_CHANNELS, TOF_RAW_CHANNELS,
    load_steps, normalize, pad_sequences, sensor_present, to_tensor, tof_proximity,
)
from sequence.models import EarlyFusionCNN, ThreeBranchCNN
from sequence.trainer import DEVICE, ROOT, add_common_args, load_split, run


def tof_columns(cfg):
    return TOF_RAW_CHANNELS if cfg["tof_mode"] == "raw2d" else TOF_FEAT_CHANNELS


def load_inputs(sequence_ids, df, cfg):
    """Padded (imu, tof, thm, mask, has_tof, has_thm) arrays for the given sequences."""
    imu, tof, thm, mask = pad_sequences(df, sequence_ids, [IMU_CHANNELS, tof_columns(cfg), THM_CHANNELS],
                                        cfg["max_len"])
    has_tof, has_thm = sensor_present(tof, mask), sensor_present(thm, mask)
    if cfg["tof_mode"] == "raw2d":
        tof = tof_proximity(tof)
    return imu, tof, thm, mask, has_tof, has_thm


def build_model(cfg, n_classes):
    n_tof = len(tof_columns(cfg))
    if cfg["arch"] == "early":
        return EarlyFusionCNN(len(IMU_CHANNELS), n_tof, len(THM_CHANNELS), n_classes, cfg["imu_channels"],
                              cfg["kernel_size"], cfg["tail_len"], cfg["dropout"], cfg["block_dropout"],
                              cfg["mod_drop"])
    return ThreeBranchCNN(len(IMU_CHANNELS), n_tof, len(THM_CHANNELS), n_classes,
                          cfg["imu_channels"], cfg["tof_channels"], cfg["thm_channels"], cfg["kernel_size"],
                          cfg["tof_mode"], cfg["tof_conv2d"], cfg["tof_valid_mask"], cfg["bilstm_hidden"],
                          cfg["pool_stride"], cfg["tail_len"], cfg["dropout"], cfg["block_dropout"],
                          cfg["mod_drop"])


def imu_only(x):
    """Switch ToF and thermal off: has_tof = has_thm = 0."""
    return (*x[:4], torch.zeros_like(x[4]), torch.zeros_like(x[5]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arch", choices=["three_branch", "early"], default="three_branch")
    parser.add_argument("--tof-mode", choices=["raw2d", "feat"], default="raw2d",
                        help="raw 5x8x8 grid through Conv2d, or the 47 engineered ToF channels")
    parser.add_argument("--tof-conv2d", type=int, nargs="+", default=[16, 32], help="Conv2d widths (raw2d)")
    parser.add_argument("--tof-channels", type=int, nargs="*", default=[],
                        help="Conv1d widths of the ToF branch (none after the 2D CNN in the final model)")
    parser.add_argument("--tof-valid-mask", action="store_true", help="add a 'pixel sees an object' channel")
    parser.add_argument("--imu-channels", type=int, nargs="+", default=[128, 256])
    parser.add_argument("--thm-channels", type=int, nargs="+", default=[32, 64])
    parser.add_argument("--kernel-size", type=int, default=3)
    parser.add_argument("--block-dropout", type=float, default=0.2, help="Dropout1d in every branch")
    parser.add_argument("--mod-drop", type=float, default=0.5, help="Modality Dropout probability p")
    parser.add_argument("--bilstm-hidden", type=int, default=0,
                        help="hidden size per direction of a shared BiLSTM before head_tail (0 = none)")
    parser.add_argument("--pool-stride", type=int, default=2, help="steps averaged before the BiLSTM")
    parser.add_argument("--no-cudnn", action="store_true",
                        help="disable cuDNN (much slower; for CUDNN_STATUS_EXECUTION_FAILED seen with cuDNN 9.19)")
    add_common_args(parser)
    cfg = vars(parser.parse_args())
    if cfg["no_cudnn"]:
        torch.backends.cudnn.enabled = False
    if cfg["arch"] == "early" and cfg["tof_mode"] == "raw2d":
        parser.error("--arch early needs --tof-mode feat")
    raw2d = cfg["tof_mode"] == "raw2d"
    if cfg["name"] is None:
        tof = "raw2d_" + "_".join(map(str, cfg["tof_conv2d"])) if raw2d else "feat"
        if cfg["tof_channels"]:
            tof += "_c1d_" + "_".join(map(str, cfg["tof_channels"]))
        rnn = f"_bilstm{cfg['bilstm_hidden']}" if cfg["bilstm_hidden"] else ""
        cfg["name"] = f"{cfg['arch']}_{tof}{rnn}_p{cfg['mod_drop']}"
    cfg["eval_batch_size"] = 128 if raw2d else 512

    dev, test = load_split()
    df = load_steps(ROOT, IMU_CHANNELS + tof_columns(cfg) + THM_CHANNELS)
    dev_arrays = load_inputs(dev["sequence_id"], df, cfg)
    test_arrays = load_inputs(test["sequence_id"], df, cfg) if cfg["holdout"] else None
    del df

    # The raw ToF grid is large: on GPUs under 10 GB keep the data on the CPU, move it per batch
    data_device = DEVICE
    if raw2d and DEVICE == "cuda" and torch.cuda.get_device_properties(0).total_memory < 10 * 1024 ** 3:
        data_device = "cpu"

    def prepare_fold(tr, va):
        parts = [(dev_arrays, tr), (dev_arrays, va)] + ([(test_arrays, slice(None))] if test_arrays else [])
        imu, stats_imu = normalize(*(a[0][i] for a, i in parts), device=data_device, add_eps=False)
        thm, stats_thm = normalize(*(a[2][i] for a, i in parts), device=data_device, add_eps=False)
        stats = {"imu": stats_imu, "thm": stats_thm}
        if raw2d:  # proximity grid is already in [0, 1]
            tof = [to_tensor(a[1][i], data_device) for a, i in parts]
        else:
            tof, stats["tof"] = normalize(*(a[1][i] for a, i in parts), device=data_device, add_eps=False)
        out = [(imu[j], tof[j], thm[j], *(torch.from_numpy(a[k][i]).to(data_device) for k in (3, 4, 5)))
               for j, (a, i) in enumerate(parts)]
        return out[0], out[1], (out[2] if test_arrays else None), stats

    n_classes = dev["gesture"].nunique()
    views = {"": lambda x: x, "imu": imu_only}
    select = ["", "imu"] if cfg["mod_drop"] > 0 else [""]
    run("multi", cfg, lambda: build_model(cfg, n_classes), prepare_fold, len(test), views, select)


if __name__ == "__main__":
    main()
