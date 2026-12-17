"""1D-CNN and CNN-BiLSTM on the 14 IMU channels (Sections 4.2.2-4.2.4, Tables 4.4, 4.5, 6.1).

    python src/sequence/train_imu.py --holdout                          # final 1D-CNN (Figure 4.1)
    python src/sequence/train_imu.py --bilstm-hidden 32 --holdout       # CNN-BiLSTM (Section 4.2.4)

Table 4.4 (width, depth, Dropout1d, MaxPool):
    python src/sequence/train_imu.py --channels 512 --block-dropout 0
    python src/sequence/train_imu.py --block-dropout 0
    python src/sequence/train_imu.py --channels 128 128 256
    python src/sequence/train_imu.py --maxpool
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sequence.data import IMU_CHANNELS, imu_fold_loader
from sequence.models import IMUModel
from sequence.trainer import DEVICE, ROOT, add_common_args, load_split, run


def build_model(cfg, n_classes):
    return IMUModel(len(IMU_CHANNELS), n_classes, cfg["channels"], cfg["kernel_size"], cfg["block_dropout"],
                    cfg["maxpool"], cfg["bilstm_hidden"], cfg["pool_stride"], cfg["tail_len"], cfg["dropout"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--channels", type=int, nargs="+", default=[128, 256], help="Conv1d widths")
    parser.add_argument("--kernel-size", type=int, default=3)
    parser.add_argument("--block-dropout", type=float, default=0.2, help="Dropout1d after each Conv1d")
    parser.add_argument("--maxpool", action="store_true", help="MaxPool1d(2) after each Conv1d")
    parser.add_argument("--bilstm-hidden", type=int, default=0,
                        help="hidden size per direction of a BiLSTM before head_tail (0 = 1D-CNN)")
    parser.add_argument("--pool-stride", type=int, default=2, help="steps averaged before the BiLSTM")
    add_common_args(parser)
    cfg = vars(parser.parse_args())
    if cfg["name"] is None:
        parts = ["cnn_" + "_".join(str(c) for c in cfg["channels"])]
        parts += [f"bilstm{cfg['bilstm_hidden']}"] if cfg["bilstm_hidden"] else []
        parts += ["maxpool"] if cfg["maxpool"] else []
        parts += [f"bd{cfg['block_dropout']}"] if cfg["block_dropout"] else []
        cfg["name"] = "_".join(parts)

    dev, test = load_split()
    prepare_fold = imu_fold_loader(ROOT, dev["sequence_id"], test["sequence_id"], cfg["max_len"],
                                   cfg["holdout"], DEVICE)
    n_classes = dev["gesture"].nunique()
    run("imu", cfg, lambda: build_model(cfg, n_classes), prepare_fold, len(test))


if __name__ == "__main__":
    main()
