"""One Conv1d layer + one sequence pooling method on the 14 IMU channels (Tables 4.3, B.2).

    python src/sequence/train_probe.py --pool gap            # Table 4.3, configuration 0
    python src/sequence/train_probe.py --pool masked_gap     # configuration 1
    python src/sequence/train_probe.py --pool head_tail      # configuration 2
    python src/sequence/train_probe.py --pool tail_only      # Section 4.2.1 controls
    python src/sequence/train_probe.py --pool avg_max
    python src/sequence/train_probe.py --tail-len 28         # Table B.2: also 30, 38
    python src/sequence/train_probe.py --pool head_mid_tail
    python src/sequence/train_probe.py --kernel-size 1       # Table B.2: also 5, 7, 15
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sequence.data import IMU_CHANNELS, imu_fold_loader
from sequence.models import POOLS, ProbeCNN1D
from sequence.trainer import DEVICE, ROOT, add_common_args, load_split, run


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pool", choices=POOLS, default="head_tail")
    parser.add_argument("--kernel-size", type=int, default=3)
    parser.add_argument("--channels", type=int, default=128)
    add_common_args(parser)
    cfg = vars(parser.parse_args())
    if cfg["name"] is None:
        tail = f"_t{cfg['tail_len']}" if cfg["tail_len"] != 32 else ""
        cfg["name"] = f"k{cfg['kernel_size']}_{cfg['pool']}{tail}_c{cfg['channels']}"

    dev, test = load_split()
    prepare_fold = imu_fold_loader(ROOT, dev["sequence_id"], test["sequence_id"], cfg["max_len"],
                                   cfg["holdout"], DEVICE)
    n_classes = dev["gesture"].nunique()

    def build_model():
        return ProbeCNN1D(len(IMU_CHANNELS), n_classes, cfg["kernel_size"], cfg["channels"],
                          cfg["pool"], cfg["tail_len"], cfg["dropout"])

    run("probe", cfg, build_model, prepare_fold, len(test))


if __name__ == "__main__":
    main()
