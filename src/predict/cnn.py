"""Test or predict with a saved sequence model run (train_imu.py or train_multi.py with --save-models).

A run is the prefix of its files in models/imu/ or models/multi/: <run>_config.json and
<run>_s<seed>_f<fold>.pt. The probabilities of every seed x fold model are averaged.
For a multi-sensor run, sequences without ToF or thermal data get has_tof / has_thm = 0;
--imu-only switches both sensors off for every sequence.

    python src/predict/cnn.py models/imu/<run>
    python src/predict/cnn.py models/multi/<run>
    python src/predict/cnn.py models/multi/<run> --imu-only
    python src/predict/cnn.py models/multi/<run> --data data/raw/test.csv --demo data/raw/test_demographics.csv
"""

import argparse
import glob
import json

import numpy as np
import torch

from common import ROOT, add_mode_args, check_mode, holdout_ids, raw_steps, save_predictions, sequence_labels
from sequence import train_imu, train_multi
from sequence.data import IMU_CHANNELS, THM_CHANNELS, apply_normalizer, load_steps, pad_sequences, sort_steps, to_tensor
from sequence.trainer import DEVICE, predict_logits


def input_columns(kind, cfg):
    return IMU_CHANNELS if kind == "imu" else IMU_CHANNELS + train_multi.tof_columns(cfg) + THM_CHANNELS


def load_arrays(kind, cfg, steps, sequence_ids):
    """Padded arrays in the order the model expects (before normalization)."""
    if kind == "imu":
        return pad_sequences(steps, sequence_ids, [IMU_CHANNELS], cfg["max_len"])[:1]
    return train_multi.load_inputs(sequence_ids, steps, cfg)


def model_inputs(kind, cfg, arrays, norm, imu_only):
    """Normalize with the saved training-fold statistics of one model."""
    def scaled(X, name):
        return apply_normalizer(X, norm[name]["mean"].numpy(), norm[name]["std"].numpy())

    if kind == "imu":
        return (scaled(arrays[0], "imu"),)
    imu, tof, thm, mask, has_tof, has_thm = arrays
    tof = to_tensor(tof) if cfg["tof_mode"] == "raw2d" else scaled(tof, "tof")
    inputs = (scaled(imu, "imu"), tof, scaled(thm, "thm"),
              *(torch.from_numpy(a) for a in (mask, has_tof, has_thm)))
    return train_multi.imu_only(inputs) if imu_only else inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="run prefix, e.g. models/imu/<run>")
    parser.add_argument("--imu-only", action="store_true", help="multi-sensor run: switch ToF and thermal off")
    add_mode_args(parser)
    args = parser.parse_args()
    check_mode(parser, args)

    with open(f"{args.run}_config.json", encoding="utf-8") as f:
        meta = json.load(f)
    kind, cfg, gestures = meta["model"], meta["cfg"], np.asarray(meta["gestures"])
    if kind not in ("imu", "multi"):
        raise ValueError(f"{args.run} is a '{kind}' run; this script handles 'imu' and 'multi' runs")
    if args.imu_only and kind != "multi":
        parser.error("--imu-only is for multi-sensor runs")

    columns = input_columns(kind, cfg)
    if args.data is None:
        sequences = holdout_ids()
        steps = load_steps(ROOT, columns)
    else:
        steps = raw_steps(args.data, args.demo)
        sequences = sequence_labels(steps)
        steps = sort_steps(steps[["sequence_id", "sequence_counter"] + [c for c in columns if c in steps]])
    arrays = load_arrays(kind, cfg, steps, sequences["sequence_id"])

    paths = sorted(glob.glob(f"{args.run}_s*_f*.pt"))
    if not paths:
        raise FileNotFoundError(f"No saved models {args.run}_s*_f*.pt")
    builder = train_imu.build_model if kind == "imu" else train_multi.build_model
    model = builder(cfg, len(gestures)).to(DEVICE)
    probs = 0.0
    for path in paths:
        checkpoint = torch.load(path, map_location="cpu")
        model.load_state_dict(checkpoint["state_dict"])
        inputs = model_inputs(kind, cfg, arrays, checkpoint["norm"], args.imu_only)
        logits = predict_logits(model, inputs, cfg.get("eval_batch_size", 512))
        probs = probs + logits.softmax(dim=1).cpu().numpy() / len(paths)
    print(f"Averaged {len(paths)} models")
    tag = f"{args.run}_imu_only" if args.imu_only else args.run
    save_predictions(sequences, gestures[probs.argmax(axis=1)], tag, args)


if __name__ == "__main__":
    main()
