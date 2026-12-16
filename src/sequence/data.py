"""Inputs of the sequence models: channel lists, padding and normalization.

Data comes from data/processed/train.parquet. Each sequence keeps its last max_len steps and is
left-padded, so the gesture is always at the end.
"""

import numpy as np
import pandas as pd
import torch

from features_imu import LIN_ACC_COLS
from preprocess import NO_OBJECT_DIST, TOF_COLS as TOF_PIXEL_CHANNELS

JERK_COLS = ["jerk_x", "jerk_y", "jerk_z"]

# 14 IMU channels (Section 4.2)
IMU_CHANNELS = [
    "lin_acc_x", "lin_acc_y", "lin_acc_z",
    "grav_x", "grav_y", "grav_z",
    "angvel_x", "angvel_y", "angvel_z", "angvel_mag",
    *JERK_COLS,
    "rot_missing",
]

# 16 thermal channels: 11 signals + 5 broken flags (Table 3.4)
THM_BROKEN = [f"thm_{i}_broken" for i in range(1, 6)]
THM_CHANNELS = [f"thm_{i}_delta" for i in range(1, 6)] + [
    "thm_delta_mean", "thm_delta_std", "thm_delta_max", "thm_delta_min",
    "thm_123_vs_45_delta", "thm_delta_diff",
] + THM_BROKEN

# 47 engineered ToF channels: 42 signals + 5 broken flags (Table 3.4)
TOF_BROKEN = [f"tof_{i}_broken" for i in range(1, 6)]
TOF_FEAT_CHANNELS = [
    f"tof_{i}_{s}"
    for s in ["active", "mean", "std", "min", "max", "lr_diff", "tb_diff"]
    for i in range(1, 6)
] + [
    "tof_active_mean", "tof_active_std", "tof_mean_dist_all", "tof_min_dist_all",
    "tof_5_vs_1234_active", "tof_5_vs_3_mean", "tof_min_dist_diff",
] + TOF_BROKEN

# Raw 5 x 8 x 8 ToF grid (320 cleaned distances) + 5 broken flags (Section 5.2.2)
TOF_RAW_CHANNELS = TOF_PIXEL_CHANNELS + TOF_BROKEN


def load_steps(root, columns):
    """Read the per-step columns of every sequence, sorted by time, and add jerk if requested."""
    read = ["sequence_id", "sequence_counter"] + [c for c in columns if c not in JERK_COLS]
    if any(c in JERK_COLS for c in columns):
        read += [c for c in LIN_ACC_COLS if c not in read]
    df = pd.read_parquet(root / "data" / "processed" / "train.parquet", columns=read)
    return sort_steps(df, add_jerk=any(c in JERK_COLS for c in columns))


def sort_steps(df, add_jerk=True):
    """Sort per-step rows by sequence and time; optionally add jerk (first step of each sequence gets 0)."""
    df = df.sort_values(["sequence_id", "sequence_counter"], kind="mergesort").reset_index(drop=True)
    if add_jerk:
        df[JERK_COLS] = (
            df.groupby("sequence_id", sort=False)[LIN_ACC_COLS].diff().fillna(0.0).to_numpy(dtype=np.float32)
        )
    return df


def pad_sequences(df, sequence_ids, column_groups, max_len=128):
    """Keep the last max_len steps of each sequence and left-pad the start with NaN.

    Returns one (N, max_len, n_columns) float32 array per column group, then the step mask
    (N, 1, max_len): 1.0 on real steps, 0.0 on padding.
    """
    sids = df["sequence_id"].to_numpy()
    change = np.flatnonzero(sids[1:] != sids[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [len(sids)]))
    bounds = {sids[s]: (int(s), int(e)) for s, e in zip(starts, ends)}

    values = [df[cols].to_numpy(dtype=np.float32) for cols in column_groups]
    out = [np.full((len(sequence_ids), max_len, len(cols)), np.nan, dtype=np.float32)
           for cols in column_groups]
    mask = np.zeros((len(sequence_ids), 1, max_len), dtype=np.float32)
    for i, sid in enumerate(sequence_ids):
        s, e = bounds[sid]
        s = max(s, e - max_len)
        start = max_len - (e - s)
        for X, v in zip(out, values):
            X[i, start:] = v[s:e]
        mask[i, 0, start:] = 1.0
    return (*out, mask)


def sensor_present(X, mask):
    """0.0 if the 5 broken flags (last 5 channels of X) are 1 on every real step, else 1.0."""
    broken = (X[:, :, -5:] == 1) | (mask.transpose(0, 2, 1) == 0)
    return (~broken.all(axis=(1, 2))).astype(np.float32)


def tof_proximity(X):
    """Raw ToF distance d -> proximity (255 - d) / 255 in [0, 1], in place.
    Broken sensors and padding become 0, so no z-scoring is needed."""
    broken = np.nan_to_num(X[:, :, 320:], nan=0.0)
    prox = np.nan_to_num(X[:, :, :320], nan=NO_OBJECT_DIST)
    np.subtract(np.float32(NO_OBJECT_DIST), prox, out=prox)
    prox /= np.float32(NO_OBJECT_DIST)
    np.clip(prox, 0.0, 1.0, out=prox)
    prox = np.ascontiguousarray(prox).reshape(*X.shape[:2], 5, 64)
    prox *= (1.0 - broken)[:, :, :, None]
    X[:, :, :320] = prox.reshape(*X.shape[:2], 320)
    X[:, :, 320:] = broken
    return X


def imu_fold_loader(root, dev_ids, test_ids, max_len, holdout, device):
    """prepare_fold(train_mask, val_mask) on the 14 IMU channels, for trainer.run."""
    df = load_steps(root, IMU_CHANNELS)
    (X, _) = pad_sequences(df, dev_ids, [IMU_CHANNELS], max_len)
    X_test = pad_sequences(df, test_ids, [IMU_CHANNELS], max_len)[0] if holdout else None

    def prepare_fold(tr, va):
        others = (X[va],) if X_test is None else (X[va], X_test)
        tensors, stats = normalize(X[tr], *others, device=device, add_eps=True)
        x_te = (tensors[2],) if X_test is not None else None
        return (tensors[0],), (tensors[1],), x_te, {"imu": stats}

    return prepare_fold


def fit_normalizer(X_train, add_eps=True):
    """Per-channel (mean, std) of the training fold, ignoring padding (NaN).

    add_eps=True divides by std + 1e-6 (IMU models). add_eps=False replaces std < 1e-6 by 1
    (multi-sensor model, some flag channels are constant). Both kept to match the reported runs.
    """
    mean = np.nanmean(X_train, axis=(0, 1)).astype(np.float32)
    std = np.nanstd(X_train, axis=(0, 1)).astype(np.float32)
    std = std + np.float32(1e-6) if add_eps else np.where(std < 1e-6, np.float32(1.0), std)
    return mean, std


def apply_normalizer(X, mean, std, device="cpu"):
    """Z-score with saved statistics, padding (NaN) -> 0; returns an (N, C, T) tensor."""
    return to_tensor(np.nan_to_num((X - mean) / std, nan=0.0), device)


def normalize(X_train, *others, device="cpu", add_eps=True):
    """Z-score with training-fold statistics. Returns ((N, C, T) tensors, (mean, std))."""
    mean, std = fit_normalizer(X_train, add_eps)
    return [apply_normalizer(X, mean, std, device) for X in (X_train, *others)], (mean, std)


def to_tensor(X, device="cpu"):
    """(N, T, C) float32 array -> contiguous (N, C, T) tensor."""
    return torch.from_numpy(np.ascontiguousarray(X.transpose(0, 2, 1), dtype=np.float32)).to(device)
