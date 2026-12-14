"""Load and pad IMU, ToF, and THM time-series tensors from data/processed/train.parquet."""

import numpy as np
import pandas as pd
import torch

LIN_ACC_COLS = ["lin_acc_x", "lin_acc_y", "lin_acc_z"]
JERK_COLS = ["jerk_x", "jerk_y", "jerk_z"]

# Same 14 IMU channels as src/cnn1d_v2/train.py
IMU_COLS = [
    "lin_acc_x", "lin_acc_y", "lin_acc_z",
    "grav_x", "grav_y", "grav_z",
    "angvel_x", "angvel_y", "angvel_z", "angvel_mag",
    "jerk_x", "jerk_y", "jerk_z",
    "rot_missing",
]

TOF_BROKEN_COLS = [f"tof_{i}_broken" for i in range(1, 6)]
TOF_COLS = [
    f"tof_{i}_{s}"
    for s in ["active", "mean", "std", "min", "max", "lr_diff", "tb_diff"]
    for i in range(1, 6)
] + [
    "tof_active_mean", "tof_active_std", "tof_mean_dist_all", "tof_min_dist_all",
    "tof_5_vs_1234_active", "tof_5_vs_3_mean", "tof_min_dist_diff",
] + TOF_BROKEN_COLS

THM_BROKEN_COLS = [f"thm_{i}_broken" for i in range(1, 6)]
THM_COLS = [f"thm_{i}_delta" for i in range(1, 6)] + [
    "thm_delta_mean", "thm_delta_std", "thm_delta_max", "thm_delta_min",
    "thm_123_vs_45_delta", "thm_delta_diff",
] + THM_BROKEN_COLS


def load_processed(root):
    """Read processed per-step features and add 3-axis linear acceleration jerk."""
    parquet_cols = (
        ["sequence_id", "sequence_counter"]
        + [c for c in IMU_COLS if c not in JERK_COLS]
        + TOF_COLS
        + THM_COLS
    )
    df = pd.read_parquet(root / "data" / "processed" / "train.parquet", columns=parquet_cols)
    df = df.sort_values(["sequence_id", "sequence_counter"], kind="mergesort").reset_index(drop=True)
    df[JERK_COLS] = (
        df.groupby("sequence_id", sort=False)[LIN_ACC_COLS]
        .diff()
        .fillna(0.0)
        .to_numpy(dtype=np.float32)
    )
    folds = pd.read_csv(root / "folds" / "folds.csv")
    return df, folds


def make_padded_multi(df, sequence_ids, max_len=128):
    """Keep the last max_len steps and left-pad with NaN for all 3 sensor groups.

    Returns:
        X_imu   : (N, max_len, 14) float32
        X_tof   : (N, max_len, 47) float32
        X_thm   : (N, max_len, 16) float32
        mask    : (N, 1, max_len)  float32 (1.0 on real steps, 0.0 on left-padded steps)
        has_tof : (N,)             float32 (0.0 if all 5 ToF sensors are broken throughout)
        has_thm : (N,)             float32 (0.0 if all 5 THM sensors are broken throughout)
    """
    n = len(sequence_ids)
    X_imu = np.full((n, max_len, len(IMU_COLS)), np.nan, dtype=np.float32)
    X_tof = np.full((n, max_len, len(TOF_COLS)), np.nan, dtype=np.float32)
    X_thm = np.full((n, max_len, len(THM_COLS)), np.nan, dtype=np.float32)
    mask = np.zeros((n, 1, max_len), dtype=np.float32)
    has_tof = np.ones(n, dtype=np.float32)
    has_thm = np.ones(n, dtype=np.float32)

    groups = {
        sid: (
            g[IMU_COLS].to_numpy(dtype=np.float32),
            g[TOF_COLS].to_numpy(dtype=np.float32),
            g[THM_COLS].to_numpy(dtype=np.float32),
        )
        for sid, g in df.groupby("sequence_id", sort=False)
    }

    for i, sid in enumerate(sequence_ids):
        imu, tof, thm = groups[sid]
        imu, tof, thm = imu[-max_len:], tof[-max_len:], thm[-max_len:]
        start = max_len - len(imu)
        X_imu[i, start:] = imu
        X_tof[i, start:] = tof
        X_thm[i, start:] = thm
        mask[i, 0, start:] = 1.0

        # Last 5 columns of TOF_COLS / THM_COLS are the *_broken flags
        if (tof[:, -5:] == 1).all():
            has_tof[i] = 0.0
        if (thm[:, -5:] == 1).all():
            has_thm[i] = 0.0

    return X_imu, X_tof, X_thm, mask, has_tof, has_thm


def normalize_branch(X_train, *others, device="cpu"):
    """Z-score using training-fold statistics (same as cnn1d_v2), set NaN padding to 0."""
    mean = np.nanmean(X_train, axis=(0, 1))
    std = np.nanstd(X_train, axis=(0, 1))
    std = np.where(std < 1e-6, 1.0, std)

    out = []
    for X in (X_train, *others):
        X_norm = np.nan_to_num((X - mean) / std, nan=0.0)
        out.append(torch.from_numpy(X_norm.transpose(0, 2, 1)).to(device))
    return out

