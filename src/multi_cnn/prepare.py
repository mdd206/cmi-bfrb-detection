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
TOF_FEAT_COLS = [
    f"tof_{i}_{s}"
    for s in ["active", "mean", "std", "min", "max", "lr_diff", "tb_diff"]
    for i in range(1, 6)
] + [
    "tof_active_mean", "tof_active_std", "tof_mean_dist_all", "tof_min_dist_all",
    "tof_5_vs_1234_active", "tof_5_vs_3_mean", "tof_min_dist_diff",
] + TOF_BROKEN_COLS
TOF_PIXEL_COLS = [f"tof_{i}_v{p}" for i in range(1, 6) for p in range(64)]
TOF_RAW_COLS = TOF_PIXEL_COLS + TOF_BROKEN_COLS
TOF_COLS = TOF_FEAT_COLS
NO_OBJECT_DIST = 255.0

THM_BROKEN_COLS = [f"thm_{i}_broken" for i in range(1, 6)]
THM_COLS = [f"thm_{i}_delta" for i in range(1, 6)] + [
    "thm_delta_mean", "thm_delta_std", "thm_delta_max", "thm_delta_min",
    "thm_123_vs_45_delta", "thm_delta_diff",
] + THM_BROKEN_COLS


def get_tof_cols(tof_mode="feat"):
    if tof_mode == "feat":
        return TOF_FEAT_COLS
    if tof_mode in ("raw", "raw2d"):
        return TOF_RAW_COLS
    raise ValueError(f"Unknown tof_mode: {tof_mode}")


def load_processed(root, tof_mode="feat"):
    """Read processed per-step features and add 3-axis linear acceleration jerk."""
    tof_cols = get_tof_cols(tof_mode)
    parquet_cols = (
        ["sequence_id", "sequence_counter"]
        + [c for c in IMU_COLS if c not in JERK_COLS]
        + tof_cols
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


def make_padded_multi(df, sequence_ids, max_len=128, tof_mode="feat"):
    """Keep the last max_len steps and left-pad for all 3 sensor groups.

    For tof_mode="raw2d", the 320 ToF pixel distances (0..255 mm) are converted to
    proximity (255 - d) / 255 in [0, 1] with broken sensors and padding set to 0.0.

    Returns:
        X_imu   : (N, max_len, 14)       float32
        X_tof   : (N, max_len, 47 | 325) float32 (feat=47 engineered, raw/raw2d=320 pixels + 5 broken)
        X_thm   : (N, max_len, 16)       float32
        mask    : (N, 1, max_len)        float32 (1.0 on real steps, 0.0 on left-padded steps)
        has_tof : (N,)                   float32 (0.0 if all 5 ToF sensors are broken throughout)
        has_thm : (N,)                   float32 (0.0 if all 5 THM sensors are broken throughout)
    """
    tof_cols = get_tof_cols(tof_mode)
    n = len(sequence_ids)
    X_imu = np.full((n, max_len, len(IMU_COLS)), np.nan, dtype=np.float32)
    tof_pad = 0.0 if tof_mode == "raw2d" else np.nan
    X_tof = np.full((n, max_len, len(tof_cols)), tof_pad, dtype=np.float32)
    X_thm = np.full((n, max_len, len(THM_COLS)), np.nan, dtype=np.float32)
    mask = np.zeros((n, 1, max_len), dtype=np.float32)
    has_tof = np.ones(n, dtype=np.float32)
    has_thm = np.ones(n, dtype=np.float32)

    sids = df["sequence_id"].to_numpy()
    change = np.flatnonzero(sids[1:] != sids[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [len(sids)]))
    bounds = {sids[s]: (int(s), int(e)) for s, e in zip(starts, ends)}

    imu_all = df[IMU_COLS].to_numpy(dtype=np.float32, copy=False)
    tof_all = df[tof_cols].to_numpy(dtype=np.float32, copy=False)
    thm_all = df[THM_COLS].to_numpy(dtype=np.float32, copy=False)

    for i, sid in enumerate(sequence_ids):
        s, e = bounds[sid]
        if e - s > max_len:
            s = e - max_len
        imu = imu_all[s:e]
        tof = tof_all[s:e]
        thm = thm_all[s:e]
        start = max_len - len(imu)
        X_imu[i, start:] = imu
        if tof_mode == "raw2d":
            brk = tof[:, -5:]
            prox = np.nan_to_num(tof[:, :320], nan=NO_OBJECT_DIST)
            prox = np.clip((NO_OBJECT_DIST - prox) / NO_OBJECT_DIST, 0.0, 1.0)
            prox = (prox.reshape(len(tof), 5, 64) * (1.0 - brk)[:, :, None]).reshape(len(tof), 320)
            X_tof[i, start:, :320] = prox
            X_tof[i, start:, 320:] = brk
        else:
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
    mean = np.nanmean(X_train, axis=(0, 1)).astype(np.float32)
    std = np.nanstd(X_train, axis=(0, 1)).astype(np.float32)
    std = np.where(std < 1e-6, np.float32(1.0), std)

    out = []
    for X in (X_train, *others):
        X_norm = np.nan_to_num((X - mean) / std, nan=0.0).astype(np.float32, copy=False)
        out.append(torch.from_numpy(np.ascontiguousarray(X_norm.transpose(0, 2, 1))).to(device))
    return out


def to_branch_tensors(*arrays, device="cpu"):
    """Convert already-scaled (N, T, C) arrays to (N, C, T) tensors without z-scoring."""
    return [
        torch.from_numpy(np.ascontiguousarray(X.transpose(0, 2, 1))).to(device)
        for X in arrays
    ]

