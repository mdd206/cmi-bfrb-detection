"""Build sequence-level IMU tabular feature table (one row per sequence_id).

Input:
    data/processed/train.parquet (output of src/preprocess.py)
Output:
    data/processed/imu_tabular.parquet (one row per sequence_id, zero NaN/Inf)
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

# Logical feature groups so downstream models (RF, GB, Logistic) can run ablations cleanly
BASE_ACC_GRAV_COLS = [
    "lin_acc_x", "lin_acc_y", "lin_acc_z", "lin_acc_mag",
    "grav_x", "grav_y", "grav_z",
]
ANGVEL_COLS = ["angvel_x", "angvel_y", "angvel_z", "angvel_mag"]
ACC_EXTRA_COLS = [
    "acc_x", "acc_y", "acc_z",
    "acc_mag", "acc_pitch", "acc_roll",
    "acc_jerk", "acc_mag_roll_mean_5", "acc_mag_roll_std_5", "acc_dyn_mag",
]
ROT_RAW_COLS = ["rot_w", "rot_x", "rot_y", "rot_z"]
ROT_EULER_COLS = ["rot_roll", "rot_pitch", "rot_yaw", "rot_ang_vel"]

ALL_STEP_COLS = BASE_ACC_GRAV_COLS + ANGVEL_COLS + ACC_EXTRA_COLS + ROT_RAW_COLS + ROT_EULER_COLS

# Channels used for detailed tail-window (Gesture phase) dynamics and cross-axis structure
TAIL_DETAIL_COLS = BASE_ACC_GRAV_COLS + ANGVEL_COLS + [
    "acc_mag", "acc_pitch", "acc_roll", "acc_jerk", "acc_mag_roll_std_5", "acc_dyn_mag",
    "rot_roll", "rot_pitch", "rot_yaw", "rot_ang_vel",
]
OSC_COLS = [
    "lin_acc_x", "lin_acc_y", "lin_acc_z",
    "angvel_x", "angvel_y", "angvel_z",
]
FFT_COLS = ["angvel_mag", "lin_acc_mag", "acc_dyn_mag"]
CORR_PAIRS = [
    ("angvel_x", "angvel_y"),
    ("angvel_x", "angvel_z"),
    ("angvel_y", "angvel_z"),
    ("lin_acc_x", "lin_acc_y"),
    ("lin_acc_x", "lin_acc_z"),
    ("lin_acc_y", "lin_acc_z"),
    ("grav_x", "grav_y"),
    ("grav_x", "grav_z"),
    ("grav_y", "grav_z"),
    ("angvel_mag", "lin_acc_mag"),
]

TAIL_LEN = 32  # Median Gesture phase is 31 steps when present.
END_LEN = 16


def _agg_window(df, cols, prefix):
    """Compute basic distribution statistics per sequence_id for a given window DataFrame."""
    grp = df.groupby("sequence_id", sort=False)[cols]
    mean = grp.mean().add_prefix(f"{prefix}_mean_")
    std = grp.std(ddof=0).fillna(0.0).add_prefix(f"{prefix}_std_")
    q25 = grp.quantile(0.25).add_prefix(f"{prefix}_q25_")
    q50 = grp.quantile(0.50).add_prefix(f"{prefix}_q50_")
    q75 = grp.quantile(0.75).add_prefix(f"{prefix}_q75_")
    vmin = grp.min().add_prefix(f"{prefix}_min_")
    vmax = grp.max().add_prefix(f"{prefix}_max_")
    iqr = pd.DataFrame(
        q75.to_numpy() - q25.to_numpy(),
        index=mean.index,
        columns=[f"{prefix}_iqr_{c}" for c in cols],
    )
    return pd.concat([mean, std, vmin, q25, q50, q75, vmax, iqr], axis=1)


def _compute_tail_dynamics(tail_df, seq_ids):
    """Compute oscillation, spectral energy, axis energy ratio, and correlation features on tail32."""
    rows = {}
    col_idx = {c: i for i, c in enumerate(TAIL_DETAIL_COLS)}
    arr_all = tail_df[TAIL_DETAIL_COLS].to_numpy(dtype=np.float64)
    sids = tail_df["sequence_id"].to_numpy()

    # Locate contiguous sequence boundaries (tail_df is sorted by sequence_id, sequence_counter)
    change = np.flatnonzero(sids[1:] != sids[:-1]) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(sids)]])

    n_seq = len(starts)
    out_sids = sids[starts]

    # Pre-allocate arrays for speed
    zcr_feats = {f"tail32_zcr_{c}": np.zeros(n_seq, dtype=np.float32) for c in OSC_COLS}
    fft_feats = {}
    for c in FFT_COLS:
        fft_feats[f"tail32_fft_domfreq_{c}"] = np.zeros(n_seq, dtype=np.float32)
        fft_feats[f"tail32_fft_low_{c}"] = np.zeros(n_seq, dtype=np.float32)
        fft_feats[f"tail32_fft_mid_{c}"] = np.zeros(n_seq, dtype=np.float32)
        fft_feats[f"tail32_fft_high_{c}"] = np.zeros(n_seq, dtype=np.float32)

    ratio_feats = {}
    for grp_name, axes in [("angvel", ["angvel_x", "angvel_y", "angvel_z"]),
                           ("lin_acc", ["lin_acc_x", "lin_acc_y", "lin_acc_z"])]:
        for ax in axes:
            ratio_feats[f"tail32_eratio_{ax}"] = np.zeros(n_seq, dtype=np.float32)

    corr_feats = {f"tail32_corr_{a}_{b}": np.zeros(n_seq, dtype=np.float32) for a, b in CORR_PAIRS}

    for i in range(n_seq):
        seg = arr_all[starts[i] : ends[i]]
        n = len(seg)
        if n < 3:
            continue

        # Zero-crossing rate (centered around segment mean) measures oscillation rhythm
        for c in OSC_COLS:
            x = seg[:, col_idx[c]]
            xc = x - x.mean()
            zcr_feats[f"tail32_zcr_{c}"][i] = np.mean(xc[1:] * xc[:-1] < 0)

        # Spectral energy bands and dominant normalized frequency on detrended tail signal
        for c in FFT_COLS:
            x = seg[:, col_idx[c]]
            xc = x - x.mean()
            spec = np.abs(np.fft.rfft(xc)) ** 2
            # Exclude DC bin (index 0)
            ac = spec[1:]
            total = ac.sum()
            if total > 1e-12 and len(ac) >= 3:
                freqs = np.fft.rfftfreq(n)[1:]
                fft_feats[f"tail32_fft_domfreq_{c}"][i] = freqs[np.argmax(ac)]
                n_bins = len(ac)
                b1 = max(1, n_bins // 3)
                b2 = max(b1 + 1, (2 * n_bins) // 3)
                fft_feats[f"tail32_fft_low_{c}"][i] = ac[:b1].sum() / total
                fft_feats[f"tail32_fft_mid_{c}"][i] = ac[b1:b2].sum() / total
                fft_feats[f"tail32_fft_high_{c}"][i] = ac[b2:].sum() / total

        # Axis energy share (which axis dominates wrist rotation / linear acceleration)
        for grp_name, axes in [("angvel", ["angvel_x", "angvel_y", "angvel_z"]),
                               ("lin_acc", ["lin_acc_x", "lin_acc_y", "lin_acc_z"])]:
            energies = np.array([np.mean(seg[:, col_idx[ax]] ** 2) for ax in axes])
            tot_e = energies.sum()
            if tot_e > 1e-12:
                for ax, e in zip(axes, energies):
                    ratio_feats[f"tail32_eratio_{ax}"][i] = e / tot_e

        # Pairwise axis correlations capture 3D motion coupling
        for a, b in CORR_PAIRS:
            xa = seg[:, col_idx[a]]
            xb = seg[:, col_idx[b]]
            sa, sb = xa.std(), xb.std()
            if sa > 1e-8 and sb > 1e-8:
                corr_feats[f"tail32_corr_{a}_{b}"][i] = np.mean(
                    (xa - xa.mean()) * (xb - xb.mean())
                ) / (sa * sb)

    rows.update(zcr_feats)
    rows.update(fft_feats)
    rows.update(ratio_feats)
    rows.update(corr_feats)
    dyn_df = pd.DataFrame(rows, index=pd.Index(out_sids, name="sequence_id"))
    return dyn_df.reindex(seq_ids)


def build_imu_table(df):
    """Aggregate per-step cleaned + engineered IMU data into one row per sequence_id.

    Works on train or test data (never uses phase, behavior, orientation, sequence_type, gesture).
    """
    needed = ["sequence_id", "sequence_counter", "rot_missing"] + [
        c for c in ALL_STEP_COLS if c != "lin_acc_mag"
    ]
    work = df[needed].sort_values(["sequence_id", "sequence_counter"], kind="mergesort").copy()
    work["lin_acc_mag"] = np.sqrt(
        work["lin_acc_x"] ** 2 + work["lin_acc_y"] ** 2 + work["lin_acc_z"] ** 2
    )

    # Sequence-level metadata available in both train and test
    meta = work.groupby("sequence_id", sort=False).agg(
        seq_len=("sequence_counter", "size"),
        rot_missing=("rot_missing", "max"),
    )
    seq_ids = meta.index

    # Step position counted from the end of each sequence (0 = last step)
    rev_pos = work.groupby("sequence_id", sort=False).cumcount(ascending=False)
    tail32 = work[rev_pos < TAIL_LEN]
    tail16 = work[rev_pos < END_LEN]
    # Short sequences have an empty head, so the shift below defaults to zero.
    head = work[rev_pos >= TAIL_LEN]

    # 1. Full-sequence summary statistics
    full_stats = _agg_window(work, ALL_STEP_COLS, "full")

    # 2. Last-32-step window (Gesture phase is at the end when present)
    tail32_stats = _agg_window(tail32, TAIL_DETAIL_COLS, "tail32")

    # 3. Last-16-step mean and std (core end-of-gesture focus)
    t16_grp = tail16.groupby("sequence_id", sort=False)[BASE_ACC_GRAV_COLS + ANGVEL_COLS]
    tail16_stats = pd.concat(
        [
            t16_grp.mean().add_prefix("tail16_mean_"),
            t16_grp.std(ddof=0).fillna(0.0).add_prefix("tail16_std_"),
        ],
        axis=1,
    )

    # 4. Shift from transition/head to gesture/tail (captures posture change approaching target)
    shift_cols = BASE_ACC_GRAV_COLS + ANGVEL_COLS + ["acc_pitch", "acc_roll", "acc_dyn_mag"]
    head_mean = head.groupby("sequence_id", sort=False)[shift_cols].mean().reindex(seq_ids)
    tail_mean = tail32.groupby("sequence_id", sort=False)[shift_cols].mean().reindex(seq_ids)
    # If sequence <= 32 steps (no head rows), shift is 0
    delta_stats = (tail_mean - head_mean).fillna(0.0).add_prefix("delta_tail_head_")

    # 5. Oscillation, spectral, axis-energy ratio, and correlation features on tail32
    tail_dyn = _compute_tail_dynamics(tail32, seq_ids)

    table = pd.concat(
        [meta, full_stats, tail32_stats, tail16_stats, delta_stats, tail_dyn], axis=1
    )
    if not np.isfinite(table.to_numpy()).all():
        raise ValueError("Unexpected NaN or infinity in the IMU features")

    # Cast numeric feature columns to float32 to keep the parquet compact and fast
    for c in table.columns:
        if c not in ("seq_len", "rot_missing"):
            table[c] = table[c].astype(np.float32)
    table["seq_len"] = table["seq_len"].astype(np.int32)
    table["rot_missing"] = table["rot_missing"].astype(np.int8)

    return table.copy().reset_index()


def main():
    in_path = ROOT / "data" / "processed" / "train.parquet"
    out_path = ROOT / "data" / "processed" / "imu_tabular.parquet"

    needed = ["sequence_id", "sequence_counter", "rot_missing"] + [
        c for c in ALL_STEP_COLS if c != "lin_acc_mag"
    ]
    df = pd.read_parquet(in_path, columns=needed)
    table = build_imu_table(df)

    assert table["sequence_id"].is_unique, "Duplicate sequence_id in output table!"
    assert np.isfinite(table.drop(columns="sequence_id")).all().all(), "Non-finite IMU feature!"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out_path, index=False)
    print(f"Saved {out_path} | shape: {table.shape}")


if __name__ == "__main__":
    main()
