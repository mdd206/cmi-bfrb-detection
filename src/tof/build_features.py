"""Build the sequence-level ToF/thermal feature table (one row per sequence_id).

Input:
    data/processed/train.parquet (output of src/preprocess.py)
Output:
    data/processed/tof_tabular.parquet
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

# Per-step features from src/features_tof.py.
# Absolute temperature thm_1..5 is left out: its baseline differs a lot between subjects,
# the change from the start of the sequence (thm_*_delta) is used instead.
THM_STEP_COLS = [f"thm_{i}_delta" for i in range(1, 6)] + [
    "thm_delta_mean", "thm_delta_std", "thm_delta_max", "thm_delta_min",
    "thm_123_vs_45_delta", "thm_delta_diff",
]
TOF_STEP_COLS = [
    f"tof_{i}_{s}"
    for s in ["active", "mean", "std", "min", "max", "lr_diff", "tb_diff"]
    for i in range(1, 6)
] + [
    "tof_active_mean", "tof_active_std", "tof_mean_dist_all", "tof_min_dist_all",
    "tof_5_vs_1234_active", "tof_5_vs_3_mean", "tof_min_dist_diff",
]
STEP_COLS = THM_STEP_COLS + TOF_STEP_COLS
BROKEN_COLS = [f"thm_{i}_broken" for i in range(1, 6)] + [f"tof_{i}_broken" for i in range(1, 6)]

TAIL_LEN = 32  # Gesture phase always ends the sequence (median 31 steps), same as the IMU table


def window_stats(df, prefix):
    """Mean, std, min, max of every step feature for each sequence."""
    grp = df.groupby("sequence_id", sort=False)[STEP_COLS]
    return pd.concat(
        [
            grp.mean().add_prefix(f"{prefix}_mean_"),
            grp.std(ddof=0).add_prefix(f"{prefix}_std_"),
            grp.min().add_prefix(f"{prefix}_min_"),
            grp.max().add_prefix(f"{prefix}_max_"),
        ],
        axis=1,
    )


def build_tof_table(df):
    """One row per sequence_id from the per-step ToF/thermal features (train or test)."""
    df = df.sort_values(["sequence_id", "sequence_counter"], kind="mergesort")

    # Share of steps where each sensor was broken (1.0 = broken for the whole sequence)
    broken = df.groupby("sequence_id", sort=False)[BROKEN_COLS].mean().add_suffix("_frac")
    seq_ids = broken.index

    # Step position counted from the end of each sequence (0 = last step)
    rev_pos = df.groupby("sequence_id", sort=False).cumcount(ascending=False)
    tail = df[rev_pos < TAIL_LEN]
    head = df[rev_pos >= TAIL_LEN]

    full_stats = window_stats(df, "full")
    tail_stats = window_stats(tail, "tail32")

    # Change from the start of the sequence to the gesture part (hand moving to the target)
    # Sequences with at most 32 steps have no head part, their change is set to 0
    head_mean = head.groupby("sequence_id", sort=False)[STEP_COLS].mean().reindex(seq_ids)
    tail_mean = tail.groupby("sequence_id", sort=False)[STEP_COLS].mean()
    delta = (tail_mean - head_mean).fillna(0.0).add_prefix("delta_tail_head_")

    table = pd.concat([broken, full_stats, tail_stats, delta], axis=1).astype(np.float32)
    return table.reset_index()


def main():
    in_path = ROOT / "data" / "processed" / "train.parquet"
    out_path = ROOT / "data" / "processed" / "tof_tabular.parquet"

    df = pd.read_parquet(in_path, columns=["sequence_id", "sequence_counter"] + BROKEN_COLS + STEP_COLS)
    table = build_tof_table(df)
    table.to_parquet(out_path, index=False)

    assert table["sequence_id"].is_unique, "Duplicate sequence_id in output table"
    assert table.isna().sum().sum() == 0, "NaN found in output table"
    print(f"Saved {out_path} | shape: {table.shape}")


if __name__ == "__main__":
    main()
