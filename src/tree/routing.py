"""Tree sensor availability and probability selection, one row per sequence."""

import numpy as np

BROKEN_COLS = [f"{sensor}_{i}_broken_frac" for sensor in ("thm", "tof") for i in range(1, 6)]


def missing_all(tof):
    """Only fall back when every auxiliary sensor is broken at every step."""
    flags = tof[BROKEN_COLS].to_numpy(dtype=float)
    if not (np.isfinite(flags) & (flags >= 0) & (flags <= 1)).all():
        raise ValueError("Expected sensor failure fractions in [0, 1]")
    return (flags == 1).all(axis=1)


def route_probabilities(tof, imu_probs, full_probs):
    """Inputs must share row order, and both probability arrays must share class order."""
    if imu_probs.ndim != 2 or imu_probs.shape != full_probs.shape or len(tof) != len(imu_probs):
        raise ValueError("Incompatible sequence or class counts")
    return np.where(missing_all(tof)[:, None], imu_probs, full_probs)
