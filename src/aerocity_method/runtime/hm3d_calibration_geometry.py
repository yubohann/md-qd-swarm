"""Evaluator-side geometry helpers for target-free HM3D calibration."""

from __future__ import annotations

import numpy as np


def farthest_spread_indices(points: np.ndarray, *, count: int, seed: int) -> np.ndarray:
    """Select deterministic, geometry-only spread points from 3-D free space."""

    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3 or len(values) < 1:
        raise ValueError("points must be a non-empty (N, 3) array")
    if not np.all(np.isfinite(values)):
        raise ValueError("points must be finite")
    if not 1 <= count <= len(values):
        raise ValueError("count must be in [1, len(points)]")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    rng = np.random.default_rng(seed)
    first = int(rng.integers(0, len(values)))
    selected = [first]
    nearest_sq = np.sum((values - values[first]) ** 2, axis=1)
    for _ in range(1, count):
        index = int(np.argmax(nearest_sq))
        selected.append(index)
        nearest_sq = np.minimum(nearest_sq, np.sum((values - values[index]) ** 2, axis=1))
    return np.asarray(selected, dtype=np.int64)


__all__ = ["farthest_spread_indices"]
