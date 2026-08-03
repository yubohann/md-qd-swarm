"""Evaluator-only geometry helpers for target-free HM3D exploration.

The routines in this module operate on frozen evaluation geometry after a
physical sparse-range ray has been produced.  They are deliberately not
candidate-generator, QD, or policy inputs.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np


def farthest_spread_indices(points: np.ndarray, *, count: int, seed: int) -> np.ndarray:
    """Select deterministic geometry-only probe positions for a P03 audit."""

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


def evaluator_free_indices_from_range_ray(
    *,
    origin_m: Sequence[float],
    direction: Sequence[float],
    hit_distance_m: float,
    free_component: Any,
    grid_origin_m: Sequence[float],
    resolution_m: float,
) -> set[tuple[int, int, int]]:
    """Score only free cells traversed by a real public ray.

    The terminal hit cell remains occupied.  This function is evaluator-only:
    callers must supply a physical ray receipt before it can be used.
    """

    if resolution_m <= 0.0 or not math.isfinite(resolution_m):
        raise ValueError("resolution_m must be finite and positive")
    if hit_distance_m <= 0.0 or not math.isfinite(hit_distance_m):
        raise ValueError("hit_distance_m must be finite and positive")
    origin = np.asarray(origin_m, dtype=np.float64)
    ray = np.asarray(direction, dtype=np.float64)
    grid_origin = np.asarray(grid_origin_m, dtype=np.float64)
    component = np.asarray(free_component, dtype=bool)
    if origin.shape != (3,) or ray.shape != (3,) or grid_origin.shape != (3,):
        raise ValueError("origin, direction, and grid origin must be 3D")
    if component.ndim != 3 or not np.all(np.isfinite(origin)) or not np.all(np.isfinite(ray)):
        raise ValueError("invalid evaluator ray or free-flight component")
    norm = float(np.linalg.norm(ray))
    if norm <= 1.0e-12:
        raise ValueError("direction must be non-zero")
    unit = ray / norm
    # A physical hit occupies the final voxel.  Stop half a voxel earlier to
    # avoid falsely awarding that terminal surface as explored free volume.
    free_length = max(0.0, hit_distance_m - resolution_m * 0.5)
    steps = max(1, int(math.ceil(free_length / (resolution_m * 0.5))))
    shape = np.asarray(component.shape, dtype=np.int64)
    output: set[tuple[int, int, int]] = set()
    for step in range(steps + 1):
        point = origin + unit * (free_length * step / steps)
        index = np.rint((point - grid_origin) / resolution_m).astype(np.int64)
        if np.any(index < 0) or np.any(index >= shape):
            continue
        key = tuple(int(value) for value in index)
        if component[key]:
            output.add(key)
    return output


__all__ = ["evaluator_free_indices_from_range_ray", "farthest_spread_indices"]
