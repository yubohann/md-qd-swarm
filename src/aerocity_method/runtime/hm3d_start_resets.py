"""Deterministic environment-side initial-state selection for HM3D P07."""

from __future__ import annotations

import numpy as np

P07_START_RESET_SCHEMA_VERSION = "hm3d-p07-start-reset-candidates-v1"


def select_local_spread_positions(
    points: np.ndarray,
    *,
    count: int,
    seed: int,
    cluster_radius_m: float,
    minimum_separation_m: float,
) -> np.ndarray:
    """Select one deterministic, separated local reset candidate cluster.

    The caller supplies evaluator-side, collision-admitted free-space points.
    The returned positions define an environment reset distribution, never a
    policy feature, frontier, or evaluator denominator.  A later PhysX worker
    must still verify the selected fleet's actual range/LOS connectivity.
    """

    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3 or not len(values):
        raise ValueError("points must be a non-empty (N, 3) array")
    if not np.all(np.isfinite(values)):
        raise ValueError("points must be finite")
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ValueError("count must be a positive integer")
    if count > len(values):
        raise ValueError("points contain fewer positions than requested")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if cluster_radius_m <= 0.0 or minimum_separation_m <= 0.0:
        raise ValueError("cluster radius and separation must be positive")
    if minimum_separation_m > 2.0 * cluster_radius_m:
        raise ValueError("minimum separation exceeds the local cluster diameter")

    generator = np.random.default_rng(seed)
    for anchor_index in generator.permutation(len(values)):
        anchor = values[int(anchor_index)]
        distances = np.linalg.norm(values - anchor, axis=1)
        local_indices = np.flatnonzero(distances <= cluster_radius_m + 1.0e-12)
        if len(local_indices) < count:
            continue
        selected = [int(anchor_index)]
        remaining = [int(index) for index in local_indices if int(index) != int(anchor_index)]
        while remaining and len(selected) < count:
            selected_points = values[np.asarray(selected, dtype=np.int64)]
            next_index = max(
                remaining,
                key=lambda index: (
                    float(np.min(np.sum((values[index] - selected_points) ** 2, axis=1))),
                    -index,
                ),
            )
            nearest = float(np.min(np.linalg.norm(values[next_index] - selected_points, axis=1)))
            if nearest < minimum_separation_m - 1.0e-12:
                break
            selected.append(next_index)
            remaining.remove(next_index)
        if len(selected) == count:
            return values[np.asarray(selected, dtype=np.int64)].copy()
    raise ValueError(
        "no local collision-admitted cluster satisfies the requested count and separation"
    )


__all__ = ["P07_START_RESET_SCHEMA_VERSION", "select_local_spread_positions"]
