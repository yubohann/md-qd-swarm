"""Unit checks for deterministic, environment-side P07 start candidates."""

from __future__ import annotations

import numpy as np
import pytest

from aerocity_method.runtime.hm3d_start_resets import select_local_spread_positions


def test_local_spread_positions_are_deterministic_and_separated() -> None:
    x_axis, y_axis, z_axis = np.meshgrid(
        np.arange(5, dtype=np.float64),
        np.arange(5, dtype=np.float64),
        np.arange(2, dtype=np.float64),
        indexing="ij",
    )
    points = np.column_stack((x_axis.ravel(), y_axis.ravel(), z_axis.ravel()))

    first = select_local_spread_positions(
        points,
        count=12,
        seed=20260803,
        cluster_radius_m=3.5,
        minimum_separation_m=0.75,
    )
    second = select_local_spread_positions(
        points,
        count=12,
        seed=20260803,
        cluster_radius_m=3.5,
        minimum_separation_m=0.75,
    )

    assert np.array_equal(first, second)
    assert len(first) == 12
    distances = np.linalg.norm(first[:, None, :] - first[None, :, :], axis=2)
    assert np.all(distances[np.triu_indices(len(first), k=1)] >= 0.75)


def test_local_spread_positions_reject_an_impossible_cluster() -> None:
    points = np.asarray([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.0, 0.0]])

    with pytest.raises(ValueError, match="no local collision-admitted cluster"):
        select_local_spread_positions(
            points,
            count=3,
            seed=1,
            cluster_radius_m=1.0,
            minimum_separation_m=0.75,
        )
