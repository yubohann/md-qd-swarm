from __future__ import annotations

import numpy as np

from aerocity_method.runtime.hm3d_calibration_geometry import farthest_spread_indices


def test_farthest_spread_selection_is_deterministic_and_unique() -> None:
    points = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    first = farthest_spread_indices(points, count=3, seed=7)
    second = farthest_spread_indices(points, count=3, seed=7)
    assert np.array_equal(first, second)
    assert len(set(first.tolist())) == 3
