from __future__ import annotations

import numpy as np
import pytest

from aerocity_method.evaluation.hm3d_safety import (
    ConservativeVoxelClearance,
    TimedPolyline,
    TimedStationary,
    assess_synchronized_separation,
    required_segment_sample_clearance_m,
)


def test_conservative_voxel_field_rejects_a_diagonal_nearby_obstacle() -> None:
    distance = np.full((5, 5, 5), 5.0, dtype=np.float64)
    distance[2, 2, 2] = 0.0
    field = ConservativeVoxelClearance(distance, (0.0, 0.0, 0.0), 1.0)
    assessment = field.assess((1.49, 1.49, 1.49))
    assert assessment.in_field_bounds
    assert assessment.admits(0.3) is False
    assert assessment.discretization_margin_m == pytest.approx(3.0**0.5)


def test_continuous_time_aligned_crossing_routes_are_rejected() -> None:
    assessment = assess_synchronized_separation(
        (
            TimedPolyline("uav0", ((0.0, 0.0, 1.0), (2.0, 0.0, 1.0)), 0.0, 2.0),
            TimedPolyline("uav1", ((1.0, -1.0, 1.0), (1.0, 1.0, 1.0)), 0.0, 2.0),
        ),
        minimum_separation_m=0.5,
    )
    assert assessment.admitted is False
    assert assessment.minimum_separation_m == pytest.approx(0.0)
    assert assessment.minimum_time_s == pytest.approx(1.0)


def test_same_geometry_at_nonoverlapping_times_remains_admissible() -> None:
    assessment = assess_synchronized_separation(
        (
            TimedPolyline("uav0", ((0.0, 0.0, 1.0), (2.0, 0.0, 1.0)), 0.0, 1.0),
            TimedPolyline("uav1", ((1.0, -1.0, 1.0), (1.0, 1.0, 1.0)), 2.0, 3.0),
        ),
        minimum_separation_m=0.5,
    )
    assert assessment.admitted is True
    assert assessment.minimum_separation_m == pytest.approx(1.0)


def test_moving_route_is_checked_against_a_stationary_relay() -> None:
    assessment = assess_synchronized_separation(
        (
            TimedPolyline("uav0", ((0.0, 0.0, 1.0), (2.0, 0.0, 1.0)), 0.0, 2.0),
            TimedStationary("uav1", (1.0, 0.2, 1.0), 0.0, 2.0),
        ),
        minimum_separation_m=0.5,
    )
    assert assessment.admitted is False
    assert assessment.minimum_separation_m == pytest.approx(0.2)
    assert assessment.minimum_time_s == pytest.approx(1.0)


def test_segment_sampling_threshold_preserves_continuous_clearance() -> None:
    assert required_segment_sample_clearance_m(0.45, 0.15) == pytest.approx(0.525)
    assert required_segment_sample_clearance_m(0.30, 0.15) == pytest.approx(0.375)


@pytest.mark.parametrize("required, spacing", [(float("nan"), 0.1), (0.1, 0.0)])
def test_segment_sampling_threshold_rejects_invalid_inputs(required: float, spacing: float) -> None:
    with pytest.raises(ValueError):
        required_segment_sample_clearance_m(required, spacing)
