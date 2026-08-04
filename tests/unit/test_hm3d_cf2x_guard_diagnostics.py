from __future__ import annotations

import math

import pytest
import torch

from aerocity_method.runtime.hm3d_cf2x_execution import (
    CF2X_MAX_FEEDBACK_ACCELERATION_MPS2,
    CF2X_MAX_REFERENCE_ACCELERATION_MPS2,
    CF2X_MAX_REFERENCE_SPEED_MPS,
    FLIGHT_CLEARANCE_M,
    PLANNED_CONTINUOUS_CLEARANCE_M,
    REQUIRED_ROUTE_SAMPLE_CLEARANCE_M,
    REQUIRED_TERMINAL_CLEARANCE_M,
    _clear_static_collision_los,
    _controller_tracking_profile,
    _desired_rotation_from_force_and_yaw,
    _first_static_scene_hit,
    _line_guard,
    _minimum_time_line_reference,
    _observation_failure_reason,
    _observation_source_identity,
    _raycast_guard_diagnostic,
    _routed_guard,
    _scheduled_observation_completed,
    _so3_attitude_error,
    _waypoint_reached,
)


class _Clearance:
    def admits_many(self, points, required_clearance_m):
        del required_clearance_m
        return tuple(True for _ in points)

    def exact_static_distances_m(self, points):
        return tuple(1.25 for _ in points)


def test_observation_uses_absolute_decision_boundary_after_early_arrival() -> None:
    assert not _scheduled_observation_completed(
        timestamp_s=6.0,
        planned_end_s=8.0,
        actual_start_s=4.0,
        minimum_dwell_s=1.0,
        final_physics_timestamp_s=8.0,
    )
    assert _scheduled_observation_completed(
        timestamp_s=8.0,
        planned_end_s=8.0,
        actual_start_s=4.0,
        minimum_dwell_s=1.0,
        final_physics_timestamp_s=8.0,
    )


def test_observation_does_not_claim_unsimulated_substep_or_short_dwell() -> None:
    assert _scheduled_observation_completed(
        timestamp_s=7.991666666666666,
        planned_end_s=8.0,
        actual_start_s=6.0,
        minimum_dwell_s=1.0,
        final_physics_timestamp_s=7.991666666666666,
    )
    assert not _scheduled_observation_completed(
        timestamp_s=7.991666666666666,
        planned_end_s=8.0,
        actual_start_s=7.5,
        minimum_dwell_s=1.0,
        final_physics_timestamp_s=7.991666666666666,
    )


def test_intermediate_waypoint_allows_nonzero_speed_but_terminal_requires_settle() -> None:
    assert _waypoint_reached(
        error_m=0.05,
        speed_mps=0.8,
        is_final=False,
        arrival_tolerance_m=0.1,
    )
    assert not _waypoint_reached(
        error_m=0.05,
        speed_mps=0.8,
        is_final=True,
        arrival_tolerance_m=0.1,
    )
    assert _waypoint_reached(
        error_m=0.05,
        speed_mps=0.2,
        is_final=True,
        arrival_tolerance_m=0.1,
    )


def test_short_line_reference_accelerates_then_stops_at_the_endpoint() -> None:
    start = (0.0, 0.0, 0.0)
    end = (0.4, 0.0, 0.0)
    beginning = _minimum_time_line_reference(start, end, 0.0)
    midpoint = _minimum_time_line_reference(start, end, beginning.duration_s / 2.0)
    finished = _minimum_time_line_reference(start, end, beginning.duration_s)

    assert beginning.acceleration_mps2 == pytest.approx((0.8, 0.0, 0.0))
    assert midpoint.position_m == pytest.approx((0.2, 0.0, 0.0))
    assert midpoint.velocity_mps[0] == pytest.approx((0.4 * 0.8) ** 0.5)
    assert finished.position_m == pytest.approx(end)
    assert finished.velocity_mps == pytest.approx((0.0, 0.0, 0.0))
    assert finished.acceleration_mps2 == pytest.approx((0.0, 0.0, 0.0))


def test_long_line_reference_contains_a_speed_limited_cruise_phase() -> None:
    reference = _minimum_time_line_reference((0.0, 0.0, 0.0), (2.0, 0.0, 0.0), 1.5)

    assert reference.duration_s == pytest.approx(3.25)
    assert reference.position_m == pytest.approx((0.875, 0.0, 0.0))
    assert reference.velocity_mps == pytest.approx((1.0, 0.0, 0.0))
    assert reference.acceleration_mps2 == pytest.approx((0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="finite and non-negative"):
        _minimum_time_line_reference((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), -0.1)


def test_controller_profile_records_racer_scale_speed_and_acceleration() -> None:
    profile = _controller_tracking_profile()
    assert profile["speed_profile"] == "time-parameterized-trapezoid-so3-guarded-v5"
    assert profile["attitude_control"] == "force-rate-limited-yaw-so3-v2"
    assert profile["maximum_yaw_rate_deg_s"] == 10.0
    assert profile["maximum_reference_speed_mps"] == pytest.approx(1.0)
    assert profile["maximum_reference_acceleration_mps2"] == pytest.approx(0.8)
    assert profile["maximum_feedback_acceleration_mps2"] == pytest.approx(3.0)
    assert profile["position_error_gain_per_s2"] == pytest.approx(4.0)
    assert profile["velocity_error_gain_per_s"] == pytest.approx(7.0)
    assert CF2X_MAX_REFERENCE_SPEED_MPS == pytest.approx(1.0)
    assert CF2X_MAX_REFERENCE_ACCELERATION_MPS2 == pytest.approx(0.8)
    assert CF2X_MAX_FEEDBACK_ACCELERATION_MPS2 == pytest.approx(3.0)


def test_force_aligned_attitude_keeps_world_thrust_direction_across_yaw() -> None:
    force = torch.tensor(((1.0, 0.0, 9.81), (1.0, 0.0, 9.81)))
    yaw = torch.tensor((0.0, math.pi / 2.0))

    desired_rotation = _desired_rotation_from_force_and_yaw(force, yaw)

    assert desired_rotation[0, :, 2].tolist() == pytest.approx(
        desired_rotation[1, :, 2].tolist()
    )
    identity_error = _so3_attitude_error(desired_rotation, desired_rotation)
    torch.testing.assert_close(identity_error, torch.zeros_like(identity_error))


def test_observation_without_a_real_frame_keeps_identity_absent_and_records_failure() -> None:
    assert _observation_source_identity(
        None,
        episode_id="episode",
        agent_id="uav0",
    ) == (None, None, None)
    assert (
        _observation_failure_reason(
            completed=False,
            collided=True,
            out_of_bounds=False,
            source_id=None,
        )
        == "observation_collision"
    )
    assert (
        _observation_failure_reason(
            completed=True,
            collided=False,
            out_of_bounds=False,
            source_id=None,
        )
        == "observation_no_valid_range_frame"
    )


def test_observation_with_a_real_frame_preserves_complete_source_identity() -> None:
    assert _observation_source_identity(
        "range-frame-0",
        episode_id="episode",
        agent_id="uav0",
    ) == ("range-frame-0", "episode", "uav0")
    assert (
        _observation_failure_reason(
            completed=True,
            collided=False,
            out_of_bounds=False,
            source_id="range-frame-0",
        )
        == ""
    )


@pytest.mark.parametrize(
    ("agent_id", "collider", "expected"),
    (
        ("uav0", "/World/P07Agents/Env_0/Robot/body/collisions", "self_cf2x"),
        ("uav0", "/World/P07Agents/Env_2/Robot/body/collisions", "other_cf2x"),
        (
            "uav0",
            "/World/envs/env_1/P07Agents/Agent_0/Robot/body/collisions",
            "other_cf2x",
        ),
        ("uav0", "/World/HM3DCollision/mesh", "static_hm3d"),
        ("uav0", "/World/envs/env_1/HM3DCollision/mesh", "static_hm3d"),
        ("uav0", "/World/Unexpected/collider", "unknown_scene_prim"),
    ),
)
def test_raycast_guard_diagnostic_classifies_hit_prim(
    agent_id: str, collider: str, expected: str
) -> None:
    row = _raycast_guard_diagnostic(
        agent_id=agent_id,
        start=(0.0, 0.0, 0.0),
        end=(1.0, 0.0, 0.0),
        requested_distance_m=1.0,
        raycast_distance_m=0.95,
        hit={
            "hit": True,
            "distance": 0.03,
            "position": (0.03, 0.0, 0.0),
            "rigidBody": collider.rsplit("/", 1)[0],
            "collider": collider,
        },
    )

    assert row["hit_class"] == expected
    assert row["hit_prim_path"] == collider
    assert row["hit_distance_m"] == pytest.approx(0.03)
    assert row["hit_position_m"] == (0.03, 0.0, 0.0)
    assert "exact_static_start_clearance_m" not in row


def test_static_query_skips_cf2x_and_returns_later_hm3d_hit() -> None:
    class _Query:
        def __init__(self):
            self.calls = 0

        def raycast_closest(self, origin, direction, distance):
            del origin, direction, distance
            self.calls += 1
            if self.calls == 1:
                return {
                    "hit": True,
                    "distance": 0.07,
                    "position": (0.07, 0.0, 0.0),
                    "rigidBody": "/World/envs/env_1/P07Agents/Agent_1/Robot/body",
                    "collider": (
                        "/World/envs/env_1/P07Agents/Agent_1/Robot/body/collisions"
                    ),
                }
            return {
                "hit": True,
                "distance": 0.4,
                "position": (0.48, 0.0, 0.0),
                "rigidBody": "/World/envs/env_1/HM3DCollision/geometry",
                "collider": "/World/envs/env_1/HM3DCollision/geometry/mesh",
            }

    query = _Query()
    hit = _first_static_scene_hit(query, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0))

    assert hit is not None
    assert hit["distance"] == pytest.approx(0.48)
    assert hit["ignored_dynamic_hit_count"] == 1
    assert query.calls == 2


def test_static_los_ignores_only_cf2x_colliders() -> None:
    class _DynamicOnlyQuery:
        def __init__(self):
            self.calls = 0

        def raycast_closest(self, origin, direction, distance):
            del origin, direction, distance
            self.calls += 1
            if self.calls == 1:
                return {
                    "hit": True,
                    "distance": 0.07,
                    "rigidBody": "/World/P07Agents/Env_0/Robot/body",
                    "collider": "/World/P07Agents/Env_0/Robot/body/collisions",
                }
            return {"hit": False}

    assert _clear_static_collision_los(
        _DynamicOnlyQuery(), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)
    )


def test_line_guard_emits_static_evidence_after_skipping_self_cf2x() -> None:
    class _Query:
        def __init__(self):
            self.calls = 0

        def raycast_closest(self, origin, direction, distance):
            del origin, direction, distance
            self.calls += 1
            if self.calls == 1:
                return {
                    "hit": True,
                    "distance": 0.07,
                    "position": (0.07, 0.0, 0.0),
                    "rigidBody": "/World/P07Agents/Env_1/Robot/body",
                    "collider": "/World/P07Agents/Env_1/Robot/body/collisions",
                }
            return {
                "hit": True,
                "distance": 0.4,
                "position": (0.48, 0.0, 0.0),
                "rigidBody": "/World/HM3DCollision/geometry",
                "collider": "/World/HM3DCollision/geometry/mesh",
            }

    events = []
    guarded = _line_guard(
        _Query(),
        _Clearance(),
        "uav1",
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
        events.append,
    )

    assert guarded.legal is False
    assert guarded.reason == "segment_blocked"
    assert len(events) == 1
    assert events[0]["hit_class"] == "static_hm3d"
    assert events[0]["ignored_dynamic_hit_count"] == 1
    assert events[0]["segment_start_m"] == (0.0, 0.0, 0.0)
    assert events[0]["segment_end_m"] == (1.0, 0.0, 0.0)


def test_line_guard_accepts_route_when_only_hit_is_self_cf2x() -> None:
    class _Query:
        def __init__(self):
            self.calls = 0

        def raycast_closest(self, origin, direction, distance):
            del origin, direction, distance
            self.calls += 1
            if self.calls == 1:
                return {
                    "hit": True,
                    "distance": 0.07,
                    "rigidBody": "/World/P07Agents/Env_1/Robot/body",
                    "collider": "/World/P07Agents/Env_1/Robot/body/collisions",
                }
            return {"hit": False}

    guarded = _line_guard(
        _Query(),
        _Clearance(),
        "uav1",
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
    )

    assert guarded.legal is True


def test_short_horizon_guard_can_reject_without_private_reroute_search() -> None:
    class _StaticHitQuery:
        def __init__(self):
            self.calls = 0

        def raycast_closest(self, origin, direction, distance):
            del origin, direction, distance
            self.calls += 1
            return {
                "hit": True,
                "distance": 0.2,
                "position": (0.2, 0.0, 0.0),
                "rigidBody": "/World/HM3DCollision/geometry",
                "collider": "/World/HM3DCollision/geometry/mesh",
            }

    query = _StaticHitQuery()
    guarded = _routed_guard(
        query,
        _Clearance(),
        ((0.0, 1.0, 0.0), (1.0, 1.0, 0.0)),
        "uav0",
        ((0.0, 0.0, 0.0), (0.4, 0.0, 0.0)),
        allow_public_reroute=False,
    )

    assert guarded.legal is False
    assert guarded.reason == "segment_blocked"
    assert query.calls == 1


def test_exact_endpoints_do_not_receive_the_interior_sampling_reserve() -> None:
    class _NoHitQuery:
        @staticmethod
        def raycast_closest(origin, direction, distance):
            del origin, direction, distance
            return {"hit": False}

    class _ThresholdClearance:
        def __init__(self):
            self.requirements = []

        def admits_many(self, points, required_clearance_m):
            self.requirements.append((tuple(points), required_clearance_m))
            return tuple(True for _ in points)

    clearance = _ThresholdClearance()
    guarded = _line_guard(
        _NoHitQuery(),
        clearance,
        "uav0",
        ((0.0, 0.0, 0.0), (0.25, 0.0, 0.0)),
    )

    assert guarded.legal is True
    assert REQUIRED_TERMINAL_CLEARANCE_M == pytest.approx(PLANNED_CONTINUOUS_CLEARANCE_M)
    assert REQUIRED_ROUTE_SAMPLE_CLEARANCE_M > REQUIRED_TERMINAL_CLEARANCE_M
    assert clearance.requirements[0][1] == pytest.approx(FLIGHT_CLEARANCE_M)
    assert clearance.requirements[1][1] == pytest.approx(REQUIRED_TERMINAL_CLEARANCE_M)
    assert clearance.requirements[2][1] == pytest.approx(REQUIRED_ROUTE_SAMPLE_CLEARANCE_M)


def test_stationary_hold_uses_exact_endpoint_clearance_without_a_raycast() -> None:
    class _Query:
        @staticmethod
        def raycast_closest(origin, direction, distance):
            del origin, direction, distance
            raise AssertionError("a stationary hold must not issue a zero-length raycast")

    guarded = _line_guard(
        _Query(),
        _Clearance(),
        "uav0",
        ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    )

    assert guarded.legal is True
    assert guarded.reason == "stationary_hold"


def test_stationary_hold_accepts_measured_pose_inside_planning_reserve() -> None:
    class _Query:
        @staticmethod
        def raycast_closest(origin, direction, distance):
            del origin, direction, distance
            raise AssertionError("a stationary hold must not issue a zero-length raycast")

    class _MeasuredClearance:
        def __init__(self, distance_m: float):
            self.distance_m = distance_m
            self.requirements: list[float] = []

        def admits_many(self, points, required_clearance_m):
            self.requirements.append(required_clearance_m)
            return tuple(self.distance_m >= required_clearance_m for _ in points)

    safe = _MeasuredClearance(0.35)
    unsafe = _MeasuredClearance(0.29)
    safe_hold = _line_guard(
        _Query(), safe, "uav0", ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    )
    unsafe_hold = _line_guard(
        _Query(), unsafe, "uav0", ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    )

    assert safe_hold.legal is True
    assert safe.requirements == [pytest.approx(FLIGHT_CLEARANCE_M)]
    assert unsafe_hold.legal is False
    assert unsafe.requirements == [pytest.approx(FLIGHT_CLEARANCE_M)]


def test_new_endpoint_inside_planning_reserve_is_still_rejected() -> None:
    class _Query:
        @staticmethod
        def raycast_closest(origin, direction, distance):
            del origin, direction, distance
            return {"hit": False}

    start = (0.0, 0.0, 0.0)
    end = (0.30, 0.0, 0.0)

    class _PointClearance:
        def admits_many(self, points, required_clearance_m):
            distances = {start: 0.35, end: 0.35}
            return tuple(
                distances.get(tuple(point), 1.0) >= required_clearance_m for point in points
            )

    guarded = _line_guard(_Query(), _PointClearance(), "uav0", (start, end))

    assert guarded.legal is False
    assert guarded.reason == "insufficient_continuous_collision_clearance"


def test_measured_start_outside_tightened_margin_can_hold_or_move_inward() -> None:
    class _Query:
        @staticmethod
        def raycast_closest(origin, direction, distance):
            del origin, direction, distance
            return {"hit": False}

    bounds_min = (-13.25, -20.75, -2.75)
    bounds_max = (21.0, 1.5, 3.25)
    measured_start = (-2.878859758, -8.654204369, -2.352415085)

    hold = _routed_guard(
        _Query(),
        _Clearance(),
        (),
        "uav0",
        (measured_start, measured_start),
        bounds_min,
        bounds_max,
        allow_public_reroute=False,
    )
    inward = _routed_guard(
        _Query(),
        _Clearance(),
        (),
        "uav0",
        (measured_start, (-2.5, -8.7, -2.3)),
        bounds_min,
        bounds_max,
        allow_public_reroute=False,
    )

    assert hold.legal is True
    assert hold.reason == "stationary_hold"
    assert inward.legal is True


def test_new_command_endpoint_still_requires_control_boundary_margin() -> None:
    class _Query:
        @staticmethod
        def raycast_closest(origin, direction, distance):
            del origin, direction, distance
            return {"hit": False}

    guarded = _routed_guard(
        _Query(),
        _Clearance(),
        (),
        "uav0",
        ((0.0, 0.0, 0.0), (0.0, 0.0, -2.5)),
        (-13.25, -20.75, -2.75),
        (21.0, 1.5, 3.25),
        allow_public_reroute=False,
    )

    assert guarded.legal is False
    assert guarded.reason == "insufficient_control_boundary_margin"


def test_unexecuted_observation_timeout_uses_a_zero_width_execution_window() -> None:
    from aerocity_method.adapters.hm3d_execution import FragmentExecutionSample

    cutoff_s = 1.5
    sample = FragmentExecutionSample(
        planned_fragment_hash="a" * 64,
        executed=False,
        actual_start_s=cutoff_s,
        actual_end_s=cutoff_s,
        execution_trace_hash="b" * 64,
        failure_reason="observation_not_reached",
    )

    assert sample.actual_start_s == cutoff_s
    assert sample.actual_end_s == cutoff_s
