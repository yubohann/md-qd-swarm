from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from aerocity_method.runtime import hm3d_cf2x_backend as cf2x


class _Query:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses: Iterator[dict[str, Any]] = iter(responses)
        self.call_count = 0

    def raycast_closest(
        self,
        origin: tuple[float, float, float],
        direction: tuple[float, float, float],
        distance: float,
    ) -> dict[str, Any]:
        _ = origin, direction, distance
        self.call_count += 1
        return next(self._responses)


class _Clearance:
    def admits_many(
        self, points: tuple[tuple[float, float, float], ...], required_clearance_m: float
    ) -> tuple[bool, ...]:
        _ = required_clearance_m
        return tuple(True for _ in points)


def test_guard_records_static_hm3d_hit_evidence() -> None:
    guarded = cf2x._line_guard(
        _Query(
            [
                {
                    "hit": True,
                    "distance": 1.25,
                    "rigidBody": "/World/HM3DCollision/mesh",
                }
            ]
        ),
        _Clearance(),
        "uav0",
        ((0.0, 0.0, 1.0), (2.0, 0.0, 1.0)),
    )

    assert guarded.legal is False
    assert guarded.reason == "segment_blocked_static_hm3d"
    assert guarded.diagnostics[0].collider_class == "static_hm3d"
    assert guarded.diagnostics[0].collider_path == "/World/HM3DCollision/mesh"
    assert guarded.diagnostics[0].hit_distance_m == 1.25


def test_guard_recasts_past_a_nearby_self_hit_before_admitting_a_path() -> None:
    guarded = cf2x._line_guard(
        _Query(
            [
                {
                    "hit": True,
                    "distance": 0.01,
                    "rigidBody": "/World/P07Agents/Env_0/Robot/body",
                },
                {"hit": False},
            ]
        ),
        _Clearance(),
        "uav0",
        ((0.0, 0.0, 1.0), (2.0, 0.0, 1.0)),
    )

    assert guarded.legal is True
    assert guarded.diagnostics[0].collider_class == "self_cf2x"
    assert guarded.diagnostics[0].ignored is True


def test_guard_rejects_other_uav_and_reports_it_separately() -> None:
    guarded = cf2x._line_guard(
        _Query(
            [
                {
                    "hit": True,
                    "distance": 0.8,
                    "rigidBody": "/World/P07Agents/Env_1/Robot/body",
                }
            ]
        ),
        _Clearance(),
        "uav0",
        ((0.0, 0.0, 1.0), (2.0, 0.0, 1.0)),
    )

    assert guarded.legal is False
    assert guarded.reason == "segment_blocked_other_uav"
    assert guarded.diagnostics[0].collider_class == "other_uav"


def test_observation_uses_the_action_boundary_not_the_planned_dwell_span() -> None:
    # The vehicle arrives early, so the planned observation phase is much
    # longer than the minimum dwell. It must close at the final legal physics
    # tick instead of demanding that full planned span again after arrival.
    assert cf2x._observation_completes_at_action_boundary(
        timestamp_s=19.741666666666667,
        observation_start_s=3.275,
        action_horizon_s=19.745833333333334,
        physics_dt_s=1.0 / 120.0,
    )
    assert not cf2x._observation_completes_at_action_boundary(
        timestamp_s=3.5,
        observation_start_s=3.275,
        action_horizon_s=19.745833333333334,
        physics_dt_s=1.0 / 120.0,
    )


def test_guard_skips_a_zero_length_physx_query_for_a_short_clear_segment() -> None:
    query = _Query([])
    guarded = cf2x._line_guard(
        query,
        _Clearance(),
        "uav0",
        ((0.0, 0.0, 1.0), (0.05, 0.0, 1.0)),
    )

    assert guarded.legal is True
    assert query.call_count == 0
