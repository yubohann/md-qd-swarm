"""Evaluator-side admission for routes built from a public local belief."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any

from ..contracts import PublicEpisodeSpec
from ..method.policy_contract import PublicRouteFeatures
from .episode_progress import PublicSearchProgress
from .local_belief import (
    LocalVoxelMapConfig,
    OnlineCandidateBundle,
    OnlineCandidateConfig,
    OnlineViewPose,
    PublicAgentState,
    PublicLocalMapState,
    assess_public_segment,
    communication_transfer_duration_s,
    conservative_segment_motion_duration_s,
    rolling_terminal_clearance_m,
)

MINIMUM_INTER_AGENT_CLEARANCE_M = 0.8
_EPSILON = 1.0e-9
Point3 = tuple[float, float, float]
Cell = tuple[int, int, int]


def _sha256(value: object) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _distance(first: Point3, second: Point3) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(first, second, strict=True)))


def _cell(point: Point3, config: LocalVoxelMapConfig) -> Cell:
    return tuple(
        math.floor((coordinate - lower) / config.voxel_size_m)
        for coordinate, lower in zip(point, config.bounds_min_w_m, strict=True)
    )  # type: ignore[return-value]


def _centre(cell: Cell, config: LocalVoxelMapConfig) -> Point3:
    return tuple(
        lower + (index + 0.5) * config.voxel_size_m
        for lower, index in zip(config.bounds_min_w_m, cell, strict=True)
    )  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class _Segment:
    begin_s: float
    end_s: float
    first: Point3
    second: Point3

    def position_at(self, timestamp_s: float) -> Point3:
        if self.end_s <= self.begin_s + _EPSILON:
            return self.second
        fraction = max(
            0.0,
            min(1.0, (timestamp_s - self.begin_s) / (self.end_s - self.begin_s)),
        )
        return tuple(
            start + fraction * (end - start)
            for start, end in zip(self.first, self.second, strict=True)
        )  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class _Timeline:
    start: Point3
    segments: tuple[_Segment, ...]
    duration_s: float

    def position_at(self, timestamp_s: float) -> Point3:
        for segment in self.segments:
            if timestamp_s <= segment.end_s + _EPSILON:
                return segment.position_at(timestamp_s)
        return self.segments[-1].second if self.segments else self.start


def _timeline(
    start: Point3,
    route: tuple[OnlineViewPose, ...],
    config: LocalVoxelMapConfig,
    *,
    candidate_config: OnlineCandidateConfig,
) -> _Timeline:
    elapsed = 0.0
    current = start
    segments: list[_Segment] = []
    for waypoint in route:
        duration = conservative_segment_motion_duration_s(
            _distance(current, waypoint.position_w_m),
            candidate_config,
        )
        if duration > _EPSILON:
            segments.append(_Segment(elapsed, elapsed + duration, current, waypoint.position_w_m))
            elapsed += duration
            if candidate_config.waypoint_settle_time_s > _EPSILON:
                segments.append(
                    _Segment(
                        elapsed,
                        elapsed + candidate_config.waypoint_settle_time_s,
                        waypoint.position_w_m,
                        waypoint.position_w_m,
                    )
                )
                elapsed += candidate_config.waypoint_settle_time_s
        if waypoint.viewpoint_kind == "frontier":
            segments.append(
                _Segment(
                    elapsed,
                    elapsed + candidate_config.dwell_time_s,
                    waypoint.position_w_m,
                    waypoint.position_w_m,
                )
            )
            elapsed += candidate_config.dwell_time_s
        current = waypoint.position_w_m
    return _Timeline(start, tuple(segments), elapsed)


def _minimum_timeline_distance(first: _Timeline, second: _Timeline) -> float:
    end_s = max(first.duration_s, second.duration_s)
    boundaries = {0.0, end_s}
    boundaries.update(segment.begin_s for segment in first.segments)
    boundaries.update(segment.end_s for segment in first.segments)
    boundaries.update(segment.begin_s for segment in second.segments)
    boundaries.update(segment.end_s for segment in second.segments)
    minimum = _distance(first.position_at(0.0), second.position_at(0.0))
    ordered = sorted(boundaries)
    for begin_s, end_s in zip(ordered[:-1], ordered[1:], strict=True):
        first_begin = first.position_at(begin_s)
        second_begin = second.position_at(begin_s)
        first_end = first.position_at(end_s)
        second_end = second.position_at(end_s)
        relative = tuple(a - b for a, b in zip(first_begin, second_begin, strict=True))
        delta = tuple(
            (a - b) - r
            for a, b, r in zip(first_end, second_end, relative, strict=True)
        )
        denominator = sum(value * value for value in delta)
        fraction = (
            0.0
            if denominator <= _EPSILON
            else max(
                0.0,
                min(
                    1.0,
                    -sum(a * b for a, b in zip(relative, delta, strict=True))
                    / denominator,
                ),
            )
        )
        closest = tuple(
            value + fraction * change
            for value, change in zip(relative, delta, strict=True)
        )
        minimum = min(minimum, math.sqrt(sum(value * value for value in closest)))
    return minimum


def _contact_intervals(
    first: _Timeline, second: _Timeline, communication_range_m: float
) -> tuple[tuple[float, float], ...]:
    end_s = max(first.duration_s, second.duration_s)
    boundaries = {0.0, end_s}
    boundaries.update(segment.begin_s for segment in first.segments)
    boundaries.update(segment.end_s for segment in first.segments)
    boundaries.update(segment.begin_s for segment in second.segments)
    boundaries.update(segment.end_s for segment in second.segments)
    intervals: list[tuple[float, float]] = []
    ordered = sorted(boundaries)
    for begin_s, end_s in zip(ordered[:-1], ordered[1:], strict=True):
        duration = end_s - begin_s
        if duration <= _EPSILON:
            continue
        relative = tuple(
            a - b
            for a, b in zip(
                first.position_at(begin_s), second.position_at(begin_s), strict=True
            )
        )
        delta = tuple(
            (a - b) - r
            for a, b, r in zip(
                first.position_at(end_s),
                second.position_at(end_s),
                relative,
                strict=True,
            )
        )
        a = sum(value * value for value in delta)
        b = 2.0 * sum(x * y for x, y in zip(relative, delta, strict=True))
        c = sum(value * value for value in relative) - communication_range_m**2
        if a <= _EPSILON:
            if c <= _EPSILON:
                intervals.append((begin_s, end_s))
            continue
        discriminant = b * b - 4.0 * a * c
        if discriminant < -_EPSILON:
            continue
        root = math.sqrt(max(0.0, discriminant))
        low = max(0.0, min((-b - root) / (2.0 * a), (-b + root) / (2.0 * a)))
        high = min(1.0, max((-b - root) / (2.0 * a), (-b + root) / (2.0 * a)))
        if high + _EPSILON >= low:
            intervals.append((begin_s + low * duration, begin_s + high * duration))
    merged: list[tuple[float, float]] = []
    for begin_s, end_s in sorted(intervals):
        if not merged or begin_s > merged[-1][1] + _EPSILON:
            merged.append((begin_s, end_s))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end_s))
    return tuple(merged)


def _connected(agent_count: int, edges: set[tuple[int, int]]) -> bool:
    if agent_count <= 1:
        return True
    graph = [set() for _ in range(agent_count)]
    for first, second in edges:
        graph[first].add(second)
        graph[second].add(first)
    visited = {0}
    pending = [0]
    while pending:
        current = pending.pop()
        for neighbour in graph[current] - visited:
            visited.add(neighbour)
            pending.append(neighbour)
    return len(visited) == agent_count


@dataclass(frozen=True, slots=True)
class OnlineCandidateAdmission:
    candidate_digest: str
    admitted: bool
    reasons: tuple[str, ...]
    recomputed_cost_s: float
    minimum_obstacle_centre_clearance_m: float | None
    minimum_inter_agent_clearance_m: float | None
    communication_graph_connected: bool


@dataclass(frozen=True, slots=True)
class OnlinePoolAdmission:
    candidate_bundle_sha256: str
    map_state_sha256: str
    config_sha256: str
    records: tuple[OnlineCandidateAdmission, ...]
    admission_sha256: str

    @property
    def legal_mask(self) -> tuple[bool, ...]:
        return tuple(record.admitted for record in self.records)


def online_admission_evidence(
    admission: OnlinePoolAdmission,
    *,
    effective_legal_mask: tuple[bool, ...] | None = None,
) -> dict[str, Any]:
    """Serialize every admission decision without hiding post-admission filtering."""

    raw_legal_mask = admission.legal_mask
    if effective_legal_mask is None:
        effective_legal_mask = raw_legal_mask
    if len(effective_legal_mask) != len(raw_legal_mask):
        raise ValueError("effective online-admission mask length differs from records")
    if any(
        effective and not raw
        for effective, raw in zip(
            effective_legal_mask, raw_legal_mask, strict=True
        )
    ):
        raise ValueError("effective online-admission mask cannot admit a rejected route")

    reason_counts: dict[str, int] = {}
    for record in admission.records:
        for reason in record.reasons:
            reason_kind = reason.split(":", 1)[0]
            reason_counts[reason_kind] = reason_counts.get(reason_kind, 0) + 1
    return {
        "formal": False,
        "admission_sha256": admission.admission_sha256,
        "candidate_bundle_sha256": admission.candidate_bundle_sha256,
        "map_state_sha256": admission.map_state_sha256,
        "config_sha256": admission.config_sha256,
        "raw_legal_mask": list(raw_legal_mask),
        "effective_legal_mask": list(effective_legal_mask),
        "raw_admitted_candidate_count": sum(raw_legal_mask),
        "effective_admitted_candidate_count": sum(effective_legal_mask),
        "rejected_candidate_count": len(raw_legal_mask) - sum(raw_legal_mask),
        "post_admission_filtered_candidate_count": sum(
            raw and not effective
            for raw, effective in zip(
                raw_legal_mask, effective_legal_mask, strict=True
            )
        ),
        "reason_counts": dict(sorted(reason_counts.items())),
        "records": [asdict(record) for record in admission.records],
    }


def build_public_route_features(
    *,
    episode: PublicEpisodeSpec,
    state: PublicLocalMapState,
    bundle: OnlineCandidateBundle,
    admission: OnlinePoolAdmission,
    map_config: LocalVoxelMapConfig,
    search_progress: PublicSearchProgress | None = None,
) -> tuple[PublicRouteFeatures, ...]:
    """Encode public geometry and N3 facts without evaluator-private targets."""

    if bundle.digest != admission.candidate_bundle_sha256:
        raise ValueError("public route features received a mismatched admission")
    if state.digest != admission.map_state_sha256 or map_config.digest != state.config_sha256:
        raise ValueError("public route features received a mismatched local belief")
    if len(bundle.candidates) != len(admission.records):
        raise ValueError("public route features require aligned candidates and N3 records")
    pose_by_id = {pose.pose_id: pose for pose in bundle.pose_table}
    if len(pose_by_id) != len(bundle.pose_table):
        raise ValueError("public route features cannot use duplicate ViewPose IDs")
    spans = tuple(
        upper - lower
        for lower, upper in zip(
            map_config.bounds_min_w_m, map_config.bounds_max_w_m, strict=True
        )
    )
    maximum_information = max(
        (pose.expected_information_gain for pose in state.viewpoints), default=1.0
    )
    progress = search_progress or PublicSearchProgress()
    output: list[PublicRouteFeatures] = []
    for candidate, record in zip(bundle.candidates, admission.records, strict=True):
        if record.candidate_digest != candidate.digest():
            raise ValueError("public route feature record belongs to another candidate")
        route_poses: list[OnlineViewPose] = []
        hold_agent_count = 0
        for route in candidate.agent_route_pose_ids:
            for pose_id in route:
                pose = pose_by_id.get(pose_id)
                if pose is None:
                    raise ValueError("public route features reference an unknown ViewPose")
                route_poses.append(pose)
            hold_agent_count += bool(
                route and pose_by_id[route[-1]].viewpoint_kind == "hold"
            )
        if not route_poses:
            raise ValueError("public route features require non-empty route geometry")
        normalized_points = tuple(
            tuple(
                max(0.0, min(1.0, (value - lower) / span))
                for value, lower, span in zip(
                    pose.position_w_m,
                    map_config.bounds_min_w_m,
                    spans,
                    strict=True,
                )
            )
            for pose in route_poses
        )
        means = tuple(
            sum(point[axis] for point in normalized_points) / len(normalized_points)
            for axis in range(3)
        )
        standard_deviations = tuple(
            math.sqrt(
                sum((point[axis] - means[axis]) ** 2 for point in normalized_points)
                / len(normalized_points)
            )
            for axis in range(3)
        )
        spatial_counts = [0] * 64
        altitude_counts = [0] * 4
        for point, pose in zip(normalized_points, route_poses, strict=True):
            spatial_index = (
                16 * min(3, int(4.0 * point[0]))
                + 4 * min(3, int(4.0 * point[1]))
                + min(3, int(4.0 * point[2]))
            )
            spatial_counts[spatial_index] += 1
            altitude_counts[min(3, pose.altitude_band)] += 1
        count = float(len(route_poses))
        frontier_information = tuple(
            pose.expected_information_gain
            for pose in route_poses
            if pose.viewpoint_kind == "frontier"
        )
        obstacle_clearance = record.minimum_obstacle_centre_clearance_m
        inter_agent_clearance = record.minimum_inter_agent_clearance_m
        recomputed_cost = record.recomputed_cost_s
        spatial_histogram = tuple(value / count for value in spatial_counts)
        altitude_histogram = tuple(value / count for value in altitude_counts)
        spatial_novelty = min(1.0, math.fsum(
            fraction
            for fraction, visited in zip(
                spatial_histogram,
                progress.visited_spatial_histogram,
                strict=True,
            )
            if visited < 0.5
        ))
        altitude_novelty = min(1.0, math.fsum(
            fraction
            for fraction, visited in zip(
                altitude_histogram,
                progress.visited_altitude_histogram,
                strict=True,
            )
            if visited < 0.5
        ))
        output.append(
            PublicRouteFeatures(
                candidate_sha256=candidate.digest(),
                geometry_available=True,
                minimum_obstacle_clearance_fraction=(
                    float(not state.occupied_cells)
                    if obstacle_clearance is None
                    else min(
                        1.0,
                        max(0.0, obstacle_clearance)
                        / max(2.0 * map_config.minimum_viewpoint_clearance_m, 1.0e-9),
                    )
                ),
                minimum_inter_agent_clearance_fraction=(
                    float(episode.fleet_size <= 1)
                    if inter_agent_clearance is None
                    else min(
                        1.0,
                        max(0.0, inter_agent_clearance)
                        / (2.0 * MINIMUM_INTER_AGENT_CLEARANCE_M),
                    )
                ),
                communication_graph_connected=record.communication_graph_connected,
                recomputed_cost_fraction=(
                    1.0
                    if not math.isfinite(recomputed_cost)
                    else min(1.0, max(0.0, recomputed_cost) / episode.time_budget_s)
                ),
                route_coordinate_mean=means,  # type: ignore[arg-type]
                route_coordinate_std=standard_deviations,  # type: ignore[arg-type]
                route_spatial_histogram=spatial_histogram,
                route_altitude_histogram=altitude_histogram,
                frontier_information_fraction=(
                    0.0
                    if not frontier_information
                    else min(
                        1.0,
                        sum(frontier_information)
                        / len(frontier_information)
                        / max(maximum_information, 1.0),
                    )
                ),
                hold_agent_fraction=hold_agent_count / episode.fleet_size,
                spatial_novelty_fraction=spatial_novelty,
                altitude_novelty_fraction=altitude_novelty,
                revisit_fraction=1.0 - 0.5 * (spatial_novelty + altitude_novelty),
            )
        )
    return tuple(output)


def admit_online_candidate_bundle(
    *,
    episode: PublicEpisodeSpec,
    state: PublicLocalMapState,
    agents: tuple[PublicAgentState, ...],
    bundle: OnlineCandidateBundle,
    map_config: LocalVoxelMapConfig,
    candidate_config: OnlineCandidateConfig,
    cooperation_required: bool,
) -> OnlinePoolAdmission:
    """Recompute target-free feasibility instead of trusting candidate costs."""

    if bundle.map_state_sha256 != state.digest:
        raise ValueError("online candidate bundle belongs to another public belief")
    if map_config.digest != state.config_sha256:
        raise ValueError("online admission map configuration differs from the belief")
    if bundle.config_sha256 != candidate_config.digest:
        raise ValueError("online admission candidate configuration differs from the bundle")
    if len(agents) != episode.fleet_size:
        raise ValueError("online admission agents do not match the public fleet")
    pose_by_id = {row.pose_id: row for row in bundle.pose_table}
    if len(pose_by_id) != len(bundle.pose_table):
        raise ValueError("online admission pose table contains duplicate IDs")
    self_known_free = {
        _cell(agent.position_w_m, map_config) for agent in agents
    }
    occupied_current_cells = self_known_free & set(state.occupied_cells)
    free = set(state.free_cells) | self_known_free
    occupied_centres = tuple(_centre(cell, map_config) for cell in state.occupied_cells)
    terminal_clearance_m = rolling_terminal_clearance_m(map_config, candidate_config)
    records: list[OnlineCandidateAdmission] = []
    for candidate in bundle.candidates:
        reasons: list[str] = []
        if len(candidate.agent_route_pose_ids) != episode.fleet_size:
            reasons.append("fleet_route_count_mismatch")
            records.append(
                OnlineCandidateAdmission(
                    candidate.digest(), False, tuple(reasons), math.inf, None, None, False
                )
            )
            continue
        routes: list[tuple[OnlineViewPose, ...]] = []
        for agent_index, route_ids in enumerate(candidate.agent_route_pose_ids):
            route: list[OnlineViewPose] = []
            for waypoint_index, pose_id in enumerate(route_ids):
                pose = pose_by_id.get(pose_id)
                if pose is None:
                    reasons.append(f"unknown_online_pose:{agent_index}:{waypoint_index}")
                else:
                    route.append(pose)
            routes.append(tuple(route))
        if reasons:
            records.append(
                OnlineCandidateAdmission(
                    candidate.digest(), False, tuple(reasons), math.inf, None, None, False
                )
            )
            continue

        if not any(
            pose.viewpoint_kind == "frontier" for route in routes for pose in route
        ):
            reasons.append("joint_route_has_no_frontier_search")

        timelines: list[_Timeline] = []
        event_counts: list[int] = []
        minimum_obstacle: float | None = None
        for agent_index, (agent, route) in enumerate(zip(agents, routes, strict=True)):
            start_indices = tuple(
                index for index, waypoint in enumerate(route) if waypoint.viewpoint_kind == "start"
            )
            hold_indices = tuple(
                index for index, waypoint in enumerate(route) if waypoint.viewpoint_kind == "hold"
            )
            if candidate_config.endpoint_mode == "return-to-horizon-start":
                if hold_indices:
                    reasons.append(f"return_route_contains_hold_pose:{agent_index}")
                if start_indices != (len(route) - 1,):
                    reasons.append(f"route_missing_explicit_final_start:{agent_index}")
                elif _distance(route[-1].position_w_m, agent.position_w_m) > 1.0e-6:
                    reasons.append(f"route_final_start_position_mismatch:{agent_index}")
            else:
                if start_indices:
                    reasons.append(f"rolling_route_contains_start_pose:{agent_index}")
                if not route or route[-1].viewpoint_kind not in {"frontier", "hold"}:
                    reasons.append(f"rolling_route_missing_frontier_endpoint:{agent_index}")
                if hold_indices and hold_indices != (len(route) - 1,):
                    reasons.append(f"rolling_hold_not_final:{agent_index}")
                if hold_indices:
                    preceding_position = (
                        agent.position_w_m
                        if len(route) == 1
                        else route[-2].position_w_m
                    )
                    if _distance(route[-1].position_w_m, preceding_position) > 1.0e-6:
                        reasons.append(f"rolling_hold_not_stationary:{agent_index}")
                    role = (
                        candidate.agent_region_subtask_ids[agent_index]
                        if candidate.agent_region_subtask_ids
                        else ""
                    )
                    if "hold" not in role.split(":", 1)[0]:
                        reasons.append(f"rolling_hold_role_not_declared:{agent_index}")
                if route and route[-1].viewpoint_kind == "frontier":
                    terminal_assessment = assess_public_segment(
                        route[-1].position_w_m,
                        route[-1].position_w_m,
                        known_free_cells=frozenset(free),
                        occupied_centres_w_m=occupied_centres,
                        config=map_config,
                        minimum_clearance_m=terminal_clearance_m,
                    )
                    if not terminal_assessment.clearance_satisfied:
                        reasons.append(
                            f"rolling_terminal_arrival_clearance:{agent_index}"
                        )
            declared_events = (
                candidate.agent_communication_pose_ids[agent_index]
                if candidate.agent_communication_pose_ids
                else ()
            )
            expected_event = route[-1].pose_id if route else ""
            if not declared_events or any(event != expected_event for event in declared_events):
                reasons.append(f"endpoint_rendezvous_event_mismatch:{agent_index}")
            event_counts.append(len(declared_events))
            points = (agent.position_w_m, *(row.position_w_m for row in route))
            for segment_index, (first, second, waypoint) in enumerate(
                zip(points[:-1], points[1:], route, strict=True)
            ):
                if (
                    waypoint.viewpoint_kind == "hold"
                    and _distance(first, second) <= 1.0e-9
                ):
                    continue
                assessment = assess_public_segment(
                    first,
                    second,
                    known_free_cells=frozenset(free),
                    occupied_centres_w_m=occupied_centres,
                    config=map_config,
                )
                if not assessment.observed_free:
                    reasons.append(
                        f"segment_not_observed_free:{agent.agent_index}:{segment_index}"
                    )
                clearance = assessment.minimum_obstacle_centre_clearance_m
                if clearance is not None:
                    minimum_obstacle = (
                        clearance
                        if minimum_obstacle is None
                        else min(minimum_obstacle, clearance)
                    )
                if not assessment.clearance_satisfied:
                    reasons.append(
                        f"segment_obstacle_clearance:{agent.agent_index}:{segment_index}"
                    )
            timelines.append(
                _timeline(
                    agent.position_w_m,
                    route,
                    map_config,
                    candidate_config=candidate_config,
                )
            )

        recomputed_cost = max(timeline.duration_s for timeline in timelines)
        recomputed_cost += communication_transfer_duration_s(
            episode, max(1, max(event_counts, default=0))
        )
        if candidate.expected_cost_s + 1.0e-6 < recomputed_cost:
            reasons.append("candidate_cost_understated")
        if recomputed_cost > episode.time_budget_s + _EPSILON:
            reasons.append("route_time_budget_exceeded")

        minimum_pair: float | None = None
        communication_edges: set[tuple[int, int]] = set()
        for first in range(len(timelines)):
            for second in range(first + 1, len(timelines)):
                clearance = _minimum_timeline_distance(timelines[first], timelines[second])
                minimum_pair = clearance if minimum_pair is None else min(minimum_pair, clearance)
                if clearance + _EPSILON < MINIMUM_INTER_AGENT_CLEARANCE_M:
                    reasons.append(f"inter_agent_collision_risk:{first}-{second}")
                if (
                    routes[first]
                    and routes[second]
                    and _distance(
                        routes[first][-1].position_w_m,
                        routes[second][-1].position_w_m,
                    )
                    <= episode.communication_range_m + _EPSILON
                ):
                    communication_edges.add((first, second))
        connected = _connected(episode.fleet_size, communication_edges)
        if cooperation_required and not connected:
            reasons.append("timed_communication_graph_disconnected")
        records.append(
            OnlineCandidateAdmission(
                candidate.digest(),
                not reasons,
                tuple(sorted(set(reasons))),
                recomputed_cost,
                minimum_obstacle,
                minimum_pair,
                connected,
            )
        )
    evidence = {
        "candidate_bundle_sha256": bundle.digest,
        "map_state_sha256": state.digest,
        "config_sha256": map_config.digest,
        "self_known_free_cells": sorted(self_known_free),
        "occupied_current_cells_restricted_to_stationary_hold": sorted(
            occupied_current_cells
        ),
        "records": [asdict(record) for record in records],
    }
    return OnlinePoolAdmission(
        bundle.digest,
        state.digest,
        map_config.digest,
        tuple(records),
        _sha256(evidence),
    )
