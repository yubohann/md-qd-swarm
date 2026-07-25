"""Target-free CPU preflight for one complete multi-agent action token.

This module is deliberately small. It catches impossible public route geometry
before N3 is evaluated, but it is not native Isaac execution evidence. Native
controller, guard, packet, and camera traces remain mandatory for N4/N5 and any
realised-cooperation claim.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from ..contracts import EpisodeSpec, Vec3
from ..runtime.receipts import ActionToken
from ..scene.catalogue import SceneCatalogue

ACTION_ADMISSION_VERSION = "cpu-action-preflight-v2"
MAX_SPEED_MPS = 5.0
MAX_YAW_RATE_DEG_S = 90.0
WAYPOINT_DWELL_S = 1.0
UAV_SAFETY_RADIUS_M = 1.5
ENERGY_PER_METER_J = 12.0
ENERGY_PER_DWELL_J = 4.0
ENERGY_PER_TURN_SECOND_J = 1.0
# This is deliberately a small, fixed control/map update.  Native execution
# must replace this preflight with the actual packet trace and payload sizes.
COORDINATION_PACKET_BYTES = 256
CONTACT_TIME_EPSILON_S = 1e-9


@dataclass(frozen=True, slots=True)
class _Segment:
    begin_s: float
    end_s: float
    first: Vec3
    second: Vec3


@dataclass(frozen=True, slots=True)
class _Timeline:
    start: Vec3
    segments: tuple[_Segment, ...]
    duration_s: float
    distance_m: float
    energy_j: float

    def position_at(self, time_s: float) -> Vec3:
        if time_s <= 0.0 or not self.segments:
            return self.start
        for segment in self.segments:
            if time_s <= segment.end_s + 1e-12:
                duration = segment.end_s - segment.begin_s
                if duration <= 1e-12:
                    return segment.second
                fraction = max(0.0, min(1.0, (time_s - segment.begin_s) / duration))
                return Vec3(
                    segment.first.x + fraction * (segment.second.x - segment.first.x),
                    segment.first.y + fraction * (segment.second.y - segment.first.y),
                    segment.first.z + fraction * (segment.second.z - segment.first.z),
                )
        return self.segments[-1].second


@dataclass(frozen=True, slots=True)
class ActionAdmission:
    """Replayable result of the target-free route feasibility preflight."""

    admitted: bool
    timed_contact_graph_connected: bool
    agent_route_duration_s: tuple[float, ...]
    agent_route_distance_m: tuple[float, ...]
    agent_energy_j: tuple[float, ...]
    minimum_agent_clearance_m: float | None
    timed_contact_pairs: tuple[tuple[int, int], ...]
    failure_reasons: tuple[str, ...]
    version: str = ACTION_ADMISSION_VERSION
    formal: bool = False
    formal_blocker: str = (
        "CPU cylinder geometry and nominal dynamics are not native controller/guard evidence"
    )
    # All fields below are *planned* communication opportunities.  They do not
    # establish that a packet was sent, received, or used to replan a route.
    contact_intervals_s: tuple[tuple[int, int, float, float], ...] = ()
    temporal_arrival_s: tuple[float | None, ...] = ()
    temporal_all_source_arrival_s: tuple[tuple[float | None, ...], ...] = ()
    communication_packet_bytes: int = COORDINATION_PACKET_BYTES
    communication_transfer_time_s: float = 0.0

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def _angle_delta_deg(first: float, second: float) -> float:
    return abs((second - first + 180.0) % 360.0 - 180.0)


def _inside_bounds(point: Vec3, catalogue: SceneCatalogue) -> bool:
    return (
        catalogue.bounds_min.x <= point.x <= catalogue.bounds_max.x
        and catalogue.bounds_min.y <= point.y <= catalogue.bounds_max.y
        and catalogue.bounds_min.z <= point.z <= catalogue.bounds_max.z
    )


def _append_segment(
    segments: list[_Segment], elapsed_s: float, duration_s: float, first: Vec3, second: Vec3
) -> float:
    if duration_s <= 1e-12:
        return elapsed_s
    end_s = elapsed_s + duration_s
    segments.append(_Segment(elapsed_s, end_s, first, second))
    return end_s


def _build_timeline(
    agent_index: int,
    start_pose_id: str,
    route_pose_ids: tuple[str, ...],
    route_headings_deg: tuple[float, ...],
    catalogue: SceneCatalogue,
) -> tuple[_Timeline, tuple[str, ...]]:
    pose_map = {pose.pose_id: pose for pose in catalogue.legal_viewposes()}
    start = pose_map.get(start_pose_id)
    if start is None:
        empty = _Timeline(Vec3(0.0, 0.0, 0.0), (), 0.0, 0.0, 0.0)
        return empty, (f"unknown_start_pose:{agent_index}:{start_pose_id}",)

    reasons: list[str] = []
    segments: list[_Segment] = []
    elapsed_s = 0.0
    distance_m = 0.0
    energy_j = 0.0
    current = start
    current_heading = start.heading_deg

    if not _inside_bounds(start.position, catalogue):
        reasons.append(f"start_outside_bounds:{agent_index}:{start_pose_id}")

    for waypoint_index, (pose_id, heading_deg) in enumerate(
        zip(route_pose_ids, route_headings_deg, strict=True)
    ):
        waypoint = pose_map.get(pose_id)
        if waypoint is None:
            reasons.append(f"unknown_route_pose:{agent_index}:{waypoint_index}:{pose_id}")
            continue
        if not _inside_bounds(waypoint.position, catalogue):
            reasons.append(f"route_pose_outside_bounds:{agent_index}:{waypoint_index}:{pose_id}")
        if current.pose_id != waypoint.pose_id:
            if not catalogue.line_of_sight_clear(current.position, waypoint.position):
                reasons.append(f"static_segment_blocked:{agent_index}:{waypoint_index}")
            segment_distance = current.position.distance(waypoint.position)
            elapsed_s = _append_segment(
                segments,
                elapsed_s,
                segment_distance / MAX_SPEED_MPS,
                current.position,
                waypoint.position,
            )
            distance_m += segment_distance
            energy_j += segment_distance * ENERGY_PER_METER_J

        yaw_s = _angle_delta_deg(current_heading, heading_deg) / MAX_YAW_RATE_DEG_S
        elapsed_s = _append_segment(
            segments, elapsed_s, yaw_s, waypoint.position, waypoint.position
        )
        energy_j += yaw_s * ENERGY_PER_TURN_SECOND_J
        elapsed_s = _append_segment(
            segments,
            elapsed_s,
            WAYPOINT_DWELL_S,
            waypoint.position,
            waypoint.position,
        )
        energy_j += ENERGY_PER_DWELL_J
        current = waypoint
        current_heading = heading_deg

    if current.pose_id != start.pose_id:
        yaw_s = _angle_delta_deg(current_heading, start.heading_deg) / MAX_YAW_RATE_DEG_S
        elapsed_s = _append_segment(
            segments, elapsed_s, yaw_s, current.position, current.position
        )
        energy_j += yaw_s * ENERGY_PER_TURN_SECOND_J
        if not catalogue.line_of_sight_clear(current.position, start.position):
            reasons.append(f"return_segment_blocked:{agent_index}")
        return_distance = current.position.distance(start.position)
        elapsed_s = _append_segment(
            segments,
            elapsed_s,
            return_distance / MAX_SPEED_MPS,
            current.position,
            start.position,
        )
        distance_m += return_distance
        energy_j += return_distance * ENERGY_PER_METER_J

    return (
        _Timeline(start.position, tuple(segments), elapsed_s, distance_m, energy_j),
        tuple(reasons),
    )


def _minimum_pair_distance(
    first: _Timeline, second: _Timeline
) -> float:
    max_time = max(first.duration_s, second.duration_s)
    boundaries = {0.0, max_time}
    boundaries.update(segment.begin_s for segment in first.segments)
    boundaries.update(segment.end_s for segment in first.segments)
    boundaries.update(segment.begin_s for segment in second.segments)
    boundaries.update(segment.end_s for segment in second.segments)
    ordered = sorted(boundaries)
    minimum = first.position_at(0.0).distance(second.position_at(0.0))
    for begin_s, end_s in zip(ordered[:-1], ordered[1:], strict=True):
        first_begin = first.position_at(begin_s)
        second_begin = second.position_at(begin_s)
        relative_begin = Vec3(
            first_begin.x - second_begin.x,
            first_begin.y - second_begin.y,
            first_begin.z - second_begin.z,
        )
        first_end = first.position_at(end_s)
        second_end = second.position_at(end_s)
        relative_delta = Vec3(
            (first_end.x - second_end.x) - relative_begin.x,
            (first_end.y - second_end.y) - relative_begin.y,
            (first_end.z - second_end.z) - relative_begin.z,
        )
        denominator = (
            relative_delta.x * relative_delta.x
            + relative_delta.y * relative_delta.y
            + relative_delta.z * relative_delta.z
        )
        if denominator <= 1e-18:
            fraction = 0.0
        else:
            fraction = max(
                0.0,
                min(
                    1.0,
                    -(
                        relative_begin.x * relative_delta.x
                        + relative_begin.y * relative_delta.y
                        + relative_begin.z * relative_delta.z
                    )
                    / denominator,
                ),
            )
        closest = Vec3(
            relative_begin.x + fraction * relative_delta.x,
            relative_begin.y + fraction * relative_delta.y,
            relative_begin.z + fraction * relative_delta.z,
        )
        minimum = min(minimum, closest.distance(Vec3(0.0, 0.0, 0.0)))
    return minimum


def _contact_intervals(
    first: _Timeline, second: _Timeline, communication_range_m: float
) -> tuple[tuple[float, float], ...]:
    """Return exact (piecewise-linear) intervals inside radio range.

    A minimum distance over the complete trace is insufficient evidence for a
    communication opportunity: two vehicles may pass near one another for less
    time than a packet takes to transmit.  Each timeline is piecewise linear,
    so the quadratic distance inequality can be solved on every pair of
    segment intervals without a sampling-dependent false positive.
    """
    max_time = max(first.duration_s, second.duration_s)
    boundaries = {0.0, max_time}
    boundaries.update(segment.begin_s for segment in first.segments)
    boundaries.update(segment.end_s for segment in first.segments)
    boundaries.update(segment.begin_s for segment in second.segments)
    boundaries.update(segment.end_s for segment in second.segments)
    ordered = sorted(boundaries)
    intervals: list[tuple[float, float]] = []
    radius_sq = communication_range_m * communication_range_m
    for begin_s, end_s in zip(ordered[:-1], ordered[1:], strict=True):
        duration = end_s - begin_s
        if duration <= CONTACT_TIME_EPSILON_S:
            continue
        first_begin = first.position_at(begin_s)
        second_begin = second.position_at(begin_s)
        first_end = first.position_at(end_s)
        second_end = second.position_at(end_s)
        relative_begin = Vec3(
            first_begin.x - second_begin.x,
            first_begin.y - second_begin.y,
            first_begin.z - second_begin.z,
        )
        relative_delta = Vec3(
            (first_end.x - second_end.x) - relative_begin.x,
            (first_end.y - second_end.y) - relative_begin.y,
            (first_end.z - second_end.z) - relative_begin.z,
        )
        a = relative_delta.x**2 + relative_delta.y**2 + relative_delta.z**2
        b = 2.0 * (
            relative_begin.x * relative_delta.x
            + relative_begin.y * relative_delta.y
            + relative_begin.z * relative_delta.z
        )
        c = (
            relative_begin.x**2
            + relative_begin.y**2
            + relative_begin.z**2
            - radius_sq
        )
        if a <= CONTACT_TIME_EPSILON_S:
            if c <= CONTACT_TIME_EPSILON_S:
                intervals.append((begin_s, end_s))
            continue
        discriminant = b * b - 4.0 * a * c
        if discriminant < -CONTACT_TIME_EPSILON_S:
            # The quadratic is convex; if its endpoints are inside the range
            # despite a tiny negative discriminant from floating-point error,
            # retain the whole interval rather than dropping a contact.
            if c <= CONTACT_TIME_EPSILON_S or (a + b + c) <= CONTACT_TIME_EPSILON_S:
                intervals.append((begin_s, end_s))
            continue
        root = math.sqrt(max(0.0, discriminant))
        low = (-b - root) / (2.0 * a)
        high = (-b + root) / (2.0 * a)
        # ``relative_delta`` spans the complete time slice, so the quadratic
        # roots are fractions of that slice, not seconds.
        local_begin = max(0.0, min(low, high))
        local_end = min(1.0, max(low, high))
        if local_end + CONTACT_TIME_EPSILON_S >= local_begin:
            intervals.append(
                (begin_s + local_begin * duration, begin_s + local_end * duration)
            )

    merged: list[tuple[float, float]] = []
    for begin_s, end_s in sorted(intervals):
        if not merged or begin_s > merged[-1][1] + CONTACT_TIME_EPSILON_S:
            merged.append((begin_s, end_s))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end_s))
    return tuple(merged)


def _temporal_arrivals(
    agent_count: int,
    contacts: tuple[tuple[int, int, float, float], ...],
    transfer_time_s: float,
    *,
    source: int = 0,
) -> tuple[float | None, ...]:
    """Compute a conservative temporal broadcast from one fleet member.

    An edge is usable only when a sender can start no earlier than the contact
    start and finish the packet before the contact ends.  Repeated relaxation
    handles relay chains whose contacts occur in sequence.  This is still a
    plan-level opportunity calculation; packet traces and route replanning are
    required for physical cooperation claims.
    """
    if not 0 <= source < agent_count:
        raise ValueError("temporal broadcast source is outside the fleet")
    arrivals = [math.inf] * agent_count
    arrivals[source] = 0.0
    ordered = tuple(sorted(contacts, key=lambda item: (item[2], item[3], item[0], item[1])))
    for _ in range(agent_count):
        changed = False
        for first, second, begin_s, end_s in ordered:
            for sender, receiver in ((first, second), (second, first)):
                if math.isinf(arrivals[sender]):
                    continue
                departure = max(begin_s, arrivals[sender])
                if departure + transfer_time_s > end_s + CONTACT_TIME_EPSILON_S:
                    continue
                arrival = departure + transfer_time_s
                if arrival + CONTACT_TIME_EPSILON_S < arrivals[receiver]:
                    arrivals[receiver] = arrival
                    changed = True
        if not changed:
            break
    return tuple(None if math.isinf(value) else value for value in arrivals)


def _connected(agent_count: int, edges: tuple[tuple[int, int], ...]) -> bool:
    if agent_count <= 1:
        return True
    graph = [set() for _ in range(agent_count)]
    for first, second in edges:
        graph[first].add(second)
        graph[second].add(first)
    visited = {0}
    frontier = [0]
    while frontier:
        current = frontier.pop()
        for neighbour in graph[current] - visited:
            visited.add(neighbour)
            frontier.append(neighbour)
    return len(visited) == agent_count


def admit_action(
    episode: EpisodeSpec, token: ActionToken, catalogue: SceneCatalogue
) -> ActionAdmission:
    """Recompute target-free route feasibility instead of trusting declared cost."""
    reasons: list[str] = []
    if token.episode_hash != episode.episode_hash:
        reasons.append("episode_hash_mismatch")
    if token.action_budget_s > episode.time_budget_s + 1e-9:
        reasons.append("action_budget_exceeds_episode")
    if len(token.agent_route_pose_ids) != episode.fleet_size:
        reasons.append("fleet_route_count_mismatch")
    if len(token.agent_route_headings_deg) != len(token.agent_route_pose_ids):
        reasons.append("fleet_heading_count_mismatch")
    if reasons:
        return ActionAdmission(False, False, (), (), (), None, (), tuple(reasons))

    timeline_results = tuple(
        _build_timeline(
            agent_index,
            episode.agent_start_pose_ids[agent_index],
            route,
            token.agent_route_headings_deg[agent_index],
            catalogue,
        )
        for agent_index, route in enumerate(token.agent_route_pose_ids)
    )
    timelines = tuple(result[0] for result in timeline_results)
    for _timeline, timeline_reasons in timeline_results:
        reasons.extend(timeline_reasons)

    allowed_time_s = min(episode.time_budget_s, token.action_budget_s)
    per_agent_energy_j = episode.energy_budget_j / episode.fleet_size
    for agent_index, timeline in enumerate(timelines):
        if timeline.duration_s > allowed_time_s + 1e-9:
            reasons.append(f"route_time_budget_exceeded:{agent_index}")
        if timeline.energy_j > per_agent_energy_j + 1e-9:
            reasons.append(f"route_energy_budget_exceeded:{agent_index}")

    communication_bandwidth_bytes_s = float(episode.communication_bandwidth_kbps) * 1000.0 / 8.0
    packet_time_s = COORDINATION_PACKET_BYTES / communication_bandwidth_bytes_s
    communication_transfer_time_s = float(episode.communication_latency_ms) / 1000.0 + packet_time_s
    contact_intervals: list[tuple[int, int, float, float]] = []
    timed_contacts: list[tuple[int, int]] = []
    minimum_clearance: float | None = None
    for first in range(len(timelines)):
        for second in range(first + 1, len(timelines)):
            clearance = _minimum_pair_distance(timelines[first], timelines[second])
            minimum_clearance = (
                clearance if minimum_clearance is None else min(minimum_clearance, clearance)
            )
            if clearance < UAV_SAFETY_RADIUS_M - 1e-9:
                reasons.append(f"inter_agent_collision_risk:{first}-{second}")
            intervals = _contact_intervals(
                timelines[first], timelines[second], episode.communication_range_m
            )
            contact_intervals.extend(
                (first, second, begin_s, end_s)
                for begin_s, end_s in intervals
            )
            if any(
                end_s - begin_s + CONTACT_TIME_EPSILON_S >= communication_transfer_time_s
                for begin_s, end_s in intervals
            ):
                timed_contacts.append((first, second))

    contact_pairs = tuple(timed_contacts)
    temporal_contacts = tuple(contact_intervals)
    all_source_arrivals = tuple(
        _temporal_arrivals(
            episode.fleet_size,
            temporal_contacts,
            communication_transfer_time_s,
            source=source,
        )
        for source in range(episode.fleet_size)
    )
    temporal_arrivals = all_source_arrivals[0]
    contact_graph_connected = all(
        value is not None
        for source_arrivals in all_source_arrivals
        for value in source_arrivals
    )
    return ActionAdmission(
        admitted=not reasons,
        timed_contact_graph_connected=contact_graph_connected,
        agent_route_duration_s=tuple(item.duration_s for item in timelines),
        agent_route_distance_m=tuple(item.distance_m for item in timelines),
        agent_energy_j=tuple(item.energy_j for item in timelines),
        minimum_agent_clearance_m=minimum_clearance,
        timed_contact_pairs=contact_pairs,
        failure_reasons=tuple(dict.fromkeys(reasons)),
        contact_intervals_s=temporal_contacts,
        temporal_arrival_s=temporal_arrivals,
        temporal_all_source_arrival_s=all_source_arrivals,
        communication_packet_bytes=COORDINATION_PACKET_BYTES,
        communication_transfer_time_s=communication_transfer_time_s,
    )
