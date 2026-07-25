"""Evaluator-only reachability evidence contracts.

The current CPU routine is deliberately named a capacity proxy. It does not
model coherent routes, dynamics, collision avoidance, communication, return to
base, or an optimality gap and therefore cannot admit a formal N2 claim.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace

from ..contracts import EpisodeSpec, ScenarioSpec, TargetManifest, Vec3
from ..route_cooperation import audit_route_cooperation
from ..scene.catalogue import SceneCatalogue


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


@dataclass(frozen=True, slots=True)
class FleetReachabilityResult:
    scenario_hash: str
    episode_hash: str
    reachable_ids: frozenset[str]
    unreachable_ids: frozenset[str]
    route_distance_m: float
    evidence_kind: str = "capacity-proxy-v1"
    formal: bool = False
    optimality_gap: float | None = None
    agent_routes: tuple[AgentRouteEvidence, ...] = ()
    makespan_s: float | None = None
    lower_bound_s: float | None = None
    upper_bound_s: float | None = None
    constraint_status: Mapping[str, bool] = field(default_factory=dict)
    unresolved_ids: frozenset[str] = frozenset()
    solver_version: str | None = None
    communication_bytes: float = 0.0
    communication_latency_s: float = 0.0
    minimum_clearance_m: float = 0.0
    solver_metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not _is_sha256(self.scenario_hash) or not _is_sha256(self.episode_hash):
            raise ValueError("reachability identities must be lowercase SHA-256 digests")
        object.__setattr__(self, "reachable_ids", frozenset(self.reachable_ids))
        object.__setattr__(self, "unreachable_ids", frozenset(self.unreachable_ids))
        object.__setattr__(self, "agent_routes", tuple(self.agent_routes))
        object.__setattr__(self, "constraint_status", dict(self.constraint_status))
        object.__setattr__(self, "unresolved_ids", frozenset(self.unresolved_ids))
        object.__setattr__(self, "solver_metadata", dict(self.solver_metadata))
        if self.reachable_ids & self.unreachable_ids:
            raise ValueError("reachable and unreachable target sets must be disjoint")
        if not self.unresolved_ids.issubset(self.unreachable_ids):
            raise ValueError("unresolved targets must be a subset of unreachable targets")
        if not math.isfinite(self.route_distance_m) or self.route_distance_m < 0.0:
            raise ValueError("route_distance_m must be finite and non-negative")
        if not self.evidence_kind:
            raise ValueError("evidence_kind must be non-empty")
        if self.formal:
            if self.optimality_gap is None or not math.isfinite(self.optimality_gap):
                raise ValueError("formal reachability requires a finite optimality gap")
            if self.optimality_gap < 0.0:
                raise ValueError("optimality_gap must be non-negative")
            if self.evidence_kind.startswith("capacity-proxy"):
                raise ValueError("a capacity proxy cannot claim formal reachability")
        elif self.optimality_gap is not None:
            if not math.isfinite(self.optimality_gap) or self.optimality_gap < 0.0:
                raise ValueError("optimality_gap must be finite and non-negative")
        for name in ("makespan_s", "lower_bound_s", "upper_bound_s"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value < 0.0):
                raise ValueError(f"{name} must be finite and non-negative when provided")
        for name in ("communication_bytes", "communication_latency_s", "minimum_clearance_m"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.lower_bound_s is not None and self.upper_bound_s is not None:
            if self.lower_bound_s > self.upper_bound_s + 1e-9:
                raise ValueError("lower_bound_s cannot exceed upper_bound_s")
        if self.makespan_s is not None and self.upper_bound_s is not None:
            if self.makespan_s > self.upper_bound_s + 1e-9:
                raise ValueError("makespan_s cannot exceed upper_bound_s")
        if any(not isinstance(key, str) or not key for key in self.constraint_status):
            raise ValueError("constraint status keys must be non-empty strings")
        if any(not isinstance(value, bool) for value in self.constraint_status.values()):
            raise ValueError("constraint status values must be booleans")

    def as_dict(self) -> dict:
        return {
            "scenario_hash": self.scenario_hash,
            "episode_hash": self.episode_hash,
            "reachable_ids": sorted(self.reachable_ids),
            "unreachable_ids": sorted(self.unreachable_ids),
            "route_distance_m": self.route_distance_m,
            "evidence_kind": self.evidence_kind,
            "formal": self.formal,
            "optimality_gap": self.optimality_gap,
            "agent_routes": [route.as_dict() for route in self.agent_routes],
            "makespan_s": self.makespan_s,
            "lower_bound_s": self.lower_bound_s,
            "upper_bound_s": self.upper_bound_s,
            "constraint_status": dict(self.constraint_status),
            "unresolved_ids": sorted(self.unresolved_ids),
            "solver_version": self.solver_version,
            "communication_bytes": self.communication_bytes,
            "communication_latency_s": self.communication_latency_s,
            "minimum_clearance_m": self.minimum_clearance_m,
            "solver_metadata": dict(self.solver_metadata),
        }


@dataclass(frozen=True, slots=True)
class AgentRouteEvidence:
    """Evaluator-private, executable route evidence for one fleet member."""

    agent_index: int
    start_pose_id: str
    pose_ids: tuple[str, ...]
    target_ids: tuple[str, ...]
    arrival_times_s: tuple[float, ...]
    start_delay_s: float
    route_distance_m: float
    makespan_s: float
    energy_j: float
    return_to_base: bool

    def __post_init__(self) -> None:
        if not isinstance(self.agent_index, int) or self.agent_index < 0:
            raise ValueError("agent_index must be a non-negative integer")
        if not self.start_pose_id:
            raise ValueError("route start pose ID must be non-empty")
        object.__setattr__(self, "pose_ids", tuple(self.pose_ids))
        object.__setattr__(self, "target_ids", tuple(self.target_ids))
        object.__setattr__(self, "arrival_times_s", tuple(float(v) for v in self.arrival_times_s))
        if len(self.pose_ids) != len(self.target_ids) or len(self.pose_ids) != len(
            self.arrival_times_s
        ):
            raise ValueError("route pose, target, and arrival chains must have equal length")
        if any(not value for value in (*self.pose_ids, *self.target_ids)):
            raise ValueError("route pose and target IDs must be non-empty")
        for name in ("start_delay_s", "route_distance_m", "makespan_s", "energy_j"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if any(
            not math.isfinite(value) or value < self.start_delay_s
            for value in self.arrival_times_s
        ):
            raise ValueError("route arrival times must be finite and after the start delay")
        if not isinstance(self.return_to_base, bool):
            raise ValueError("return_to_base must be a boolean")

    def as_dict(self) -> dict:
        return {
            "agent_index": self.agent_index,
            "start_pose_id": self.start_pose_id,
            "pose_ids": list(self.pose_ids),
            "target_ids": list(self.target_ids),
            "arrival_times_s": list(self.arrival_times_s),
            "start_delay_s": self.start_delay_s,
            "route_distance_m": self.route_distance_m,
            "makespan_s": self.makespan_s,
            "energy_j": self.energy_j,
            "return_to_base": self.return_to_base,
        }


def compute_capacity_proxy(
    scenario: ScenarioSpec,
    episode: EpisodeSpec,
    manifest: TargetManifest,
    catalogue: SceneCatalogue,
) -> FleetReachabilityResult:
    """Return a non-formal diagnostic subset under a crude distance budget."""
    if manifest.scenario_hash != scenario.scenario_hash:
        raise ValueError("manifest and ScenarioSpec are not bound")
    if episode.scenario_hash != scenario.scenario_hash:
        raise ValueError("EpisodeSpec and ScenarioSpec are not bound")
    if episode.scenario_public_hash != scenario.public_hash:
        raise ValueError("EpisodeSpec public scenario binding is inconsistent")
    if scenario.catalogue_hash != catalogue.content_hash:
        raise ValueError("ScenarioSpec catalogue_hash does not match catalogue content")
    poses = {pose.pose_id: pose for pose in catalogue.legal_viewposes()}
    unknown_starts = set(episode.agent_start_pose_ids) - poses.keys()
    if unknown_starts:
        raise ValueError(f"unknown start ViewPose IDs: {sorted(unknown_starts)}")

    capacity_m = episode.fleet_size * episode.time_budget_s * 0.8
    ordered = sorted(
        manifest.targets, key=lambda target: (target.region, target.altitude_band, target.target_id)
    )
    distance = 0.0
    reachable: set[str] = set()
    for target in ordered:
        witnesses = [
            pose
            for pose in poses.values()
            if pose.visible_at_any_heading(target.position, episode.visibility)
            and catalogue.line_of_sight_clear(pose.position, target.position)
        ]
        if not witnesses:
            continue
        nearest_from_start = min(
            poses[start_id].position.distance(witness.position)
            for start_id in episode.agent_start_pose_ids
            for witness in witnesses
        )
        marginal = nearest_from_start + 3.0
        if distance + marginal <= capacity_m:
            reachable.add(target.target_id)
            distance += marginal
    return FleetReachabilityResult(
        scenario.scenario_hash,
        episode.episode_hash,
        frozenset(reachable),
        manifest.ids() - reachable,
        distance,
    )


# These values are part of the oracle ABI.  They are deliberately versioned here
# rather than hidden in a runner so an N2 artifact can be independently replayed.
BOUNDED_ORACLE_VERSION = "bounded-oracle-v1"
_MAX_SPEED_MPS = 5.0
_MAX_YAW_RATE_DEG_S = 90.0
_TARGET_DWELL_S = 1.0
_UAV_SAFETY_RADIUS_M = 1.5
_ENERGY_PER_METER_J = 12.0
_ENERGY_PER_DWELL_J = 4.0
_ENERGY_PER_TURN_J = 1.0
_COMMUNICATION_PACKET_BYTES = 128.0
_SAMPLE_STEP_S = 1.0
_EXACT_STATE_LIMIT = 250_000


@dataclass(frozen=True, slots=True)
class _RouteMetrics:
    pose_ids: tuple[str, ...]
    target_ids: tuple[str, ...]
    arrival_times_s: tuple[float, ...]
    segment_times: tuple[tuple[float, float, Vec3, Vec3], ...]
    route_distance_m: float
    makespan_s: float
    energy_j: float


@dataclass(frozen=True, slots=True)
class _SingleAgentState:
    time_s: float
    distance_m: float
    energy_j: float
    pose_ids: tuple[str, ...]
    target_ids: tuple[str, ...]
    arrival_times_s: tuple[float, ...]


def _angle_delta_deg(first: float, second: float) -> float:
    return abs((second - first + 180.0) % 360.0 - 180.0)


def _communication_delay_s(episode: EpisodeSpec) -> tuple[float, float]:
    expected_attempts = 1.0 / max(
        1e-9, 1.0 - float(episode.communication_packet_loss_rate)
    )
    packet_time_s = (_COMMUNICATION_PACKET_BYTES * 8.0) / (
        float(episode.communication_bandwidth_kbps) * 1000.0
    )
    delay_s = (
        float(episode.communication_latency_ms) / 1000.0 + packet_time_s
    ) * expected_attempts
    return delay_s, expected_attempts


def _edge_cost(
    current: object,
    waypoint: object,
    catalogue: SceneCatalogue,
) -> tuple[float, float, float] | None:
    if current.pose_id == waypoint.pose_id:
        return 0.0, 0.0, 0.0
    if not catalogue.line_of_sight_clear(current.position, waypoint.position):
        return None
    distance = current.position.distance(waypoint.position)
    yaw_time = _angle_delta_deg(current.heading_deg, waypoint.heading_deg) / _MAX_YAW_RATE_DEG_S
    travel_time = distance / _MAX_SPEED_MPS + yaw_time
    energy = distance * _ENERGY_PER_METER_J + yaw_time * _ENERGY_PER_TURN_J
    return distance, travel_time, energy


def _route_metrics(
    start_pose_id: str,
    assignments: tuple[tuple[str, str], ...],
    poses: Mapping[str, object],
    catalogue: SceneCatalogue,
    *,
    start_delay_s: float,
    communication_delay_s: float = 0.0,
) -> _RouteMetrics | None:
    """Build a conservative route with static line-of-sight and return-to-base checks."""
    start = poses[start_pose_id]
    current = start
    elapsed = float(start_delay_s)
    distance = 0.0
    energy = 0.0
    arrival_times: list[float] = []
    segments: list[tuple[float, float, Vec3, Vec3]] = []
    previous_heading = start.heading_deg

    for _target_id, pose_id in assignments:
        waypoint = poses[pose_id]
        if current.pose_id != waypoint.pose_id:
            if not catalogue.line_of_sight_clear(current.position, waypoint.position):
                return None
            segment_distance = current.position.distance(waypoint.position)
            segment_time = segment_distance / _MAX_SPEED_MPS
            yaw_time = (
                _angle_delta_deg(previous_heading, waypoint.heading_deg)
                / _MAX_YAW_RATE_DEG_S
            )
            segment_start = elapsed
            elapsed += segment_time + yaw_time
            segments.append((segment_start, elapsed, current.position, waypoint.position))
            distance += segment_distance
            energy += segment_distance * _ENERGY_PER_METER_J
            energy += yaw_time * _ENERGY_PER_TURN_J
        arrival_times.append(elapsed)
        elapsed += _TARGET_DWELL_S
        elapsed += communication_delay_s
        energy += _ENERGY_PER_DWELL_J
        current = waypoint
        previous_heading = waypoint.heading_deg

    if current.pose_id != start.pose_id:
        if not catalogue.line_of_sight_clear(current.position, start.position):
            return None
        segment_distance = current.position.distance(start.position)
        segment_time = segment_distance / _MAX_SPEED_MPS
        yaw_time = _angle_delta_deg(previous_heading, start.heading_deg) / _MAX_YAW_RATE_DEG_S
        segment_start = elapsed
        elapsed += segment_time + yaw_time
        segments.append((segment_start, elapsed, current.position, start.position))
        distance += segment_distance
        energy += segment_distance * _ENERGY_PER_METER_J
        energy += yaw_time * _ENERGY_PER_TURN_J

    return _RouteMetrics(
        tuple(pose_id for _target_id, pose_id in assignments),
        tuple(target_id for target_id, _pose_id in assignments),
        tuple(arrival_times),
        tuple(segments),
        distance,
        elapsed,
        energy,
    )


def _position_at(
    metrics: _RouteMetrics,
    time_s: float,
    start_position: Vec3,
) -> Vec3:
    if time_s <= 0.0 or not metrics.segment_times:
        return start_position
    for begin, end, first, second in metrics.segment_times:
        if time_s <= end:
            if end <= begin:
                return second
            fraction = max(0.0, min(1.0, (time_s - begin) / (end - begin)))
            return Vec3(
                first.x + fraction * (second.x - first.x),
                first.y + fraction * (second.y - first.y),
                first.z + fraction * (second.z - first.z),
            )
    return metrics.segment_times[-1][3]


def _minimum_pair_distance_continuous(
    first: _RouteMetrics,
    second: _RouteMetrics,
    first_start: Vec3,
    second_start: Vec3,
) -> float:
    """Compute the exact minimum separation over piecewise-linear motion.

    Sampling at one-second intervals can miss an inter-agent crossing.  The
    route segments are linear between every recorded boundary, so minimizing
    the relative line segment on each interval is exact for this CPU model.
    """
    max_time = max(first.makespan_s, second.makespan_s)
    boundaries = {0.0, max_time}
    boundaries.update(begin for begin, _end, _start, _finish in first.segment_times)
    boundaries.update(end for _begin, end, _start, _finish in first.segment_times)
    boundaries.update(begin for begin, _end, _start, _finish in second.segment_times)
    boundaries.update(end for _begin, end, _start, _finish in second.segment_times)
    ordered = sorted(value for value in boundaries if 0.0 <= value <= max_time)
    minimum = float("inf")
    for begin, end in zip(ordered[:-1], ordered[1:], strict=True):
        first_begin = _position_at(first, begin, first_start)
        second_begin = _position_at(second, begin, second_start)
        first_end = _position_at(first, end, first_start)
        second_end = _position_at(second, end, second_start)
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
        denominator = (
            relative_delta.x * relative_delta.x
            + relative_delta.y * relative_delta.y
            + relative_delta.z * relative_delta.z
        )
        if denominator <= 1.0e-18:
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
    return minimum if math.isfinite(minimum) else first_start.distance(second_start)


def _constraint_check(
    metrics: tuple[_RouteMetrics, ...],
    starts: tuple[object, ...],
    episode: EpisodeSpec,
) -> tuple[bool, bool, bool, float, float]:
    """Check time, energy, collision, and continuous range connectivity.

    This is not an eventual-delivery or packet-level communication model.
    Limited-network multi-agent episodes are rejected by the public oracle
    entry points until that separate temporal model exists.
    """
    # An added fleet member may remain idle.  Connectivity and collision
    # constraints apply to the active route set; otherwise increasing fleet
    # size could destroy an already feasible incumbent merely by adding a
    # disconnected parked vehicle.
    active_indices = tuple(
        index
        for index, route in enumerate(metrics)
        if route.target_ids or route.segment_times
    )
    active_metrics = tuple(metrics[index] for index in active_indices)
    active_starts = tuple(starts[index] for index in active_indices)
    time_ok = all(route.makespan_s <= episode.time_budget_s + 1e-9 for route in metrics)
    per_agent_energy = episode.energy_budget_j / episode.fleet_size
    energy_ok = all(route.energy_j <= per_agent_energy + 1e-9 for route in metrics)
    max_time = max((route.makespan_s for route in active_metrics), default=0.0)
    sample_times = {0.0, max_time}
    for route in active_metrics:
        sample_times.update(
            begin for begin, _end, _first, _second in route.segment_times
        )
        sample_times.update(end for _begin, end, _first, _second in route.segment_times)
    cursor = 0.0
    while cursor <= max_time + _SAMPLE_STEP_S:
        sample_times.add(cursor)
        cursor += _SAMPLE_STEP_S

    collision_ok = True
    communication_ok = True
    min_clearance = float("inf")
    for time_s in sorted(sample_times):
        positions = [
            _position_at(route, time_s, start.position)
            for route, start in zip(active_metrics, active_starts, strict=True)
        ]
        for index, first in enumerate(positions):
            for second in positions[index + 1 :]:
                clearance = first.distance(second)
                min_clearance = min(min_clearance, clearance)
                if clearance < _UAV_SAFETY_RADIUS_M:
                    collision_ok = False
        if len(positions) > 1:
            connected = {0}
            while True:
                additions = {
                    index
                    for index, position in enumerate(positions)
                    if index not in connected
                    and any(
                        position.distance(positions[peer]) <= episode.communication_range_m
                        for peer in connected
                    )
                }
                if not additions:
                    break
                connected.update(additions)
            if len(connected) != len(positions):
                communication_ok = False
    # Collision safety is not allowed to depend on the one-second diagnostic
    # grid.  Re-evaluate every active pair with continuous relative motion;
    # communication remains a sampled preflight until a packet oracle exists.
    for first_index, first in enumerate(active_metrics):
        for second_index in range(first_index + 1, len(active_metrics)):
            clearance = _minimum_pair_distance_continuous(
                first,
                active_metrics[second_index],
                active_starts[first_index].position,
                active_starts[second_index].position,
            )
            min_clearance = min(min_clearance, clearance)
            if clearance < _UAV_SAFETY_RADIUS_M:
                collision_ok = False
    if len(metrics) <= 1:
        min_clearance = float("inf")
    return (
        time_ok and energy_ok and collision_ok and communication_ok,
        collision_ok,
        communication_ok,
        0.0 if min_clearance == float("inf") else min_clearance,
        sum(len(route.target_ids) * _COMMUNICATION_PACKET_BYTES for route in active_metrics),
    )


def _target_candidates(
    target: object,
    poses: Mapping[str, object],
    catalogue: SceneCatalogue,
    episode: EpisodeSpec,
) -> tuple[str, ...]:
    candidates = []
    for pose_id in target.witness_pose_ids:
        pose = poses.get(pose_id)
        if pose is None or not pose.visible_from(
            target.position,
            episode.visibility,
            heading_deg=pose.heading_to_deg(target.position),
        ):
            continue
        if catalogue.line_of_sight_clear(pose.position, target.position):
            candidates.append(pose_id)
    return tuple(sorted(set(candidates)))


def _lower_bound(
    targets: tuple[object, ...],
    starts: tuple[object, ...],
    poses: Mapping[str, object],
    episode: EpisodeSpec,
) -> float:
    work = 0.0
    largest = 0.0
    for target in targets:
        best = min(
            start.position.distance(poses[pose_id].position) / _MAX_SPEED_MPS + _TARGET_DWELL_S
            for start in starts
            for pose_id in target.witness_pose_ids
            if pose_id in poses
        )
        work += best
        largest = max(largest, best)
    return max(largest, work / max(1, episode.fleet_size))


def compute_bounded_oracle(
    scenario: ScenarioSpec,
    episode: EpisodeSpec,
    manifest: TargetManifest,
    catalogue: SceneCatalogue,
) -> FleetReachabilityResult:
    """Plan a conservative, target-aware multi-agent route with auditable bounds.

    The planner is intentionally not called an optimum. It greedily assigns each
    target to the cheapest feasible agent/pose, then removes the latest assignments
    until one coherent route set satisfies return, time, energy, collision, and
    communication constraints. ``lower_bound_s`` is an optimistic travel-work bound;
    the realized makespan is the executable upper bound. Unresolved targets remain
    explicit, so they cannot be mistaken for proven impossibility.
    """
    if manifest.scenario_hash != scenario.scenario_hash:
        raise ValueError("manifest and ScenarioSpec are not bound")
    if episode.scenario_hash != scenario.scenario_hash:
        raise ValueError("EpisodeSpec and ScenarioSpec are not bound")
    if episode.scenario_public_hash != scenario.public_hash:
        raise ValueError("EpisodeSpec public scenario binding is inconsistent")
    if scenario.catalogue_hash != catalogue.content_hash:
        raise ValueError("ScenarioSpec catalogue_hash does not match catalogue content")
    if episode.fleet_size > 1 and episode.communication == "limited":
        raise ValueError(
            "limited communication requires a temporal packet-delivery oracle; "
            "the CPU bounded oracle only checks continuous connectivity"
        )

    pose_map = {pose.pose_id: pose for pose in catalogue.legal_viewposes()}
    starts = tuple(pose_map.get(pose_id) for pose_id in episode.agent_start_pose_ids)
    if any(start is None for start in starts):
        unknown = sorted(set(episode.agent_start_pose_ids) - pose_map.keys())
        raise ValueError(f"unknown start ViewPose IDs: {unknown}")
    typed_starts = tuple(start for start in starts if start is not None)
    candidate_map = {
        target.target_id: _target_candidates(target, pose_map, catalogue, episode)
        for target in manifest.targets
    }
    communication_delay_s, expected_attempts = _communication_delay_s(episode)
    unresolved = {
        target.target_id for target in manifest.targets if not candidate_map[target.target_id]
    }
    assignments: list[list[tuple[str, str]]] = [[] for _ in range(episode.fleet_size)]
    for target in sorted(manifest.targets, key=lambda item: item.target_id):
        candidates = candidate_map[target.target_id]
        if not candidates:
            continue
        best: tuple[tuple[float, float, int, str], int, str] | None = None
        for agent_index, start in enumerate(typed_starts):
            for pose_id in candidates:
                proposed = tuple((*assignments[agent_index], (target.target_id, pose_id)))
                route = _route_metrics(
                    start.pose_id,
                    proposed,
                    pose_map,
                    catalogue,
                    start_delay_s=0.0,
                    communication_delay_s=communication_delay_s,
                )
                if route is None:
                    continue
                if route.makespan_s > episode.time_budget_s + 1e-9:
                    continue
                if route.energy_j > episode.energy_budget_j / episode.fleet_size + 1e-9:
                    continue
                provisional = list(assignments)
                provisional[agent_index] = list(proposed)
                all_routes = tuple(
                    _route_metrics(
                        typed_starts[index].pose_id,
                        tuple(provisional[index]),
                        pose_map,
                        catalogue,
                        start_delay_s=0.0,
                        communication_delay_s=communication_delay_s,
                    )
                    for index in range(episode.fleet_size)
                )
                if any(route_item is None for route_item in all_routes):
                    continue
                score = (
                    max(route_item.makespan_s for route_item in all_routes if route_item),
                    route.makespan_s,
                    agent_index,
                    pose_id,
                )
                if best is None or score < best[0]:
                    best = (score, agent_index, pose_id)
        if best is None:
            unresolved.add(target.target_id)
        else:
            _score, agent_index, pose_id = best
            assignments[agent_index].append((target.target_id, pose_id))

    # A route set can fail only after all agents are considered together. Remove
    # latest work deterministically until one executable set remains.
    delays = tuple(0.5 * index for index in range(episode.fleet_size))
    selected_delays = delays
    metrics: tuple[_RouteMetrics, ...] = ()
    while True:
        candidate_metrics = tuple(
            _route_metrics(
                typed_starts[index].pose_id,
                tuple(assignments[index]),
                pose_map,
                catalogue,
                start_delay_s=selected_delays[index],
                communication_delay_s=communication_delay_s,
            )
            for index in range(episode.fleet_size)
        )
        if all(route is not None for route in candidate_metrics):
            resolved_metrics = tuple(route for route in candidate_metrics if route is not None)
            valid, collision_ok, communication_ok, _clearance, _bytes = _constraint_check(
                resolved_metrics, typed_starts, episode
            )
            if valid:
                metrics = resolved_metrics
                break
            if not any(assignments):
                metrics = resolved_metrics
                break
        non_empty = [index for index, route in enumerate(assignments) if route]
        if not non_empty:
            metrics = tuple(
                _route_metrics(
                    typed_starts[index].pose_id,
                    (),
                    pose_map,
                    catalogue,
                    start_delay_s=selected_delays[index],
                    communication_delay_s=communication_delay_s,
                )
                for index in range(episode.fleet_size)
            )
            break
        drop_agent = max(
            non_empty,
            key=lambda index: (
                assignments[index][-1][0],
                index,
            ),
        )
        unresolved.add(assignments[drop_agent].pop()[0])

    # The planner is bounded and greedy, so adding agents can otherwise make
    # its assignment order regress.  For nested fleet sizes, inherit the
    # smaller-fleet incumbent whenever it is strictly better and still fits
    # the current per-agent constraints.  This is a monotonicity guard, not an
    # optimality claim; the added agents remain explicitly idle in the route
    # evidence and are excluded from active-route connectivity checks.
    nested_incumbent_used = False
    nested_parent_size: int | None = None
    if episode.fleet_size > 1:
        parent_size = episode.fleet_size // 2
        parent_episode = replace(
            episode,
            fleet_size=parent_size,
            agent_start_pose_ids=episode.agent_start_pose_ids[:parent_size],
            # Preserve the current per-agent energy allowance while building
            # the incumbent; the episode contract stores a fleet-total budget.
            energy_budget_j=episode.energy_budget_j * parent_size / episode.fleet_size,
        )
        parent_result = compute_bounded_oracle(scenario, parent_episode, manifest, catalogue)
        current_ids = frozenset(
            target_id for route in assignments for target_id, _pose_id in route
        )
        if (
            len(parent_result.reachable_ids) > len(current_ids)
            and parent_result.reachable_ids.issuperset(current_ids)
        ):
            inherited = [
                list(zip(route.target_ids, route.pose_ids, strict=True))
                for route in parent_result.agent_routes
            ]
            inherited.extend([[] for _ in range(episode.fleet_size - parent_size)])
            inherited_ids = {
                target_id for route in inherited for target_id, _pose_id in route
            }
            if not inherited_ids.issubset(
                {
                    target_id
                    for target_id, candidates in candidate_map.items()
                    if candidates
                }
            ):
                inherited = []
            inherited_delays = tuple(0.5 * index for index in range(episode.fleet_size))
            inherited_metrics = (
                tuple(
                    _route_metrics(
                        typed_starts[index].pose_id,
                        tuple(inherited[index]),
                        pose_map,
                        catalogue,
                        start_delay_s=inherited_delays[index],
                        communication_delay_s=communication_delay_s,
                    )
                    for index in range(episode.fleet_size)
                )
                if inherited
                else ()
            )
            if inherited and all(route is not None for route in inherited_metrics):
                typed_inherited = tuple(route for route in inherited_metrics if route is not None)
                inherited_valid, _collision, _communication, _clearance, _bytes = (
                    _constraint_check(typed_inherited, typed_starts, episode)
                )
                if inherited_valid:
                    assignments = inherited
                    selected_delays = inherited_delays
                    metrics = typed_inherited
                    nested_incumbent_used = True
                    nested_parent_size = parent_size

    resolved_ids = frozenset(
        target_id for route in assignments for target_id, _pose_id in route
    )
    # Recompute the final loss set from the selected route evidence.  The
    # greedy failure ledger may describe a route set that was superseded by a
    # nested-fleet incumbent and must never leak into the returned partition.
    unresolved_ids = manifest.ids() - resolved_ids
    route_evidence = tuple(
        AgentRouteEvidence(
            index,
            typed_starts[index].pose_id,
            route.pose_ids,
            route.target_ids,
            route.arrival_times_s,
            selected_delays[index],
            route.route_distance_m,
            route.makespan_s,
            route.energy_j,
            True,
        )
        for index, route in enumerate(metrics)
    )
    valid, collision_ok, communication_ok, min_clearance, communication_bytes = _constraint_check(
        metrics, typed_starts, episode
    )
    cooperation = audit_route_cooperation(
        episode, catalogue, tuple(route.pose_ids for route in metrics)
    )
    makespan = max((route.makespan_s for route in metrics), default=0.0)
    selected_targets = tuple(
        target for target in manifest.targets if target.target_id in resolved_ids
    )
    lower_bound = _lower_bound(selected_targets, typed_starts, pose_map, episode)
    upper_bound = makespan
    gap = max(0.0, (upper_bound - lower_bound) / max(lower_bound, 1e-9))
    status = {
        "kinematics": True,
        "static_geometry": True,
        "return_to_base": all(route.return_to_base for route in route_evidence),
        "time_budget": all(route.makespan_s <= episode.time_budget_s + 1e-9 for route in metrics),
        "energy_budget": all(
            route.energy_j <= episode.energy_budget_j / episode.fleet_size + 1e-9
            for route in metrics
        ),
        "collision_avoidance": collision_ok,
        "continuous_connectivity_preflight": communication_ok,
        "cooperative_route_diversity": cooperation.route_diversity,
        "cooperative_coverage_decomposition": cooperation.coverage_decomposition,
        "potential_contact_graph_connected": cooperation.potential_contact_graph_connected,
        "cooperative_geometry_preflight": cooperation.geometry_preflight_admitted,
        "realized_cooperation_evidence": False,
        "executable": valid,
    }
    return FleetReachabilityResult(
        scenario.scenario_hash,
        episode.episode_hash,
        resolved_ids,
        unresolved_ids,
        sum(route.route_distance_m for route in metrics),
        evidence_kind=BOUNDED_ORACLE_VERSION,
        formal=False,
        optimality_gap=gap,
        agent_routes=route_evidence,
        makespan_s=makespan,
        lower_bound_s=lower_bound,
        upper_bound_s=upper_bound,
        constraint_status=status,
        unresolved_ids=unresolved_ids,
        solver_version=BOUNDED_ORACLE_VERSION,
        communication_bytes=len(resolved_ids) * _COMMUNICATION_PACKET_BYTES * expected_attempts,
        communication_latency_s=len(resolved_ids) * communication_delay_s,
        minimum_clearance_m=min_clearance,
        solver_metadata={
            **cooperation.as_solver_metadata(),
            "nested_fleet_incumbent_used": nested_incumbent_used,
            "nested_fleet_parent_size": nested_parent_size,
        },
    )


def compute_exact_single_agent_oracle(
    scenario: ScenarioSpec,
    episode: EpisodeSpec,
    manifest: TargetManifest,
    catalogue: SceneCatalogue,
    *,
    max_targets: int = 12,
) -> FleetReachabilityResult:
    """Exhaustively solve a small one-agent instance under the oracle ABI.

    The dynamic program keeps a Pareto frontier in (time, energy) for every
    visited-target subset and final ViewPose. It proves the largest executable
    target subset for the declared CPU kinematics and communication model, but
    it is not a native Isaac certificate and is intentionally limited to small
    single-agent instances.
    """
    if episode.fleet_size != 1:
        raise ValueError("exact single-agent oracle requires fleet_size=1")
    if len(manifest.targets) > max_targets:
        raise ValueError(f"exact single-agent oracle supports at most {max_targets} targets")
    if max_targets < 1:
        raise ValueError("max_targets must be positive")
    if manifest.scenario_hash != scenario.scenario_hash:
        raise ValueError("manifest and ScenarioSpec are not bound")
    if episode.scenario_hash != scenario.scenario_hash:
        raise ValueError("EpisodeSpec and ScenarioSpec are not bound")
    if episode.scenario_public_hash != scenario.public_hash:
        raise ValueError("EpisodeSpec public scenario binding is inconsistent")
    if scenario.catalogue_hash != catalogue.content_hash:
        raise ValueError("ScenarioSpec catalogue_hash does not match catalogue content")

    pose_map = {pose.pose_id: pose for pose in catalogue.legal_viewposes()}
    start = pose_map.get(episode.agent_start_pose_ids[0])
    if start is None:
        raise ValueError(f"unknown start ViewPose ID: {episode.agent_start_pose_ids[0]}")
    candidate_map = {
        target.target_id: _target_candidates(target, pose_map, catalogue, episode)
        for target in manifest.targets
    }
    targets = tuple(manifest.targets)
    target_index = {target.target_id: index for index, target in enumerate(targets)}
    communication_delay_s, expected_attempts = _communication_delay_s(episode)
    frontiers: dict[tuple[int, str], list[_SingleAgentState]] = {
        (0, start.pose_id): [_SingleAgentState(0.0, 0.0, 0.0, (), (), ())]
    }
    state_count = 1

    def insert(key: tuple[int, str], state: _SingleAgentState) -> None:
        nonlocal state_count
        existing = frontiers.setdefault(key, [])
        if any(
            candidate.time_s <= state.time_s + 1e-9
            and candidate.energy_j <= state.energy_j + 1e-9
            for candidate in existing
        ):
            return
        before = len(existing)
        existing[:] = [
            candidate
            for candidate in existing
            if not (
                state.time_s <= candidate.time_s + 1e-9
                and state.energy_j <= candidate.energy_j + 1e-9
            )
        ]
        existing.append(state)
        state_count += len(existing) - before
        if state_count > _EXACT_STATE_LIMIT:
            raise ValueError(
                "exact single-agent oracle state budget exceeded; no exact result was produced"
            )

    for mask in range(1 << len(targets)):
        states = [
            (key[1], state)
            for key, values in frontiers.items()
            if key[0] == mask
            for state in values
        ]
        for current_pose_id, state in states:
            current = pose_map[current_pose_id]
            for target in targets:
                bit = 1 << target_index[target.target_id]
                if mask & bit:
                    continue
                for pose_id in candidate_map[target.target_id]:
                    waypoint = pose_map[pose_id]
                    edge = _edge_cost(current, waypoint, catalogue)
                    if edge is None:
                        continue
                    distance, travel_time, travel_energy = edge
                    next_time = state.time_s + travel_time + _TARGET_DWELL_S + communication_delay_s
                    next_energy = state.energy_j + travel_energy + _ENERGY_PER_DWELL_J
                    if next_time > episode.time_budget_s + 1e-9:
                        continue
                    if next_energy > episode.energy_budget_j + 1e-9:
                        continue
                    insert(
                        (mask | bit, pose_id),
                        _SingleAgentState(
                            next_time,
                            state.distance_m + distance,
                            next_energy,
                            (*state.pose_ids, pose_id),
                            (*state.target_ids, target.target_id),
                            (*state.arrival_times_s, state.time_s + travel_time),
                        ),
                    )

    best: tuple[int, float, float, _SingleAgentState, _RouteMetrics] | None = None
    for (mask, pose_id), states in frontiers.items():
        current = pose_map[pose_id]
        for state in states:
            edge = _edge_cost(current, start, catalogue)
            if edge is None:
                continue
            distance, travel_time, travel_energy = edge
            makespan = state.time_s + travel_time
            energy = state.energy_j + travel_energy
            if makespan > episode.time_budget_s + 1e-9 or energy > episode.energy_budget_j + 1e-9:
                continue
            assignments = tuple(zip(state.target_ids, state.pose_ids, strict=True))
            route = _route_metrics(
                start.pose_id,
                assignments,
                pose_map,
                catalogue,
                start_delay_s=0.0,
                communication_delay_s=communication_delay_s,
            )
            if route is None:
                continue
            score = (mask.bit_count(), -makespan, -energy)
            best_score = None if best is None else (best[0], -best[1], -best[2])
            if best is None or score > best_score:
                best = (mask.bit_count(), makespan, energy, state, route)

    if best is None:
        empty_route = _route_metrics(
            start.pose_id,
            (),
            pose_map,
            catalogue,
            start_delay_s=0.0,
            communication_delay_s=communication_delay_s,
        )
        if empty_route is None:
            raise ValueError("start ViewPose cannot return to itself")
        best = (0, 0.0, 0.0, _SingleAgentState(0.0, 0.0, 0.0, (), (), ()), empty_route)

    _count, _makespan, _energy, state, route = best
    reachable = frozenset(state.target_ids)
    unresolved = manifest.ids() - reachable
    route_evidence = AgentRouteEvidence(
        0,
        start.pose_id,
        route.pose_ids,
        route.target_ids,
        route.arrival_times_s,
        0.0,
        route.route_distance_m,
        route.makespan_s,
        route.energy_j,
        True,
    )
    lower_bound = _lower_bound(
        tuple(target for target in targets if target.target_id in reachable),
        (start,),
        pose_map,
        episode,
    )
    return FleetReachabilityResult(
        scenario.scenario_hash,
        episode.episode_hash,
        reachable,
        unresolved,
        route.route_distance_m,
        evidence_kind="exact-single-agent-v1",
        formal=False,
        optimality_gap=0.0,
        agent_routes=(route_evidence,),
        makespan_s=route.makespan_s,
        lower_bound_s=lower_bound,
        upper_bound_s=route.makespan_s,
        constraint_status={
            "kinematics": True,
            "static_geometry": True,
            "return_to_base": True,
            "time_budget": True,
            "energy_budget": True,
            "collision_avoidance": True,
            "continuous_connectivity_preflight": True,
            "executable": True,
        },
        unresolved_ids=unresolved,
        solver_version="exact-single-agent-v1",
        communication_bytes=len(reachable) * _COMMUNICATION_PACKET_BYTES * expected_attempts,
        communication_latency_s=len(reachable) * communication_delay_s,
        minimum_clearance_m=0.0,
        solver_metadata={
            "exact_within_cpu_model": True,
            "formal_boundary": (
                "exact target routing under the CPU catalogue is not native N1/N2 evidence"
            ),
        },
    )


EXACT_TWO_AGENT_VERSION = "exact-two-agent-partition-v1"


def _enumerate_exact_single_agent_routes(
    targets: tuple[object, ...],
    start: object,
    episode: EpisodeSpec,
    poses: Mapping[str, object],
    catalogue: SceneCatalogue,
    *,
    max_targets: int,
) -> dict[int, _RouteMetrics]:
    """Compute one deterministic best route for every feasible target subset.

    This is the shared DP cache for the two-agent partition diagnostic.  It is
    intentionally separate from the public result-producing single-agent
    wrapper so the partition loop never reruns an identical subset search.
    """
    if len(targets) > max_targets:
        raise ValueError(f"exact route enumeration supports at most {max_targets} targets")
    candidate_map = {
        target.target_id: _target_candidates(target, poses, catalogue, episode)
        for target in targets
    }
    edge_cache: dict[tuple[str, str], tuple[float, float, float] | None] = {}

    def cached_edge(
        current_pose_id: str, waypoint_pose_id: str
    ) -> tuple[float, float, float] | None:
        key = (current_pose_id, waypoint_pose_id)
        if key not in edge_cache:
            edge_cache[key] = _edge_cost(
                poses[current_pose_id], poses[waypoint_pose_id], catalogue
            )
        return edge_cache[key]

    target_index = {target.target_id: index for index, target in enumerate(targets)}
    communication_delay_s, _expected_attempts = _communication_delay_s(episode)
    frontiers: dict[tuple[int, str], list[_SingleAgentState]] = {
        (0, start.pose_id): [_SingleAgentState(0.0, 0.0, 0.0, (), (), ())]
    }
    state_count = 1

    def insert(key: tuple[int, str], state: _SingleAgentState) -> None:
        nonlocal state_count
        existing = frontiers.setdefault(key, [])
        if any(
            candidate.time_s <= state.time_s + 1e-9
            and candidate.energy_j <= state.energy_j + 1e-9
            for candidate in existing
        ):
            return
        before = len(existing)
        existing[:] = [
            candidate
            for candidate in existing
            if not (
                state.time_s <= candidate.time_s + 1e-9
                and state.energy_j <= candidate.energy_j + 1e-9
            )
        ]
        existing.append(state)
        state_count += len(existing) - before
        if state_count > _EXACT_STATE_LIMIT:
            raise ValueError(
                "exact route enumeration state budget exceeded; no exact result was produced"
            )

    for mask in range(1 << len(targets)):
        states = [
            (key[1], state)
            for key, values in frontiers.items()
            if key[0] == mask
            for state in values
        ]
        for current_pose_id, state in states:
            for target in targets:
                bit = 1 << target_index[target.target_id]
                if mask & bit:
                    continue
                for pose_id in candidate_map[target.target_id]:
                    edge = cached_edge(current_pose_id, pose_id)
                    if edge is None:
                        continue
                    distance, travel_time, travel_energy = edge
                    next_time = (
                        state.time_s
                        + travel_time
                        + _TARGET_DWELL_S
                        + communication_delay_s
                    )
                    next_energy = state.energy_j + travel_energy + _ENERGY_PER_DWELL_J
                    if (
                        next_time > episode.time_budget_s + 1e-9
                        or next_energy > episode.energy_budget_j + 1e-9
                    ):
                        continue
                    insert(
                        (mask | bit, pose_id),
                        _SingleAgentState(
                            next_time,
                            state.distance_m + distance,
                            next_energy,
                            (*state.pose_ids, pose_id),
                            (*state.target_ids, target.target_id),
                            (*state.arrival_times_s, state.time_s + travel_time),
                        ),
                    )

    best: dict[int, tuple[tuple[float, float, float, tuple[str, ...]], _RouteMetrics]] = {}
    for (mask, pose_id), states in frontiers.items():
        for state in states:
            edge = cached_edge(pose_id, start.pose_id)
            if edge is None:
                continue
            _distance, travel_time, travel_energy = edge
            if (
                state.time_s + travel_time > episode.time_budget_s + 1e-9
                or state.energy_j + travel_energy > episode.energy_budget_j + 1e-9
            ):
                continue
            route = _route_metrics(
                start.pose_id,
                tuple(zip(state.target_ids, state.pose_ids, strict=True)),
                poses,
                catalogue,
                start_delay_s=0.0,
                communication_delay_s=communication_delay_s,
            )
            if route is None:
                continue
            score = (
                route.makespan_s,
                route.energy_j,
                route.route_distance_m,
                route.pose_ids,
            )
            current_best = best.get(mask)
            if current_best is None or score < current_best[0]:
                best[mask] = (score, route)
    return {mask: value[1] for mask, value in best.items()}


def compute_exact_two_agent_partition_oracle(
    scenario: ScenarioSpec,
    episode: EpisodeSpec,
    manifest: TargetManifest,
    catalogue: SceneCatalogue,
    *,
    max_targets: int = 10,
    max_partition_evaluations: int = 200_000,
) -> FleetReachabilityResult:
    """Exhaustively check small two-agent target partitions under the CPU ABI.

    Each disjoint assignment of targets to the two agents is solved with the
    single-agent Pareto solver, then the resulting pair is checked jointly for
    time, energy, collision clearance, return-to-base, and communication
    connectivity.  The single-agent Pareto frontier is deliberately not a
    formal multi-agent optimum because a dominated solo route could sometimes
    avoid a collision; consequently this evidence is ``formal=False`` and is
    only a bounded CPU diagnostic until a joint native solver exists.
    """
    if episode.fleet_size != 2:
        raise ValueError("exact two-agent partition oracle requires fleet_size=2")
    if max_targets < 1:
        raise ValueError("max_targets must be positive")
    if len(manifest.targets) > max_targets:
        raise ValueError(f"exact two-agent partition supports at most {max_targets} targets")
    if max_partition_evaluations < 1:
        raise ValueError("max_partition_evaluations must be positive")
    if manifest.scenario_hash != scenario.scenario_hash:
        raise ValueError("manifest and ScenarioSpec are not bound")
    if episode.scenario_hash != scenario.scenario_hash:
        raise ValueError("EpisodeSpec and ScenarioSpec are not bound")
    if episode.scenario_public_hash != scenario.public_hash:
        raise ValueError("EpisodeSpec public scenario binding is inconsistent")
    if scenario.catalogue_hash != catalogue.content_hash:
        raise ValueError("ScenarioSpec catalogue_hash does not match catalogue content")
    if episode.communication == "limited":
        raise ValueError(
            "limited communication requires a temporal packet-delivery oracle; "
            "the CPU two-agent oracle only checks continuous connectivity"
        )

    targets = tuple(manifest.targets)
    target_count = len(targets)
    all_mask = (1 << target_count) - 1
    pose_map = {pose.pose_id: pose for pose in catalogue.legal_viewposes()}
    starts = tuple(pose_map.get(pose_id) for pose_id in episode.agent_start_pose_ids)
    if any(start is None for start in starts):
        unknown = sorted(set(episode.agent_start_pose_ids) - pose_map.keys())
        raise ValueError(f"unknown start ViewPose IDs: {unknown}")
    typed_starts = tuple(start for start in starts if start is not None)
    communication_delay_s, expected_attempts = _communication_delay_s(episode)

    # Cache every feasible solo subset with one DP per agent.  The partition
    # loop below only combines cached routes, so runtime is bounded by two
    # exponential DPs plus a small 3^N joint-assignment scan.
    solo_episodes = tuple(
        replace(
            episode,
            fleet_size=1,
            agent_start_pose_ids=(episode.agent_start_pose_ids[index],),
            energy_budget_j=episode.energy_budget_j / episode.fleet_size,
        )
        for index in range(2)
    )
    solo_routes = tuple(
        _enumerate_exact_single_agent_routes(
            targets,
            typed_starts[index],
            solo_episodes[index],
            pose_map,
            catalogue,
            max_targets=max_targets,
        )
        for index in range(2)
    )

    best: tuple[
        tuple[object, ...],
        _RouteMetrics,
        _RouteMetrics,
        float,
        float,
        bool,
        bool,
    ] | None = None
    evaluations = 0
    for first_mask in range(1 << target_count):
        remaining = all_mask ^ first_mask
        second_mask = remaining
        while True:
            evaluations += 1
            if evaluations > max_partition_evaluations:
                raise ValueError(
                    "exact two-agent partition evaluation budget exceeded; "
                    "no exact result was produced"
                )
            first_route = solo_routes[0].get(first_mask)
            second_route = solo_routes[1].get(second_mask)
            if first_route is not None and second_route is not None:
                valid, collision_ok, communication_ok, clearance, _bytes = _constraint_check(
                    (first_route, second_route), typed_starts, episode
                )
                reachable = frozenset(first_route.target_ids + second_route.target_ids)
                makespan = max(first_route.makespan_s, second_route.makespan_s)
                energy = first_route.energy_j + second_route.energy_j
                score = (
                    len(reachable),
                    -makespan,
                    -energy,
                    tuple(sorted(reachable)),
                )
                if valid and (best is None or score > best[0]):
                    best = (
                        score,
                        first_route,
                        second_route,
                        clearance,
                        makespan,
                        collision_ok,
                        communication_ok,
                    )
            if second_mask == 0:
                break
            second_mask = (second_mask - 1) & remaining

    if best is None:
        raise ValueError(
            "no jointly executable two-agent partition exists under the CPU constraints"
        )

    (
        _score,
        first_route,
        second_route,
        minimum_clearance,
        makespan,
        collision_ok,
        communication_ok,
    ) = best
    reachable = frozenset(first_route.target_ids + second_route.target_ids)
    unresolved = manifest.ids() - reachable
    selected_targets = tuple(target for target in targets if target.target_id in reachable)
    lower_bound = _lower_bound(selected_targets, typed_starts, pose_map, episode)
    gap = max(0.0, (makespan - lower_bound) / max(lower_bound, 1e-9))
    routes = (
        AgentRouteEvidence(
            0,
            typed_starts[0].pose_id,
            first_route.pose_ids,
            first_route.target_ids,
            first_route.arrival_times_s,
            0.0,
            first_route.route_distance_m,
            first_route.makespan_s,
            first_route.energy_j,
            True,
        ),
        AgentRouteEvidence(
            1,
            typed_starts[1].pose_id,
            second_route.pose_ids,
            second_route.target_ids,
            second_route.arrival_times_s,
            0.0,
            second_route.route_distance_m,
            second_route.makespan_s,
            second_route.energy_j,
            True,
        ),
    )
    time_ok = all(route.makespan_s <= episode.time_budget_s + 1e-9 for route in routes)
    energy_ok = all(
        route.energy_j <= episode.energy_budget_j / episode.fleet_size + 1e-9
        for route in routes
    )
    communication_bytes = len(reachable) * _COMMUNICATION_PACKET_BYTES * expected_attempts
    cooperation = audit_route_cooperation(
        episode, catalogue, (first_route.pose_ids, second_route.pose_ids)
    )
    return FleetReachabilityResult(
        scenario.scenario_hash,
        episode.episode_hash,
        reachable,
        unresolved,
        sum(route.route_distance_m for route in routes),
        evidence_kind=EXACT_TWO_AGENT_VERSION,
        formal=False,
        optimality_gap=gap,
        agent_routes=routes,
        makespan_s=makespan,
        lower_bound_s=lower_bound,
        upper_bound_s=makespan,
        constraint_status={
            "kinematics": True,
            "static_geometry": True,
            "return_to_base": all(route.return_to_base for route in routes),
            "time_budget": time_ok,
            "energy_budget": energy_ok,
            "collision_avoidance": collision_ok,
            "continuous_connectivity_preflight": communication_ok,
            "cooperative_route_diversity": cooperation.route_diversity,
            "cooperative_coverage_decomposition": cooperation.coverage_decomposition,
            "potential_contact_graph_connected": cooperation.potential_contact_graph_connected,
            "cooperative_geometry_preflight": cooperation.geometry_preflight_admitted,
            "realized_cooperation_evidence": False,
            "executable": True,
        },
        unresolved_ids=unresolved,
        solver_version=EXACT_TWO_AGENT_VERSION,
        communication_bytes=communication_bytes,
        communication_latency_s=len(reachable) * communication_delay_s,
        minimum_clearance_m=minimum_clearance,
        solver_metadata={
            **cooperation.as_solver_metadata(),
            "target_count": target_count,
            "partition_evaluations": evaluations,
            "max_targets": max_targets,
            "max_partition_evaluations": max_partition_evaluations,
            "joint_collision_and_connectivity_check": True,
            "formal_boundary": (
                "solo Pareto frontiers are exact; joint native optimum is not certified"
            ),
        },
    )
