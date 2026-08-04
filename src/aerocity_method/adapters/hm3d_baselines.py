"""Target-free joint candidates for the HM3D P07 weak-baseline matrix.

This module is deliberately a clean-room implementation.  It borrows the
useful *protocol* lesson from ``md_qd_swarm`` -- all methods must face the
same public state, action authority, guard and receipt contract -- without
importing City-Lite routes, controllers, targets or performance evidence.

The module does not execute a flight and cannot produce a P07 result.  It
builds a common set of high-level multi-UAV waypoint candidates.  A separate
Isaac/CF2X runtime must authorize and execute one selected candidate before a
real execution receipt or exploration score can exist.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import combinations
from typing import Any

from aerocity_method.contracts.io import canonical_sha256, finite_number, require_identifier
from aerocity_method.contracts.models import (
    CandidateFragmentManifest,
    FragmentInstance,
    FragmentTypeSignature,
    PublicMethodContext,
)
from aerocity_method.contracts.privacy import walk_public_payload

Point3 = tuple[float, float, float]
BASELINE_STRATEGIES = frozenset({"random", "frontier_3d", "auction"})
TRANSIT_TIMING_SCHEMA_VERSION = "hm3d-conservative-transit-timing-v1"


def _point3(values: Sequence[float], name: str) -> Point3:
    if len(values) != 3:
        raise ValueError(f"{name} must contain three coordinates")
    return tuple(finite_number(value, f"{name}[{index}]") for index, value in enumerate(values))  # type: ignore[return-value]


def _distance(left: Point3, right: Point3) -> float:
    return math.sqrt(sum((left[index] - right[index]) ** 2 for index in range(3)))


def _path_length_m(path_m: Sequence[Point3]) -> float:
    path = tuple(path_m)
    if len(path) < 2:
        raise ValueError("transit path requires at least two points")
    return sum(_distance(start, end) for start, end in zip(path[:-1], path[1:], strict=True))


@dataclass(frozen=True, slots=True)
class ConservativeTransitTimingModel:
    """A shared, receipt-calibrated upper-envelope model for CF2X transit.

    The model deliberately consumes only a guarded public 3D path.  Its
    effective speed is not a controller set-point: it is the slowest
    receipt-calibrated path-tracking rate after a fixed convergence margin.
    This makes all P07 selectors reject routes that cannot plausibly finish
    before observation dwell begins, instead of treating a nominal 1.5 m/s
    command as a physical guarantee.

    Independent turn and vertical coefficients are intentionally absent until
    a diverse calibration cohort identifies them.  Both effects remain in the
    measured 3D polyline and the model's upper envelope; inventing coefficients
    from repeated versions of the same two routes would be less conservative.
    """

    calibration_id: str
    effective_speed_mps: float
    tracking_margin_s: float
    schema_version: str = TRANSIT_TIMING_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != TRANSIT_TIMING_SCHEMA_VERSION:
            raise ValueError("transit timing model schema version mismatch")
        require_identifier(self.calibration_id, "calibration_id")
        speed = finite_number(self.effective_speed_mps, "effective_speed_mps")
        margin = finite_number(self.tracking_margin_s, "tracking_margin_s")
        if speed <= 0.0:
            raise ValueError("effective_speed_mps must be positive")
        if margin < 0.0:
            raise ValueError("tracking_margin_s must be non-negative")
        object.__setattr__(self, "effective_speed_mps", speed)
        object.__setattr__(self, "tracking_margin_s", margin)

    def estimate_seconds(self, path_m: Sequence[Point3]) -> float:
        """Return a conservative planned duration for a guarded 3D polyline."""

        return _path_length_m(path_m) / self.effective_speed_mps + self.tracking_margin_s

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "calibration_id": self.calibration_id,
            "effective_speed_mps": self.effective_speed_mps,
            "tracking_margin_s": self.tracking_margin_s,
            "formula": (
                "three_dimensional_polyline_length_m / effective_speed_mps + tracking_margin_s"
            ),
            "turn_and_vertical_terms": "unidentified_in_current_cohort_not_imputed",
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ConservativeTransitTimingModel:
        if not isinstance(payload, Mapping):
            raise TypeError("transit timing model payload must be a mapping")
        return cls(
            calibration_id=payload["calibration_id"],
            effective_speed_mps=payload["effective_speed_mps"],
            tracking_margin_s=payload["tracking_margin_s"],
            schema_version=payload.get("schema_version", ""),
        )


@dataclass(frozen=True, slots=True)
class PublicAgentPose:
    """One method-visible vehicle state at a high-level decision boundary."""

    agent_id: str
    position_m: Point3
    remaining_energy_fraction: float
    communication_degree: int

    def __post_init__(self) -> None:
        require_identifier(self.agent_id, "agent_id")
        object.__setattr__(self, "position_m", _point3(self.position_m, "position_m"))
        energy = finite_number(self.remaining_energy_fraction, "remaining_energy_fraction")
        if not 0.0 <= energy <= 1.0:
            raise ValueError("remaining_energy_fraction must be in [0, 1]")
        if (
            not isinstance(self.communication_degree, int)
            or isinstance(self.communication_degree, bool)
            or self.communication_degree < 0
        ):
            raise ValueError("communication_degree must be a non-negative integer")
        object.__setattr__(self, "remaining_energy_fraction", energy)

    def to_dict(self) -> dict[str, object]:
        return {
            "agent_id": self.agent_id,
            "position_m": self.position_m,
            "remaining_energy_fraction": self.remaining_energy_fraction,
            "communication_degree": self.communication_degree,
        }


@dataclass(frozen=True, slots=True)
class PublicFrontier:
    """A candidate view location extracted from public sparse-range mapping."""

    frontier_id: str
    position_m: Point3
    information_gain: float
    traversal_risk: float
    source_agent_id: str | None = None

    def __post_init__(self) -> None:
        require_identifier(self.frontier_id, "frontier_id")
        object.__setattr__(self, "position_m", _point3(self.position_m, "frontier_position_m"))
        gain = finite_number(self.information_gain, "information_gain")
        risk = finite_number(self.traversal_risk, "traversal_risk")
        if gain < 0.0 or not 0.0 <= risk <= 1.0:
            raise ValueError("frontier gain must be non-negative and risk must be in [0, 1]")
        if self.source_agent_id is not None:
            require_identifier(self.source_agent_id, "source_agent_id")
        object.__setattr__(self, "information_gain", gain)
        object.__setattr__(self, "traversal_risk", risk)

    def to_dict(self) -> dict[str, object]:
        return {
            "frontier_id": self.frontier_id,
            "position_m": self.position_m,
            "information_gain": self.information_gain,
            "traversal_risk": self.traversal_risk,
            "source_agent_id": self.source_agent_id,
        }


@dataclass(frozen=True, slots=True)
class PublicSearchState:
    """Strictly public input shared by every ranked P07 method.

    ``frontiers`` may only originate from the frozen sparse-range observation
    schedule.  The state contains no target identity, target distance, full
    mesh or evaluator ESDF.  The runtime safety guard remains evaluator-side;
    it receives a candidate after selection, not as a policy feature.
    """

    context: PublicMethodContext
    agents: tuple[PublicAgentPose, ...]
    frontiers: tuple[PublicFrontier, ...]
    decision_start_s: float
    decision_duration_s: float
    transit_timing_model: ConservativeTransitTimingModel
    observe_dwell_s: float
    # Isolated unit fixtures retain the development contract default; every
    # real P07 worker passes the hash-bound communication-contract value.
    communication_range_m: float = 10.0

    def __post_init__(self) -> None:
        agents = tuple(sorted(self.agents, key=lambda item: item.agent_id))
        if not agents:
            raise ValueError("public search state needs at least one agent")
        agent_ids = tuple(item.agent_id for item in agents)
        if len(set(agent_ids)) != len(agent_ids):
            raise ValueError("public search state has duplicate agent IDs")
        context_ids = tuple(agent_id for agent_id, _ in self.context.agent_features)
        if agent_ids != context_ids:
            raise ValueError("public agent states must match PublicMethodContext exactly")
        frontiers = tuple(sorted(self.frontiers, key=lambda item: item.frontier_id))
        if len(frontiers) < len(agents):
            raise ValueError("public search state needs at least one frontier per agent")
        if len({item.frontier_id for item in frontiers}) != len(frontiers):
            raise ValueError("public search state has duplicate frontier IDs")
        sources = {frontier.source_agent_id for frontier in frontiers}
        if not {source for source in sources if source is not None} <= set(agent_ids):
            raise ValueError("public frontier source must match a public agent")
        start = finite_number(self.decision_start_s, "decision_start_s")
        duration = finite_number(self.decision_duration_s, "decision_duration_s")
        dwell = finite_number(self.observe_dwell_s, "observe_dwell_s")
        communication_range = finite_number(self.communication_range_m, "communication_range_m")
        if start < 0.0 or duration <= 0.0 or dwell <= 0.0:
            raise ValueError("decision timing and dwell must be positive")
        if communication_range <= 0.0:
            raise ValueError("communication_range_m must be positive")
        if not isinstance(self.transit_timing_model, ConservativeTransitTimingModel):
            raise TypeError("transit_timing_model must be a ConservativeTransitTimingModel")
        if dwell > duration:
            raise ValueError("observe dwell cannot exceed decision duration")
        object.__setattr__(self, "agents", agents)
        object.__setattr__(self, "frontiers", frontiers)
        object.__setattr__(self, "decision_start_s", start)
        object.__setattr__(self, "decision_duration_s", duration)
        object.__setattr__(self, "observe_dwell_s", dwell)
        object.__setattr__(self, "communication_range_m", communication_range)
        walk_public_payload(self.to_dict())

    def to_dict(self) -> dict[str, object]:
        return {
            "context": self.context.to_dict(),
            "agents": [agent.to_dict() for agent in self.agents],
            "frontiers": [frontier.to_dict() for frontier in self.frontiers],
            "decision_start_s": self.decision_start_s,
            "decision_duration_s": self.decision_duration_s,
            "transit_timing_model": self.transit_timing_model.to_dict(),
            "observe_dwell_s": self.observe_dwell_s,
            "communication_range_m": self.communication_range_m,
        }


@dataclass(frozen=True, slots=True)
class GuardedPath:
    """A runtime guard result; its path is safe to expose after guarding."""

    legal: bool
    path_m: tuple[Point3, ...]
    rewritten: bool = False
    reason: str = ""

    def __post_init__(self) -> None:
        path = tuple(_point3(point, "guarded_path_m") for point in self.path_m)
        if len(path) < 2:
            raise ValueError("guarded transit path requires at least two points")
        if not isinstance(self.legal, bool) or not isinstance(self.rewritten, bool):
            raise ValueError("guard result flags must be boolean")
        if self.reason:
            require_identifier(self.reason, "guard reason")
        object.__setattr__(self, "path_m", path)


PathGuard = Callable[[str, tuple[Point3, ...]], GuardedPath]
JointManifestGuard = Callable[[CandidateFragmentManifest], str | None]
_HOLD_ASSIGNMENT = -1
_MINIMUM_TEAM_ASSIGNMENT_SEARCH_BUDGET = 128
_TEAM_ASSIGNMENT_SEARCH_BUDGET_PER_OUTPUT = 32


def identity_path_guard(agent_id: str, path_m: tuple[Point3, ...]) -> GuardedPath:
    """Test-only pass-through guard; never use this function for P07."""

    require_identifier(agent_id, "agent_id")
    return GuardedPath(legal=True, path_m=path_m)


def _cyclic_assignments(
    agent_count: int, frontier_count: int, limit: int
) -> tuple[tuple[int, ...], ...]:
    """Produce deterministic distinct frontier assignments without truth labels."""

    if limit < 1:
        raise ValueError("candidate_limit must be positive")
    assignments: list[tuple[int, ...]] = []
    for offset in range(frontier_count):
        assignment = tuple(
            (offset + agent_index) % frontier_count for agent_index in range(agent_count)
        )
        if len(set(assignment)) == agent_count:
            assignments.append(assignment)
        if len(assignments) >= limit:
            break
    if not assignments:
        raise ValueError("could not build a distinct public frontier assignment")
    return tuple(assignments)


def _shared_assignments(state: PublicSearchState, limit: int) -> tuple[tuple[int, ...], ...]:
    """Build method-neutral team assignments over every delivered public frontier.

    ``source_agent_id`` records which vehicle produced a sparse-range receipt;
    it is provenance, not task ownership.  Once that receipt is admitted to the
    public map, every selector must be able to assign any vehicle to its
    frontier.  Candidate guards, timing and team separation decide whether the
    resulting route is legal.
    """

    if limit < 1:
        raise ValueError("candidate_limit must be positive")
    if len(state.frontiers) < len(state.agents):
        raise ValueError("shared frontier assignment needs one frontier per agent")
    assignments: list[tuple[int, ...]] = []

    def append_once(assignment: tuple[int, ...]) -> None:
        if assignment not in assignments and len(assignments) < limit:
            assignments.append(assignment)

    def greedy_distinct(objective: Callable[[int, int], float]) -> tuple[int, ...]:
        unused = set(range(len(state.frontiers)))
        selected: list[int] = []
        for agent_index in range(len(state.agents)):
            frontier_index = max(
                unused,
                key=lambda index: (objective(agent_index, index), -index),
            )
            selected.append(frontier_index)
            unused.remove(frontier_index)
        return tuple(selected)

    def vertical_delta(agent_index: int, frontier_index: int) -> float:
        return (
            state.frontiers[frontier_index].position_m[2] - state.agents[agent_index].position_m[2]
        )

    def path_distance(agent_index: int, frontier_index: int) -> float:
        return _distance(
            state.agents[agent_index].position_m,
            state.frontiers[frontier_index].position_m,
        )

    nearest = greedy_distinct(lambda agent, frontier: -path_distance(agent, frontier))
    gain_per_distance = greedy_distinct(
        lambda agent, frontier: (
            state.frontiers[frontier].information_gain
            * (1.0 - state.frontiers[frontier].traversal_risk)
            / max(path_distance(agent, frontier), 0.25)
        )
    )
    up = greedy_distinct(vertical_delta)
    down = greedy_distinct(lambda agent, frontier: -vertical_delta(agent, frontier))
    level = greedy_distinct(lambda agent, frontier: -abs(vertical_delta(agent, frontier)))
    high_gain = greedy_distinct(
        lambda _agent, frontier: state.frontiers[frontier].information_gain
        * (1.0 - state.frontiers[frontier].traversal_risk)
    )

    append_once(nearest)
    append_once(gain_per_distance)
    append_once(up)
    append_once(down)
    append_once(level)
    append_once(high_gain)
    append_once(tuple(up[index] if index % 2 == 0 else down[index] for index in range(len(up))))

    for assignment in _cyclic_assignments(
        len(state.agents), len(state.frontiers), max(limit, len(state.frontiers))
    ):
        append_once(assignment)
        if len(assignments) >= limit:
            break
    if not assignments:
        raise ValueError("could not build shared public frontier assignments")
    return tuple(assignments)


def _duration_for_path(
    path_m: tuple[Point3, ...], timing_model: ConservativeTransitTimingModel
) -> float:
    return timing_model.estimate_seconds(path_m)


def receipt_calibrated_path_length_budget_m(
    *,
    decision_duration_s: float,
    observe_dwell_s: float,
    transit_timing_model: ConservativeTransitTimingModel,
) -> float:
    """Return the reachable path length while preserving the sensing dwell.

    The calibrated tracking margin is part of transit time. Receipt timestamp
    tolerance is audit slack, not physical flight time, so it is not deducted.
    """

    duration = finite_number(decision_duration_s, "decision_duration_s")
    dwell = finite_number(observe_dwell_s, "observe_dwell_s")
    if duration <= 0.0 or dwell <= 0.0:
        raise ValueError("decision duration and observation dwell must be positive")
    usable_seconds = duration - dwell - transit_timing_model.tracking_margin_s
    return max(0.0, usable_seconds * transit_timing_model.effective_speed_mps)


def _path_length(path_m: Sequence[Point3]) -> float:
    return sum(math.dist(start, end) for start, end in zip(path_m, path_m[1:], strict=False))


def _public_candidate_intent(
    paths_m: Sequence[Sequence[Point3]],
    endpoints: Sequence[Point3],
    *,
    spatial_reference_m: float,
) -> tuple[float, float, float]:
    """Describe a *publicly intended* mode without treating it as realised.

    These values serve only to make the candidate emitter cover different
    possibilities and to index historical receipt evidence.  They must never
    be used as QD archive coordinates: guard rewriting, dynamics and sensing
    can make the realised descriptor different.
    """

    total_length_m = 0.0
    vertical_length_m = 0.0
    path_lengths: list[float] = []
    for path in paths_m:
        points = tuple(path)
        path_length_m = _path_length(points)
        path_lengths.append(path_length_m)
        total_length_m += path_length_m
        vertical_length_m += sum(
            abs(end[2] - start[2]) for start, end in zip(points, points[1:], strict=False)
        )
    vertical_motion_intent = (
        0.0 if total_length_m <= 1.0e-12 else vertical_length_m / total_length_m
    )

    reference = finite_number(spatial_reference_m, "spatial_reference_m")
    if reference <= 0.0:
        raise ValueError("spatial_reference_m must be positive")
    pair_distances = [
        math.dist(left, right)
        for index, left in enumerate(endpoints)
        for right in endpoints[index + 1 :]
    ]
    mean_pair_distance_m = 0.0 if not pair_distances else sum(pair_distances) / len(pair_distances)
    endpoint_dispersion_intent = min(1.0, max(0.0, mean_pair_distance_m / reference))

    # A formation that sends every vehicle in the same direction can have
    # balanced path lengths and still observe the same corridor.  Directional
    # complementarity instead measures the public planned displacement vectors
    # before execution; its only authority is to retrieve receipt-backed
    # history.  The realised archive uses observation complementarity below.
    directions: list[Point3] = []
    for path in paths_m:
        start, end = path[0], path[-1]
        vector = tuple(end[axis] - start[axis] for axis in range(3))
        norm = math.sqrt(sum(value * value for value in vector))
        direction = (0.0, 0.0, 0.0) if norm <= 1.0e-12 else tuple(value / norm for value in vector)
        directions.append(direction)
    directional_distances = [
        (1.0 - sum(left[axis] * right[axis] for axis in range(3))) / 2.0
        for index, left in enumerate(directions)
        for right in directions[index + 1 :]
    ]
    directional_complementarity_intent = (
        0.0
        if not directional_distances
        else sum(directional_distances) / len(directional_distances)
    )
    return (
        min(1.0, max(0.0, vertical_motion_intent)),
        endpoint_dispersion_intent,
        min(1.0, max(0.0, directional_complementarity_intent)),
    )


def _manifest_for_assignment(
    state: PublicSearchState,
    assignment: tuple[int, ...],
    guard: PathGuard,
    *,
    candidate_index: int,
) -> CandidateFragmentManifest:
    fragments: list[FragmentInstance] = []
    endpoints: list[Point3] = []
    guarded_paths: list[tuple[Point3, ...]] = []
    total_cost = 0.0
    total_quality = 0.0
    feasible = True
    admission_reasons: list[str] = []
    duration_limit = state.decision_duration_s
    for agent_index, (agent, frontier_index) in enumerate(
        zip(state.agents, assignment, strict=True)
    ):
        holding = frontier_index == _HOLD_ASSIGNMENT
        frontier = None if holding else state.frontiers[frontier_index]
        target = agent.position_m if holding else frontier.position_m
        guarded = guard(agent.agent_id, (agent.position_m, target))
        travel_s = _duration_for_path(guarded.path_m, state.transit_timing_model)
        arrival_s = state.decision_start_s + travel_s
        minimum_observation_end_s = arrival_s + state.observe_dwell_s
        decision_end_s = state.decision_start_s + duration_limit
        within_window = minimum_observation_end_s <= decision_end_s + 1.0e-9
        legal = guarded.legal and within_window
        feasible = feasible and legal
        if not guarded.legal:
            admission_reasons.append(guarded.reason or "static_path_rejected")
        if not within_window:
            admission_reasons.append("decision_window_exceeded")
        # A selected fleet stays in the real PhysX episode through the common
        # decision window. Once a legal route has arrived and completed the
        # minimum dwell, sparse range remains enabled at that public pose.
        # This prevents short transits from consuming only a fraction of the
        # physical-time budget before AUC is evaluated on the full horizon.
        observation_end_s = decision_end_s if legal else minimum_observation_end_s
        endpoint = guarded.path_m[-1]
        endpoints.append(endpoint)
        guarded_paths.append(guarded.path_m)
        total_cost += travel_s
        if frontier is not None:
            total_quality += frontier.information_gain * (1.0 - frontier.traversal_risk)
        common_features = (
            ("frontier_rank", frontier_index),
            ("guard_rewritten", guarded.rewritten),
            ("vertical_delta_m", endpoint[2] - agent.position_m[2]),
            ("assignment_role", "hold" if holding else "explore"),
        )
        fragments.append(
            FragmentInstance(
                instance_fragment_id=f"candidate{candidate_index}-agent{agent_index}-transit",
                type_signature=FragmentTypeSignature("transit", common_features),
                episode_id=state.context.episode_id,
                decision_id=state.context.decision_id,
                agent_id=agent.agent_id,
                planned_start=state.decision_start_s,
                planned_end=arrival_s,
                path=guarded.path_m,
                pose_mode="guarded_waypoint",
                context_bucket="hm3d-public-frontier",
                guard_rewritten=guarded.rewritten,
            )
        )
        fragments.append(
            FragmentInstance(
                instance_fragment_id=f"candidate{candidate_index}-agent{agent_index}-observe",
                type_signature=FragmentTypeSignature(
                    "observation",
                    (
                        ("frontier_rank", frontier_index),
                        ("assignment_role", "hold" if holding else "explore"),
                    ),
                ),
                episode_id=state.context.episode_id,
                decision_id=state.context.decision_id,
                agent_id=agent.agent_id,
                planned_start=arrival_s,
                planned_end=observation_end_s,
                path=(endpoint,),
                pose_mode="dwell",
                context_bucket=(
                    "hm3d-public-hold" if holding else "hm3d-public-frontier"
                ),
                guard_rewritten=guarded.rewritten,
            )
        )
    descriptor = _public_candidate_intent(
        guarded_paths,
        endpoints,
        spatial_reference_m=state.communication_range_m,
    )
    return CandidateFragmentManifest(
        candidate_id=f"hm3d-public-candidate-{candidate_index}",
        context_hash=state.context.digest,
        fragments=tuple(fragments),
        planned_descriptor=descriptor,
        feasible=feasible,
        quality_hint=total_quality,
        cost_hint=total_cost,
        source="hm3d-public-candidate-pool-v3",
        admission_reasons=tuple(admission_reasons),
    )


def _feasibility_first_assignments(
    state: PublicSearchState,
    guard: PathGuard,
    *,
    candidate_limit: int,
) -> tuple[tuple[int, ...], ...]:
    """Build a bounded, diverse set of assignments from individually legal edges.

    A bounded list of geometric assignments can be entirely infeasible even
    when a valid matching exists elsewhere in the public frontier graph.  The
    shared action authority therefore checks every public robot--frontier edge
    first and includes a guarded stationary observation edge.  It then retains
    public utility and descriptor extremes plus deterministic legal matchings.

    Materialising every distinct team permutation is not acceptable: with four
    vehicles and F frontiers it grows as P(F, 4), even though the public output
    contains only ``candidate_limit`` rows.  The fixed search budget is shared
    by every selector and depends only on that output limit, never on a method
    score or evaluator truth.
    """

    if candidate_limit < 1:
        raise ValueError("candidate_limit must be positive")
    assignment_limit = max(
        _MINIMUM_TEAM_ASSIGNMENT_SEARCH_BUDGET,
        candidate_limit * _TEAM_ASSIGNMENT_SEARCH_BUDGET_PER_OUTPUT,
    )

    guarded_edges: dict[tuple[int, int], GuardedPath] = {}
    choices: list[tuple[int, ...]] = []
    for agent_index, agent in enumerate(state.agents):
        legal: list[int] = []
        for frontier_index, frontier in enumerate(state.frontiers):
            direct_lower_bound = (agent.position_m, frontier.position_m)
            if (
                state.decision_start_s
                + _duration_for_path(direct_lower_bound, state.transit_timing_model)
                + state.observe_dwell_s
                > state.decision_start_s + state.decision_duration_s + 1.0e-9
            ):
                # Any guarded route is at least as long as the direct Euclidean
                # segment.  Rejecting an impossible lower bound avoids an
                # expensive routed collision query without removing a feasible
                # edge from the shared candidate graph.
                continue
            guarded = guard(agent.agent_id, (agent.position_m, frontier.position_m))
            guarded_edges[(agent_index, frontier_index)] = guarded
            within_window = (
                state.decision_start_s
                + _duration_for_path(guarded.path_m, state.transit_timing_model)
                + state.observe_dwell_s
                <= state.decision_start_s + state.decision_duration_s + 1.0e-9
            )
            if guarded.legal and within_window:
                legal.append(frontier_index)
        hold = guard(agent.agent_id, (agent.position_m, agent.position_m))
        guarded_edges[(agent_index, _HOLD_ASSIGNMENT)] = hold
        hold_within_window = (
            state.decision_start_s
            + _duration_for_path(hold.path_m, state.transit_timing_model)
            + state.observe_dwell_s
            <= state.decision_start_s + state.decision_duration_s + 1.0e-9
        )
        if hold.legal and hold_within_window:
            legal.append(_HOLD_ASSIGNMENT)
        if not legal:
            raise ValueError(f"public guard exposes no movement or hold edge for {agent.agent_id}")
        choices.append(tuple(legal))

    assignments: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()

    def append_if_legal(assignment: tuple[int, ...], *, limit: int) -> None:
        if len(assignments) >= limit or assignment in seen:
            return
        if len(assignment) != len(state.agents):
            return
        explored = tuple(index for index in assignment if index != _HOLD_ASSIGNMENT)
        if not explored or len(explored) != len(set(explored)):
            return
        if any(index not in choices[agent] for agent, index in enumerate(assignment)):
            return
        seen.add(assignment)
        assignments.append(assignment)

    def edge_distance(agent_index: int, frontier_index: int) -> float:
        return _path_length(guarded_edges[(agent_index, frontier_index)].path_m)

    def edge_gain(frontier_index: int) -> float:
        frontier = state.frontiers[frontier_index]
        return frontier.information_gain * (1.0 - frontier.traversal_risk)

    def vertical_delta(agent_index: int, frontier_index: int) -> float:
        return (
            guarded_edges[(agent_index, frontier_index)].path_m[-1][2]
            - state.agents[agent_index].position_m[2]
        )

    def greedy_legal(objective: Callable[[int, int], float]) -> tuple[int, ...]:
        used: set[int] = set()
        selected: list[int] = []
        for agent_index, legal_choices in enumerate(choices):
            available = tuple(
                index
                for index in legal_choices
                if index != _HOLD_ASSIGNMENT and index not in used
            )
            if not available:
                selected.append(_HOLD_ASSIGNMENT)
                continue
            frontier_index = max(
                available,
                key=lambda index: (objective(agent_index, index), -index),
            )
            selected.append(frontier_index)
            used.add(frontier_index)
        return tuple(selected)

    objectives: tuple[Callable[[int, int], float], ...] = (
        lambda agent, frontier: -edge_distance(agent, frontier),
        lambda agent, frontier: edge_gain(frontier)
        / max(edge_distance(agent, frontier), 0.25),
        vertical_delta,
        lambda agent, frontier: -vertical_delta(agent, frontier),
        lambda agent, frontier: -abs(vertical_delta(agent, frontier)),
        lambda _agent, frontier: edge_gain(frontier),
        lambda agent, frontier: (
            vertical_delta(agent, frontier)
            if agent % 2 == 0
            else -vertical_delta(agent, frontier)
        ),
    )
    seed_limit = assignment_limit // 2
    for objective in objectives:
        base = greedy_legal(objective)
        append_if_legal(base, limit=seed_limit)
        for hold_count in range(1, min(2, len(state.agents) - 1) + 1):
            for held_agents in combinations(range(len(state.agents)), hold_count):
                held = tuple(
                    _HOLD_ASSIGNMENT if index in held_agents else frontier
                    for index, frontier in enumerate(base)
                )
                append_if_legal(held, limit=seed_limit)

    ordered_choices = tuple(
        tuple(
            sorted(
                legal_choices,
                key=lambda frontier: (
                    frontier == _HOLD_ASSIGNMENT,
                    0.0
                    if frontier == _HOLD_ASSIGNMENT
                    else -edge_gain(frontier)
                    / max(edge_distance(agent_index, frontier), 0.25),
                    frontier,
                ),
            )
        )
        for agent_index, legal_choices in enumerate(choices)
    )

    def extend(prefix: tuple[int, ...], used_frontiers: frozenset[int]) -> None:
        if len(assignments) >= assignment_limit:
            return
        agent_index = len(prefix)
        if agent_index == len(state.agents):
            append_if_legal(prefix, limit=assignment_limit)
            return
        for frontier_index in ordered_choices[agent_index]:
            if frontier_index != _HOLD_ASSIGNMENT and frontier_index in used_frontiers:
                continue
            extend(
                prefix + (frontier_index,),
                (
                    used_frontiers
                    if frontier_index == _HOLD_ASSIGNMENT
                    else used_frontiers | {frontier_index}
                ),
            )
            if len(assignments) >= assignment_limit:
                return

    extend((), frozenset())
    if not assignments:
        raise ValueError("public feasible-edge graph has no non-trivial team matching")

    def assignment_metrics(assignment: tuple[int, ...]) -> tuple[float, ...]:
        paths = tuple(
            guarded_edges[(agent_index, frontier_index)].path_m
            for agent_index, frontier_index in enumerate(assignment)
        )
        endpoints = tuple(path[-1] for path in paths)
        descriptor = _public_candidate_intent(
            paths,
            endpoints,
            spatial_reference_m=state.communication_range_m,
        )
        quality = sum(
            state.frontiers[frontier_index].information_gain
            * (1.0 - state.frontiers[frontier_index].traversal_risk)
            for frontier_index in assignment
            if frontier_index != _HOLD_ASSIGNMENT
        )
        cost = sum(
            _duration_for_path(path, state.transit_timing_model) for path in paths
        )
        hold_count = sum(index == _HOLD_ASSIGNMENT for index in assignment)
        return (float(hold_count), *descriptor, quality, cost)

    metrics = {assignment: assignment_metrics(assignment) for assignment in assignments}
    ordered: list[tuple[int, ...]] = []

    def append_once(assignment: tuple[int, ...]) -> None:
        if assignment not in ordered:
            ordered.append(assignment)

    # Preserve at least one high-utility coordination mode for each practical
    # hold count, then expose descriptor extremes for QD and selector contrast.
    for hold_count in range(min(2, len(state.agents) - 1) + 1):
        same_role = [row for row in assignments if metrics[row][0] == hold_count]
        if same_role:
            append_once(max(same_role, key=lambda row: (metrics[row][4], -metrics[row][5], row)))
    for descriptor_axis in (1, 2, 3):
        append_once(min(assignments, key=lambda row: (metrics[row][descriptor_axis], row)))
        append_once(max(assignments, key=lambda row: (metrics[row][descriptor_axis], row)))
    for assignment in sorted(
        assignments,
        key=lambda row: (
            metrics[row][0],
            -metrics[row][4],
            metrics[row][5],
            row,
        ),
    ):
        append_once(assignment)
    return tuple(ordered)


def build_public_candidate_pool(
    state: PublicSearchState,
    guard: PathGuard,
    *,
    candidate_limit: int = 8,
    joint_guard: JointManifestGuard | None = None,
    minimum_feasible_candidates: int = 1,
) -> tuple[CandidateFragmentManifest, ...]:
    """Build the shared P07 action authority before any baseline ranks it.

    ``minimum_feasible_candidates`` is a protocol guard, not a selection
    preference.  A shared pool with one legal row makes every ranked method
    select that row, so it cannot support a task-validity comparison.  The
    caller must therefore request at least two legal choices for a P07 pilot
    that intends to compare selectors.
    """

    if not callable(guard):
        raise ValueError("guard must be callable")
    if (
        not isinstance(minimum_feasible_candidates, int)
        or isinstance(minimum_feasible_candidates, bool)
        or minimum_feasible_candidates < 1
    ):
        raise ValueError("minimum_feasible_candidates must be a positive integer")
    if minimum_feasible_candidates > candidate_limit:
        raise ValueError("minimum_feasible_candidates cannot exceed candidate_limit")
    assignments = _feasibility_first_assignments(
        state,
        guard,
        candidate_limit=candidate_limit,
    )
    admitted: list[CandidateFragmentManifest] = []
    rejected: list[CandidateFragmentManifest] = []
    for assignment_index, assignment in enumerate(assignments):
        manifest = _manifest_for_assignment(
            state,
            assignment,
            guard,
            candidate_index=assignment_index,
        )
        reason = None if joint_guard is None or not manifest.feasible else joint_guard(manifest)
        if reason is not None:
            require_identifier(reason, "joint candidate admission reason")
            rejected.append(
                replace(
                    manifest,
                    feasible=False,
                    admission_reasons=manifest.admission_reasons + (reason,),
                )
            )
            continue
        if manifest.feasible:
            admitted.append(manifest)
            if len(admitted) >= candidate_limit:
                break
        else:
            rejected.append(manifest)
    pool = tuple((admitted + rejected)[:candidate_limit])
    feasible_count = sum(manifest.feasible for manifest in pool)
    if feasible_count == 0:
        diagnostics = "; ".join(
            f"{manifest.candidate_id}={','.join(manifest.admission_reasons) or 'rejected'}"
            for manifest in pool
        )
        raise ValueError(f"runtime guard rejected every public candidate: {diagnostics}")
    if feasible_count < minimum_feasible_candidates:
        diagnostics = "; ".join(
            f"{manifest.candidate_id}={','.join(manifest.admission_reasons) or 'admitted'}"
            for manifest in pool
        )
        raise ValueError(
            "public candidate pool lacks strategy headroom: "
            f"feasible={feasible_count}, required={minimum_feasible_candidates}; {diagnostics}"
        )
    for manifest in pool:
        walk_public_payload(manifest.to_dict())
    return pool


def _auction_score(manifest: CandidateFragmentManifest) -> float:
    """Score a joint assignment with dimensionless public gain and effort.

    Transit fragments execute concurrently.  Subtracting their raw durations
    from information gain made a four-agent assignment look four times more
    expensive than a one-agent assignment and systematically selected one
    explorer plus three holds.  Normalize aggregate effort by the common team
    decision budget instead; this retains an explicit travel penalty without
    charging parallel flight as sequential wall time.
    """

    transits = tuple(
        fragment
        for fragment in manifest.fragments
        if fragment.type_signature.fragment_type == "transit"
    )
    observations = tuple(
        fragment
        for fragment in manifest.fragments
        if fragment.type_signature.fragment_type == "observation"
    )
    if not transits or not observations:
        return float("-inf")
    decision_start_s = min(fragment.planned_start for fragment in transits)
    decision_end_s = max(fragment.planned_end for fragment in observations)
    team_budget_s = len(transits) * max(decision_end_s - decision_start_s, 1.0e-9)
    normalized_effort = manifest.cost_hint / team_budget_s
    return manifest.quality_hint - normalized_effort


def _frontier_3d_score(manifest: CandidateFragmentManifest) -> float:
    """Rank frontier gain over the *shared decision window*.

    The fleet flies concurrently.  Dividing by the last transit arrival time
    silently rewards one-explorer/three-hold assignments: a shorter candidate
    can beat a higher-throughput team simply because its denominator stops when
    the first vehicle arrives.  Public observation fragments already carry the
    common decision end for every legal assignment, so use that fixed window as
    the denominator.  This keeps the planner's meaning aligned with the P07
    objective (team information gained per decision interval) and prevents a
    method-specific serial-flight penalty.
    """

    observations = tuple(
        fragment
        for fragment in manifest.fragments
        if fragment.type_signature.fragment_type == "observation"
    )
    if not observations:
        return float("-inf")
    decision_start_s = min(fragment.planned_start for fragment in observations)
    decision_end_s = max(fragment.planned_end for fragment in observations)
    decision_window_s = decision_end_s - decision_start_s
    return manifest.quality_hint / max(decision_window_s, 1.0e-9)


def _strong_planner_score(manifest: CandidateFragmentManifest) -> float:
    """Enumerate public joint candidates using makespan-aware utility.

    This is deliberately a transparent high-level planner, not a private-map
    oracle and not a reproduction of a source-task planner.  Candidate
    feasibility already includes static clearance and synchronized separation;
    the score uses only the shared public candidate contract.
    """

    transit_ends = [
        fragment.planned_end
        for fragment in manifest.fragments
        if fragment.type_signature.fragment_type == "transit"
    ]
    if not transit_ends:
        return float("-inf")
    makespan_s = max(transit_ends)
    return manifest.quality_hint / max(1.0, makespan_s) - 0.05 * manifest.cost_hint


@dataclass(frozen=True, slots=True)
class BaselineSelection:
    strategy: str
    selected_manifest_hash: str
    selected_candidate_id: str
    scores: tuple[tuple[str, float], ...]

    def __post_init__(self) -> None:
        if self.strategy not in BASELINE_STRATEGIES:
            raise ValueError("unsupported weak-baseline strategy")
        require_identifier(self.selected_candidate_id, "selected_candidate_id")
        if len(self.selected_manifest_hash) != 64:
            raise ValueError("selected_manifest_hash must be a SHA-256 digest")
        if not self.scores:
            raise ValueError("baseline selection needs candidate scores")

    def to_dict(self) -> dict[str, object]:
        return {
            "strategy": self.strategy,
            "selected_manifest_hash": self.selected_manifest_hash,
            "selected_candidate_id": self.selected_candidate_id,
            "scores": list(self.scores),
        }


def select_public_baseline(
    strategy: str,
    pool: Sequence[CandidateFragmentManifest],
    *,
    random_key: int = 0,
) -> tuple[CandidateFragmentManifest, BaselineSelection]:
    """Choose from a common candidate pool without exposing evaluator truth."""

    if strategy not in BASELINE_STRATEGIES:
        raise ValueError(f"unsupported weak-baseline strategy {strategy!r}")
    rows = tuple(pool)
    if not rows:
        raise ValueError("candidate pool cannot be empty")
    legal = tuple(manifest for manifest in rows if manifest.feasible)
    if not legal:
        raise ValueError("candidate pool has no legal candidate")
    if strategy == "random":
        generator = random.Random(random_key)
        selected = legal[generator.randrange(len(legal))]
        scores = tuple((manifest.candidate_id, 1.0) for manifest in legal)
    elif strategy == "frontier_3d":
        scores = tuple(
            (manifest.candidate_id, _frontier_3d_score(manifest)) for manifest in legal
        )
        selected = max(
            legal,
            key=lambda manifest: (_frontier_3d_score(manifest), manifest.candidate_id),
        )
    elif strategy == "greedy":
        scores = tuple(
            (manifest.candidate_id, manifest.quality_hint / max(manifest.cost_hint, 1.0e-9))
            for manifest in legal
        )
        selected = max(
            legal,
            key=lambda manifest: (
                manifest.quality_hint / max(manifest.cost_hint, 1.0e-9),
                manifest.candidate_id,
            ),
        )
    elif strategy == "auction":
        scores = tuple((manifest.candidate_id, _auction_score(manifest)) for manifest in legal)
        selected = max(
            legal, key=lambda manifest: (_auction_score(manifest), manifest.candidate_id)
        )
    else:
        scores = tuple(
            (manifest.candidate_id, _strong_planner_score(manifest)) for manifest in legal
        )
        selected = max(
            legal, key=lambda manifest: (_strong_planner_score(manifest), manifest.candidate_id)
        )
    selection = BaselineSelection(
        strategy=strategy,
        selected_manifest_hash=selected.manifest_hash,
        selected_candidate_id=selected.candidate_id,
        scores=tuple(sorted(scores)),
    )
    walk_public_payload(selection.to_dict())
    return selected, selection


def fixed_altitude_frontiers(
    frontiers: Sequence[PublicFrontier], *, altitude_m: float
) -> tuple[PublicFrontier, ...]:
    """Construct the pre-registered fixed-height control input.

    The same guard subsequently decides which projected waypoints are legal.
    An empty legal pool is a valid constrained-control outcome; callers must
    record it rather than silently reverting to free height.
    """

    altitude = finite_number(altitude_m, "altitude_m")
    return tuple(
        PublicFrontier(
            frontier_id=frontier.frontier_id,
            position_m=(frontier.position_m[0], frontier.position_m[1], altitude),
            information_gain=frontier.information_gain,
            traversal_risk=frontier.traversal_risk,
        )
        for frontier in frontiers
    )


def public_candidate_pool_hash(pool: Sequence[CandidateFragmentManifest]) -> str:
    """Stable identity proving every baseline received the same candidate authority."""

    return canonical_sha256([manifest.to_dict() for manifest in pool])


__all__ = [
    "BASELINE_STRATEGIES",
    "BaselineSelection",
    "ConservativeTransitTimingModel",
    "GuardedPath",
    "JointManifestGuard",
    "PathGuard",
    "PublicAgentPose",
    "PublicFrontier",
    "PublicSearchState",
    "TRANSIT_TIMING_SCHEMA_VERSION",
    "build_public_candidate_pool",
    "fixed_altitude_frontiers",
    "identity_path_guard",
    "public_candidate_pool_hash",
    "select_public_baseline",
]
