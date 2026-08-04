"""Target-free joint candidates for the HM3D P07 weak-baseline matrix.

This module is deliberately a clean-room implementation.  It borrows the
useful *protocol* lesson from ``md_qd_swarm`` -- all methods must face the
same public state, action authority, guard and receipt contract -- without
importing City-Lite routes, controllers, targets or performance evidence.

The module does not execute a flight and cannot produce a P07 result.  It
builds a common set of high-level multi-UAV waypoint candidates.  A separate
Isaac/CF2X runtime must authorize and execute one selected candidate before a
receipt or confirmed-recall score can exist.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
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
BASELINE_STRATEGIES = frozenset(
    {"random", "frontier_3d", "greedy", "auction", "strong_planner"}
)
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
    """A public sparse-range candidate observation location.

    ``boundary_frontier`` proposals are free voxels adjacent to unknown space.
    ``ray_prefix`` proposals are short view locations lying exactly on an
    executed sparse-range ray.  The latter retain the original ray geometry so
    a caller cannot silently rebuild an endpoint from a later vehicle pose.
    Both remain proposals only: the shared PhysX guard is still authoritative
    for flight feasibility.
    """

    frontier_id: str
    position_m: Point3
    information_gain: float
    traversal_risk: float
    source_observation_ids: tuple[str, ...] = ()
    proposal_kind: str = "boundary_frontier"
    source_ray_origin_m: Point3 | None = None
    source_ray_endpoint_m: Point3 | None = None
    cluster_id: str | None = None
    cluster_relative_height_band: int | None = None

    def __post_init__(self) -> None:
        require_identifier(self.frontier_id, "frontier_id")
        object.__setattr__(self, "position_m", _point3(self.position_m, "frontier_position_m"))
        gain = finite_number(self.information_gain, "information_gain")
        risk = finite_number(self.traversal_risk, "traversal_risk")
        if gain < 0.0 or not 0.0 <= risk <= 1.0:
            raise ValueError("frontier gain must be non-negative and risk must be in [0, 1]")
        source_ids = tuple(sorted(set(self.source_observation_ids)))
        for observation_id in source_ids:
            require_identifier(observation_id, "frontier source_observation_id")
        require_identifier(self.proposal_kind, "frontier proposal_kind")
        ray_origin = self.source_ray_origin_m
        ray_endpoint = self.source_ray_endpoint_m
        if (ray_origin is None) != (ray_endpoint is None):
            raise ValueError("frontier source-ray origin and endpoint must be supplied together")
        if ray_origin is not None and ray_endpoint is not None:
            origin = _point3(ray_origin, "frontier source_ray_origin_m")
            endpoint = _point3(ray_endpoint, "frontier source_ray_endpoint_m")
            ray = tuple(endpoint[index] - origin[index] for index in range(3))
            ray_squared = sum(value * value for value in ray)
            if ray_squared <= 1.0e-12:
                raise ValueError("frontier source ray must have non-zero length")
            position = self.position_m
            offset = tuple(position[index] - origin[index] for index in range(3))
            fraction = sum(offset[index] * ray[index] for index in range(3)) / ray_squared
            projected = tuple(origin[index] + fraction * ray[index] for index in range(3))
            deviation = _distance(position, projected)
            if not -1.0e-9 <= fraction <= 1.0 + 1.0e-9 or deviation > 1.0e-6:
                raise ValueError("frontier position must lie on its original source ray")
            object.__setattr__(self, "source_ray_origin_m", origin)
            object.__setattr__(self, "source_ray_endpoint_m", endpoint)
        elif self.proposal_kind == "ray_prefix":
            raise ValueError("ray-prefix frontier requires original source-ray geometry")
        if self.cluster_id is not None:
            require_identifier(self.cluster_id, "frontier cluster_id")
        if self.cluster_relative_height_band is not None and (
            not isinstance(self.cluster_relative_height_band, int)
            or isinstance(self.cluster_relative_height_band, bool)
        ):
            raise ValueError("frontier cluster_relative_height_band must be an integer or None")
        object.__setattr__(self, "information_gain", gain)
        object.__setattr__(self, "traversal_risk", risk)
        object.__setattr__(self, "source_observation_ids", source_ids)

    def to_dict(self) -> dict[str, object]:
        return {
            "frontier_id": self.frontier_id,
            "position_m": self.position_m,
            "information_gain": self.information_gain,
            "traversal_risk": self.traversal_risk,
            "source_observation_ids": list(self.source_observation_ids),
            "proposal_kind": self.proposal_kind,
            "source_ray_origin_m": self.source_ray_origin_m,
            "source_ray_endpoint_m": self.source_ray_endpoint_m,
            "cluster_id": self.cluster_id,
            "cluster_relative_height_band": self.cluster_relative_height_band,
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
        start = finite_number(self.decision_start_s, "decision_start_s")
        duration = finite_number(self.decision_duration_s, "decision_duration_s")
        dwell = finite_number(self.observe_dwell_s, "observe_dwell_s")
        if start < 0.0 or duration <= 0.0 or dwell <= 0.0:
            raise ValueError("decision timing and dwell must be positive")
        if not isinstance(self.transit_timing_model, ConservativeTransitTimingModel):
            raise TypeError("transit_timing_model must be a ConservativeTransitTimingModel")
        if dwell > duration:
            raise ValueError("observe dwell cannot exceed decision duration")
        object.__setattr__(self, "agents", agents)
        object.__setattr__(self, "frontiers", frontiers)
        object.__setattr__(self, "decision_start_s", start)
        object.__setattr__(self, "decision_duration_s", duration)
        object.__setattr__(self, "observe_dwell_s", dwell)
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
        }


@dataclass(frozen=True, slots=True)
class GuardHit:
    """One evaluator-side ray-guard observation retained for P07 diagnosis."""

    collider_class: str
    collider_path: str | None
    hit_distance_m: float | None
    ignored: bool = False

    def __post_init__(self) -> None:
        require_identifier(self.collider_class, "guard collider_class")
        if self.collider_path is not None:
            if not isinstance(self.collider_path, str) or not self.collider_path:
                raise ValueError("guard collider_path must be a non-empty string or None")
        if self.hit_distance_m is not None:
            distance = finite_number(self.hit_distance_m, "guard hit_distance_m")
            if distance < 0.0:
                raise ValueError("guard hit_distance_m must be non-negative")
            object.__setattr__(self, "hit_distance_m", distance)
        if not isinstance(self.ignored, bool):
            raise ValueError("guard ignored flag must be boolean")

    def to_dict(self) -> dict[str, object]:
        return {
            "collider_class": self.collider_class,
            "collider_path": self.collider_path,
            "hit_distance_m": self.hit_distance_m,
            "ignored": self.ignored,
        }


@dataclass(frozen=True, slots=True)
class GuardedPath:
    """A runtime guard result; its path is safe to expose after guarding."""

    legal: bool
    path_m: tuple[Point3, ...]
    rewritten: bool = False
    reason: str = ""
    diagnostics: tuple[GuardHit, ...] = ()

    def __post_init__(self) -> None:
        path = tuple(_point3(point, "guarded_path_m") for point in self.path_m)
        if len(path) < 2:
            raise ValueError("guarded transit path requires at least two points")
        if not isinstance(self.legal, bool) or not isinstance(self.rewritten, bool):
            raise ValueError("guard result flags must be boolean")
        if self.reason:
            require_identifier(self.reason, "guard reason")
        diagnostics = tuple(self.diagnostics)
        if not all(isinstance(row, GuardHit) for row in diagnostics):
            raise TypeError("guard diagnostics must contain GuardHit rows")
        object.__setattr__(self, "path_m", path)
        object.__setattr__(self, "diagnostics", diagnostics)

    def to_dict(self) -> dict[str, object]:
        return {
            "legal": self.legal,
            "path_m": self.path_m,
            "rewritten": self.rewritten,
            "reason": self.reason,
            "diagnostics": [row.to_dict() for row in self.diagnostics],
        }


PathGuard = Callable[[str, tuple[Point3, ...]], GuardedPath]
JointManifestGuard = Callable[[CandidateFragmentManifest], str | None]


def identity_path_guard(agent_id: str, path_m: tuple[Point3, ...]) -> GuardedPath:
    """Test-only pass-through guard; never use this function for P07."""

    require_identifier(agent_id, "agent_id")
    return GuardedPath(legal=True, path_m=path_m)


def _public_distinct_assignments(
    agent_count: int, frontier_count: int, limit: int
) -> tuple[tuple[int, ...], ...]:
    """Emit a deterministic, dispersion-first public assignment schedule.

    The first implementation used the lexicographic prefix of
    ``itertools.permutations``.  With two local frontier clusters, that prefix
    fixes the first agent on frontier zero while only changing the second
    agent.  A runtime joint guard can then reject nearly every early proposal,
    leaving no action headroom although several legal team actions exist.

    We instead enumerate cyclic shifts of maximally dispersed index patterns
    before less-dispersed patterns.  This is strictly a public, deterministic
    ordering over frontier *indices*: it does not inspect geometry, guard
    results, a selector, or evaluator truth.  Every agent therefore traverses
    the frontier index range in the early prefix, while the subsequent runtime
    guards remain the sole authority on feasibility.
    """

    if limit < 1:
        raise ValueError("candidate proposal limit must be positive")
    if frontier_count < agent_count:
        raise ValueError("public candidate emission needs one distinct frontier per agent")
    # Avoid a factorial blow-up for larger teams while retaining enough alternatives
    # for guard rejection and behaviour-stratified selection.
    proposal_limit = max(limit, limit * 16)
    base_pattern = tuple(
        (agent_index * frontier_count) // agent_count
        for agent_index in range(agent_count)
    )
    if len(set(base_pattern)) != agent_count:
        raise ValueError("could not construct distinct public frontier offsets")

    # The evenly spaced pattern comes first.  Additional strides provide
    # deterministic assignment diversity after every agent has been exposed
    # to the full frontier index range once.
    patterns: list[tuple[int, ...]] = [base_pattern]
    for stride in range(1, frontier_count):
        pattern = tuple((agent_index * stride) % frontier_count for agent_index in range(agent_count))
        if len(set(pattern)) == agent_count and pattern not in patterns:
            patterns.append(pattern)

    rows: list[tuple[int, ...]] = []
    for pattern in patterns:
        for phase in range(frontier_count):
            rows.append(tuple((phase + offset) % frontier_count for offset in pattern))
            if len(rows) >= proposal_limit:
                return tuple(rows)
    if not rows:
        raise ValueError("could not build a distinct public frontier assignment")
    return tuple(rows)


def _rejection_reason_counts(
    candidates: Sequence[CandidateFragmentManifest],
) -> dict[str, int]:
    """Summarize public admission failures without suppressing their rows."""

    counts: dict[str, int] = {}
    for manifest in candidates:
        for reason in manifest.admission_reasons:
            counts[reason] = counts.get(reason, 0) + 1
    return counts


def _format_rejection_reason_counts(counts: Mapping[str, int]) -> str:
    return ",".join(f"{reason}:{count}" for reason, count in sorted(counts.items()))


def _duration_for_path(
    path_m: tuple[Point3, ...], timing_model: ConservativeTransitTimingModel
) -> float:
    return timing_model.estimate_seconds(path_m)


def _clip_path_to_length(
    path_m: tuple[Point3, ...], *, maximum_length_m: float
) -> tuple[tuple[Point3, ...], bool]:
    """Keep the prefix of an already guarded path that fits a time slice."""

    maximum = finite_number(maximum_length_m, "maximum_length_m")
    if maximum < 0.0:
        raise ValueError("maximum_length_m must be non-negative")
    length = _path_length_m(path_m)
    if length <= maximum + 1.0e-9:
        return path_m, False
    if maximum <= 1.0e-9:
        return path_m, False
    remaining = maximum
    clipped: list[Point3] = [path_m[0]]
    for start, end in zip(path_m[:-1], path_m[1:], strict=True):
        segment = _distance(start, end)
        if segment <= remaining + 1.0e-9:
            clipped.append(end)
            remaining -= segment
            continue
        fraction = remaining / segment
        clipped.append(
            tuple(start[index] + fraction * (end[index] - start[index]) for index in range(3))
        )
        return tuple(clipped), True  # type: ignore[return-value]
    return tuple(clipped), True


def _path_length_budget_for_window(
    state: PublicSearchState,
) -> float:
    """Return the largest guarded transit prefix that preserves observation dwell."""

    transit_seconds = state.decision_duration_s - state.observe_dwell_s
    usable_seconds = transit_seconds - state.transit_timing_model.tracking_margin_s
    return max(0.0, usable_seconds * state.transit_timing_model.effective_speed_mps)


def candidate_intent_from_public_paths(
    paths: Sequence[Sequence[Point3]],
) -> tuple[float, float, float]:
    """Measure public candidate intent in the same semantics as realised-QD.

    These values are only an *intent* used to retrieve nearby executed
    receipts.  The archive is still indexed by the post-execution descriptor.
    Keeping the axes semantically aligned is necessary but deliberately not
    sufficient: P08 later rejects an emitter whose intended modes do not
    predict its actual receipt-grounded modes.
    """

    rows = tuple(tuple(path) for path in paths)
    if not rows or any(len(path) < 2 for path in rows):
        raise ValueError("candidate intent requires a non-empty transit path per agent")
    lengths = tuple(_path_length_m(path) for path in rows)
    total_path_m = sum(lengths)
    vertical_path_m = sum(
        abs(end[2] - start[2])
        for path in rows
        for start, end in zip(path[:-1], path[1:], strict=True)
    )
    vertical_motion_intent = (
        0.0 if total_path_m <= 1.0e-12 else vertical_path_m / total_path_m
    )
    endpoints = tuple(path[-1] for path in rows)
    distances = tuple(
        _distance(left, right)
        for index, left in enumerate(endpoints)
        for right in endpoints[index + 1 :]
    )
    mean_endpoint_distance_m = (
        0.0 if not distances else sum(distances) / len(distances)
    )
    endpoint_dispersion_intent = mean_endpoint_distance_m / (mean_endpoint_distance_m + 1.0)
    maximum_length = max(lengths)
    transit_balance_intent = 0.0 if maximum_length <= 1.0e-12 else min(lengths) / maximum_length
    return (
        min(1.0, max(0.0, vertical_motion_intent)),
        min(1.0, max(0.0, endpoint_dispersion_intent)),
        min(1.0, max(0.0, transit_balance_intent)),
    )


def _manifest_for_assignment(
    state: PublicSearchState,
    assignment: tuple[int, ...],
    guard: PathGuard,
    *,
    candidate_index: int,
) -> CandidateFragmentManifest:
    fragments: list[FragmentInstance] = []
    transit_paths: list[tuple[Point3, ...]] = []
    total_cost = 0.0
    total_quality = 0.0
    feasible = True
    admission_reasons: list[str] = []
    duration_limit = state.decision_duration_s
    path_length_budget_m = _path_length_budget_for_window(state)
    for agent_index, (agent, frontier_index) in enumerate(
        zip(state.agents, assignment, strict=True)
    ):
        frontier = state.frontiers[frontier_index]
        guarded = guard(agent.agent_id, (agent.position_m, frontier.position_m))
        clipped_path, budget_trimmed = (
            _clip_path_to_length(guarded.path_m, maximum_length_m=path_length_budget_m)
            if guarded.legal
            else (guarded.path_m, False)
        )
        if budget_trimmed:
            guarded = replace(guarded, path_m=clipped_path, rewritten=True)
        travel_s = _duration_for_path(guarded.path_m, state.transit_timing_model)
        arrival_s = state.decision_start_s + travel_s
        decision_end_s = state.decision_start_s + duration_limit
        # A high-level selection owns its whole time slice.  Once a vehicle
        # reaches a legal public frontier it keeps sensing there until the
        # common decision boundary, rather than silently ending the episode
        # after one short dwell.  The minimum dwell remains the feasibility
        # condition; the extended dwell yields real range, communication and
        # energy receipts for the rest of the physically charged interval.
        within_window = arrival_s + state.observe_dwell_s <= decision_end_s + 1.0e-9
        observation_end_s = max(decision_end_s, arrival_s + state.observe_dwell_s)
        legal = guarded.legal and within_window
        feasible = feasible and legal
        if not guarded.legal:
            admission_reasons.append(guarded.reason or "static_path_rejected")
        if not within_window:
            admission_reasons.append("decision_window_exceeded")
        endpoint = guarded.path_m[-1]
        transit_paths.append(guarded.path_m)
        total_cost += travel_s
        full_path_length_m = _distance(agent.position_m, frontier.position_m)
        traversed_path_length_m = _path_length_m(guarded.path_m)
        public_progress = (
            0.0
            if full_path_length_m <= 1.0e-9
            else min(1.0, traversed_path_length_m / full_path_length_m)
        )
        total_quality += (
            frontier.information_gain * (1.0 - frontier.traversal_risk) * public_progress
        )
        common_features = (
            ("frontier_rank", frontier_index),
            ("guard_rewritten", guarded.rewritten),
            ("budget_trimmed", budget_trimmed),
            ("vertical_delta_m", endpoint[2] - agent.position_m[2]),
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
                    "observation", (("frontier_rank", frontier_index),)
                ),
                episode_id=state.context.episode_id,
                decision_id=state.context.decision_id,
                agent_id=agent.agent_id,
                planned_start=arrival_s,
                planned_end=observation_end_s,
                path=(endpoint,),
                pose_mode="dwell",
                context_bucket="hm3d-public-frontier",
                guard_rewritten=guarded.rewritten,
            )
        )
    descriptor = candidate_intent_from_public_paths(transit_paths)
    return CandidateFragmentManifest(
        candidate_id=f"hm3d-public-candidate-{candidate_index}",
        context_hash=state.context.digest,
        fragments=tuple(fragments),
        planned_descriptor=descriptor,
        feasible=feasible,
        quality_hint=total_quality,
        cost_hint=total_cost,
        source="hm3d-public-candidate-pool-v1",
        admission_reasons=tuple(admission_reasons),
    )


def _intent_cell(descriptor: Sequence[float], *, bins: int = 4) -> tuple[int, int, int]:
    if len(descriptor) != 3:
        raise ValueError("candidate intent must have exactly three axes")
    return tuple(
        min(bins - 1, max(0, int(float(value) * bins))) for value in descriptor
    )  # type: ignore[return-value]


def _public_utility(manifest: CandidateFragmentManifest) -> float:
    return manifest.quality_hint / max(manifest.cost_hint, 1.0e-9)


def _intent_distance(
    left: Sequence[float], right: Sequence[float]
) -> float:
    return math.sqrt(sum((left[index] - right[index]) ** 2 for index in range(3)))


def _select_behaviour_stratified_candidates(
    candidates: Sequence[CandidateFragmentManifest], *, limit: int
) -> tuple[CandidateFragmentManifest, ...]:
    """Keep public candidates that expose genuinely different team intents.

    This is an emitter operation, not archive admission: the selected routes
    remain only planned intents until a real receipt is collected.  Infeasible
    proposals are retained only when needed to expose runtime rejection in the
    shared denominator; legal alternatives are always preferred.
    """

    if limit < 1:
        raise ValueError("candidate_limit must be positive")
    remaining = list(candidates)
    selected: list[CandidateFragmentManifest] = []
    occupied_cells: set[tuple[int, int, int]] = set()
    occupied_axis_bins: list[set[int]] = [set(), set(), set()]
    while remaining and len(selected) < limit:
        def rank(manifest: CandidateFragmentManifest) -> tuple[object, ...]:
            cell = _intent_cell(manifest.planned_descriptor)
            axis_novelty = sum(
                bin_index not in occupied_axis_bins[axis]
                for axis, bin_index in enumerate(cell)
            )
            cell_novelty = 1 if cell not in occupied_cells else 0
            distance = (
                1.0
                if not selected
                else min(
                    _intent_distance(manifest.planned_descriptor, row.planned_descriptor)
                    for row in selected
                )
            )
            # ``feasible`` is known from the public guard, while quality/cost
            # are public candidate estimates.  No evaluator truth is used.
            return (
                float(manifest.feasible),
                float(cell_novelty),
                float(axis_novelty),
                distance,
                _public_utility(manifest),
                manifest.candidate_id,
            )

        chosen = max(remaining, key=rank)
        remaining.remove(chosen)
        selected.append(chosen)
        cell = _intent_cell(chosen.planned_descriptor)
        occupied_cells.add(cell)
        for axis, bin_index in enumerate(cell):
            occupied_axis_bins[axis].add(bin_index)
    return tuple(selected)


def build_public_candidate_pool(
    state: PublicSearchState,
    guard: PathGuard,
    *,
    candidate_limit: int = 8,
    joint_guard: JointManifestGuard | None = None,
    minimum_feasible_candidates: int = 1,
    require_qd_intent_richness: bool = False,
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
    if require_qd_intent_richness and candidate_limit < 6:
        raise ValueError("QD candidate emission needs a candidate_limit of at least six")
    assignments = _public_distinct_assignments(
        len(state.agents), len(state.frontiers), candidate_limit
    )
    raw_pool = tuple(
        _manifest_for_assignment(state, assignment, guard, candidate_index=index)
        for index, assignment in enumerate(assignments)
    )
    if joint_guard is None:
        pool = raw_pool
    else:
        admitted: list[CandidateFragmentManifest] = []
        for manifest in raw_pool:
            if not manifest.feasible:
                admitted.append(manifest)
                continue
            reason = joint_guard(manifest)
            if reason is None:
                admitted.append(manifest)
                continue
            require_identifier(reason, "joint candidate admission reason")
            admitted.append(
                replace(
                    manifest,
                    feasible=False,
                    admission_reasons=manifest.admission_reasons + (reason,),
                )
            )
        pool = tuple(admitted)
    # The output is an *action authority*, not a raw proposal log.  It must
    # therefore contain as many distinct guard-admitted actions as possible
    # before retaining rejected rows.  Otherwise a lexicographic or cyclic
    # prefix can make every selector share only one action (or none) despite
    # legal alternatives later in the public proposal schedule.  This ranking
    # sees only common public intents, public quality/cost hints, and the same
    # runtime guard outcome for every method; it never reads a baseline score
    # or evaluator truth.  If legal headroom is genuinely unavailable, the
    # failure below still reports every rejection reason retained in the pool.
    pool = _select_behaviour_stratified_candidates(pool, limit=candidate_limit)
    feasible_count = sum(manifest.feasible for manifest in pool)
    if feasible_count == 0:
        raise ValueError(
            "runtime guard rejected every public candidate; reasons="
            + _format_rejection_reason_counts(_rejection_reason_counts(pool))
        )
    if feasible_count < minimum_feasible_candidates:
        raise ValueError(
            "public candidate pool lacks strategy headroom: "
            f"feasible={feasible_count}, required={minimum_feasible_candidates}; reasons="
            + _format_rejection_reason_counts(_rejection_reason_counts(pool))
        )
    for manifest in pool:
        walk_public_payload(manifest.to_dict())
    if require_qd_intent_richness:
        # Imported locally to keep the base candidate contract independent of
        # archive implementation details for non-QD baselines.
        from aerocity_method.runtime.hm3d_realised_qd import (
            audit_public_candidate_intent_richness,
        )

        audit = audit_public_candidate_intent_richness(
            pool,
            minimum_feasible_candidates=max(6, minimum_feasible_candidates),
        )
        if audit.status != "QD_CANDIDATE_INTENT_ADMITTED":
            raise ValueError(
                "public emitter failed QD intent richness admission: "
                + ",".join(audit.reasons)
            )
    return pool


def _auction_score(manifest: CandidateFragmentManifest) -> float:
    """Compatibility fallback when no public search state is available.

    P07 always supplies the state to the RACER-inspired scorer below.  The
    fallback retains the old public quality/cost semantics for small unit
    callers rather than silently reading absent geometry.
    """

    return manifest.quality_hint - manifest.cost_hint


def _manifest_frontiers(
    manifest: CandidateFragmentManifest, state: PublicSearchState
) -> tuple[PublicFrontier, ...]:
    """Recover the public frontiers selected by one joint manifest.

    The candidate manifest stores the shared, deterministic frontier index as
    a scalar feature.  Resolving it against the same public state lets the
    weak baselines inspect gain, risk and source overlap without receiving
    evaluator geometry or a selector-private map.
    """

    rows: list[PublicFrontier] = []
    for fragment in manifest.fragments:
        if fragment.type_signature.fragment_type != "transit":
            continue
        rank = dict(fragment.type_signature.public_features).get("frontier_rank")
        if not isinstance(rank, int) or isinstance(rank, bool):
            raise ValueError("public transit omits its integer frontier_rank")
        if not 0 <= rank < len(state.frontiers):
            raise ValueError("public transit frontier_rank is outside the common frontier set")
        rows.append(state.frontiers[rank])
    if len(rows) != len(state.agents):
        raise ValueError("joint candidate must assign exactly one public frontier per agent")
    return tuple(rows)


def _frontier_overlap_penalty(frontiers: Sequence[PublicFrontier]) -> float:
    """Penalize assigning two vehicles the same public information source.

    RACER partitions frontier-bearing regions before allocation.  We cannot
    import its private-map grids, but clusters and receipt provenance are
    already public in this task.  A repeated FUEL-style cluster is the
    strongest duplicate signal; raw-ray candidates fall back to source-ray
    overlap.  The result is normalized to [0, 1].
    """

    pairs = 0
    duplicate_pairs = 0
    for left_index, left in enumerate(frontiers):
        for right in frontiers[left_index + 1 :]:
            pairs += 1
            same_cluster = (
                left.cluster_id is not None
                and left.cluster_id == right.cluster_id
            )
            shared_receipt = bool(
                set(left.source_observation_ids) & set(right.source_observation_ids)
            )
            if same_cluster or shared_receipt:
                duplicate_pairs += 1
    return 0.0 if pairs == 0 else duplicate_pairs / pairs


def _frontier_3d_score(
    manifest: CandidateFragmentManifest, state: PublicSearchState | None
) -> float:
    """FUEL-inspired one-step 3D frontier utility from public evidence only."""

    if state is None:
        return _public_utility(manifest)
    frontiers = _manifest_frontiers(manifest, state)
    gain = sum(row.information_gain * (1.0 - row.traversal_risk) for row in frontiers)
    transit_ends = [
        fragment.planned_end - fragment.planned_start
        for fragment in manifest.fragments
        if fragment.type_signature.fragment_type == "transit"
    ]
    if not transit_ends:
        return float("-inf")
    makespan_s = max(transit_ends)
    return gain / max(1.0e-9, makespan_s) - 0.25 * _frontier_overlap_penalty(frontiers)


def _racer_inspired_auction_score(
    manifest: CandidateFragmentManifest, state: PublicSearchState | None
) -> float:
    """Score a public team allocation after RACER's allocation principles.

    RACER allocates frontier-bearing regions using shared task costs and tries
    to avoid both redundant coverage and a straggling vehicle.  Its ROS/mTSP
    runtime cannot be transplanted into this PhysX contract, so this compact
    score applies the same public principles to the *already common* set of
    feasible joint assignments: information gain, travel makespan, workload
    balance, duplicate-region penalty and current relay fragility.  It is
    intentionally labelled RACER-inspired, not a RACER reproduction.
    """

    if state is None:
        return _auction_score(manifest)
    frontiers = _manifest_frontiers(manifest, state)
    transit_times = [
        fragment.planned_end - fragment.planned_start
        for fragment in manifest.fragments
        if fragment.type_signature.fragment_type == "transit"
    ]
    if not transit_times:
        return float("-inf")
    gain = sum(row.information_gain * (1.0 - row.traversal_risk) for row in frontiers)
    makespan_s = max(transit_times)
    mean_time_s = sum(transit_times) / len(transit_times)
    workload_balance = 0.0 if mean_time_s <= 1.0e-9 else min(transit_times) / mean_time_s
    relay_fragility = sum(agent.communication_degree == 0 for agent in state.agents) / len(
        state.agents
    )
    return (
        gain
        - makespan_s
        + 0.5 * workload_balance
        - _frontier_overlap_penalty(frontiers)
        - 0.25 * relay_fragility
    )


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
    scoring_model: str = "public_candidate_score"

    def __post_init__(self) -> None:
        if self.strategy not in BASELINE_STRATEGIES:
            raise ValueError("unsupported weak-baseline strategy")
        require_identifier(self.selected_candidate_id, "selected_candidate_id")
        if len(self.selected_manifest_hash) != 64:
            raise ValueError("selected_manifest_hash must be a SHA-256 digest")
        if not self.scores:
            raise ValueError("baseline selection needs candidate scores")
        require_identifier(self.scoring_model, "baseline scoring_model")

    def to_dict(self) -> dict[str, object]:
        return {
            "strategy": self.strategy,
            "selected_manifest_hash": self.selected_manifest_hash,
            "selected_candidate_id": self.selected_candidate_id,
            "scores": list(self.scores),
            "scoring_model": self.scoring_model,
        }


def select_public_baseline(
    strategy: str,
    pool: Sequence[CandidateFragmentManifest],
    *,
    random_key: int = 0,
    state: PublicSearchState | None = None,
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
            (manifest.candidate_id, _frontier_3d_score(manifest, state)) for manifest in legal
        )
        selected = max(
            legal,
            key=lambda manifest: (_frontier_3d_score(manifest, state), manifest.candidate_id),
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
        scores = tuple(
            (manifest.candidate_id, _racer_inspired_auction_score(manifest, state))
            for manifest in legal
        )
        selected = max(
            legal,
            key=lambda manifest: (
                _racer_inspired_auction_score(manifest, state),
                manifest.candidate_id,
            ),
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
        scoring_model={
            "frontier_3d": "fuel_inspired_cluster_gain_per_makespan",
            "auction": "racer_inspired_public_assignment",
        }.get(strategy, "public_candidate_score"),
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
            source_observation_ids=frontier.source_observation_ids,
            # Projecting a ray-prefix off its original observed ray invalidates
            # that geometry claim.  The fixed-height control keeps public
            # provenance but is explicitly a projected proposal, with the
            # common guard again responsible for physical feasibility.
            proposal_kind=(
                "fixed_altitude_projection"
                if frontier.proposal_kind == "ray_prefix"
                else frontier.proposal_kind
            ),
            cluster_id=frontier.cluster_id,
            cluster_relative_height_band=frontier.cluster_relative_height_band,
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
    "candidate_intent_from_public_paths",
    "fixed_altitude_frontiers",
    "identity_path_guard",
    "public_candidate_pool_hash",
    "select_public_baseline",
]
