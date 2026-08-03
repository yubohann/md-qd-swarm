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
from itertools import permutations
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
    """A candidate view location extracted from public sparse-range mapping."""

    frontier_id: str
    position_m: Point3
    information_gain: float
    traversal_risk: float
    source_observation_ids: tuple[str, ...] = ()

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


def identity_path_guard(agent_id: str, path_m: tuple[Point3, ...]) -> GuardedPath:
    """Test-only pass-through guard; never use this function for P07."""

    require_identifier(agent_id, "agent_id")
    return GuardedPath(legal=True, path_m=path_m)


def _public_distinct_assignments(
    agent_count: int, frontier_count: int, limit: int
) -> tuple[tuple[int, ...], ...]:
    """Enumerate public, collision-agnostic assignment proposals.

    The former cyclic emitter produced at most one rotational pattern for each
    frontier.  It therefore silently collapsed a two-agent/three-frontier
    choice into three nearly identical team behaviours.  Here we enumerate
    non-repeating assignments.  The caller subsequently applies the runtime
    guard and behaviour-stratified down-selection; neither stage can see
    evaluator geometry or future observations.
    """

    if limit < 1:
        raise ValueError("candidate proposal limit must be positive")
    if frontier_count < agent_count:
        raise ValueError("public candidate emission needs one distinct frontier per agent")
    # Avoid a factorial blow-up for N=6 while retaining enough alternatives
    # for guard rejection and behaviour-stratified selection.
    proposal_limit = max(limit, limit * 16)
    rows: list[tuple[int, ...]] = []
    for assignment in permutations(range(frontier_count), agent_count):
        rows.append(assignment)
        if len(rows) >= proposal_limit:
            break
    if not rows:
        raise ValueError("could not build a distinct public frontier assignment")
    return tuple(rows)


def _duration_for_path(
    path_m: tuple[Point3, ...], timing_model: ConservativeTransitTimingModel
) -> float:
    return timing_model.estimate_seconds(path_m)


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
    for agent_index, (agent, frontier_index) in enumerate(
        zip(state.agents, assignment, strict=True)
    ):
        frontier = state.frontiers[frontier_index]
        guarded = guard(agent.agent_id, (agent.position_m, frontier.position_m))
        travel_s = _duration_for_path(guarded.path_m, state.transit_timing_model)
        arrival_s = state.decision_start_s + travel_s
        observation_end_s = arrival_s + state.observe_dwell_s
        within_window = observation_end_s <= state.decision_start_s + duration_limit + 1.0e-9
        legal = guarded.legal and within_window
        feasible = feasible and legal
        if not guarded.legal:
            admission_reasons.append(guarded.reason or "static_path_rejected")
        if not within_window:
            admission_reasons.append("decision_window_exceeded")
        endpoint = guarded.path_m[-1]
        transit_paths.append(guarded.path_m)
        total_cost += travel_s
        total_quality += frontier.information_gain * (1.0 - frontier.traversal_risk)
        common_features = (
            ("frontier_rank", frontier_index),
            ("guard_rewritten", guarded.rewritten),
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
    # Weak-baseline P07 retains its deterministic proposal prefix, including
    # rejected rows in the shared denominator.  QD calibration instead needs
    # the behaviour-stratified emitter below; mixing the two would hide guard
    # rejections from a baseline audit.
    if require_qd_intent_richness:
        pool = _select_behaviour_stratified_candidates(pool, limit=candidate_limit)
    else:
        pool = pool[:candidate_limit]
    feasible_count = sum(manifest.feasible for manifest in pool)
    if feasible_count == 0:
        raise ValueError("runtime guard rejected every public candidate")
    if feasible_count < minimum_feasible_candidates:
        raise ValueError(
            "public candidate pool lacks strategy headroom: "
            f"feasible={feasible_count}, required={minimum_feasible_candidates}"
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
    """A transparent cost--utility assignment score, not a GoalSwarm reproduction."""

    agent_penalty = 0.0
    transit_count = 0
    for fragment in manifest.fragments:
        if fragment.type_signature.fragment_type == "transit":
            transit_count += 1
            features = dict(fragment.type_signature.public_features)
            agent_penalty += abs(float(features["vertical_delta_m"])) * 0.05
    if transit_count == 0:
        return float("-inf")
    return manifest.quality_hint - manifest.cost_hint - agent_penalty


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
        scores = tuple((manifest.candidate_id, -manifest.cost_hint) for manifest in legal)
        selected = max(legal, key=lambda manifest: (-manifest.cost_hint, manifest.candidate_id))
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
    "candidate_intent_from_public_paths",
    "fixed_altitude_frontiers",
    "identity_path_guard",
    "public_candidate_pool_hash",
    "select_public_baseline",
]
