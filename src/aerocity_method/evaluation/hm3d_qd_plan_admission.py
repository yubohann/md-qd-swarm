"""Compile a rich, receipt-provenanced QD action set without leaking geometry.

The online method proposes frontiers only from delivered sparse-range receipts.
The evaluator may reject unsafe routes, but it exposes only the guarded route or
a reason code.  This module then verifies that the *remaining legal choices*
are behaviourally rich enough for QD before an archive selector can run.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from aerocity_method.adapters.hm3d_baselines import (
    JointManifestGuard,
    PathGuard,
    PublicSearchState,
    build_public_candidate_pool,
    public_candidate_pool_hash,
)
from aerocity_method.contracts.io import require_identifier
from aerocity_method.contracts.models import CandidateFragmentManifest
from aerocity_method.contracts.privacy import walk_public_payload
from aerocity_method.evaluation.hm3d_exploration_plan import (
    PublicExplorationExecutionPlan,
    PublicRoutePlan,
    PublicTeamCandidatePlan,
)
from aerocity_method.runtime.hm3d_realised_qd import (
    CandidateIntentRichnessAudit,
    audit_public_candidate_intent_richness,
)

QD_PLAN_ADMISSION_SCHEMA_VERSION = "hm3d-receipt-grounded-qd-plan-admission-v1"
_ALTITUDE_TOLERANCE_M = 1.0e-9


def _sha256(value: str, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{name} must be a SHA-256 digest")
    try:
        int(value, 16)
    except ValueError as exc:
        raise ValueError(f"{name} must be a SHA-256 digest") from exc
    return value


def _transit_paths(
    manifest: CandidateFragmentManifest,
    expected_agent_ids: Sequence[str],
) -> tuple[tuple[str, tuple[tuple[float, float, float], ...]], ...]:
    paths: dict[str, tuple[tuple[float, float, float], ...]] = {}
    for fragment in manifest.fragments:
        if fragment.type_signature.fragment_type != "transit":
            continue
        if fragment.agent_id in paths:
            raise ValueError("candidate manifest has more than one transit path per agent")
        if len(fragment.path) < 2:
            raise ValueError("candidate transit path is empty")
        paths[fragment.agent_id] = tuple(fragment.path)
    expected = tuple(sorted(expected_agent_ids))
    if tuple(sorted(paths)) != expected:
        raise ValueError("candidate transit paths do not cover the public fleet")
    return tuple((agent_id, paths[agent_id]) for agent_id in expected)


def _public_team_candidate(manifest: CandidateFragmentManifest) -> PublicTeamCandidatePlan:
    paths = _transit_paths(
        manifest,
        tuple(fragment.agent_id for fragment in manifest.fragments if fragment.type_signature.fragment_type == "transit"),
    )
    if not paths:
        raise ValueError("candidate manifest has no transit routes")
    route_count = len(paths)
    return PublicTeamCandidatePlan(
        candidate_id=manifest.candidate_id,
        routes=tuple(
            PublicRoutePlan(
                agent_id=agent_id,
                route_m=path,
                # These are the common public hint totals split among routes;
                # their sum exactly matches the candidate manifest.
                expected_free_gain_m3=manifest.quality_hint / route_count,
                energy_hint_j=manifest.cost_hint / route_count,
            )
            for agent_id, path in paths
        ),
    )


def _remove_adjacent_duplicates(
    path: Sequence[tuple[float, float, float]],
) -> tuple[tuple[float, float, float], ...]:
    output: list[tuple[float, float, float]] = []
    for point in path:
        if not output or math.dist(output[-1], point) > _ALTITUDE_TOLERANCE_M:
            output.append(point)
    return tuple(output)


def _fixed_altitude_counterfactual(
    source: PublicTeamCandidatePlan,
    guard: PathGuard,
) -> PublicTeamCandidatePlan:
    """Project one free-height team plan while keeping evaluator guard authority.

    A short arbitrary horizontal move is not a fixed-height counterfactual of
    a free-height route.  This projection preserves all public XY waypoints
    and timing hints.  If its projection collapses or cannot be safely flown,
    it is rejected rather than replaced with an easier route.
    """

    projected_routes: list[PublicRoutePlan] = []
    for route in source.routes:
        altitude = route.route_m[0][2]
        projected = _remove_adjacent_duplicates(
            tuple((point[0], point[1], altitude) for point in route.route_m)
        )
        if len(projected) < 2:
            raise ValueError("fixed-height projection has no horizontal movement")
        guarded = guard(route.agent_id, projected)
        if not guarded.legal:
            raise ValueError("fixed-height projection was rejected by the evaluator guard")
        if (
            math.dist(guarded.path_m[0], projected[0]) > _ALTITUDE_TOLERANCE_M
            or any(abs(point[2] - altitude) > _ALTITUDE_TOLERANCE_M for point in guarded.path_m)
        ):
            raise ValueError("evaluator guard changed the fixed-height counterfactual")
        projected_routes.append(
            PublicRoutePlan(
                agent_id=route.agent_id,
                route_m=guarded.path_m,
                expected_free_gain_m3=route.expected_free_gain_m3,
                energy_hint_j=route.energy_hint_j,
            )
        )
    return PublicTeamCandidatePlan(
        candidate_id=f"{source.candidate_id}-fixed-altitude-control",
        routes=tuple(projected_routes),
        fixed_altitude_control=True,
    )


@dataclass(frozen=True, slots=True)
class ReceiptGroundedQDPlanAdmission:
    """The only QD-ready action authority emitted from public receipts."""

    plan: PublicExplorationExecutionPlan
    source_frontier_emission_sha256: str
    emitted_manifest_pool_sha256: str
    intent_audit: CandidateIntentRichnessAudit
    proposed_candidate_count: int
    legal_free_height_candidate_count: int
    rejection_counts: tuple[tuple[str, int], ...]
    fixed_altitude_source_candidate_id: str
    schema_version: str = QD_PLAN_ADMISSION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != QD_PLAN_ADMISSION_SCHEMA_VERSION:
            raise ValueError("QD plan admission schema mismatch")
        _sha256(self.source_frontier_emission_sha256, "source frontier emission hash")
        _sha256(self.emitted_manifest_pool_sha256, "emitted manifest pool hash")
        require_identifier(self.fixed_altitude_source_candidate_id, "fixed-altitude source candidate")
        if (
            self.proposed_candidate_count < 1
            or self.legal_free_height_candidate_count < 1
            or self.legal_free_height_candidate_count > self.proposed_candidate_count
        ):
            raise ValueError("QD plan admission candidate counts are invalid")
        if self.intent_audit.status != "QD_CANDIDATE_INTENT_ADMITTED":
            raise ValueError("QD plan admission cannot serialize a failed intent audit")
        if len(self.plan.candidates) != self.legal_free_height_candidate_count + 1:
            raise ValueError("QD plan must contain all legal free-height candidates plus one control")
        if sum(candidate.fixed_altitude_control for candidate in self.plan.candidates) != 1:
            raise ValueError("QD plan must contain exactly one fixed-altitude control")
        walk_public_payload(self.to_dict())

    def to_dict(self) -> dict[str, object]:
        return {
            **self.plan.to_dict(),
            "qd_plan_admission_schema_version": self.schema_version,
            "plan_sha256": self.plan.digest,
            "source_frontier_emission_sha256": self.source_frontier_emission_sha256,
            "emitted_manifest_pool_sha256": self.emitted_manifest_pool_sha256,
            "intent_audit": self.intent_audit.to_dict(),
            "safety_admission": {
                "proposed_candidate_count": self.proposed_candidate_count,
                "legal_free_height_candidate_count": self.legal_free_height_candidate_count,
                "rejection_counts": dict(self.rejection_counts),
                "evaluator_geometry_exposed_to_method": False,
            },
            "fixed_altitude_counterfactual": {
                "source_free_height_candidate_id": self.fixed_altitude_source_candidate_id,
                "construction": "same_public_xy_route_projected_to_each_agent_initial_height_then_re_guarded",
            },
            "synthetic": False,
            "formal_result": False,
            "claim_limit": "QD candidate-emitter calibration only; no QD task-quality result exists.",
        }


def compile_receipt_grounded_qd_plan(
    state: PublicSearchState,
    guard: PathGuard,
    *,
    scene_id: str,
    source_frontier_emission_sha256: str,
    plan_id: str,
    candidate_limit: int = 8,
    joint_guard: JointManifestGuard | None = None,
) -> ReceiptGroundedQDPlanAdmission:
    """Admit a rich QD decision only after actual safety filtering.

    The candidate pool must remain rich *after* route and team-separation
    checks.  This is the missing link that prevents a visually diverse frontier
    list from becoming a one-mode executable action set.
    """

    _sha256(source_frontier_emission_sha256, "source frontier emission hash")
    require_identifier(scene_id, "scene_id")
    require_identifier(plan_id, "plan_id")
    pool = build_public_candidate_pool(
        state,
        guard,
        candidate_limit=candidate_limit,
        joint_guard=joint_guard,
        minimum_feasible_candidates=6,
        require_qd_intent_richness=True,
    )
    legal = tuple(manifest for manifest in pool if manifest.feasible)
    intent_audit = audit_public_candidate_intent_richness(
        legal,
        minimum_feasible_candidates=6,
    )
    if intent_audit.status != "QD_CANDIDATE_INTENT_ADMITTED":
        raise ValueError("evaluator-filtered QD candidate pool is not intent-rich")
    free_candidates = tuple(_public_team_candidate(manifest) for manifest in legal)
    # Try source plans in deterministic public-value order.  No alternative
    # route is invented when a projection is unsafe.
    counterfactual: PublicTeamCandidatePlan | None = None
    counterfactual_source = ""
    for candidate in sorted(
        free_candidates,
        key=lambda row: (
            row.expected_free_gain_m3 / max(row.energy_hint_j, 1.0e-9),
            row.candidate_id,
        ),
        reverse=True,
    ):
        try:
            counterfactual = _fixed_altitude_counterfactual(candidate, guard)
        except ValueError:
            continue
        counterfactual_source = candidate.candidate_id
        break
    if counterfactual is None:
        raise ValueError("no safety-admitted fixed-height projection exists for the QD pool")
    rejection_counter: Counter[str] = Counter()
    for manifest in pool:
        if manifest.feasible:
            continue
        for reason in manifest.admission_reasons:
            rejection_counter[reason] += 1
    plan = PublicExplorationExecutionPlan(
        plan_id=plan_id,
        scene_id=scene_id,
        episode_id=state.context.episode_id,
        decision_duration_s=state.decision_duration_s,
        candidates=free_candidates + (counterfactual,),
    )
    return ReceiptGroundedQDPlanAdmission(
        plan=plan,
        source_frontier_emission_sha256=source_frontier_emission_sha256,
        emitted_manifest_pool_sha256=public_candidate_pool_hash(pool),
        intent_audit=intent_audit,
        proposed_candidate_count=len(pool),
        legal_free_height_candidate_count=len(free_candidates),
        rejection_counts=tuple(sorted(rejection_counter.items())),
        fixed_altitude_source_candidate_id=counterfactual_source,
    )


__all__ = [
    "QD_PLAN_ADMISSION_SCHEMA_VERSION",
    "ReceiptGroundedQDPlanAdmission",
    "compile_receipt_grounded_qd_plan",
]
