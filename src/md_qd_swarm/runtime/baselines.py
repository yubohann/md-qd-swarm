"""Runtime baseline registry and target-free fixed-budget candidate generation."""

from __future__ import annotations

from dataclasses import dataclass

from ..contracts import EpisodeSpec
from ..method.qdr import RouteCandidate
from ..scene.catalogue import SceneCatalogue
from .candidates import CandidateGenerationBudget, generate_route_candidates
from .probabilistic_frontier import (
    BASELINE_ID as DPGMM_FRONTIER_BASELINE_ID,
)
from .probabilistic_frontier import (
    PublicFrontierBelief,
    generate_dpgmm_frontier_decision,
)


@dataclass(frozen=True, slots=True)
class BaselineDefinition:
    baseline_id: str
    comparison_role: str
    route_policy: str | None
    cooperation_requirement: str
    uses_3d_viewposes: bool
    uses_fov_allocation: bool
    uses_communication: bool
    uses_safety_admission: bool
    implementation_status: str
    native_claim_eligible: bool
    evaluator_private: bool = False

    @property
    def executable(self) -> bool:
        return not self.evaluator_private and self.route_policy is not None

    @property
    def strong_comparator(self) -> bool:
        return self.comparison_role == "primary-comparator" and self.native_claim_eligible

    @property
    def primary_comparator(self) -> bool:
        return self.comparison_role == "primary-comparator"


BASELINES = {
    item.baseline_id: item
    for item in (
        BaselineDefinition(
            "independent-3d-coverage",
            "diagnostic-lower-bound",
            "independent-3d-coverage",
            "diagnostic-only",
            True,
            False,
            False,
            False,
            "diagnostic-candidate-generator",
            False,
        ),
        BaselineDefinition(
            "cooperative-region-frontier",
            "primary-comparator",
            "cooperative-region-frontier",
            "required",
            True,
            False,
            True,
            False,
            "planned-candidate-generator-only",
            False,
        ),
        BaselineDefinition(
            "fov-aware-region-allocation",
            "primary-comparator",
            "fov-aware-region-allocation",
            "required",
            True,
            True,
            True,
            False,
            "planned-candidate-generator-only",
            False,
        ),
        BaselineDefinition(
            "communication-rendezvous-safety",
            "primary-comparator",
            "communication-rendezvous-safety",
            "required",
            True,
            True,
            True,
            True,
            "planned-candidate-generator-only",
            False,
        ),
        BaselineDefinition(
            DPGMM_FRONTIER_BASELINE_ID,
            "primary-comparator",
            DPGMM_FRONTIER_BASELINE_ID,
            "required",
            True,
            True,
            True,
            True,
            "executable-common-receipt-pending-native",
            False,
        ),
        BaselineDefinition(
            "evaluator-private-bounded-oracle-reference",
            "theoretical-reference",
            None,
            "not-applicable",
            True,
            True,
            True,
            True,
            "evaluator-private-bounded-reference",
            False,
            evaluator_private=True,
        ),
    )
}


def executable_baseline_ids() -> tuple[str, ...]:
    return tuple(item.baseline_id for item in BASELINES.values() if item.executable)


def strong_baseline_ids() -> tuple[str, ...]:
    return tuple(
        item.baseline_id for item in BASELINES.values() if item.strong_comparator
    )


def primary_baseline_ids() -> tuple[str, ...]:
    return tuple(
        item.baseline_id for item in BASELINES.values() if item.primary_comparator
    )


def generate_baseline_candidates(
    *,
    baseline_id: str,
    episode: EpisodeSpec,
    catalogue: SceneCatalogue,
    seed: int,
    candidate_count: int = 32,
    frontier_belief: PublicFrontierBelief | None = None,
) -> tuple[RouteCandidate, ...]:
    """Generate a target-free pool; native admission still decides executability."""
    definition = BASELINES.get(baseline_id)
    if definition is None:
        raise ValueError(f"unknown baseline: {baseline_id}")
    if not definition.executable or definition.route_policy is None:
        raise ValueError("evaluator-private oracle is not an executable method baseline")
    if baseline_id == DPGMM_FRONTIER_BASELINE_ID:
        if frontier_belief is None:
            raise ValueError("DP-GMM baseline requires a public frontier belief")
        return generate_dpgmm_frontier_decision(
            episode=episode.public_spec,
            catalogue=catalogue,
            belief=frontier_belief,
            seed=seed,
            candidate_budget=candidate_count,
        ).candidate_report.candidates
    if frontier_belief is not None:
        raise ValueError("frontier belief is only valid for the DP-GMM baseline")
    budget = CandidateGenerationBudget(
        candidate_count=candidate_count,
        route_policy=definition.route_policy,
    )
    return generate_route_candidates(
        episode=episode.public_spec,
        catalogue=catalogue,
        seed=seed,
        budget=budget,
        qd_enabled=False,
        route_policy=definition.route_policy,
    )
