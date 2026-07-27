"""Target-free 3-D adaptation of DP-GMM frontier prioritization.

The comparator follows Devassy et al. (IEEE RA-L 2026): one viewpoint is
maintained per frontier, expected information gain is normalized, viewpoints
are softly clustered with a variational Dirichlet-process GMM, and each robot
uses the component most responsible for its current pose.  This module only
consumes public occupancy-belief products and public geometry.  Hidden SAR
targets, N2 routes, witnesses, and evaluator loss sets are deliberately absent.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass

from ..contracts import EpisodeSpec, MethodSpec, PublicEpisodeSpec
from ..method.qdr import PublicContext, RouteCandidate
from ..scene.catalogue import SceneCatalogue
from .candidates import (
    CandidateGenerationBudget,
    CandidateGenerationReport,
    generate_route_candidate_batch,
)
from .receipts import ActionProposal, PublicActionOutcome

BASELINE_ID = "dpgmm-probabilistic-frontier"


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class FrontierViewpoint:
    """A target-free viewpoint derived from a public occupancy frontier."""

    pose_id: str
    expected_information_gain: float

    def __post_init__(self) -> None:
        if not isinstance(self.pose_id, str) or not self.pose_id.strip():
            raise ValueError("frontier viewpoint requires a non-empty public pose ID")
        gain = float(self.expected_information_gain)
        if not math.isfinite(gain) or gain <= 0.0:
            raise ValueError("frontier information gain must be finite and positive")
        object.__setattr__(self, "expected_information_gain", gain)


@dataclass(frozen=True, slots=True)
class PublicFrontierBelief:
    """Frozen public frontier snapshot; it contains no target-level truth."""

    map_state_sha256: str
    observed_at_s: float
    viewpoints: tuple[FrontierViewpoint, ...]

    def __post_init__(self) -> None:
        if not _is_sha256(self.map_state_sha256):
            raise ValueError("frontier belief requires a public map-state SHA-256")
        observed_at_s = float(self.observed_at_s)
        if not math.isfinite(observed_at_s) or observed_at_s < 0.0:
            raise ValueError("frontier observation time must be finite and non-negative")
        object.__setattr__(self, "observed_at_s", observed_at_s)
        object.__setattr__(self, "viewpoints", tuple(self.viewpoints))
        if len(self.viewpoints) < 2:
            raise ValueError("DP-GMM frontier belief requires at least two viewpoints")
        pose_ids = tuple(viewpoint.pose_id for viewpoint in self.viewpoints)
        if len(set(pose_ids)) != len(pose_ids):
            raise ValueError("frontier viewpoint IDs must be unique")

    @property
    def digest(self) -> str:
        return _canonical_sha256(asdict(self))


@dataclass(frozen=True, slots=True)
class DPGMMFrontierConfig:
    """Pre-registered parameters from the RA-L comparator adaptation."""

    lambda_frontier_priority: float = 0.6
    lambda_original_frontier_weight: float = 0.6
    lambda_distance: float = 0.4
    maximum_components: int = 12
    maximum_iterations: int = 500
    covariance_regularization: float = 1e-5

    def __post_init__(self) -> None:
        for name in (
            "lambda_frontier_priority",
            "lambda_original_frontier_weight",
            "lambda_distance",
            "covariance_regularization",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, value)
        for name in ("maximum_components", "maximum_iterations"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 2:
                raise ValueError(f"{name} must be an integer of at least two")

    @property
    def digest(self) -> str:
        return _canonical_sha256(asdict(self))


@dataclass(frozen=True, slots=True)
class DPGMMFrontierDecision:
    belief_sha256: str
    config_sha256: str
    candidate_report: CandidateGenerationReport
    candidate_scores: tuple[float, ...]
    selected_index: int
    effective_component_count: int
    mixture_converged: bool
    priority_evidence_sha256: str

    def __post_init__(self) -> None:
        for name in ("belief_sha256", "config_sha256", "priority_evidence_sha256"):
            if not _is_sha256(getattr(self, name)):
                raise ValueError(f"{name} must be a SHA-256 digest")
        object.__setattr__(self, "candidate_scores", tuple(self.candidate_scores))
        if len(self.candidate_scores) != len(self.candidate_report.candidates):
            raise ValueError("frontier scores must align with the candidate bundle")
        if any(not math.isfinite(float(score)) for score in self.candidate_scores):
            raise ValueError("frontier candidate scores must be finite")
        if not 0 <= self.selected_index < len(self.candidate_scores):
            raise ValueError("selected frontier candidate index is outside the bundle")
        if self.selected_index != max(
            range(len(self.candidate_scores)),
            key=lambda index: (
                self.candidate_scores[index],
                self.candidate_report.candidates[index].digest(),
            ),
        ):
            raise ValueError("frontier decision did not select the highest scored candidate")
        if self.effective_component_count < 1:
            raise ValueError("DP-GMM must retain at least one effective component")
        if self.mixture_converged is not True:
            raise ValueError("non-converged DP-GMM decisions fail closed")

    @property
    def selected_candidate(self) -> RouteCandidate:
        return self.candidate_report.candidates[self.selected_index]

    @property
    def digest(self) -> str:
        return _canonical_sha256(
            {
                "belief_sha256": self.belief_sha256,
                "config_sha256": self.config_sha256,
                "candidate_bundle_sha256": self.candidate_report.candidate_bundle_sha256,
                "candidate_scores": self.candidate_scores,
                "selected_index": self.selected_index,
                "effective_component_count": self.effective_component_count,
                "mixture_converged": self.mixture_converged,
                "priority_evidence_sha256": self.priority_evidence_sha256,
            }
        )


@dataclass(frozen=True, slots=True)
class DPGMMComparatorReceipt:
    decision_sha256: str
    candidate_bundle_sha256: str
    selected_candidate_sha256: str
    proposal_sha256: str
    action_token_sha256: str
    action_receipt_sha256: str
    realized_descriptor_source: str
    candidate_budget: int
    route_attempt_count: int
    maximum_route_attempts: int

    @property
    def native_claim_eligible(self) -> bool:
        return self.realized_descriptor_source == "native-applied-pose-v1"

    @property
    def digest(self) -> str:
        return _canonical_sha256(asdict(self))


def _normalised_position(catalogue: SceneCatalogue, pose_id: str) -> tuple[float, ...]:
    pose_map = {pose.pose_id: pose for pose in catalogue.legal_viewposes()}
    pose = pose_map[pose_id]
    lower = catalogue.bounds_min
    upper = catalogue.bounds_max
    return (
        (pose.position.x - lower.x) / (upper.x - lower.x),
        (pose.position.y - lower.y) / (upper.y - lower.y),
        (pose.position.z - lower.z) / (upper.z - lower.z),
    )


def _fit_joint_priorities(
    *,
    episode: PublicEpisodeSpec,
    catalogue: SceneCatalogue,
    belief: PublicFrontierBelief,
    seed: int,
    config: DPGMMFrontierConfig,
) -> tuple[tuple[dict[str, float], ...], int, bool, str]:
    try:
        import numpy as np
        from sklearn.mixture import BayesianGaussianMixture
    except ImportError as exc:  # pragma: no cover - depends on optional install
        raise RuntimeError(
            "DP-GMM comparator requires the project 'baselines' optional dependency"
        ) from exc

    legal_ids = {pose.pose_id for pose in catalogue.legal_viewposes()}
    frontier_ids = tuple(viewpoint.pose_id for viewpoint in belief.viewpoints)
    unknown = sorted(set(frontier_ids) - legal_ids)
    if unknown:
        raise ValueError(f"frontier belief references unknown public poses: {unknown}")
    if any(start not in legal_ids for start in episode.agent_start_pose_ids):
        raise ValueError("episode start is absent from the public catalogue")

    positions = np.asarray(
        [_normalised_position(catalogue, pose_id) for pose_id in frontier_ids],
        dtype=np.float64,
    )
    gains = np.asarray(
        [viewpoint.expected_information_gain for viewpoint in belief.viewpoints],
        dtype=np.float64,
    )
    information_probabilities = gains / gains.sum()
    component_count = min(config.maximum_components, len(frontier_ids))
    model = BayesianGaussianMixture(
        n_components=component_count,
        covariance_type="full",
        weight_concentration_prior_type="dirichlet_process",
        weight_concentration_prior=1.0 / component_count,
        reg_covar=config.covariance_regularization,
        max_iter=config.maximum_iterations,
        n_init=3,
        init_params="kmeans",
        random_state=seed % (2**32 - 1),
    )
    model.fit(positions)
    converged = bool(model.converged_)
    if not converged:
        raise RuntimeError("variational DP-GMM did not converge within the fixed budget")
    viewpoint_responsibilities = model.predict_proba(positions)
    priorities: list[dict[str, float]] = []
    priority_rows: list[dict[str, object]] = []
    for agent_index, start_id in enumerate(episode.agent_start_pose_ids):
        start = np.asarray([_normalised_position(catalogue, start_id)], dtype=np.float64)
        chosen_component = int(model.predict_proba(start)[0].argmax())
        coherence = viewpoint_responsibilities[:, chosen_component]
        coherence_sum = float(coherence.sum())
        if coherence_sum <= 0.0:
            raise RuntimeError("chosen DP-GMM component has zero frontier coherence")
        coherence_probabilities = coherence / coherence_sum
        joint = information_probabilities * coherence_probabilities
        agent_priorities = {
            pose_id: float(value) for pose_id, value in zip(frontier_ids, joint, strict=True)
        }
        priorities.append(agent_priorities)
        priority_rows.append(
            {
                "agent_index": agent_index,
                "start_pose_id": start_id,
                "chosen_component": chosen_component,
                "joint_priorities": sorted(agent_priorities.items()),
            }
        )
    effective = int((model.weights_ > 1.0 / (10.0 * len(frontier_ids))).sum())
    evidence = {
        "belief_sha256": belief.digest,
        "config_sha256": config.digest,
        "frontier_pose_ids": frontier_ids,
        "normalized_information_probabilities": information_probabilities.tolist(),
        "mixture_weights": model.weights_.tolist(),
        "agent_priorities": priority_rows,
    }
    return tuple(priorities), max(1, effective), converged, _canonical_sha256(evidence)


def generate_dpgmm_frontier_decision(
    *,
    episode: PublicEpisodeSpec,
    catalogue: SceneCatalogue,
    belief: PublicFrontierBelief,
    seed: int,
    candidate_budget: int,
    maximum_attempt_multiplier: int = 80,
    config: DPGMMFrontierConfig | None = None,
) -> DPGMMFrontierDecision:
    """Produce a fixed-budget joint route decision from public frontier belief."""
    if not isinstance(candidate_budget, int) or isinstance(candidate_budget, bool):
        raise ValueError("candidate_budget must be an integer")
    if candidate_budget < 2:
        raise ValueError("candidate_budget must be at least two")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("frontier policy seed must be a non-negative integer")
    config = config or DPGMMFrontierConfig()
    priorities, effective, converged, priority_sha256 = _fit_joint_priorities(
        episode=episode,
        catalogue=catalogue,
        belief=belief,
        seed=seed,
        config=config,
    )

    pose_map = {pose.pose_id: pose for pose in catalogue.legal_viewposes()}
    retained_ids = set(episode.agent_start_pose_ids)
    retained_ids.update(viewpoint.pose_id for viewpoint in belief.viewpoints)
    filtered_catalogue = SceneCatalogue(
        scene_id=catalogue.scene_id,
        layout_hash=catalogue.layout_hash,
        overlay_hash=catalogue.overlay_hash,
        support_sites=catalogue.support_sites,
        viewposes=tuple(pose_map[pose_id] for pose_id in sorted(retained_ids)),
        geometry_evidence_kind=catalogue.geometry_evidence_kind,
        bounds_min=catalogue.bounds_min,
        bounds_max=catalogue.bounds_max,
    )
    candidate_report = generate_route_candidate_batch(
        episode=episode,
        catalogue=filtered_catalogue,
        seed=seed,
        budget=CandidateGenerationBudget(
            candidate_count=candidate_budget,
            maximum_attempt_multiplier=maximum_attempt_multiplier,
            route_policy="cooperative-region-frontier",
        ),
        qd_enabled=False,
    )
    scores: list[float] = []
    for candidate in candidate_report.candidates:
        joint_values = [
            priorities[agent_index].get(pose_id, 0.0)
            for agent_index, route in enumerate(candidate.agent_route_pose_ids)
            for pose_id in route
        ]
        mean_joint_priority = sum(joint_values) / len(joint_values)
        normalized_cost = candidate.expected_cost_s / max(episode.time_budget_s, 1.0)
        scores.append(
            config.lambda_frontier_priority * mean_joint_priority
            - config.lambda_distance * normalized_cost
        )
    selected_index = max(
        range(len(scores)),
        key=lambda index: (scores[index], candidate_report.candidates[index].digest()),
    )
    return DPGMMFrontierDecision(
        belief.digest,
        config.digest,
        candidate_report,
        tuple(scores),
        selected_index,
        effective,
        converged,
        priority_sha256,
    )


def frontier_decision_proposal(
    *,
    decision: DPGMMFrontierDecision,
    episode: EpisodeSpec,
    method: MethodSpec,
    context: PublicContext,
) -> ActionProposal:
    """Project the selected comparator route into the common ActionProposal ABI."""
    if method.method_id != BASELINE_ID:
        raise ValueError("MethodSpec does not identify the DP-GMM comparator")
    if method.candidate_budget != len(decision.candidate_report.candidates):
        raise ValueError("comparator decision violates the hash-bound candidate budget")
    context.validate_against(episode.public_spec)
    candidate = decision.selected_candidate
    return ActionProposal(
        action_id=f"{BASELINE_ID}-{decision.digest[:12]}",
        episode_public_hash=episode.public_hash,
        method_hash=method.method_hash,
        context_hash=context.digest(),
        action_budget_s=candidate.expected_cost_s,
        descriptor=candidate.descriptor,
        agent_route_pose_ids=candidate.agent_route_pose_ids,
        agent_route_headings_deg=candidate.agent_route_headings_deg,
        agent_region_subtask_ids=candidate.agent_region_subtask_ids,
        agent_communication_pose_ids=candidate.agent_communication_pose_ids,
    )


def bind_dpgmm_comparator_receipt(
    *,
    decision: DPGMMFrontierDecision,
    proposal: ActionProposal,
    outcome: PublicActionOutcome,
) -> DPGMMComparatorReceipt:
    """Bind planning budget and a common physical receipt without promoting fixtures."""
    candidate = decision.selected_candidate
    if proposal.agent_route_pose_ids != candidate.agent_route_pose_ids:
        raise ValueError("comparator proposal route differs from the selected candidate")
    if proposal.agent_route_headings_deg != candidate.agent_route_headings_deg:
        raise ValueError("comparator proposal headings differ from the selected candidate")
    if proposal.digest() != outcome.proposal_digest:
        raise ValueError("comparator outcome belongs to another proposal")
    report = decision.candidate_report
    return DPGMMComparatorReceipt(
        decision.digest,
        report.candidate_bundle_sha256,
        candidate.digest(),
        proposal.digest(),
        outcome.action_token_sha256,
        outcome.receipt_sha256,
        outcome.realized_descriptor_source,
        len(report.candidates),
        report.attempt_count,
        report.maximum_attempts,
    )
