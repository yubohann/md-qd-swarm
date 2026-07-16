"""Top-K closed-loop return labels for T32 candidate actions.

The label contract deliberately separates:
L1 warm start labels: cheap teacher_score / label_action_index.
L2 top-K closed-loop labels: forced candidate returns vs heuristic default.
L3 formal validation: paired actor-off / actor-on rows on validation/blind.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import random
from typing import Any, Mapping, Sequence

from .contracts import CandidateAction, CandidateSet, hash_json
from .public_route_regret import PUBLIC_ROUTE_REGRET_SCHEMA
from .route_candidate_selection import (
    PROPOSAL_GENERATOR_SEMANTICS,
    ROUTE_RANKING_POLICY_V3,
    candidate_identifier,
    pareto_dominance_map,
    public_route_priority,
)


LABEL_SCHEMA = "md_qd_swarm_t32_topk_closed_loop_return_label_v1"
LEGACY_TEACHER_SCORE_FIELD = "teacher_score"
PROXY_TEACHER_SCORE_FIELD = "proxy_teacher_score"
OPPORTUNITY_SOURCE_NAMES = {
    "sector_altitude_debt",
    "far_tail_sparse",
    "post_confirm_debt",
    "descriptor_cell_ranker_candidate",
    "graph_attention_candidate",
    "diffusion_route_proposal",
}
HARD_NEGATIVE_SOURCE_NAMES = {
    "myopic_confusable_candidate",
}

# The public C3 candidate feature ABI is frozen at 106 values.  These fields
# are independently recorded by the collection dataset builder; they do not
# expose evaluator-hidden targets or a teacher score.
PUBLIC_C3_FEATURE_INDEX = {
    "candidate_start_distance_norm": 86,
    "base_to_candidate_xy_norm": 88,
}


@dataclass(frozen=True)
class TopKSelectionConfig:
    """Controls expensive forced-rollout candidate selection.

    The goal is to avoid the old failure mode where K=4/8 only keeps the
    obvious proxy-teacher candidates and never tests a genuinely useful source.
    """

    k: int = 8
    min_per_source: int = 1
    exploration_count: int = 1
    min_opportunity_candidates: int = 3
    min_hard_negative_candidates: int = 2
    random_seed: int = 0
    include_heuristic_default: bool = True
    allow_teacher_score_sampling: bool = False
    require_distinct_opportunity_public_cells: bool = False
    require_distinct_opportunity_source_signatures: bool = False
    minimum_opportunity_endpoint_distance_m: float = 0.0
    require_role_exclusive_candidates: bool = False
    opportunity_source_groups: tuple[tuple[str, ...], ...] = field(default_factory=tuple)
    require_opportunity_source_group_coverage: bool = False
    require_opportunity_primary_source_group_coverage: bool = False
    opportunity_excluded_sources: tuple[str, ...] = field(default_factory=tuple)
    opportunity_candidate_start_cost_weight: float = 0.0
    opportunity_base_to_candidate_cost_weight: float = 0.0
    maximum_opportunity_candidate_start_distance_norm: float = 1.0
    maximum_opportunity_base_to_candidate_xy_norm: float = 1.0
    minimum_opportunity_heuristic_default_score_gap: float = -1.0


@dataclass(frozen=True)
class ReturnWeights:
    confirmed_u120: float = 2.0
    confirmed_u220: float = 3.0
    confirmed_u440: float = 2.0
    confirmed_u500: float = 0.0
    aurc_confirmed: float = 0.02
    aurc_confirmed_u220: float = 0.0
    qd_score: float = 0.01
    duplicate_coverage: float = 1.0
    missed_target: float = 2.0
    route_not_executed: float = 5.0
    safety_failure: float = 100.0
    hidden_leakage: float = 1000.0


C3_RETURN_WEIGHT_CONTRACT = "t32_c3_primary_early_efficiency_u220_return_v1"
C3_RETURN_WEIGHTS = ReturnWeights(
    confirmed_u120=0.0,
    confirmed_u220=0.0,
    confirmed_u440=0.0,
    confirmed_u500=0.0,
    aurc_confirmed=0.0,
    aurc_confirmed_u220=0.02,
    qd_score=0.0,
    duplicate_coverage=0.0,
)


@dataclass(frozen=True)
class CandidateReturnLabel:
    candidate_action_id: str
    heuristic_default_action_id: str
    candidate_set_hash: str
    label_level: str
    route_executed: bool
    safety_fail: bool
    hidden_leakage: bool
    confirmed_by_budget: Mapping[str, float]
    baseline_confirmed_by_budget: Mapping[str, float]
    delta_confirmed_by_budget: Mapping[str, float]
    aurc_confirmed: float
    baseline_aurc_confirmed: float
    delta_aurc_confirmed: float
    aurc_confirmed_u220: float
    baseline_aurc_confirmed_u220: float
    delta_aurc_confirmed_u220: float
    qd_score: float
    baseline_qd_score: float
    delta_qd_score: float
    duplicate_coverage_delta: float | None = None
    missed_target_delta: float = 0.0
    time_to_k_updates: Mapping[str, int | None] = field(default_factory=dict)
    time_to_k_censored: Mapping[str, bool] = field(default_factory=dict)
    score: float = 0.0
    schema: str = LABEL_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["closed_loop_label_hash"] = hash_json(
            {
                "candidate_action_id": self.candidate_action_id,
                "candidate_set_hash": self.candidate_set_hash,
                "score": self.score,
                "delta_confirmed_by_budget": dict(self.delta_confirmed_by_budget),
                "delta_aurc_confirmed": self.delta_aurc_confirmed,
                "delta_aurc_confirmed_u220": self.delta_aurc_confirmed_u220,
                "route_executed": self.route_executed,
                "safety_fail": self.safety_fail,
                "hidden_leakage": self.hidden_leakage,
            }
        )
        return data


def _metric(mapping: Mapping[str, Any], *names: str, default: float = 0.0) -> float:
    for name in names:
        if name in mapping and mapping[name] is not None:
            value = mapping[name]
            if isinstance(value, bool):
                return float(value)
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                return float(value)
    return float(default)


def score_closed_loop_return(
    *,
    delta_confirmed_by_budget: Mapping[str, float],
    delta_aurc_confirmed: float,
    delta_qd_score: float,
    duplicate_coverage_delta: float | None,
    missed_target_delta: float,
    route_executed: bool,
    safety_fail: bool,
    hidden_leakage: bool,
    weights: ReturnWeights,
    delta_aurc_confirmed_u220: float = 0.0,
) -> float:
    score = 0.0
    score += weights.confirmed_u120 * float(delta_confirmed_by_budget.get("U120", 0.0))
    score += weights.confirmed_u220 * float(delta_confirmed_by_budget.get("U220", 0.0))
    score += weights.confirmed_u440 * float(delta_confirmed_by_budget.get("U440", 0.0))
    score += weights.confirmed_u500 * float(delta_confirmed_by_budget.get("U500", 0.0))
    score += weights.aurc_confirmed * float(delta_aurc_confirmed)
    score += weights.aurc_confirmed_u220 * float(delta_aurc_confirmed_u220)
    score += weights.qd_score * float(delta_qd_score)
    if duplicate_coverage_delta is not None:
        score -= weights.duplicate_coverage * max(0.0, float(duplicate_coverage_delta))
    score -= weights.missed_target * max(0.0, float(missed_target_delta))
    if not route_executed:
        score -= weights.route_not_executed
    if safety_fail:
        score -= weights.safety_failure
    if hidden_leakage:
        score -= weights.hidden_leakage
    return float(score)


def build_candidate_return_label(
    *,
    candidate_set: CandidateSet,
    candidate_action_id: str,
    rollout_metrics: Mapping[str, Any],
    baseline_metrics: Mapping[str, Any],
    weights: ReturnWeights | None = None,
    label_level: str = "L2_topk_closed_loop",
) -> CandidateReturnLabel:
    weights = weights or ReturnWeights()
    candidate_set.get_action(candidate_action_id)
    baseline_action_id = candidate_set.heuristic_default_action_id

    confirmed_by_budget = {
        "U120": _metric(rollout_metrics, "confirmed@U120", "confirmed_u120"),
        "U220": _metric(rollout_metrics, "confirmed@U220", "confirmed_u220"),
        "U440": _metric(rollout_metrics, "confirmed@U440", "confirmed_u440"),
        "U500": _metric(rollout_metrics, "confirmed@U500", "confirmed_u500"),
        "U660": _metric(rollout_metrics, "confirmed@U660", "confirmed_u660"),
    }
    baseline_confirmed = {
        "U120": _metric(baseline_metrics, "confirmed@U120", "confirmed_u120"),
        "U220": _metric(baseline_metrics, "confirmed@U220", "confirmed_u220"),
        "U440": _metric(baseline_metrics, "confirmed@U440", "confirmed_u440"),
        "U500": _metric(baseline_metrics, "confirmed@U500", "confirmed_u500"),
        "U660": _metric(baseline_metrics, "confirmed@U660", "confirmed_u660"),
    }
    delta_confirmed = {
        key: float(confirmed_by_budget[key] - baseline_confirmed.get(key, 0.0))
        for key in confirmed_by_budget
    }
    aurc = _metric(rollout_metrics, "AURC-confirmed", "aurc_confirmed")
    baseline_aurc = _metric(baseline_metrics, "AURC-confirmed", "aurc_confirmed")
    aurc_u220 = _metric(
        rollout_metrics,
        "AUC-confirmed@U220",
        "aurc_confirmed_u220",
    )
    baseline_aurc_u220 = _metric(
        baseline_metrics,
        "AUC-confirmed@U220",
        "aurc_confirmed_u220",
    )
    qd = _metric(rollout_metrics, "QD-score", "qd_score")
    baseline_qd = _metric(baseline_metrics, "QD-score", "qd_score")
    route_executed = bool(rollout_metrics.get("route_executed", False))
    safety_fail = bool(rollout_metrics.get("safety_fail", False))
    hidden_leakage = bool(rollout_metrics.get("hidden_leakage", False))
    duplicate_raw = rollout_metrics.get("duplicate_coverage_delta")
    duplicate_delta = (
        None
        if duplicate_raw is None
        else _metric(rollout_metrics, "duplicate_coverage_delta")
    )
    missed_delta = _metric(rollout_metrics, "missed_target_delta")
    score = score_closed_loop_return(
        delta_confirmed_by_budget=delta_confirmed,
        delta_aurc_confirmed=float(aurc - baseline_aurc),
        delta_qd_score=float(qd - baseline_qd),
        duplicate_coverage_delta=duplicate_delta,
        missed_target_delta=missed_delta,
        route_executed=route_executed,
        safety_fail=safety_fail,
        hidden_leakage=hidden_leakage,
        weights=weights,
        delta_aurc_confirmed_u220=float(aurc_u220 - baseline_aurc_u220),
    )
    return CandidateReturnLabel(
        candidate_action_id=candidate_action_id,
        heuristic_default_action_id=baseline_action_id,
        candidate_set_hash=candidate_set.candidate_set_hash,
        label_level=label_level,
        route_executed=route_executed,
        safety_fail=safety_fail,
        hidden_leakage=hidden_leakage,
        confirmed_by_budget=confirmed_by_budget,
        baseline_confirmed_by_budget=baseline_confirmed,
        delta_confirmed_by_budget=delta_confirmed,
        aurc_confirmed=aurc,
        baseline_aurc_confirmed=baseline_aurc,
        delta_aurc_confirmed=float(aurc - baseline_aurc),
        aurc_confirmed_u220=aurc_u220,
        baseline_aurc_confirmed_u220=baseline_aurc_u220,
        delta_aurc_confirmed_u220=float(aurc_u220 - baseline_aurc_u220),
        qd_score=qd,
        baseline_qd_score=baseline_qd,
        delta_qd_score=float(qd - baseline_qd),
        duplicate_coverage_delta=duplicate_delta,
        missed_target_delta=missed_delta,
        time_to_k_updates=dict(rollout_metrics.get("time_to_k_updates", {})),
        time_to_k_censored={
            str(key): value is None
            for key, value in dict(rollout_metrics.get("time_to_k_updates", {})).items()
        },
        score=score,
    )


def choose_topk_for_closed_loop_labeling(
    candidates: Sequence[CandidateAction],
    *,
    heuristic_default_action_id: str,
    k: int = 8,
    config: TopKSelectionConfig | None = None,
) -> list[CandidateAction]:
    """Pick a small but diverse set for expensive forced rollouts."""

    cfg = config or TopKSelectionConfig(k=k)
    k = int(cfg.k if config is not None else k)
    if k <= 0:
        raise ValueError("k must be positive")
    minimum_required_slots = (
        int(bool(cfg.include_heuristic_default))
        + max(0, int(cfg.min_opportunity_candidates))
        + max(0, int(cfg.min_hard_negative_candidates))
    )
    if k < minimum_required_slots:
        raise ValueError(
            f"k={k} cannot contain the required default/opportunity/hard-negative slate "
            f"({minimum_required_slots} actions)"
        )
    by_id = {candidate.action_id: candidate for candidate in candidates}
    selected: list[CandidateAction] = []
    if cfg.include_heuristic_default and heuristic_default_action_id in by_id:
        selected.append(by_id[heuristic_default_action_id])

    selected_ids = {item.action_id for item in selected}
    by_source: dict[str, list[CandidateAction]] = {}
    ranked = sorted(
        candidates,
        key=lambda item: _candidate_proxy_score(
            item,
            allow_teacher_score=bool(cfg.allow_teacher_score_sampling),
        ),
        reverse=True,
    )
    for candidate in ranked:
        sources = tuple(candidate.candidate_sources) or ("unknown",)
        for source in sources:
            by_source.setdefault(str(source), []).append(candidate)

    eligible_opportunity_candidates = [
        candidate
        for candidate in ranked
        if (
            is_opportunity_candidate(candidate)
            and candidate.action_id not in selected_ids
            # An explicit F9 annotation owns the forced-label role even when
            # the underlying public candidate also has opportunity sources.
            # Without this precedence, a detector-stratum candidate can fill
            # an opportunity slot and silently remove the required F9 control.
            and not is_hard_negative_candidate(candidate)
            and _opportunity_passes_public_contract(candidate, cfg)
        )
        ]
    route_dominance = pareto_dominance_map(eligible_opportunity_candidates)
    opportunity_candidates = sorted(
        eligible_opportunity_candidates,
        key=lambda candidate: _opportunity_public_priority(
            candidate,
            cfg,
            pareto_dominated=bool(route_dominance.get(candidate_identifier(candidate), [])),
        ),
        reverse=True,
    )
    selected_opportunities: list[CandidateAction] = []
    if cfg.require_opportunity_source_group_coverage:
        if not cfg.opportunity_source_groups:
            raise ValueError("required opportunity source groups are missing from the selection contract")
        for group in cfg.opportunity_source_groups:
            required_sources = {str(source) for source in group}
            candidate = next(
                (
                    item
                    for item in opportunity_candidates
                    if (
                        str(getattr(item, "primary_source", "")) in required_sources
                        if cfg.require_opportunity_primary_source_group_coverage
                        else required_sources.intersection(str(source) for source in item.candidate_sources)
                    )
                    and _opportunity_is_diverse(item, selected_opportunities, cfg)
                ),
                None,
            )
            if candidate is None:
                raise ValueError(
                    "required opportunity source group absent after public cost and diversity filters: "
                    + "+".join(sorted(required_sources))
                )
            selected.append(candidate)
            selected_opportunities.append(candidate)
            selected_ids.add(candidate.action_id)
            if len(selected) >= k:
                return selected[:k]
    for candidate in opportunity_candidates:
        if len(selected_opportunities) >= max(0, int(cfg.min_opportunity_candidates)):
            break
        if candidate.action_id in selected_ids:
            continue
        if not _opportunity_is_diverse(candidate, selected_opportunities, cfg):
            continue
        selected.append(candidate)
        selected_opportunities.append(candidate)
        selected_ids.add(candidate.action_id)
        if len(selected_opportunities) >= max(0, int(cfg.min_opportunity_candidates)):
            # Complete the required hard-negative role before filling any
            # remaining slots.  Returning here used to produce a three-action
            # slate (default + two opportunities) under the City/U500 K=4
            # contract, silently dropping its required F9 control.
            break
        if len(selected) >= k:
            return selected[:k]

    if len(selected_opportunities) < max(0, int(cfg.min_opportunity_candidates)):
        raise ValueError(
            "required opportunity candidates are absent after public-contract and diversity filters"
        )

    hard_negative_candidates = [
        candidate
        for candidate in ranked
        if (
            is_hard_negative_candidate(candidate)
            and candidate.action_id not in selected_ids
        )
    ]
    for candidate in hard_negative_candidates[: max(0, int(cfg.min_hard_negative_candidates))]:
        selected.append(candidate)
        selected_ids.add(candidate.action_id)
        if len(selected) >= k:
            return selected[:k]

    selected_hard_negative_count = sum(
        1 for item in selected if is_hard_negative_candidate(item)
    )
    if selected_hard_negative_count < max(0, int(cfg.min_hard_negative_candidates)):
        raise ValueError("required hard-negative candidates are absent after public-contract filters")

    opportunity_sources = sorted(source for source in by_source if source in OPPORTUNITY_SOURCE_NAMES)
    hard_negative_sources = sorted(source for source in by_source if source in HARD_NEGATIVE_SOURCE_NAMES)
    conservative_sources = sorted(
        source for source in by_source if source not in OPPORTUNITY_SOURCE_NAMES and source not in HARD_NEGATIVE_SOURCE_NAMES
    )
    for source in [*opportunity_sources, *hard_negative_sources, *conservative_sources]:
        kept_for_source = 0
        for candidate in by_source[source]:
            if candidate.action_id in selected_ids:
                continue
            selected.append(candidate)
            selected_ids.add(candidate.action_id)
            kept_for_source += 1
            if len(selected) >= k:
                return selected[:k]
            if kept_for_source >= int(cfg.min_per_source):
                break

    remaining_for_exploration = [candidate for candidate in candidates if candidate.action_id not in selected_ids]
    rng = random.Random(int(cfg.random_seed))
    rng.shuffle(remaining_for_exploration)
    for candidate in remaining_for_exploration[: max(0, int(cfg.exploration_count))]:
        if candidate.action_id not in selected_ids:
            selected.append(candidate)
            selected_ids.add(candidate.action_id)
        if len(selected) >= k:
            return selected[:k]

    for candidate in ranked:
        if candidate.action_id not in selected_ids:
            selected.append(candidate)
            selected_ids.add(candidate.action_id)
        if len(selected) >= k:
            break
    return selected[:k]


def _candidate_proxy_score(candidate: CandidateAction, *, allow_teacher_score: bool = False) -> float:
    if bool(allow_teacher_score) and candidate.teacher_score is not None:
        return float(candidate.teacher_score)
    return float(candidate.heuristic_score)


def _public_feature(candidate: CandidateAction, name: str) -> float:
    index = PUBLIC_C3_FEATURE_INDEX[name]
    if len(candidate.features) <= index:
        raise ValueError(f"candidate action is missing required public feature: {name}")
    value = float(candidate.features[index])
    if not math.isfinite(value):
        raise ValueError(f"candidate action has non-finite public feature: {name}")
    return value


def _opportunity_passes_public_contract(candidate: CandidateAction, config: TopKSelectionConfig) -> bool:
    sources = {str(source) for source in candidate.candidate_sources}
    if sources.intersection(str(source) for source in config.opportunity_excluded_sources):
        return False
    if float(candidate.heuristic_default_score_gap) < float(config.minimum_opportunity_heuristic_default_score_gap):
        return False
    requires_public_distance_features = (
        float(config.maximum_opportunity_candidate_start_distance_norm) < 1.0
        or float(config.maximum_opportunity_base_to_candidate_xy_norm) < 1.0
    )
    if "diffusion_route_proposal" in sources:
        route_contract = candidate.metadata.get("public_route_contract")
        if not isinstance(route_contract, Mapping):
            return False
        required_values = (
            "proposal_route_cells",
            "proposal_route_hash",
            "proposal_route_report_semantic",
            "source_sampled_route_cells",
            "counterfactual_default_action_id",
            "counterfactual_default_team_route_hash",
            "route_length_m",
            "expected_travel_updates",
            "projected_team_unique_coverage_u220",
            "projected_team_unique_coverage_u500",
            "public_route_regret",
        )
        if (
            route_contract.get("public_route_contract_schema") != PUBLIC_ROUTE_REGRET_SCHEMA
            or route_contract.get("public_only") is not True
            or route_contract.get("evaluator_hidden_state_used") is not False
            or route_contract.get("route_executable") is not True
            or route_contract.get("endpoint_only_route_semantics") is not False
            or route_contract.get("terminal_public_coverage_non_regression") is not True
            or str(route_contract.get("route_contract_owner_source") or "")
            != "diffusion_route_proposal"
            or route_contract.get("proposal_generator_semantics") != PROPOSAL_GENERATOR_SEMANTICS
            or route_contract.get("source_name_is_legacy_abi_alias") is not True
            or route_contract.get("ranking_policy") != ROUTE_RANKING_POLICY_V3
            or str(
                dict(route_contract.get("proposal_route_report_semantic") or {}).get("route_mode")
                or ""
            )
            != "diffusion_sampled_waypoints_stitched_on_public_graph"
            or any(key not in route_contract for key in required_values)
            or not list(route_contract.get("proposal_route_cells") or [])
            or not list(route_contract.get("source_sampled_route_cells") or [])
            or not str(route_contract.get("proposal_route_hash") or "")
            or not str(route_contract.get("counterfactual_default_action_id") or "")
            or not str(route_contract.get("counterfactual_default_team_route_hash") or "")
            or not dict(route_contract.get("proposal_route_report_semantic") or {})
        ):
            return False
        candidate_position = candidate.metadata.get("public_cell_list_position")
        if candidate_position is not None and int(list(route_contract["proposal_route_cells"])[-1]) != int(candidate_position):
            return False
        for key in (
            "route_length_m",
            "expected_travel_updates",
            "projected_team_unique_coverage_u220",
            "projected_team_unique_coverage_u500",
            "public_route_regret",
        ):
            value = route_contract.get(key)
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                return False
    if not requires_public_distance_features:
        return True
    start_distance = _public_feature(candidate, "candidate_start_distance_norm")
    base_to_candidate = _public_feature(candidate, "base_to_candidate_xy_norm")
    return (
        start_distance <= float(config.maximum_opportunity_candidate_start_distance_norm)
        and base_to_candidate <= float(config.maximum_opportunity_base_to_candidate_xy_norm)
    )


def _opportunity_public_priority(
    candidate: CandidateAction,
    config: TopKSelectionConfig,
    *,
    pareto_dominated: bool = False,
) -> tuple[float, ...]:
    """Rank only public geometry/cost features, never target outcomes."""

    score = float(candidate.heuristic_score)
    start_weight = float(config.opportunity_candidate_start_cost_weight)
    base_weight = float(config.opportunity_base_to_candidate_cost_weight)
    if start_weight:
        score -= start_weight * _public_feature(candidate, "candidate_start_distance_norm")
    if base_weight:
        score -= base_weight * _public_feature(candidate, "base_to_candidate_xy_norm")
    sources = {str(source) for source in candidate.candidate_sources}
    if "diffusion_route_proposal" not in sources:
        return (1.0, 1.0, 0.0, 0.0, float(score), 0.0, 0.0, float(candidate.heuristic_score))
    route_contract = candidate.metadata.get("public_route_contract")
    if not isinstance(route_contract, Mapping):
        return (0.0,) * 8
    return public_route_priority(candidate, pareto_dominated=pareto_dominated)


def is_opportunity_candidate(candidate: CandidateAction) -> bool:
    """Classify a public candidate for selection-role accounting.

    Legacy CandidateSets did not consistently materialize the boolean role
    flags even when a public source carried opportunity semantics.  The source
    family is part of the public CandidateSet hash, so this preserves immutable
    historical provenance while giving selection and auditing one definition.
    """

    if bool(getattr(candidate, "rl_opportunity_candidate", False)):
        return True
    return bool(set(str(source) for source in candidate.candidate_sources).intersection(OPPORTUNITY_SOURCE_NAMES))


def is_hard_negative_candidate(candidate: CandidateAction) -> bool:
    """Classify a public candidate for the F9 control role."""

    if bool(getattr(candidate, "hard_negative_candidate", False)):
        return True
    return bool(set(str(source) for source in candidate.candidate_sources).intersection(HARD_NEGATIVE_SOURCE_NAMES))


def _opportunity_is_diverse(
    candidate: CandidateAction,
    selected_opportunities: Sequence[CandidateAction],
    config: TopKSelectionConfig,
) -> bool:
    """Reject redundant public opportunity actions before expensive rollouts.

    This check consumes only public endpoint, source, and action metadata.  It
    deliberately does not estimate target density or inspect evaluator-hidden
    target coordinates.
    """

    if not selected_opportunities:
        return True
    candidate_sources = frozenset(str(source) for source in candidate.candidate_sources)
    for selected in selected_opportunities:
        if (
            config.require_distinct_opportunity_public_cells
            and int(candidate.public_cell_index) == int(selected.public_cell_index)
        ):
            return False
        if (
            config.require_distinct_opportunity_source_signatures
            and candidate_sources == frozenset(str(source) for source in selected.candidate_sources)
        ):
            return False
        minimum_distance = float(config.minimum_opportunity_endpoint_distance_m)
        if minimum_distance > 0.0:
            distance_sq = sum(
                (float(left) - float(right)) ** 2
                for left, right in zip(candidate.public_cell_xyz, selected.public_cell_xyz)
            )
            if math.sqrt(distance_sq) < minimum_distance:
                return False
    return True
