"""Shared public-only ranking for stochastic route candidates.

The historical ``diffusion_route_proposal`` source name is retained as an ABI
alias.  Its current implementation is a deterministic four-step stochastic
sampler, not a learned diffusion model.  CandidateSet construction, forced
label selection, and CPU audits all call this module so route ranking cannot
silently drift between stages.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any


LEGACY_ROUTE_SOURCE = "diffusion_route_proposal"
PROPOSAL_GENERATOR_SEMANTICS = "stochastic_four_step_route_prefix_sampler_v2"
ROUTE_RANKING_POLICY_V3 = (
    "executable_then_u500_public_non_regression_then_pareto_nondominated_"
    "then_regret_adjusted_incremental_gain_per_update_then_min_public_route_regret_"
    "then_u220_incremental_team_unique_coverage_then_raw_gain_per_update_"
    "then_min_route_length_then_heuristic_v3"
)


def _value(candidate: Any, name: str, default: Any = None) -> Any:
    if isinstance(candidate, Mapping):
        return candidate.get(name, default)
    return getattr(candidate, name, default)


def candidate_identifier(candidate: Any) -> str:
    """Return a deterministic identifier before or after action-id creation."""

    action_id = str(_value(candidate, "action_id", "") or "")
    if action_id:
        return action_id
    sources = sorted(str(value) for value in (_value(candidate, "candidate_sources", ()) or ()))
    position = _value(candidate, "public_cell_list_position", None)
    if position is None:
        metadata = _value(candidate, "metadata", {}) or {}
        if isinstance(metadata, Mapping):
            position = metadata.get("public_cell_list_position", _value(candidate, "public_cell_index", -1))
    return (
        f"agent={int(_value(candidate, 'agent_id', -1))}|"
        f"position={int(position if position is not None else -1)}|"
        f"sources={'+'.join(sources)}"
    )


def public_route_contract(candidate: Any) -> Mapping[str, Any]:
    metadata = _value(candidate, "metadata", {}) or {}
    if not isinstance(metadata, Mapping):
        return {}
    contract = metadata.get("public_route_contract") or {}
    return contract if isinstance(contract, Mapping) else {}


def is_stochastic_route_candidate(candidate: Any) -> bool:
    sources = {str(value) for value in (_value(candidate, "candidate_sources", ()) or ())}
    contract = public_route_contract(candidate)
    return bool(
        LEGACY_ROUTE_SOURCE in sources
        or str(contract.get("route_contract_owner_source") or "") == LEGACY_ROUTE_SOURCE
    )


def annotate_stochastic_route_contract(contract: Mapping[str, Any]) -> dict[str, Any]:
    """Bind honest generator semantics and the shared ranking policy."""

    result = dict(contract)
    result["proposal_generator_semantics"] = PROPOSAL_GENERATOR_SEMANTICS
    result["source_name_is_legacy_abi_alias"] = True
    result["ranking_policy"] = ROUTE_RANKING_POLICY_V3
    return result


def _number(value: Any, default: float) -> float:
    if isinstance(value, bool):
        return float(default)
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return float(default)
    return parsed if math.isfinite(parsed) else float(default)


def _incremental_coverage(contract: Mapping[str, Any]) -> float:
    explicit = _number(
        contract.get("candidate_incremental_public_coverage_cells_u220"),
        float("nan"),
    )
    if math.isfinite(explicit):
        return max(0.0, explicit)
    return max(
        0.0,
        _number(contract.get("projected_team_unique_coverage_delta_u220"), 0.0),
    )


def _effective_opportunity_cost_updates(contract: Mapping[str, Any]) -> float:
    explicit = _number(
        contract.get("candidate_effective_opportunity_cost_updates"),
        float("nan"),
    )
    if math.isfinite(explicit) and explicit > 0.0:
        return explicit
    travel = max(1.0, _number(contract.get("expected_travel_updates"), 1.0))
    regret = max(0.0, _number(contract.get("public_route_regret"), 0.0))
    components = contract.get("public_route_regret_components") or {}
    extra_travel = 0.0
    if isinstance(components, Mapping):
        extra_travel = max(0.0, _number(components.get("extra_travel_updates"), 0.0))
    return max(1.0, travel + regret - extra_travel)


def _regret_adjusted_efficiency(contract: Mapping[str, Any]) -> float:
    explicit = _number(
        contract.get("candidate_regret_adjusted_gain_per_update"),
        float("nan"),
    )
    if math.isfinite(explicit):
        return max(0.0, explicit)
    return _incremental_coverage(contract) / _effective_opportunity_cost_updates(contract)


def _objectives(candidate: Any) -> tuple[bool, bool, float, float, float, float, float, float]:
    contract = public_route_contract(candidate)
    return (
        contract.get("route_executable") is True,
        contract.get("terminal_public_coverage_non_regression") is True,
        _regret_adjusted_efficiency(contract),
        _number(contract.get("public_route_regret"), float("inf")),
        _incremental_coverage(contract),
        _number(contract.get("candidate_gain_per_expected_update"), float("-inf")),
        _number(contract.get("route_length_m"), float("inf")),
        _number(_value(candidate, "heuristic_score", 0.0), float("-inf")),
    )


def route_candidate_dominates(left: Any, right: Any) -> bool:
    """Return Pareto dominance within the same execution/non-regression tier."""

    left_values = _objectives(left)
    right_values = _objectives(right)
    if left_values[:2] != right_values[:2]:
        return False
    left_efficiency, left_regret, left_coverage = left_values[2:5]
    right_efficiency, right_regret, right_coverage = right_values[2:5]
    no_worse = (
        left_efficiency >= right_efficiency
        and left_regret <= right_regret
        and left_coverage >= right_coverage
    )
    strictly_better = (
        left_efficiency > right_efficiency
        or left_regret < right_regret
        or left_coverage > right_coverage
    )
    return bool(no_worse and strictly_better)


def pareto_dominance_map(candidates: Sequence[Any]) -> dict[str, list[str]]:
    """Map each stochastic route candidate to candidates that dominate it."""

    route_candidates = [candidate for candidate in candidates if is_stochastic_route_candidate(candidate)]
    result = {candidate_identifier(candidate): [] for candidate in route_candidates}
    for candidate in route_candidates:
        candidate_id = candidate_identifier(candidate)
        result[candidate_id] = sorted(
            candidate_identifier(other)
            for other in route_candidates
            if other is not candidate and route_candidate_dominates(other, candidate)
        )
    return result


def public_route_priority(candidate: Any, *, pareto_dominated: bool = False) -> tuple[float, ...]:
    """Lexicographic public priority used with ``reverse=True``."""

    (
        executable,
        terminal_non_regression,
        adjusted_efficiency,
        regret,
        incremental_coverage,
        raw_gain,
        route_length,
        heuristic,
    ) = _objectives(candidate)
    return (
        float(executable),
        float(terminal_non_regression),
        float(not pareto_dominated),
        float(adjusted_efficiency),
        -float(regret),
        float(incremental_coverage),
        float(raw_gain),
        -float(route_length),
        float(heuristic),
    )


def rank_stochastic_route_candidates(candidates: Sequence[Any]) -> list[Any]:
    """Rank route candidates without fitted weights or realized outcomes."""

    dominance = pareto_dominance_map(candidates)
    identifier_ordered = sorted(candidates, key=candidate_identifier)
    return sorted(
        identifier_ordered,
        key=lambda candidate: public_route_priority(
            candidate,
            pareto_dominated=bool(dominance.get(candidate_identifier(candidate), [])),
        ),
        reverse=True,
    )
