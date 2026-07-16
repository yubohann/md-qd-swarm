"""Audit public stochastic-route headroom without opening evaluator state.

The input is one discovery semantic result containing a public CandidateSet.
The audit uses the same Pareto/lexicographic route ranking as CandidateSet
construction and forced-label selection.  It never reads a target manifest or
realized return event.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from method.t32_qd_rl.route_candidate_selection import (  # noqa: E402
    LEGACY_ROUTE_SOURCE,
    PROPOSAL_GENERATOR_SEMANTICS,
    candidate_identifier,
    pareto_dominance_map,
    rank_stochastic_route_candidates,
)
from run_t32_c3_candidate_discovery import _assert_no_hidden_keys  # noqa: E402


SCHEMA = "md_qd_swarm_t32_c3_public_candidate_headroom_screen_v4"
VISIBILITY_UTILITY_MODE = "public_range_vertical_fov_line_of_sight_v1"
LEGACY_UNLABELED_GENERATOR = "legacy_unlabeled_stochastic_route_generator"


class PublicHeadroomError(ValueError):
    """Raised when a candidate result cannot be evaluated public-only."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PublicHeadroomError(f"cannot read semantic result: {path}") from exc
    if not isinstance(value, dict):
        raise PublicHeadroomError("semantic result must be a JSON object")
    return value


def _number(value: Any, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PublicHeadroomError(f"public route field is not numeric: {name}")
    return float(value)


def _binding(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def analyze(*, semantic_result: Path) -> dict[str, Any]:
    semantic_result = semantic_result.resolve()
    payload = _read(semantic_result)
    decision = dict(payload.get("candidate_decision") or {})
    candidate_set = dict(decision.get("candidate_set") or {})
    actions = list(candidate_set.get("candidate_actions") or [])
    if not actions or not str(candidate_set.get("candidate_set_hash") or ""):
        raise PublicHeadroomError("semantic result has no complete CandidateSet")
    _assert_no_hidden_keys(candidate_set)

    stochastic_actions: list[dict[str, Any]] = []
    for raw in actions:
        if not isinstance(raw, dict):
            raise PublicHeadroomError("CandidateSet action must be an object")
        if LEGACY_ROUTE_SOURCE in {str(value) for value in raw.get("candidate_sources") or []}:
            stochastic_actions.append(raw)
    if not stochastic_actions:
        raise PublicHeadroomError("CandidateSet contains no stochastic route candidate")

    dominance = pareto_dominance_map(stochastic_actions)
    ranked_ids = [candidate_identifier(candidate) for candidate in rank_stochastic_route_candidates(stochastic_actions)]
    rank_by_id = {action_id: rank for rank, action_id in enumerate(ranked_ids)}
    rows: list[dict[str, Any]] = []
    for raw in stochastic_actions:
        metadata = dict(raw.get("metadata") or {})
        contract = dict(metadata.get("public_route_contract") or {})
        if not contract:
            raise PublicHeadroomError("stochastic route candidate lacks a public route contract")
        action_id = candidate_identifier(raw)
        hidden_used = contract.get("evaluator_hidden_state_used")
        executable = contract.get("route_executable") is True
        endpoint_only = contract.get("endpoint_only_route_semantics") is True
        projected_u220_delta = _number(
            contract.get("projected_team_unique_coverage_delta_u220"), name="projected_u220_delta"
        )
        projected_u500_delta = _number(
            contract.get("projected_team_unique_coverage_delta_u500"), name="projected_u500_delta"
        )
        unique_cells = _number(
            contract.get("candidate_unique_public_coverage_cells"), name="candidate_unique_cells"
        )
        gain_per_update = _number(
            contract.get("candidate_gain_per_expected_update"), name="gain_per_update"
        )
        regret = _number(contract.get("public_route_regret"), name="public_route_regret")
        incremental_u220 = _number(
            contract.get(
                "candidate_incremental_public_coverage_cells_u220",
                max(0.0, projected_u220_delta),
            ),
            name="candidate_incremental_public_coverage_cells_u220",
        )
        regret_components = dict(contract.get("public_route_regret_components") or {})
        expected_updates = _number(
            contract.get("expected_travel_updates", 1.0), name="expected_travel_updates"
        )
        extra_travel_updates = _number(
            regret_components.get("extra_travel_updates", 0.0), name="extra_travel_updates"
        )
        effective_cost_updates = _number(
            contract.get(
                "candidate_effective_opportunity_cost_updates",
                max(1.0, expected_updates + regret - max(0.0, extra_travel_updates)),
            ),
            name="candidate_effective_opportunity_cost_updates",
        )
        regret_adjusted_gain = _number(
            contract.get(
                "candidate_regret_adjusted_gain_per_update",
                max(0.0, incremental_u220) / max(1.0, effective_cost_updates),
            ),
            name="candidate_regret_adjusted_gain_per_update",
        )
        route_length = _number(contract.get("route_length_m"), name="route_length_m")
        utility_mode = str(contract.get("public_visibility_utility_mode") or "radius_only_legacy")
        generator_semantics = str(
            contract.get("proposal_generator_semantics") or LEGACY_UNLABELED_GENERATOR
        )
        dominated_by = list(dominance.get(action_id, []))
        base_eligible = bool(
            executable
            and not endpoint_only
            and hidden_used is False
            and contract.get("terminal_public_coverage_non_regression") is True
            and projected_u220_delta > 0.0
            and projected_u500_delta >= 0.0
            and unique_cells > 0.0
            and incremental_u220 > 0.0
            and regret_adjusted_gain > 0.0
        )
        row = {
            "action_id": str(raw.get("action_id") or action_id),
            "agent_id": int(raw.get("agent_id", -1)),
            "primary_source": str(raw.get("primary_source") or ""),
            "proposal_route_hash": str(contract.get("proposal_route_hash") or ""),
            "route_executable": executable,
            "endpoint_only_route_semantics": endpoint_only,
            "evaluator_hidden_state_used": hidden_used,
            "terminal_public_coverage_non_regression": contract.get("terminal_public_coverage_non_regression"),
            "projected_team_unique_coverage_delta_u220": projected_u220_delta,
            "projected_team_unique_coverage_delta_u500": projected_u500_delta,
            "candidate_unique_public_coverage_cells": unique_cells,
            "candidate_gain_per_expected_update": gain_per_update,
            "candidate_incremental_public_coverage_cells_u220": incremental_u220,
            "candidate_effective_opportunity_cost_updates": effective_cost_updates,
            "candidate_regret_adjusted_gain_per_update": regret_adjusted_gain,
            "public_route_regret": regret,
            "route_length_m": route_length,
            "public_visibility_utility_mode": utility_mode,
            "public_visibility_relation_hash": str(contract.get("public_visibility_relation_hash") or ""),
            "proposal_generator_semantics": generator_semantics,
            "proposal_generator_semantics_explicit": "proposal_generator_semantics" in contract,
            "source_name_is_legacy_abi_alias": contract.get("source_name_is_legacy_abi_alias"),
            "ranking_policy": str(contract.get("ranking_policy") or "legacy_unlabeled_ranking_policy"),
            "pareto_nondominated": not dominated_by,
            "pareto_dominated_by": dominated_by,
            "shared_ranking_index": int(rank_by_id[action_id]),
            "base_public_screen_eligible": base_eligible,
            "pareto_screen_candidate": bool(base_eligible and not dominated_by),
        }
        rows.append(row)

    eligible = sorted(
        (row for row in rows if row["base_public_screen_eligible"]),
        key=lambda row: (int(row["shared_ranking_index"]), str(row["action_id"])),
    )
    deployment_action_id = str(eligible[0]["action_id"]) if eligible else None
    for row in rows:
        row["deployment_positive"] = bool(str(row["action_id"]) == deployment_action_id)
        row["screen_positive"] = row["deployment_positive"]
    rows.sort(key=lambda row: (not bool(row["deployment_positive"]), int(row["shared_ranking_index"]), str(row["action_id"])))
    positive = [row for row in rows if row["deployment_positive"]]
    nondominated = [row for row in rows if row["pareto_nondominated"]]
    pareto_screen = [row for row in rows if row["pareto_screen_candidate"]]
    utility_mode_counts: dict[str, int] = {}
    generator_semantics_counts: dict[str, int] = {}
    ranking_policy_counts: dict[str, int] = {}
    for row in rows:
        for counts, key in (
            (utility_mode_counts, "public_visibility_utility_mode"),
            (generator_semantics_counts, "proposal_generator_semantics"),
            (ranking_policy_counts, "ranking_policy"),
        ):
            value = str(row[key])
            counts[value] = int(counts.get(value, 0)) + 1

    checks = {
        "candidate_set_is_public_only": True,
        "stochastic_route_candidates_present": bool(rows),
        "all_candidates_explicitly_report_hidden_state": all(
            row["evaluator_hidden_state_used"] is False for row in rows
        ),
        "pareto_nondominated_candidate_exists": bool(nondominated),
        "pareto_screen_candidate_exists": bool(pareto_screen),
        "screen_positive_candidate_exists": bool(positive),
        "single_deployment_positive": len(positive) == 1,
        "utility_mode_reported_for_every_candidate": all(
            bool(str(row["public_visibility_utility_mode"])) for row in rows
        ),
        "generator_semantics_reported_for_every_candidate": all(
            bool(str(row["proposal_generator_semantics"])) for row in rows
        ),
    }
    return {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "pass_c3_public_candidate_headroom_screen" if all(checks.values()) else "fail_c3_public_candidate_headroom_screen",
        "semantic_result": _binding(semantic_result),
        "candidate_set_hash": str(candidate_set["candidate_set_hash"]),
        "public_state_hash": str(candidate_set.get("public_state_hash") or ""),
        "checks": checks,
        "stochastic_route_candidate_count": len(rows),
        "diffusion_candidate_count": len(rows),
        "pareto_nondominated_action_count": len(nondominated),
        "pareto_dominated_action_count": len(rows) - len(nondominated),
        "pareto_screen_candidate_count": len(pareto_screen),
        "screen_positive_action_count": len(positive),
        "deployment_positive_action_id": deployment_action_id,
        "public_visibility_utility_mode_counts": utility_mode_counts,
        "proposal_generator_semantics_counts": generator_semantics_counts,
        "ranking_policy_counts": ranking_policy_counts,
        "current_generator_semantics": PROPOSAL_GENERATOR_SEMANTICS,
        "visibility_utility_is_current": bool(
            set(utility_mode_counts) == {VISIBILITY_UTILITY_MODE}
            and all(bool(row["public_visibility_relation_hash"]) for row in rows)
        ),
        "generator_semantics_are_current": bool(
            set(generator_semantics_counts) == {PROPOSAL_GENERATOR_SEMANTICS}
            and all(row["source_name_is_legacy_abi_alias"] is True for row in rows)
        ),
        "ranked_stochastic_route_actions": rows,
        "ranked_diffusion_actions": rows,
        "claim_boundary": (
            "CPU-only public CandidateSet route screen. It consumes no hidden target "
            "coordinates or realized return, starts no Isaac process, and is not a "
            "performance, paired-cohort, C3 training, RL, QD, validation, or full-City result."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--semantic-result", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = analyze(semantic_result=args.semantic_result)
        output = args.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            raise PublicHeadroomError(f"refusing to overwrite immutable output: {output}")
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except (PublicHeadroomError, OSError, TypeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps({
        "status": result["status"],
        "positive": result["screen_positive_action_count"],
        "pareto_nondominated": result["pareto_nondominated_action_count"],
    }, sort_keys=True))
    return 0 if result["status"].startswith("pass_") else 1


if __name__ == "__main__":
    raise SystemExit(main())
