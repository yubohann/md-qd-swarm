#!/usr/bin/env python3
"""Audit the CPU-only V14 City/U500 public candidate contract.

This is a counterfactual selection audit over immutable R13 discovery
CandidateSets.  It verifies that the new contract changes only public
candidate selection semantics before any fresh-seed runtime intervention is
considered.  It never reads hidden target coordinates or starts Isaac.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(ROOT))

from method.t32_qd_rl.closed_loop_labels import (
    TopKSelectionConfig,
    choose_topk_for_closed_loop_labeling,
    is_hard_negative_candidate,
    is_opportunity_candidate,
)
from method.t32_qd_rl.contracts import CandidateAction, CandidateSet


R13_RUNS = (
    ROOT
    / "paper_notes"
    / "t32_city_only_c3_collection_dispatch_cityslate_20260714_r13_v2_u500"
    / "runs"
)
EXPECTED_DISCOVERIES = (
    R13_RUNS / "seed2026079723" / "g0t1" / "c3_candidate_discovery_result.json",
    R13_RUNS / "seed2026079723" / "g1t1" / "c3_candidate_discovery_result.json",
    R13_RUNS / "seed2026079724" / "g0t1" / "c3_candidate_discovery_result.json",
    R13_RUNS / "seed2026079724" / "g1t1" / "c3_candidate_discovery_result.json",
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_file() or resolved.drive.upper() == "F:":
        raise ValueError(f"missing or out-of-scope artifact: {resolved}")
    resolved.relative_to(ROOT.resolve())
    return {"path": str(resolved), "sha256": _sha(resolved), "size_bytes": resolved.stat().st_size}


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def candidate_sampling_policy() -> dict[str, Any]:
    """Frozen V14 public rules derived from C2d source-family evidence.

    The groups are source-family coverage requirements, not teacher labels or
    claims about a hidden target realization.  A fresh runtime intervention
    must bind this exact policy in its own dispatch.
    """

    return {
        "selection_policy": "city_u500_c2d_public_cost_diverse_v14",
        "k": 4,
        "include_heuristic_default": True,
        "minimum_runtime_opportunity_candidates": 2,
        "minimum_hard_negative_candidates": 1,
        "exploration_count": 0,
        "teacher_score_sampling_allowed": False,
        "require_distinct_opportunity_public_cells": True,
        "require_distinct_opportunity_source_signatures": True,
        "minimum_opportunity_endpoint_distance_m": 12.0,
        "require_role_exclusive_candidates": True,
        "opportunity_source_groups": [
            ["diffusion_route_proposal"],
            ["descriptor_cell_ranker_candidate"],
        ],
        "require_opportunity_source_group_coverage": True,
        "opportunity_excluded_sources": ["myopic_confusable_candidate"],
        "opportunity_candidate_start_cost_weight": 0.45,
        "opportunity_base_to_candidate_cost_weight": 0.75,
        "maximum_opportunity_candidate_start_distance_norm": 0.80,
        "maximum_opportunity_base_to_candidate_xy_norm": 0.50,
        "minimum_opportunity_heuristic_default_score_gap": 0.05,
    }


def _config(policy: dict[str, Any]) -> TopKSelectionConfig:
    return TopKSelectionConfig(
        k=int(policy["k"]),
        min_opportunity_candidates=int(policy["minimum_runtime_opportunity_candidates"]),
        min_hard_negative_candidates=int(policy["minimum_hard_negative_candidates"]),
        exploration_count=int(policy["exploration_count"]),
        include_heuristic_default=bool(policy["include_heuristic_default"]),
        allow_teacher_score_sampling=bool(policy["teacher_score_sampling_allowed"]),
        require_distinct_opportunity_public_cells=bool(policy["require_distinct_opportunity_public_cells"]),
        require_distinct_opportunity_source_signatures=bool(policy["require_distinct_opportunity_source_signatures"]),
        minimum_opportunity_endpoint_distance_m=float(policy["minimum_opportunity_endpoint_distance_m"]),
        require_role_exclusive_candidates=bool(policy["require_role_exclusive_candidates"]),
        opportunity_source_groups=tuple(tuple(group) for group in policy["opportunity_source_groups"]),
        require_opportunity_source_group_coverage=bool(policy["require_opportunity_source_group_coverage"]),
        opportunity_excluded_sources=tuple(policy["opportunity_excluded_sources"]),
        opportunity_candidate_start_cost_weight=float(policy["opportunity_candidate_start_cost_weight"]),
        opportunity_base_to_candidate_cost_weight=float(policy["opportunity_base_to_candidate_cost_weight"]),
        maximum_opportunity_candidate_start_distance_norm=float(policy["maximum_opportunity_candidate_start_distance_norm"]),
        maximum_opportunity_base_to_candidate_xy_norm=float(policy["maximum_opportunity_base_to_candidate_xy_norm"]),
        minimum_opportunity_heuristic_default_score_gap=float(policy["minimum_opportunity_heuristic_default_score_gap"]),
        random_seed=0,
    )


def _role(candidate: Any, default_id: str) -> str:
    if candidate.action_id == default_id:
        return "heuristic_default"
    if is_hard_negative_candidate(candidate):
        return "f9_hard_negative"
    if is_opportunity_candidate(candidate):
        return "runtime_opportunity"
    return "other"


def _cost(candidate: Any) -> dict[str, float]:
    if len(candidate.features) <= 104:
        raise ValueError("candidate feature ABI is shorter than the public 106-feature contract")
    start = float(candidate.features[86])
    base_to_candidate = float(candidate.features[88])
    gap = float(candidate.heuristic_default_score_gap)
    if not all(math.isfinite(value) for value in (start, base_to_candidate, gap)):
        raise ValueError("candidate public cost features are non-finite")
    return {
        "candidate_start_distance_norm": start,
        "base_to_candidate_xy_norm": base_to_candidate,
        "heuristic_default_score_gap": gap,
    }


def _f9_role_precedence_regression(config: TopKSelectionConfig) -> dict[str, Any]:
    """Verify an overlapping-source F9 cannot occupy an opportunity slot."""

    features = [0.0] * 106
    features[86] = 0.2
    features[88] = 0.2

    def action(
        action_id: str,
        cell: int,
        sources: tuple[str, ...],
        *,
        score: float,
        opportunity: bool = False,
        hard_negative: bool = False,
    ) -> CandidateAction:
        return CandidateAction(
            action_id=action_id,
            action_type="search",
            agent_id=0,
            public_cell_index=cell,
            public_cell_xyz=(float(cell * 20), 0.0, 9.0),
            altitude_m=9.0,
            candidate_sources=sources,
            heuristic_score=score,
            heuristic_default_score=score - 0.2,
            heuristic_default_score_gap=0.2,
            rl_opportunity_candidate=opportunity,
            hard_negative_candidate=hard_negative,
            features=tuple(features),
        )

    candidates = (
        action("default", 0, ("route_continuity",), score=0.9),
        action("diffusion", 1, ("diffusion_route_proposal",), score=0.8, opportunity=True),
        action("descriptor", 2, ("descriptor_cell_ranker_candidate",), score=0.7, opportunity=True),
        action(
            "f9_overlap",
            3,
            ("myopic_confusable_candidate", "descriptor_cell_ranker_candidate"),
            score=0.99,
            opportunity=True,
            hard_negative=True,
        ),
    )
    chosen = choose_topk_for_closed_loop_labeling(
        candidates,
        heuristic_default_action_id="default",
        config=config,
    )
    roles = [_role(candidate, "default") for candidate in chosen]
    return {
        "selected_action_ids": [candidate.action_id for candidate in chosen],
        "roles": roles,
        "overlap_candidate_is_both_source_classes": (
            is_hard_negative_candidate(candidates[-1])
            and is_opportunity_candidate(candidates[-1])
        ),
        "passed": [candidate.action_id for candidate in chosen]
        == ["default", "diffusion", "descriptor", "f9_overlap"]
        and roles == ["heuristic_default", "runtime_opportunity", "runtime_opportunity", "f9_hard_negative"],
    }


def audit() -> dict[str, Any]:
    policy = candidate_sampling_policy()
    config = _config(policy)
    role_precedence = _f9_role_precedence_regression(config)
    rows: list[dict[str, Any]] = []
    for path in EXPECTED_DISCOVERIES:
        discovery = _read(path)
        decision = dict(discovery.get("decision") or {})
        candidate_set = CandidateSet.from_decision_row(dict(decision.get("candidate_set") or {}))
        chosen = choose_topk_for_closed_loop_labeling(
            candidate_set.candidates,
            heuristic_default_action_id=candidate_set.heuristic_default_action_id,
            config=config,
        )
        roles = [_role(candidate, candidate_set.heuristic_default_action_id) for candidate in chosen]
        opportunities = [candidate for candidate, role in zip(chosen, roles) if role == "runtime_opportunity"]
        source_sets = [{str(source) for source in candidate.candidate_sources} for candidate in opportunities]
        opportunity_costs = [_cost(candidate) for candidate in opportunities]
        groups = [{str(source) for source in group} for group in policy["opportunity_source_groups"]]
        checks = {
            "four_actions": len(chosen) == 4,
            "exact_role_composition": roles.count("heuristic_default") == 1 and roles.count("runtime_opportunity") == 2 and roles.count("f9_hard_negative") == 1,
            "unique_opportunity_cells": len({candidate.public_cell_index for candidate in opportunities}) == 2,
            "distinct_opportunity_source_signatures": len({tuple(sorted(candidate.candidate_sources)) for candidate in opportunities}) == 2,
            "c2d_source_group_coverage": all(any(group.intersection(sources) for sources in source_sets) for group in groups),
            "f9_semantic_overlap_excluded": all("myopic_confusable_candidate" not in sources for sources in source_sets),
            "public_cost_limits": all(
                cost["candidate_start_distance_norm"] <= policy["maximum_opportunity_candidate_start_distance_norm"]
                and cost["base_to_candidate_xy_norm"] <= policy["maximum_opportunity_base_to_candidate_xy_norm"]
                and cost["heuristic_default_score_gap"] >= policy["minimum_opportunity_heuristic_default_score_gap"]
                for cost in opportunity_costs
            ),
            "no_teacher_score": all(candidate.teacher_score is None for candidate in chosen),
            "no_hidden_target_coordinates": bool(discovery.get("hidden_leakage")) is False,
        }
        rows.append(
            {
                "discovery": _binding(path),
                "seed": int(discovery.get("base_seed", -1)),
                "scenario_cell_id": str(discovery.get("scenario_cell_id") or ""),
                "source_candidate_set_hash": str(decision.get("candidate_set_hash") or ""),
                "selected_actions": [
                    {
                        "role": role,
                        "action_id": candidate.action_id,
                        "public_cell_index": candidate.public_cell_index,
                        "public_cell_xyz": list(candidate.public_cell_xyz),
                        "candidate_sources": list(candidate.candidate_sources),
                        "heuristic_score": candidate.heuristic_score,
                        "public_cost": _cost(candidate) if role == "runtime_opportunity" else None,
                    }
                    for candidate, role in zip(chosen, roles)
                ],
                "checks": checks,
            }
        )
    all_checks = (
        all(all(bool(value) for value in dict(row["checks"]).values()) for row in rows)
        and bool(role_precedence["passed"])
    )
    return {
        "schema": "md_qd_swarm_t32_city_u500_v14_candidate_contract_cpu_audit_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_bindings": {
            "entrypoint": _binding(Path(__file__)),
            "selection_core": _binding(ROOT / "method" / "t32_qd_rl" / "closed_loop_labels.py"),
            "candidate_contract": _binding(ROOT / "method" / "t32_qd_rl" / "contracts.py"),
        },
        "candidate_sampling": policy,
        "input_role": "immutable_r13_public_candidateset_cpu_counterfactual_only",
        "rows": rows,
        "checks": {
            "four_r13_discoveries_bound": len(rows) == 4,
            "all_public_contract_checks_pass": all_checks,
            "f9_role_precedence_under_source_overlap": bool(role_precedence["passed"]),
            "isaac_started": False,
            "long_rollout_started": False,
            "runtime_permission": False,
            "formal_collection_permission": False,
            "c3_training_permission": False,
            "validation64_permission": False,
            "blind128_permission": False,
        },
        "f9_role_precedence_regression": role_precedence,
        "gate_status": "pass_city_u500_v14_candidate_contract_cpu_only" if all_checks else "fail_city_u500_v14_candidate_contract_cpu_only",
        "claim_boundary": "This is a public-feature CPU counterfactual over immutable R13 CandidateSets. It is neither a replay nor evidence that the V14 selections improve realized return. A fresh-seed, independently authorized runtime intervention remains required.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    try:
        output.relative_to(ROOT.resolve())
        if output.drive.upper() == "F:":
            raise ValueError("F: is read-only and cannot receive output")
        payload = audit()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print(json.dumps({"output": str(output), "gate_status": payload["gate_status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
