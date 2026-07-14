"""Exercise the City/U500 public opportunity-diversity policy without Isaac."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl.closed_loop_labels import (
    TopKSelectionConfig,
    choose_topk_for_closed_loop_labeling,
    is_hard_negative_candidate,
    is_opportunity_candidate,
)
from method.t32_qd_rl.contracts import CandidateSet
import t32_city_u500_r14_v14_transfer_dispatch as r14


SCHEMA = "md_qd_swarm_t32_city_u500_v14_candidate_policy_smoke_v2"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError("expected JSON object")
    return value


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise ValueError(f"refusing to overwrite immutable smoke artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispatch", required=True, type=Path)
    parser.add_argument("--discovery-result", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    source = args.discovery_result.resolve()
    dispatch_path = args.dispatch.resolve()
    payload = _read(source)
    dispatch = r14.validate(dispatch_path)
    policy = dict(dispatch.get("candidate_sampling") or {})
    if policy != r14._candidate_policy():
        raise ValueError("smoke requires the exact R14 V14 candidate policy")
    candidate_set = CandidateSet.from_decision_row(dict(dict(payload["decision"])["candidate_set"]))
    config = TopKSelectionConfig(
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
        opportunity_source_groups=tuple(tuple(str(source) for source in group) for group in policy["opportunity_source_groups"]),
        require_opportunity_source_group_coverage=bool(policy["require_opportunity_source_group_coverage"]),
        opportunity_excluded_sources=tuple(str(source) for source in policy["opportunity_excluded_sources"]),
        opportunity_candidate_start_cost_weight=float(policy["opportunity_candidate_start_cost_weight"]),
        opportunity_base_to_candidate_cost_weight=float(policy["opportunity_base_to_candidate_cost_weight"]),
        maximum_opportunity_candidate_start_distance_norm=float(policy["maximum_opportunity_candidate_start_distance_norm"]),
        maximum_opportunity_base_to_candidate_xy_norm=float(policy["maximum_opportunity_base_to_candidate_xy_norm"]),
        minimum_opportunity_heuristic_default_score_gap=float(policy["minimum_opportunity_heuristic_default_score_gap"]),
    )
    chosen = choose_topk_for_closed_loop_labeling(
        candidate_set.candidates,
        heuristic_default_action_id=candidate_set.heuristic_default_action_id,
        config=config,
    )
    opportunities = [
        action for action in chosen
        if (
            action.action_id != candidate_set.heuristic_default_action_id
            and is_opportunity_candidate(action)
            and not is_hard_negative_candidate(action)
        )
    ]
    cells = [int(action.public_cell_index) for action in opportunities]
    sources = [tuple(sorted(str(value) for value in action.candidate_sources)) for action in opportunities]
    distances = [
        sum((float(left.public_cell_xyz[axis]) - float(right.public_cell_xyz[axis])) ** 2 for axis in range(3)) ** 0.5
        for index, left in enumerate(opportunities)
        for right in opportunities[index + 1 :]
    ]
    checks = {
        "four_actions": len(chosen) == 4,
        "default_first": bool(chosen) and chosen[0].action_id == candidate_set.heuristic_default_action_id,
        "two_opportunities": len(opportunities) == 2,
        "distinct_public_cells": len(cells) == len(set(cells)),
        "distinct_source_signatures": len(sources) == len(set(sources)),
        "minimum_endpoint_distance": bool(distances) and min(distances) >= 12.0,
        "teacher_score_absent": all(action.teacher_score is None for action in chosen),
        "opportunity_roles_exclusive": all(not is_hard_negative_candidate(action) for action in opportunities),
        "f9_role_present": any(is_hard_negative_candidate(action) for action in chosen),
        "source_group_coverage": all(
            any({str(source) for source in group}.intersection({str(value) for value in action.candidate_sources}) for action in opportunities)
            for group in policy["opportunity_source_groups"]
        ),
        "excluded_source_absent_from_opportunity": all(
            not {str(source) for source in action.candidate_sources}.intersection(
                {str(source) for source in policy["opportunity_excluded_sources"]}
            )
            for action in opportunities
        ),
    }
    result = {
        "schema": SCHEMA,
        "dispatch": {"path": str(dispatch_path), "sha256": _sha(dispatch_path)},
        "source_discovery_result": {"path": str(source), "sha256": _sha(source)},
        "candidate_set_hash": candidate_set.candidate_set_hash,
        "policy": {
            **policy,
        },
        "selected_actions": [action.to_dict() for action in chosen],
        "selection_roles": [
            "heuristic_default" if action.action_id == candidate_set.heuristic_default_action_id
            else "f9_hard_negative" if is_hard_negative_candidate(action)
            else "runtime_opportunity" if is_opportunity_candidate(action)
            else "other"
            for action in chosen
        ],
        "checks": checks,
        "isaac_started": False,
        "long_rollout_started": False,
        "gate_status": "pass_city_u500_v14_candidate_policy_smoke" if all(checks.values()) else "fail_city_u500_v14_candidate_policy_smoke",
        "claim_boundary": "CPU-only public CandidateSet selection test. It proves neither target return nor C3 selector performance.",
    }
    _write_new(args.output.resolve(), result)
    print(json.dumps({"gate_status": result["gate_status"], "output": str(args.output.resolve())}, sort_keys=True))
    return 0 if all(checks.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
