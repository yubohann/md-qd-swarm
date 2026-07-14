"""Audit actual Candidate pool v2 decision rows.

This is a runtime-artifact audit, not a source-code audit.  It verifies that
the generated candidate_action_decisions.jsonl really contains the fixed
default / opportunity / hard-negative contract used by Phase03.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OPPORTUNITY_SOURCES = {
    "sector_altitude_debt",
    "far_tail_sparse",
    "post_confirm_debt",
    "descriptor_cell_ranker_candidate",
    "graph_attention_candidate",
    "diffusion_route_proposal",
}
HARD_NEGATIVE_SOURCES = {"myopic_confusable_candidate"}
CONSERVATIVE_DEFAULT_SOURCES = {
    "continue_current_route",
    "nearest_frontier",
    "frontier_utility",
    "spread_balance",
    "route_continuity",
}
DEFAULT_RL_HEADROOM_GAP = 0.15


def _read_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_no}")
            rows.append(row)
    return rows


def _candidate_sources(candidate: dict[str, Any]) -> set[str]:
    return {str(value) for value in list(candidate.get("candidate_sources") or [])}


def _is_opportunity(candidate: dict[str, Any]) -> bool:
    if bool(candidate.get("rl_opportunity_candidate", False)):
        return True
    return bool(_candidate_sources(candidate).intersection(OPPORTUNITY_SOURCES))


def _is_hard_negative(candidate: dict[str, Any]) -> bool:
    if bool(candidate.get("hard_negative_candidate", False)):
        return True
    return bool(_candidate_sources(candidate).intersection(HARD_NEGATIVE_SOURCES))


def _is_rl_headroom_candidate(candidate: dict[str, Any], *, min_gap: float) -> bool:
    gap = float(candidate.get("heuristic_default_score_gap", 0.0) or 0.0)
    return bool(_is_opportunity(candidate) and gap >= float(min_gap))


def _is_semantic_hard_negative(candidate: dict[str, Any], *, min_gap: float) -> bool:
    gap = float(candidate.get("heuristic_default_score_gap", 0.0) or 0.0)
    return bool(_is_hard_negative(candidate) and gap >= float(min_gap))


def _has_conservative_source(candidate: dict[str, Any]) -> bool:
    if "candidate_has_conservative_source" in candidate:
        return bool(candidate.get("candidate_has_conservative_source", False))
    return bool(_candidate_sources(candidate).intersection(CONSERVATIVE_DEFAULT_SOURCES))


def audit_rows(
    rows: list[dict[str, Any]],
    *,
    expected_feature_dim: int,
    min_candidate_sources: int,
    min_opportunity_per_decision: int,
    min_hard_negative_per_decision: int,
    min_rl_headroom_per_decision: int,
    min_semantic_hard_negative_per_decision: int,
    rl_headroom_gap: float,
    min_heuristic_default_conservative_rate: float,
    min_default_hard_negative_rate: float,
    max_default_hard_negative_rate: float,
    semantic_max_default_hard_negative_rate: float,
) -> dict[str, Any]:
    if not rows:
        raise ValueError("No decision rows found")

    decision_count = len(rows)
    feature_dims: set[int] = set()
    policies: set[str] = set()
    source_counts: dict[str, int] = {}
    opportunity_counts: list[int] = []
    hard_negative_counts: list[int] = []
    rl_headroom_counts: list[int] = []
    semantic_hard_negative_counts: list[int] = []
    semantic_mixed_counts: list[int] = []
    max_hard_negative_pressures: list[float] = []
    default_opportunity_count = 0
    default_hard_negative_count = 0
    default_conservative_count = 0
    missing_default_count = 0
    bad_feature_length_count = 0
    hidden_leak_count = 0

    for row in rows:
        feature_dim = int(row.get("candidate_feature_dim", 0) or 0)
        feature_dims.add(feature_dim)
        candidates = list(row.get("candidate_actions") or [])
        if bool(row.get("policy_may_load_this_sample", False)) or bool(row.get("planner_may_load_this_sample", False)):
            hidden_leak_count += 1
        if not bool(row.get("hidden_target_coordinates_redacted", False)):
            hidden_leak_count += 1
        heuristic_index = int(row.get("heuristic_default_action_index", -1))
        if not (0 <= heuristic_index < len(candidates)):
            missing_default_count += 1
            continue
        opportunity_count = 0
        hard_negative_count = 0
        rl_headroom_count = 0
        semantic_hard_negative_count = 0
        semantic_mixed_count = 0
        max_hard_negative_pressure = 0.0
        for candidate in candidates:
            if len(list(candidate.get("candidate_feature") or [])) != feature_dim:
                bad_feature_length_count += 1
            policies.add(str(candidate.get("heuristic_default_policy", row.get("heuristic_default_policy", ""))))
            for source in _candidate_sources(candidate):
                source_counts[source] = int(source_counts.get(source, 0)) + 1
            opportunity_count += int(_is_opportunity(candidate))
            hard_negative_count += int(_is_hard_negative(candidate))
            rl_headroom_count += int(_is_rl_headroom_candidate(candidate, min_gap=float(rl_headroom_gap)))
            semantic_hard_negative_count += int(
                _is_semantic_hard_negative(candidate, min_gap=float(rl_headroom_gap))
            )
            semantic_mixed_count += int(
                bool(candidate.get("candidate_mixed_opportunity_conservative", False))
                and float(candidate.get("heuristic_default_score_gap", 0.0) or 0.0) >= float(rl_headroom_gap)
            )
            if _is_hard_negative(candidate):
                max_hard_negative_pressure = max(
                    float(max_hard_negative_pressure),
                    float(candidate.get("hard_negative_pressure", 0.0) or 0.0),
                )
        opportunity_counts.append(opportunity_count)
        hard_negative_counts.append(hard_negative_count)
        rl_headroom_counts.append(rl_headroom_count)
        semantic_hard_negative_counts.append(semantic_hard_negative_count)
        semantic_mixed_counts.append(semantic_mixed_count)
        max_hard_negative_pressures.append(max_hard_negative_pressure)
        default = candidates[heuristic_index]
        default_opportunity_count += int(_is_opportunity(default))
        default_hard_negative_count += int(_is_hard_negative(default))
        default_conservative_count += int(_has_conservative_source(default))

    default_hard_negative_rate = float(default_hard_negative_count / max(1, decision_count))
    default_conservative_rate = float(default_conservative_count / max(1, decision_count))
    source_present_count = len([key for key, value in source_counts.items() if int(value) > 0])
    checks = {
        "feature_dim_matches_expected": feature_dims == {int(expected_feature_dim)},
        "candidate_sources_ge_min": source_present_count >= int(min_candidate_sources),
        "fixed_strong_default_present": "fixed_strong_default" in policies,
        "all_rows_have_default": missing_default_count == 0,
        "candidate_feature_lengths_match_dim": bad_feature_length_count == 0,
        "hidden_target_redaction_ok": hidden_leak_count == 0,
        "opportunity_candidates_per_decision_ge_min": min(opportunity_counts or [0]) >= int(min_opportunity_per_decision),
        "hard_negative_candidates_per_decision_ge_min": min(hard_negative_counts or [0]) >= int(min_hard_negative_per_decision),
        "rl_headroom_candidates_per_decision_ge_min": min(rl_headroom_counts or [0]) >= int(
            min_rl_headroom_per_decision
        ),
        "semantic_hard_negative_candidates_per_decision_ge_min": min(
            semantic_hard_negative_counts or [0]
        ) >= int(min_semantic_hard_negative_per_decision),
        "heuristic_default_conservative_rate_ge_min": (
            default_conservative_rate >= float(min_heuristic_default_conservative_rate)
        ),
        "default_hard_negative_rate_ge_min": default_hard_negative_rate >= float(min_default_hard_negative_rate),
        "default_hard_negative_rate_le_max": default_hard_negative_rate <= float(max_default_hard_negative_rate),
        "default_hard_negative_rate_semantic_le_max": (
            default_hard_negative_rate <= float(semantic_max_default_hard_negative_rate)
        ),
    }
    return {
        "schema": "md_qd_swarm_t32_candidate_pool_v2_decision_audit_v1",
        "decision_count": int(decision_count),
        "feature_dims": sorted(int(value) for value in feature_dims),
        "heuristic_default_policies": sorted(value for value in policies if value),
        "candidate_source_counts": dict(sorted(source_counts.items())),
        "candidate_source_present_count": int(source_present_count),
        "opportunity_candidate_count_min": int(min(opportunity_counts) if opportunity_counts else 0),
        "opportunity_candidate_count_max": int(max(opportunity_counts) if opportunity_counts else 0),
        "hard_negative_candidate_count_min": int(min(hard_negative_counts) if hard_negative_counts else 0),
        "hard_negative_candidate_count_max": int(max(hard_negative_counts) if hard_negative_counts else 0),
        "rl_headroom_gap_threshold": float(rl_headroom_gap),
        "rl_headroom_candidate_count_min": int(min(rl_headroom_counts) if rl_headroom_counts else 0),
        "rl_headroom_candidate_count_max": int(max(rl_headroom_counts) if rl_headroom_counts else 0),
        "semantic_hard_negative_candidate_count_min": int(
            min(semantic_hard_negative_counts) if semantic_hard_negative_counts else 0
        ),
        "semantic_hard_negative_candidate_count_max": int(
            max(semantic_hard_negative_counts) if semantic_hard_negative_counts else 0
        ),
        "semantic_mixed_opportunity_candidate_count_min": int(
            min(semantic_mixed_counts) if semantic_mixed_counts else 0
        ),
        "semantic_mixed_opportunity_candidate_count_max": int(
            max(semantic_mixed_counts) if semantic_mixed_counts else 0
        ),
        "max_hard_negative_pressure_min": float(
            min(max_hard_negative_pressures) if max_hard_negative_pressures else 0.0
        ),
        "max_hard_negative_pressure_max": float(
            max(max_hard_negative_pressures) if max_hard_negative_pressures else 0.0
        ),
        "heuristic_default_opportunity_count": int(default_opportunity_count),
        "heuristic_default_opportunity_rate": float(default_opportunity_count / max(1, decision_count)),
        "heuristic_default_hard_negative_count": int(default_hard_negative_count),
        "heuristic_default_hard_negative_rate": default_hard_negative_rate,
        "heuristic_default_conservative_count": int(default_conservative_count),
        "heuristic_default_conservative_rate": default_conservative_rate,
        "bad_feature_length_count": int(bad_feature_length_count),
        "missing_default_count": int(missing_default_count),
        "hidden_leak_count": int(hidden_leak_count),
        "checks": checks,
        "passed": bool(all(checks.values())),
        "claim_boundary": [
            "This audit proves only the generated candidate-pool contract.",
            "It does not prove RL performance, QD closure, or closed-loop rescue improvement.",
            "Hard negatives are public-state myopic-confusable candidates; they are not hidden-target traps.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--decisions-jsonl", required=True)
    parser.add_argument("--output", default="")
    parser.add_argument("--expected-feature-dim", type=int, default=106)
    parser.add_argument("--min-candidate-sources", type=int, default=7)
    parser.add_argument("--min-opportunity-per-decision", type=int, default=1)
    parser.add_argument("--min-hard-negative-per-decision", type=int, default=1)
    parser.add_argument("--min-rl-headroom-per-decision", type=int, default=0)
    parser.add_argument("--min-semantic-hard-negative-per-decision", type=int, default=0)
    parser.add_argument("--rl-headroom-gap", type=float, default=DEFAULT_RL_HEADROOM_GAP)
    parser.add_argument("--min-heuristic-default-conservative-rate", type=float, default=0.0)
    parser.add_argument("--min-default-hard-negative-rate", type=float, default=0.0)
    parser.add_argument("--max-default-hard-negative-rate", type=float, default=0.75)
    parser.add_argument("--semantic-max-default-hard-negative-rate", type=float, default=0.35)
    args = parser.parse_args()

    path = Path(args.decisions_jsonl)
    if not path.is_absolute():
        path = ROOT / path
    report = audit_rows(
        _read_rows(path),
        expected_feature_dim=int(args.expected_feature_dim),
        min_candidate_sources=int(args.min_candidate_sources),
        min_opportunity_per_decision=int(args.min_opportunity_per_decision),
        min_hard_negative_per_decision=int(args.min_hard_negative_per_decision),
        min_rl_headroom_per_decision=int(args.min_rl_headroom_per_decision),
        min_semantic_hard_negative_per_decision=int(args.min_semantic_hard_negative_per_decision),
        rl_headroom_gap=float(args.rl_headroom_gap),
        min_heuristic_default_conservative_rate=float(args.min_heuristic_default_conservative_rate),
        min_default_hard_negative_rate=float(args.min_default_hard_negative_rate),
        max_default_hard_negative_rate=float(args.max_default_hard_negative_rate),
        semantic_max_default_hard_negative_rate=float(args.semantic_max_default_hard_negative_rate),
    )
    if str(args.output).strip():
        output = Path(args.output)
        if not output.is_absolute():
            output = ROOT / output
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if bool(report["passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
