"""Audit Plan-02 train/validation/blind shard summaries.

This script is intentionally evaluator-side only.  It reads batch summaries
that were already produced by Plan-02 static audit runners and verifies that
the split is complete, disjoint, and gate-clean.  It does not merge hidden
target coordinates into any online policy artifact.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True, ensure_ascii=False)


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return ROOT / p


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path)


def _parse_seed_spec(spec: str) -> list[int]:
    seeds: list[int] = []
    for raw in str(spec).split(","):
        item = raw.strip()
        if not item:
            continue
        if "-" in item:
            left, right = item.split("-", 1)
            start = int(left.strip())
            end = int(right.strip())
            if end < start:
                raise ValueError(f"Invalid decreasing seed range: {item}")
            seeds.extend(range(start, end + 1))
        else:
            seeds.append(int(item))
    unique = sorted(dict.fromkeys(seeds))
    if not unique:
        raise ValueError("No seeds parsed")
    return unique


def _summary_checks(
    role: str,
    path: Path,
    payload: dict[str, Any],
    expected_seeds: list[int],
    *,
    expected_count: int,
    allow_selected_seeds: bool,
) -> tuple[dict[str, Any], list[str]]:
    failures: list[str] = []
    seeds = [int(seed) for seed in payload.get("seeds") or []]
    component_totals = payload.get("component_totals") or {}
    obstacle = payload.get("obstacle_summary") or {}
    visibility = payload.get("visibility_summary") or {}
    leakage = payload.get("leakage_summary") or {}
    diversity = payload.get("diversity_summary") or {}
    target_counts = payload.get("target_counts") or []

    def fail_if(condition: bool, name: str) -> None:
        if condition:
            failures.append(f"{role}: {name}")

    fail_if(payload.get("gate_status") != "pass", "batch gate_status is not pass")
    fail_if(payload.get("aggregate_gate_status") != "pass_selected_family_static_audits", "aggregate gate is not pass")
    if not allow_selected_seeds:
        fail_if(sorted(seeds) != expected_seeds, "seed list does not match expected split")
    fail_if(int(payload.get("seed_count") or -1) != int(expected_count), "seed_count mismatch")
    fail_if(len(seeds) != int(expected_count), "seed list count mismatch")
    fail_if([int(x) for x in target_counts] != [32], "target_counts is not [32]")
    fail_if(int(component_totals.get("f1_altitude_decoupled") or 0) <= 0, "F1 total missing")
    fail_if(int(component_totals.get("f3_far_sector_tail") or 0) <= 0, "F3 total missing")
    fail_if(int(component_totals.get("f6_decoy_coverage") or 0) <= 0, "F6 total missing")
    fail_if(int(obstacle.get("obstacle_overlap_failure_count") or 0) != 0, "obstacle overlap failure")
    fail_if(int(obstacle.get("visual_obstacle_overlap_failure_count") or 0) != 0, "visual obstacle overlap failure")
    fail_if(int(obstacle.get("ground_alignment_failure_count") or 0) != 0, "ground alignment failure")
    fail_if(int(obstacle.get("recommended_clearance_warning_count") or 0) != 0, "clearance warning")
    fail_if(int(visibility.get("public_frontier_contract_failure_count") or 0) != 0, "public frontier contract failure")
    fail_if(visibility.get("public_frontier_executor_contract_required") is not True, "public frontier contract not required")
    fail_if(int(leakage.get("hidden_target_coordinate_hit_count") or 0) != 0, "hidden target coordinate leakage")
    fail_if(int(leakage.get("forbidden_key_hit_count") or 0) != 0, "forbidden key leakage")
    fail_if(int(leakage.get("forbidden_policy_field_hit_count") or 0) != 0, "forbidden policy field leakage")
    fail_if(int(diversity.get("duplicate_target_set_hash_count") or 0) != 0, "duplicate target set hash")

    manifest_index = _resolve(str(payload.get("manifest_index") or ""))
    aggregate_gate = _resolve(str(payload.get("aggregate_gate") or ""))
    fail_if(not manifest_index.is_file(), "manifest_index missing")
    fail_if(not aggregate_gate.is_file(), "aggregate_gate missing")

    role_summary = {
        "role": role,
        "summary_path": _rel(path),
        "manifest_index": payload.get("manifest_index"),
        "aggregate_gate": payload.get("aggregate_gate"),
        "seed_count": payload.get("seed_count"),
        "seeds": seeds,
        "target_counts": target_counts,
        "component_totals": component_totals,
        "obstacle_summary": obstacle,
        "visibility_summary": visibility,
        "leakage_summary": leakage,
        "diversity_summary": diversity,
    }
    return role_summary, failures


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-summary", required=True)
    parser.add_argument("--validation-summary", required=True)
    parser.add_argument("--blind-summary", required=True)
    parser.add_argument("--train-seeds", default="2026071000-2026071063")
    parser.add_argument("--validation-seeds", default="2026072000-2026072015")
    parser.add_argument("--blind-seeds", default="2026073000-2026073031")
    parser.add_argument("--expected-train-count", type=int, default=64)
    parser.add_argument("--expected-validation-count", type=int, default=16)
    parser.add_argument("--expected-blind-count", type=int, default=32)
    parser.add_argument(
        "--allow-selected-seeds",
        action="store_true",
        help=(
            "Allow evaluator-side diverse subset selection to choose non-contiguous seeds. "
            "Counts and split disjointness are still enforced."
        ),
    )
    parser.add_argument("--output-dir", required=True)
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    specs = {
        "train": (_resolve(args.train_summary), _parse_seed_spec(args.train_seeds), int(args.expected_train_count)),
        "validation": (
            _resolve(args.validation_summary),
            _parse_seed_spec(args.validation_seeds),
            int(args.expected_validation_count),
        ),
        "blind": (_resolve(args.blind_summary), _parse_seed_spec(args.blind_seeds), int(args.expected_blind_count)),
    }

    summaries: list[dict[str, Any]] = []
    failures: list[str] = []
    all_seed_sets: dict[str, set[int]] = {}
    for role, (path, expected_seeds, expected_count) in specs.items():
        if not path.is_file():
            failures.append(f"{role}: missing summary {path}")
            all_seed_sets[role] = set(expected_seeds)
            continue
        payload = _read_json(path)
        role_summary, role_failures = _summary_checks(
            role,
            path,
            payload,
            expected_seeds,
            expected_count=expected_count,
            allow_selected_seeds=bool(args.allow_selected_seeds),
        )
        summaries.append(role_summary)
        failures.extend(role_failures)
        all_seed_sets[role] = set(role_summary["seeds"])

    roles = sorted(all_seed_sets)
    for i, left in enumerate(roles):
        for right in roles[i + 1 :]:
            overlap = sorted(all_seed_sets[left] & all_seed_sets[right])
            if overlap:
                failures.append(f"{left}/{right}: split seed overlap {overlap}")

    total_seed_count = sum(len(seed_set) for seed_set in all_seed_sets.values())
    expected_total_count = int(args.expected_train_count) + int(args.expected_validation_count) + int(args.expected_blind_count)
    checks = {
        "train_count_ok": len(all_seed_sets.get("train", set())) == int(args.expected_train_count),
        "validation_count_ok": len(all_seed_sets.get("validation", set())) == int(args.expected_validation_count),
        "blind_count_ok": len(all_seed_sets.get("blind", set())) == int(args.expected_blind_count),
        "total_count_ok": total_seed_count == expected_total_count,
        "expected_train_count": int(args.expected_train_count),
        "expected_validation_count": int(args.expected_validation_count),
        "expected_blind_count": int(args.expected_blind_count),
        "expected_total_count": expected_total_count,
        "allow_selected_seeds": bool(args.allow_selected_seeds),
        "splits_disjoint": not any("split seed overlap" in item for item in failures),
        "all_shard_gates_pass": not failures,
    }
    payload = {
        "schema": "md_qd_swarm_plan02_split_shard_gate_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gate_status": "pass_split_shard_static_audits" if not failures else "fail",
        "hard_failures": failures,
        "checks": checks,
        "role_summaries": summaries,
        "phase_lock_contract": {
            "static_split_gate_is_not_stage_unlock": True,
            "next_stage_runner_may_start": False,
            "reason": "Plan 02 split shards certify train/validation/blind static manifests only; later-stage runners remain locked until Plan 02 md is fully closed.",
        },
    }
    output_dir = _resolve(args.output_dir)
    _write_json(output_dir / "gate_decision.json", payload)
    print(json.dumps({"gate_status": payload["gate_status"], "hard_failure_count": len(failures)}, indent=2, ensure_ascii=False))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
