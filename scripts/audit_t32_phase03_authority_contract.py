"""Audit T32 Phase03 rows for high-level selector authority contamination.

This is a read-only guardrail. It does not decide performance success. It only
classifies whether a row/directory still looks like the legacy heuristic-led
Phase03 contract or whether it records the candidate-action selector authority
fields required by the rewritten Plan03.  Passing this audit is not proof of
true RL; it only proves that the high-level decision path is auditable.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]

LEGACY_AUTHORITY_FLAGS = {
    "--enable-proposed-neutral-public-sweep-base": "neutral_public_sweep_base",
    "--enable-dynamic-public-route-reseed": "dynamic_public_route_reseed",
    "--enable-dynamic-route-frontier-debt": "dynamic_route_frontier_debt",
    "--enable-dynamic-route-semantic-volume-debt": "dynamic_route_semantic_volume_debt",
    "--enable-post-confirm-sentinel-reassignment": "post_confirm_sentinel",
    "--enable-descriptor-utility-route-bias": "descriptor_utility_route_bias",
    "--enable-descriptor-sector-route-balance": "descriptor_sector_route_balance",
    "--enable-t32-descriptor-cell-ranker-route-starts": "t32_descriptor_cell_ranker_route_starts",
    "--enable-t32-descriptor-override-ranker-route-starts": "t32_descriptor_override_ranker_route_starts",
    "--enable-actor-frontier-route-starts": "actor_frontier_route_starts",
    "--enable-route-level-teacher": "route_level_teacher_replay",
}

CANDIDATE_AUTHORITY_FIELDS = {
    "candidate_action_count",
    "candidate_action_sources",
    "candidate_set_hash",
    "actor_selected_action_id",
    "actor_selected_action_type",
    "actor_selected_agent_id",
    "actor_selected_public_cell_index",
    "actor_selected_altitude_m",
    "actor_action_hash",
    "actor_decision_active",
    "actor_decision_count",
    "heuristic_default_action_id",
    "actor_differs_from_heuristic_default_count",
    "heuristic_direct_override_count",
    "fallback_to_heuristic_count",
    "route_planner_name",
    "route_planner_version",
    "route_hash",
    "executed_route_hash",
    "dijkstra_path_hash",
    "trajectory_guard_intervention_count",
    "selected_route_goal_hash",
    "post_confirm_actor_decision_count",
    "retask_actor_decision_count",
    "confirm_actor_decision_count",
    "desc_prime_hash",
    "descriptor_pool_hash",
    "realized_descriptor",
}

NESTED_CANDIDATE_AUTHORITY_KEYS = (
    "candidate_authority_report",
    "candidate_action_authority_report",
    "phase03_candidate_authority",
)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _read_args(path: Path) -> list[str]:
    if not path.is_file():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]


def _arg_value(args: list[str], flag: str) -> str | None:
    try:
        index = args.index(flag)
    except ValueError:
        return None
    next_index = index + 1
    if next_index >= len(args) or args[next_index].startswith("--"):
        return ""
    return args[next_index]


def _candidate_field_names(merged: dict[str, Any]) -> set[str]:
    names = set(merged)
    for key in NESTED_CANDIDATE_AUTHORITY_KEYS:
        nested = merged.get(key)
        if isinstance(nested, dict):
            names.update(str(item) for item in nested)
    return names


def _candidate_value(merged: dict[str, Any], field: str, default: Any = None) -> Any:
    if field in merged:
        return merged.get(field)
    for key in NESTED_CANDIDATE_AUTHORITY_KEYS:
        nested = merged.get(key)
        if isinstance(nested, dict) and field in nested:
            return nested.get(field)
    return default


def _find_row_dirs(paths: list[Path]) -> list[Path]:
    row_dirs: set[Path] = set()
    for raw_path in paths:
        path = raw_path if raw_path.is_absolute() else ROOT / raw_path
        if path.is_file():
            if path.name in {"row_summary.json", "gate_decision.json", "live_runner_args.txt"}:
                row_dirs.add(path.parent)
            continue
        if not path.is_dir():
            continue
        is_row_like = (
            (path / "row_summary.json").is_file()
            or (path / "live_runner_args.txt").is_file()
            or (path.name.startswith("row_") and (path / "gate_decision.json").is_file())
        )
        if is_row_like:
            row_dirs.add(path)
            continue
        for child in path.rglob("row_*"):
            if child.is_dir() and (
                (child / "row_summary.json").is_file()
                or (child / "gate_decision.json").is_file()
                or (child / "live_runner_args.txt").is_file()
            ):
                row_dirs.add(child)
    return sorted(row_dirs)


def audit_row(row_dir: Path) -> dict[str, Any]:
    args = _read_args(row_dir / "live_runner_args.txt")
    summary = _read_json(row_dir / "row_summary.json")
    gate = _read_json(row_dir / "gate_decision.json")
    merged = {**gate, **summary}

    enabled_legacy = [
        name for flag, name in LEGACY_AUTHORITY_FLAGS.items() if flag in args or bool(merged.get(name + "_enabled"))
    ]
    candidate_field_names = _candidate_field_names(merged)
    candidate_fields_present = sorted(field for field in CANDIDATE_AUTHORITY_FIELDS if field in candidate_field_names)
    actor_decision_count = int(_candidate_value(merged, "actor_decision_count", 0) or 0)
    actor_gain = merged.get("effective_actor_command_residual_gain_m", merged.get("actor_command_residual_gain_m"))
    actor_gain_value = None
    try:
        actor_gain_value = float(actor_gain)
    except (TypeError, ValueError):
        arg_gain = _arg_value(args, "--actor-command-residual-gain-m")
        try:
            actor_gain_value = float(arg_gain) if arg_gain is not None else None
        except ValueError:
            actor_gain_value = None

    ranker_enabled = any(
        bool(merged.get(key))
        for key in (
            "t32_descriptor_cell_ranker_route_starts_enabled",
            "t32_descriptor_override_ranker_route_starts_enabled",
            "actor_frontier_route_starts_enabled",
        )
    ) or any(
        flag in args
        for flag in (
            "--enable-t32-descriptor-cell-ranker-route-starts",
            "--enable-t32-descriptor-override-ranker-route-starts",
            "--enable-actor-frontier-route-starts",
        )
    )

    has_candidate_contract = CANDIDATE_AUTHORITY_FIELDS.issubset(set(candidate_fields_present)) and actor_decision_count > 0
    issues: list[str] = []
    if enabled_legacy and not has_candidate_contract:
        issues.append("legacy_heuristic_authority_without_candidate_actor_contract")
    if actor_gain_value is not None and actor_gain_value > 0.0 and not has_candidate_contract:
        issues.append("residual_gain_without_high_level_actor_authority")
    if ranker_enabled and not has_candidate_contract:
        issues.append("ranker_direct_route_start_authority")
    method = str(merged.get("method") or _arg_value(args, "--live-method") or "")
    live_descriptor_mode = str(merged.get("live_descriptor_mode_effective") or merged.get("live_descriptor_mode_requested") or "")
    if method.startswith("proposed") and "no_desc" not in method and "shuffled" not in method:
        unique_count = merged.get("live_descriptor_pool_unique_count")
        try:
            unique_count_value = int(unique_count) if unique_count is not None else None
        except (TypeError, ValueError):
            unique_count_value = None
        if live_descriptor_mode in {"coverage", "fixed_coverage"} or unique_count_value == 1:
            issues.append("fixed_descriptor_proposed_row")
    heuristic_direct_override_count = int(_candidate_value(merged, "heuristic_direct_override_count", 0) or 0)
    if has_candidate_contract and enabled_legacy and heuristic_direct_override_count > 0:
        issues.append("heuristic_direct_override_present_in_candidate_contract")

    if has_candidate_contract:
        contract_class = "candidate_action_selector_authority_contract"
    elif enabled_legacy or ranker_enabled or (actor_gain_value is not None and actor_gain_value > 0.0):
        contract_class = "legacy_or_residual_diagnostic"
    else:
        contract_class = "unknown_or_actor_off"

    return {
        "row_dir": str(row_dir),
        "method": method,
        "seed": merged.get("seed") or _arg_value(args, "--smoke-seed"),
        "target_count": merged.get("hidden_target_count") or merged.get("public_manifest_target_count"),
        "targets_found": merged.get("targets_found"),
        "targets_confirmed": merged.get("targets_confirmed"),
        "actor_gain": actor_gain_value,
        "contract_class": contract_class,
        "enabled_legacy_authority_modules": enabled_legacy,
        "candidate_authority_fields_present": candidate_fields_present,
        "candidate_authority_fields_missing": sorted(CANDIDATE_AUTHORITY_FIELDS.difference(candidate_fields_present)),
        "live_descriptor_mode_effective": live_descriptor_mode or None,
        "live_descriptor_pool_unique_count": merged.get("live_descriptor_pool_unique_count"),
        "actor_decision_count": actor_decision_count,
        "heuristic_direct_override_count": heuristic_direct_override_count,
        "ranker_direct_authority_enabled": bool(ranker_enabled),
        "issues": issues,
        "claim_boundary": [
            "Authority contract is not a performance result.",
            "Selector authority is not true RL unless actor-critic or equivalent closed-loop RL evidence exists.",
            "dijkstra_path_hash is a legacy alias; route_planner_name/route_hash/executed_route_hash are the planner-agnostic evidence fields.",
        ],
    }


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", help="Row dirs, run dirs, or row files to audit.")
    parser.add_argument("--output", default="", help="Optional JSON output path.")
    parser.add_argument("--fail-on-legacy", action="store_true", help="Exit nonzero if legacy authority issues exist.")
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    row_dirs = _find_row_dirs([Path(value) for value in args.paths])
    rows = [audit_row(row_dir) for row_dir in row_dirs]
    issue_rows = [row for row in rows if row["issues"]]
    payload = {
        "schema": "md_qd_swarm_t32_phase03_authority_audit_v1",
        "row_count": len(rows),
        "issue_row_count": len(issue_rows),
        "gate_status": "fail_legacy_authority_issues" if issue_rows else "pass_no_authority_issues",
        "phase03_authority_audit_only": True,
        "proves_true_rl": False,
        "rows": rows,
    }
    text = json.dumps(payload, indent=2, sort_keys=True)
    if args.output:
        output_path = Path(args.output)
        if not output_path.is_absolute():
            output_path = ROOT / output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text + "\n", encoding="utf-8")
    print(text)
    if args.fail_on_legacy and issue_rows:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
