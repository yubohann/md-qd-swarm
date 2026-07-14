"""Read-only E10 route/confirmation-chain diagnostics.

This script inspects existing row artifacts. It never launches Isaac rows and
does not feed hidden target coordinates back into any planner.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIT_REPORT = (
    ROOT
    / "paper_notes"
    / "s4_s5_e10_target_visibility_reachability_public_frontier_contract_20260704"
    / "target_visibility_reachability_report.json"
)


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return data


def _maybe_json(path: Path) -> dict[str, Any]:
    return _load_json(path) if path.exists() else {}


def _int_list(value: Any) -> list[int]:
    if not isinstance(value, list):
        return []
    result: list[int] = []
    for item in value:
        try:
            result.append(int(item))
        except (TypeError, ValueError):
            continue
    return result


def _infer_seed(row_dir: Path, gate: dict[str, Any], summary: dict[str, Any]) -> int | None:
    for source in (summary, gate):
        for key in ("seed", "smoke_seed"):
            try:
                value = int(source.get(key))
            except (TypeError, ValueError):
                continue
            if value:
                return value
    match = re.search(r"_seed_(\d+)", row_dir.name)
    return int(match.group(1)) if match else None


def _infer_target_count(gate: dict[str, Any], summary: dict[str, Any]) -> int | None:
    for source in (summary, gate):
        for key in ("target_count", "hidden_target_count"):
            try:
                value = int(source.get(key))
            except (TypeError, ValueError):
                continue
            if value:
                return value
    discovered = set(_int_list(gate.get("discovered_target_indices")))
    undiscovered = set(_int_list(gate.get("undiscovered_target_indices")))
    if discovered or undiscovered:
        return max(discovered | undiscovered) + 1
    return None


def _audit_index(audit_report: dict[str, Any]) -> dict[str, dict[int, dict[str, Any]]]:
    layouts: dict[str, dict[int, dict[str, Any]]] = {}
    for layout in audit_report.get("layouts", []):
        if not isinstance(layout, dict):
            continue
        layout_id = str(layout.get("layout_id") or "")
        if not layout_id:
            continue
        targets: dict[int, dict[str, Any]] = {}
        for report in layout.get("target_reports", []):
            if not isinstance(report, dict):
                continue
            try:
                target_index = int(report.get("target_index"))
            except (TypeError, ValueError):
                continue
            targets[target_index] = report
        layouts[layout_id] = targets
    return layouts


def _target_timelines(events: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    timelines: dict[int, dict[str, Any]] = {}
    for event in events:
        try:
            target_index = int(event.get("target_index"))
        except (TypeError, ValueError):
            continue
        slot = timelines.setdefault(target_index, {})
        event_name = str(event.get("event") or "")
        record = {
            "policy_update_index": event.get("policy_update_index"),
            "time_s": event.get("time_s"),
            "agent_id": event.get("agent_id"),
        }
        if event_name == "team_broadcast_target_found":
            slot["found"] = record
        elif event_name == "target_confirmed_release_agents":
            slot["confirmed"] = record
        elif event_name == "target_detected_assign_confirmers":
            slot["assigned_confirmers"] = record
    return timelines


def _event_counts(events: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(str(event.get("event")) for event in events)
    return {key: int(value) for key, value in sorted(counts.items())}


def _semantic_reseed_summary(events: list[dict[str, Any]]) -> dict[str, Any]:
    reseeds = [
        event
        for event in events
        if str(event.get("event")) == "dynamic_public_route_reseed"
    ]
    semantic = [
        event
        for event in reseeds
        if bool(event.get("semantic_east_high_tail_queue_applied"))
        or int(event.get("semantic_east_high_local_cluster_appended_count", 0) or 0) > 0
        or int(event.get("semantic_east_high_local_cluster_fanout_count", 0) or 0) > 0
        or bool(event.get("semantic_east_high_suppressed_source_prefix_applied"))
    ]
    return {
        "dynamic_reseed_count": int(len(reseeds)),
        "semantic_reseed_count": int(len(semantic)),
        "semantic_reseeds": [
            {
                "policy_update_index": event.get("policy_update_index"),
                "time_s": event.get("time_s"),
                "agent_id": event.get("agent_id"),
                "tail_queue_applied": bool(event.get("semantic_east_high_tail_queue_applied")),
                "tail_queue_route_cell_indices": event.get(
                    "semantic_east_high_tail_queue_route_cell_indices",
                    [],
                ),
                "local_cluster_appended_count": int(
                    event.get("semantic_east_high_local_cluster_appended_count", 0) or 0
                ),
                "local_cluster_appended_positions": event.get(
                    "semantic_east_high_local_cluster_appended_positions",
                    [],
                ),
                "local_cluster_fanout_count": int(
                    event.get("semantic_east_high_local_cluster_fanout_count", 0) or 0
                ),
                "suppressed_source_prefix_applied": bool(
                    event.get("semantic_east_high_suppressed_source_prefix_applied")
                ),
                "suppressed_source_prefix_route_cell_indices": event.get(
                    "semantic_east_high_suppressed_source_prefix_route_cell_indices",
                    [],
                ),
                "suppressed_source_prefix_virtual_goal_position": event.get(
                    "semantic_east_high_suppressed_source_prefix_virtual_goal_position"
                ),
            }
            for event in semantic
        ],
    }


def _post_confirm_summary(events: list[dict[str, Any]]) -> dict[str, Any]:
    reassignments = [
        event
        for event in events
        if str(event.get("event")) == "post_confirm_sentinel_reassignment"
    ]
    holds = [
        event
        for event in events
        if str(event.get("event")) == "post_confirm_sentinel_hold"
    ]
    late_holds = [
        event
        for event in holds
        if float(event.get("policy_update_index", -1) or -1) >= 180
    ]
    return {
        "post_confirm_reassignment_count": int(len(reassignments)),
        "post_confirm_hold_count": int(len(holds)),
        "late_post_confirm_hold_count_ge_update_180": int(len(late_holds)),
        "last_post_confirm_reassignments": [
            {
                "policy_update_index": event.get("policy_update_index"),
                "time_s": event.get("time_s"),
                "target_index": event.get("target_index"),
                "sentinel_mode": event.get("sentinel_mode"),
                "sentinel_route_reason": event.get("sentinel_route_reason"),
                "public_cell_list_position": event.get("public_cell_list_position"),
                "public_cell_xyz": event.get("public_cell_xyz"),
                "preserved_tail_queue": bool(
                    event.get("post_confirm_preserved_semantic_east_high_tail_queue")
                ),
                "preserved_active_goal": bool(
                    event.get("post_confirm_preserved_active_semantic_east_high_goal")
                ),
            }
            for event in reassignments[-8:]
        ],
        "late_hold_agents": {
            str(agent): int(count)
            for agent, count in Counter(
                event.get("agent_id") for event in late_holds
            ).items()
        },
    }


def analyze_row(row_dir: Path, audit_by_layout: dict[str, dict[int, dict[str, Any]]]) -> dict[str, Any]:
    gate = _maybe_json(row_dir / "gate_decision.json")
    summary = _maybe_json(row_dir / "row_summary.json")
    telemetry = _maybe_json(row_dir / "live_cf2x_city_policy_telemetry.json")
    seed = _infer_seed(row_dir, gate, summary)
    target_count = _infer_target_count(gate, summary)
    layout_id = f"T{int(target_count):02d}_seed{int(seed)}" if seed and target_count else None

    target_events = [
        event
        for event in telemetry.get("target_state_events", gate.get("target_state_events", []))
        if isinstance(event, dict)
    ]
    coverage_events = [
        event
        for event in telemetry.get("coverage_assignment_events", gate.get("coverage_assignment_events", []))
        if isinstance(event, dict)
    ]
    route_events = [
        event
        for event in telemetry.get("route_planning_events", gate.get("route_planning_events", []))
        if isinstance(event, dict)
    ]
    missed = sorted(
        set(_int_list(gate.get("undiscovered_target_indices")))
        | set(_int_list(gate.get("unconfirmed_target_indices")))
    )
    timelines = _target_timelines(target_events)
    audit_targets = audit_by_layout.get(str(layout_id), {}) if layout_id else {}

    missed_reports: list[dict[str, Any]] = []
    for target_index in missed:
        audit_target = audit_targets.get(int(target_index), {})
        best_cell = audit_target.get("best_reachable_visible_cell") or {}
        missed_reports.append(
            {
                "target_index": int(target_index),
                "timeline": timelines.get(int(target_index), {}),
                "reachable_visible_cell_count": audit_target.get(
                    "reachable_visible_cell_count"
                ),
                "target_reachable_via_public_frontier_graph": audit_target.get(
                    "target_reachable_via_public_frontier_graph"
                ),
                "best_public_cell_list_position": best_cell.get(
                    "public_cell_list_position"
                ),
                "best_public_cell_xyz": best_cell.get("public_cell_xyz"),
                "best_cell_distance_to_target_m": best_cell.get("distance_to_target_m"),
                "best_cell_reachable_path_cost_m": best_cell.get("reachable_path_cost_m"),
            }
        )

    return {
        "row_dir": str(row_dir),
        "method": summary.get("method") or gate.get("method"),
        "seed": seed,
        "target_count": target_count,
        "layout_id": layout_id,
        "targets_found": gate.get("targets_found") or summary.get("targets_found"),
        "targets_confirmed": gate.get("targets_confirmed") or summary.get("targets_confirmed"),
        "corrected_qd_score": gate.get("corrected_qd_score")
        or summary.get("corrected_qd_score")
        or gate.get("quality")
        or summary.get("quality"),
        "online_map_observed_count": gate.get("online_map_observed_count")
        or summary.get("online_map_observed_count"),
        "undiscovered_target_indices": _int_list(gate.get("undiscovered_target_indices")),
        "unconfirmed_target_indices": _int_list(gate.get("unconfirmed_target_indices")),
        "missed_target_reports": missed_reports,
        "target_event_count": int(len(target_events)),
        "coverage_event_counts": _event_counts(coverage_events),
        "route_event_counts": _event_counts(route_events),
        "semantic_reseed_summary": _semantic_reseed_summary(coverage_events),
        "post_confirm_summary": _post_confirm_summary(coverage_events),
        "safety": {
            "trajectory_segment_collision_count": gate.get("trajectory_segment_collision_count"),
            "out_of_bounds_count": gate.get("out_of_bounds_count"),
            "max_contact_force_n": gate.get("max_contact_force_n"),
        },
    }


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("row_dirs", nargs="+", help="Existing row output directories.")
    parser.add_argument("--audit-report", default=str(DEFAULT_AUDIT_REPORT))
    parser.add_argument("--output", default="")
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    audit_report = _load_json(Path(args.audit_report))
    audit_by_layout = _audit_index(audit_report)
    rows = [analyze_row(Path(path), audit_by_layout) for path in args.row_dirs]
    payload = {
        "schema": "s4_s5_e10_route_chain_diagnostics_v1",
        "audit_report": str(Path(args.audit_report)),
        "row_count": int(len(rows)),
        "rows": rows,
    }
    text = json.dumps(payload, indent=2, sort_keys=True)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
