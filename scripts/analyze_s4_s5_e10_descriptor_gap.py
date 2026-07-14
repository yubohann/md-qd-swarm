"""Analyze why descriptor-conditioned rows lag strong no-desc rows.

This is an offline paper-debug tool.  It reads existing gate/telemetry JSON
artifacts and writes a compact JSON/Markdown diagnosis.  It must not start
IsaacSim, train a policy, or bless any paper table.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIXED_GATE = (
    ROOT
    / "paper_notes"
    / "s4_s5_e10_t8_full_horizon_descriptor_smoke_fixed_guard_20260701"
    / "gate_decision.json"
)
DEFAULT_DEEP_GATE = (
    ROOT
    / "paper_notes"
    / "s4_s5_e10_t8_proposed_deep_descriptor_repair_probe_20260701"
    / "gate_decision.json"
)
DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / "s4_s5_e10_t8_descriptor_gap_analysis_20260701"


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def _row_label(row: dict[str, Any], source: str) -> str:
    method = str(row.get("method") or "unknown")
    if (
        method == "proposed_descriptor_conditioned_qd_rl"
        and row.get("dynamic_public_route_reseed_active")
    ):
        return "proposed_deep_descriptor_repair"
    if source == "deep" and method == "proposed_descriptor_conditioned_qd_rl":
        return "proposed_deep_descriptor_repair"
    if method == "proposed_descriptor_conditioned_qd_rl":
        return "proposed_default"
    if method == "proposed_no_desc":
        return "strong_no_desc"
    if method == "proposed_shuffled_desc":
        return "shuffled_desc"
    return method


def _telemetry_path(row: dict[str, Any]) -> Path | None:
    path = row.get("telemetry_path")
    if path:
        return Path(path)
    gate_path = row.get("gate_decision")
    if gate_path:
        candidate = Path(gate_path).parent / "live_cf2x_city_policy_telemetry.json"
        if candidate.exists():
            return candidate
    return None


def _entropy(values: list[Any]) -> float:
    if not values:
        return 0.0
    counts = Counter(values)
    total = float(sum(counts.values()))
    return -sum((count / total) * math.log(count / total, 2.0) for count in counts.values())


def _flatten_positions(record: dict[str, Any]) -> list[list[float]]:
    roots = record.get("root_pos_w")
    if not isinstance(roots, list):
        return []
    out: list[list[float]] = []
    for item in roots:
        if isinstance(item, list) and len(item) >= 3:
            try:
                out.append([float(item[0]), float(item[1]), float(item[2])])
            except (TypeError, ValueError):
                continue
    return out


def _summarize_telemetry(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {"telemetry_present": False}
    telemetry = _load_json(path)
    records = telemetry.get("records") or []
    discovery_events = telemetry.get("discovery_events") or []
    target_events = telemetry.get("target_state_events") or []
    route_events = telemetry.get("route_planning_events") or []
    coverage_events = telemetry.get("coverage_assignment_events") or []
    guard_events = telemetry.get("trajectory_guard_events") or []
    collision_events = telemetry.get("trajectory_segment_collision_events") or []

    discovery_order = []
    for event in discovery_events:
        if "target_index" in event:
            discovery_order.append(
                {
                    "target": event.get("target_index"),
                    "agent": event.get("agent_id"),
                    "time_s": event.get("time_s"),
                    "distance_m": (event.get("sensor_evidence") or {}).get("distance_m"),
                }
            )

    confirmation_order = []
    for event in target_events:
        if event.get("event") == "target_confirmed_release_agents":
            confirmation_order.append(
                {
                    "target": event.get("target_index"),
                    "agents": event.get("confirming_agent_ids"),
                    "time_s": event.get("time_s"),
                    "progress_updates": event.get("confirmation_progress_updates"),
                }
            )

    route_modes = Counter(str(event.get("route_mode")) for event in route_events)
    route_failures = [
        event
        for event in route_events
        if event.get("route_found") is False or str(event.get("route_mode", "")).startswith("fallback")
    ]
    coverage_event_counts = Counter(str(event.get("event")) for event in coverage_events)

    duplicate_assigned_cells = []
    route_source_counts: Counter[str] = Counter()
    z_bins = []
    min_pairwise_xy = []
    min_pairwise_3d = []
    discovered_over_time = []
    confirmed_over_time = []
    for record in records:
        assigned = record.get("assigned_public_cell_indices")
        if isinstance(assigned, list) and assigned:
            duplicate_assigned_cells.append(len(assigned) - len(set(map(str, assigned))))
        sources = record.get("agent_route_sources")
        if isinstance(sources, list):
            route_source_counts.update(str(source) for source in sources)
        for pos in _flatten_positions(record):
            z_bins.append(int(math.floor(pos[2] / 2.0) * 2))
        if record.get("root_pairwise_min_xy_m") is not None:
            min_pairwise_xy.append(float(record["root_pairwise_min_xy_m"]))
        if record.get("root_pairwise_min_3d_m") is not None:
            min_pairwise_3d.append(float(record["root_pairwise_min_3d_m"]))
        if isinstance(record.get("discovered_target_indices_so_far"), list):
            discovered_over_time.append(len(record["discovered_target_indices_so_far"]))
        if isinstance(record.get("confirmed_target_indices_so_far"), list):
            confirmed_over_time.append(len(record["confirmed_target_indices_so_far"]))

    initial_assignments = []
    for event in coverage_events:
        if event.get("event") == "descriptor_route_coupling_initialized":
            initial_assignments = event.get("final_assigned_public_cell_indices_after_route_start_overrides") or []
            break

    dynamic_reseed_events = [
        event for event in coverage_events if event.get("event") == "dynamic_public_route_reseed"
    ]
    post_confirm_events = [
        event
        for event in coverage_events
        if str(event.get("event", "")).startswith("post_confirm")
        or "sentinel" in str(event.get("event", ""))
    ]

    return {
        "telemetry_present": True,
        "telemetry_path": str(path),
        "record_count": len(records),
        "discovery_order": discovery_order,
        "confirmation_order": confirmation_order,
        "discovered_targets": sorted({item["target"] for item in discovery_order}),
        "confirmed_targets": sorted({item["target"] for item in confirmation_order}),
        "time_to_first_discovery_s": discovery_order[0]["time_s"] if discovery_order else None,
        "time_to_last_discovery_s": discovery_order[-1]["time_s"] if discovery_order else None,
        "time_to_last_confirmation_s": confirmation_order[-1]["time_s"] if confirmation_order else None,
        "route_mode_counts": dict(route_modes),
        "route_failure_count": len(route_failures),
        "coverage_event_counts": dict(coverage_event_counts),
        "initial_assigned_public_cell_indices": initial_assignments,
        "dynamic_reseed_event_count_from_telemetry": len(dynamic_reseed_events),
        "post_confirm_event_count_from_telemetry": len(post_confirm_events),
        "trajectory_guard_event_count_from_telemetry": len(guard_events),
        "trajectory_segment_collision_event_count_from_telemetry": len(collision_events),
        "assigned_cell_duplicate_mean": (
            sum(duplicate_assigned_cells) / float(len(duplicate_assigned_cells))
            if duplicate_assigned_cells
            else 0.0
        ),
        "assigned_cell_duplicate_max": max(duplicate_assigned_cells) if duplicate_assigned_cells else 0,
        "route_source_counts": dict(route_source_counts),
        "z_bin_entropy_bits": _entropy(z_bins),
        "z_bins_used": sorted(set(z_bins)),
        "min_pairwise_xy_m": min(min_pairwise_xy) if min_pairwise_xy else None,
        "min_pairwise_3d_m": min(min_pairwise_3d) if min_pairwise_3d else None,
        "final_discovered_count_from_records": discovered_over_time[-1] if discovered_over_time else None,
        "final_confirmed_count_from_records": confirmed_over_time[-1] if confirmed_over_time else None,
    }


def _collect_rows(gates: list[tuple[str, Path]]) -> dict[str, dict[str, Any]]:
    rows_by_label: dict[str, dict[str, Any]] = {}
    for source, gate in gates:
        data = _load_json(gate)
        rows = data.get("rows") or data.get("selected_rows") or []
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            label = _row_label(row, source)
            item = {
                "source": source,
                "gate": str(gate),
                "method": row.get("method"),
                "row_index": row.get("row_index"),
                "seed": row.get("seed"),
                "targets_found": row.get("targets_found"),
                "targets_confirmed": row.get("targets_confirmed"),
                "target_completion_ratio": row.get("target_completion_ratio"),
                "corrected_qd_score": row.get("corrected_qd_score") or row.get("quality"),
                "time_to_first_target_s": row.get("time_to_first_target_s"),
                "trajectory_guard_intervention_count": row.get("trajectory_guard_intervention_count"),
                "trajectory_segment_collision_count": row.get("trajectory_segment_collision_count"),
                "max_contact_force_n": row.get("max_contact_force_n"),
                "out_of_bounds_count": row.get("out_of_bounds_count"),
                "descriptor_sector_route_balance_active": row.get("descriptor_sector_route_balance_active"),
                "dynamic_public_route_reseed_active": row.get("dynamic_public_route_reseed_active"),
                "dynamic_public_route_reseed_event_count": row.get("dynamic_public_route_reseed_event_count"),
                "post_confirm_sentinel_reassignment_count": row.get("post_confirm_sentinel_reassignment_count"),
                "team_route_sequence_hash": row.get("team_route_sequence_hash"),
                "actor_raw_route_hash": row.get("actor_raw_route_hash"),
                "public_route_planner_hash": row.get("public_route_planner_hash"),
                "pre_safety_command_hash": row.get("pre_safety_command_hash"),
                "post_safety_command_hash": row.get("post_safety_command_hash"),
            }
            item.update(_summarize_telemetry(_telemetry_path(row)))
            rows_by_label[label] = item
    return rows_by_label


def _missing(all_count: int, targets: list[int]) -> list[int]:
    return [idx for idx in range(all_count) if idx not in set(targets)]


def _diagnose(rows: dict[str, dict[str, Any]]) -> list[str]:
    findings: list[str] = []
    proposed = rows.get("proposed_default")
    no_desc = rows.get("strong_no_desc")
    deep = rows.get("proposed_deep_descriptor_repair")
    shuffled = rows.get("shuffled_desc")
    if proposed and no_desc:
        if (proposed.get("targets_confirmed") or 0) < (no_desc.get("targets_confirmed") or 0):
            findings.append(
                "proposed_default confirms fewer targets than strong_no_desc on the same T8 layout; "
                "do not run a formal matrix until descriptor retasking is repaired."
            )
        qd_gap = (no_desc.get("corrected_qd_score") or 0.0) - (proposed.get("corrected_qd_score") or 0.0)
        findings.append(f"strong_no_desc corrected QD-score exceeds proposed_default by {qd_gap:.2f}.")
        prop_missing = _missing(8, proposed.get("confirmed_targets") or [])
        no_desc_missing = _missing(8, no_desc.get("confirmed_targets") or [])
        findings.append(
            f"confirmed-target gap: proposed_default missing {prop_missing}; "
            f"strong_no_desc missing {no_desc_missing}."
        )
        if proposed.get("assigned_cell_duplicate_mean", 0.0) > no_desc.get("assigned_cell_duplicate_mean", 0.0):
            findings.append(
                "proposed_default has higher assigned-cell duplication than no_desc; "
                "descriptor routing may be creating duplicate work instead of specialization."
            )
        if proposed.get("z_bin_entropy_bits", 0.0) < no_desc.get("z_bin_entropy_bits", 0.0):
            findings.append(
                "proposed_default has lower z-bin entropy than no_desc; descriptor altitude allocation "
                "may not be broad enough for the target-height ladder."
            )
    if deep and proposed:
        if (deep.get("targets_confirmed") or 0) > (proposed.get("targets_confirmed") or 0):
            findings.append(
                "deep descriptor mechanisms improve confirmed targets over proposed_default, "
                "supporting deeper descriptor authority as the right repair direction."
            )
        if deep.get("dynamic_reseed_event_count_from_telemetry", 0) > 0:
            findings.append(
                "dynamic reseeding is active in the deep probe; next repair should make reseeding "
                "duplicate-work-aware and target-density-aware rather than just frequent."
            )
    if deep and no_desc:
        deep_qd = float(deep.get("corrected_qd_score") or 0.0)
        no_desc_qd = float(no_desc.get("corrected_qd_score") or 0.0)
        deep_confirmed = int(deep.get("targets_confirmed") or 0)
        no_desc_confirmed = int(no_desc.get("targets_confirmed") or 0)
        if deep_confirmed > no_desc_confirmed and deep_qd > no_desc_qd:
            findings.append(
                "deep descriptor repair beats strong_no_desc on this diagnostic T8 layout "
                f"({deep_confirmed} vs {no_desc_confirmed} confirmed, QD {deep_qd:.2f} vs {no_desc_qd:.2f})."
            )
        elif deep_confirmed >= no_desc_confirmed and deep_qd >= no_desc_qd:
            findings.append(
                "deep descriptor repair matches or exceeds strong_no_desc on this diagnostic T8 layout, "
                "but multi-seed and heldout-layout validation is still required."
            )
        else:
            findings.append(
                "deep descriptor repair still does not beat strong_no_desc on this diagnostic T8 layout; "
                "continue mechanism repair before formal rows."
            )
    if shuffled and (shuffled.get("trajectory_guard_intervention_count") or 0) > 0:
        findings.append(
            "shuffled_desc required trajectory-guard interventions; guard intervention count must be "
            "reported as behavior distortion, not only as safety success."
        )
    if not findings:
        findings.append("No descriptor-gap finding was produced; inspect raw telemetry before training.")
    return findings


def _write_markdown(path: Path, rows: dict[str, dict[str, Any]], findings: list[str]) -> None:
    lines = [
        "# S4/S5 E10 T8 Descriptor Gap Analysis",
        "",
        "## Findings",
        "",
    ]
    lines.extend(f"- {finding}" for finding in findings)
    lines.extend(["", "## Row Summary", ""])
    for label, row in sorted(rows.items()):
        lines.extend(
            [
                f"### {label}",
                "",
                f"- found/confirmed: {row.get('targets_found')}/{row.get('targets_confirmed')}",
                f"- corrected_qd_score: {row.get('corrected_qd_score')}",
                f"- time_to_first_target_s: {row.get('time_to_first_target_s')}",
                f"- guard_interventions: {row.get('trajectory_guard_intervention_count')}",
                f"- discovered_targets: {row.get('discovered_targets')}",
                f"- confirmed_targets: {row.get('confirmed_targets')}",
                f"- initial_public_cells: {row.get('initial_assigned_public_cell_indices')}",
                f"- assigned_cell_duplicate_mean: {row.get('assigned_cell_duplicate_mean')}",
                f"- z_bin_entropy_bits: {row.get('z_bin_entropy_bits')}",
                f"- z_bins_used: {row.get('z_bins_used')}",
                f"- route_mode_counts: {row.get('route_mode_counts')}",
                f"- coverage_event_counts: {row.get('coverage_event_counts')}",
                "",
            ]
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed-gate", type=Path, default=DEFAULT_FIXED_GATE)
    parser.add_argument("--deep-gate", type=Path, default=DEFAULT_DEEP_GATE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    gates = [("fixed", args.fixed_gate), ("deep", args.deep_gate)]
    rows = _collect_rows(gates)
    findings = _diagnose(rows)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "schema": "md_qd_swarm_s4_s5_e10_descriptor_gap_analysis_v1",
        "gate_status": "diagnostic_descriptor_gap_analysis_complete",
        "paper_main_table_permission": False,
        "rows": rows,
        "findings": findings,
        "next_action": (
            "Repair descriptor-controlled long-horizon retasking and rerun matched "
            "T8 proposed/deep/no_desc/shuffled smoke before any formal matrix."
        ),
    }
    (args.output_dir / "descriptor_gap_analysis.json").write_text(
        json.dumps(result, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    _write_markdown(args.output_dir / "descriptor_gap_analysis.md", rows, findings)
    print(json.dumps({"gate_status": result["gate_status"], "findings": findings}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
