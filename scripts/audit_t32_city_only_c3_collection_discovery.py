"""Fail-closed audit for one completed fresh City-only C3 discovery.

The audit is deliberately parameterized by the dispatch-owned G cell.  The
earlier first-block implementation was G0-only, which made a valid G1 lane
look like a contract error instead of checking its own geometry/target pair.
Historical G0 audit artifacts retain their original source binding; new calls
must state their expected cell explicitly.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import run_t32_c3_candidate_discovery as discovery
import t32_c3_dispatch_loader as dispatch_loader


SCHEMA = "md_qd_swarm_t32_city_only_c3_collection_discovery_audit_v1"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"missing artifact: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise ValueError(f"refusing to overwrite immutable discovery audit: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", delete=False, dir=path.parent) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=True, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _decision_report(gate: dict[str, Any], decision: dict[str, Any]) -> list[dict[str, Any]]:
    context = str(decision.get("context") or "")
    update = int(decision.get("update_index", -1))
    rows: list[dict[str, Any]] = []
    for raw in list(gate.get("candidate_action_decision_reports") or []):
        row = dict(raw)
        row_context = str(row.get("t32_candidate_action_decision_context", row.get("decision_context", "")))
        row_update = int(row.get("t32_candidate_action_decision_policy_update_index", row.get("decision_update_index", -2)))
        if row_context == context and row_update == update:
            rows.append(row)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispatch", required=True, type=Path)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--expected-scenario-cell", choices=("G0T1", "G1T1"), required=True)
    parser.add_argument("--expected-geometry-owner", choices=("G0", "G1"), required=True)
    parser.add_argument("--expected-base-seed", type=int, required=True)
    parser.add_argument("--expected-layout-split-role", default="fresh_city_train")
    parser.add_argument("--discovery-result", required=True, type=Path)
    parser.add_argument("--gate", required=True, type=Path)
    parser.add_argument("--telemetry", required=True, type=Path)
    parser.add_argument("--live-status", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--runtime-warning-log",
        type=Path,
        help="Optional immutable stdout/stderr capture. Missing captures are recorded, never silently ignored.",
    )
    args = parser.parse_args()
    if args.expected_scenario_cell[:2] != args.expected_geometry_owner:
        raise SystemExit("expected scenario cell and geometry owner disagree")
    paths = {
        "dispatch": args.dispatch.resolve(),
        "discovery_result": args.discovery_result.resolve(),
        "gate": args.gate.resolve(),
        "telemetry": args.telemetry.resolve(),
        "live_status": args.live_status.resolve(),
    }
    errors: list[str] = []
    warnings: list[str] = []
    try:
        dispatch = dispatch_loader.validate(paths["dispatch"])
        result = _read(paths["discovery_result"])
        discovery.validate_discovery_result(result)
        gate = _read(paths["gate"])
        _read(paths["telemetry"])
        live_status = _read(paths["live_status"])
    except (OSError, ValueError, discovery.DiscoveryError) as exc:
        raise SystemExit(f"cannot audit City-only collection discovery: {exc}")
    expected_updates = int(dict(dispatch.get("budget") or {}).get("candidate_discovery_policy_updates", -1))
    if expected_updates not in {120, 220, 440, 500, 660}:
        raise SystemExit("dispatch has an unsupported discovery horizon")

    jobs = [dict(row) for row in list(dispatch.get("jobs") or [])]
    matching_jobs = [row for row in jobs if str(row.get("job_id") or "") == args.job_id]
    if len(matching_jobs) != 1:
        errors.append("dispatch does not contain exactly one requested job")
        job: dict[str, Any] = {}
    else:
        job = matching_jobs[0]
    decision = dict(result.get("decision") or {})
    selected = [dict(row) for row in list(result.get("selected_actions") or [])]
    roles = [str(row.get("role") or "") for row in selected]
    actions = [dict(row.get("action") or {}) for row in selected]

    if result.get("status") != "pass_c3_candidate_discovery" or int(result.get("execution_returncode", -1)) != 0:
        errors.append("candidate discovery did not pass")
    if str(dict(result.get("dispatch_manifest") or {}).get("sha256") or "") != _sha(paths["dispatch"]):
        errors.append("discovery result binds another dispatch")
    if (
        job.get("layout_id") != "RIVERMARK_CITY"
        or int(job.get("base_seed", -1)) != int(args.expected_base_seed)
        or job.get("scenario_cell_id") != args.expected_scenario_cell
        or job.get("geometry_owner") != args.expected_geometry_owner
        or job.get("within_city_only") is not True
        or job.get("map_disjoint") is not False
        or job.get("layout_split_role") != args.expected_layout_split_role
    ):
        errors.append("fresh City G0T1 job identity/split mismatch")
    if result.get("hidden_leakage") is not False or result.get("snapshot_clone") is not False or result.get("replay_mode") != "replay_from_episode_start":
        errors.append("discovery leakage or replay boundary mismatch")
    if roles != ["heuristic_default", "runtime_opportunity", "runtime_opportunity", "f9_hard_negative"]:
        errors.append("selected slate roles are not default + two runtime + F9")
    action_ids = [str(action.get("action_id") or "") for action in actions]
    if len(action_ids) != 4 or len(set(action_ids)) != 4 or any(not item for item in action_ids):
        errors.append("selected slate action IDs are missing or duplicate")
    if any(action.get("teacher_score") is not None for action in actions):
        errors.append("teacher score leaked into selected slate")
    f9_action = actions[3] if len(actions) == 4 else {}
    f9_metadata = dict(f9_action.get("metadata") or {})
    if (
        not bool(f9_action.get("hard_negative_candidate"))
        or bool(f9_metadata.get("f9_actor_feature_included"))
        or bool(f9_metadata.get("f9_target_coordinates_used"))
    ):
        errors.append("F9 hard negative/actor exclusion contract failed")

    reports = _decision_report(gate, decision)
    report = reports[0] if len(reports) == 1 else {}
    if len(reports) != 1:
        errors.append("no unique gate report for selected public decision")
    elif (
        str(report.get("candidate_set_hash") or "") != str(decision.get("candidate_set_hash") or "")
        or str(report.get("public_state_hash") or "") != str(decision.get("public_state_hash") or "")
        or not bool(report.get("route_execution_ok"))
        or not str(report.get("route_hash") or "")
        or not str(report.get("executed_route_hash") or "")
        or not bool(report.get("physical_control_handoff_applied"))
        or not bool(report.get("physical_control_route_head_matches_command"))
        or not bool(report.get("physical_control_response_observed"))
        or bool(report.get("physical_control_trajectory_guard_intervened"))
        or int(report.get("heuristic_direct_override_count", 0) or 0) != 0
    ):
        errors.append("public decision or route execution lineage is incomplete")

    discovered = list(gate.get("discovered_target_indices") or [])
    confirmed = list(gate.get("confirmed_target_indices") or [])
    confirmed_u120 = float(dict(gate.get("confirmed_by_budget") or {}).get("U120", 0.0) or 0.0)
    if confirmed_u120 <= 0.0 or not discovered or not confirmed:
        errors.append("runtime opportunity absent at U120")
    contact_force = gate.get("contact_force_max_n")
    out_of_bounds = gate.get("out_of_bounds_count")
    trajectory_collisions = gate.get("trajectory_segment_collision_count")
    if (
        gate.get("quality_safety_rejected") is True
        or gate.get("safety_terminated") is True
        or contact_force is None
        or float(contact_force) > 0.20
        or out_of_bounds is None
        or int(out_of_bounds) != 0
        or trajectory_collisions is None
        or int(trajectory_collisions) != 0
    ):
        errors.append("discovery safety evidence failed")
    if (
        gate.get("gate_status") != "matrix_row_complete"
        or live_status.get("gate_status") != "matrix_row_complete"
        or live_status.get("live_run_state") != "payload_written_close_pending"
        or live_status.get("matrix_row_execution_ok") is not True
        or int(live_status.get("planned_policy_update_count", -1)) != expected_updates
        or int(live_status.get("policy_update_count", -1)) != expected_updates
        or int(live_status.get("smoke_seed", -1)) != int(job.get("base_seed", -2))
        or Path(str(live_status.get("output_dir") or "")).resolve() != Path(str(job.get("output_dir") or "")).resolve()
    ):
        errors.append("runtime did not write a complete normal result")

    warning_classification: dict[str, Any]
    if args.runtime_warning_log is None:
        warnings.append("runtime stdout/stderr was not persisted; optional USD-reference warnings cannot be independently enumerated")
        warning_classification = {
            "log_persisted": False,
            "classification": "observability_gap_nonfatal_for_this_discovery_only",
            "reason": "The physical, safety, route, and full-U120 gates pass, but future rollouts must persist stdout/stderr.",
        }
    else:
        warning_path = args.runtime_warning_log.resolve()
        text = warning_path.read_text(encoding="utf-8", errors="replace")
        warning_hits = [line for line in text.splitlines() if "warning" in line.lower() or "usd" in line.lower()]
        warning_classification = {
            "log_persisted": True,
            "log": _binding(warning_path),
            "matching_lines": warning_hits[-40:],
            "classification": "nonfatal_only_if_physical_safety_route_and_u120_checks_pass",
        }

    checks = {
        "fresh_city_expected_train_job": not any("identity" in item for item in errors),
        "strict_discovery_pass": result.get("status") == "pass_c3_candidate_discovery",
        "fixed_four_role_candidate_set": roles == ["heuristic_default", "runtime_opportunity", "runtime_opportunity", "f9_hard_negative"],
        "teacher_score_absent": all(action.get("teacher_score") is None for action in actions),
        "f9_excluded_from_actor_and_targets": not any("F9" in item for item in errors),
        "hidden_leakage_false": result.get("hidden_leakage") is False,
        "public_state_and_route_lineage": bool(report) and not any("lineage" in item for item in errors),
        "runtime_opportunity_confirmed": confirmed_u120 > 0.0,
        "safety_gate_clear": not any("safety" in item for item in errors),
        "normal_dispatch_horizon_completion": not any("complete normal" in item for item in errors),
    }
    payload = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "entrypoint": _binding(Path(__file__).resolve()),
        **{name: _binding(path) for name, path in paths.items()},
        "dispatch_payload_sha256": dispatch.get("payload_sha256"),
        "job": {key: job.get(key) for key in ("job_id", "layout_id", "layout_split_role", "within_city_only", "map_disjoint", "base_seed", "scenario_cell_id", "geometry_owner", "runtime_overlay", "output_dir")},
        "decision": {
            "context": decision.get("context"),
            "update_index": decision.get("update_index"),
            "candidate_set_hash": decision.get("candidate_set_hash"),
            "public_state_hash": decision.get("public_state_hash"),
            "route_hash": report.get("route_hash"),
            "executed_route_hash": report.get("executed_route_hash"),
        },
        "selected_actions": [{"role": row.get("role"), "action_id": dict(row.get("action") or {}).get("action_id")} for row in selected],
        "runtime_opportunity": {
            "discovered_target_indices": discovered,
            "confirmed_target_indices": confirmed,
            "confirmed_u120": confirmed_u120,
            "retask_actor_decision_count": gate.get("retask_actor_decision_count"),
        },
        "safety": {
            "contact_force_max_n": gate.get("contact_force_max_n"),
            "out_of_bounds_count": gate.get("out_of_bounds_count"),
            "trajectory_segment_collision_count": gate.get("trajectory_segment_collision_count"),
            "trajectory_segment_clearance_m": gate.get("trajectory_segment_clearance_m"),
            "trajectory_guard_intervention_count": gate.get("trajectory_guard_intervention_count"),
            "physical_control_trajectory_guard_intervened": report.get("physical_control_trajectory_guard_intervened"),
        },
        "normal_completion": {
            "expected_policy_update_count": expected_updates,
            "gate_status": live_status.get("gate_status"),
            "live_run_state": live_status.get("live_run_state"),
            "matrix_row_execution_ok": live_status.get("matrix_row_execution_ok"),
            "planned_policy_update_count": live_status.get("planned_policy_update_count"),
            "policy_update_count": live_status.get("policy_update_count"),
            "run_wall_time_sec": live_status.get("run_wall_time_sec"),
        },
        "runtime_warning_classification": warning_classification,
        "checks": checks,
        "errors": errors,
        "warnings": warnings,
        "isaac_started": True,
        "long_rollout_started": True,
        "gate_status": "pass_city_only_c3_collection_discovery_strict_lineage_and_runtime_opportunity" if not errors else "fail_city_only_c3_collection_discovery_lineage_or_runtime_opportunity",
        "next_gate": "default_forced_return_command_only_preflight_only" if not errors else "blocked_forced_returns_pending_discovery_diagnosis",
        "claim_boundary": f"One fresh City-only {args.expected_scenario_cell} discovery and runtime-opportunity result. It is not a forced return label, C3 training, true RL, QD, map-disjoint, validation, or blind result.",
    }
    _write_new(args.output.resolve(), payload)
    print(json.dumps({"output": str(args.output.resolve()), "gate_status": payload["gate_status"], "errors": errors, "warnings": warnings}, indent=2))
    raise SystemExit(0 if not errors else 2)


if __name__ == "__main__":
    main()
