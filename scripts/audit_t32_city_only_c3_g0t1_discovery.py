"""Audit the one completed City V7 discovery before any forced replay."""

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
import t32_city_only_c3_single_lane_contract as contract


SCHEMA = "md_qd_swarm_t32_city_only_c3_g0t1_discovery_audit_v1"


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispatch", required=True, type=Path)
    parser.add_argument("--discovery-result", required=True, type=Path)
    parser.add_argument("--gate", required=True, type=Path)
    parser.add_argument("--telemetry", required=True, type=Path)
    parser.add_argument(
        "--live-status",
        required=True,
        type=Path,
        help="Normal-completion status written by the Isaac matrix-row runner.",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    dispatch_path = args.dispatch.resolve()
    result_path = args.discovery_result.resolve()
    gate_path = args.gate.resolve()
    telemetry_path = args.telemetry.resolve()
    live_status_path = args.live_status.resolve()
    errors: list[str] = []
    try:
        dispatch = contract.validate(dispatch_path)
        result = _read(result_path)
        discovery.validate_discovery_result(result)
        gate = _read(gate_path)
        telemetry = _read(telemetry_path)
        live_status = _read(live_status_path)
    except (OSError, ValueError, discovery.DiscoveryError, contract.CityPilotContractError) as exc:
        raise SystemExit(f"cannot audit City V7 discovery: {exc}")
    job = dict(list(dispatch.get("jobs") or [])[0])
    decision = dict(result.get("decision") or {})
    selected = [dict(row) for row in list(result.get("selected_actions") or [])]
    roles = [str(row.get("role") or "") for row in selected]
    actions = [dict(row.get("action") or {}) for row in selected]
    if result.get("status") != "pass_c3_candidate_discovery" or int(result.get("execution_returncode", -1)) != 0:
        errors.append("candidate discovery did not pass")
    if str(dict(result.get("dispatch_manifest") or {}).get("sha256") or "") != _sha(dispatch_path):
        errors.append("discovery result binds another dispatch")
    if (job.get("layout_id"), int(job.get("base_seed", -1)), job.get("scenario_cell_id"), job.get("geometry_owner")) != ("RIVERMARK_CITY", 2026079700, "G0T1", "G0"):
        errors.append("City V7 job identity mismatch")
    if result.get("hidden_leakage") is not False or result.get("snapshot_clone") is not False or result.get("replay_mode") != "replay_from_episode_start":
        errors.append("discovery leakage/replay boundary mismatch")
    if roles != ["heuristic_default", "runtime_opportunity", "runtime_opportunity", "f9_hard_negative"]:
        errors.append("selected slate roles are not default + two runtime + F9")
    action_ids = [str(action.get("action_id") or "") for action in actions]
    if len(set(action_ids)) != 4 or any(not value for value in action_ids):
        errors.append("selected slate action IDs are missing or duplicate")
    if any(action.get("teacher_score") is not None for action in actions):
        errors.append("teacher score leaked into selected slate")
    if any(bool(dict(action.get("metadata") or {}).get("f9_actor_feature_included")) or bool(dict(action.get("metadata") or {}).get("f9_target_coordinates_used")) for action in actions):
        errors.append("F9 or hidden target leaked into actor features")
    report_rows = [
        dict(row) for row in list(gate.get("candidate_action_decision_reports") or [])
        if str(row.get("t32_candidate_action_decision_context", row.get("decision_context", ""))) == str(decision.get("context") or "")
        and int(row.get("t32_candidate_action_decision_policy_update_index", row.get("decision_update_index", -1))) == int(decision.get("update_index", -2))
    ]
    report = report_rows[0] if report_rows else {}
    if len(report_rows) != 1:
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
    if float(dict(gate.get("confirmed_by_budget") or {}).get("U120", 0.0) or 0.0) <= 0.0 or not discovered or not confirmed:
        errors.append("runtime opportunity absent at U120")
    if gate.get("quality_safety_rejected") is True or gate.get("safety_terminated") is True:
        errors.append("discovery ended in a safety rejection")
    if (
        gate.get("gate_status") != "matrix_row_complete"
        or live_status.get("gate_status") != "matrix_row_complete"
        or live_status.get("live_run_state") != "payload_written_close_pending"
        or live_status.get("matrix_row_execution_ok") is not True
        or int(live_status.get("planned_policy_update_count", -1)) != 120
        or int(live_status.get("policy_update_count", -1)) != 120
        or int(live_status.get("smoke_seed", -1)) != int(job.get("base_seed", -2))
        or Path(str(live_status.get("output_dir") or "")).resolve() != Path(str(job.get("output_dir") or "")).resolve()
    ):
        errors.append("runtime did not write a complete normal result")
    checks = {
        "strict_discovery_pass": result.get("status") == "pass_c3_candidate_discovery",
        "fixed_four_role_candidate_set": roles == ["heuristic_default", "runtime_opportunity", "runtime_opportunity", "f9_hard_negative"],
        "teacher_score_absent": all(action.get("teacher_score") is None for action in actions),
        "hidden_leakage_false": result.get("hidden_leakage") is False,
        "public_state_and_route_lineage": bool(report) and not any("lineage" in error for error in errors),
        "runtime_opportunity_confirmed": bool(confirmed),
        "safety_gate_clear": gate.get("quality_safety_rejected") is not True and gate.get("safety_terminated") is not True,
    }
    payload = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dispatch": {**_binding(dispatch_path), "payload_sha256": dispatch.get("payload_sha256")},
        "discovery_result": _binding(result_path),
        "gate": _binding(gate_path),
        "telemetry": _binding(telemetry_path),
        "live_status": _binding(live_status_path),
        "job": {"layout_id": job.get("layout_id"), "base_seed": job.get("base_seed"), "scenario_cell_id": job.get("scenario_cell_id"), "geometry_owner": job.get("geometry_owner")},
        "decision": {"context": decision.get("context"), "update_index": decision.get("update_index"), "candidate_set_hash": decision.get("candidate_set_hash"), "public_state_hash": decision.get("public_state_hash"), "route_hash": report.get("route_hash"), "executed_route_hash": report.get("executed_route_hash")},
        "selected_actions": [{"role": row.get("role"), "action_id": dict(row.get("action") or {}).get("action_id")} for row in selected],
        "runtime_opportunity": {"discovered_target_indices": discovered, "confirmed_target_indices": confirmed, "confirmed_u120": dict(gate.get("confirmed_by_budget") or {}).get("U120"), "retask_actor_decision_count": gate.get("retask_actor_decision_count")},
        "normal_completion": {
            "gate_status": live_status.get("gate_status"),
            "live_run_state": live_status.get("live_run_state"),
            "matrix_row_execution_ok": live_status.get("matrix_row_execution_ok"),
            "planned_policy_update_count": live_status.get("planned_policy_update_count"),
            "policy_update_count": live_status.get("policy_update_count"),
            "run_wall_time_sec": live_status.get("run_wall_time_sec"),
        },
        "checks": checks,
        "errors": errors,
        "isaac_started": True,
        "long_rollout_started": True,
        "gate_status": "pass_city_only_c3_g0t1_strict_discovery_lineage_and_runtime_opportunity" if not errors else "fail_city_only_c3_g0t1_discovery_lineage_or_runtime_opportunity",
        "next_gate": "default_forced_return_preflight_only" if not errors else "blocked_forced_returns_pending_discovery_diagnosis",
        "claim_boundary": "This is one actor-off City-only discovery and runtime-opportunity result. It is not a forced return label, C3 training, true RL, QD, map-disjoint, validation, or blind result.",
    }
    _write_new(args.output.resolve(), payload)
    print(json.dumps({"output": str(args.output.resolve()), "gate_status": payload["gate_status"], "errors": errors}, indent=2))
    raise SystemExit(0 if not errors else 2)


if __name__ == "__main__":
    main()
