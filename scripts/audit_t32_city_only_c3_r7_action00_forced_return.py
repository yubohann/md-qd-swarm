"""Strictly audit the one completed r7 City-only action_00 forced replay."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_t32_city_only_c3_r7_action00_forced_return_audit_v2"
ACTION_ID = "RIVERMARK_CITY|d0|a3|p4|descriptor_cell_ranker_candidate+route_continuity"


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
    path = path.resolve()
    if path.exists():
        raise ValueError(f"refusing to overwrite immutable forced-return audit: {path}")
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


def _match_ref(row: dict[str, Any], path: Path) -> bool:
    return Path(str(row.get("path") or "")).resolve() == path.resolve() and str(row.get("sha256") or "") == _sha(path)


def _report_for(gate: dict[str, Any], context: str, update: int) -> dict[str, Any] | None:
    for item in list(gate.get("candidate_action_decision_reports") or []):
        row = dict(item)
        row_context = str(row.get("t32_candidate_action_decision_context", row.get("decision_context", "")))
        row_update = int(row.get("t32_candidate_action_decision_policy_update_index", row.get("decision_update_index", -1)) or -1)
        if row_context == context and row_update == update:
            return row
    return None


def _failure_classification(*, result: dict[str, Any], label: dict[str, Any], activation: dict[str, Any], gate: dict[str, Any]) -> str:
    if bool(gate.get("quality_safety_rejected")) or bool(gate.get("safety_terminated")):
        return "safety_physics_failure"
    if not bool(activation.get("execution_returncode_zero")):
        return "execution_failure"
    if not bool(activation.get("route_execution_ok")) or not bool(activation.get("selected_action_match")):
        return "route_override"
    if result.get("status") != "pass_c3_forced_return" or not label:
        return "return_label_failure"
    return "none"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorization", required=True, type=Path)
    parser.add_argument("--dispatch", required=True, type=Path)
    parser.add_argument("--discovery-result", required=True, type=Path)
    parser.add_argument("--command-plan", required=True, type=Path)
    parser.add_argument("--execution-plan", required=True, type=Path)
    parser.add_argument("--runtime-log", required=True, type=Path)
    parser.add_argument("--gate-decision", required=True, type=Path)
    parser.add_argument("--forced-result", required=True, type=Path)
    parser.add_argument("--label", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    authorization_path = args.authorization.resolve()
    dispatch_path = args.dispatch.resolve()
    discovery_path = args.discovery_result.resolve()
    command_plan_path = args.command_plan.resolve()
    execution_plan_path = args.execution_plan.resolve()
    runtime_log_path = args.runtime_log.resolve()
    gate_path = args.gate_decision.resolve()
    result_path = args.forced_result.resolve()
    label_path = args.label.resolve()

    authorization = _read(authorization_path)
    dispatch = _read(dispatch_path)
    discovery = _read(discovery_path)
    command_plan = _read(command_plan_path)
    execution_plan = _read(execution_plan_path)
    gate = _read(gate_path)
    result = _read(result_path)
    label = _read(label_path) if label_path.is_file() else {}
    decision = dict(discovery.get("decision") or {})
    report = _report_for(gate, str(decision.get("context") or ""), int(decision.get("update_index", -1)))
    activation = dict(result.get("activation_checks") or {})
    metrics = dict(result.get("rollout_metrics") or {})
    weights = dict(label.get("return_weights") or {})
    expected_output = command_plan_path.parent
    checks = {
        "authorization_is_action00_only": (
            authorization.get("schema") == "md_qd_swarm_t32_city_only_c3_r7_action00_default_forced_authorization_v2"
            and dict(authorization.get("permissions") or {}).get("r7_seed2026079701_g0t1_action00_default_forced_replay") is True
            and all(dict(authorization.get("permissions") or {}).get(name) is False for name in ("discovery", "non_default_actions", "g1t1", "second_seed", "collection", "c3_training", "c4", "c5", "validation64", "blind128"))
        ),
        "r7_dispatch_and_execution_identity": (
            _sha(dispatch_path) == "89557bb6b6840d19160e054028c84d8c4d3a0617ba90a1f93863429d0ed1e72c"
            and dispatch.get("payload_sha256") == "c258abd780d38501c41eddf0c4cc889cb471a6be9155d5e56c9ff6eb2b55c1f3"
            and result.get("layout_id") == "RIVERMARK_CITY"
            and int(result.get("base_seed", -1)) == 2026079701
            and result.get("scenario_cell_id") == "G0T1"
        ),
        "immutable_command_plan_preserved": (
            command_plan.get("command_only") is True
            and command_plan.get("plan_role") == "command_only_preflight"
            and execution_plan.get("command_only") is False
            and execution_plan.get("plan_role") == "execution_launch"
            and _match_ref(dict(execution_plan.get("command_plan") or {}), command_plan_path)
            and command_plan_path.is_file()
        ),
        "execution_plan_log_and_result_bound": (
            execution_plan.get("isaac_started") is True
            and _match_ref(dict(result.get("execution_plan") or {}), execution_plan_path)
            and _match_ref(dict(result.get("runtime_stdout_stderr_log") or {}), runtime_log_path)
            and runtime_log_path.stat().st_size > 0
            and _match_ref(dict(result.get("source_gate") or {}), gate_path)
        ),
        "candidate_public_state_and_action_identity": (
            result.get("candidate_set_hash") == decision.get("candidate_set_hash")
            and result.get("public_state_hash") == decision.get("public_state_hash")
            and result.get("candidate_action_id") == ACTION_ID
            and int(result.get("action_index", -1)) == 0
            and result.get("action_role") == "heuristic_default"
            and result.get("decision_context") == decision.get("context")
            and int(result.get("decision_update_index", -1)) == int(decision.get("update_index", -2))
        ),
        "strict_forced_route_lineage": (
            report is not None
            and str(report.get("candidate_set_hash") or "") == str(decision.get("candidate_set_hash") or "")
            and str(report.get("public_state_hash") or "") == str(decision.get("public_state_hash") or "")
            and str(report.get("actor_selected_action_id") or "") == ACTION_ID
            and bool(report.get("forced_candidate_selector_requested"))
            and bool(report.get("forced_candidate_selector_applied"))
            and bool(report.get("forced_candidate_selector_hash_match"))
            and bool(report.get("forced_candidate_selector_update_match"))
            and bool(report.get("route_execution_ok"))
            and bool(report.get("route_hash"))
            and bool(report.get("executed_route_hash"))
            and result.get("route_hash") == report.get("route_hash")
            and result.get("executed_route_hash") == report.get("executed_route_hash")
            and metrics.get("route_executed") is True
        ),
        "strict_default_label": (
            result.get("status") == "pass_c3_forced_return"
            and int(result.get("execution_returncode", -1)) == 0
            and label.get("schema") == "md_qd_swarm_t32_c3_strict_closed_loop_label_v1"
            and label.get("closed_loop_label_training_eligible") is True
            and str(label.get("closed_loop_label_join_contract_status") or "").startswith("strict")
            and _match_ref(dict(label.get("source_forced_result") or {}), result_path)
            and label.get("candidate_action_id") == ACTION_ID
            and label.get("candidate_set_hash") == decision.get("candidate_set_hash")
            and label.get("public_state_hash") == decision.get("public_state_hash")
            and label.get("route_executed") is True
            and bool(label.get("route_hash"))
            and bool(label.get("executed_route_hash"))
        ),
        "hidden_leakage_and_zero_weights": (
            result.get("hidden_leakage") is False
            and label.get("hidden_leakage") is False
            and float(weights.get("qd_score", -1)) == 0.0
            and float(weights.get("duplicate_coverage", -1)) == 0.0
            and float(dict(result.get("f6_telemetry") or {}).get("weight_in_return", -1)) == 0.0
            and float(dict(result.get("f9_stratum") or {}).get("weight_in_actor_features", -1)) == 0.0
        ),
        "safety_and_replay_claim_boundary": (
            not bool(gate.get("quality_safety_rejected"))
            and not bool(gate.get("safety_terminated"))
            and bool(report and not report.get("physical_control_trajectory_guard_intervened", False))
            and result.get("replay_mode") == "replay_from_episode_start"
            and result.get("snapshot_clone") is False
            and result.get("formal_oracle_claim") is False
            and label.get("snapshot_clone") is False
            and label.get("formal_oracle_claim") is False
        ),
        "output_isolation_and_no_f_drive": (
            expected_output.name == "action_00"
            and expected_output.parent.name == "forced_returns"
            and all(path.resolve().drive.upper() != "F:" and path.resolve().is_relative_to(ROOT.resolve()) for path in (authorization_path, dispatch_path, discovery_path, command_plan_path, execution_plan_path, runtime_log_path, gate_path, result_path, label_path, args.output.resolve()))
        ),
    }
    classification = _failure_classification(result=result, label=label, activation=activation, gate=gate)
    realized_return = label.get("realized_return", label.get("score")) if label else None
    payload = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "authorization": _binding(authorization_path),
        "dispatch": {**_binding(dispatch_path), "payload_sha256": dispatch.get("payload_sha256")},
        "discovery_result": _binding(discovery_path),
        "command_plan": _binding(command_plan_path),
        "execution_plan": _binding(execution_plan_path),
        "runtime_stdout_stderr_log": _binding(runtime_log_path),
        "gate_decision": _binding(gate_path),
        "forced_result": _binding(result_path),
        "strict_default_label": _binding(label_path) if label_path.is_file() else {},
        "checks": checks,
        "failure_classification": classification,
        "realized_return": realized_return,
        "route_lineage": {
            "route_hash": result.get("route_hash"),
            "executed_route_hash": result.get("executed_route_hash"),
            "route_executed": metrics.get("route_executed"),
        },
        "safety": {
            "contact_force_max_n": gate.get("contact_force_max_n"),
            "trajectory_segment_clearance_m": gate.get("trajectory_segment_clearance_m"),
            "quality_safety_rejected": gate.get("quality_safety_rejected"),
            "safety_terminated": gate.get("safety_terminated"),
            "physical_control_trajectory_guard_intervened": (report or {}).get("physical_control_trajectory_guard_intervened"),
        },
        "f6_telemetry": result.get("f6_telemetry"),
        "f9_stratum": result.get("f9_stratum"),
        "gate_status": "pass_city_only_c3_r7_action00_default_forced_return" if all(checks.values()) else "fail_city_only_c3_r7_action00_default_forced_return",
        "next_gate": "no_automatic_nondefault_authorization" if all(checks.values()) else "blocked_failure_diagnosis_only",
        "claim_boundary": "One City-only default replay from episode start. It is a strict default return label only, not a cloned-state oracle, C3 training, RL, QD, map-disjoint, validation, blind, or generalization result.",
    }
    _write_new(args.output, payload)
    print(json.dumps({"output": str(args.output.resolve()), "gate_status": payload["gate_status"], "classification": classification, "failed_checks": [key for key, value in checks.items() if not value]}, indent=2))
    return 0 if all(checks.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
