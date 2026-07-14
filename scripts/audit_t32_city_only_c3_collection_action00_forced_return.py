"""Strictly audit one completed fresh City collection default forced replay."""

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
SCHEMA = "md_qd_swarm_t32_city_only_c3_collection_action00_forced_return_audit_v1"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"required artifact is missing: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _match_ref(row: dict[str, Any], path: Path) -> bool:
    return Path(str(row.get("path") or "")).resolve() == path.resolve() and str(row.get("sha256") or "") == _sha(path)


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    path = path.resolve()
    if path.exists():
        raise ValueError(f"refusing to overwrite immutable strict audit: {path}")
    if path.drive.upper() == "F:" or not path.is_relative_to(ROOT.resolve()):
        raise ValueError("strict audit output must be project-local and never use F drive")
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


def _report_for(gate: dict[str, Any], context: str, update: int) -> dict[str, Any] | None:
    for raw in gate.get("candidate_action_decision_reports") or []:
        row = dict(raw)
        row_context = str(row.get("t32_candidate_action_decision_context", row.get("decision_context", "")))
        row_update = int(row.get("t32_candidate_action_decision_policy_update_index", row.get("decision_update_index", -1)))
        if row_context == context and row_update == update:
            return row
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorization", type=Path, required=True)
    parser.add_argument("--dispatch", type=Path, required=True)
    parser.add_argument("--discovery-result", type=Path, required=True)
    parser.add_argument("--command-plan", type=Path, required=True)
    parser.add_argument("--execution-plan", type=Path, required=True)
    parser.add_argument("--runtime-log", type=Path, required=True)
    parser.add_argument("--gate-decision", type=Path, required=True)
    parser.add_argument("--forced-result", type=Path, required=True)
    parser.add_argument("--label", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = {name: getattr(args, name).resolve() for name in (
        "authorization", "dispatch", "discovery_result", "command_plan", "execution_plan", "runtime_log", "gate_decision", "forced_result", "label",
    )}
    authorization, dispatch, discovery, command_plan, execution_plan, gate, result, label = (
        _read(paths[name]) for name in ("authorization", "dispatch", "discovery_result", "command_plan", "execution_plan", "gate_decision", "forced_result", "label")
    )
    decision = dict(discovery.get("decision") or {})
    selected = [dict(row) for row in discovery.get("selected_actions") or []]
    default = dict(selected[0]) if selected else {}
    action = dict(default.get("action") or {})
    report = _report_for(gate, str(decision.get("context") or ""), int(decision.get("update_index", -1)))
    metrics = dict(result.get("rollout_metrics") or {})
    weights = dict(label.get("return_weights") or {})
    log_text = paths["runtime_log"].read_text(encoding="utf-8", errors="replace")
    fatal_tokens = ("traceback", "out of memory", "nan", "segmentation", "fatal error", "physx crash")
    warnings = [line for line in log_text.splitlines() if "warning" in line.lower()]
    checks = {
        "one_action00_authorization_only": (
            authorization.get("schema") == "md_qd_swarm_t32_city_only_c3_collection_first_block_action00_authorization_v1"
            and authorization.get("status") == "authorized_exactly_one_action00_default_forced_replay"
            and dict(authorization.get("permissions") or {}).get("action00_default_forced") is True
            and all(dict(authorization.get("permissions") or {}).get(key) is False for key in (
                "action01", "action02", "action03", "discovery", "g1t1", "second_seed", "collection_rollout", "c3_training", "c4", "c5", "validation64", "blind128"
            ))
        ),
        "city_job_and_default_identity": (
            dispatch.get("schema") == "md_qd_swarm_t32_city_only_c3_collection_dispatch_v1"
            and result.get("layout_id") == "RIVERMARK_CITY"
            and int(result.get("base_seed", -1)) == 2026079702
            and result.get("scenario_cell_id") == "G0T1"
            and len(selected) == 4
            and default.get("role") == "heuristic_default"
            and result.get("candidate_action_id") == action.get("action_id")
            and int(result.get("action_index", -1)) == 0
            and result.get("action_role") == "heuristic_default"
        ),
        "immutable_plan_execution_and_log_bound": (
            command_plan.get("command_only") is True
            and command_plan.get("plan_role") == "command_only_preflight"
            and execution_plan.get("command_only") is False
            and execution_plan.get("plan_role") == "execution_launch"
            and execution_plan.get("isaac_started") is True
            and _match_ref(dict(execution_plan.get("command_plan") or {}), paths["command_plan"])
            and _match_ref(dict(result.get("execution_plan") or {}), paths["execution_plan"])
            and _match_ref(dict(result.get("runtime_stdout_stderr_log") or {}), paths["runtime_log"])
            and paths["runtime_log"].stat().st_size > 0
        ),
        "candidate_public_state_and_forced_route_lineage": (
            result.get("candidate_set_hash") == decision.get("candidate_set_hash")
            and result.get("public_state_hash") == decision.get("public_state_hash")
            and result.get("decision_context") == decision.get("context")
            and result.get("decision_update_index") == decision.get("update_index")
            and report is not None
            and str(report.get("candidate_set_hash") or "") == str(decision.get("candidate_set_hash") or "")
            and str(report.get("public_state_hash") or "") == str(decision.get("public_state_hash") or "")
            and str(report.get("actor_selected_action_id") or "") == str(action.get("action_id") or "")
            and all(bool(report.get(key)) for key in (
                "forced_candidate_selector_requested", "forced_candidate_selector_applied", "forced_candidate_selector_hash_match", "forced_candidate_selector_update_match", "route_execution_ok"
            ))
            and bool(result.get("route_hash"))
            and bool(result.get("executed_route_hash"))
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
            and _match_ref(dict(label.get("source_forced_result") or {}), paths["forced_result"])
            and label.get("candidate_action_id") == action.get("action_id")
            and label.get("candidate_set_hash") == decision.get("candidate_set_hash")
            and label.get("public_state_hash") == decision.get("public_state_hash")
            and label.get("route_executed") is True
            and bool(label.get("route_hash"))
            and bool(label.get("executed_route_hash"))
        ),
        "hidden_leakage_f6_qd_and_safety_boundaries": (
            result.get("hidden_leakage") is False
            and label.get("hidden_leakage") is False
            and float(weights.get("qd_score", -1)) == 0.0
            and float(weights.get("duplicate_coverage", -1)) == 0.0
            and float(dict(result.get("f6_telemetry") or {}).get("weight_in_return", -1)) == 0.0
            and float(dict(result.get("f9_stratum") or {}).get("weight_in_actor_features", -1)) == 0.0
            and not bool(gate.get("quality_safety_rejected"))
            and not bool(gate.get("safety_terminated"))
            and not bool((report or {}).get("physical_control_trajectory_guard_intervened"))
            and metrics.get("safety_fail") is False
        ),
        "normal_u120_and_replay_claim_boundary": (
            dict(gate.get("confirmed_by_budget") or {}).get("U120") == 9.0
            and result.get("replay_mode") == "replay_from_episode_start"
            and result.get("snapshot_clone") is False
            and result.get("formal_oracle_claim") is False
            and label.get("snapshot_clone") is False
            and label.get("formal_oracle_claim") is False
        ),
        "runtime_log_is_persisted_and_has_no_fatal_signature": (
            len(log_text) > 0 and not any(token in log_text.lower() for token in fatal_tokens)
        ),
        "output_isolation_no_f_drive": (
            paths["command_plan"].parent.name == "action_00"
            and paths["command_plan"].parent.parent.name == "forced_returns"
            and all(path.drive.upper() != "F:" and path.is_relative_to(ROOT.resolve()) for path in (*paths.values(), args.output.resolve()))
        ),
    }
    failure_classification = "none" if all(checks.values()) else "return_label_failure"
    if not checks["strict_default_label"]:
        failure_classification = "return_label_failure"
    elif not checks["candidate_public_state_and_forced_route_lineage"]:
        failure_classification = "route_override"
    elif not checks["hidden_leakage_f6_qd_and_safety_boundaries"]:
        failure_classification = "safety_physics_failure"
    elif not checks["immutable_plan_execution_and_log_bound"]:
        failure_classification = "execution_failure"
    payload = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "authorization": _binding(paths["authorization"]),
        "dispatch": {**_binding(paths["dispatch"]), "payload_sha256": dispatch.get("payload_sha256")},
        "discovery_result": _binding(paths["discovery_result"]),
        "command_plan": _binding(paths["command_plan"]),
        "execution_plan": _binding(paths["execution_plan"]),
        "runtime_stdout_stderr_log": _binding(paths["runtime_log"]),
        "gate_decision": _binding(paths["gate_decision"]),
        "forced_result": _binding(paths["forced_result"]),
        "strict_default_label": _binding(paths["label"]),
        "checks": checks,
        "failure_classification": failure_classification,
        "realized_return": float(label.get("score")),
        "runtime_warning_classification": {
            "warning_line_count": len(warnings),
            "classification": "nonfatal_asset_or_physics_warning_observed" if warnings else "no_warning_lines_observed",
            "claim_boundary": "Warnings are retained for audit; their presence is not hidden or converted into an algorithmic result.",
        },
        "route_lineage": {"route_hash": result.get("route_hash"), "executed_route_hash": result.get("executed_route_hash"), "route_executed": metrics.get("route_executed")},
        "safety": {"contact_force_max_n": gate.get("contact_force_max_n"), "trajectory_segment_clearance_m": gate.get("trajectory_segment_clearance_m"), "out_of_bounds_count": gate.get("out_of_bounds_count")},
        "gate_status": "pass_city_only_c3_collection_action00_default_forced_return" if all(checks.values()) else "fail_city_only_c3_collection_action00_default_forced_return",
        "next_gate": "no_automatic_nondefault_authorization" if all(checks.values()) else "blocked_failure_diagnosis_only",
        "isaac_started": True,
        "long_rollout_started": True,
        "claim_boundary": "One City-only default replay from episode start. It is a strict default return label only, not a cloned-state oracle, C3 training, true RL, QD, map-disjoint, validation, blind, or generalization result.",
    }
    _write_new(args.output.resolve(), payload)
    print(json.dumps({"output": str(args.output.resolve()), "gate_status": payload["gate_status"], "failure_classification": failure_classification, "failed_checks": [key for key, value in checks.items() if not value]}, indent=2))
    return 0 if all(checks.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
