#!/usr/bin/env python3
"""Strictly audit the one authorized r7/action_01 runtime-opportunity replay."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
AUTH_SCHEMA = "md_qd_swarm_t32_city_only_c3_r7_action01_opportunity_forced_authorization_v1"
ACTION_ID = (
    "RIVERMARK_CITY|d0|a1|p15|descriptor_cell_ranker_candidate+far_tail_sparse+"
    "myopic_confusable_candidate+route_continuity"
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"missing artifact: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _matches(row: dict[str, Any], path: Path) -> bool:
    return Path(str(row.get("path") or "")).resolve() == path.resolve() and str(
        row.get("sha256") or ""
    ) == _sha(path)


def _report_for(gate: dict[str, Any], context: str, update: int) -> dict[str, Any] | None:
    for item in list(gate.get("candidate_action_decision_reports") or []):
        row = dict(item)
        row_context = str(row.get("t32_candidate_action_decision_context", row.get("decision_context", "")))
        row_update = int(row.get("t32_candidate_action_decision_policy_update_index", row.get("decision_update_index", -1)) or -1)
        if row_context == context and row_update == update:
            return row
    return None


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    path = path.resolve()
    if path.exists():
        raise ValueError(f"refusing to overwrite immutable action_01 strict audit: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="\n", delete=False, dir=path.parent
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=True, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _count(text: str, token: str) -> int:
    return text.count(token)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "authorization", "dispatch", "discovery_result", "command_plan", "execution_plan",
        "runtime_log", "gate_decision", "forced_result", "label", "baseline_result", "output",
    ):
        parser.add_argument("--" + name.replace("_", "-"), required=True, type=Path)
    args = parser.parse_args()
    paths = {name: getattr(args, name).resolve() for name in vars(args)}
    if any(path.drive.upper() == "F:" or not path.is_relative_to(ROOT.resolve()) for path in paths.values()):
        raise ValueError("all action_01 audit paths must be project-local and outside F:")

    authorization = _read(paths["authorization"])
    dispatch = _read(paths["dispatch"])
    discovery = _read(paths["discovery_result"])
    command_plan = _read(paths["command_plan"])
    execution_plan = _read(paths["execution_plan"])
    gate = _read(paths["gate_decision"])
    result = _read(paths["forced_result"])
    label = _read(paths["label"])
    baseline = _read(paths["baseline_result"])
    decision = dict(discovery.get("decision") or {})
    selected = [dict(row) for row in list(discovery.get("selected_actions") or [])]
    report = _report_for(gate, str(decision.get("context") or ""), int(decision.get("update_index", -1)))
    metrics = dict(result.get("rollout_metrics") or {})
    weights = dict(label.get("return_weights") or {})
    log_text = paths["runtime_log"].read_text(encoding="utf-8", errors="replace")
    fatal_tokens = {
        "python_traceback": "Traceback (most recent call last):", "oom": "Out of memory",
        "oom_abbreviation": "OOM", "physx_error": "PhysX error", "physx_error_upper": "PhysX ERROR",
        "segmentation_fault": "Segmentation fault", "nan": "NaN",
    }
    fatal_counts = {name: _count(log_text, token) for name, token in fatal_tokens.items()}
    score = label.get("score")
    baseline_score = None
    baseline_label_path = paths["baseline_result"].parent / "c3_closed_loop_label.json"
    baseline_label = _read(baseline_label_path) if baseline_label_path.is_file() else {}
    try:
        score = float(score)
        baseline_score = float(baseline_label.get("score"))
        score_finite = math.isfinite(score) and math.isfinite(baseline_score)
    except (TypeError, ValueError):
        score_finite = False
    checks = {
        "authorization_is_exactly_action01": (
            authorization.get("schema") == AUTH_SCHEMA
            and authorization.get("status") == "authorized_exactly_one_action01_runtime_opportunity_forced_replay"
            and dict(authorization.get("permissions") or {}).get(
                "r7_seed2026079701_g0t1_action01_runtime_opportunity_forced_replay"
            ) is True
            and all(dict(authorization.get("permissions") or {}).get(name) is False for name in (
                "discovery", "action00", "action02", "action03", "g1t1", "second_seed", "collection",
                "c3_training", "c4", "c5", "validation64", "blind128",
            ))
        ),
        "r7_dispatch_and_execution_identity": (
            _sha(paths["dispatch"]) == "89557bb6b6840d19160e054028c84d8c4d3a0617ba90a1f93863429d0ed1e72c"
            and dispatch.get("payload_sha256") == "c258abd780d38501c41eddf0c4cc889cb471a6be9155d5e56c9ff6eb2b55c1f3"
            and result.get("layout_id") == "RIVERMARK_CITY" and int(result.get("base_seed", -1)) == 2026079701
            and result.get("scenario_cell_id") == "G0T1"
        ),
        "immutable_command_plan_and_separate_execution_plan": (
            command_plan.get("command_only") is True and command_plan.get("plan_role") == "command_only_preflight"
            and execution_plan.get("command_only") is False and execution_plan.get("plan_role") == "execution_launch"
            and execution_plan.get("isaac_started") is True
            and _matches(dict(execution_plan.get("command_plan") or {}), paths["command_plan"])
            and Path(str(dict(execution_plan.get("runtime_stdout_stderr_log") or {}).get("path") or "")).resolve()
            == paths["runtime_log"] and paths["runtime_log"].stat().st_size > 0
        ),
        "candidate_public_state_action_and_forced_route_identity": (
            len(selected) == 4 and selected[1].get("role") == "runtime_opportunity"
            and str(dict(selected[1].get("action") or {}).get("action_id") or "") == ACTION_ID
            and int(result.get("action_index", -1)) == 1 and result.get("action_role") == "runtime_opportunity"
            and result.get("candidate_action_id") == ACTION_ID
            and result.get("candidate_set_hash") == decision.get("candidate_set_hash") == "5145ae677c4517b8"
            and result.get("public_state_hash") == decision.get("public_state_hash") == "af5607026245d4ef"
            and result.get("decision_context") == decision.get("context") == "runtime_retask"
            and int(result.get("decision_update_index", -1)) == int(decision.get("update_index", -2)) == 24
            and report is not None and report.get("actor_selected_action_id") == ACTION_ID
            and bool(report.get("forced_candidate_selector_requested"))
            and bool(report.get("forced_candidate_selector_applied"))
            and bool(report.get("forced_candidate_selector_hash_match"))
            and bool(report.get("forced_candidate_selector_update_match"))
        ),
        "strict_route_and_label_contract": (
            result.get("status") == "pass_c3_forced_return" and int(result.get("execution_returncode", -1)) == 0
            and label.get("schema") == "md_qd_swarm_t32_c3_strict_closed_loop_label_v1"
            and label.get("closed_loop_label_training_eligible") is True
            and str(label.get("closed_loop_label_join_contract_status") or "").startswith("strict")
            and _matches(dict(label.get("source_forced_result") or {}), paths["forced_result"])
            and label.get("candidate_action_id") == ACTION_ID
            and label.get("candidate_set_hash") == result.get("candidate_set_hash")
            and label.get("public_state_hash") == result.get("public_state_hash")
            and label.get("route_executed") is True and metrics.get("route_executed") is True
            and bool(result.get("route_hash")) and bool(result.get("executed_route_hash"))
            and result.get("route_hash") == (report or {}).get("route_hash")
            and result.get("executed_route_hash") == (report or {}).get("executed_route_hash")
        ),
        "baseline_delta_and_claim_boundary": (
            baseline.get("status") == "pass_c3_forced_return" and baseline.get("action_role") == "heuristic_default"
            and baseline.get("candidate_set_hash") == result.get("candidate_set_hash")
            and baseline.get("public_state_hash") == result.get("public_state_hash")
            and label.get("heuristic_default_action_id") == baseline.get("candidate_action_id")
            and score_finite and label.get("hidden_leakage") is False and result.get("hidden_leakage") is False
            and result.get("replay_mode") == "replay_from_episode_start" and result.get("snapshot_clone") is False
            and result.get("formal_oracle_claim") is False and label.get("snapshot_clone") is False
            and label.get("formal_oracle_claim") is False
        ),
        "zero_qd_f6_weights_and_safety": (
            float(weights.get("qd_score", -1)) == 0.0 and float(weights.get("duplicate_coverage", -1)) == 0.0
            and float(dict(result.get("f6_telemetry") or {}).get("weight_in_return", -1)) == 0.0
            and float(dict(result.get("f9_stratum") or {}).get("weight_in_actor_features", -1)) == 0.0
            and not bool(gate.get("quality_safety_rejected")) and not bool(gate.get("safety_terminated"))
            and bool(report and not report.get("physical_control_trajectory_guard_intervened", False))
        ),
        "runtime_log_has_no_fatal_signature": all(count == 0 for count in fatal_counts.values()),
        "output_isolation": paths["output"].parent == paths["forced_result"].parent and paths["output"].parent.name == "action_01",
    }
    if not checks["r7_dispatch_and_execution_identity"] or not checks["immutable_command_plan_and_separate_execution_plan"]:
        classification = "execution_failure"
    elif not checks["candidate_public_state_action_and_forced_route_identity"]:
        classification = "route_override"
    elif not checks["strict_route_and_label_contract"] or not checks["baseline_delta_and_claim_boundary"]:
        classification = "return_label_failure"
    elif not checks["zero_qd_f6_weights_and_safety"]:
        classification = "safety_physics_failure"
    elif not checks["runtime_log_has_no_fatal_signature"]:
        classification = "execution_failure"
    elif score == baseline_score:
        classification = "scientific_negative_no_default_return_difference"
    else:
        classification = "valid_runtime_opportunity_comparison"
    payload = {
        "schema": "md_qd_swarm_t32_city_only_c3_r7_action01_opportunity_forced_return_audit_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "authorization": _binding(paths["authorization"]), "dispatch": _binding(paths["dispatch"]),
        "discovery_result": _binding(paths["discovery_result"]), "command_plan": _binding(paths["command_plan"]),
        "execution_plan": _binding(paths["execution_plan"]), "runtime_stdout_stderr_log": _binding(paths["runtime_log"]),
        "gate_decision": _binding(paths["gate_decision"]), "forced_result": _binding(paths["forced_result"]),
        "strict_closed_loop_label": _binding(paths["label"]), "default_baseline_result": _binding(paths["baseline_result"]),
        "checks": checks, "failure_classification": classification,
        "realized_return": score, "default_realized_return": baseline_score,
        "return_delta_vs_default": score if score is not None else None,
        "route_lineage": {"route_hash": result.get("route_hash"), "executed_route_hash": result.get("executed_route_hash"), "route_executed": metrics.get("route_executed")},
        "safety": {"contact_force_max_n": gate.get("contact_force_max_n"), "trajectory_segment_clearance_m": gate.get("trajectory_segment_clearance_m"), "quality_safety_rejected": gate.get("quality_safety_rejected"), "safety_terminated": gate.get("safety_terminated")},
        "warning_counts": {"missing_usd_asset_references": _count(log_text, "Could not open asset"), "physx_point_instancer_mismatched_prototypes": _count(log_text, "FabricManager::initializePointInstancer mismatched prototypes")},
        "fatal_signal_counts": fatal_counts,
        "gate_status": "pass_city_only_c3_r7_action01_opportunity_forced_return" if all(checks.values()) else "fail_city_only_c3_r7_action01_opportunity_forced_return",
        "next_gate": "no_automatic_next_action_authorization" if all(checks.values()) else "blocked_failure_diagnosis_only",
        "claim_boundary": "One City-only action_01 runtime-opportunity replay compared with the fixed action_00 default from episode start. It is not C3 training, RL, QD, map-disjoint, cross-map, validation, blind, or generalization evidence.",
    }
    _write_new(paths["output"], payload)
    print(json.dumps({"output": str(paths["output"]), "gate_status": payload["gate_status"], "failure_classification": classification, "return_delta_vs_default": payload["return_delta_vs_default"], "failed_checks": [name for name, ok in checks.items() if not ok]}, indent=2))
    return 0 if all(checks.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
