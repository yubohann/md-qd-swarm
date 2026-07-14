"""Audit the bounded C3 G0T1/G1T1 paired forced-return pilot.

This audit is deliberately fail-closed.  It distinguishes a usable execution
and label chain from the separate requirement that at least one non-default
action exposes realized-return headroom.  A non-discriminative pilot is a
runtime-opportunity/scientific-negative result, never an execution pass that
unlocks full C3 collection.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any


SCHEMA = "md_qd_swarm_t32_c3_bounded_paired_pilot_audit_v1"
EXPECTED_ROLES = ("heuristic_default", "runtime_opportunity", "runtime_opportunity", "f9_hard_negative")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _binding(path: Path) -> dict[str, str]:
    return {"path": str(path), "sha256": _sha(path)}


def _write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _bool(value: Any) -> bool:
    return value is True


def _discovery_checks(discovery: dict[str, Any], expected_cell: str, dispatch_hash: str) -> dict[str, bool]:
    selected = list(discovery.get("selected_actions") or [])
    roles = [str(dict(row).get("role") or "") for row in selected if isinstance(row, dict)]
    actions = [dict(dict(row).get("action") or {}) for row in selected if isinstance(row, dict)]
    no_teacher = all(action.get("teacher_score") is None for action in actions)
    return {
        "discovery_pass": discovery.get("status") == "pass_c3_candidate_discovery",
        "scenario_cell": str(discovery.get("scenario_cell_id") or "") == expected_cell,
        "hidden_leakage_false": discovery.get("hidden_leakage") is False,
        "replay_only": discovery.get("replay_mode") == "replay_from_episode_start",
        "dispatch_hash": str(dict(discovery.get("dispatch_manifest") or {}).get("sha256") or "") == dispatch_hash,
        "selected_slate": roles == list(EXPECTED_ROLES),
        "no_teacher_score": no_teacher,
        "candidate_set_hash_present": bool(str(dict(discovery.get("decision") or {}).get("candidate_set_hash") or "")),
        "public_state_hash_present": bool(str(dict(discovery.get("decision") or {}).get("public_state_hash") or "")),
    }


def _action_audit(discovery: dict[str, Any], index: int, action_dir: Path) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    result_path = action_dir / "c3_forced_return_result.json"
    label_path = action_dir / "c3_closed_loop_label.json"
    gate_path = action_dir / "gate_decision.json"
    for path in (result_path, label_path, gate_path):
        if not path.is_file():
            errors.append(f"missing:{path.name}")
    if errors:
        return {"action_index": index, "action_dir": str(action_dir), "errors": errors}, errors

    result, label, gate = _read(result_path), _read(label_path), _read(gate_path)
    decision = dict(discovery.get("decision") or {})
    selected = list(discovery.get("selected_actions") or [])
    expected = dict(selected[index]) if index < len(selected) and isinstance(selected[index], dict) else {}
    expected_action = dict(expected.get("action") or {})
    expected_action_id = str(expected_action.get("action_id") or "")
    expected_role = EXPECTED_ROLES[index]
    checks = {
        "result_pass": result.get("status") == "pass_c3_forced_return",
        "action_index": int(result.get("action_index", -1)) == index,
        "action_role": str(result.get("action_role") or "") == expected_role,
        "action_id": str(result.get("candidate_action_id") or "") == expected_action_id,
        "candidate_set": str(result.get("candidate_set_hash") or "") == str(decision.get("candidate_set_hash") or ""),
        "public_state": str(result.get("public_state_hash") or "") == str(decision.get("public_state_hash") or ""),
        "lineage": bool(str(result.get("route_hash") or "")) and bool(str(result.get("executed_route_hash") or "")),
        "hidden_leakage_false": result.get("hidden_leakage") is False and label.get("hidden_leakage") is False,
        "strict_label": label.get("closed_loop_label_training_eligible") is True
        and str(label.get("closed_loop_label_join_contract_status") or "").startswith("strict")
        and label.get("route_executed") is True,
        "forced_result_route_executed": dict(result.get("rollout_metrics") or {}).get("route_executed") is True,
        "return_weights": float(dict(label.get("return_weights") or {}).get("qd_score", -1.0)) == 0.0
        and float(dict(result.get("f6_telemetry") or {}).get("weight_in_return", -1.0)) == 0.0,
        "replay_claim": result.get("snapshot_clone") is False
        and result.get("formal_oracle_claim") is False
        and result.get("replay_mode") == "replay_from_episode_start",
        "safety": bool(dict(result.get("rollout_metrics") or {}).get("safety_fail")) is False
        and gate.get("quality_safety_rejected") is not True,
        "activation": bool(dict(result.get("activation_checks") or {}))
        and all(value is True for value in dict(result.get("activation_checks") or {}).values()),
    }
    report = None
    for raw in list(gate.get("candidate_action_decision_reports") or []):
        if not isinstance(raw, dict):
            continue
        if (
            str(raw.get("t32_candidate_action_decision_context", raw.get("decision_context", "")))
            == str(result.get("decision_context") or "")
            and int(raw.get("t32_candidate_action_decision_policy_update_index", raw.get("decision_update_index", -1)))
            == int(result.get("decision_update_index", -2))
        ):
            report = raw
            break
    checks["no_route_override"] = report is not None and int(report.get("heuristic_direct_override_count", 0) or 0) == 0
    checks["physical_response"] = report is not None and report.get("physical_control_response_observed") is True
    checks["trajectory_guard"] = report is not None and report.get("physical_control_trajectory_guard_intervened") is not True
    failed = [key for key, passed in checks.items() if not passed]
    return {
        "action_index": index,
        "action_dir": str(action_dir),
        "result": _binding(result_path),
        "label": _binding(label_path),
        "gate": _binding(gate_path),
        "role": expected_role,
        "candidate_action_id": expected_action_id,
        "return_score": float(label.get("score", 0.0)),
        "route_hash": str(result.get("route_hash") or ""),
        "executed_route_hash": str(result.get("executed_route_hash") or ""),
        "checks": checks,
        "failed_checks": failed,
    }, failed


def _cell_audit(cell: str, discovery_path: Path, dispatch_hash: str) -> tuple[dict[str, Any], list[str]]:
    discovery = _read(discovery_path)
    errors: list[str] = []
    discovery_checks = _discovery_checks(discovery, cell, dispatch_hash)
    errors.extend(f"discovery:{key}" for key, passed in discovery_checks.items() if not passed)
    actions: list[dict[str, Any]] = []
    root = discovery_path.parent / "forced_returns"
    for index in range(4):
        action, failed = _action_audit(discovery, index, root / f"action_{index:02d}")
        actions.append(action)
        errors.extend(f"action_{index:02d}:{item}" for item in failed)
    scores = [float(row.get("return_score", 0.0)) for row in actions if "return_score" in row]
    baseline = scores[0] if len(scores) == 4 else None
    nondefault_difference = baseline is not None and any(score != baseline for score in scores[1:])
    route_hashes = [str(row.get("executed_route_hash") or "") for row in actions]
    route_hashes_unique = len(route_hashes) == 4 and len(set(route_hashes)) == 4 and all(route_hashes)
    return {
        "scenario_cell_id": cell,
        "discovery": _binding(discovery_path),
        "discovery_checks": discovery_checks,
        "actions": actions,
        "return_scores": scores,
        "nondefault_return_differs_from_default": nondefault_difference,
        "executed_route_hashes_unique": route_hashes_unique,
    }, errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispatch-manifest", required=True, type=Path)
    parser.add_argument("--g0-discovery", required=True, type=Path)
    parser.add_argument("--g1-discovery", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    dispatch_path = args.dispatch_manifest.resolve()
    dispatch = _read(dispatch_path)
    dispatch_hash = _sha(dispatch_path)
    g0, g0_errors = _cell_audit("G0T1", args.g0_discovery.resolve(), dispatch_hash)
    g1, g1_errors = _cell_audit("G1T1", args.g1_discovery.resolve(), dispatch_hash)
    all_errors = g0_errors + g1_errors
    strict_execution = not all_errors and g0["executed_route_hashes_unique"] and g1["executed_route_hashes_unique"]
    return_discriminative = bool(g0["nondefault_return_differs_from_default"] or g1["nondefault_return_differs_from_default"])
    if strict_execution and return_discriminative:
        gate_status = "pass_bounded_c3_paired_pilot"
        failure_class = None
        next_gate = "eligible_for_c3_collection_scale_review_not_training_ready"
    elif strict_execution:
        gate_status = "fail_bounded_c3_paired_pilot_runtime_opportunity_failure"
        failure_class = "runtime_opportunity_failure_with_scientific_negative_result"
        next_gate = "blocked_full_c3_collection_and_training"
    else:
        gate_status = "fail_bounded_c3_paired_pilot_execution_or_label_failure"
        failure_class = "execution_or_return_label_failure"
        next_gate = "blocked_full_c3_collection_and_training"
    report = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "entrypoint": _binding(Path(__file__).resolve()),
        "dispatch_manifest": _binding(dispatch_path),
        "dispatch_payload_sha256": str(dispatch.get("payload_sha256") or ""),
        "bounded_pilot_scope": "L0 / seed2026079400 / G0T1 + G1T1 / four frozen actions per cell",
        "cells": [g0, g1],
        "strict_execution_and_label_chain_pass": strict_execution,
        "nondefault_return_difference_observed": return_discriminative,
        "gate_status": gate_status,
        "failure_class": failure_class,
        "next_gate": next_gate,
        "claim_boundary": "Replay-from-episode-start forced-return evidence only; not a matched-state oracle, C3 training result, RL result, QD result, validation, or blind evaluation.",
    }
    _write(args.output.resolve(), report)
    print(json.dumps({"gate_status": gate_status, "output": str(args.output.resolve())}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
