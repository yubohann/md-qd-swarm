#!/usr/bin/env python3
"""Run exactly one r8 City-only G1T1 heuristic-default forced return.

This executor is intentionally separate from historical r7/G0 managers.  It
consumes only a completed r8 G1 discovery and writes a new action_00 shard.
It cannot select a candidate, repeat a replay, or open collection/training.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import t32_c3_dispatch_loader as dispatch_loader


PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
REGISTRY = PLAN / "EXPERIMENT_REGISTRY.yaml"
STATUS = PLAN / "CURRENT_STATUS.json"
STATUS_MD = PLAN / "CURRENT_STATUS.md"
DISPATCH = ROOT / "paper_notes" / "t32_city_only_c3_collection_dispatch_cityslate_20260714_r8" / "c3_city_only_collection_dispatch_manifest.json"
JOB_ID = "city_only_c3_seed2026079702_g1t1"
JOB_ROOT = DISPATCH.parent / "runs" / "seed2026079702" / "g1t1"
DISCOVERY = JOB_ROOT / "c3_candidate_discovery_result.json"
ACTION = JOB_ROOT / "forced_returns" / "action_00"
DEBUG = ROOT / "debug" / "t32_systemic_audit_20260714"
DISCOVERY_COMPLETION = DEBUG / "city_only_c3_seed2026079702_g1t1_discovery_completion_v1.json"
DISCOVERY_STRICT = DEBUG / "city_only_c3_seed2026079702_g1t1_discovery_strict_audit_v1.json"
PREFLIGHT = DEBUG / "city_only_c3_seed2026079702_g1t1_action00_default_preflight_v1.json"
AUTHORIZATION = PLAN / "T32_CITY_ONLY_C3_COLLECTION_FIRST_BLOCK_G1T1_ACTION00_DEFAULT_FORCED_AUTHORIZATION_V1_2026-07-14.json"
STRICT = DEBUG / "city_only_c3_seed2026079702_g1t1_action00_default_strict_audit_v1.json"
COMPLETION = DEBUG / "city_only_c3_seed2026079702_g1t1_action00_default_completion_v1.json"
LAUNCHER_LOG = DEBUG / "city_only_c3_seed2026079702_g1t1_action00_default_launcher_stdout_stderr.log"
RUNNER = ROOT / "scripts" / "run_t32_c3_forced_return_label.py"


class GateError(ValueError):
    """Raised for an illegal or incomplete r8 G1 default transition."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise GateError(f"expected JSON object: {path}")
    return data


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise GateError(f"missing artifact: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _same(row: dict[str, Any], path: Path) -> bool:
    return path.is_file() and Path(str(row.get("path") or "")).resolve() == path.resolve() and str(row.get("sha256") or "") == _sha(path)


def _write_new(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(data, handle, ensure_ascii=True, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as exc:
        raise GateError(f"refusing to overwrite immutable artifact: {path}") from exc


def _atomic_json(path: Path, data: dict[str, Any]) -> None:
    rendered = json.dumps(data, ensure_ascii=True, indent=2, sort_keys=True) + "\n"
    fd, temp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(rendered)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def _atomic_text(path: Path, text: str) -> None:
    fd, temp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def _job_and_discovery() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    manifest = dispatch_loader.validate(DISPATCH)
    jobs = [dict(row) for row in manifest.get("jobs") or [] if str(row.get("job_id") or "") == JOB_ID]
    if len(jobs) != 1:
        raise GateError("r8 G1 job is missing or ambiguous")
    job = jobs[0]
    discovery = _read(DISCOVERY)
    selected = [dict(row) for row in discovery.get("selected_actions") or []]
    if (
        job.get("layout_id") != "RIVERMARK_CITY"
        or int(job.get("base_seed", -1)) != 2026079702
        or job.get("scenario_cell_id") != "G1T1"
        or job.get("geometry_owner") != "G1"
        or job.get("within_city_only") is not True
        or job.get("map_disjoint") is not False
        or Path(str(job.get("output_dir") or "")).resolve() != JOB_ROOT.resolve()
        or discovery.get("status") != "pass_c3_candidate_discovery"
        or str(discovery.get("job_id") or "") != JOB_ID
        or str(discovery.get("scenario_cell_id") or "") != "G1T1"
        or int(discovery.get("base_seed", -1)) != 2026079702
        or len(selected) != 4
        or selected[0].get("role") != "heuristic_default"
        or not str(dict(selected[0].get("action") or {}).get("action_id") or "")
    ):
        raise GateError("r8 G1 discovery/default identity is invalid")
    return manifest, discovery, selected[0]


def _command(*, command_only: bool) -> list[str]:
    command = [sys.executable, str(RUNNER), "--job-manifest", str(DISPATCH), "--discovery-result", str(DISCOVERY), "--action-index", "0", "--output-dir", str(ACTION)]
    if command_only:
        command.append("--command-only")
    return command


def _preconditions() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    if any(path.exists() for path in (PREFLIGHT, AUTHORIZATION, STRICT, COMPLETION, LAUNCHER_LOG)) or ACTION.exists():
        raise GateError("r8 G1 action_00 artifacts/output already exist; refusing a second replay")
    manifest, discovery, action = _job_and_discovery()
    strict, completion = _read(DISCOVERY_STRICT), _read(DISCOVERY_COMPLETION)
    registry, status = _read(REGISTRY), _read(STATUS)
    if dict(registry.get("current_permission") or {}) != dict(status.get("current_permission") or {}):
        raise GateError("registry/status permission drift")
    entry = dict(registry.get("city_only_c3_collection_first_block_g1t1") or {})
    if (
        entry.get("status") != "discovery_completed_authorization_consumed"
        or completion.get("gate_status") != "pass_city_only_c3_r8_g1t1_discovery_completion_reconciled"
        or strict.get("gate_status") != "pass_city_only_c3_collection_discovery_strict_lineage_and_runtime_opportunity"
        or not _same(dict(completion.get("discovery_result") or {}), DISCOVERY)
        or not _same(dict(completion.get("strict_audit") or {}), DISCOVERY_STRICT)
    ):
        raise GateError("completed r8 G1 discovery is not a valid default predecessor")
    return manifest, discovery, action, registry, status


def _publish_authorized(registry: dict[str, Any], authorization: dict[str, Any]) -> None:
    permission = dict(registry.get("current_permission") or {})
    permission.update({
        "city_only_collection_first_block_g1t1_discovery_allowed_after_preflight": False,
        "city_only_collection_first_block_g1t1_action00_default_forced_allowed_after_preflight": True,
        "city_only_collection_followup_forced_allowed_after_preflight": False,
        "c3_collection_allowed": False, "formal_training_allowed": False, "c4_allowed": False,
        "c5_allowed": False, "validation64_allowed": False, "blind128_allowed": False,
        "c3_reason": "r8 G1T1 discovery is complete. Exactly one G1 action_00 heuristic-default replay is authorized; no non-default action, seed expansion, collection, or training is authorized.",
    })
    registry["current_permission"] = permission
    entry = dict(registry.get("city_only_c3_collection_first_block_g1t1") or {})
    entry.update({"status": "action00_default_forced_authorized_exactly_once", "action00_preflight": _binding(PREFLIGHT), "action00_authorization": _binding(AUTHORIZATION), "permissions": dict(authorization["permissions"])})
    registry["city_only_c3_collection_first_block_g1t1"] = entry
    source = dict(registry.get("c3_source_binding") or {})
    current = dict(source.get("current_code") or {})
    current["city_only_collection_r8_g1t1_action00_executor"] = _binding(Path(__file__))
    source["current_code"] = current
    registry["c3_source_binding"] = source
    _atomic_json(REGISTRY, registry)
    status = _read(STATUS)
    sources = dict(status.get("sources") or {})
    sources.update({"experiment_registry": _binding(REGISTRY), "city_only_c3_r8_g1t1_action00_preflight": _binding(PREFLIGHT), "city_only_c3_r8_g1t1_action00_authorization": _binding(AUTHORIZATION)})
    status["sources"] = sources
    status["current_permission"] = permission
    binding = dict(status.get("c3_source_binding") or {})
    binding.update({"registry_sha256": _sha(REGISTRY), "current_code": current})
    status["c3_source_binding"] = binding
    stages = dict(status.get("stage_status") or {})
    stages["return_supervised_training"] = {"status": "city_only_r8_g1t1_action00_default_forced_authorized", "reason": permission["c3_reason"]}
    status["stage_status"] = stages
    status["one_sentence_status"] = "r8 City G1T1 action_00 default replay is authorized exactly once after CPU preflight."
    status["next_actions"] = ["Run one G1T1 action_00 replay and finalize its strict label before considering action_01."]
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    _atomic_text(STATUS_MD, "# T32 Current Status\n\nr8 `RIVERMARK_CITY`/seed `2026079702`/G1T1 `action_00` heuristic-default forced replay is authorized exactly once at U120 with one Isaac process and zero retries. No non-default action, extra seed, collection, C3 training, C4/C5, validation or blind phase is authorized.\n")


def preflight() -> int:
    manifest, discovery, action, registry, _status = _preconditions()
    compiled = subprocess.run([sys.executable, "-m", "py_compile", str(RUNNER), str(Path(__file__))], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if compiled.returncode:
        raise GateError(compiled.stderr or compiled.stdout)
    command_only = subprocess.run(_command(command_only=True), cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if command_only.returncode:
        raise GateError(command_only.stderr or command_only.stdout)
    plan_path = ACTION / "c3_forced_return_command_plan.json"
    plan = _read(plan_path)
    action_id = str(dict(action.get("action") or {}).get("action_id") or "")
    command_text = " ".join(str(value) for value in plan.get("e8g_command") or [])
    checks = {
        "py_compile_passed": compiled.returncode == 0,
        "strict_g1_discovery_predecessor": _read(DISCOVERY_COMPLETION).get("gate_status") == "pass_city_only_c3_r8_g1t1_discovery_completion_reconciled",
        "immutable_default_command_plan": plan.get("command_only") is True and plan.get("plan_role") == "command_only_preflight" and plan.get("gate_status") == "pass_c3_forced_return_command_only" and plan.get("action_index") == 0 and plan.get("action_id") == action_id and plan.get("baseline_result") is None and plan.get("isaac_started") is False,
        "same_public_decision": plan.get("candidate_set_hash") == dict(discovery.get("decision") or {}).get("candidate_set_hash") and plan.get("public_state_hash") == dict(discovery.get("decision") or {}).get("public_state_hash") and plan.get("decision_context") == "runtime_retask" and int(plan.get("decision_update_index", -1)) == 24,
        "u120_c1b_controller_contract": "--policy-updates 120" in command_text and "--steps-per-update 80" in command_text and "legacy_hover_pd" in command_text and bool(dict(manifest.get("checkpoints", {}).get("c1b_warm_start") or {}).get("sha256")),
        "return_and_split_boundaries": float(dict(manifest.get("return_contract", {}).get("weights") or {}).get("qd_score", -1)) == 0.0 and float(dict(manifest.get("return_contract", {}).get("weights") or {}).get("duplicate_coverage", -1)) == 0.0 and manifest.get("execution_boundary", {}).get("validation64_allowed") is False and manifest.get("execution_boundary", {}).get("blind128_allowed") is False,
        "one_lane_zero_retry_isolated_output": ACTION.is_relative_to(JOB_ROOT) and ACTION.drive.upper() != "F:",
    }
    payload = {"schema": "md_qd_swarm_t32_city_only_c3_r8_g1t1_action00_preflight_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "dispatch": {**_binding(DISPATCH), "payload_sha256": manifest.get("payload_sha256")}, "discovery": _binding(DISCOVERY), "discovery_strict_audit": _binding(DISCOVERY_STRICT), "discovery_completion": _binding(DISCOVERY_COMPLETION), "command_plan": _binding(plan_path), "runner": _binding(RUNNER), "action": {"index": 0, "role": "heuristic_default", "action_id": action_id, "candidate_set_hash": plan.get("candidate_set_hash"), "public_state_hash": plan.get("public_state_hash")}, "execution": {"layout_id": "RIVERMARK_CITY", "base_seed": 2026079702, "scenario_cell_id": "G1T1", "forced_actions": 1, "policy_updates": 120, "steps_per_update": 80, "parallelism": 1, "retries": 0, "vram_strategy": "record GPU baseline; one Isaac process", "output_dir": str(ACTION)}, "checks": checks, "isaac_started": False, "long_rollout_started": False, "gate_status": "pass_city_only_c3_r8_g1t1_action00_default_preflight" if all(checks.values()) else "fail_city_only_c3_r8_g1t1_action00_default_preflight", "claim_boundary": "CPU-only preflight for one City-only G1T1 default replay. It is not a selector comparison, C3 training, true RL, QD, validation, blind, or generalization evidence."}
    _write_new(PREFLIGHT, payload)
    if not all(checks.values()):
        raise GateError(f"G1 action_00 preflight failed: {[name for name, value in checks.items() if not value]}")
    authorization = {"schema": "md_qd_swarm_t32_city_only_c3_r8_g1t1_action00_authorization_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "status": "authorized_exactly_one_city_only_c3_r8_g1t1_action00_default_replay", "authorization_id": "city_only_c3_seed2026079702_g1t1_action00_default_v1", "evidence_inputs": {"dispatch": _binding(DISPATCH), "discovery": _binding(DISCOVERY), "discovery_strict_audit": _binding(DISCOVERY_STRICT), "discovery_completion": _binding(DISCOVERY_COMPLETION), "preflight": _binding(PREFLIGHT), "command_plan": _binding(plan_path)}, "effective_execution": payload["execution"] | {"action_index": 0, "action_id": action_id, "candidate_set_hash": plan.get("candidate_set_hash"), "public_state_hash": plan.get("public_state_hash")}, "permissions": {"this_action00_default_replay": True, "discovery": False, "action01": False, "action02": False, "action03": False, "second_seed": False, "collection": False, "c3_training": False, "c4": False, "c5": False, "validation64": False, "blind128": False}, "stop_rule": "Exactly one invocation; any outcome consumes this authorization. No retry or downstream action is automatic.", "claim_boundary": "One City-only G1T1 default replay from episode start. It is not C3 training, true RL, QD, map-disjoint, validation, blind, or generalization authorization."}
    _write_new(AUTHORIZATION, authorization)
    _publish_authorized(registry, authorization)
    print(json.dumps({"preflight": _binding(PREFLIGHT), "authorization": _binding(AUTHORIZATION), "gate_status": payload["gate_status"]}, indent=2))
    return 0


def _authorized() -> dict[str, Any]:
    authorization, registry, status = _read(AUTHORIZATION), _read(REGISTRY), _read(STATUS)
    if authorization.get("status") != "authorized_exactly_one_city_only_c3_r8_g1t1_action00_default_replay" or dict(authorization.get("permissions") or {}).get("this_action00_default_replay") is not True:
        raise GateError("G1 action_00 authorization is absent or consumed")
    if dict(registry.get("current_permission") or {}).get("city_only_collection_first_block_g1t1_action00_default_forced_allowed_after_preflight") is not True or dict(status.get("current_permission") or {}).get("city_only_collection_first_block_g1t1_action00_default_forced_allowed_after_preflight") is not True:
        raise GateError("authority state does not allow G1 action_00")
    evidence = dict(authorization.get("evidence_inputs") or {})
    if not _same(dict(evidence.get("command_plan") or {}), ACTION / "c3_forced_return_command_plan.json") or not _same(dict(evidence.get("preflight") or {}), PREFLIGHT):
        raise GateError("G1 action_00 authorization evidence drifted")
    return authorization


def execute() -> int:
    _authorized()
    completed = subprocess.run(_command(command_only=False), cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    _write_new(LAUNCHER_LOG, {"schema": "md_qd_swarm_t32_city_only_c3_r8_g1t1_action00_launcher_log_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "returncode": completed.returncode, "stdout": completed.stdout, "stderr": completed.stderr, "isaac_started": True, "long_rollout_started": True})
    print(json.dumps({"authorization": _binding(AUTHORIZATION), "launcher_log": _binding(LAUNCHER_LOG), "returncode": completed.returncode, "output_dir": str(ACTION)}, indent=2))
    return completed.returncode


def finalize() -> int:
    authorization = _authorized()
    result_path, label_path = ACTION / "c3_forced_return_result.json", ACTION / "c3_closed_loop_label.json"
    execution_path, runtime_log, gate_path = ACTION / "c3_forced_return_execution_plan.json", ACTION / "c3_forced_return_runtime_stdout_stderr.log", ACTION / "gate_decision.json"
    required = (result_path, label_path, execution_path, runtime_log, gate_path, LAUNCHER_LOG)
    if any(not path.is_file() for path in required):
        raise GateError("G1 action_00 execution chain is incomplete")
    result, label, execution, gate = _read(result_path), _read(label_path), _read(execution_path), _read(gate_path)
    runtime_text = runtime_log.read_text(encoding="utf-8", errors="replace")
    action = dict(authorization.get("effective_execution") or {})
    weights = dict(label.get("return_weights") or {})
    checks = {
        "immutable_authorization_command_plan": _same(dict(execution.get("command_plan") or {}), ACTION / "c3_forced_return_command_plan.json") and execution.get("isaac_started") is True,
        "default_identity": result.get("status") == "pass_c3_forced_return" and result.get("candidate_action_id") == action.get("action_id") and int(result.get("action_index", -1)) == 0 and result.get("action_role") == "heuristic_default" and result.get("candidate_set_hash") == action.get("candidate_set_hash") and result.get("public_state_hash") == action.get("public_state_hash"),
        "strict_label_route_leakage": label.get("closed_loop_label_training_eligible") is True and label.get("route_executed") is True and bool(label.get("executed_route_hash")) and label.get("hidden_leakage") is False,
        "return_weight_boundaries": float(weights.get("qd_score", -1)) == 0.0 and float(weights.get("duplicate_coverage", -1)) == 0.0 and float(dict(result.get("f6_telemetry") or {}).get("weight_in_return", -1)) == 0.0 and float(dict(result.get("f9_stratum") or {}).get("weight_in_actor_features", -1)) == 0.0,
        "safety_and_clean_logs": gate.get("quality_safety_rejected") is not True and gate.get("safety_terminated") is not True and all(token not in runtime_text for token in ("Traceback (most recent call last)", "CUDA out of memory", "Segmentation fault", "PhysX ERROR", "NaN")),
    }
    score = float(label.get("score", 0.0))
    strict = {"schema": "md_qd_swarm_t32_city_only_c3_r8_g1t1_action00_strict_audit_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "authorization": _binding(AUTHORIZATION), "command_plan": _binding(ACTION / "c3_forced_return_command_plan.json"), "execution_plan": _binding(execution_path), "launcher_log": _binding(LAUNCHER_LOG), "runtime_stdout_stderr_log": _binding(runtime_log), "gate_decision": _binding(gate_path), "forced_result": _binding(result_path), "strict_closed_loop_label": _binding(label_path), "checks": checks, "realized_return": score, "failure_classification": "valid_default_strict_label" if all(checks.values()) else "execution_or_label_failure", "gate_status": "pass_city_only_c3_r8_g1t1_action00_default_forced_return" if all(checks.values()) else "fail_city_only_c3_r8_g1t1_action00_default_forced_return", "next_gate": "g1_action01_cpu_preflight_only" if all(checks.values()) else "blocked_failure_diagnosis_only", "claim_boundary": authorization["claim_boundary"]}
    _write_new(STRICT, strict)
    if not all(checks.values()):
        raise GateError(f"G1 action_00 strict audit failed: {[name for name, value in checks.items() if not value]}")
    completion = {"schema": "md_qd_swarm_t32_city_only_c3_r8_g1t1_action00_completion_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "authorization": _binding(AUTHORIZATION), "prelaunch_bindings": {name: _binding(Path(str(row.get("path") or ""))) for name, row in dict(authorization.get("evidence_inputs") or {}).items()}, "execution_bindings": {"execution_plan": _binding(execution_path), "runtime_log": _binding(runtime_log), "forced_result": _binding(result_path), "closed_loop_label": _binding(label_path), "strict_audit": _binding(STRICT)}, "checks": checks, "consumed_permissions": {key: False for key in authorization["permissions"]}, "realized_return": score, "isaac_started": True, "long_rollout_started": True, "gate_status": "pass_city_only_c3_r8_g1t1_action00_default_completion_reconciled", "next_gate": "g1_action01_cpu_preflight_only", "claim_boundary": authorization["claim_boundary"]}
    _write_new(COMPLETION, completion)
    registry, status = _read(REGISTRY), _read(STATUS)
    entry = dict(registry.get("city_only_c3_collection_first_block_g1t1") or {})
    entry.update({"status": "action00_default_forced_completed_authorization_consumed", "action00_completion": _binding(COMPLETION), "action00_strict_audit": _binding(STRICT), "action00_forced_result": _binding(result_path), "action00_closed_loop_label": _binding(label_path), "permissions": completion["consumed_permissions"]})
    registry["city_only_c3_collection_first_block_g1t1"] = entry
    permission = dict(registry.get("current_permission") or {})
    permission.update({"city_only_collection_first_block_g1t1_action00_default_forced_allowed_after_preflight": False, "city_only_collection_followup_forced_allowed_after_preflight": False, "c3_collection_allowed": False, "formal_training_allowed": False, "c4_allowed": False, "c5_allowed": False, "validation64_allowed": False, "blind128_allowed": False, "c3_reason": "r8 G1T1 action_00 completed with a strict default label. A separate G1 action_01 CPU preflight is required; no expansion or training is authorized."})
    registry["current_permission"] = permission
    _atomic_json(REGISTRY, registry)
    sources = dict(status.get("sources") or {})
    sources.update({"experiment_registry": _binding(REGISTRY), "city_only_c3_r8_g1t1_action00_completion": _binding(COMPLETION), "city_only_c3_r8_g1t1_action00_strict_audit": _binding(STRICT), "city_only_c3_r8_g1t1_action00_forced_result": _binding(result_path), "city_only_c3_r8_g1t1_action00_closed_loop_label": _binding(label_path)})
    status["sources"] = sources
    status["current_permission"] = permission
    binding = dict(status.get("c3_source_binding") or {})
    binding["registry_sha256"] = _sha(REGISTRY)
    status["c3_source_binding"] = binding
    stages = dict(status.get("stage_status") or {})
    stages["return_supervised_training"] = {"status": "city_only_r8_g1t1_action00_default_forced_completed_action01_preflight_required", "reason": permission["c3_reason"]}
    status["stage_status"] = stages
    status["one_sentence_status"] = "r8 City G1T1 action_00 default strict replay is complete; action_01 requires a separate CPU preflight."
    status["next_actions"] = ["Prepare one G1T1 action_01 runtime-opportunity replay; do not run it automatically from this completion."]
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    _atomic_text(STATUS_MD, "# T32 Current Status\n\nr8 `RIVERMARK_CITY`/seed `2026079702`/G1T1 `action_00` default replay completed a strict City-only return label. A separate `action_01` CPU preflight is required; no collection, C3 training, C4/C5, validation or blind phase is open.\n")
    print(json.dumps({"completion": _binding(COMPLETION), "strict_audit": _binding(STRICT), "realized_return": score, "gate_status": completion["gate_status"]}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "execute", "finalize"))
    args = parser.parse_args()
    return {"preflight": preflight, "execute": execute, "finalize": finalize}[args.mode]()


if __name__ == "__main__":
    raise SystemExit(main())
