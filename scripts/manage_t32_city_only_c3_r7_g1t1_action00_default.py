#!/usr/bin/env python3
"""Prepare, execute, and reconcile one City-only r7 G1T1 default replay.

This is intentionally a small, isolated manager.  It never reuses the G0
follow-up manager or its historical baseline paths.  The only executable row
is the heuristic default (action_00) from the completed G1 discovery.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import t32_city_only_c3_r7_g1t1_dispatch as g1_dispatch
from run_t32_c3_forced_return_label import validate_label_payload


PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
REGISTRY = PLAN / "EXPERIMENT_REGISTRY.yaml"
STATUS = PLAN / "CURRENT_STATUS.json"
STATUS_MD = PLAN / "CURRENT_STATUS.md"
AUTHORITY = PLAN / "T32_ACTIVE_DOCUMENT_AUTHORITY_2026-07-12.json"
ACTIVE_INDEX = PLAN / "ACTIVE_PLAN_SET_2026-07-12" / "00_INDEX_AND_AUTHORITY.md"
RUNNER = ROOT / "scripts" / "run_t32_c3_forced_return_label.py"
DISCOVERY_ROOT = ROOT / "paper_notes" / "t32_city_only_c3_r7_g1t1_discovery_v2_20260714"
DISPATCH = DISCOVERY_ROOT / "c3_city_only_r7_g1t1_discovery_dispatch.json"
JOB_ID = g1_dispatch.JOB_ID
JOB_ROOT = DISCOVERY_ROOT / "runs" / "seed2026079701" / "g1t1"
DISCOVERY = JOB_ROOT / "c3_candidate_discovery_result.json"
DISCOVERY_STRICT = DISCOVERY_ROOT / "c3_g1t1_discovery_strict_lineage_audit_v2.json"
DISCOVERY_COMPLETION = ROOT / "debug" / "t32_systemic_audit_20260713" / "city_only_c3_r7_g1t1_discovery_completion_v2.json"
ACTION_DIR = JOB_ROOT / "forced_returns" / "action_00"
DEBUG = ROOT / "debug" / "t32_systemic_audit_20260713"
REPLAY_CONTRACT = DEBUG / "city_only_c3_r7_g1t1_action00_replay_contract_v1.json"
CPU_SMOKE = DEBUG / "city_only_c3_r7_g1t1_action00_cpu_smoke_v1.json"
SOURCE_BINDING = DEBUG / "city_only_c3_r7_g1t1_action00_source_binding_v1.json"
SMOKE_FIELD = DEBUG / "city_only_c3_r7_g1t1_action00_smoke_field_audit_v1.json"
PREFLIGHT = DEBUG / "city_only_c3_r7_g1t1_action00_long_budget_preflight_v1.json"
AUTHORIZATION = PLAN / "T32_CITY_ONLY_C3_R7_G1T1_ACTION00_DEFAULT_FORCED_AUTHORIZATION_V1_2026-07-14.json"
STRICT_AUDIT = DEBUG / "city_only_c3_r7_g1t1_action00_strict_forced_audit_v1.json"
COMPLETION = DEBUG / "city_only_c3_r7_g1t1_action00_completion_v1.json"


class GateError(ValueError):
    """Raised for a closed or inconsistent one-action gate."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise GateError(f"expected JSON object: {path}")
    return value


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise GateError(f"missing artifact: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _same_path_sha(row: dict[str, Any], path: Path) -> bool:
    return (
        str(row.get("path") or "") == str(path.resolve())
        and str(row.get("sha256") or "") == _sha(path.resolve())
    )


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    path = path.resolve()
    if path.exists():
        raise GateError(f"refusing to overwrite immutable artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=path.parent, delete=False) as stream:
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


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    rendered = json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + "\n"
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(rendered)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _atomic_text(path: Path, content: str) -> None:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _gpu_baseline() -> dict[str, Any]:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return {"available": False, "reason": "nvidia-smi unavailable"}
    completed = subprocess.run(
        [executable, "--query-gpu=name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20,
    )
    return {"available": completed.returncode == 0, "returncode": completed.returncode, "stdout": completed.stdout.strip(), "stderr": completed.stderr.strip()}


def _code() -> dict[str, dict[str, Any]]:
    return {
        "c3_r7_g1t1_action00_default_manager": _binding(Path(__file__)),
        "c3_forced_return_runner": _binding(RUNNER),
        "c3_r7_g1t1_dispatch_contract": _binding(ROOT / "scripts" / "t32_city_only_c3_r7_g1t1_dispatch.py"),
        "c3_dispatch_loader": _binding(ROOT / "scripts" / "t32_c3_dispatch_loader.py"),
    }


def _inputs() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    manifest = g1_dispatch.validate(DISPATCH)
    discovery = _read(DISCOVERY)
    strict = _read(DISCOVERY_STRICT)
    rows = [dict(row) for row in list(discovery.get("selected_actions") or [])]
    if (
        discovery.get("status") != "pass_c3_candidate_discovery"
        or discovery.get("layout_id") != "RIVERMARK_CITY"
        or discovery.get("scenario_cell_id") != "G1T1"
        or int(discovery.get("base_seed", -1)) != 2026079701
        or len(rows) != 4
        or rows[0].get("role") != "heuristic_default"
        or strict.get("gate_status") != "pass_city_only_c3_r7_g1t1_discovery_strict_lineage_and_runtime_opportunity"
        or not _same_path_sha(dict(strict.get("discovery_result") or {}), DISCOVERY)
    ):
        raise GateError("completed G1 discovery is not a valid action_00 source")
    return manifest, discovery, rows[0]


def _preconditions() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    for path in (REPLAY_CONTRACT, CPU_SMOKE, SOURCE_BINDING, SMOKE_FIELD, PREFLIGHT, AUTHORIZATION, STRICT_AUDIT, COMPLETION):
        if path.exists():
            raise GateError(f"G1 action_00 immutable artifact already exists: {path}")
    if ACTION_DIR.exists() and any(ACTION_DIR.iterdir()):
        raise GateError("G1 action_00 output shard is not clean")
    registry, status = _read(REGISTRY), _read(STATUS)
    current, status_current = dict(registry.get("current_permission") or {}), dict(status.get("current_permission") or {})
    if current != status_current:
        raise GateError("registry/status permission drift")
    if (
        dict(registry.get("city_only_c3_r7_g1t1_discovery_v1") or {}).get("status")
        != "completed_g1t1_discovery_authorization_consumed"
        or dict(status.get("stage_status") or {}).get("return_supervised_training", {}).get("status")
        != "city_only_r7_g1t1_discovery_completed_action00_authorization_required"
        or current.get("city_only_c3_r7_seed2026079701_g1t1_discovery_allowed_after_preflight") is not False
        or current.get("c3_collection_allowed") is not False
        or current.get("formal_training_allowed") is not False
        or current.get("c4_allowed") is not False
        or current.get("c5_allowed") is not False
        or current.get("validation64_allowed") is not False
        or current.get("blind128_allowed") is not False
    ):
        raise GateError("G1 action_00 predecessor gate is absent or downstream drifted")
    return (*_inputs(), registry, status)


def prepare() -> int:
    manifest, discovery, action, registry, status = _preconditions()
    ACTION_DIR.mkdir(parents=True, exist_ok=False)
    command = [
        sys.executable, str(RUNNER), "--job-manifest", str(DISPATCH),
        "--discovery-result", str(DISCOVERY), "--action-index", "0",
        "--output-dir", str(ACTION_DIR), "--command-only",
    ]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if completed.returncode != 0:
        raise GateError(completed.stderr or completed.stdout or "action_00 command-only plan failed")
    command_plan = ACTION_DIR / "c3_forced_return_command_plan.json"
    plan = _read(command_plan)
    action_id = str(dict(action.get("action") or {}).get("action_id") or "")
    command_text = " ".join(str(value) for value in list(plan.get("e8g_command") or []))
    checks = {
        "g1_discovery_completed": _read(DISCOVERY_COMPLETION).get("gate_status") == "pass_city_only_c3_r7_g1t1_discovery_completed",
        "default_identity": plan.get("action_index") == 0 and plan.get("action_id") == action_id and plan.get("baseline_result") is None,
        "same_public_decision": plan.get("candidate_set_hash") == discovery.get("decision", {}).get("candidate_set_hash") and plan.get("public_state_hash") == discovery.get("decision", {}).get("public_state_hash") and plan.get("decision_context") == "runtime_retask" and int(plan.get("decision_update_index", -1)) == 24,
        "command_only_immutable": plan.get("command_only") is True and plan.get("gate_status") == "pass_c3_forced_return_command_only" and plan.get("replay_binding") is None and plan.get("isaac_started") is False,
        "u120_legacy_hover": "--policy-updates 120" in command_text and "--steps-per-update 80" in command_text and "legacy_hover_pd" in command_text,
        "output_isolation": ACTION_DIR.resolve().is_relative_to(JOB_ROOT.resolve()) and not str(ACTION_DIR.resolve()).lower().startswith("f:\\"),
        "downstream_closed": all(value is False for value in dict(manifest.get("permissions") or {}).values()),
    }
    replay_contract = {
        "schema": "md_qd_swarm_t32_city_only_c3_r7_g1t1_action00_replay_contract_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dispatch": {**_binding(DISPATCH), "payload_sha256": manifest.get("payload_sha256")},
        "discovery": _binding(DISCOVERY), "strict_discovery_audit": _binding(DISCOVERY_STRICT),
        "discovery_completion": _binding(DISCOVERY_COMPLETION), "command_plan": _binding(command_plan),
        "action": {"index": 0, "role": action.get("role"), "action_id": action_id, "candidate_set_hash": plan.get("candidate_set_hash"), "public_state_hash": plan.get("public_state_hash"), "decision_context": plan.get("decision_context"), "decision_update_index": plan.get("decision_update_index")},
        "runner": _binding(RUNNER), "checks": checks, "isaac_started": False, "long_rollout_started": False,
        "gate_status": "pass_city_only_c3_r7_g1t1_action00_replay_contract" if all(checks.values()) else "fail_city_only_c3_r7_g1t1_action00_replay_contract",
        "claim_boundary": "One unexecuted City-only default replay contract. It is not a C3 training, RL, QD, validation, blind, map-disjoint or generalization result.",
    }
    _write_new(REPLAY_CONTRACT, replay_contract)
    _write_new(CPU_SMOKE, {"schema": "md_qd_swarm_t32_city_only_c3_r7_g1t1_action00_cpu_smoke_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "replay_contract": _binding(REPLAY_CONTRACT), "command_plan": _binding(command_plan), "checks": checks, "isaac_started": False, "long_rollout_started": False, "gate_status": "pass_city_only_c3_r7_g1t1_action00_cpu_smoke" if all(checks.values()) else "fail_city_only_c3_r7_g1t1_action00_cpu_smoke", "claim_boundary": "CPU-only command-plan smoke; no forced replay has started."})
    code = _code()
    _write_new(SOURCE_BINDING, {"schema": "md_qd_swarm_t32_city_only_c3_r7_g1t1_action00_source_binding_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "current_code": code, "replay_contract": _binding(REPLAY_CONTRACT), "cpu_smoke": _binding(CPU_SMOKE), "checks": {"all_cpu_checks_pass": all(checks.values()), "runner_matches_command_plan": _same_path_sha(dict(plan.get("entrypoint") or {}), RUNNER)}, "isaac_started": False, "long_rollout_started": False, "gate_status": "pass_city_only_c3_r7_g1t1_action00_source_binding" if all(checks.values()) and _same_path_sha(dict(plan.get("entrypoint") or {}), RUNNER) else "fail_city_only_c3_r7_g1t1_action00_source_binding", "claim_boundary": "Current source binding only; no forced replay has started."})
    smoke = _read(CPU_SMOKE)
    source = _read(SOURCE_BINDING)
    _write_new(SMOKE_FIELD, {"schema": "md_qd_swarm_t32_city_only_c3_r7_g1t1_action00_smoke_field_audit_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "replay_contract": _binding(REPLAY_CONTRACT), "cpu_smoke": _binding(CPU_SMOKE), "source_binding": _binding(SOURCE_BINDING), "checks": {**checks, "cpu_smoke_pass": smoke.get("gate_status") == "pass_city_only_c3_r7_g1t1_action00_cpu_smoke", "source_binding_pass": source.get("gate_status") == "pass_city_only_c3_r7_g1t1_action00_source_binding"}, "isaac_started": False, "long_rollout_started": False, "gate_status": "pass_city_only_c3_r7_g1t1_action00_smoke_field" if smoke.get("gate_status") == "pass_city_only_c3_r7_g1t1_action00_cpu_smoke" and source.get("gate_status") == "pass_city_only_c3_r7_g1t1_action00_source_binding" else "fail_city_only_c3_r7_g1t1_action00_smoke_field", "claim_boundary": "CPU-only launch-field audit; no forced replay has started."})
    gpu = _gpu_baseline()
    preflight_checks = {**checks, "cpu_smoke": smoke.get("gate_status") == "pass_city_only_c3_r7_g1t1_action00_cpu_smoke", "source_binding": source.get("gate_status") == "pass_city_only_c3_r7_g1t1_action00_source_binding", "smoke_field": _read(SMOKE_FIELD).get("gate_status") == "pass_city_only_c3_r7_g1t1_action00_smoke_field", "gpu_baseline_available": gpu.get("available") is True}
    _write_new(PREFLIGHT, {"schema": "md_qd_swarm_t32_city_only_c3_r7_g1t1_action00_long_budget_preflight_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "replay_contract": _binding(REPLAY_CONTRACT), "command_plan": _binding(command_plan), "cpu_smoke": _binding(CPU_SMOKE), "source_binding": _binding(SOURCE_BINDING), "smoke_field_audit": _binding(SMOKE_FIELD), "gpu_baseline": gpu, "checks": preflight_checks, "launch_brief": {"rows": 1, "forced_actions": 1, "horizon": "U120 x 80 steps/update", "parallelism": 1, "maximum_retries": 0, "vram_strategy": "one Isaac process after GPU baseline; no concurrent lane", "expected_wall_clock_minutes": 8.0, "output_dir": str(ACTION_DIR)}, "isaac_started": False, "long_rollout_started": False, "gate_status": "pass_city_only_c3_r7_g1t1_action00_long_budget_preflight" if all(preflight_checks.values()) else "fail_city_only_c3_r7_g1t1_action00_long_budget_preflight", "claim_boundary": "Long-job launch integrity only; no forced replay has started."})
    if not all(preflight_checks.values()):
        raise GateError(f"G1 action_00 preflight failed: {[key for key, value in preflight_checks.items() if not value]}")
    inputs = {"replay_contract": _binding(REPLAY_CONTRACT), "command_plan": _binding(command_plan), "cpu_smoke": _binding(CPU_SMOKE), "source_binding": _binding(SOURCE_BINDING), "smoke_field_audit": _binding(SMOKE_FIELD), "long_budget_preflight": _binding(PREFLIGHT)}
    authorization = {"schema": "md_qd_swarm_t32_city_only_c3_r7_g1t1_action00_default_forced_authorization_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "status": "authorized_exactly_one_g1t1_action00_default_forced_replay", "authorization_id": "city_only_c3_r7_seed2026079701_g1t1_action00_default_v1", "evidence_inputs": inputs, "effective_execution": {"layout_id": "RIVERMARK_CITY", "base_seed": 2026079701, "scenario_cell_id": "G1T1", "action_index": 0, "action_role": "heuristic_default", "action_id": action_id, "candidate_set_hash": plan.get("candidate_set_hash"), "public_state_hash": plan.get("public_state_hash"), "policy_updates": 120, "steps_per_update": 80, "parallelism": 1, "maximum_retries": 0, "replay_mode": "replay_from_episode_start", "snapshot_clone": False, "output_dir": str(ACTION_DIR)}, "permissions": {"g1t1_action00_default_forced_replay": True, "discovery": False, "action01": False, "action02": False, "action03": False, "second_seed": False, "collection": False, "c3_training": False, "c4": False, "c5": False, "validation64": False, "blind128": False}, "stop_rule": "One invocation only. Any execution, route, return-label, safety, physics or runtime failure consumes this authorization; no retry or next action is automatic.", "claim_boundary": "One City-only G1T1 heuristic-default replay only. It is not C3 training, true RL, QD, validation, blind, map-disjoint, cross-map or generalization evidence."}
    _write_new(AUTHORIZATION, authorization)
    _publish_prepared(authorization, inputs, code)
    print(json.dumps({"authorization": _binding(AUTHORIZATION), "preflight": _binding(PREFLIGHT), "gate_status": "pass_city_only_c3_r7_g1t1_action00_ready"}, indent=2))
    return 0


def _publish_prepared(authorization: dict[str, Any], inputs: dict[str, Any], code: dict[str, dict[str, Any]]) -> None:
    registry, status = _read(REGISTRY), _read(STATUS)
    permissions = dict(registry.get("current_permission") or {})
    permissions.update({"city_only_c3_r7_seed2026079701_g1t1_action00_default_forced_allowed_after_preflight": True, "city_only_c3_r7_seed2026079701_g1t1_allowed": False, "city_only_c3_r7_second_seed_allowed": False, "c3_collection_allowed": False, "formal_training_allowed": False, "c4_allowed": False, "c5_allowed": False, "validation64_allowed": False, "blind128_allowed": False, "c3_reason": "Exactly one r7/G1T1 action_00 default replay is authorized after CPU gates. All non-default actions, seed expansion, collection and training remain closed."})
    registry["city_only_c3_r7_g1t1_action00_default_forced_v1"] = {"status": "preflight_passed_one_g1t1_action00_default_forced_authorized", "within_city_only": True, "map_disjoint": False, "authorization": _binding(AUTHORIZATION), "bindings": inputs, "permissions": dict(authorization["permissions"]), "claim_boundary": authorization["claim_boundary"]}
    registry["current_permission"] = permissions
    for section in ("frozen_code", "active_train_side_code"):
        values = dict(registry.get(section) or {}); values.update(code); registry[section] = values
    c3_binding = dict(registry.get("c3_source_binding") or {}); current_code = dict(c3_binding.get("current_code") or {}); current_code.update(code); c3_binding["current_code"] = current_code; c3_binding["city_only_r7_g1t1_action00"] = {"authorization": _binding(AUTHORIZATION), "command_plan": inputs["command_plan"], "long_budget_preflight": inputs["long_budget_preflight"], "gate_status": authorization["status"]}; registry["c3_source_binding"] = c3_binding
    authority = dict(registry.get("authority") or {}); authority.update({"active_document_authority": _binding(AUTHORITY), "active_execution_authority": _binding(ACTIVE_INDEX), "city_only_c3_r7_g1t1_action00_default_authorization": _binding(AUTHORIZATION)}); registry["authority"] = authority
    _atomic_json(REGISTRY, registry)
    sources = dict(status.get("sources") or {}); sources.update({"experiment_registry": _binding(REGISTRY), "city_only_c3_r7_g1t1_action00_default_authorization": _binding(AUTHORIZATION), "city_only_c3_r7_g1t1_action00_replay_contract": inputs["replay_contract"], "city_only_c3_r7_g1t1_action00_command_plan": inputs["command_plan"], "city_only_c3_r7_g1t1_action00_smoke_field_audit": inputs["smoke_field_audit"], "city_only_c3_r7_g1t1_action00_source_binding": inputs["source_binding"], "city_only_c3_r7_g1t1_action00_long_budget_preflight": inputs["long_budget_preflight"]}); status["sources"] = sources; status["current_permission"] = permissions
    status_binding = dict(status.get("c3_source_binding") or {}); status_binding["registry_sha256"] = _sha(REGISTRY); status_binding["current_code"] = current_code; status_binding["city_only_r7_g1t1_action00"] = c3_binding["city_only_r7_g1t1_action00"]; status["c3_source_binding"] = status_binding
    stages = dict(status.get("stage_status") or {}); stages["return_supervised_training"] = {"status": "city_only_r7_g1t1_action00_default_forced_authorized", "reason": "The completed G1 discovery admits exactly one default forced replay. Non-default actions, seed expansion, collection and training remain closed."}; status["stage_status"] = stages; status["one_sentence_status"] = "Exactly one r7 City G1T1 action_00 default forced replay is authorized after CPU preflight."; status["next_actions"] = ["Run exactly one G1T1 action_00 default replay, then reconcile its strict label before any non-default action."]; status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    _atomic_text(STATUS_MD, "# T32 Current Status\n\nExactly one r7 `RIVERMARK_CITY`/G1T1 `action_00` heuristic-default replay is authorized after CPU preflight. It is City-only and replay-from-episode-start; no non-default action, collection, C3 training, RL, QD, validation, blind, map-disjoint, or generalization phase is open.\n")


def execute() -> int:
    authorization, registry, status = _read(AUTHORIZATION), _read(REGISTRY), _read(STATUS)
    permission = "city_only_c3_r7_seed2026079701_g1t1_action00_default_forced_allowed_after_preflight"
    if authorization.get("status") != "authorized_exactly_one_g1t1_action00_default_forced_replay" or dict(authorization.get("permissions") or {}).get("g1t1_action00_default_forced_replay") is not True or dict(registry.get("current_permission") or {}).get(permission) is not True or dict(status.get("current_permission") or {}).get(permission) is not True:
        raise GateError("G1 action_00 is not currently authorized")
    command = [sys.executable, str(RUNNER), "--job-manifest", str(DISPATCH), "--discovery-result", str(DISCOVERY), "--action-index", "0", "--output-dir", str(ACTION_DIR)]
    return subprocess.run(command, cwd=ROOT).returncode


def reconcile() -> int:
    authorization = _read(AUTHORIZATION)
    command_plan, launch_record, execution_plan = (ACTION_DIR / "c3_forced_return_command_plan.json", ACTION_DIR / "c3_forced_return_launch_record.json", ACTION_DIR / "c3_forced_return_execution_plan.json")
    runtime_log, gate_path, result_path, label_path = (ACTION_DIR / "c3_forced_return_runtime_stdout_stderr.log", ACTION_DIR / "gate_decision.json", ACTION_DIR / "c3_forced_return_result.json", ACTION_DIR / "c3_closed_loop_label.json")
    result, label, gate = _read(result_path), _read(label_path), _read(gate_path)
    validate_label_payload(label)
    rows = [dict(row) for row in list(_read(DISCOVERY).get("selected_actions") or [])]
    action_id = str(dict(rows[0].get("action") or {}).get("action_id") or "")
    log = runtime_log.read_text(encoding="utf-8", errors="replace")
    checks = {"authorization_exact": authorization.get("status") == "authorized_exactly_one_g1t1_action00_default_forced_replay", "execution_chain": _read(execution_plan).get("command_only") is False and _same_path_sha(dict(_read(execution_plan).get("command_plan") or {}), command_plan), "identity": result.get("status") == "pass_c3_forced_return" and result.get("layout_id") == "RIVERMARK_CITY" and result.get("scenario_cell_id") == "G1T1" and int(result.get("base_seed", -1)) == 2026079701 and int(result.get("action_index", -1)) == 0 and result.get("action_role") == "heuristic_default" and result.get("candidate_action_id") == action_id, "decision_binding": result.get("candidate_set_hash") == "5145ae677c4517b8" and result.get("public_state_hash") == "af5607026245d4ef" and result.get("decision_context") == "runtime_retask" and int(result.get("decision_update_index", -1)) == 24, "strict_label": label.get("closed_loop_label_training_eligible") is True and label.get("route_executed") is True and label.get("hidden_leakage") is False and float(dict(label.get("return_weights") or {}).get("qd_score", -1.0)) == 0.0 and float(dict(label.get("return_weights") or {}).get("duplicate_coverage", -1.0)) == 0.0, "route_safety": bool(result.get("route_hash")) and bool(result.get("executed_route_hash")) and dict(result.get("rollout_metrics") or {}).get("safety_fail") is False and gate.get("quality_safety_rejected") is not True and gate.get("safety_terminated") is not True, "persistent_log_clean": all(token not in log for token in ("Traceback (most recent call last):", "Out of memory", "OOM", "PhysX ERROR", "Segmentation fault", "NaN"))}
    if not all(checks.values()):
        raise GateError(f"G1 action_00 strict reconciliation failed: {[key for key, value in checks.items() if not value]}")
    strict = {"schema": "md_qd_swarm_t32_city_only_c3_r7_g1t1_action00_strict_forced_audit_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "authorization": _binding(AUTHORIZATION), "command_plan": _binding(command_plan), "launch_record": _binding(launch_record), "execution_plan": _binding(execution_plan), "runtime_stdout_stderr_log": _binding(runtime_log), "gate_decision": _binding(gate_path), "forced_result": _binding(result_path), "closed_loop_label": _binding(label_path), "checks": checks, "failure_classification": "valid_default_baseline_execution", "gate_status": "pass_city_only_c3_r7_g1t1_action00_default_forced_return", "next_gate": "separate_action01_authorization_required", "claim_boundary": authorization["claim_boundary"]}
    _write_new(STRICT_AUDIT, strict)
    completion = {"schema": "md_qd_swarm_t32_city_only_c3_r7_g1t1_action00_completion_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "authorization": _binding(AUTHORIZATION), "strict_audit": _binding(STRICT_AUDIT), "forced_result": _binding(result_path), "closed_loop_label": _binding(label_path), "checks": checks, "execution_summary": {"confirmed_u120": dict(result.get("rollout_metrics") or {}).get("confirmed@U120"), "aurc_confirmed": dict(result.get("rollout_metrics") or {}).get("AURC-confirmed"), "realized_return_delta_vs_default": 0.0}, "consumed_permissions": {key: False for key in authorization["permissions"]}, "gate_status": "pass_city_only_c3_r7_g1t1_action00_default_forced_completed", "next_gate": "separate_g1t1_action01_authorization_required", "claim_boundary": authorization["claim_boundary"]}
    _write_new(COMPLETION, completion)
    _publish_completed(completion)
    print(json.dumps({"completion": _binding(COMPLETION), "strict_audit": _binding(STRICT_AUDIT), "gate_status": completion["gate_status"]}, indent=2))
    return 0


def _publish_completed(completion: dict[str, Any]) -> None:
    registry, status = _read(REGISTRY), _read(STATUS)
    entry = dict(registry.get("city_only_c3_r7_g1t1_action00_default_forced_v1") or {})
    if entry.get("status") != "preflight_passed_one_g1t1_action00_default_forced_authorized" or dict(entry.get("authorization") or {}) != _binding(AUTHORIZATION):
        raise GateError("registry no longer binds the exact G1 action_00 authorization")
    entry.update({"status": "completed_g1t1_action00_default_forced_authorization_consumed", "completion": _binding(COMPLETION), "strict_audit": _binding(STRICT_AUDIT), "permissions": dict(completion["consumed_permissions"]), "evidence_level": "within_city_single_default_strict_closed_loop_label", "claim_boundary": completion["claim_boundary"]})
    registry["city_only_c3_r7_g1t1_action00_default_forced_v1"] = entry
    permissions = dict(registry.get("current_permission") or {}); permissions.update({"city_only_c3_r7_seed2026079701_g1t1_action00_default_forced_allowed_after_preflight": False, "city_only_c3_r7_seed2026079701_g1t1_allowed": False, "city_only_c3_r7_second_seed_allowed": False, "c3_collection_allowed": False, "formal_training_allowed": False, "c4_allowed": False, "c5_allowed": False, "validation64_allowed": False, "blind128_allowed": False, "c3_reason": "r7 G1T1 action_00 completed with a strict default label. Its authority is consumed; non-default actions, seed expansion, collection and training remain closed pending a separate action_01 authorization."}); registry["current_permission"] = permissions
    binding = dict(registry.get("c3_source_binding") or {}); binding["city_only_r7_g1t1_action00_completion"] = {"completion": _binding(COMPLETION), "strict_audit": _binding(STRICT_AUDIT), "forced_result": _binding(ACTION_DIR / "c3_forced_return_result.json"), "closed_loop_label": _binding(ACTION_DIR / "c3_closed_loop_label.json"), "gate_status": completion["gate_status"]}; registry["c3_source_binding"] = binding
    _atomic_json(REGISTRY, registry)
    sources = dict(status.get("sources") or {}); sources.update({"experiment_registry": _binding(REGISTRY), "city_only_c3_r7_g1t1_action00_completion": _binding(COMPLETION), "city_only_c3_r7_g1t1_action00_strict_audit": _binding(STRICT_AUDIT), "city_only_c3_r7_g1t1_action00_forced_result": _binding(ACTION_DIR / "c3_forced_return_result.json"), "city_only_c3_r7_g1t1_action00_closed_loop_label": _binding(ACTION_DIR / "c3_closed_loop_label.json")}); status["sources"] = sources; status["current_permission"] = permissions
    status_binding = dict(status.get("c3_source_binding") or {}); status_binding["registry_sha256"] = _sha(REGISTRY); status_binding["city_only_r7_g1t1_action00_completion"] = binding["city_only_r7_g1t1_action00_completion"]; status["c3_source_binding"] = status_binding
    stages = dict(status.get("stage_status") or {}); stages["return_supervised_training"] = {"status": "city_only_r7_g1t1_action00_default_forced_completed", "reason": "One G1T1 strict default replay completed; the authority is consumed and a distinct action_01 authorization is required before any non-default replay."}; status["stage_status"] = stages; status["one_sentence_status"] = "r7 City G1T1 action_00 strict default replay is complete and its authority is consumed."; status["next_actions"] = ["Construct and audit one separate G1T1 action_01 runtime-opportunity authorization; do not run any other action, seed, collection or training."]; status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    _atomic_text(STATUS_MD, "# T32 Current Status\n\nr7 `RIVERMARK_CITY`/G1T1 `action_00` completed a strict City-only replay-from-episode-start default label and consumed its authorization. No non-default replay, collection, C3 training, RL, QD, validation, blind, map-disjoint, or generalization phase is open; a separate action_01 authorization is required.\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "execute", "reconcile"))
    args = parser.parse_args()
    return {"prepare": prepare, "execute": execute, "reconcile": reconcile}[args.mode]()


if __name__ == "__main__":
    raise SystemExit(main())
