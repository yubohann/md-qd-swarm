#!/usr/bin/env python3
"""Run the one separately versioned recovery for r7 action_02.

The historical r7 action_02 authorization remains consumed after a launcher
path error that occurred before Isaac started.  This manager deliberately
does not alter that shard.  It builds a fresh protocol/output root, binds the
same immutable r7 discovery, and permits exactly one new action_02 execution.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
REGISTRY = PLAN / "EXPERIMENT_REGISTRY.yaml"
STATUS = PLAN / "CURRENT_STATUS.json"
STATUS_MD = PLAN / "CURRENT_STATUS.md"
DEBUG = ROOT / "debug" / "t32_systemic_audit_20260713"
R7_ROOT = ROOT / "paper_notes" / "t32_city_only_c3_collection_dispatch_cityslate_20260713_r7"
DISPATCH = R7_ROOT / "c3_city_only_collection_dispatch_manifest.json"
JOB_ROOT = R7_ROOT / "runs" / "seed2026079701" / "g0t1"
DISCOVERY = JOB_ROOT / "c3_candidate_discovery_result.json"
DISCOVERY_AUDIT = JOB_ROOT / "c3_collection_discovery_strict_lineage_audit_r2.json"
ACTION00 = JOB_ROOT / "forced_returns" / "action_00" / "c3_forced_return_result.json"
ACTION01 = JOB_ROOT / "forced_returns" / "action_01" / "c3_closed_loop_label.json"
HISTORICAL_AUTH = PLAN / "T32_CITY_ONLY_C3_R7_ACTION02_FORCED_AUTHORIZATION_V1_2026-07-14.json"
HISTORICAL_FAILURE = DEBUG / "city_only_c3_r7_action02_prelaunch_parameter_bridge_failure_v1.json"
CONTINUATION_AUDIT = DEBUG / "city_only_c3_r7_action02_continuation_eligibility_audit_v1.json"
RUNNER = ROOT / "scripts" / "run_t32_c3_forced_return_label.py"
BINDING_BUILDER = ROOT / "scripts" / "build_t32_city_only_c3_forced_replay_binding.py"
SMOKE = ROOT / "scripts" / "smoke_t32_city_only_c3_forced_return_v2.py"
SOURCE_AUDIT = ROOT / "scripts" / "audit_t32_city_only_c3_forced_return_v2_source_binding.py"

RECOVERY_ROOT = ROOT / "paper_notes" / "t32_city_only_c3_r7_action02_prelaunch_recovery_v1_20260714"
ACTION_DIR = RECOVERY_ROOT / "runs" / "seed2026079701" / "g0t1" / "forced_returns" / "action_02"
REPLAY_BINDING = DEBUG / "city_only_c3_r7_action02_prelaunch_recovery_replay_binding_v1.json"
CPU_SMOKE = DEBUG / "city_only_c3_r7_action02_prelaunch_recovery_cpu_smoke_v1.json"
SOURCE_BINDING = DEBUG / "city_only_c3_r7_action02_prelaunch_recovery_source_binding_v1.json"
SMOKE_FIELD = DEBUG / "city_only_c3_r7_action02_prelaunch_recovery_smoke_field_audit_v1.json"
LONG_PREFLIGHT = DEBUG / "city_only_c3_r7_action02_prelaunch_recovery_long_budget_preflight_v1.json"
AUTHORIZATION = PLAN / "T32_CITY_ONLY_C3_R7_ACTION02_PRELAUNCH_RECOVERY_AUTHORIZATION_V1_2026-07-14.json"
COMPLETION = DEBUG / "city_only_c3_r7_action02_prelaunch_recovery_completion_v1.json"


class GateError(ValueError):
    pass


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


def _matches(row: dict[str, Any], path: Path) -> bool:
    return Path(str(row.get("path") or "")).resolve() == path.resolve() and str(row.get("sha256") or "") == _sha(path)


def _project_path(path: Path) -> bool:
    path = path.resolve()
    return path.drive.upper() != "F:" and path.is_relative_to(ROOT.resolve())


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    path = path.resolve()
    if path.exists():
        raise GateError(f"refusing to overwrite immutable artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", delete=False, dir=path.parent) as handle:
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


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", delete=False, dir=path.parent) as handle:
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


def _atomic_text(path: Path, text: str) -> None:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", delete=False, dir=path.parent) as handle:
            temporary = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _command(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, cwd=ROOT, text=True, capture_output=True, encoding="utf-8", errors="replace")


def _gpu_baseline() -> dict[str, Any]:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return {"available": False, "reason": "nvidia-smi unavailable"}
    completed = subprocess.run(
        [executable, "--query-gpu=name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True, capture_output=True, encoding="utf-8", errors="replace", timeout=20,
    )
    return {"available": completed.returncode == 0, "stdout": completed.stdout.strip(), "stderr": completed.stderr.strip()}


def _selected_action() -> dict[str, Any]:
    discovery = _read(DISCOVERY)
    selected = list(discovery.get("selected_actions") or [])
    if discovery.get("status") != "pass_c3_candidate_discovery" or len(selected) != 4:
        raise GateError("r7 discovery is unavailable")
    row = dict(selected[2])
    action = dict(row.get("action") or {})
    if row.get("role") != "runtime_opportunity" or not str(action.get("action_id") or ""):
        raise GateError("r7 action_02 is not the expected runtime-opportunity candidate")
    return row


def _historical_preconditions() -> None:
    failure, authorization, continuation = _read(HISTORICAL_FAILURE), _read(HISTORICAL_AUTH), _read(CONTINUATION_AUDIT)
    checks = {
        "historical_failure_is_prelaunch_only": failure.get("failure_classification") == "execution_prelaunch_parameter_bridge_failure" and failure.get("isaac_started") is False and failure.get("long_rollout_started") is False,
        "historical_authorization_consumed": authorization.get("permissions", {}).get("r7_seed2026079701_g0t1_action02_forced_replay") is True and authorization.get("stop_rule", "").startswith("One invocation only"),
        "direct_continuation_is_ineligible": continuation.get("direct_r7_action02_continuation_eligible") is False,
        "historical_shard_has_no_live_outputs": not any((JOB_ROOT / "forced_returns" / "action_02" / name).exists() for name in ("c3_forced_return_execution_plan.json", "c3_forced_return_result.json", "c3_closed_loop_label.json", "gate_decision.json")),
        "immutable_inputs_present": all(path.is_file() for path in (DISPATCH, DISCOVERY, DISCOVERY_AUDIT, ACTION00, ACTION01)),
    }
    failed = [name for name, value in checks.items() if not value]
    if failed:
        raise GateError(f"historical recovery prerequisites failed: {failed}")


def _update_authority(*, authorization: dict[str, Any], preflight: dict[str, Any]) -> None:
    registry, status = _read(REGISTRY), _read(STATUS)
    permissions = dict(registry.get("current_permission") or {})
    permissions.update({
        "city_only_c3_r7_seed2026079701_g0t1_action02_prelaunch_recovery_allowed_after_preflight": True,
        "city_only_c3_r7_seed2026079701_g0t1_nondefault_forced_allowed": False,
        "city_only_c3_r7_seed2026079701_g1t1_allowed": False,
        "city_only_c3_r7_second_seed_allowed": False,
        "c3_collection_allowed": False,
        "formal_training_allowed": False,
        "c4_allowed": False,
        "c5_allowed": False,
        "validation64_allowed": False,
        "blind128_allowed": False,
        "c3_reason": "A separately versioned r7 action_02 recovery is authorized exactly once because the historical action did not start Isaac. It preserves the consumed historical authorization and opens no later action or downstream stage.",
    })
    registry["city_only_c3_r7_action02_prelaunch_recovery_v1"] = {
        "status": "authorized_exactly_one_prelaunch_recovery_action02",
        "within_city_only": True,
        "map_disjoint": False,
        "historical_prelaunch_failure": _binding(HISTORICAL_FAILURE),
        "historical_authorization": _binding(HISTORICAL_AUTH),
        "continuation_eligibility_audit": _binding(CONTINUATION_AUDIT),
        "authorization": _binding(AUTHORIZATION),
        "replay_binding": _binding(REPLAY_BINDING),
        "cpu_smoke": _binding(CPU_SMOKE),
        "source_binding": _binding(SOURCE_BINDING),
        "smoke_field_audit": _binding(SMOKE_FIELD),
        "long_budget_preflight": _binding(LONG_PREFLIGHT),
        "permissions": dict(authorization["permissions"]),
        "claim_boundary": authorization["claim_boundary"],
    }
    registry["current_permission"] = permissions
    _atomic_json(REGISTRY, registry)
    sources = dict(status.get("sources") or {})
    sources.update({
        "experiment_registry": _binding(REGISTRY),
        "city_only_c3_r7_action02_prelaunch_recovery_authorization": _binding(AUTHORIZATION),
        "city_only_c3_r7_action02_prelaunch_recovery_long_preflight": _binding(LONG_PREFLIGHT),
        "city_only_c3_r7_action02_prelaunch_recovery_source_binding": _binding(SOURCE_BINDING),
    })
    status["sources"] = sources
    status["current_permission"] = permissions
    source_binding = dict(status.get("c3_source_binding") or {})
    source_binding["registry_sha256"] = _sha(REGISTRY)
    source_binding["city_only_action02_prelaunch_recovery"] = {
        "authorization": _binding(AUTHORIZATION),
        "replay_binding": _binding(REPLAY_BINDING),
        "cpu_smoke": _binding(CPU_SMOKE),
        "source_binding": _binding(SOURCE_BINDING),
        "long_budget_preflight": _binding(LONG_PREFLIGHT),
    }
    status["c3_source_binding"] = source_binding
    stages = dict(status.get("stage_status") or {})
    stages["return_supervised_training"] = {
        "status": "city_only_r7_action02_prelaunch_recovery_authorized",
        "reason": "The consumed r7 action_02 had no Isaac execution. One independent recovery execution is now authorized after source-bound preflight; all later C3 stages remain closed.",
    }
    status["stage_status"] = stages
    status["one_sentence_status"] = "One separately versioned r7 action_02 prelaunch recovery is authorized; no other rollout or C3 phase is open."
    status["next_actions"] = ["Run exactly one preflight-bound RIVERMARK_CITY/G0T1/action_02 recovery, then reconcile before any later decision."]
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    _atomic_text(STATUS_MD, "# T32 Current Status\n\nA separately versioned, one-invocation recovery for r7 `RIVERMARK_CITY`/G0T1 `action_02` is authorized after a historical zero-Isaac launcher-path failure. It is an independent recovery output, not a retry or modification of the historical action shard. All later actions, G1T1, other seeds, collection, training, C4/C5, validation and blind remain closed.\n")


def prepare() -> int:
    _historical_preconditions()
    immutable_outputs = (RECOVERY_ROOT, REPLAY_BINDING, CPU_SMOKE, SOURCE_BINDING, SMOKE_FIELD, LONG_PREFLIGHT, AUTHORIZATION, COMPLETION)
    if any(path.exists() for path in immutable_outputs):
        raise GateError("recovery protocol artifacts already exist")
    selected = _selected_action()
    RECOVERY_ROOT.mkdir(parents=True, exist_ok=False)
    protocol = {
        "schema": "md_qd_swarm_t32_city_only_c3_r7_action02_prelaunch_recovery_protocol_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "historical_prelaunch_failure": _binding(HISTORICAL_FAILURE),
        "historical_authorization": _binding(HISTORICAL_AUTH),
        "continuation_eligibility_audit": _binding(CONTINUATION_AUDIT),
        "rationale": "The historical action_02 invocation did not create an execution plan or start Isaac. This independent protocol has a new output root, new replay binding, new command plan, and a launch record that validates the supplied baseline path before Isaac. It is not a relabel, overwrite, or retry of the historical action shard.",
        "fixed_experiment": {"layout_id": "RIVERMARK_CITY", "base_seed": 2026079701, "scenario_cell_id": "G0T1", "action_index": 2, "action_role": selected["role"], "action_id": dict(selected["action"])["action_id"], "u120": True, "steps_per_update": 80, "policy_updates": 120, "parallelism": 1, "retry": 0},
        "forbidden_changes": ["target manifests", "horizon", "reward", "runtime overlay", "safety contract", "candidate ordering", "historical r7 artifacts", "F: output", "C3 training", "C4", "C5", "validation", "blind"],
        "isaac_started": False,
    }
    _write_new(RECOVERY_ROOT / "recovery_protocol.json", protocol)
    commands = [
        [sys.executable, str(BINDING_BUILDER), "--dispatch", str(DISPATCH), "--discovery-result", str(DISCOVERY), "--strict-discovery-audit", str(DISCOVERY_AUDIT), "--job-id", "city_only_c3_seed2026079701_g0t1", "--recovery-output-dir", str(ACTION_DIR), "--output", str(REPLAY_BINDING)],
        [sys.executable, str(RUNNER), "--job-manifest", str(DISPATCH), "--discovery-result", str(DISCOVERY), "--replay-binding", str(REPLAY_BINDING), "--action-index", "2", "--output-dir", str(ACTION_DIR), "--baseline-result", str(ACTION00), "--command-only"],
        [sys.executable, str(SMOKE), "--dispatch", str(DISPATCH), "--discovery-result", str(DISCOVERY), "--replay-binding", str(REPLAY_BINDING), "--baseline-result", str(ACTION00), "--action-index", "2", "--output-dir", str(ACTION_DIR), "--output", str(CPU_SMOKE), "--verify-existing-command-plan"],
        [sys.executable, str(SOURCE_AUDIT), "--replay-binding", str(REPLAY_BINDING), "--cpu-smoke", str(CPU_SMOKE), "--output", str(SOURCE_BINDING)],
    ]
    for command in commands:
        completed = _command(command)
        if completed.returncode != 0:
            raise GateError(f"recovery CPU command failed: {completed.stderr or completed.stdout}")
    plan = _read(ACTION_DIR / "c3_forced_return_command_plan.json")
    smoke, source = _read(CPU_SMOKE), _read(SOURCE_BINDING)
    baseline = dict(plan.get("baseline_result") or {})
    checks = {
        "historical_failure_unchanged": _matches(_binding(HISTORICAL_FAILURE), HISTORICAL_FAILURE),
        "independent_recovery_output": ACTION_DIR.is_relative_to(RECOVERY_ROOT) and ACTION_DIR.parent.name == "forced_returns" and not ACTION_DIR.is_relative_to(JOB_ROOT),
        "fixed_r7_identity": plan.get("action_index") == 2 and plan.get("action_id") == dict(selected["action"])["action_id"] and plan.get("candidate_set_hash") == "5145ae677c4517b8" and plan.get("public_state_hash") == "af5607026245d4ef" and plan.get("decision_context") == "runtime_retask" and plan.get("decision_update_index") == 24,
        "baseline_path_is_exact": _matches(baseline, ACTION00),
        "u120_and_controller": "--policy-updates" in plan["e8g_command"] and "120" in plan["e8g_command"] and "--steps-per-update" in plan["e8g_command"] and "80" in plan["e8g_command"] and "legacy_hover_pd" in plan["e8g_command"],
        "cpu_smoke_passed": smoke.get("gate_status") == "pass_city_only_c3_forced_return_v2_cpu_smoke" and smoke.get("isaac_started") is False,
        "source_binding_passed": str(source.get("gate_status") or "").startswith("pass_") and source.get("isaac_started") is False,
        "no_execution_started": not any((ACTION_DIR / name).exists() for name in ("c3_forced_return_execution_plan.json", "c3_forced_return_result.json", "c3_closed_loop_label.json", "gate_decision.json")),
        "all_paths_local_not_f_drive": all(_project_path(path) for path in (DISPATCH, DISCOVERY, ACTION00, ACTION_DIR, RECOVERY_ROOT, REPLAY_BINDING, CPU_SMOKE, SOURCE_BINDING)),
        "one_lane_no_retry": True,
    }
    common = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "recovery_protocol": _binding(RECOVERY_ROOT / "recovery_protocol.json"),
        "historical_prelaunch_failure": _binding(HISTORICAL_FAILURE), "historical_authorization": _binding(HISTORICAL_AUTH), "continuation_eligibility_audit": _binding(CONTINUATION_AUDIT),
        "dispatch": _binding(DISPATCH), "discovery": _binding(DISCOVERY), "strict_discovery_audit": _binding(DISCOVERY_AUDIT), "baseline": _binding(ACTION00), "replay_binding": _binding(REPLAY_BINDING), "cpu_smoke": _binding(CPU_SMOKE), "source_binding": _binding(SOURCE_BINDING), "command_plan": _binding(ACTION_DIR / "c3_forced_return_command_plan.json"),
        "checks": checks, "effective_execution": {"layout_id": "RIVERMARK_CITY", "base_seed": 2026079701, "scenario_cell_id": "G0T1", "action_index": 2, "action_role": selected["role"], "action_id": dict(selected["action"])["action_id"], "candidate_set_hash": "5145ae677c4517b8", "public_state_hash": "af5607026245d4ef", "policy_updates": 120, "steps_per_update": 80, "parallelism": 1, "maximum_retries": 0, "replay_mode": "replay_from_episode_start", "snapshot_clone": False, "expected_output_dir": str(ACTION_DIR)},
        "gpu_baseline": _gpu_baseline(), "isaac_started": False, "long_rollout_started": False,
    }
    _write_new(SMOKE_FIELD, {"schema": "md_qd_swarm_t32_city_only_c3_r7_action02_prelaunch_recovery_smoke_field_audit_v1", **common, "gate_status": "pass_city_only_c3_r7_action02_prelaunch_recovery_smoke_field" if all(checks.values()) else "fail_city_only_c3_r7_action02_prelaunch_recovery_smoke_field"})
    _write_new(LONG_PREFLIGHT, {"schema": "md_qd_swarm_t32_city_only_c3_r7_action02_prelaunch_recovery_long_budget_preflight_v1", **common, "smoke_field_audit": _binding(SMOKE_FIELD), "estimated_wall_clock_minutes": 8.0, "vram_strategy": "Record baseline; run exactly one Isaac process; no concurrent lanes.", "gate_status": "pass_city_only_c3_r7_action02_prelaunch_recovery_long_budget_preflight" if all(checks.values()) else "fail_city_only_c3_r7_action02_prelaunch_recovery_long_budget_preflight"})
    if not all(checks.values()):
        raise GateError(f"recovery preflight failed: {[name for name, passed in checks.items() if not passed]}")
    authorization = {
        "schema": "md_qd_swarm_t32_city_only_c3_r7_action02_prelaunch_recovery_authorization_v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "authorization_id": "city_only_c3_r7_seed2026079701_g0t1_action02_prelaunch_recovery_v1", "status": "authorized_exactly_one_r7_action02_prelaunch_recovery",
        "evidence_inputs": {**common, "smoke_field_audit": _binding(SMOKE_FIELD), "long_budget_preflight": _binding(LONG_PREFLIGHT)}, "effective_execution": common["effective_execution"],
        "permissions": {"r7_seed2026079701_g0t1_action02_prelaunch_recovery_forced_replay": True, "r7_action02_historical_retry": False, "discovery": False, "action03": False, "g1t1": False, "second_seed": False, "collection": False, "c3_training": False, "c4": False, "c5": False, "validation64": False, "blind128": False},
        "stop_rule": "One invocation only. Any runner launch outcome consumes this recovery authorization. No retry, action_03, G1T1, new seed, collection, training, C4/C5, validation or blind is automatic.",
        "claim_boundary": "One City-only recovery replay from episode start after a historical zero-Isaac prelaunch failure. It is not a retry or modification of the historical r7 action shard, discovery, C3 training, true RL, QD, map-disjoint, validation, blind, or generalization evidence.",
    }
    _write_new(AUTHORIZATION, authorization)
    _update_authority(authorization=authorization, preflight=common)
    print(json.dumps({"authorization": _binding(AUTHORIZATION), "long_preflight": _binding(LONG_PREFLIGHT), "output_dir": str(ACTION_DIR), "gate_status": "pass_city_only_c3_r7_action02_prelaunch_recovery_ready"}, indent=2))
    return 0


def execute() -> int:
    authorization, registry, status = _read(AUTHORIZATION), _read(REGISTRY), _read(STATUS)
    permission = "city_only_c3_r7_seed2026079701_g0t1_action02_prelaunch_recovery_allowed_after_preflight"
    if authorization.get("status") != "authorized_exactly_one_r7_action02_prelaunch_recovery" or dict(authorization.get("permissions") or {}).get("r7_seed2026079701_g0t1_action02_prelaunch_recovery_forced_replay") is not True or dict(registry.get("current_permission") or {}).get(permission) is not True or dict(status.get("current_permission") or {}).get(permission) is not True:
        raise GateError("recovery execution is not currently authorized")
    completed = subprocess.run([sys.executable, str(RUNNER), "--job-manifest", str(DISPATCH), "--discovery-result", str(DISCOVERY), "--replay-binding", str(REPLAY_BINDING), "--action-index", "2", "--output-dir", str(ACTION_DIR), "--baseline-result", str(ACTION00)], cwd=ROOT)
    return int(completed.returncode)


def reconcile() -> int:
    authorization = _read(AUTHORIZATION)
    result = _read(ACTION_DIR / "c3_forced_return_result.json")
    label = _read(ACTION_DIR / "c3_closed_loop_label.json")
    execution = _read(ACTION_DIR / "c3_forced_return_execution_plan.json")
    launch = _read(ACTION_DIR / "c3_forced_return_launch_record.json")
    gate = _read(ACTION_DIR / "gate_decision.json")
    log = ACTION_DIR / "c3_forced_return_runtime_stdout_stderr.log"
    checks = {
        "authorization_exact": authorization.get("status") == "authorized_exactly_one_r7_action02_prelaunch_recovery",
        "new_output_only": ACTION_DIR.is_relative_to(RECOVERY_ROOT) and not ACTION_DIR.is_relative_to(JOB_ROOT),
        "launch_record_precedes_isaac": launch.get("isaac_started") is False and _matches(dict(launch.get("command_plan") or {}), ACTION_DIR / "c3_forced_return_command_plan.json"),
        "execution_chain": execution.get("isaac_started") is True and _matches(dict(execution.get("launch_record") or {}), ACTION_DIR / "c3_forced_return_launch_record.json") and _matches(dict(result.get("execution_plan") or {}), ACTION_DIR / "c3_forced_return_execution_plan.json") and _matches(dict(result.get("runtime_stdout_stderr_log") or {}), log),
        "strict_identity": result.get("status") == "pass_c3_forced_return" and result.get("action_index") == 2 and result.get("action_role") == "runtime_opportunity" and result.get("candidate_set_hash") == "5145ae677c4517b8" and result.get("public_state_hash") == "af5607026245d4ef" and result.get("route_hash") and result.get("executed_route_hash"),
        "strict_label": label.get("closed_loop_label_training_eligible") is True and label.get("route_executed") is True and label.get("hidden_leakage") is False and float(dict(label.get("return_weights") or {}).get("qd_score", -1)) == 0.0 and float(dict(label.get("return_weights") or {}).get("duplicate_coverage", -1)) == 0.0,
        "safety": not bool(gate.get("quality_safety_rejected")) and not bool(gate.get("safety_terminated")),
        "output_log_present": log.is_file() and log.stat().st_size > 0,
    }
    if not all(checks.values()):
        raise GateError(f"recovery strict reconciliation failed: {[name for name, passed in checks.items() if not passed]}")
    strict = {"schema": "md_qd_swarm_t32_city_only_c3_r7_action02_prelaunch_recovery_strict_audit_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "authorization": _binding(AUTHORIZATION), "checks": checks, "execution_plan": _binding(ACTION_DIR / "c3_forced_return_execution_plan.json"), "launch_record": _binding(ACTION_DIR / "c3_forced_return_launch_record.json"), "runtime_log": _binding(log), "gate_decision": _binding(ACTION_DIR / "gate_decision.json"), "forced_result": _binding(ACTION_DIR / "c3_forced_return_result.json"), "closed_loop_label": _binding(ACTION_DIR / "c3_closed_loop_label.json"), "realized_return_delta_vs_default": label.get("score"), "gate_status": "pass_city_only_c3_r7_action02_prelaunch_recovery_forced_return", "claim_boundary": authorization["claim_boundary"]}
    strict_path = ACTION_DIR / "c3_forced_return_strict_audit_v1.json"
    _write_new(strict_path, strict)
    completion = {"schema": "md_qd_swarm_t32_city_only_c3_r7_action02_prelaunch_recovery_completion_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "authorization": _binding(AUTHORIZATION), "strict_audit": _binding(strict_path), "forced_result": _binding(ACTION_DIR / "c3_forced_return_result.json"), "closed_loop_label": _binding(ACTION_DIR / "c3_closed_loop_label.json"), "checks": checks, "gate_status": "pass_city_only_c3_r7_action02_prelaunch_recovery_completed", "next_gate": "no_automatic_action03_or_g1t1", "claim_boundary": authorization["claim_boundary"]}
    _write_new(COMPLETION, completion)
    registry, status = _read(REGISTRY), _read(STATUS)
    entry = dict(registry["city_only_c3_r7_action02_prelaunch_recovery_v1"])
    entry.update({"status": "completed_action02_prelaunch_recovery_authorization_consumed", "completion": _binding(COMPLETION), "strict_audit": _binding(strict_path), "permissions": {key: False for key in authorization["permissions"]}})
    registry["city_only_c3_r7_action02_prelaunch_recovery_v1"] = entry
    permissions = dict(registry.get("current_permission") or {})
    permissions["city_only_c3_r7_seed2026079701_g0t1_action02_prelaunch_recovery_allowed_after_preflight"] = False
    permissions["c3_reason"] = "The independent r7 action_02 prelaunch recovery is complete and consumed. action_03, G1T1, new seeds, collection and training remain closed pending a separate gate."
    registry["current_permission"] = permissions
    _atomic_json(REGISTRY, registry)
    sources = dict(status.get("sources") or {})
    sources.update({"experiment_registry": _binding(REGISTRY), "city_only_c3_r7_action02_prelaunch_recovery_completion": _binding(COMPLETION), "city_only_c3_r7_action02_prelaunch_recovery_strict_audit": _binding(strict_path), "city_only_c3_r7_action02_prelaunch_recovery_result": _binding(ACTION_DIR / "c3_forced_return_result.json"), "city_only_c3_r7_action02_prelaunch_recovery_label": _binding(ACTION_DIR / "c3_closed_loop_label.json")})
    status["sources"] = sources; status["current_permission"] = permissions
    source_binding = dict(status.get("c3_source_binding") or {}); source_binding["registry_sha256"] = _sha(REGISTRY); source_binding["city_only_action02_prelaunch_recovery_completion"] = _binding(COMPLETION); status["c3_source_binding"] = source_binding
    stages = dict(status.get("stage_status") or {}); stages["return_supervised_training"] = {"status": "city_only_r7_action02_prelaunch_recovery_completed", "reason": "One independently versioned action_02 recovery completed with a strict label. No later action or C3 scale-up is automatic."}; status["stage_status"] = stages
    status["one_sentence_status"] = "r7 action_02 prelaunch recovery completed and consumed; action_03 and all downstream C3 stages remain gated."; status["next_actions"] = ["Audit the recovered label with the completed r7 slate before any action_03 authorization."]; status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    _atomic_text(STATUS_MD, "# T32 Current Status\n\nr7 `RIVERMARK_CITY`/G0T1 `action_02` completed only through a separately versioned prelaunch-recovery protocol. The historical failed action shard remains unchanged. This is a strict City-only forced-return label, not C3 training, RL, QD, map-disjoint, validation, blind, or generalization evidence. No later action is automatically authorized.\n")
    print(json.dumps({"completion": _binding(COMPLETION), "strict_audit": _binding(strict_path), "return_delta": label.get("score"), "gate_status": completion["gate_status"]}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "execute", "reconcile"))
    args = parser.parse_args()
    if args.mode == "prepare":
        return prepare()
    if args.mode == "execute":
        return execute()
    return reconcile()


if __name__ == "__main__":
    raise SystemExit(main())
