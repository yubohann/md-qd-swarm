#!/usr/bin/env python3
"""Fail-closed prepare/reconcile manager for r7 City action_02 or action_03.

This manager never launches Isaac.  It creates the immutable CPU prelaunch chain
for exactly one action, or reconciles an already-completed runner execution.
The caller remains responsible for reporting the long-job fields before using
``run_t32_c3_forced_return_label.py`` without ``--command-only``.

``quarantine-rejected-preflight`` preserves a failed CPU-only preparation in a
separate evidence location.  It is deliberately unavailable for executions and
only frees an unexecuted action shard for a corrected fresh preflight chain.
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
ACTIVE = PLAN / "ACTIVE_PLAN_SET_2026-07-12"
ACTIVE_AUTHORITY = PLAN / "T32_ACTIVE_DOCUMENT_AUTHORITY_2026-07-12.json"
REGISTRY = PLAN / "EXPERIMENT_REGISTRY.yaml"
STATUS = PLAN / "CURRENT_STATUS.json"
STATUS_MD = PLAN / "CURRENT_STATUS.md"
RUNNER = ROOT / "scripts" / "run_t32_c3_forced_return_label.py"
BINDING_BUILDER = ROOT / "scripts" / "build_t32_city_only_c3_forced_replay_binding.py"
SMOKE = ROOT / "scripts" / "smoke_t32_city_only_c3_forced_return_v2.py"
SOURCE_BINDING_AUDITOR = ROOT / "scripts" / "audit_t32_city_only_c3_forced_return_v2_source_binding.py"
CONTINUATION_ELIGIBILITY_AUDITOR = ROOT / "scripts" / "audit_t32_city_only_c3_r7_prelaunch_continuation_eligibility.py"
DISPATCH = ROOT / "paper_notes" / "t32_city_only_c3_collection_dispatch_cityslate_20260713_r7" / "c3_city_only_collection_dispatch_manifest.json"
JOB_ROOT = DISPATCH.parent / "runs" / "seed2026079701" / "g0t1"
DISCOVERY = JOB_ROOT / "c3_candidate_discovery_result.json"
DISCOVERY_AUDIT = JOB_ROOT / "c3_collection_discovery_strict_lineage_audit_r2.json"
DEBUG = ROOT / "debug" / "t32_systemic_audit_20260713"
ACTION00_RESULT = JOB_ROOT / "forced_returns" / "action_00" / "c3_forced_return_result.json"
ACTION00_COMPLETION = DEBUG / "city_only_c3_r7_action00_default_forced_completion_reconciliation.json"
DISPATCH_SHA256 = "89557bb6b6840d19160e054028c84d8c4d3a0617ba90a1f93863429d0ed1e72c"
DISPATCH_PAYLOAD_SHA256 = "c258abd780d38501c41eddf0c4cc889cb471a6be9155d5e56c9ff6eb2b55c1f3"


class GateError(ValueError):
    """Raised when a follow-up action cannot cross a fail-closed boundary."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise GateError(f"expected JSON object: {path}")
    return payload


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise GateError(f"missing artifact: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _matches(row: dict[str, Any], path: Path) -> bool:
    return Path(str(row.get("path") or "")).resolve() == path.resolve() and str(
        row.get("sha256") or ""
    ) == _sha(path)


def _under_root(path: Path) -> bool:
    return path.resolve().drive.upper() != "F:" and path.resolve().is_relative_to(ROOT.resolve())


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    path = path.resolve()
    if path.exists():
        raise GateError(f"refusing to overwrite immutable artifact: {path}")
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


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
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


def _atomic_text(path: Path, text: str) -> None:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="\n", delete=False, dir=path.parent
        ) as handle:
            temporary = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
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


def _isaac_processes() -> dict[str, Any]:
    query = (
        "Get-CimInstance Win32_Process | Where-Object { $_.ProcessId -ne $PID -and "
        "$_.CommandLine -match 'run_t32_c3_forced_return_label|isaac-sim|kit\\.exe' } | "
        "Select-Object ProcessId,Name,CommandLine | ConvertTo-Json -Compress"
    )
    completed = subprocess.run(
        ["powershell", "-NoProfile", "-Command", query], capture_output=True,
        text=True, encoding="utf-8", errors="replace", timeout=20,
    )
    rows: list[Any] = []
    if completed.returncode == 0 and completed.stdout.strip():
        parsed = json.loads(completed.stdout)
        rows = parsed if isinstance(parsed, list) else [parsed]
    return {"returncode": completed.returncode, "rows": rows, "stderr": completed.stderr.strip()}


def _action(index: int) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    if index not in (2, 3):
        raise GateError("follow-up manager accepts only action_02 or action_03")
    dispatch, discovery = _read(DISPATCH), _read(DISCOVERY)
    selected = [dict(row) for row in list(discovery.get("selected_actions") or [])]
    if len(selected) != 4:
        raise GateError("r7 discovery does not expose exactly four fixed actions")
    action_row = selected[index]
    expected_role = "runtime_opportunity" if index == 2 else "f9_hard_negative"
    if action_row.get("role") != expected_role:
        raise GateError("r7 action role differs from frozen slate")
    return dispatch, discovery, action_row


def _paths(index: int) -> dict[str, Path]:
    tag = f"action{index:02d}"
    action_dir = JOB_ROOT / "forced_returns" / f"action_{index:02d}"
    return {
        "action_dir": action_dir,
        "replay_binding": DEBUG / f"city_only_c3_r7_{tag}_forced_replay_binding_v1.json",
        "cpu_smoke": DEBUG / f"city_only_c3_r7_{tag}_v2_cpu_smoke.json",
        "source_binding": DEBUG / f"city_only_c3_r7_{tag}_source_binding_audit_v1.json",
        "smoke_field": DEBUG / f"city_only_c3_r7_{tag}_smoke_field_audit_v1.json",
        "long_preflight": DEBUG / f"city_only_c3_r7_{tag}_long_budget_preflight_v1.json",
        "authorization": PLAN / f"T32_CITY_ONLY_C3_R7_{tag.upper()}_FORCED_AUTHORIZATION_V1_2026-07-14.json",
        "completion": DEBUG / f"city_only_c3_r7_{tag}_completion_reconciliation.json",
    }


def _prior_completion(index: int) -> Path:
    if index == 2:
        return DEBUG / "city_only_c3_r7_action01_opportunity_completion_reconciliation.json"
    return _paths(2)["completion"]


def _common_preconditions(index: int, paths: dict[str, Path]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    dispatch, discovery, selected = _action(index)
    registry, status = _read(REGISTRY), _read(STATUS)
    prior_path = _prior_completion(index)
    prior = _read(prior_path)
    expected_prior_gate = (
        "pass_city_only_c3_r7_action01_opportunity_completion_reconciled" if index == 2
        else "pass_city_only_c3_r7_action02_completion_reconciled"
    )
    if prior.get("gate_status") != expected_prior_gate:
        raise GateError(f"previous action is not strictly completed: {prior_path}")
    current = dict(registry.get("current_permission") or {})
    status_current = dict(status.get("current_permission") or {})
    if current != status_current:
        raise GateError("registry/status permission mismatch")
    forbidden = (
        "city_only_c3_r7_seed2026079701_g0t1_action00_default_forced_allowed_after_v2_preflight",
        "city_only_c3_r7_seed2026079701_g0t1_action01_forced_allowed_after_preflight",
        "city_only_c3_r7_seed2026079701_g0t1_nondefault_forced_allowed",
        "city_only_c3_r7_seed2026079701_g1t1_allowed", "city_only_c3_r7_second_seed_allowed",
        "c3_collection_allowed", "formal_training_allowed", "c4_allowed", "c5_allowed",
        "validation64_allowed", "blind128_allowed",
    )
    if any(current.get(name) is not False for name in forbidden):
        raise GateError("another rollout/downstream permission is already open")
    exact_key = f"city_only_c3_r7_seed2026079701_g0t1_action{index:02d}_forced_allowed_after_preflight"
    if current.get(exact_key, False) is not False:
        raise GateError("this follow-up action already has a live or stale permission")
    if paths["action_dir"].exists() and any(paths["action_dir"].iterdir()):
        raise GateError("action output shard is not clean")
    return dispatch, discovery, selected, registry, status


def prepare(index: int) -> int:
    paths = _paths(index)
    dispatch, discovery, selected, registry, status = _common_preconditions(index, paths)
    action_dir = paths["action_dir"]
    tag = f"action{index:02d}"
    for path in paths.values():
        if path.name != "action_dir" and path.exists():
            raise GateError(f"immutable artifact already exists: {path}")
    action_dir.mkdir(parents=True, exist_ok=False)
    builder_command = [
        sys.executable, str(BINDING_BUILDER), "--dispatch", str(DISPATCH), "--discovery-result", str(DISCOVERY),
        "--strict-discovery-audit", str(DISCOVERY_AUDIT), "--job-id", "city_only_c3_seed2026079701_g0t1",
        "--output", str(paths["replay_binding"]),
    ]
    completed = subprocess.run(builder_command, cwd=ROOT, text=True, capture_output=True, encoding="utf-8", errors="replace")
    if completed.returncode != 0:
        raise GateError(f"replay binding build failed: {completed.stderr or completed.stdout}")
    command_only = [
        sys.executable, str(RUNNER), "--job-manifest", str(DISPATCH), "--discovery-result", str(DISCOVERY),
        "--replay-binding", str(paths["replay_binding"]), "--action-index", str(index),
        "--output-dir", str(action_dir), "--baseline-result", str(ACTION00_RESULT), "--command-only",
    ]
    completed = subprocess.run(command_only, cwd=ROOT, text=True, capture_output=True, encoding="utf-8", errors="replace")
    if completed.returncode != 0:
        raise GateError(f"command-only plan failed: {completed.stderr or completed.stdout}")
    command_plan_path = action_dir / "c3_forced_return_command_plan.json"
    smoke_command = [
        sys.executable, str(SMOKE), "--dispatch", str(DISPATCH), "--discovery-result", str(DISCOVERY),
        "--replay-binding", str(paths["replay_binding"]), "--baseline-result", str(ACTION00_RESULT), "--action-index", str(index),
        "--output-dir", str(action_dir), "--output", str(paths["cpu_smoke"]), "--verify-existing-command-plan",
    ]
    completed = subprocess.run(smoke_command, cwd=ROOT, text=True, capture_output=True, encoding="utf-8", errors="replace")
    if completed.returncode != 0:
        raise GateError(f"CPU smoke failed: {completed.stderr or completed.stdout}")
    replay, smoke, plan = _read(paths["replay_binding"]), _read(paths["cpu_smoke"]), _read(command_plan_path)
    runner_binding = _binding(RUNNER)
    runtime_paths = [action_dir / name for name in (
        "c3_forced_return_execution_plan.json", "c3_forced_return_runtime_stdout_stderr.log",
        "c3_forced_return_result.json", "c3_closed_loop_label.json", "gate_decision.json",
    )]
    source_checks = {
        "replay_binding_passed": replay.get("gate_status") == "pass_city_only_c3_forced_replay_binding",
        "replay_binds_current_runner": dict(replay.get("current_forced_return_runner") or {}) == runner_binding,
        "cpu_smoke_passed": smoke.get("gate_status") == "pass_city_only_c3_forced_return_v2_cpu_smoke",
        "cpu_smoke_binds_current_runner": dict(smoke.get("runner") or {}) == runner_binding,
        "command_plan_identity": plan.get("command_only") is True and plan.get("plan_role") == "command_only_preflight"
        and int(plan.get("action_index", -1)) == index and plan.get("action_id") == str(dict(selected.get("action") or {}).get("action_id") or "")
        and _matches(dict(plan.get("baseline_result") or {}), ACTION00_RESULT),
        "execution_not_started": not any(path.exists() for path in runtime_paths),
    }
    source_payload = {
        "schema": "md_qd_swarm_t32_city_only_c3_r7_followup_action_source_binding_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(), "action_index": index,
        "action_role": selected.get("role"), "action_id": dict(selected.get("action") or {}).get("action_id"),
        "current_code": {"c3_forced_return_runner": runner_binding, "followup_manager": _binding(Path(__file__))},
        "replay_binding": _binding(paths["replay_binding"]), "cpu_smoke": _binding(paths["cpu_smoke"]),
        "command_plan": _binding(command_plan_path), "checks": source_checks,
        "isaac_started": False, "long_rollout_started": False,
        "gate_status": f"pass_city_only_c3_r7_{tag}_current_source_binding" if all(source_checks.values()) else f"fail_city_only_c3_r7_{tag}_current_source_binding",
        "claim_boundary": "CPU-only source binding only; it does not execute a replay or establish selector, RL, QD, validation, blind, or generalization evidence.",
    }
    _write_new(paths["source_binding"], source_payload)
    machine = _read(PLAN / "T32_MACHINE_CONTRACT_2026-07-11.json")
    checkpoints = dict(dispatch.get("checkpoints") or {})
    command = list(plan.get("e8g_command") or [])
    def arg(flag: str) -> str | None:
        locations = [i for i, value in enumerate(command[:-1]) if value == flag]
        return str(command[locations[0] + 1]) if len(locations) == 1 else None
    gpu, processes = _gpu_baseline(), _isaac_processes()
    preflight_checks = {
        "dispatch_identity": _sha(DISPATCH) == DISPATCH_SHA256 and dispatch.get("payload_sha256") == DISPATCH_PAYLOAD_SHA256,
        "discovery_and_action_identity": discovery.get("status") == "pass_c3_candidate_discovery" and len(list(discovery.get("selected_actions") or [])) == 4
        and plan.get("action_id") == str(dict(selected.get("action") or {}).get("action_id") or "")
        and plan.get("candidate_set_hash") == "5145ae677c4517b8" and plan.get("public_state_hash") == "af5607026245d4ef"
        and plan.get("decision_context") == "runtime_retask" and int(plan.get("decision_update_index", -1)) == 24,
        "u120_controller_and_checkpoint_bridge": arg("--policy-updates") == "120" and arg("--steps-per-update") == "80"
        and arg("--t32-forced-oracle-evaluation-updates") == "120" and arg("--t32-forced-candidate-action-id") == plan.get("action_id")
        and arg("--t32-forced-candidate-set-hash") == "5145ae677c4517b8" and arg("--t32-forced-decision-update-index") == "24"
        and arg("--low-level-controller") == "legacy_hover_pd"
        and all(_matches(dict(checkpoints.get(name) or {}), Path(str(dict(checkpoints.get(name) or {}).get("path") or "")).resolve()) for name in ("c1b_warm_start", "base_policy", "descriptor_cell_ranker", "e8g_gate")),
        "strict_return_and_split": machine.get("schema") == "md_qd_swarm_t32_machine_contract_v2"
        and float(dict(dispatch.get("return_contract") or {}).get("weights", {}).get("qd_score", -1)) == 0.0
        and float(dict(dispatch.get("return_contract") or {}).get("weights", {}).get("duplicate_coverage", -1)) == 0.0,
        "source_smoke_and_clean_isolation": source_payload["gate_status"].startswith("pass_")
        and not any(path.exists() for path in runtime_paths) and not (action_dir / "c3_forced_return_plan.json").exists(),
        "one_lane_no_retry": int(dict(dispatch.get("execution") or {}).get("initial_parallel_isaac_processes", -1)) == 1,
        "gpu_and_process_baseline": bool(gpu.get("available")) and not processes.get("rows"),
        "all_paths_project_local_no_f_drive": all(_under_root(path) for path in [DISPATCH, DISCOVERY, DISCOVERY_AUDIT, ACTION00_RESULT, ACTION00_COMPLETION, command_plan_path, *paths.values()]),
    }
    common = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "action_index": index,
        "action_role": selected.get("role"), "action_id": plan.get("action_id"),
        "inputs": {"dispatch": _binding(DISPATCH), "discovery_result": _binding(DISCOVERY), "discovery_strict_audit": _binding(DISCOVERY_AUDIT),
                   "previous_completion": _binding(_prior_completion(index)), "action00_baseline": _binding(ACTION00_RESULT),
                   "replay_binding": _binding(paths["replay_binding"]), "cpu_smoke": _binding(paths["cpu_smoke"]),
                   "source_binding": _binding(paths["source_binding"]), "command_plan": _binding(command_plan_path)},
        "checks": preflight_checks, "effective_execution": {"layout_id": "RIVERMARK_CITY", "base_seed": 2026079701, "scenario_cell_id": "G0T1", "action_index": index, "action_role": selected.get("role"), "action_id": plan.get("action_id"), "candidate_set_hash": "5145ae677c4517b8", "public_state_hash": "af5607026245d4ef", "policy_updates": 120, "steps_per_update": 80, "parallelism": 1, "maximum_retries": 0, "replay_mode": "replay_from_episode_start", "snapshot_clone": False, "expected_output_dir": str(action_dir)},
        "gpu_baseline": gpu, "existing_isaac_processes": processes, "isaac_started": False, "long_rollout_started": False,
        "claim_boundary": "CPU-only preflight for exactly one City-only follow-up action. It authorizes no other action, collection, training, RL, QD, validation, blind, or generalization claim.",
    }
    smoke_field = {**common, "schema": "md_qd_swarm_t32_city_only_c3_r7_followup_action_smoke_field_audit_v1", "gate_status": f"pass_city_only_c3_r7_{tag}_smoke_field_audit" if all(preflight_checks.values()) else f"fail_city_only_c3_r7_{tag}_smoke_field_audit"}
    _write_new(paths["smoke_field"], smoke_field)
    long = {**common, "schema": "md_qd_swarm_t32_city_only_c3_r7_followup_action_long_budget_preflight_v1", "smoke_field_audit": _binding(paths["smoke_field"]), "estimated_wall_clock_minutes": 8.0, "vram_strategy": "Record baseline; run exactly one Isaac process; do not launch another lane.", "gate_status": f"pass_city_only_c3_r7_{tag}_long_budget_preflight" if all(preflight_checks.values()) else f"fail_city_only_c3_r7_{tag}_long_budget_preflight"}
    _write_new(paths["long_preflight"], long)
    if not all(preflight_checks.values()):
        raise GateError(f"action_{index:02d} preflight failed: {[name for name, ok in preflight_checks.items() if not ok]}")
    auth = {
        "schema": "md_qd_swarm_t32_city_only_c3_r7_followup_action_authorization_v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "authorization_id": f"city_only_c3_r7_seed2026079701_g0t1_{tag}_{selected.get('role')}_forced_v1", "status": f"authorized_exactly_one_{tag}_{selected.get('role')}_forced_replay",
        "evidence_inputs": {**common["inputs"], "smoke_field_audit": _binding(paths["smoke_field"]), "long_preflight": _binding(paths["long_preflight"])},
        "effective_execution": common["effective_execution"],
        "permissions": {f"r7_seed2026079701_g0t1_{tag}_forced_replay": True, "discovery": False, "action00": False, "action01": False, "action02": False, "action03": False, "g1t1": False, "second_seed": False, "collection": False, "c3_training": False, "c4": False, "c5": False, "validation64": False, "blind128": False},
        "stop_rule": "One invocation only. Execution, route override, return-label, safety, physics, or runtime failure consumes this authorization; no retry or automatic next action is authorized.",
        "claim_boundary": "This authorizes exactly one City-only replay-from-episode-start follow-up action. It is not discovery, C3 training, RL, QD, map-disjoint, validation, blind, or generalization evidence.",
    }
    _write_new(paths["authorization"], auth)
    _publish_authorized(index, paths, auth, registry, status)
    print(json.dumps({"action_index": index, "authorization": _binding(paths["authorization"]), "command_plan": _binding(command_plan_path), "long_preflight": _binding(paths["long_preflight"]), "gate_status": long["gate_status"]}, indent=2))
    return 0


def quarantine_rejected_preflight(index: int) -> int:
    """Preserve an unreferenced CPU-only failed attempt without deleting it."""
    paths = _paths(index)
    tag = f"action{index:02d}"
    action_dir = paths["action_dir"]
    rejected_root = DEBUG / f"city_only_c3_r7_{tag}_rejected_preflight_attempt_v1"
    rejected_action_dir = rejected_root / action_dir.name
    audit_path = DEBUG / f"city_only_c3_r7_{tag}_rejected_preflight_reconciliation_v1.json"
    if rejected_root.exists() or audit_path.exists():
        raise GateError("rejected preflight evidence already has a quarantine record")
    if not action_dir.is_dir():
        raise GateError("no action shard exists to quarantine")
    expected_action_files = {"c3_forced_return_command_plan.json"}
    actual_action_files = {path.name for path in action_dir.iterdir()}
    if actual_action_files != expected_action_files:
        raise GateError("quarantine accepts only an unexecuted command-plan shard")
    cpu_paths = {name: paths[name] for name in ("replay_binding", "cpu_smoke", "source_binding", "smoke_field", "long_preflight")}
    if not all(path.is_file() for path in cpu_paths.values()):
        raise GateError("CPU-only failed-attempt artifacts are incomplete")
    source = _read(paths["source_binding"])
    smoke = _read(paths["cpu_smoke"])
    field = _read(paths["smoke_field"])
    long = _read(paths["long_preflight"])
    if (
        source.get("isaac_started") is not False
        or source.get("long_rollout_started") is not False
        or smoke.get("isaac_started") is not False
        or smoke.get("long_rollout_started") is not False
        or field.get("isaac_started") is not False
        or long.get("isaac_started") is not False
        or not str(source.get("gate_status") or "").startswith("fail_")
        or not str(long.get("gate_status") or "").startswith("fail_")
    ):
        raise GateError("only an explicitly failed CPU-only preflight can be quarantined")
    registry, status = _read(REGISTRY), _read(STATUS)
    exact_key = f"city_only_c3_r7_seed2026079701_g0t1_{tag}_forced_allowed_after_preflight"
    if (
        f"city_only_c3_r7_{tag}_followup_forced_v1" in registry
        or dict(registry.get("current_permission") or {}).get(exact_key, False) is not False
        or dict(status.get("current_permission") or {}).get(exact_key, False) is not False
    ):
        raise GateError("a referenced or authorized attempt cannot be quarantined")
    original_bindings = {
        "action_command_plan": _binding(action_dir / "c3_forced_return_command_plan.json"),
        **{name: _binding(path) for name, path in cpu_paths.items()},
    }
    rejected_root.mkdir(parents=True, exist_ok=False)
    try:
        shutil.move(str(action_dir), str(rejected_action_dir))
        relocated_cpu: dict[str, Path] = {}
        for name, path in cpu_paths.items():
            destination = rejected_root / path.name
            shutil.move(str(path), str(destination))
            relocated_cpu[name] = destination
    except Exception:
        raise
    payload = {
        "schema": "md_qd_swarm_t32_city_only_c3_r7_rejected_preflight_reconciliation_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "action_index": index, "action_tag": tag,
        "reason": "CPU-only preflight comparator defect: command-plan baseline binding omitted size_bytes while the manager incorrectly required it.",
        "original_bindings": original_bindings,
        "quarantined_bindings": {
            "action_command_plan": _binding(rejected_action_dir / "c3_forced_return_command_plan.json"),
            **{name: _binding(path) for name, path in relocated_cpu.items()},
        },
        "registry_or_status_was_modified": False,
        "authorization_created": False,
        "isaac_started": False,
        "long_rollout_started": False,
        "output_shard_released_for_fresh_preflight": True,
        "claim_boundary": "Rejected CPU-only preflight evidence only. It is not an action execution, label, pilot result, or permission to bypass a fresh source-bound preflight.",
    }
    _write_new(audit_path, payload)
    print(json.dumps({"action_index": index, "audit": _binding(audit_path), "gate_status": "pass_rejected_cpu_only_preflight_quarantined"}, indent=2))
    return 0


def rebind_current_code(
    *,
    hardening_cpu_smoke: Path | None = None,
    hardening_source_audit: Path | None = None,
    continuation_eligibility_audit: Path | None = None,
) -> int:
    """Refresh current-code authority without changing action scope or artifacts."""
    if (hardening_cpu_smoke is None) != (hardening_source_audit is None):
        raise GateError("current-code hardening evidence requires both CPU smoke and source audit")
    registry, status = _read(REGISTRY), _read(STATUS)
    revision = 1
    while (DEBUG / f"city_only_c3_r7_followup_current_code_rebinding_v{revision}.json").exists():
        revision += 1
    artifact_path = DEBUG / f"city_only_c3_r7_followup_current_code_rebinding_v{revision}.json"
    code = {
        "c3_forced_return_runner": _binding(RUNNER),
        "c3_city_forced_replay_binding_builder": _binding(BINDING_BUILDER),
        "c3_city_forced_return_v2_cpu_smoke": _binding(SMOKE),
        "c3_city_forced_return_v2_source_binding_auditor": _binding(SOURCE_BINDING_AUDITOR),
        "c3_r7_action02_continuation_eligibility_auditor": _binding(CONTINUATION_ELIGIBILITY_AUDITOR),
        "c3_r7_followup_forced_action_manager": _binding(Path(__file__)),
    }
    artifact = {
        "schema": "md_qd_swarm_t32_city_only_c3_r7_followup_current_code_rebinding_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "current_code": code,
        "historical_action02_launch_record_hardening": None,
        "action02_preflight_authorization_preserved": dict(registry.get("current_permission") or {}).get(
            "city_only_c3_r7_seed2026079701_g0t1_action02_forced_allowed_after_preflight"
        ) is True,
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": "Current-code authority refresh only. It changes no command plan, replay binding, authorization scope, action result, or runtime evidence.",
    }
    hardening: dict[str, Any] | None = None
    continuation: dict[str, Any] | None = None
    if hardening_cpu_smoke is not None and hardening_source_audit is not None:
        smoke_path, audit_path = hardening_cpu_smoke.resolve(), hardening_source_audit.resolve()
        smoke, audit = _read(smoke_path), _read(audit_path)
        if (
            smoke.get("gate_status") != "pass_city_only_c3_forced_return_v2_cpu_smoke"
            or audit.get("gate_status")
            != "pass_city_only_c3_forced_return_v2_historical_prelaunch_hardening"
            or audit.get("isaac_started") is not False
            or audit.get("long_rollout_started") is not False
        ):
            raise GateError("historical action_02 hardening evidence is not a passing CPU-only audit")
        hardening = {"cpu_smoke": _binding(smoke_path), "source_binding_audit": _binding(audit_path)}
        artifact["historical_action02_launch_record_hardening"] = hardening
    if continuation_eligibility_audit is not None:
        continuation_path = continuation_eligibility_audit.resolve()
        continuation_payload = _read(continuation_path)
        if (
            continuation_payload.get("gate_status")
            != "pass_city_only_c3_r7_direct_action02_continuation_ineligible"
            or continuation_payload.get("direct_r7_action02_continuation_eligible") is not False
            or continuation_payload.get("isaac_started") is not False
            or continuation_payload.get("long_rollout_started") is not False
        ):
            raise GateError("continuation eligibility audit does not preserve the r7 fail-closed boundary")
        continuation = _binding(continuation_path)
        artifact["action02_continuation_eligibility_audit"] = continuation
    _write_new(artifact_path, artifact)
    for field in ("frozen_code", "active_train_side_code"):
        values = dict(registry.get(field) or {})
        values.update(code)
        registry[field] = values
    source_binding = dict(registry.get("c3_source_binding") or {})
    current_code = dict(source_binding.get("current_code") or {})
    current_code.update(code)
    source_binding["current_code"] = current_code
    if hardening is not None:
        source_binding["city_only_action02_launch_record_hardening"] = hardening
    if continuation is not None:
        source_binding["city_only_action02_continuation_eligibility_audit"] = continuation
    source_binding[f"city_only_r7_followup_current_code_rebinding_v{revision}"] = _binding(artifact_path)
    registry["c3_source_binding"] = source_binding
    authority = dict(registry.get("authority") or {})
    authority["active_document_authority"] = _binding(ACTIVE_AUTHORITY)
    authority["active_execution_authority"] = _binding(ACTIVE / "00_INDEX_AND_AUTHORITY.md")
    registry["authority"] = authority
    _atomic_json(REGISTRY, registry)
    sources = dict(status.get("sources") or {})
    sources.update({"experiment_registry": _binding(REGISTRY), "active_document_authority": _binding(ACTIVE_AUTHORITY), "active_execution_authority": _binding(ACTIVE / "00_INDEX_AND_AUTHORITY.md"), f"city_only_c3_r7_followup_current_code_rebinding_v{revision}": _binding(artifact_path)})
    if hardening is not None:
        sources["city_only_c3_r7_action02_launch_record_hardening_cpu_smoke"] = hardening["cpu_smoke"]
        sources["city_only_c3_r7_action02_launch_record_hardening_source_binding_audit"] = hardening["source_binding_audit"]
    if continuation is not None:
        sources["city_only_c3_r7_action02_continuation_eligibility_audit"] = continuation
    status["sources"] = sources
    status_binding = dict(status.get("c3_source_binding") or {})
    status_binding["registry_sha256"] = _sha(REGISTRY)
    status_binding["current_code"] = current_code
    if hardening is not None:
        status_binding["city_only_action02_launch_record_hardening"] = hardening
    if continuation is not None:
        status_binding["city_only_action02_continuation_eligibility_audit"] = continuation
    status_binding[f"city_only_r7_followup_current_code_rebinding_v{revision}"] = _binding(artifact_path)
    status["c3_source_binding"] = status_binding
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    print(json.dumps({"artifact": _binding(artifact_path), "current_code": code, "gate_status": "pass_city_only_c3_r7_followup_current_code_rebound"}, indent=2))
    return 0


def reconcile_prelaunch_failure(index: int) -> int:
    """Consume an action authorization after a runner invocation fails before Isaac starts."""
    paths = _paths(index)
    tag = f"action{index:02d}"
    action_dir = paths["action_dir"]
    authorization = _read(paths["authorization"])
    registry, status = _read(REGISTRY), _read(STATUS)
    entry_key = f"city_only_c3_r7_{tag}_followup_forced_v1"
    entry = dict(registry.get(entry_key) or {})
    exact_key = f"city_only_c3_r7_seed2026079701_g0t1_{tag}_forced_allowed_after_preflight"
    if (
        not entry
        or dict(entry.get("authorization") or {}) != _binding(paths["authorization"])
        or dict(registry.get("current_permission") or {}).get(exact_key) is not True
        or dict(status.get("current_permission") or {}).get(exact_key) is not True
    ):
        raise GateError("prelaunch failure reconciliation requires the live exact action authorization")
    launcher_stdout = action_dir / "c3_forced_return_launcher_stdout.log"
    launcher_stderr = action_dir / "c3_forced_return_launcher_stderr.log"
    if not launcher_stdout.is_file() or not launcher_stderr.is_file():
        raise GateError("persistent launcher logs are required for prelaunch failure reconciliation")
    stderr_text = launcher_stderr.read_text(encoding="utf-8", errors="replace")
    if "FileNotFoundError" not in stderr_text or "baseline" not in stderr_text:
        raise GateError("launcher failure does not match the prelaunch baseline-parameter signature")
    prohibited = [
        action_dir / "c3_forced_return_execution_plan.json",
        action_dir / "c3_forced_return_runtime_stdout_stderr.log",
        action_dir / "c3_forced_return_result.json",
        action_dir / "c3_closed_loop_label.json",
        action_dir / "gate_decision.json",
        action_dir / "c3_forced_return_strict_audit_v1.json",
    ]
    if any(path.exists() for path in prohibited):
        raise GateError("a prelaunch failure cannot be reconciled after execution artifacts exist")
    command_plan = _read(action_dir / "c3_forced_return_command_plan.json")
    if not _matches(dict(command_plan.get("baseline_result") or {}), ACTION00_RESULT):
        raise GateError("command plan does not prove the correct immutable default baseline binding")
    failure_path = DEBUG / f"city_only_c3_r7_{tag}_prelaunch_parameter_bridge_failure_v1.json"
    failure = {
        "schema": "md_qd_swarm_t32_city_only_c3_r7_followup_action_prelaunch_failure_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "action_index": index,
        "action_role": authorization.get("effective_execution", {}).get("action_role"),
        "failure_classification": "execution_prelaunch_parameter_bridge_failure",
        "scientific_interpretation": "none_no_isaac_or_candidate_execution",
        "authorization": _binding(paths["authorization"]),
        "command_plan": _binding(action_dir / "c3_forced_return_command_plan.json"),
        "expected_baseline_result": _binding(ACTION00_RESULT),
        "launcher_stdout": _binding(launcher_stdout),
        "launcher_stderr": _binding(launcher_stderr),
        "observed_signature": "FileNotFoundError while resolving the supplied --baseline-result before command-plan verification, execution-plan creation, or Isaac startup.",
        "execution_artifacts_absent": [str(path) for path in prohibited],
        "isaac_started": False,
        "long_rollout_started": False,
        "retry_permitted": False,
        "gate_status": f"fail_city_only_c3_r7_{tag}_prelaunch_parameter_bridge_authorization_consumed",
        "claim_boundary": "A launch-parameter execution failure only. It creates no forced-return label, route evidence, scientific negative, C3 training, RL, QD, validation, blind, or generalization claim.",
    }
    _write_new(failure_path, failure)
    consumed = {name: False for name in dict(authorization.get("permissions") or {})}
    entry.update({
        "status": f"failed_{tag}_prelaunch_parameter_bridge_authorization_consumed",
        "prelaunch_failure": _binding(failure_path),
        "permissions": consumed,
        "evidence_level": "execution_prelaunch_parameter_bridge_failure_no_isaac",
        "claim_boundary": failure["claim_boundary"],
    })
    registry[entry_key] = entry
    permissions = dict(registry.get("current_permission") or {})
    permissions.update({
        exact_key: False,
        "city_only_c3_r7_seed2026079701_g0t1_nondefault_forced_allowed": False,
        "city_only_c3_r7_seed2026079701_g1t1_allowed": False,
        "city_only_c3_r7_second_seed_allowed": False,
        "c3_collection_allowed": False,
        "formal_training_allowed": False,
        "c4_allowed": False,
        "c5_allowed": False,
        "validation64_allowed": False,
        "blind128_allowed": False,
        "c3_reason": f"r7/seed2026079701/G0T1 {tag} authorization was consumed by a prelaunch parameter bridge failure before Isaac startup. No replay retry, later action, G1, collection, or training is authorized.",
    })
    registry["current_permission"] = permissions
    c3_binding = dict(registry.get("c3_source_binding") or {})
    c3_binding[f"city_only_{tag}_prelaunch_failure"] = _binding(failure_path)
    registry["c3_source_binding"] = c3_binding
    _atomic_json(REGISTRY, registry)
    sources = dict(status.get("sources") or {})
    sources.update({
        "experiment_registry": _binding(REGISTRY),
        f"city_only_c3_r7_{tag}_prelaunch_failure": _binding(failure_path),
        f"city_only_c3_r7_{tag}_launcher_stdout": _binding(launcher_stdout),
        f"city_only_c3_r7_{tag}_launcher_stderr": _binding(launcher_stderr),
    })
    status["sources"] = sources
    status["current_permission"] = copy.deepcopy(permissions)
    status_binding = dict(status.get("c3_source_binding") or {})
    status_binding["registry_sha256"] = _sha(REGISTRY)
    status_binding[f"city_only_{tag}_prelaunch_failure"] = _binding(failure_path)
    status["c3_source_binding"] = status_binding
    stages = dict(status.get("stage_status") or {})
    stages["return_supervised_training"] = {
        "status": f"blocked_city_only_r7_seed2026079701_g0t1_{tag}_prelaunch_parameter_bridge_failure",
        "reason": "The one action_02 invocation failed before Isaac due to a supplied baseline path mismatch. Authorization is consumed; no strict label exists and scale-up is blocked.",
    }
    status["stage_status"] = stages
    status["one_sentence_status"] = f"r7 City G0T1 {tag} is blocked by a prelaunch parameter bridge failure; no Isaac replay occurred."
    status["next_actions"] = ["Preserve the failure evidence; do not retry action_02 or start later C3 rollout phases without a new protocol decision."]
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    _atomic_text(STATUS_MD, f"# T32 Current Status\n\nr7 `RIVERMARK_CITY`/G0T1 `{tag}` authorization was consumed by a prelaunch baseline-path parameter bridge failure. Isaac did not start; no forced-return label exists. The bounded pilot cannot scale to action_03, G1T1, collection, training, C4/C5, validation, or blind.\n")
    print(json.dumps({"action_index": index, "failure": _binding(failure_path), "gate_status": failure["gate_status"]}, indent=2))
    return 0


def _publish_authorized(index: int, paths: dict[str, Path], auth: dict[str, Any], registry: dict[str, Any], status: dict[str, Any]) -> None:
    tag = f"action{index:02d}"
    inputs = dict(auth["evidence_inputs"])
    auth_binding = _binding(paths["authorization"])
    exact_key = f"city_only_c3_r7_seed2026079701_g0t1_{tag}_forced_allowed_after_preflight"
    permissions = dict(registry.get("current_permission") or {})
    permissions.update({exact_key: True, "city_only_c3_r7_seed2026079701_g0t1_nondefault_forced_allowed": False, "city_only_c3_r7_seed2026079701_g1t1_allowed": False, "city_only_c3_r7_second_seed_allowed": False, "c3_collection_allowed": False, "formal_training_allowed": False, "c4_allowed": False, "c5_allowed": False, "validation64_allowed": False, "blind128_allowed": False, "c3_reason": f"Exactly one r7/G0T1/{tag} forced replay is authorized after CPU gates. All other actions and downstream phases remain closed."})
    entry = {"status": f"preflight_passed_{tag}_{auth['effective_execution']['action_role']}_forced_authorized", "within_city_only": True, "map_disjoint": False, "authorization": auth_binding, "bindings": inputs, "permissions": copy.deepcopy(auth["permissions"]), "evidence_level": "within_city_single_followup_action_prelaunch_authorization", "claim_boundary": auth["claim_boundary"]}
    registry[f"city_only_c3_r7_{tag}_followup_forced_v1"] = entry
    registry["current_permission"] = permissions
    code = {
        "c3_forced_return_runner": _binding(RUNNER),
        "c3_city_forced_return_v2_cpu_smoke": _binding(SMOKE),
        "c3_city_forced_return_v2_source_binding_auditor": _binding(SOURCE_BINDING_AUDITOR),
        "c3_r7_action02_continuation_eligibility_auditor": _binding(CONTINUATION_ELIGIBILITY_AUDITOR),
        "c3_r7_followup_forced_action_manager": _binding(Path(__file__)),
    }
    for field in ("frozen_code", "active_train_side_code"):
        values = dict(registry.get(field) or {}); values.update(code); registry[field] = values
    c3_binding = dict(registry.get("c3_source_binding") or {}); current_code = dict(c3_binding.get("current_code") or {}); current_code.update(code); c3_binding["current_code"] = current_code; c3_binding[f"city_only_{tag}_followup"] = {"authorization": auth_binding, "command_plan": inputs["command_plan"], "long_preflight": inputs["long_preflight"], "gate_status": auth["status"]}; registry["c3_source_binding"] = c3_binding
    authority = dict(registry.get("authority") or {}); authority["active_document_authority"] = _binding(ACTIVE_AUTHORITY); authority["active_execution_authority"] = _binding(ACTIVE / "00_INDEX_AND_AUTHORITY.md"); authority[f"city_only_c3_r7_{tag}_authorization"] = auth_binding; registry["authority"] = authority
    _atomic_json(REGISTRY, registry)
    sources = dict(status.get("sources") or {}); sources.update({"experiment_registry": _binding(REGISTRY), f"city_only_c3_r7_{tag}_authorization": auth_binding, f"city_only_c3_r7_{tag}_dispatch": inputs["dispatch"], f"city_only_c3_r7_{tag}_discovery_result": inputs["discovery_result"], f"city_only_c3_r7_{tag}_discovery_strict_audit": inputs["discovery_strict_audit"], f"city_only_c3_r7_{tag}_previous_completion": inputs["previous_completion"], f"city_only_c3_r7_{tag}_default_baseline": inputs["action00_baseline"], f"city_only_c3_r7_{tag}_replay_binding": inputs["replay_binding"], f"city_only_c3_r7_{tag}_cpu_smoke": inputs["cpu_smoke"], f"city_only_c3_r7_{tag}_source_binding": inputs["source_binding"], f"city_only_c3_r7_{tag}_command_plan": inputs["command_plan"], f"city_only_c3_r7_{tag}_smoke_field_audit": inputs["smoke_field_audit"], f"city_only_c3_r7_{tag}_long_budget_preflight": inputs["long_preflight"]}); status["sources"] = sources; status["current_permission"] = copy.deepcopy(permissions)
    binding = dict(status.get("c3_source_binding") or {}); binding["registry_sha256"] = _sha(REGISTRY); binding["current_code"] = current_code; binding[f"city_only_{tag}_followup"] = c3_binding[f"city_only_{tag}_followup"]; status["c3_source_binding"] = binding
    stages = dict(status.get("stage_status") or {}); stages["return_supervised_training"] = {"status": f"city_only_r7_seed2026079701_g0t1_{tag}_forced_authorized", "reason": f"Only {tag} is authorized once; all later actions, G1, collection and C3 training remain closed."}; status["stage_status"] = stages; status["one_sentence_status"] = f"r7 City G0T1 {tag} is the only authorized follow-up replay."; status["next_actions"] = [f"Run only {tag}, then reconcile its strict label before any later authority."]; status["updated_utc"] = datetime.now(timezone.utc).isoformat(); _atomic_json(STATUS, status)
    _atomic_text(STATUS_MD, f"# T32 Current Status\n\nOnly r7 `RIVERMARK_CITY`/G0T1 `{tag}` is authorized for one replay-from-episode-start execution after its CPU gates. All other actions, G1T1, another seed, collection, training, C4/C5, validation and blind remain closed until this action is strictly reconciled.\n")


def reconcile(index: int) -> int:
    paths = _paths(index); tag = f"action{index:02d}"; action_dir = paths["action_dir"]
    authorization, execution = _read(paths["authorization"]), _read(action_dir / "c3_forced_return_execution_plan.json")
    result, label, gate, plan = _read(action_dir / "c3_forced_return_result.json"), _read(action_dir / "c3_closed_loop_label.json"), _read(action_dir / "gate_decision.json"), _read(action_dir / "c3_forced_return_command_plan.json")
    dispatch, discovery, selected = _action(index); runtime_log = action_dir / "c3_forced_return_runtime_stdout_stderr.log"; launch_record = action_dir / "c3_forced_return_launch_record.json"; log = runtime_log.read_text(encoding="utf-8", errors="replace"); launch = _read(launch_record)
    fatal_tokens = ("Traceback (most recent call last):", "Out of memory", "OOM", "PhysX error", "PhysX ERROR", "Segmentation fault", "NaN")
    fatal_counts = {token: log.count(token) for token in fatal_tokens}
    weights, metrics = dict(label.get("return_weights") or {}), dict(result.get("rollout_metrics") or {})
    try: score = float(label.get("score")); finite = math.isfinite(score)
    except (TypeError, ValueError): score, finite = None, False
    checks = {
        "authorization_exact": authorization.get("schema") == "md_qd_swarm_t32_city_only_c3_r7_followup_action_authorization_v1" and authorization.get("status") == f"authorized_exactly_one_{tag}_{selected.get('role')}_forced_replay" and dict(authorization.get("permissions") or {}).get(f"r7_seed2026079701_g0t1_{tag}_forced_replay") is True,
        "command_execution_result_chain": plan.get("command_only") is True and execution.get("command_only") is False and execution.get("isaac_started") is True and _matches(dict(execution.get("command_plan") or {}), action_dir / "c3_forced_return_command_plan.json") and _matches(dict(execution.get("launch_record") or {}), launch_record) and launch.get("schema") == "md_qd_swarm_t32_c3_forced_return_launch_record_v1" and launch.get("action_index") == index and _matches(dict(launch.get("command_plan") or {}), action_dir / "c3_forced_return_command_plan.json") and launch.get("expected_baseline_result") == plan.get("baseline_result") and launch.get("supplied_baseline_result_path") == str(dict(plan.get("baseline_result") or {}).get("path") or "") and launch.get("isaac_started") is False and launch.get("long_rollout_started") is False and _matches(dict(result.get("execution_plan") or {}), action_dir / "c3_forced_return_execution_plan.json") and _matches(dict(result.get("runtime_stdout_stderr_log") or {}), runtime_log),
        "action_identity_and_route": result.get("status") == "pass_c3_forced_return" and int(result.get("execution_returncode", -1)) == 0 and int(result.get("action_index", -1)) == index and result.get("action_role") == selected.get("role") and result.get("candidate_action_id") == str(dict(selected.get("action") or {}).get("action_id") or "") and result.get("candidate_set_hash") == "5145ae677c4517b8" and result.get("public_state_hash") == "af5607026245d4ef" and metrics.get("route_executed") is True and bool(result.get("route_hash")) and bool(result.get("executed_route_hash")),
        "strict_label_and_safety": label.get("closed_loop_label_training_eligible") is True and label.get("route_executed") is True and label.get("hidden_leakage") is False and _matches(dict(label.get("source_forced_result") or {}), action_dir / "c3_forced_return_result.json") and finite and float(weights.get("qd_score", -1)) == 0.0 and float(weights.get("duplicate_coverage", -1)) == 0.0 and not bool(gate.get("quality_safety_rejected")) and not bool(gate.get("safety_terminated")),
        "no_runtime_fatal_signature": all(count == 0 for count in fatal_counts.values()),
        "output_isolation": all(_under_root(path) for path in (paths["authorization"], action_dir, runtime_log, paths["completion"])) and action_dir.name == f"action_{index:02d}",
    }
    if not all(checks.values()):
        raise GateError(f"{tag} strict reconciliation failed: {[name for name, ok in checks.items() if not ok]}")
    strict_path = action_dir / "c3_forced_return_strict_audit_v1.json"
    strict = {"schema": "md_qd_swarm_t32_city_only_c3_r7_followup_action_strict_audit_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "action_index": index, "action_role": selected.get("role"), "action_id": result.get("candidate_action_id"), "authorization": _binding(paths["authorization"]), "command_plan": _binding(action_dir / "c3_forced_return_command_plan.json"), "launch_record": _binding(launch_record), "execution_plan": _binding(action_dir / "c3_forced_return_execution_plan.json"), "runtime_stdout_stderr_log": _binding(runtime_log), "forced_result": _binding(action_dir / "c3_forced_return_result.json"), "strict_closed_loop_label": _binding(action_dir / "c3_closed_loop_label.json"), "checks": checks, "failure_classification": "valid_runtime_opportunity_comparison" if selected.get("role") == "runtime_opportunity" else "valid_f9_diagnostic_execution", "realized_return_delta_vs_default": score, "warning_counts": {"missing_usd_asset_references": log.count("Could not open asset"), "physx_point_instancer_mismatched_prototypes": log.count("FabricManager::initializePointInstancer mismatched prototypes")}, "fatal_signal_counts": fatal_counts, "gate_status": f"pass_city_only_c3_r7_{tag}_forced_return", "next_gate": "no_automatic_next_action_authorization", "claim_boundary": "One City-only follow-up action strict label only; not C3 training, RL, QD, map-disjoint, validation, blind, or generalization evidence."}
    _write_new(strict_path, strict)
    execution_bindings = {"launch_record": _binding(launch_record), "execution_plan": _binding(action_dir / "c3_forced_return_execution_plan.json"), "runtime_log": _binding(runtime_log), "gate_decision": _binding(action_dir / "gate_decision.json"), "forced_result": _binding(action_dir / "c3_forced_return_result.json"), "label": _binding(action_dir / "c3_closed_loop_label.json"), "strict_audit": _binding(strict_path)}
    completion = {"schema": "md_qd_swarm_t32_city_only_c3_r7_followup_action_completion_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "authorization": _binding(paths["authorization"]), "prelaunch_bindings": dict(authorization.get("evidence_inputs") or {}), "execution_bindings": execution_bindings, "checks": checks, "execution_summary": {"action_index": index, "action_role": selected.get("role"), "candidate_action_id": result.get("candidate_action_id"), "candidate_set_hash": result.get("candidate_set_hash"), "public_state_hash": result.get("public_state_hash"), "route_hash": result.get("route_hash"), "executed_route_hash": result.get("executed_route_hash"), "confirmed_u120": metrics.get("confirmed@U120"), "aurc_confirmed": metrics.get("AURC-confirmed"), "realized_return_delta_vs_default": score}, "consumed_permissions": {f"r7_seed2026079701_g0t1_{tag}_forced_replay": False, "discovery": False, "action00": False, "action01": False, "action02": False, "action03": False, "g1t1": False, "second_seed": False, "collection": False, "c3_training": False, "c4": False, "c5": False, "validation64": False, "blind128": False}, "gate_status": f"pass_city_only_c3_r7_{tag}_completion_reconciled", "next_gate": "no_automatic_next_action_authorization", "claim_boundary": "The one follow-up action authority is consumed; this is City-only strict replay evidence only."}
    _write_new(paths["completion"], completion)
    _publish_completed(index, paths, completion)
    print(json.dumps({"action_index": index, "strict_audit": _binding(strict_path), "completion": _binding(paths["completion"]), "realized_return_delta_vs_default": score, "gate_status": completion["gate_status"]}, indent=2))
    return 0


def _publish_completed(index: int, paths: dict[str, Path], completion: dict[str, Any]) -> None:
    tag = f"action{index:02d}"; action_dir = paths["action_dir"]; strict_path = action_dir / "c3_forced_return_strict_audit_v1.json"; registry, status = _read(REGISTRY), _read(STATUS)
    entry = dict(registry.get(f"city_only_c3_r7_{tag}_followup_forced_v1") or {})
    if not entry or dict(entry.get("authorization") or {}) != _binding(paths["authorization"]):
        raise GateError("registry no longer binds the exact action authorization")
    execution = completion["execution_bindings"]; entry.update({"status": f"completed_{tag}_forced_authorization_consumed", "completion": _binding(paths["completion"]), "execution_bindings": execution, "permissions": copy.deepcopy(completion["consumed_permissions"]), "evidence_level": "within_city_single_followup_strict_closed_loop_label", "claim_boundary": completion["claim_boundary"]}); registry[f"city_only_c3_r7_{tag}_followup_forced_v1"] = entry
    exact_key = f"city_only_c3_r7_seed2026079701_g0t1_{tag}_forced_allowed_after_preflight"; permissions = dict(registry.get("current_permission") or {}); permissions.update({exact_key: False, "city_only_c3_r7_seed2026079701_g0t1_nondefault_forced_allowed": False, "city_only_c3_r7_seed2026079701_g1t1_allowed": False, "city_only_c3_r7_second_seed_allowed": False, "c3_collection_allowed": False, "formal_training_allowed": False, "c4_allowed": False, "c5_allowed": False, "validation64_allowed": False, "blind128_allowed": False, "c3_reason": f"r7/seed2026079701/G0T1 {tag} completed with a strict label; its one-action authority is consumed. All later actions and downstream phases remain closed pending separate authority."}); registry["current_permission"] = permissions
    c3_binding = dict(registry.get("c3_source_binding") or {}); c3_binding[f"city_only_{tag}_followup_completion"] = {"completion": _binding(paths["completion"]), **execution, "gate_status": completion["gate_status"]}; registry["c3_source_binding"] = c3_binding; _atomic_json(REGISTRY, registry)
    sources = dict(status.get("sources") or {}); sources.update({"experiment_registry": _binding(REGISTRY), f"city_only_c3_r7_{tag}_completion": _binding(paths["completion"]), f"city_only_c3_r7_{tag}_launch_record": execution["launch_record"], f"city_only_c3_r7_{tag}_execution_plan": execution["execution_plan"], f"city_only_c3_r7_{tag}_runtime_log": execution["runtime_log"], f"city_only_c3_r7_{tag}_gate_decision": execution["gate_decision"], f"city_only_c3_r7_{tag}_forced_result": execution["forced_result"], f"city_only_c3_r7_{tag}_strict_audit": execution["strict_audit"], f"city_only_c3_r7_{tag}_closed_loop_label": execution["label"]}); status["sources"] = sources; status["current_permission"] = copy.deepcopy(permissions)
    source_binding = dict(status.get("c3_source_binding") or {}); source_binding["registry_sha256"] = _sha(REGISTRY); source_binding[f"city_only_{tag}_followup_completion"] = c3_binding[f"city_only_{tag}_followup_completion"]; status["c3_source_binding"] = source_binding; stages = dict(status.get("stage_status") or {}); stages["return_supervised_training"] = {"status": f"city_only_r7_seed2026079701_g0t1_{tag}_forced_completed", "reason": f"One strict {tag} replay completed; its authority is consumed and no later action or C3 training is automatic."}; status["stage_status"] = stages; status["one_sentence_status"] = f"r7 City G0T1 {tag} strict replay is complete and its authority is consumed."; status["next_actions"] = ["Preserve this strict label; prepare the next independently authorized action only if its predecessor gate remains valid."]; status["updated_utc"] = datetime.now(timezone.utc).isoformat(); _atomic_json(STATUS, status)
    _atomic_text(STATUS_MD, f"# T32 Current Status\n\nr7 `RIVERMARK_CITY`/G0T1 `{tag}` completed a strict replay-from-episode-start label and consumed its authorization. No later action, G1T1, collection, C3 training, C4/C5, validation or blind is automatically authorized.\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "reconcile", "quarantine-rejected-preflight", "reconcile-prelaunch-failure", "rebind-current-code"))
    parser.add_argument("--action-index", type=int)
    parser.add_argument("--hardening-cpu-smoke", type=Path)
    parser.add_argument("--hardening-source-audit", type=Path)
    parser.add_argument("--continuation-eligibility-audit", type=Path)
    args = parser.parse_args()
    if args.mode == "rebind-current-code":
        if args.action_index is not None:
            raise SystemExit("rebind-current-code does not accept --action-index")
        return rebind_current_code(
            hardening_cpu_smoke=args.hardening_cpu_smoke,
            hardening_source_audit=args.hardening_source_audit,
            continuation_eligibility_audit=args.continuation_eligibility_audit,
        )
    if (
        args.hardening_cpu_smoke is not None
        or args.hardening_source_audit is not None
        or args.continuation_eligibility_audit is not None
    ):
        raise SystemExit("hardening evidence is accepted only by rebind-current-code")
    if args.action_index is None:
        raise SystemExit("--action-index is required for action-scoped modes")
    if args.mode == "prepare":
        return prepare(args.action_index)
    if args.mode == "reconcile":
        return reconcile(args.action_index)
    if args.mode == "reconcile-prelaunch-failure":
        return reconcile_prelaunch_failure(args.action_index)
    return quarantine_rejected_preflight(args.action_index)


if __name__ == "__main__":
    raise SystemExit(main())
