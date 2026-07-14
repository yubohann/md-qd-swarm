#!/usr/bin/env python3
"""One-action manager for the remaining r7 City G1T1 forced slate actions."""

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
REGISTRY, STATUS, STATUS_MD = PLAN / "EXPERIMENT_REGISTRY.yaml", PLAN / "CURRENT_STATUS.json", PLAN / "CURRENT_STATUS.md"
AUTHORITY, ACTIVE_INDEX = PLAN / "T32_ACTIVE_DOCUMENT_AUTHORITY_2026-07-12.json", PLAN / "ACTIVE_PLAN_SET_2026-07-12" / "00_INDEX_AND_AUTHORITY.md"
RUNNER = ROOT / "scripts" / "run_t32_c3_forced_return_label.py"
ROOT_OUT = ROOT / "paper_notes" / "t32_city_only_c3_r7_g1t1_discovery_v2_20260714"
DISPATCH = ROOT_OUT / "c3_city_only_r7_g1t1_discovery_dispatch.json"
JOB_ROOT = ROOT_OUT / "runs" / "seed2026079701" / "g1t1"
DISCOVERY = JOB_ROOT / "c3_candidate_discovery_result.json"
DISCOVERY_STRICT = ROOT_OUT / "c3_g1t1_discovery_strict_lineage_audit_v2.json"
ACTION00_RESULT = JOB_ROOT / "forced_returns" / "action_00" / "c3_forced_return_result.json"
ACTION00_COMPLETION = ROOT / "debug" / "t32_systemic_audit_20260713" / "city_only_c3_r7_g1t1_action00_completion_v1.json"
DEBUG = ROOT / "debug" / "t32_systemic_audit_20260713"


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


def _same(row: dict[str, Any], path: Path) -> bool:
    return str(row.get("path") or "") == str(path.resolve()) and str(row.get("sha256") or "") == _sha(path.resolve())


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise GateError(f"refusing to overwrite immutable artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name); json.dump(payload, stream, ensure_ascii=True, indent=2, sort_keys=True); stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path); temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    rendered = json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + "\n"
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name); stream.write(rendered); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path); temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _atomic_text(path: Path, content: str) -> None:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name); stream.write(content); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path); temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _gpu() -> dict[str, Any]:
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return {"available": False, "reason": "nvidia-smi unavailable"}
    completed = subprocess.run([executable, "--query-gpu=name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20)
    return {"available": completed.returncode == 0, "returncode": completed.returncode, "stdout": completed.stdout.strip(), "stderr": completed.stderr.strip()}


def _role(index: int) -> str:
    return "runtime_opportunity" if index in (1, 2) else "f9_hard_negative"


def _paths(index: int) -> dict[str, Path]:
    tag = f"action{index:02d}"
    return {
        "output": JOB_ROOT / "forced_returns" / f"action_{index:02d}",
        "contract": DEBUG / f"city_only_c3_r7_g1t1_{tag}_replay_contract_v1.json",
        "smoke": DEBUG / f"city_only_c3_r7_g1t1_{tag}_cpu_smoke_v1.json",
        "source": DEBUG / f"city_only_c3_r7_g1t1_{tag}_source_binding_v1.json",
        "field": DEBUG / f"city_only_c3_r7_g1t1_{tag}_smoke_field_audit_v1.json",
        "preflight": DEBUG / f"city_only_c3_r7_g1t1_{tag}_long_budget_preflight_v1.json",
        "authorization": PLAN / f"T32_CITY_ONLY_C3_R7_G1T1_{tag.upper()}_FORCED_AUTHORIZATION_V1_2026-07-14.json",
        "strict": DEBUG / f"city_only_c3_r7_g1t1_{tag}_strict_forced_audit_v1.json",
        "completion": DEBUG / f"city_only_c3_r7_g1t1_{tag}_completion_v1.json",
    }


def _previous(index: int) -> tuple[str, Path]:
    if index == 1:
        return "city_only_r7_g1t1_action00_default_forced_completed", ACTION00_COMPLETION
    return f"city_only_r7_g1t1_action{index - 1:02d}_{_role(index - 1)}_forced_completed", _paths(index - 1)["completion"]


def _code() -> dict[str, dict[str, Any]]:
    return {"c3_r7_g1t1_followup_manager": _binding(Path(__file__)), "c3_forced_return_runner": _binding(RUNNER), "c3_r7_g1t1_dispatch_contract": _binding(ROOT / "scripts" / "t32_city_only_c3_r7_g1t1_dispatch.py"), "c3_dispatch_loader": _binding(ROOT / "scripts" / "t32_c3_dispatch_loader.py")}


def _inputs(index: int) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    manifest = g1_dispatch.validate(DISPATCH)
    discovery, strict = _read(DISCOVERY), _read(DISCOVERY_STRICT)
    rows = [dict(row) for row in list(discovery.get("selected_actions") or [])]
    if len(rows) != 4 or not 0 < index < 4 or rows[index].get("role") != _role(index) or discovery.get("status") != "pass_c3_candidate_discovery" or strict.get("gate_status") != "pass_city_only_c3_r7_g1t1_discovery_strict_lineage_and_runtime_opportunity" or not _same(dict(strict.get("discovery_result") or {}), DISCOVERY):
        raise GateError("G1 discovery/action slate drift")
    return manifest, discovery, rows[index]


def prepare(index: int) -> int:
    paths = _paths(index)
    for path in paths.values():
        if path.exists():
            raise GateError(f"immutable G1 {index} artifact already exists: {path}")
    if paths["output"].exists() and any(paths["output"].iterdir()):
        raise GateError("follow-up output shard is not clean")
    registry, status = _read(REGISTRY), _read(STATUS)
    prior_status, prior_path = _previous(index)
    current = dict(registry.get("current_permission") or {})
    if dict(status.get("current_permission") or {}) != current or dict(status.get("stage_status") or {}).get("return_supervised_training", {}).get("status") != prior_status or not prior_path.is_file() or not str(_read(prior_path).get("gate_status") or "").startswith("pass_city_only_c3_r7_g1t1_action"):
        raise GateError("prior G1 action is not strictly completed")
    exact_permission = f"city_only_c3_r7_seed2026079701_g1t1_action{index:02d}_forced_allowed_after_preflight"
    if current.get(exact_permission, False) is not False or any(current.get(key) is not False for key in ("c3_collection_allowed", "formal_training_allowed", "c4_allowed", "c5_allowed", "validation64_allowed", "blind128_allowed")):
        raise GateError("follow-up permission drift")
    manifest, discovery, action = _inputs(index)
    if _read(ACTION00_RESULT).get("status") != "pass_c3_forced_return":
        raise GateError("strict G1 default baseline is absent")
    paths["output"].mkdir(parents=True, exist_ok=False)
    command = [sys.executable, str(RUNNER), "--job-manifest", str(DISPATCH), "--discovery-result", str(DISCOVERY), "--baseline-result", str(ACTION00_RESULT), "--action-index", str(index), "--output-dir", str(paths["output"]), "--command-only"]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if completed.returncode != 0:
        raise GateError(completed.stderr or completed.stdout or "follow-up command-only plan failed")
    command_plan = paths["output"] / "c3_forced_return_command_plan.json"; plan = _read(command_plan)
    action_id = str(dict(action.get("action") or {}).get("action_id") or ""); command_text = " ".join(str(value) for value in list(plan.get("e8g_command") or []))
    checks = {"strict_predecessor": prior_path.is_file(), "identity": int(plan.get("action_index", -1)) == index and plan.get("action_id") == action_id and _role(index) == action.get("role"), "same_public_decision": plan.get("candidate_set_hash") == "5145ae677c4517b8" and plan.get("public_state_hash") == "af5607026245d4ef" and plan.get("decision_context") == "runtime_retask" and int(plan.get("decision_update_index", -1)) == 24, "baseline_binding": _same(dict(plan.get("baseline_result") or {}), ACTION00_RESULT), "command_only": plan.get("command_only") is True and plan.get("replay_binding") is None and plan.get("isaac_started") is False, "u120_legacy_hover": "--policy-updates 120" in command_text and "--steps-per-update 80" in command_text and "legacy_hover_pd" in command_text, "output_isolation": paths["output"].resolve().is_relative_to(JOB_ROOT.resolve()) and not str(paths["output"].resolve()).lower().startswith("f:\\"), "downstream_closed": all(value is False for value in dict(manifest.get("permissions") or {}).values())}
    _write_new(paths["contract"], {"schema": "md_qd_swarm_t32_city_only_c3_r7_g1t1_followup_replay_contract_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "dispatch": {**_binding(DISPATCH), "payload_sha256": manifest.get("payload_sha256")}, "discovery": _binding(DISCOVERY), "strict_discovery_audit": _binding(DISCOVERY_STRICT), "default_baseline": _binding(ACTION00_RESULT), "previous_completion": _binding(prior_path), "command_plan": _binding(command_plan), "action": {"index": index, "role": _role(index), "action_id": action_id, "candidate_set_hash": plan.get("candidate_set_hash"), "public_state_hash": plan.get("public_state_hash")}, "runner": _binding(RUNNER), "checks": checks, "isaac_started": False, "long_rollout_started": False, "gate_status": f"pass_city_only_c3_r7_g1t1_action{index:02d}_replay_contract" if all(checks.values()) else f"fail_city_only_c3_r7_g1t1_action{index:02d}_replay_contract", "claim_boundary": "One unexecuted City-only G1 follow-up contract only."})
    _write_new(paths["smoke"], {"schema": "md_qd_swarm_t32_city_only_c3_r7_g1t1_followup_cpu_smoke_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "replay_contract": _binding(paths["contract"]), "command_plan": _binding(command_plan), "checks": checks, "isaac_started": False, "long_rollout_started": False, "gate_status": f"pass_city_only_c3_r7_g1t1_action{index:02d}_cpu_smoke" if all(checks.values()) else f"fail_city_only_c3_r7_g1t1_action{index:02d}_cpu_smoke"})
    source_checks = {"all_cpu_checks": all(checks.values()), "runner_matches_plan": _same(dict(plan.get("entrypoint") or {}), RUNNER)}; code = _code()
    _write_new(paths["source"], {"schema": "md_qd_swarm_t32_city_only_c3_r7_g1t1_followup_source_binding_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "current_code": code, "replay_contract": _binding(paths["contract"]), "cpu_smoke": _binding(paths["smoke"]), "checks": source_checks, "isaac_started": False, "long_rollout_started": False, "gate_status": f"pass_city_only_c3_r7_g1t1_action{index:02d}_source_binding" if all(source_checks.values()) else f"fail_city_only_c3_r7_g1t1_action{index:02d}_source_binding"})
    field_checks = {**checks, "cpu_smoke": _read(paths["smoke"]).get("gate_status") == f"pass_city_only_c3_r7_g1t1_action{index:02d}_cpu_smoke", "source_binding": _read(paths["source"]).get("gate_status") == f"pass_city_only_c3_r7_g1t1_action{index:02d}_source_binding"}
    _write_new(paths["field"], {"schema": "md_qd_swarm_t32_city_only_c3_r7_g1t1_followup_smoke_field_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "replay_contract": _binding(paths["contract"]), "cpu_smoke": _binding(paths["smoke"]), "source_binding": _binding(paths["source"]), "checks": field_checks, "isaac_started": False, "long_rollout_started": False, "gate_status": f"pass_city_only_c3_r7_g1t1_action{index:02d}_smoke_field" if all(field_checks.values()) else f"fail_city_only_c3_r7_g1t1_action{index:02d}_smoke_field"})
    gpu = _gpu(); preflight_checks = {**field_checks, "smoke_field": _read(paths["field"]).get("gate_status") == f"pass_city_only_c3_r7_g1t1_action{index:02d}_smoke_field", "gpu_baseline_available": gpu.get("available") is True}
    _write_new(paths["preflight"], {"schema": "md_qd_swarm_t32_city_only_c3_r7_g1t1_followup_preflight_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "replay_contract": _binding(paths["contract"]), "command_plan": _binding(command_plan), "cpu_smoke": _binding(paths["smoke"]), "source_binding": _binding(paths["source"]), "smoke_field": _binding(paths["field"]), "gpu_baseline": gpu, "checks": preflight_checks, "launch_brief": {"rows": 1, "forced_actions": 1, "horizon": "U120 x 80 steps/update", "parallelism": 1, "maximum_retries": 0, "vram_strategy": "one Isaac process after GPU baseline; no concurrent lane", "expected_wall_clock_minutes": 8.0, "output_dir": str(paths["output"])}, "isaac_started": False, "long_rollout_started": False, "gate_status": f"pass_city_only_c3_r7_g1t1_action{index:02d}_long_budget_preflight" if all(preflight_checks.values()) else f"fail_city_only_c3_r7_g1t1_action{index:02d}_long_budget_preflight"})
    if not all(preflight_checks.values()):
        raise GateError(f"G1 action {index} preflight failed: {[key for key, value in preflight_checks.items() if not value]}")
    inputs = {"replay_contract": _binding(paths["contract"]), "command_plan": _binding(command_plan), "cpu_smoke": _binding(paths["smoke"]), "source_binding": _binding(paths["source"]), "smoke_field": _binding(paths["field"]), "long_budget_preflight": _binding(paths["preflight"])}
    authorization = {"schema": "md_qd_swarm_t32_city_only_c3_r7_g1t1_followup_authorization_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "status": f"authorized_exactly_one_g1t1_action{index:02d}_{_role(index)}_forced_replay", "authorization_id": f"city_only_c3_r7_seed2026079701_g1t1_action{index:02d}_{_role(index)}_v1", "evidence_inputs": inputs, "effective_execution": {"layout_id": "RIVERMARK_CITY", "base_seed": 2026079701, "scenario_cell_id": "G1T1", "action_index": index, "action_role": _role(index), "action_id": action_id, "candidate_set_hash": plan.get("candidate_set_hash"), "public_state_hash": plan.get("public_state_hash"), "policy_updates": 120, "steps_per_update": 80, "parallelism": 1, "maximum_retries": 0, "replay_mode": "replay_from_episode_start", "snapshot_clone": False, "output_dir": str(paths["output"])}, "permissions": {f"g1t1_action{index:02d}_forced_replay": True, "discovery": False, "action00": False, "action01": False, "action02": False, "action03": False, "second_seed": False, "collection": False, "c3_training": False, "c4": False, "c5": False, "validation64": False, "blind128": False}, "stop_rule": "One invocation only; no retry or automatic next action is authorized.", "claim_boundary": "One City-only replay-from-episode-start follow-up only; not C3 training, RL, QD, validation, blind, map-disjoint or generalization evidence."}
    _write_new(paths["authorization"], authorization); _publish_prepared(index, paths, authorization, inputs, code)
    print(json.dumps({"authorization": _binding(paths["authorization"]), "preflight": _binding(paths["preflight"]), "gate_status": f"pass_city_only_c3_r7_g1t1_action{index:02d}_ready"}, indent=2)); return 0


def _publish_prepared(index: int, paths: dict[str, Path], authorization: dict[str, Any], inputs: dict[str, Any], code: dict[str, dict[str, Any]]) -> None:
    registry, status = _read(REGISTRY), _read(STATUS); tag = f"action{index:02d}"; entry_name = f"city_only_c3_r7_g1t1_{tag}_followup_forced_v1"; permission_key = f"city_only_c3_r7_seed2026079701_g1t1_{tag}_forced_allowed_after_preflight"
    permission = dict(registry.get("current_permission") or {}); permission.update({permission_key: True, "city_only_c3_r7_seed2026079701_g1t1_allowed": False, "city_only_c3_r7_second_seed_allowed": False, "c3_collection_allowed": False, "formal_training_allowed": False, "c4_allowed": False, "c5_allowed": False, "validation64_allowed": False, "blind128_allowed": False, "c3_reason": f"Exactly one r7/G1T1/{tag} replay is authorized after CPU gates; all later actions and downstream phases remain closed."}); registry["current_permission"] = permission
    registry[entry_name] = {"status": f"preflight_passed_one_g1t1_{tag}_{_role(index)}_forced_authorized", "within_city_only": True, "map_disjoint": False, "authorization": _binding(paths["authorization"]), "bindings": inputs, "permissions": dict(authorization["permissions"]), "claim_boundary": authorization["claim_boundary"]}
    for section in ("frozen_code", "active_train_side_code"):
        values = dict(registry.get(section) or {}); values.update(code); registry[section] = values
    c3 = dict(registry.get("c3_source_binding") or {}); current_code = dict(c3.get("current_code") or {}); current_code.update(code); c3["current_code"] = current_code; c3[f"city_only_r7_g1t1_{tag}"] = {"authorization": _binding(paths["authorization"]), "command_plan": inputs["command_plan"], "long_budget_preflight": inputs["long_budget_preflight"], "gate_status": authorization["status"]}; registry["c3_source_binding"] = c3
    authority = dict(registry.get("authority") or {}); authority.update({"active_document_authority": _binding(AUTHORITY), "active_execution_authority": _binding(ACTIVE_INDEX), f"city_only_c3_r7_g1t1_{tag}_authorization": _binding(paths["authorization"])}); registry["authority"] = authority; _atomic_json(REGISTRY, registry)
    sources = dict(status.get("sources") or {}); sources.update({"experiment_registry": _binding(REGISTRY), f"city_only_c3_r7_g1t1_{tag}_authorization": _binding(paths["authorization"]), f"city_only_c3_r7_g1t1_{tag}_replay_contract": inputs["replay_contract"], f"city_only_c3_r7_g1t1_{tag}_command_plan": inputs["command_plan"], f"city_only_c3_r7_g1t1_{tag}_source_binding": inputs["source_binding"], f"city_only_c3_r7_g1t1_{tag}_long_budget_preflight": inputs["long_budget_preflight"]}); status["sources"] = sources; status["current_permission"] = permission
    status_binding = dict(status.get("c3_source_binding") or {}); status_binding["registry_sha256"] = _sha(REGISTRY); status_binding["current_code"] = current_code; status_binding[f"city_only_r7_g1t1_{tag}"] = c3[f"city_only_r7_g1t1_{tag}"]; status["c3_source_binding"] = status_binding
    stages = dict(status.get("stage_status") or {}); stages["return_supervised_training"] = {"status": f"city_only_r7_g1t1_{tag}_{_role(index)}_forced_authorized", "reason": f"Exactly one G1T1 {tag} replay is authorized after CPU preflight."}; status["stage_status"] = stages; status["one_sentence_status"] = f"Exactly one r7 City G1T1 {tag} replay is authorized."; status["next_actions"] = [f"Run exactly one G1T1 {tag} replay, then reconcile its strict label before any later action."]; status["updated_utc"] = datetime.now(timezone.utc).isoformat(); _atomic_json(STATUS, status); _atomic_text(STATUS_MD, f"# T32 Current Status\n\nExactly one r7 `RIVERMARK_CITY`/G1T1 `{tag}` replay is authorized after CPU preflight. No later action, collection, C3 training, RL, QD, validation, blind, map-disjoint, or generalization phase is open.\n")


def execute(index: int) -> int:
    paths = _paths(index); authorization, registry, status = _read(paths["authorization"]), _read(REGISTRY), _read(STATUS); permission_key = f"city_only_c3_r7_seed2026079701_g1t1_action{index:02d}_forced_allowed_after_preflight"
    if authorization.get("status") != f"authorized_exactly_one_g1t1_action{index:02d}_{_role(index)}_forced_replay" or dict(authorization.get("permissions") or {}).get(f"g1t1_action{index:02d}_forced_replay") is not True or dict(registry.get("current_permission") or {}).get(permission_key) is not True or dict(status.get("current_permission") or {}).get(permission_key) is not True:
        raise GateError("G1 follow-up is not authorized")
    return subprocess.run([sys.executable, str(RUNNER), "--job-manifest", str(DISPATCH), "--discovery-result", str(DISCOVERY), "--baseline-result", str(ACTION00_RESULT), "--action-index", str(index), "--output-dir", str(paths["output"])], cwd=ROOT).returncode


def reconcile(index: int) -> int:
    paths = _paths(index); authorization = _read(paths["authorization"]); result_path, label_path = paths["output"] / "c3_forced_return_result.json", paths["output"] / "c3_closed_loop_label.json"; execution_path, command_plan, log_path, gate_path = paths["output"] / "c3_forced_return_execution_plan.json", paths["output"] / "c3_forced_return_command_plan.json", paths["output"] / "c3_forced_return_runtime_stdout_stderr.log", paths["output"] / "gate_decision.json"; result, label, gate = _read(result_path), _read(label_path), _read(gate_path); validate_label_payload(label)
    action = [dict(row) for row in list(_read(DISCOVERY).get("selected_actions") or [])][index]; action_id = str(dict(action.get("action") or {}).get("action_id") or ""); log = log_path.read_text(encoding="utf-8", errors="replace")
    checks = {"authorization_exact": authorization.get("status") == f"authorized_exactly_one_g1t1_action{index:02d}_{_role(index)}_forced_replay", "execution_chain": _read(execution_path).get("command_only") is False and _same(dict(_read(execution_path).get("command_plan") or {}), command_plan), "identity": result.get("status") == "pass_c3_forced_return" and result.get("layout_id") == "RIVERMARK_CITY" and result.get("scenario_cell_id") == "G1T1" and int(result.get("base_seed", -1)) == 2026079701 and int(result.get("action_index", -1)) == index and result.get("action_role") == _role(index) and result.get("candidate_action_id") == action_id, "decision_binding": result.get("candidate_set_hash") == "5145ae677c4517b8" and result.get("public_state_hash") == "af5607026245d4ef" and result.get("decision_context") == "runtime_retask" and int(result.get("decision_update_index", -1)) == 24, "strict_label": label.get("closed_loop_label_training_eligible") is True and label.get("route_executed") is True and label.get("hidden_leakage") is False and float(dict(label.get("return_weights") or {}).get("qd_score", -1.0)) == 0.0 and float(dict(label.get("return_weights") or {}).get("duplicate_coverage", -1.0)) == 0.0, "route_safety": bool(result.get("route_hash")) and bool(result.get("executed_route_hash")) and dict(result.get("rollout_metrics") or {}).get("safety_fail") is False and gate.get("quality_safety_rejected") is not True and gate.get("safety_terminated") is not True, "persistent_log_clean": all(token not in log for token in ("Traceback (most recent call last):", "Out of memory", "OOM", "PhysX ERROR", "Segmentation fault", "NaN"))}
    if not all(checks.values()):
        raise GateError(f"G1 action {index} strict reconciliation failed: {[key for key, value in checks.items() if not value]}")
    tag = f"action{index:02d}"; strict = {"schema": "md_qd_swarm_t32_city_only_c3_r7_g1t1_followup_strict_audit_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "authorization": _binding(paths["authorization"]), "command_plan": _binding(command_plan), "launch_record": _binding(paths["output"] / "c3_forced_return_launch_record.json"), "execution_plan": _binding(execution_path), "runtime_stdout_stderr_log": _binding(log_path), "gate_decision": _binding(gate_path), "forced_result": _binding(result_path), "closed_loop_label": _binding(label_path), "checks": checks, "failure_classification": "valid_runtime_opportunity_comparison" if index in (1, 2) else "valid_f9_diagnostic_execution", "realized_return_delta_vs_default": float(label.get("score", 0.0)), "gate_status": f"pass_city_only_c3_r7_g1t1_{tag}_forced_return", "next_gate": "separate_next_action_authorization_required", "claim_boundary": authorization["claim_boundary"]}; _write_new(paths["strict"], strict)
    completion = {"schema": "md_qd_swarm_t32_city_only_c3_r7_g1t1_followup_completion_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "authorization": _binding(paths["authorization"]), "strict_audit": _binding(paths["strict"]), "forced_result": _binding(result_path), "closed_loop_label": _binding(label_path), "checks": checks, "execution_summary": {"confirmed_u120": dict(result.get("rollout_metrics") or {}).get("confirmed@U120"), "aurc_confirmed": dict(result.get("rollout_metrics") or {}).get("AURC-confirmed"), "realized_return_delta_vs_default": float(label.get("score", 0.0))}, "consumed_permissions": {key: False for key in authorization["permissions"]}, "gate_status": f"pass_city_only_c3_r7_g1t1_{tag}_forced_completed", "next_gate": "separate_next_action_authorization_required", "claim_boundary": authorization["claim_boundary"]}; _write_new(paths["completion"], completion); _publish_completed(index, paths, completion); print(json.dumps({"completion": _binding(paths["completion"]), "strict_audit": _binding(paths["strict"]), "realized_return_delta_vs_default": float(label.get("score", 0.0)), "gate_status": completion["gate_status"]}, indent=2)); return 0


def _publish_completed(index: int, paths: dict[str, Path], completion: dict[str, Any]) -> None:
    registry, status = _read(REGISTRY), _read(STATUS); tag = f"action{index:02d}"; entry_name = f"city_only_c3_r7_g1t1_{tag}_followup_forced_v1"; permission_key = f"city_only_c3_r7_seed2026079701_g1t1_{tag}_forced_allowed_after_preflight"; entry = dict(registry.get(entry_name) or {})
    if entry.get("status") != f"preflight_passed_one_g1t1_{tag}_{_role(index)}_forced_authorized" or dict(entry.get("authorization") or {}) != _binding(paths["authorization"]):
        raise GateError("registry no longer binds this G1 follow-up authorization")
    entry.update({"status": f"completed_g1t1_{tag}_{_role(index)}_forced_authorization_consumed", "completion": _binding(paths["completion"]), "strict_audit": _binding(paths["strict"]), "permissions": dict(completion["consumed_permissions"]), "evidence_level": "within_city_single_followup_strict_closed_loop_label", "claim_boundary": completion["claim_boundary"]}); registry[entry_name] = entry
    permission = dict(registry.get("current_permission") or {}); permission.update({permission_key: False, "city_only_c3_r7_seed2026079701_g1t1_allowed": False, "city_only_c3_r7_second_seed_allowed": False, "c3_collection_allowed": False, "formal_training_allowed": False, "c4_allowed": False, "c5_allowed": False, "validation64_allowed": False, "blind128_allowed": False, "c3_reason": f"r7/G1T1/{tag} completed with a strict label; a separate next-action authorization is required."}); registry["current_permission"] = permission
    c3 = dict(registry.get("c3_source_binding") or {}); c3[f"city_only_r7_g1t1_{tag}_completion"] = {"completion": _binding(paths["completion"]), "strict_audit": _binding(paths["strict"]), "forced_result": _binding(paths["output"] / "c3_forced_return_result.json"), "closed_loop_label": _binding(paths["output"] / "c3_closed_loop_label.json"), "gate_status": completion["gate_status"]}; registry["c3_source_binding"] = c3; _atomic_json(REGISTRY, registry)
    sources = dict(status.get("sources") or {}); sources.update({"experiment_registry": _binding(REGISTRY), f"city_only_c3_r7_g1t1_{tag}_completion": _binding(paths["completion"]), f"city_only_c3_r7_g1t1_{tag}_strict_audit": _binding(paths["strict"]), f"city_only_c3_r7_g1t1_{tag}_forced_result": _binding(paths["output"] / "c3_forced_return_result.json"), f"city_only_c3_r7_g1t1_{tag}_closed_loop_label": _binding(paths["output"] / "c3_closed_loop_label.json")}); status["sources"] = sources; status["current_permission"] = permission
    binding = dict(status.get("c3_source_binding") or {}); binding["registry_sha256"] = _sha(REGISTRY); binding[f"city_only_r7_g1t1_{tag}_completion"] = c3[f"city_only_r7_g1t1_{tag}_completion"]; status["c3_source_binding"] = binding
    stages = dict(status.get("stage_status") or {}); stages["return_supervised_training"] = {"status": f"city_only_r7_g1t1_{tag}_{_role(index)}_forced_completed", "reason": f"One G1T1 {tag} replay completed; its authority is consumed."}; status["stage_status"] = stages; status["one_sentence_status"] = f"r7 City G1T1 {tag} strict replay is complete and its authority is consumed."; status["next_actions"] = ["Prepare only the next serial G1 action after authority audit."]; status["updated_utc"] = datetime.now(timezone.utc).isoformat(); _atomic_json(STATUS, status); _atomic_text(STATUS_MD, f"# T32 Current Status\n\nr7 `RIVERMARK_CITY`/G1T1 `{tag}` completed a strict City-only replay-from-episode-start label and consumed its authorization. No subsequent action, collection, C3 training, RL, QD, validation, blind, map-disjoint, or generalization phase is open without a separate authorization.\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("mode", choices=("prepare", "execute", "reconcile")); parser.add_argument("--action-index", required=True, type=int); args = parser.parse_args()
    if args.action_index not in (1, 2, 3):
        raise SystemExit("only action indices 1, 2, and 3 are supported")
    return {"prepare": prepare, "execute": execute, "reconcile": reconcile}[args.mode](args.action_index)


if __name__ == "__main__":
    raise SystemExit(main())
