#!/usr/bin/env python3
"""One immutable F9 follow-up action after the completed action_02 recovery."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

from manage_t32_city_only_c3_r7_action02_prelaunch_recovery import (
    ACTION00, DEBUG, DISCOVERY, DISCOVERY_AUDIT, GateError, JOB_ROOT, PLAN,
    ROOT, RUNNER, SMOKE, SOURCE_AUDIT, _atomic_json, _atomic_text, _binding,
    _gpu_baseline, _matches, _project_path, _read, _sha, _write_new,
)


R2_COMPLETION = DEBUG / "city_only_c3_r7_action02_prelaunch_recovery_completion_v1.json"
R2_AUTHORIZATION = PLAN / "T32_CITY_ONLY_C3_R7_ACTION02_PRELAUNCH_RECOVERY_AUTHORIZATION_V1_2026-07-14.json"
BINDING_BUILDER = ROOT / "scripts" / "build_t32_city_only_c3_forced_replay_binding.py"
DISPATCH = ROOT / "paper_notes" / "t32_city_only_c3_collection_dispatch_cityslate_20260713_r7" / "c3_city_only_collection_dispatch_manifest.json"
REGISTRY = PLAN / "EXPERIMENT_REGISTRY.yaml"
STATUS = PLAN / "CURRENT_STATUS.json"
STATUS_MD = PLAN / "CURRENT_STATUS.md"
ROOT_OUT = ROOT / "paper_notes" / "t32_city_only_c3_r7_action03_followup_v1_20260714"
ACTION_DIR = ROOT_OUT / "runs" / "seed2026079701" / "g0t1" / "forced_returns" / "action_03"
REPLAY_BINDING = DEBUG / "city_only_c3_r7_action03_followup_replay_binding_v1.json"
CPU_SMOKE = DEBUG / "city_only_c3_r7_action03_followup_cpu_smoke_v1.json"
SOURCE_BINDING = DEBUG / "city_only_c3_r7_action03_followup_source_binding_v1.json"
SMOKE_FIELD = DEBUG / "city_only_c3_r7_action03_followup_smoke_field_audit_v1.json"
PREFLIGHT = DEBUG / "city_only_c3_r7_action03_followup_long_budget_preflight_v1.json"
AUTHORIZATION = PLAN / "T32_CITY_ONLY_C3_R7_ACTION03_FOLLOWUP_AUTHORIZATION_V1_2026-07-14.json"
COMPLETION = DEBUG / "city_only_c3_r7_action03_followup_completion_v1.json"


def _selected() -> dict[str, Any]:
    discovery = _read(DISCOVERY)
    rows = list(discovery.get("selected_actions") or [])
    if discovery.get("status") != "pass_c3_candidate_discovery" or len(rows) != 4:
        raise GateError("r7 discovery is unavailable")
    row = dict(rows[3])
    if row.get("role") != "f9_hard_negative" or not str(dict(row.get("action") or {}).get("action_id") or ""):
        raise GateError("r7 action_03 is not the frozen F9 hard negative")
    return row


def _publish_authorized(authorization: dict[str, Any]) -> None:
    registry, status = _read(REGISTRY), _read(STATUS)
    permission = dict(registry.get("current_permission") or {})
    permission.update({
        "city_only_c3_r7_seed2026079701_g0t1_action03_followup_allowed_after_preflight": True,
        "city_only_c3_r7_seed2026079701_g0t1_nondefault_forced_allowed": False,
        "city_only_c3_r7_seed2026079701_g1t1_allowed": False,
        "city_only_c3_r7_second_seed_allowed": False,
        "c3_collection_allowed": False, "formal_training_allowed": False,
        "c4_allowed": False, "c5_allowed": False, "validation64_allowed": False, "blind128_allowed": False,
        "c3_reason": "The completed action_02 recovery permits one separately authorized F9 diagnostic action_03. F9 remains excluded from actor features and return weights; all later stages remain closed.",
    })
    registry["city_only_c3_r7_action03_followup_v1"] = {
        "status": "authorized_exactly_one_f9_action03_followup", "within_city_only": True, "map_disjoint": False,
        "predecessor_completion": _binding(R2_COMPLETION), "authorization": _binding(AUTHORIZATION),
        "replay_binding": _binding(REPLAY_BINDING), "cpu_smoke": _binding(CPU_SMOKE),
        "source_binding": _binding(SOURCE_BINDING), "smoke_field_audit": _binding(SMOKE_FIELD),
        "long_budget_preflight": _binding(PREFLIGHT), "permissions": dict(authorization["permissions"]),
        "claim_boundary": authorization["claim_boundary"],
    }
    registry["current_permission"] = permission
    _atomic_json(REGISTRY, registry)
    sources = dict(status.get("sources") or {})
    sources.update({"experiment_registry": _binding(REGISTRY), "city_only_c3_r7_action03_followup_authorization": _binding(AUTHORIZATION), "city_only_c3_r7_action03_followup_preflight": _binding(PREFLIGHT), "city_only_c3_r7_action03_followup_source_binding": _binding(SOURCE_BINDING)})
    status["sources"] = sources; status["current_permission"] = permission
    binding = dict(status.get("c3_source_binding") or {}); binding["registry_sha256"] = _sha(REGISTRY); binding["city_only_action03_followup"] = {"authorization": _binding(AUTHORIZATION), "replay_binding": _binding(REPLAY_BINDING), "source_binding": _binding(SOURCE_BINDING)}; status["c3_source_binding"] = binding
    stages = dict(status.get("stage_status") or {}); stages["return_supervised_training"] = {"status": "city_only_r7_action03_followup_authorized", "reason": "The fourth fixed r7 candidate is authorized exactly once as F9 diagnostic evidence. No collection or training is authorized."}; status["stage_status"] = stages
    status["one_sentence_status"] = "One separately versioned F9 action_03 follow-up is authorized; no other C3 rollout or downstream stage is open."; status["next_actions"] = ["Run exactly one action_03 F9 replay, then audit the complete G0T1 four-action slate."]; status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    _atomic_text(STATUS_MD, "# T32 Current Status\n\nOne separately versioned r7 `RIVERMARK_CITY`/G0T1 `action_03` F9 diagnostic follow-up is authorized after the completed action_02 recovery. F9 is excluded from actor features and return weights. All other rollouts, collection, training, C4/C5, validation and blind remain closed.\n")


def prepare() -> int:
    completion = _read(R2_COMPLETION)
    if completion.get("gate_status") != "pass_city_only_c3_r7_action02_prelaunch_recovery_completed":
        raise GateError("action_02 recovery is not strictly complete")
    if any(path.exists() for path in (ROOT_OUT, REPLAY_BINDING, CPU_SMOKE, SOURCE_BINDING, SMOKE_FIELD, PREFLIGHT, AUTHORIZATION, COMPLETION)):
        raise GateError("action_03 follow-up artifacts already exist")
    selected = _selected(); action_id = str(dict(selected["action"])["action_id"])
    ROOT_OUT.mkdir(parents=True, exist_ok=False)
    protocol = {"schema": "md_qd_swarm_t32_city_only_c3_r7_action03_followup_protocol_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "predecessor_completion": _binding(R2_COMPLETION), "fixed_execution": {"layout_id": "RIVERMARK_CITY", "seed": 2026079701, "scenario": "G0T1", "action_index": 3, "action_role": "f9_hard_negative", "action_id": action_id, "policy_updates": 120, "steps_per_update": 80, "parallelism": 1, "retry": 0}, "f9_contract": {"actor_feature_weight": 0.0, "return_weight": 0.0, "role": "diagnostic_evaluation_stratum"}, "isaac_started": False, "claim_boundary": "One F9 diagnostic action only; not C3 training, RL, QD, generalization, validation or blind evidence."}
    _write_new(ROOT_OUT / "followup_protocol.json", protocol)
    commands = [
        [sys.executable, str(BINDING_BUILDER), "--dispatch", str(DISPATCH), "--discovery-result", str(DISCOVERY), "--strict-discovery-audit", str(DISCOVERY_AUDIT), "--job-id", "city_only_c3_seed2026079701_g0t1", "--followup-output-dir", str(ACTION_DIR), "--output", str(REPLAY_BINDING)],
        [sys.executable, str(RUNNER), "--job-manifest", str(DISPATCH), "--discovery-result", str(DISCOVERY), "--replay-binding", str(REPLAY_BINDING), "--action-index", "3", "--output-dir", str(ACTION_DIR), "--baseline-result", str(ACTION00), "--command-only"],
        [sys.executable, str(SMOKE), "--dispatch", str(DISPATCH), "--discovery-result", str(DISCOVERY), "--replay-binding", str(REPLAY_BINDING), "--baseline-result", str(ACTION00), "--action-index", "3", "--output-dir", str(ACTION_DIR), "--output", str(CPU_SMOKE), "--verify-existing-command-plan"],
        [sys.executable, str(SOURCE_AUDIT), "--replay-binding", str(REPLAY_BINDING), "--cpu-smoke", str(CPU_SMOKE), "--output", str(SOURCE_BINDING)],
    ]
    for command in commands:
        run = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, encoding="utf-8", errors="replace")
        if run.returncode != 0:
            raise GateError(run.stderr or run.stdout)
    plan, smoke, source = _read(ACTION_DIR / "c3_forced_return_command_plan.json"), _read(CPU_SMOKE), _read(SOURCE_BINDING)
    checks = {
        "predecessor_complete": completion.get("gate_status") == "pass_city_only_c3_r7_action02_prelaunch_recovery_completed",
        "fixed_f9_identity": plan.get("action_index") == 3 and plan.get("action_id") == action_id and plan.get("candidate_set_hash") == "5145ae677c4517b8" and plan.get("public_state_hash") == "af5607026245d4ef",
        "default_baseline": _matches(dict(plan.get("baseline_result") or {}), ACTION00),
        "u120_one_lane": "120" in plan["e8g_command"] and "80" in plan["e8g_command"] and "legacy_hover_pd" in plan["e8g_command"],
        "cpu_source_gates": smoke.get("gate_status") == "pass_city_only_c3_forced_return_v2_cpu_smoke" and str(source.get("gate_status") or "").startswith("pass_") and smoke.get("isaac_started") is False and source.get("isaac_started") is False,
        "f9_exclusion": protocol["f9_contract"]["actor_feature_weight"] == 0.0 and protocol["f9_contract"]["return_weight"] == 0.0,
        "output_isolated": ACTION_DIR.is_relative_to(ROOT_OUT) and not ACTION_DIR.is_relative_to(JOB_ROOT) and all(_project_path(path) for path in (ROOT_OUT, ACTION_DIR, REPLAY_BINDING, CPU_SMOKE, SOURCE_BINDING)),
        "no_execution_started": not any((ACTION_DIR / name).exists() for name in ("c3_forced_return_execution_plan.json", "c3_forced_return_result.json", "c3_closed_loop_label.json", "gate_decision.json")),
    }
    base = {"created_utc": datetime.now(timezone.utc).isoformat(), "protocol": _binding(ROOT_OUT / "followup_protocol.json"), "predecessor_completion": _binding(R2_COMPLETION), "dispatch": _binding(DISPATCH), "discovery": _binding(DISCOVERY), "replay_binding": _binding(REPLAY_BINDING), "cpu_smoke": _binding(CPU_SMOKE), "source_binding": _binding(SOURCE_BINDING), "command_plan": _binding(ACTION_DIR / "c3_forced_return_command_plan.json"), "checks": checks, "effective_execution": protocol["fixed_execution"], "gpu_baseline": _gpu_baseline(), "isaac_started": False, "long_rollout_started": False}
    _write_new(SMOKE_FIELD, {"schema": "md_qd_swarm_t32_city_only_c3_r7_action03_followup_smoke_field_audit_v1", **base, "gate_status": "pass_city_only_c3_r7_action03_followup_smoke_field" if all(checks.values()) else "fail_city_only_c3_r7_action03_followup_smoke_field"})
    _write_new(PREFLIGHT, {"schema": "md_qd_swarm_t32_city_only_c3_r7_action03_followup_long_budget_preflight_v1", **base, "smoke_field_audit": _binding(SMOKE_FIELD), "estimated_wall_clock_minutes": 8.0, "vram_strategy": "one Isaac process; record GPU baseline; no concurrent lane", "gate_status": "pass_city_only_c3_r7_action03_followup_long_budget_preflight" if all(checks.values()) else "fail_city_only_c3_r7_action03_followup_long_budget_preflight"})
    if not all(checks.values()):
        raise GateError(f"action_03 preflight failed: {[name for name, value in checks.items() if not value]}")
    authorization = {"schema": "md_qd_swarm_t32_city_only_c3_r7_action03_followup_authorization_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "status": "authorized_exactly_one_f9_action03_followup", "authorization_id": "city_only_c3_r7_seed2026079701_g0t1_action03_followup_v1", "evidence_inputs": {**base, "smoke_field_audit": _binding(SMOKE_FIELD), "long_budget_preflight": _binding(PREFLIGHT)}, "effective_execution": protocol["fixed_execution"], "permissions": {"r7_seed2026079701_g0t1_action03_followup_forced_replay": True, "action02": False, "g1t1": False, "second_seed": False, "collection": False, "c3_training": False, "c4": False, "c5": False, "validation64": False, "blind128": False}, "stop_rule": "One invocation only. Any execution outcome consumes this authorization; no other action or downstream phase is automatic.", "claim_boundary": "One City-only F9 diagnostic replay from episode start. F9 remains excluded from actor features/ranking and return weights; this is not C3 training, RL, QD, map-disjoint, validation, blind or generalization evidence."}
    _write_new(AUTHORIZATION, authorization); _publish_authorized(authorization)
    print(json.dumps({"authorization": _binding(AUTHORIZATION), "preflight": _binding(PREFLIGHT), "gate_status": "pass_city_only_c3_r7_action03_followup_ready"}, indent=2))
    return 0


def execute() -> int:
    authorization, registry, status = _read(AUTHORIZATION), _read(REGISTRY), _read(STATUS)
    key = "city_only_c3_r7_seed2026079701_g0t1_action03_followup_allowed_after_preflight"
    if authorization.get("status") != "authorized_exactly_one_f9_action03_followup" or dict(authorization.get("permissions") or {}).get("r7_seed2026079701_g0t1_action03_followup_forced_replay") is not True or dict(registry.get("current_permission") or {}).get(key) is not True or dict(status.get("current_permission") or {}).get(key) is not True:
        raise GateError("action_03 follow-up is not authorized")
    return subprocess.run([sys.executable, str(RUNNER), "--job-manifest", str(DISPATCH), "--discovery-result", str(DISCOVERY), "--replay-binding", str(REPLAY_BINDING), "--action-index", "3", "--output-dir", str(ACTION_DIR), "--baseline-result", str(ACTION00)], cwd=ROOT).returncode


def reconcile() -> int:
    authorization, result, label, execution, launch, gate = _read(AUTHORIZATION), _read(ACTION_DIR / "c3_forced_return_result.json"), _read(ACTION_DIR / "c3_closed_loop_label.json"), _read(ACTION_DIR / "c3_forced_return_execution_plan.json"), _read(ACTION_DIR / "c3_forced_return_launch_record.json"), _read(ACTION_DIR / "gate_decision.json")
    log = ACTION_DIR / "c3_forced_return_runtime_stdout_stderr.log"
    checks = {"authorization": authorization.get("status") == "authorized_exactly_one_f9_action03_followup", "execution_chain": execution.get("isaac_started") is True and launch.get("isaac_started") is False and _matches(dict(execution.get("launch_record") or {}), ACTION_DIR / "c3_forced_return_launch_record.json"), "identity": result.get("status") == "pass_c3_forced_return" and result.get("action_index") == 3 and result.get("action_role") == "f9_hard_negative" and result.get("candidate_set_hash") == "5145ae677c4517b8" and result.get("public_state_hash") == "af5607026245d4ef" and bool(result.get("route_hash")) and bool(result.get("executed_route_hash")), "strict_label": label.get("closed_loop_label_training_eligible") is True and label.get("route_executed") is True and label.get("hidden_leakage") is False and float(dict(label.get("return_weights") or {}).get("qd_score", -1)) == 0.0 and float(dict(label.get("return_weights") or {}).get("duplicate_coverage", -1)) == 0.0, "safety": not bool(gate.get("quality_safety_rejected")) and not bool(gate.get("safety_terminated")), "log": log.is_file() and log.stat().st_size > 0}
    if not all(checks.values()):
        raise GateError(f"action_03 strict reconciliation failed: {[name for name, value in checks.items() if not value]}")
    strict_path = ACTION_DIR / "c3_forced_return_strict_audit_v1.json"; _write_new(strict_path, {"schema": "md_qd_swarm_t32_city_only_c3_r7_action03_followup_strict_audit_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "authorization": _binding(AUTHORIZATION), "checks": checks, "execution_plan": _binding(ACTION_DIR / "c3_forced_return_execution_plan.json"), "launch_record": _binding(ACTION_DIR / "c3_forced_return_launch_record.json"), "runtime_log": _binding(log), "forced_result": _binding(ACTION_DIR / "c3_forced_return_result.json"), "closed_loop_label": _binding(ACTION_DIR / "c3_closed_loop_label.json"), "f9_contract": {"actor_feature_weight": 0.0, "return_weight": 0.0}, "realized_return_delta_vs_default": label.get("score"), "gate_status": "pass_city_only_c3_r7_action03_followup_forced_return", "claim_boundary": authorization["claim_boundary"]})
    _write_new(COMPLETION, {"schema": "md_qd_swarm_t32_city_only_c3_r7_action03_followup_completion_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "authorization": _binding(AUTHORIZATION), "strict_audit": _binding(strict_path), "forced_result": _binding(ACTION_DIR / "c3_forced_return_result.json"), "closed_loop_label": _binding(ACTION_DIR / "c3_closed_loop_label.json"), "checks": checks, "gate_status": "pass_city_only_c3_r7_action03_followup_completed", "next_gate": "audit_complete_g0t1_four_action_slate", "claim_boundary": authorization["claim_boundary"]})
    registry, status = _read(REGISTRY), _read(STATUS); entry = dict(registry["city_only_c3_r7_action03_followup_v1"]); entry.update({"status": "completed_action03_followup_authorization_consumed", "completion": _binding(COMPLETION), "strict_audit": _binding(strict_path), "permissions": {key: False for key in authorization["permissions"]}}); registry["city_only_c3_r7_action03_followup_v1"] = entry
    permission = dict(registry.get("current_permission") or {}); permission["city_only_c3_r7_seed2026079701_g0t1_action03_followup_allowed_after_preflight"] = False; permission["c3_reason"] = "r7 G0T1 now has four strict labels. Audit the slate before any G1T1 or collection decision."; registry["current_permission"] = permission; _atomic_json(REGISTRY, registry)
    sources = dict(status.get("sources") or {}); sources.update({"experiment_registry": _binding(REGISTRY), "city_only_c3_r7_action03_followup_completion": _binding(COMPLETION), "city_only_c3_r7_action03_followup_strict_audit": _binding(strict_path)}); status["sources"] = sources; status["current_permission"] = permission
    binding = dict(status.get("c3_source_binding") or {}); binding["registry_sha256"] = _sha(REGISTRY); binding["city_only_action03_followup_completion"] = _binding(COMPLETION); status["c3_source_binding"] = binding
    stages = dict(status.get("stage_status") or {}); stages["return_supervised_training"] = {"status": "city_only_r7_g0t1_four_action_slate_pending_audit", "reason": "action_00/action_01/action_02/action_03 strict labels exist; a four-action slate audit is required before any G1T1 or collection gate."}; status["stage_status"] = stages; status["one_sentence_status"] = "r7 G0T1 four action labels are complete pending strict slate audit."; status["next_actions"] = ["Audit the four-action G0T1 slate; do not start G1T1 until it passes."]; status["updated_utc"] = datetime.now(timezone.utc).isoformat(); _atomic_json(STATUS, status)
    _atomic_text(STATUS_MD, "# T32 Current Status\n\nr7 G0T1 now has four strict forced-return labels, including a separately versioned F9 diagnostic action_03. The F9 label is excluded from actor features and return weighting. A strict four-action slate audit is required before any G1T1 decision; collection, training, C4/C5, validation and blind remain closed.\n")
    print(json.dumps({"completion": _binding(COMPLETION), "strict_audit": _binding(strict_path), "return_delta": label.get("score"), "gate_status": "pass_city_only_c3_r7_action03_followup_completed"}, indent=2)); return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("mode", choices=("prepare", "execute", "reconcile")); args = parser.parse_args()
    return {"prepare": prepare, "execute": execute, "reconcile": reconcile}[args.mode]()


if __name__ == "__main__":
    raise SystemExit(main())
