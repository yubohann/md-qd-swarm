#!/usr/bin/env python3
"""Run the r8 City-only G1T1 C3 discovery lane exactly once.

This is an independent r8 executor, rather than a patch to the historical
G0/r7 managers.  It owns only the fresh r8 G1 shard and makes the launch,
runtime log, strict audit, and authority transition immutable.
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
AUTHORITY = PLAN / "T32_ACTIVE_DOCUMENT_AUTHORITY_2026-07-12.json"
ACTIVE_INDEX = PLAN / "ACTIVE_PLAN_SET_2026-07-12" / "00_INDEX_AND_AUTHORITY.md"
DISPATCH = ROOT / "paper_notes" / "t32_city_only_c3_collection_dispatch_cityslate_20260714_r8" / "c3_city_only_collection_dispatch_manifest.json"
JOB_ID = "city_only_c3_seed2026079702_g1t1"
OUTPUT = DISPATCH.parent / "runs" / "seed2026079702" / "g1t1"
DEBUG = ROOT / "debug" / "t32_systemic_audit_20260714"
PREFLIGHT = DEBUG / "city_only_c3_seed2026079702_g1t1_discovery_preflight_v1.json"
RUNTIME_LOG = OUTPUT / "c3_candidate_discovery_runtime_stdout_stderr.log"
STRICT_AUDIT = DEBUG / "city_only_c3_seed2026079702_g1t1_discovery_strict_audit_v1.json"
COMPLETION = DEBUG / "city_only_c3_seed2026079702_g1t1_discovery_completion_v1.json"
AUTHORIZATION = PLAN / "T32_CITY_ONLY_C3_COLLECTION_FIRST_BLOCK_G1T1_DISCOVERY_AUTHORIZATION_V1_2026-07-14.json"
G0_SLATE = DEBUG / "city_only_c3_seed2026079702_g0t1_four_action_slate_audit_v1.json"
RUNNER = ROOT / "scripts" / "run_t32_c3_candidate_discovery.py"
AUDITOR = ROOT / "scripts" / "audit_t32_city_only_c3_collection_discovery.py"


class GateError(ValueError):
    """Raised when an r8 G1 discovery transition is not legal."""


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
    return path.is_file() and Path(str(row.get("path") or "")).resolve() == path.resolve() and str(row.get("sha256") or "") == _sha(path)


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + "\n"
    try:
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(rendered)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as exc:
        raise GateError(f"refusing to overwrite immutable artifact: {path}") from exc


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    rendered = json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + "\n"
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(rendered)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _atomic_text(path: Path, text: str) -> None:
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _job() -> tuple[dict[str, Any], dict[str, Any]]:
    manifest = dispatch_loader.validate(DISPATCH)
    rows = [dict(row) for row in manifest.get("jobs") or [] if str(row.get("job_id") or "") == JOB_ID]
    if len(rows) != 1:
        raise GateError("r8 dispatch does not contain exactly one G1 job")
    job = rows[0]
    checks = {
        "r8_city_g1_identity": (
            job.get("layout_id") == "RIVERMARK_CITY"
            and int(job.get("base_seed", -1)) == 2026079702
            and job.get("scenario_cell_id") == "G1T1"
            and job.get("geometry_owner") == "G1"
            and job.get("runtime_overlay") == "T1_F4_F5"
            and job.get("within_city_only") is True
            and job.get("map_disjoint") is False
            and job.get("layout_split_role") == "fresh_city_train"
            and Path(str(job.get("output_dir") or "")).resolve() == OUTPUT.resolve()
        ),
        "g1_target_pair_contract": "G1T0=G1T1" in str(job.get("target_pairing") or ""),
        "u120_four_action_budget": (
            int(manifest.get("budget", {}).get("candidate_discovery_policy_updates", -1)) == 120
            and int(manifest.get("budget", {}).get("steps_per_update", -1)) == 80
            and int(manifest.get("budget", {}).get("maximum_forced_actions_per_decision", -1)) == 4
        ),
        "c1b_ranker_controller_bound": all(
            bool(dict(manifest.get("checkpoints", {}).get(name) or {}).get("sha256"))
            for name in ("c1b_warm_start", "descriptor_cell_ranker", "base_policy")
        ) and manifest.get("runtime_control_contract", {}).get("low_level_controller") == "legacy_hover_pd",
        "zero_qd_f6_return_weights": (
            float(dict(manifest.get("return_contract", {}).get("weights") or {}).get("qd_score", -1)) == 0.0
            and float(dict(manifest.get("return_contract", {}).get("weights") or {}).get("duplicate_coverage", -1)) == 0.0
        ),
        "f9_exclusion_and_sealed_splits": (
            manifest.get("candidate_sampling", {}).get("teacher_score_sampling_allowed") is False
            and manifest.get("execution_boundary", {}).get("validation64_allowed") is False
            and manifest.get("execution_boundary", {}).get("blind128_allowed") is False
        ),
    }
    if not all(checks.values()):
        raise GateError(f"r8 G1 dispatch contract failed: {[name for name, value in checks.items() if not value]}")
    return manifest, job


def _g0_slate_passes() -> bool:
    slate = _read(G0_SLATE)
    return (
        slate.get("gate_status") == "pass_city_only_c3_g0t1_four_action_forced_slate"
        and slate.get("strict_execution_and_label_chain_pass") is True
        and slate.get("nondefault_return_difference_observed") is True
    )


def _code() -> dict[str, dict[str, Any]]:
    return {
        "city_only_collection_r8_g1t1_discovery_executor": _binding(Path(__file__)),
        "c3_candidate_discovery_runner": _binding(RUNNER),
        "city_only_collection_discovery_auditor": _binding(AUDITOR),
    }


def _command(*, command_only: bool) -> list[str]:
    command = [sys.executable, str(RUNNER), "--job-manifest", str(DISPATCH), "--job-id", JOB_ID, "--output-dir", str(OUTPUT)]
    if command_only:
        command.append("--command-only")
    return command


def _assert_preflight_state() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    if any(path.exists() for path in (PREFLIGHT, AUTHORIZATION, STRICT_AUDIT, COMPLETION, RUNTIME_LOG)) or OUTPUT.exists():
        raise GateError("r8 G1 discovery artifacts/output already exist; refusing a second launch")
    manifest, job = _job()
    registry, status = _read(REGISTRY), _read(STATUS)
    if dict(registry.get("current_permission") or {}) != dict(status.get("current_permission") or {}):
        raise GateError("registry/status permission drift")
    if not _g0_slate_passes():
        raise GateError("completed r8 G0 four-action slate is not a passing predecessor")
    g0 = dict(registry.get("city_only_c3_collection_first_block_g0t1") or {})
    followup = dict(registry.get("city_only_c3_collection_followup_active_action") or {})
    if (
        g0.get("status") != "action00_default_forced_completed_authorization_consumed"
        or followup.get("status") != "completed_followup_forced_authorization_consumed"
        or int(followup.get("action_index", -1)) != 3
    ):
        raise GateError("G0 four-action authority completion is absent")
    return manifest, job, registry


def _publish_authorized(registry: dict[str, Any], preflight: dict[str, Any], authorization: dict[str, Any]) -> None:
    permission = dict(registry.get("current_permission") or {})
    permission.update({
        "city_only_collection_first_block_g1t1_discovery_allowed_after_preflight": True,
        "city_only_collection_first_block_g1t1_action00_default_forced_allowed_after_preflight": False,
        "city_only_collection_followup_forced_allowed_after_preflight": False,
        "c3_collection_allowed": False, "formal_training_allowed": False, "c4_allowed": False,
        "c5_allowed": False, "validation64_allowed": False, "blind128_allowed": False,
        "c3_reason": "r8 G0T1 four-action slate is complete. Exactly one r8 G1T1 discovery is authorized; no forced replay, seed expansion, collection, or training is authorized.",
    })
    registry["current_permission"] = permission
    registry["city_only_c3_collection_first_block_g1t1"] = {
        "status": "discovery_authorized_exactly_once", "dispatch": _binding(DISPATCH),
        "preflight": _binding(PREFLIGHT), "authorization": _binding(AUTHORIZATION),
        "permissions": dict(authorization["permissions"]),
        "within_city_only": True, "map_disjoint": False,
        "claim_boundary": authorization["claim_boundary"],
    }
    source = dict(registry.get("c3_source_binding") or {})
    current = dict(source.get("current_code") or {})
    current.update(_code())
    source["current_code"] = current
    registry["c3_source_binding"] = source
    authority = dict(registry.get("authority") or {})
    authority.update({"active_document_authority": _binding(AUTHORITY), "active_execution_authority": _binding(ACTIVE_INDEX), "city_only_c3_r8_g1t1_discovery_authorization": _binding(AUTHORIZATION)})
    registry["authority"] = authority
    _atomic_json(REGISTRY, registry)

    status = _read(STATUS)
    sources = dict(status.get("sources") or {})
    sources.update({"experiment_registry": _binding(REGISTRY), "city_only_c3_r8_g1t1_discovery_preflight": _binding(PREFLIGHT), "city_only_c3_r8_g1t1_discovery_authorization": _binding(AUTHORIZATION)})
    status["sources"] = sources
    status["current_permission"] = permission
    binding = dict(status.get("c3_source_binding") or {})
    binding.update({"registry_sha256": _sha(REGISTRY), "current_code": current})
    status["c3_source_binding"] = binding
    stages = dict(status.get("stage_status") or {})
    stages["return_supervised_training"] = {"status": "city_only_r8_g1t1_discovery_authorized", "reason": permission["c3_reason"]}
    status["stage_status"] = stages
    status["one_sentence_status"] = "r8 City G1T1 discovery is authorized exactly once after CPU-only preflight."
    status["next_actions"] = ["Run exactly one seed2026079702/G1T1 discovery, then finalize its strict audit before a default replay."]
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    _atomic_text(STATUS_MD, "# T32 Current Status\n\nr8 `RIVERMARK_CITY`/seed `2026079702`/G1T1 discovery is authorized exactly once at U120 with one Isaac process and zero retries. No forced replay, additional seed, collection, C3 training, C4/C5, validation or blind phase is authorized.\n")


def preflight() -> int:
    manifest, job, registry = _assert_preflight_state()
    compiled = subprocess.run([sys.executable, "-m", "py_compile", str(RUNNER), str(AUDITOR), str(Path(__file__))], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if compiled.returncode:
        raise GateError(compiled.stderr or compiled.stdout)
    command_only = subprocess.run(_command(command_only=True), cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if command_only.returncode:
        raise GateError(command_only.stderr or command_only.stdout)
    plan = OUTPUT / "c3_candidate_discovery_plan.json"
    plan_payload = _read(plan)
    checks = {
        "g0_four_action_predecessor_passed": _g0_slate_passes(),
        "py_compile_passed": compiled.returncode == 0,
        "command_only_passed": command_only.returncode == 0,
        "immutable_command_plan": plan_payload.get("command_only") is True and plan_payload.get("gate_status") == "pass_c3_candidate_discovery_command_only" and plan_payload.get("job_id") == JOB_ID and plan_payload.get("isaac_started") is False,
        "exact_r8_g1_job": str(plan_payload.get("job_id") or "") == JOB_ID,
        "u120_single_lane_no_retry": int(manifest["budget"]["candidate_discovery_policy_updates"]) == 120 and int(manifest["budget"]["steps_per_update"]) == 80 and int(manifest["budget"]["maximum_parallel_isaac_processes"]) >= 1,
        "output_isolated_outside_f": OUTPUT.is_relative_to(ROOT) and OUTPUT.drive.upper() != "F:",
    }
    payload = {"schema": "md_qd_swarm_t32_city_only_c3_r8_g1t1_discovery_preflight_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "dispatch": {**_binding(DISPATCH), "payload_sha256": manifest.get("payload_sha256")}, "g0_four_action_slate": _binding(G0_SLATE), "command_plan": _binding(plan), "current_code": _code(), "machine_contract": _binding(PLAN / "T32_MACHINE_CONTRACT_2026-07-11.json"), "execution": {"layout_id": "RIVERMARK_CITY", "base_seed": 2026079702, "scenario_cell_id": "G1T1", "forced_actions": 0, "policy_updates": 120, "steps_per_update": 80, "parallelism": 1, "retries": 0, "vram_strategy": "record GPU baseline; one Isaac process", "output_dir": str(OUTPUT)}, "checks": checks, "isaac_started": False, "long_rollout_started": False, "gate_status": "pass_city_only_c3_r8_g1t1_discovery_preflight" if all(checks.values()) else "fail_city_only_c3_r8_g1t1_discovery_preflight", "claim_boundary": "CPU-only preflight for one City-only G1T1 discovery. It is not a forced return, collection, C3 training, true RL, QD, validation, blind, or generalization result."}
    _write_new(PREFLIGHT, payload)
    if not all(checks.values()):
        raise GateError(f"G1 discovery preflight failed: {[name for name, value in checks.items() if not value]}")
    authorization = {"schema": "md_qd_swarm_t32_city_only_c3_r8_g1t1_discovery_authorization_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "authorization_id": "city_only_c3_seed2026079702_g1t1_discovery_v1", "status": "authorized_exactly_one_city_only_c3_r8_g1t1_discovery", "evidence_inputs": {"dispatch": _binding(DISPATCH), "g0_four_action_slate": _binding(G0_SLATE), "preflight": _binding(PREFLIGHT), "command_plan": _binding(plan)}, "effective_execution": payload["execution"], "permissions": {"this_g1t1_discovery": True, "forced_actions": False, "second_seed": False, "collection": False, "c3_training": False, "c4": False, "c5": False, "validation64": False, "blind128": False}, "stop_rule": "Exactly one invocation; any result consumes this authorization. No retry, forced replay, expansion, or training is automatic.", "claim_boundary": "One City-only r8 G1T1 discovery from episode start. It is not a forced return label, C3 training, true RL, QD, map-disjoint, validation, blind, or generalization authorization."}
    _write_new(AUTHORIZATION, authorization)
    _publish_authorized(registry, payload, authorization)
    print(json.dumps({"preflight": _binding(PREFLIGHT), "authorization": _binding(AUTHORIZATION), "gate_status": payload["gate_status"]}, indent=2))
    return 0


def _authorized() -> dict[str, Any]:
    authorization, registry, status = _read(AUTHORIZATION), _read(REGISTRY), _read(STATUS)
    if authorization.get("status") != "authorized_exactly_one_city_only_c3_r8_g1t1_discovery" or dict(authorization.get("permissions") or {}).get("this_g1t1_discovery") is not True:
        raise GateError("G1 discovery authorization is absent or consumed")
    if dict(registry.get("current_permission") or {}).get("city_only_collection_first_block_g1t1_discovery_allowed_after_preflight") is not True or dict(status.get("current_permission") or {}).get("city_only_collection_first_block_g1t1_discovery_allowed_after_preflight") is not True:
        raise GateError("authority state does not permit the G1 discovery")
    evidence = dict(authorization.get("evidence_inputs") or {})
    if not _same(dict(evidence.get("dispatch") or {}), DISPATCH) or not _same(dict(evidence.get("preflight") or {}), PREFLIGHT):
        raise GateError("authorization dispatch/preflight binding drifted")
    return authorization


def execute() -> int:
    _authorized()
    completed = subprocess.run(_command(command_only=False), cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    _atomic_text(RUNTIME_LOG, (completed.stdout or "") + "\n--- STDERR ---\n" + (completed.stderr or ""))
    print(json.dumps({"authorization": _binding(AUTHORIZATION), "runtime_log": _binding(RUNTIME_LOG), "returncode": completed.returncode, "output_dir": str(OUTPUT)}, indent=2))
    return completed.returncode


def reconcile() -> int:
    authorization = _authorized()
    result = OUTPUT / "c3_candidate_discovery_result.json"
    gate = OUTPUT / "gate_decision.json"
    telemetry = OUTPUT / "live_cf2x_city_policy_telemetry.json"
    live = OUTPUT / "live_run_status.json"
    required = (result, gate, telemetry, live, RUNTIME_LOG)
    if any(not path.is_file() for path in required):
        raise GateError("G1 discovery execution chain is incomplete")
    command = [sys.executable, str(AUDITOR), "--dispatch", str(DISPATCH), "--job-id", JOB_ID, "--expected-scenario-cell", "G1T1", "--expected-geometry-owner", "G1", "--expected-base-seed", "2026079702", "--expected-layout-split-role", "fresh_city_train", "--discovery-result", str(result), "--gate", str(gate), "--telemetry", str(telemetry), "--live-status", str(live), "--runtime-warning-log", str(RUNTIME_LOG), "--output", str(STRICT_AUDIT)]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if completed.returncode:
        raise GateError(completed.stderr or completed.stdout)
    strict = _read(STRICT_AUDIT)
    checks = {"authorization_exact": _same(dict(authorization.get("evidence_inputs", {}).get("dispatch") or {}), DISPATCH), "strict_audit_passed": strict.get("gate_status") == "pass_city_only_c3_collection_discovery_strict_lineage_and_runtime_opportunity", "runtime_log_persisted": RUNTIME_LOG.is_file(), "result_bound_to_dispatch": _same(dict(_read(result).get("dispatch_manifest") or {}), DISPATCH)}
    completion = {"schema": "md_qd_swarm_t32_city_only_c3_r8_g1t1_discovery_completion_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "authorization": _binding(AUTHORIZATION), "preflight": _binding(PREFLIGHT), "strict_audit": _binding(STRICT_AUDIT), "discovery_result": _binding(result), "runtime_log": _binding(RUNTIME_LOG), "checks": checks, "consumed_permissions": {key: False for key in authorization["permissions"]}, "isaac_started": True, "long_rollout_started": True, "gate_status": "pass_city_only_c3_r8_g1t1_discovery_completion_reconciled" if all(checks.values()) else "fail_city_only_c3_r8_g1t1_discovery_completion_reconciled", "next_gate": "g1t1_action00_cpu_preflight_only", "claim_boundary": authorization["claim_boundary"]}
    _write_new(COMPLETION, completion)
    if not all(checks.values()):
        raise GateError(f"G1 discovery completion failed: {[name for name, value in checks.items() if not value]}")
    registry, status = _read(REGISTRY), _read(STATUS)
    entry = dict(registry.get("city_only_c3_collection_first_block_g1t1") or {})
    entry.update({"status": "discovery_completed_authorization_consumed", "discovery_result": _binding(result), "runtime_log": _binding(RUNTIME_LOG), "strict_discovery_audit": _binding(STRICT_AUDIT), "completion": _binding(COMPLETION), "permissions": completion["consumed_permissions"], "within_city_only": True, "map_disjoint": False, "claim_boundary": authorization["claim_boundary"]})
    registry["city_only_c3_collection_first_block_g1t1"] = entry
    permission = dict(registry.get("current_permission") or {})
    permission.update({"city_only_collection_first_block_g1t1_discovery_allowed_after_preflight": False, "city_only_collection_first_block_g1t1_action00_default_forced_allowed_after_preflight": False, "c3_collection_allowed": False, "formal_training_allowed": False, "c4_allowed": False, "c5_allowed": False, "validation64_allowed": False, "blind128_allowed": False, "c3_reason": "r8 G1T1 discovery completed with strict City-only runtime opportunity and lineage. A separate G1 action_00 default preflight is required; no expansion or training is authorized."})
    registry["current_permission"] = permission
    source = dict(registry.get("c3_source_binding") or {})
    source["city_only_r8_g1t1_discovery_completion"] = {"completion": _binding(COMPLETION), "strict_audit": _binding(STRICT_AUDIT), "discovery_result": _binding(result), "gate_status": completion["gate_status"]}
    registry["c3_source_binding"] = source
    _atomic_json(REGISTRY, registry)
    sources = dict(status.get("sources") or {})
    sources.update({"experiment_registry": _binding(REGISTRY), "city_only_c3_r8_g1t1_discovery_completion": _binding(COMPLETION), "city_only_c3_r8_g1t1_discovery_strict_audit": _binding(STRICT_AUDIT), "city_only_c3_r8_g1t1_discovery_result": _binding(result)})
    status["sources"] = sources
    status["current_permission"] = permission
    binding = dict(status.get("c3_source_binding") or {})
    binding.update({"registry_sha256": _sha(REGISTRY), "city_only_r8_g1t1_discovery_completion": source["city_only_r8_g1t1_discovery_completion"]})
    status["c3_source_binding"] = binding
    stages = dict(status.get("stage_status") or {})
    stages["return_supervised_training"] = {"status": "city_only_r8_g1t1_discovery_completed_action00_preflight_required", "reason": permission["c3_reason"]}
    status["stage_status"] = stages
    status["one_sentence_status"] = "r8 City G1T1 discovery completed with strict lineage; G1 action_00 needs a separate CPU preflight."
    status["next_actions"] = ["Prepare one G1T1 action_00 default forced replay; do not start non-default actions, another seed, collection, or training."]
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    _atomic_text(STATUS_MD, "# T32 Current Status\n\nr8 `RIVERMARK_CITY`/seed `2026079702`/G1T1 discovery completed with strict within-City runtime-opportunity and lineage evidence. A separate action_00 default forced-return CPU preflight is required before any G1 replay. No collection, C3 training, C4/C5, validation or blind run is open.\n")
    print(json.dumps({"completion": _binding(COMPLETION), "strict_audit": _binding(STRICT_AUDIT), "gate_status": completion["gate_status"]}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "execute", "reconcile"))
    args = parser.parse_args()
    return {"preflight": preflight, "execute": execute, "reconcile": reconcile}[args.mode]()


if __name__ == "__main__":
    raise SystemExit(main())
