#!/usr/bin/env python3
"""Prepare, execute, and reconcile one separately authorized r7 G1T1 discovery."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import run_t32_c3_candidate_discovery as discovery
import t32_city_only_c3_r7_g1t1_dispatch as g1_dispatch


PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
REGISTRY = PLAN / "EXPERIMENT_REGISTRY.yaml"
STATUS = PLAN / "CURRENT_STATUS.json"
STATUS_MD = PLAN / "CURRENT_STATUS.md"
AUTHORITY = PLAN / "T32_ACTIVE_DOCUMENT_AUTHORITY_2026-07-12.json"
ACTIVE_INDEX = PLAN / "ACTIVE_PLAN_SET_2026-07-12" / "00_INDEX_AND_AUTHORITY.md"
DEBUG = ROOT / "debug" / "t32_systemic_audit_20260713"
SOURCE_DISPATCH = ROOT / "paper_notes" / "t32_city_only_c3_collection_dispatch_cityslate_20260713_r7" / "c3_city_only_collection_dispatch_manifest.json"
G0_SLATE = DEBUG / "city_only_c3_r7_g0t1_four_action_slate_audit_v2.json"
V1_ROOT = ROOT / "paper_notes" / "t32_city_only_c3_r7_g1t1_discovery_v1_20260714"
V1_REJECTION = DEBUG / "city_only_c3_r7_g1t1_discovery_v1_preflight_rejection_v1.json"
ROOT_OUT = ROOT / "paper_notes" / "t32_city_only_c3_r7_g1t1_discovery_v2_20260714"
DISPATCH = ROOT_OUT / "c3_city_only_r7_g1t1_discovery_dispatch.json"
JOB_ID = g1_dispatch.JOB_ID
JOB_OUT = ROOT_OUT / "runs" / "seed2026079701" / "g1t1"
COMMAND_PLAN = JOB_OUT / "c3_candidate_discovery_plan.json"
RUNTIME_LOG = JOB_OUT / "c3_candidate_discovery_runtime_stdout_stderr.log"
CPU_SMOKE = DEBUG / "city_only_c3_r7_g1t1_discovery_cpu_smoke_v2.json"
SMOKE_FIELD = DEBUG / "city_only_c3_r7_g1t1_discovery_smoke_field_audit_v2.json"
SOURCE_BINDING = DEBUG / "city_only_c3_r7_g1t1_discovery_source_binding_v2.json"
PREFLIGHT = DEBUG / "city_only_c3_r7_g1t1_discovery_long_budget_preflight_v2.json"
AUTHORIZATION = PLAN / "T32_CITY_ONLY_C3_R7_G1T1_DISCOVERY_AUTHORIZATION_V2_2026-07-14.json"
COMPLETION = DEBUG / "city_only_c3_r7_g1t1_discovery_completion_v2.json"
STRICT_AUDIT = ROOT_OUT / "c3_g1t1_discovery_strict_lineage_audit_v2.json"
CPU_SMOKE_V3 = DEBUG / "city_only_c3_r7_g1t1_discovery_cpu_smoke_v3.json"
SMOKE_FIELD_V3 = DEBUG / "city_only_c3_r7_g1t1_discovery_smoke_field_audit_v3.json"
SOURCE_BINDING_V3 = DEBUG / "city_only_c3_r7_g1t1_discovery_source_binding_v3.json"
PREFLIGHT_V3 = DEBUG / "city_only_c3_r7_g1t1_discovery_long_budget_preflight_v3.json"
AUTHORIZATION_V3 = PLAN / "T32_CITY_ONLY_C3_R7_G1T1_DISCOVERY_AUTHORIZATION_V3_2026-07-14.json"
POST_EXEC_SOURCE_BINDING = DEBUG / "city_only_c3_r7_g1t1_discovery_post_execution_reconciliation_source_binding_v1.json"
CURRENT_CODE_REFRESH = DEBUG / "city_only_c3_r7_g1t1_discovery_current_code_refresh_v1.json"


class GateError(ValueError):
    """Raised for a closed or inconsistent C3 gate."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise GateError(f"missing artifact: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _matches_source_binding(record: dict[str, Any], path: Path) -> bool:
    """Compare the path/SHA fields used by immutable command plans only."""
    resolved = path.resolve()
    return (
        str(record.get("path") or "") == str(resolved)
        and str(record.get("sha256") or "") == _sha(resolved)
    )


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise GateError(f"expected JSON object: {path}")
    return value


def _write_new(path: Path, payload: dict[str, Any]) -> None:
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


def _atomic_text(path: Path, text: str) -> None:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _run(command: list[str]) -> None:
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if completed.returncode != 0:
        raise GateError(completed.stderr or completed.stdout or f"CPU command failed: {command}")


def _gpu_snapshot() -> dict[str, Any]:
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        return {"available": completed.returncode == 0, "returncode": completed.returncode, "stdout": completed.stdout.strip(), "stderr": completed.stderr.strip()}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"available": False, "error": str(exc)}


def _code() -> dict[str, dict[str, Any]]:
    return {
        "c3_r7_g1t1_dispatch_contract": _binding(ROOT / "scripts" / "t32_city_only_c3_r7_g1t1_dispatch.py"),
        "c3_dispatch_loader": _binding(ROOT / "scripts" / "t32_c3_dispatch_loader.py"),
        "c3_candidate_discovery_runner": _binding(ROOT / "scripts" / "run_t32_c3_candidate_discovery.py"),
        "c3_r7_g1t1_discovery_cpu_smoke": _binding(ROOT / "scripts" / "smoke_t32_city_only_c3_r7_g1t1_discovery.py"),
        "c3_r7_g1t1_discovery_manager": _binding(Path(__file__)),
    }


def _field_checks(manifest: dict[str, Any], plan: dict[str, Any], smoke: dict[str, Any]) -> dict[str, bool]:
    job = dict(list(manifest.get("jobs") or [])[0])
    command = list(plan.get("e8g_command") or [])
    command_text = " ".join(command)
    expected_artifacts = {COMMAND_PLAN.resolve()}
    actual_artifacts = {path.resolve() for path in JOB_OUT.rglob("*") if path.is_file()}
    return {
        "derived_dispatch_valid": g1_dispatch.validate(DISPATCH) == manifest,
        "g0_slate_gate": _read(G0_SLATE).get("gate_status") == "pass_city_only_c3_r7_g0t1_four_action_forced_slate",
        "job_identity": job.get("job_id") == JOB_ID and job.get("layout_id") == "RIVERMARK_CITY" and job.get("scenario_cell_id") == "G1T1" and job.get("geometry_owner") == "G1" and int(job.get("base_seed", -1)) == 2026079701,
        "target_pairing": "G1T0=G1T1 exact" in str(job.get("target_pairing") or ""),
        "command_plan": plan.get("command_only") is True and plan.get("gate_status") == "pass_c3_candidate_discovery_command_only" and plan.get("job_id") == JOB_ID and dict(plan.get("dispatch_manifest") or {}).get("sha256") == _sha(DISPATCH) and dict(plan.get("dispatch_manifest") or {}).get("payload_sha256") == manifest.get("payload_sha256"),
        "current_discovery_source": _matches_source_binding(
            dict(plan.get("entrypoint") or {}),
            ROOT / "scripts" / "run_t32_c3_candidate_discovery.py",
        ),
        "u120_controller": "--policy-updates 120" in command_text and "--steps-per-update 80" in command_text and "legacy_hover_pd" in command_text,
        "one_lane_no_retry": int(dict(manifest.get("budget") or {}).get("maximum_parallel_isaac_processes", -1)) == 1 and int(dict(manifest.get("budget") or {}).get("maximum_retries_per_row", -1)) == 0,
        "c1b_ranker_base_policy": all(name in dict(manifest.get("checkpoints") or {}) for name in ("c1b_warm_start", "descriptor_cell_ranker", "base_policy")),
        "zero_qd_f6_weights": float(dict(dict(manifest.get("return_contract") or {}).get("weights") or {}).get("qd_score", -1.0)) == 0.0 and float(dict(dict(manifest.get("return_contract") or {}).get("weights") or {}).get("duplicate_coverage", -1.0)) == 0.0,
        "executor_cpu_smoke": smoke.get("gate_status") == "pass_city_only_c3_r7_g1t1_discovery_cpu_smoke" and smoke.get("isaac_started") is False and smoke.get("long_rollout_started") is False,
        "output_isolation": JOB_OUT.resolve().is_relative_to(ROOT_OUT.resolve()) and not str(JOB_OUT.resolve()).lower().startswith("f:\\") and actual_artifacts == expected_artifacts,
        "blocked_downstream": all(value is False for value in dict(manifest.get("permissions") or {}).values()),
    }


def _publish_prepared(
    authorization: dict[str, Any],
    inputs: dict[str, Any],
    code: dict[str, dict[str, Any]],
    *,
    authorization_path: Path = AUTHORIZATION,
) -> None:
    registry, status = _read(REGISTRY), _read(STATUS)
    permissions = dict(registry.get("current_permission") or {})
    permissions.update({
        "city_only_c3_r7_seed2026079701_g1t1_discovery_allowed_after_preflight": True,
        "city_only_c3_r7_seed2026079701_g1t1_allowed": False,
        "city_only_c3_r7_second_seed_allowed": False,
        "c3_collection_allowed": False,
        "formal_training_allowed": False,
        "c4_allowed": False,
        "c5_allowed": False,
        "validation64_allowed": False,
        "blind128_allowed": False,
        "c3_reason": "Exactly one separately source-bound r7 G1T1 discovery is authorized after CPU gates. No forced action, second seed, collection or training is authorized.",
    })
    registry["city_only_c3_r7_g1t1_discovery_v1"] = {
        "status": "preflight_passed_one_g1t1_discovery_authorized",
        "within_city_only": True,
        "map_disjoint": False,
        "authorization": _binding(authorization_path),
        "bindings": inputs,
        "permissions": dict(authorization["permissions"]),
        "claim_boundary": authorization["claim_boundary"],
    }
    registry["current_permission"] = permissions
    for section in ("frozen_code", "active_train_side_code"):
        values = dict(registry.get(section) or {})
        values.update(code)
        registry[section] = values
    binding = dict(registry.get("c3_source_binding") or {})
    current = dict(binding.get("current_code") or {})
    current.update(code)
    binding["current_code"] = current
    binding["city_only_r7_g1t1_discovery"] = {
        "authorization": _binding(authorization_path),
        "dispatch": inputs["dispatch"],
        "command_plan": inputs["command_plan"],
        "source_binding": inputs["source_binding"],
        "long_budget_preflight": inputs["long_budget_preflight"],
        "gate_status": authorization["status"],
    }
    registry["c3_source_binding"] = binding
    authority = dict(registry.get("authority") or {})
    authority.update({
        "active_document_authority": _binding(AUTHORITY),
        "active_execution_authority": _binding(ACTIVE_INDEX),
        "city_only_c3_r7_g1t1_discovery_authorization": _binding(authorization_path),
    })
    registry["authority"] = authority
    _atomic_json(REGISTRY, registry)

    sources = dict(status.get("sources") or {})
    sources.update({
        "experiment_registry": _binding(REGISTRY),
        "city_only_c3_r7_g1t1_discovery_authorization": _binding(authorization_path),
        "city_only_c3_r7_g1t1_discovery_dispatch": inputs["dispatch"],
        "city_only_c3_r7_g1t1_discovery_command_plan": inputs["command_plan"],
        "city_only_c3_r7_g1t1_discovery_smoke_field_audit": inputs["smoke_field_audit"],
        "city_only_c3_r7_g1t1_discovery_source_binding": inputs["source_binding"],
        "city_only_c3_r7_g1t1_discovery_long_budget_preflight": inputs["long_budget_preflight"],
    })
    status["sources"] = sources
    status["current_permission"] = permissions
    status_binding = dict(status.get("c3_source_binding") or {})
    status_binding["registry_sha256"] = _sha(REGISTRY)
    status_binding["current_code"] = current
    status_binding["city_only_r7_g1t1_discovery"] = binding["city_only_r7_g1t1_discovery"]
    status["c3_source_binding"] = status_binding
    stages = dict(status.get("stage_status") or {})
    stages["return_supervised_training"] = {
        "status": "city_only_r7_g1t1_discovery_authorized_after_cpu_preflight",
        "reason": "A passing r7 G0T1 slate admits exactly one independently bound G1T1 discovery. Forced actions, seed expansion, collection and training remain closed.",
    }
    status["stage_status"] = stages
    status["one_sentence_status"] = "One r7 City G1T1 discovery is authorized after CPU preflight; no forced replay or downstream C3 phase is open."
    status["next_actions"] = ["Run exactly one r7 G1T1 discovery, then reconcile strict lineage and runtime opportunity before any forced replay."]
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    _atomic_text(STATUS_MD, "# T32 Current Status\n\nExactly one separately bound r7 `RIVERMARK_CITY`/G1T1 discovery is authorized after CPU preflight. It is City-only, replay-from-episode-start, and not a forced-return, C3 training, RL, QD, validation, blind, map-disjoint, or generalization result.\n")


def prepare() -> int:
    immutable = (ROOT_OUT, CPU_SMOKE, SMOKE_FIELD, SOURCE_BINDING, PREFLIGHT, AUTHORIZATION, COMPLETION, STRICT_AUDIT)
    if any(path.exists() for path in immutable):
        raise GateError("r7 G1T1 discovery artifacts already exist")
    registry, status = _read(REGISTRY), _read(STATUS)
    slate = dict(registry.get("city_only_c3_r7_g0t1_four_action_slate_v1") or {})
    if (
        slate.get("status") != "passed_four_action_slate_g1t1_authorization_required"
        or dict(status.get("stage_status") or {}).get("return_supervised_training", {}).get("status")
        != "city_only_r7_g0t1_four_action_slate_passed_g1t1_authorization_required"
        or dict(registry.get("current_permission") or {}).get("city_only_c3_r7_seed2026079701_g1t1_allowed") is not False
        or dict(status.get("current_permission") or {}).get("city_only_c3_r7_seed2026079701_g1t1_allowed") is not False
    ):
        raise GateError("G0 slate authority is absent or downstream permission drifted")
    v1_dispatch = V1_ROOT / "c3_city_only_r7_g1t1_discovery_dispatch.json"
    v1_plan = V1_ROOT / "runs" / "seed2026079701" / "g1t1" / "c3_candidate_discovery_plan.json"
    v1_files = {path.resolve() for path in V1_ROOT.rglob("*") if path.is_file()} if V1_ROOT.is_dir() else set()
    if v1_files != {v1_dispatch.resolve(), v1_plan.resolve()}:
        raise GateError("the rejected G1 v1 preflight root is missing or has unexpected execution artifacts")
    _write_new(V1_REJECTION, {
        "schema": "md_qd_swarm_t32_city_only_c3_r7_g1t1_discovery_v1_preflight_rejection_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "v1_dispatch": _binding(v1_dispatch),
        "v1_command_plan": _binding(v1_plan),
        "rejected_smoke_entrypoint": _binding(ROOT / "scripts" / "smoke_t32_c3_collection_executor.py"),
        "failure_classification": "historical_fixture_authority_drift",
        "observed_signature": "The generic executor smoke rebuilds the retired historical C3 JobManifest, whose machine-contract binding is stale after current authority reconciliation. It does not invoke the derived G1 dispatch or Isaac.",
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": "A rejected CPU fixture only. It is neither a G1 executor failure nor a scientific outcome.",
    })
    g1_dispatch.build(source_dispatch_path=SOURCE_DISPATCH, g0_slate_audit_path=G0_SLATE, output=DISPATCH)
    _run([sys.executable, str(ROOT / "scripts" / "run_t32_c3_candidate_discovery.py"), "--job-manifest", str(DISPATCH), "--job-id", JOB_ID, "--output-dir", str(JOB_OUT), "--command-only"])
    _run([sys.executable, str(ROOT / "scripts" / "smoke_t32_city_only_c3_r7_g1t1_discovery.py"), "--dispatch", str(DISPATCH), "--command-plan", str(COMMAND_PLAN), "--output", str(CPU_SMOKE)])
    manifest, plan, smoke = g1_dispatch.validate(DISPATCH), _read(COMMAND_PLAN), _read(CPU_SMOKE)
    checks = _field_checks(manifest, plan, smoke)
    common = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_r7_dispatch": _binding(SOURCE_DISPATCH),
        "g0t1_slate": _binding(G0_SLATE),
        "rejected_v1_preflight": _binding(V1_REJECTION),
        "dispatch": {**_binding(DISPATCH), "payload_sha256": manifest["payload_sha256"]},
        "command_plan": _binding(COMMAND_PLAN),
        "executor_cpu_smoke": _binding(CPU_SMOKE),
        "checks": checks,
        "effective_execution": {"layout_id": "RIVERMARK_CITY", "seed": 2026079701, "scenario_cell_id": "G1T1", "forced_actions": 0, "policy_updates": 120, "steps_per_update": 80, "parallelism": 1, "maximum_retries": 0, "output_dir": str(JOB_OUT)},
        "isaac_started": False,
        "long_rollout_started": False,
    }
    _write_new(SMOKE_FIELD, {"schema": "md_qd_swarm_t32_city_only_c3_r7_g1t1_discovery_smoke_field_audit_v2", **common, "gate_status": "pass_city_only_c3_r7_g1t1_discovery_smoke_field" if all(checks.values()) else "fail_city_only_c3_r7_g1t1_discovery_smoke_field"})
    code = _code()
    _write_new(SOURCE_BINDING, {"schema": "md_qd_swarm_t32_city_only_c3_r7_g1t1_discovery_source_binding_v2", "created_utc": datetime.now(timezone.utc).isoformat(), "current_code": code, "dispatch": {**_binding(DISPATCH), "payload_sha256": manifest["payload_sha256"]}, "command_plan": _binding(COMMAND_PLAN), "checks": {"smoke_field_pass": all(checks.values()), "all_code_bound": True, "isaac_started_false": True, "long_rollout_started_false": True}, "isaac_started": False, "long_rollout_started": False, "gate_status": "pass_city_only_c3_r7_g1t1_discovery_source_binding" if all(checks.values()) else "fail_city_only_c3_r7_g1t1_discovery_source_binding", "claim_boundary": "Current source and CPU command binding only; no Isaac discovery has started."})
    gpu = _gpu_snapshot()
    preflight_checks = {**checks, "source_binding": _read(SOURCE_BINDING).get("gate_status") == "pass_city_only_c3_r7_g1t1_discovery_source_binding", "gpu_baseline_available": gpu.get("available") is True}
    _write_new(PREFLIGHT, {"schema": "md_qd_swarm_t32_city_only_c3_r7_g1t1_discovery_long_budget_preflight_v2", **common, "source_binding": _binding(SOURCE_BINDING), "smoke_field_audit": _binding(SMOKE_FIELD), "gpu_baseline": gpu, "preflight_checks": preflight_checks, "launch_brief": {"rows": 1, "forced_actions": 0, "horizon": "U120 x 80 steps/update", "parallelism": 1, "vram_strategy": "one Isaac process after baseline snapshot; no concurrent lane", "expected_wall_clock_minutes": 8.0, "output_dir": str(JOB_OUT)}, "gate_status": "pass_city_only_c3_r7_g1t1_discovery_long_budget_preflight" if all(preflight_checks.values()) else "fail_city_only_c3_r7_g1t1_discovery_long_budget_preflight", "claim_boundary": "Long-job launch integrity only; no Isaac discovery has started."})
    if not all(preflight_checks.values()):
        raise GateError(f"G1 discovery preflight failed: {[key for key, value in preflight_checks.items() if not value]}")
    inputs = {"source_r7_dispatch": _binding(SOURCE_DISPATCH), "g0t1_slate": _binding(G0_SLATE), "rejected_v1_preflight": _binding(V1_REJECTION), "dispatch": {**_binding(DISPATCH), "payload_sha256": manifest["payload_sha256"]}, "command_plan": _binding(COMMAND_PLAN), "executor_cpu_smoke": _binding(CPU_SMOKE), "smoke_field_audit": _binding(SMOKE_FIELD), "source_binding": _binding(SOURCE_BINDING), "long_budget_preflight": _binding(PREFLIGHT)}
    authorization = {"schema": "md_qd_swarm_t32_city_only_c3_r7_g1t1_discovery_authorization_v2", "created_utc": datetime.now(timezone.utc).isoformat(), "status": "authorized_exactly_one_r7_g1t1_discovery", "authorization_id": "city_only_c3_r7_seed2026079701_g1t1_discovery_v2", "evidence_inputs": inputs, "effective_execution": common["effective_execution"], "permissions": {"r7_seed2026079701_g1t1_discovery": True, "g0t1": False, "forced_actions": False, "second_seed": False, "collection": False, "c3_training": False, "c4": False, "c5": False, "validation64": False, "blind128": False}, "stop_rule": "One invocation only. Any execution outcome consumes this authorization; no forced replay, second seed, collection or training is automatic.", "claim_boundary": "One City-only r7 G1T1 discovery only. It is not a forced-return, C3 training, true RL, QD, validation, blind, map-disjoint, cross-map, or generalization authorization."}
    _write_new(AUTHORIZATION, authorization)
    _publish_prepared(authorization, inputs, code)
    print(json.dumps({"authorization": _binding(AUTHORIZATION), "preflight": _binding(PREFLIGHT), "gate_status": "pass_city_only_c3_r7_g1t1_discovery_ready"}, indent=2))
    return 0


def recover_preflight() -> int:
    """Recover only the v2 binding-shape smoke failure into immutable v3 evidence.

    The v2 dispatch and command plan remain the execution contract.  This mode
    never invokes Isaac or regenerates the command plan; it merely proves that
    the v2 failure was the fixed audit-comparison defect before publishing the
    one-discovery authorization.
    """
    immutable = (CPU_SMOKE_V3, SMOKE_FIELD_V3, SOURCE_BINDING_V3, PREFLIGHT_V3, AUTHORIZATION_V3)
    if any(path.exists() for path in immutable):
        raise GateError("G1 v3 recovery artifacts already exist")
    registry, status = _read(REGISTRY), _read(STATUS)
    slate = dict(registry.get("city_only_c3_r7_g0t1_four_action_slate_v1") or {})
    if (
        slate.get("status") != "passed_four_action_slate_g1t1_authorization_required"
        or dict(status.get("stage_status") or {}).get("return_supervised_training", {}).get("status")
        != "city_only_r7_g0t1_four_action_slate_passed_g1t1_authorization_required"
        or dict(registry.get("current_permission") or {}).get("city_only_c3_r7_seed2026079701_g1t1_allowed") is not False
        or dict(status.get("current_permission") or {}).get("city_only_c3_r7_seed2026079701_g1t1_allowed") is not False
    ):
        raise GateError("G0 slate authority is absent or G1 state has already changed")
    v1_dispatch = V1_ROOT / "c3_city_only_r7_g1t1_discovery_dispatch.json"
    v1_plan = V1_ROOT / "runs" / "seed2026079701" / "g1t1" / "c3_candidate_discovery_plan.json"
    expected_v1 = {v1_dispatch.resolve(), v1_plan.resolve()}
    actual_v1 = {path.resolve() for path in V1_ROOT.rglob("*") if path.is_file()} if V1_ROOT.is_dir() else set()
    if actual_v1 != expected_v1 or not V1_REJECTION.is_file():
        raise GateError("rejected G1 v1 preflight evidence is incomplete or mutated")
    expected_v2 = {DISPATCH.resolve(), COMMAND_PLAN.resolve(), *(path.resolve() for path in ROOT_OUT.glob("*_snapshot.json"))}
    actual_v2 = {path.resolve() for path in ROOT_OUT.rglob("*") if path.is_file()}
    if actual_v2 != expected_v2:
        raise GateError("G1 v2 root is not the preserved dispatch/plan-only preflight")
    prior_smoke = _read(CPU_SMOKE)
    if (
        prior_smoke.get("gate_status") != "fail_city_only_c3_r7_g1t1_discovery_cpu_smoke"
        or list(prior_smoke.get("failed_checks") or []) != ["runner_source_binding"]
        or prior_smoke.get("isaac_started") is not False
        or prior_smoke.get("long_rollout_started") is not False
    ):
        raise GateError("v2 smoke is not the expected isolated binding-shape failure")
    manifest, plan = g1_dispatch.validate(DISPATCH), _read(COMMAND_PLAN)
    _run([
        sys.executable,
        str(ROOT / "scripts" / "smoke_t32_city_only_c3_r7_g1t1_discovery.py"),
        "--dispatch", str(DISPATCH),
        "--command-plan", str(COMMAND_PLAN),
        "--output", str(CPU_SMOKE_V3),
    ])
    smoke = _read(CPU_SMOKE_V3)
    checks = _field_checks(manifest, plan, smoke)
    common = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_r7_dispatch": _binding(SOURCE_DISPATCH),
        "g0t1_slate": _binding(G0_SLATE),
        "rejected_v1_preflight": _binding(V1_REJECTION),
        "recovered_v2_cpu_smoke": _binding(CPU_SMOKE),
        "dispatch": {**_binding(DISPATCH), "payload_sha256": manifest["payload_sha256"]},
        "command_plan": _binding(COMMAND_PLAN),
        "executor_cpu_smoke": _binding(CPU_SMOKE_V3),
        "checks": checks,
        "effective_execution": {
            "layout_id": "RIVERMARK_CITY", "seed": 2026079701,
            "scenario_cell_id": "G1T1", "forced_actions": 0,
            "policy_updates": 120, "steps_per_update": 80,
            "parallelism": 1, "maximum_retries": 0, "output_dir": str(JOB_OUT),
        },
        "isaac_started": False,
        "long_rollout_started": False,
    }
    _write_new(SMOKE_FIELD_V3, {
        "schema": "md_qd_swarm_t32_city_only_c3_r7_g1t1_discovery_smoke_field_audit_v3",
        **common,
        "recovery_classification": "v2_runner_source_binding_shape_comparison_defect",
        "gate_status": "pass_city_only_c3_r7_g1t1_discovery_smoke_field" if all(checks.values()) else "fail_city_only_c3_r7_g1t1_discovery_smoke_field",
    })
    code = _code()
    _write_new(SOURCE_BINDING_V3, {
        "schema": "md_qd_swarm_t32_city_only_c3_r7_g1t1_discovery_source_binding_v3",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "current_code": code,
        "dispatch": {**_binding(DISPATCH), "payload_sha256": manifest["payload_sha256"]},
        "command_plan": _binding(COMMAND_PLAN),
        "recovered_v2_cpu_smoke": _binding(CPU_SMOKE),
        "checks": {
            "smoke_field_pass": all(checks.values()),
            "all_code_bound": True,
            "isaac_started_false": True,
            "long_rollout_started_false": True,
        },
        "isaac_started": False,
        "long_rollout_started": False,
        "gate_status": "pass_city_only_c3_r7_g1t1_discovery_source_binding" if all(checks.values()) else "fail_city_only_c3_r7_g1t1_discovery_source_binding",
        "claim_boundary": "Current source and CPU command binding only; no Isaac discovery has started.",
    })
    gpu = _gpu_snapshot()
    preflight_checks = {
        **checks,
        "source_binding": _read(SOURCE_BINDING_V3).get("gate_status") == "pass_city_only_c3_r7_g1t1_discovery_source_binding",
        "gpu_baseline_available": gpu.get("available") is True,
    }
    _write_new(PREFLIGHT_V3, {
        "schema": "md_qd_swarm_t32_city_only_c3_r7_g1t1_discovery_long_budget_preflight_v3",
        **common,
        "source_binding": _binding(SOURCE_BINDING_V3),
        "smoke_field_audit": _binding(SMOKE_FIELD_V3),
        "gpu_baseline": gpu,
        "preflight_checks": preflight_checks,
        "launch_brief": {
            "rows": 1, "forced_actions": 0, "horizon": "U120 x 80 steps/update",
            "parallelism": 1, "vram_strategy": "one Isaac process after baseline snapshot; no concurrent lane",
            "expected_wall_clock_minutes": 8.0, "output_dir": str(JOB_OUT),
        },
        "recovery_classification": "v2_runner_source_binding_shape_comparison_defect",
        "gate_status": "pass_city_only_c3_r7_g1t1_discovery_long_budget_preflight" if all(preflight_checks.values()) else "fail_city_only_c3_r7_g1t1_discovery_long_budget_preflight",
        "claim_boundary": "Long-job launch integrity only; no Isaac discovery has started.",
    })
    if not all(preflight_checks.values()):
        raise GateError(f"G1 v3 recovery preflight failed: {[key for key, value in preflight_checks.items() if not value]}")
    inputs = {
        "source_r7_dispatch": _binding(SOURCE_DISPATCH),
        "g0t1_slate": _binding(G0_SLATE),
        "rejected_v1_preflight": _binding(V1_REJECTION),
        "dispatch": {**_binding(DISPATCH), "payload_sha256": manifest["payload_sha256"]},
        "command_plan": _binding(COMMAND_PLAN),
        "executor_cpu_smoke": _binding(CPU_SMOKE_V3),
        "smoke_field_audit": _binding(SMOKE_FIELD_V3),
        "source_binding": _binding(SOURCE_BINDING_V3),
        "long_budget_preflight": _binding(PREFLIGHT_V3),
    }
    authorization = {
        "schema": "md_qd_swarm_t32_city_only_c3_r7_g1t1_discovery_authorization_v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "authorized_exactly_one_r7_g1t1_discovery",
        "authorization_id": "city_only_c3_r7_seed2026079701_g1t1_discovery_v3_recovered_preflight",
        "evidence_inputs": inputs,
        "effective_execution": common["effective_execution"],
        "permissions": {
            "r7_seed2026079701_g1t1_discovery": True,
            "g0t1": False, "forced_actions": False, "second_seed": False,
            "collection": False, "c3_training": False, "c4": False, "c5": False,
            "validation64": False, "blind128": False,
        },
        "stop_rule": "One invocation only. Any execution outcome consumes this authorization; no forced replay, second seed, collection or training is automatic.",
        "claim_boundary": "One City-only r7 G1T1 discovery only. It is not a forced-return, C3 training, true RL, QD, validation, blind, map-disjoint, cross-map, or generalization authorization.",
    }
    _write_new(AUTHORIZATION_V3, authorization)
    _publish_prepared(authorization, inputs, code, authorization_path=AUTHORIZATION_V3)
    print(json.dumps({
        "authorization": _binding(AUTHORIZATION_V3),
        "preflight": _binding(PREFLIGHT_V3),
        "gate_status": "pass_city_only_c3_r7_g1t1_discovery_ready",
    }, indent=2))
    return 0


def _active_authorization_path() -> Path:
    """Use the immutable v3 recovery authorization when it exists."""
    return AUTHORIZATION_V3 if AUTHORIZATION_V3.is_file() else AUTHORIZATION


def refresh_current_code_binding() -> int:
    """Refresh authority metadata after an audit-only code repair, without a run."""
    if CURRENT_CODE_REFRESH.exists():
        raise GateError("G1 current-code refresh artifact already exists")
    registry, status = _read(REGISTRY), _read(STATUS)
    if (
        dict(registry.get("city_only_c3_r7_g1t1_discovery_v1") or {}).get("status")
        != "completed_g1t1_discovery_authorization_consumed"
        or not POST_EXEC_SOURCE_BINDING.is_file()
    ):
        raise GateError("current-code refresh requires the completed G1 discovery and post-execution binding")
    code = _code()
    _write_new(CURRENT_CODE_REFRESH, {
        "schema": "md_qd_swarm_t32_city_only_c3_r7_g1t1_current_code_refresh_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "post_execution_reconciliation": _binding(POST_EXEC_SOURCE_BINDING),
        "current_code": code,
        "reason": "Refresh only the current-code authority after a fail-closed audit completion-state repair. No dispatch, command plan, Isaac process, rollout, target, CandidateSet, return label, or historical execution artifact is modified.",
        "isaac_started": False,
        "long_rollout_started": False,
        "gate_status": "pass_city_only_c3_r7_g1t1_current_code_refresh",
        "claim_boundary": "Authority metadata refresh only; it does not authorize or execute a replay.",
    })
    for section in ("frozen_code", "active_train_side_code"):
        values = dict(registry.get(section) or {})
        values.update(code)
        registry[section] = values
    registry_binding = dict(registry.get("c3_source_binding") or {})
    current_code = dict(registry_binding.get("current_code") or {})
    current_code.update(code)
    registry_binding["current_code"] = current_code
    registry_binding["city_only_r7_g1t1_current_code_refresh"] = _binding(CURRENT_CODE_REFRESH)
    registry["c3_source_binding"] = registry_binding
    _atomic_json(REGISTRY, registry)
    sources = dict(status.get("sources") or {})
    sources.update({
        "experiment_registry": _binding(REGISTRY),
        "city_only_c3_r7_g1t1_current_code_refresh": _binding(CURRENT_CODE_REFRESH),
    })
    status["sources"] = sources
    status_binding = dict(status.get("c3_source_binding") or {})
    status_binding["registry_sha256"] = _sha(REGISTRY)
    status_binding["current_code"] = current_code
    status_binding["city_only_r7_g1t1_current_code_refresh"] = _binding(CURRENT_CODE_REFRESH)
    status["c3_source_binding"] = status_binding
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    print(json.dumps({
        "current_code_refresh": _binding(CURRENT_CODE_REFRESH),
        "gate_status": "pass_city_only_c3_r7_g1t1_current_code_refresh",
    }, indent=2))
    return 0


def execute() -> int:
    authorization_path = _active_authorization_path()
    authorization, registry, status = _read(authorization_path), _read(REGISTRY), _read(STATUS)
    permission = "city_only_c3_r7_seed2026079701_g1t1_discovery_allowed_after_preflight"
    if (
        authorization.get("status") != "authorized_exactly_one_r7_g1t1_discovery"
        or dict(authorization.get("permissions") or {}).get("r7_seed2026079701_g1t1_discovery") is not True
        or dict(registry.get("current_permission") or {}).get(permission) is not True
        or dict(status.get("current_permission") or {}).get(permission) is not True
    ):
        raise GateError("r7 G1T1 discovery is not currently authorized")
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_t32_c3_candidate_discovery.py"), "--job-manifest", str(DISPATCH), "--job-id", JOB_ID, "--output-dir", str(JOB_OUT)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    _write_new(
        RUNTIME_LOG,
        {
            "schema": "md_qd_swarm_t32_city_only_c3_r7_g1t1_discovery_runtime_log_v2",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "returncode": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
            "isaac_started": True,
            "long_rollout_started": True,
        },
    )
    return completed.returncode


def reconcile() -> int:
    authorization_path = _active_authorization_path()
    authorization = _read(authorization_path)
    result_path, execution_path, gate_path = (JOB_OUT / "c3_candidate_discovery_result.json", JOB_OUT / "c3_candidate_discovery_execution_plan.json", JOB_OUT / "gate_decision.json")
    telemetry_path, live_path = JOB_OUT / "live_cf2x_city_policy_telemetry.json", JOB_OUT / "live_run_status.json"
    runtime_log = _read(RUNTIME_LOG)
    result, execution, gate, telemetry, live = (_read(result_path), _read(execution_path), _read(gate_path), _read(telemetry_path), _read(live_path))
    discovery.validate_discovery_result(result)
    selected = [dict(row) for row in list(result.get("selected_actions") or [])]
    roles = [row.get("role") for row in selected]
    decision = dict(result.get("decision") or {})
    matching_reports = [dict(row) for row in list(gate.get("candidate_action_decision_reports") or []) if str(row.get("t32_candidate_action_decision_context", row.get("decision_context", ""))) == str(decision.get("context") or "") and int(row.get("t32_candidate_action_decision_policy_update_index", row.get("decision_update_index", -1))) == int(decision.get("update_index", -2))]
    report = matching_reports[0] if len(matching_reports) == 1 else {}
    checks = {
        "authorization_exact": authorization.get("status") == "authorized_exactly_one_r7_g1t1_discovery",
        "execution_chain": (
            execution.get("command_only") is False
            and execution.get("isaac_started") is False
            and _matches_source_binding(dict(execution.get("command_only_smoke") or {}), COMMAND_PLAN)
        ),
        "identity": result.get("status") == "pass_c3_candidate_discovery" and int(result.get("execution_returncode", -1)) == 0 and result.get("layout_id") == "RIVERMARK_CITY" and result.get("scenario_cell_id") == "G1T1" and int(result.get("base_seed", -1)) == 2026079701,
        "four_roles": roles == ["heuristic_default", "runtime_opportunity", "runtime_opportunity", "f9_hard_negative"] and all(dict(row.get("action") or {}).get("teacher_score") is None for row in selected),
        "lineage": result.get("hidden_leakage") is False and result.get("replay_mode") == "replay_from_episode_start" and result.get("snapshot_clone") is False and bool(report.get("route_hash")) and bool(report.get("executed_route_hash")) and report.get("route_execution_ok") is True,
        "runtime_opportunity": bool(list(gate.get("discovered_target_indices") or [])) and bool(list(gate.get("confirmed_target_indices") or [])) and float(dict(gate.get("confirmed_by_budget") or {}).get("U120", 0.0)) > 0.0,
        "safety_and_completion": gate.get("quality_safety_rejected") is not True and gate.get("safety_terminated") is not True and live.get("matrix_row_execution_ok") is True and int(live.get("policy_update_count", -1)) == 120 and int(live.get("planned_policy_update_count", -1)) == 120,
        "persistent_runtime_log": runtime_log.get("returncode") == 0 and not any(token in (str(runtime_log.get("stdout") or "") + str(runtime_log.get("stderr") or "")) for token in ("Traceback (most recent call last):", "Out of memory", "OOM", "PhysX ERROR", "Segmentation fault", "NaN")),
    }
    if not all(checks.values()):
        raise GateError(f"G1 discovery strict reconciliation failed: {[name for name, value in checks.items() if not value]}")
    launch_source_binding = dict(dict(authorization.get("evidence_inputs") or {}).get("source_binding") or {})
    launch_source_payload = (
        _read(Path(str(launch_source_binding.get("path") or "")))
        if launch_source_binding and Path(str(launch_source_binding.get("path") or "")).is_file()
        else {}
    )
    launch_manager = dict(dict(launch_source_payload.get("current_code") or {}).get("c3_r7_g1t1_discovery_manager") or {})
    current_manager = _binding(Path(__file__))
    if not launch_manager or str(launch_manager.get("sha256") or "") == str(current_manager.get("sha256") or ""):
        raise GateError("post-execution source reconciliation requires the preserved launch manager and a distinct audit-only repair")
    _write_new(POST_EXEC_SOURCE_BINDING, {
        "schema": "md_qd_swarm_t32_city_only_c3_r7_g1t1_post_execution_reconciliation_source_binding_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "launch_authorization": _binding(authorization_path),
        "launch_source_binding": launch_source_binding,
        "launch_manager": launch_manager,
        "current_reconciliation_manager": current_manager,
        "repair_scope": "The post-launch manager repair changes only binding-object comparison from full object equality to path/SHA equality. It does not change the already completed Isaac command, dispatch, targets, horizon, CandidateSet, safety contract, return contract, or output root.",
        "execution_artifacts": {
            "execution_plan": _binding(execution_path),
            "runtime_log": _binding(RUNTIME_LOG),
            "discovery_result": _binding(result_path),
            "gate": _binding(gate_path),
            "telemetry": _binding(telemetry_path),
            "live_status": _binding(live_path),
        },
        "checks": {
            "launch_source_binding_preserved": bool(launch_source_payload),
            "post_execution_repair_is_distinct": launch_manager != current_manager,
            "all_strict_execution_checks_pass": all(checks.values()),
        },
        "isaac_started": True,
        "long_rollout_started": True,
        "gate_status": "pass_city_only_c3_r7_g1t1_post_execution_reconciliation_source_binding",
        "claim_boundary": "Post-execution source reconciliation only. The original launch source remains the historical execution binding; this artifact does not rerun or reinterpret the discovery.",
    })
    _write_new(STRICT_AUDIT, {"schema": "md_qd_swarm_t32_city_only_c3_r7_g1t1_discovery_strict_audit_v2", "created_utc": datetime.now(timezone.utc).isoformat(), "authorization": _binding(authorization_path), "dispatch": _binding(DISPATCH), "command_plan": _binding(COMMAND_PLAN), "execution_plan": _binding(execution_path), "runtime_log": _binding(RUNTIME_LOG), "discovery_result": _binding(result_path), "gate": _binding(gate_path), "telemetry": _binding(telemetry_path), "live_status": _binding(live_path), "checks": checks, "decision": {"candidate_set_hash": decision.get("candidate_set_hash"), "public_state_hash": decision.get("public_state_hash"), "context": decision.get("context"), "update_index": decision.get("update_index")}, "gate_status": "pass_city_only_c3_r7_g1t1_discovery_strict_lineage_and_runtime_opportunity", "next_gate": "separate_action00_default_forced_preflight_only", "claim_boundary": authorization["claim_boundary"]})
    _write_new(COMPLETION, {"schema": "md_qd_swarm_t32_city_only_c3_r7_g1t1_discovery_completion_v2", "created_utc": datetime.now(timezone.utc).isoformat(), "authorization": _binding(authorization_path), "strict_audit": _binding(STRICT_AUDIT), "discovery_result": _binding(result_path), "checks": checks, "gate_status": "pass_city_only_c3_r7_g1t1_discovery_completed", "next_gate": "separate_g1t1_action00_authorization_required", "claim_boundary": authorization["claim_boundary"]})
    registry, status = _read(REGISTRY), _read(STATUS)
    entry = dict(registry.get("city_only_c3_r7_g1t1_discovery_v1") or {})
    entry.update({"status": "completed_g1t1_discovery_authorization_consumed", "completion": _binding(COMPLETION), "strict_audit": _binding(STRICT_AUDIT), "permissions": {key: False for key in authorization["permissions"]}})
    registry["city_only_c3_r7_g1t1_discovery_v1"] = entry
    permission = dict(registry.get("current_permission") or {})
    permission["city_only_c3_r7_seed2026079701_g1t1_discovery_allowed_after_preflight"] = False
    permission["c3_reason"] = "r7 G1T1 discovery completed with strict lineage and runtime opportunity. All forced replays, seed expansion, collection and training remain closed pending a separate action_00 authorization."
    registry["current_permission"] = permission
    code = _code()
    for section in ("frozen_code", "active_train_side_code"):
        values = dict(registry.get(section) or {})
        values.update(code)
        registry[section] = values
    binding = dict(registry.get("c3_source_binding") or {})
    current_code = dict(binding.get("current_code") or {})
    current_code.update(code)
    binding["current_code"] = current_code
    binding["city_only_r7_g1t1_discovery_completion"] = {"completion": _binding(COMPLETION), "strict_audit": _binding(STRICT_AUDIT), "discovery_result": _binding(result_path), "gate_status": "pass_city_only_c3_r7_g1t1_discovery_completed"}
    binding["city_only_r7_g1t1_post_execution_reconciliation"] = _binding(POST_EXEC_SOURCE_BINDING)
    registry["c3_source_binding"] = binding
    _atomic_json(REGISTRY, registry)
    sources = dict(status.get("sources") or {})
    sources.update({"experiment_registry": _binding(REGISTRY), "city_only_c3_r7_g1t1_discovery_completion": _binding(COMPLETION), "city_only_c3_r7_g1t1_discovery_strict_audit": _binding(STRICT_AUDIT), "city_only_c3_r7_g1t1_discovery_result": _binding(result_path), "city_only_c3_r7_g1t1_post_execution_reconciliation": _binding(POST_EXEC_SOURCE_BINDING)})
    status["sources"] = sources
    status["current_permission"] = permission
    status_binding = dict(status.get("c3_source_binding") or {})
    status_binding["registry_sha256"] = _sha(REGISTRY)
    status_binding["current_code"] = current_code
    status_binding["city_only_r7_g1t1_discovery_completion"] = binding["city_only_r7_g1t1_discovery_completion"]
    status_binding["city_only_r7_g1t1_post_execution_reconciliation"] = binding["city_only_r7_g1t1_post_execution_reconciliation"]
    status["c3_source_binding"] = status_binding
    stages = dict(status.get("stage_status") or {})
    stages["return_supervised_training"] = {"status": "city_only_r7_g1t1_discovery_completed_action00_authorization_required", "reason": "The one G1T1 discovery completed with strict lineage and runtime opportunity. A separate single-action default forced-return authorization is required before any replay."}
    status["stage_status"] = stages
    status["one_sentence_status"] = "r7 City G1T1 discovery is complete; a separate action_00 default forced-return authorization is required."
    status["next_actions"] = ["Construct and audit one G1T1 action_00 default forced-return authorization; do not run non-default actions, another seed, collection or training."]
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)
    _atomic_text(STATUS_MD, "# T32 Current Status\n\nr7 `RIVERMARK_CITY`/G1T1 discovery completed with strict City-only runtime-opportunity and lineage evidence. No forced replay, collection, C3 training, C4/C5, validation or blind phase is open; a separate G1T1 action_00 authorization is required.\n")
    print(json.dumps({"completion": _binding(COMPLETION), "strict_audit": _binding(STRICT_AUDIT), "gate_status": "pass_city_only_c3_r7_g1t1_discovery_completed"}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "recover-preflight", "refresh-current-code-binding", "execute", "reconcile"))
    args = parser.parse_args()
    return {"prepare": prepare, "recover-preflight": recover_preflight, "refresh-current-code-binding": refresh_current_code_binding, "execute": execute, "reconcile": reconcile}[args.mode]()


if __name__ == "__main__":
    raise SystemExit(main())
