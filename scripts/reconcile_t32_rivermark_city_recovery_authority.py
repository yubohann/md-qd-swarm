#!/usr/bin/env python3
"""Synchronize the versioned Rivermark-city recovery authority without touching L0."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import t32_rivermark_city_recovery_bundle as bundle_contract


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
ACTIVE = PLAN / "ACTIVE_PLAN_SET_2026-07-12"
REGISTRY = PLAN / "EXPERIMENT_REGISTRY.yaml"
STATUS_JSON = PLAN / "CURRENT_STATUS.json"
STATUS_MD = PLAN / "CURRENT_STATUS.md"
MACHINE = PLAN / "T32_MACHINE_CONTRACT_2026-07-11.json"
AUTHORITY = PLAN / "T32_ACTIVE_DOCUMENT_AUTHORITY_2026-07-12.json"
RECOVERY_AUTHORIZATION = PLAN / "T32_RIVERMARK_CITY_RECOVERY_AUTHORIZATION_V4_2026-07-13.json"
RECOVERY_ROOT = ROOT / "paper_notes" / "_recovery_root_must_be_explicit"
TARGET_AUDIT = RECOVERY_ROOT / "rivermark_city_recovery_target_pair_static_audit.json"
RUNTIME_BINDING = RECOVERY_ROOT / "isaac_runtime_binding_preflight.json"
DISPATCH = RECOVERY_ROOT / "c3_rivermark_city_recovery_dispatch_manifest.json"
RECOVERY_SMOKE = RECOVERY_ROOT / "c3_rivermark_city_recovery_executor_contract_smoke.json"
RECOVERY_SOURCE_BINDING = RECOVERY_ROOT / "rivermark_city_recovery_source_binding_reconciliation_audit.json"
RECOVERY_PREFLIGHT = RECOVERY_ROOT / "g0t1_discovery_long_budget_preflight.json"
RECOVERY_PILOT_AUDIT = RECOVERY_ROOT / "c3_bounded_paired_pilot_audit.json"
RECOVERY_PILOT_AUDIT_SMOKE = RECOVERY_ROOT / "c3_bounded_paired_pilot_audit_contract_smoke.json"
RECOVERY_G0_RUNTIME_AUDIT = RECOVERY_ROOT / "g0t1_runtime_opportunity_audit.json"
RECOVERY_G1_RUNTIME_AUDIT = RECOVERY_ROOT / "g1t1_runtime_opportunity_audit.json"
RECOVERY_G1_SUPPLEMENTAL_PREFLIGHT = RECOVERY_ROOT / "g1t1_discovery_supplemental_preflight_r2.json"
RECOVERY_REGISTRY_AT_DISPATCH = RECOVERY_ROOT / "experiment_registry_at_recovery_dispatch_snapshot.json"
V3_PRELAUNCH_FAILURE = (
    ROOT
    / "paper_notes"
    / "t32_rivermark_city_recovery_v4_20260713"
    / "historical_v3_prelaunch_parameter_bridge_failure.json"
)
V4_PREFLIGHT_SCHEMA_FAILURE = RECOVERY_ROOT / "historical_v4_preflight_nonboolean_check_failure.json"
CANONICAL_ROOT = ROOT / "paper_notes" / "t32_c3_collection_pilot_l0_seed2026079400_20260713_r15"
CANONICAL_HASHES = {
    "canonical_dispatch_manifest": "358c48256f400b2df9dd48be5c37b6c20d775d733066acb0c62637e92c70e295",
    "canonical_paired_pilot_audit": "bd1d898b32a0311183b151d2b23b6e7757141aa3d35f5dcb147f68b62e50d3ac",
    "canonical_executor_smoke": "a2cc5a545fe6f672f71af1d2be16da1778ba8ed202993e42481fb29252abff9e",
}
C3_CODE = {
    "c3_candidate_discovery_runner": ROOT / "scripts" / "run_t32_c3_candidate_discovery.py",
    "c3_forced_return_runner": ROOT / "scripts" / "run_t32_c3_forced_return_label.py",
    "c3_collection_dispatch_builder": ROOT / "scripts" / "build_t32_c3_collection_dispatch_manifest.py",
    "c3_bounded_paired_pilot_auditor": ROOT / "scripts" / "audit_t32_c3_bounded_paired_pilot.py",
    "c3_bounded_paired_pilot_audit_contract_smoke": ROOT / "scripts" / "smoke_t32_c3_bounded_paired_pilot_audit.py",
    "c3_collection_executor_smoke": ROOT / "scripts" / "smoke_t32_c3_collection_executor.py",
    "rivermark_city_e8g_target_adapter_builder": ROOT / "scripts" / "build_t32_rivermark_city_e8g_target_adapter.py",
    "rivermark_city_recovery_target_auditor": ROOT / "scripts" / "audit_t32_rivermark_city_recovery_targets.py",
    "rivermark_city_recovery_executor_smoke": ROOT / "scripts" / "smoke_t32_rivermark_city_recovery_executor.py",
    "rivermark_city_recovery_source_binding_auditor": ROOT / "scripts" / "audit_t32_rivermark_city_recovery_source_binding.py",
    "rivermark_city_recovery_launcher": ROOT / "scripts" / "run_t32_rivermark_city_recovery_discovery.py",
    "rivermark_city_recovery_bundle_contract": ROOT / "scripts" / "t32_rivermark_city_recovery_bundle.py",
    "rivermark_city_recovery_bundle_smoke": ROOT / "scripts" / "smoke_t32_rivermark_city_recovery_bundle.py",
    "rivermark_city_recovery_bundle_preparer": ROOT / "scripts" / "prepare_t32_rivermark_city_recovery_bundle.py",
    "active_document_authority_reconciler": ROOT / "scripts" / "reconcile_t32_active_document_authority.py",
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _rel(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else ROOT / path


def _source(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"required authority file is missing: {path}")
    return {"path": _rel(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    _atomic_text(path, json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n")


def _atomic_bytes(path: Path, payload: bytes) -> None:
    """Persist an immutable byte-for-byte launch-time authority snapshot."""

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _canonical_binding_check() -> None:
    rows = {
        "canonical_dispatch_manifest": CANONICAL_ROOT / "c3_collection_dispatch_manifest.json",
        "canonical_paired_pilot_audit": CANONICAL_ROOT / "c3_bounded_paired_pilot_audit.json",
        "canonical_executor_smoke": CANONICAL_ROOT / "c3_collection_executor_contract_smoke_v4.json",
    }
    for name, path in rows.items():
        if not path.is_file() or _sha(path) != CANONICAL_HASHES[name]:
            raise ValueError(f"canonical L0 binding changed or missing: {name}")


def _machine_check() -> dict[str, Any]:
    machine = _read(MACHINE)
    recovery = dict(machine.get("rivermark_city_recovery_contract") or {})
    if (
        machine.get("contract_version") != "2026-07-13.17"
        or recovery.get("fresh_train_side_seed") != 2026079601
        or recovery.get("decision") != "restore_original_rivermark_city_as_active_c3_recovery_scene"
        or str(dict(machine.get("authority") or {}).get("rivermark_city_recovery_authorization") or "")
        != "T32_SPLIT_PLANS_2026-07-07/T32_RIVERMARK_CITY_RECOVERY_AUTHORIZATION_V4_2026-07-13.json"
    ):
        raise ValueError("machine contract does not bind the city recovery branch")
    return machine


def _recovery_inputs(*, require_dispatch: bool) -> dict[str, Any]:
    authorization = _read(RECOVERY_AUTHORIZATION)
    target_audit = _read(TARGET_AUDIT)
    runtime_binding = _read(RUNTIME_BINDING)
    if (
        authorization.get("decision") != "restore_original_rivermark_city_as_active_c3_recovery_scene"
        or authorization.get("fresh_train_side_seed") != 2026079601
        or target_audit.get("gate_status") != "pass_rivermark_city_recovery_target_pair_static_support"
        or target_audit.get("isaac_started") is not False
        or runtime_binding.get("gate_status") != "pass_rivermark_city_recovery_runtime_binding_preflight"
        or runtime_binding.get("isaac_started") is not False
        or runtime_binding.get("long_rollout_started") is not False
    ):
        raise ValueError("recovery static/runtime-binding inputs are not admissible")
    rows: dict[str, Any] = {
        "authorization": _source(RECOVERY_AUTHORIZATION),
        "target_audit": _source(TARGET_AUDIT),
        "runtime_binding": _source(RUNTIME_BINDING),
    }
    if require_dispatch:
        dispatch = _read(DISPATCH)
        smoke = _read(RECOVERY_SMOKE)
        if (
            dispatch.get("schema") != "md_qd_swarm_t32_c3_rivermark_city_recovery_dispatch_manifest_v1"
            or dispatch.get("status") != "ready_for_rivermark_city_recovery_bounded_pilot"
            or dispatch.get("payload_sha256") is None
            or smoke.get("gate_status") != "pass_rivermark_city_recovery_executor_contract_smoke"
            or smoke.get("isaac_started") is not False
            or smoke.get("long_rollout_started") is not False
        ):
            raise ValueError("recovery dispatch or command-only smoke is not admissible")
        rows["dispatch"] = _source(DISPATCH)
        rows["executor_smoke"] = _source(RECOVERY_SMOKE)
    return rows


def _snapshot_registry_at_dispatch() -> dict[str, Any]:
    """Bind the immutable dispatch to the registry bytes that authorized it.

    A completed dispatch cannot keep hashing the mutable current registry: the
    post-pilot status transition changes that registry by design.  The snapshot
    retains the exact launch-time bytes while the current registry records an
    explicit historical-dispatch relation.
    """

    dispatch = _read(DISPATCH)
    expected = str(dict(dispatch.get("experiment_registry") or {}).get("sha256") or "")
    if len(expected) != 64:
        raise ValueError("recovery dispatch does not declare an experiment-registry hash")
    if RECOVERY_REGISTRY_AT_DISPATCH.is_file():
        if _sha(RECOVERY_REGISTRY_AT_DISPATCH) != expected:
            raise ValueError("launch-time registry snapshot disagrees with the immutable dispatch")
    else:
        raw = REGISTRY.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(
                "current registry is no longer the dispatch-time registry and no immutable snapshot exists"
            )
        _atomic_bytes(RECOVERY_REGISTRY_AT_DISPATCH, raw)
    return _source(RECOVERY_REGISTRY_AT_DISPATCH)


def _post_pilot_inputs() -> dict[str, Any]:
    """Validate the completed, versioned recovery pilot without reopening it."""

    rows = _recovery_inputs(require_dispatch=True)
    dispatch = _read(DISPATCH)
    pilot = _read(RECOVERY_PILOT_AUDIT)
    pilot_smoke = _read(RECOVERY_PILOT_AUDIT_SMOKE)
    g0_runtime = _read(RECOVERY_G0_RUNTIME_AUDIT)
    g1_runtime = _read(RECOVERY_G1_RUNTIME_AUDIT)
    g1_preflight = _read(RECOVERY_G1_SUPPLEMENTAL_PREFLIGHT)
    entrypoint = dict(pilot.get("entrypoint") or {})
    checks = {
        "pilot_schema": pilot.get("schema") == "md_qd_swarm_t32_c3_bounded_paired_pilot_audit_v1",
        "pilot_gate": pilot.get("gate_status") == "pass_bounded_c3_paired_pilot",
        "pilot_strict_chain": pilot.get("strict_execution_and_label_chain_pass") is True,
        "pilot_nondefault_difference": pilot.get("nondefault_return_difference_observed") is True,
        "pilot_next_gate": pilot.get("next_gate") == "eligible_for_c3_collection_scale_review_not_training_ready",
        "pilot_dispatch": str(dict(pilot.get("dispatch_manifest") or {}).get("sha256") or "")
        == _sha(DISPATCH),
        "pilot_payload": str(pilot.get("dispatch_payload_sha256") or "")
        == str(dispatch.get("payload_sha256") or ""),
        "pilot_entrypoint": _resolve(str(entrypoint.get("path") or "")).resolve()
        == C3_CODE["c3_bounded_paired_pilot_auditor"].resolve()
        and str(entrypoint.get("sha256") or "")
        == _sha(C3_CODE["c3_bounded_paired_pilot_auditor"]),
        "pilot_regression_smoke": pilot_smoke.get("gate_status")
        == "pass_c3_bounded_paired_pilot_audit_contract_smoke"
        and dict(pilot_smoke.get("checks") or {}).get("isaac_started") is False,
        "g0_runtime_opportunity": g0_runtime.get("gate_status")
        == "pass_recorded_target_discovery_present",
        "g1_runtime_opportunity": g1_runtime.get("gate_status")
        == "pass_recorded_target_discovery_present",
        "g1_supplemental_preflight": g1_preflight.get("gate_status")
        == "pass_c3_candidate_discovery_preflight"
        and g1_preflight.get("isaac_started") is False
        and g1_preflight.get("long_rollout_started") is False,
    }
    failed = sorted(name for name, passed in checks.items() if passed is not True)
    if failed:
        raise ValueError(f"completed recovery pilot is not admissible: {failed}")
    rows.update({
        "dispatch_time_registry_snapshot": _snapshot_registry_at_dispatch(),
        "paired_pilot_audit": _source(RECOVERY_PILOT_AUDIT),
        "paired_pilot_audit_contract_smoke": _source(RECOVERY_PILOT_AUDIT_SMOKE),
        "g0_runtime_opportunity_audit": _source(RECOVERY_G0_RUNTIME_AUDIT),
        "g1_runtime_opportunity_audit": _source(RECOVERY_G1_RUNTIME_AUDIT),
        "g1_supplemental_preflight": _source(RECOVERY_G1_SUPPLEMENTAL_PREFLIGHT),
        "post_pilot_checks": checks,
    })
    return rows


def _current_code() -> dict[str, Any]:
    return {name: _source(path) for name, path in C3_CODE.items()}


def write_registry() -> dict[str, Any]:
    _canonical_binding_check()
    machine = _machine_check()
    recovery = _recovery_inputs(require_dispatch=False)
    registry = _read(REGISTRY)
    code = _current_code()
    authority = dict(registry.get("authority") or {})
    authority.update({
        "machine_contract": _source(MACHINE),
        "active_execution_authority": _source(ACTIVE / "00_INDEX_AND_AUTHORITY.md"),
        "active_document_authority": _source(AUTHORITY),
        "rivermark_city_recovery_authorization": recovery["authorization"],
    })
    authority["rule"] = (
        "Current machine authority binds the immutable historical L0 negative separately from "
        "the fresh city-recovery branch. Registry entries do not replace a dispatch manifest or "
        "authorize training, C4, C5, validation, or blind execution."
    )
    registry["authority"] = authority
    prereg = dict(machine.get("preregistration_contract") or {})
    registry["study"] = {
        "active_study_version": prereg["active_study_version"],
        "codesign_round_index": prereg["codesign_round_index"],
        "codesign_round_status": prereg["codesign_round_status"],
        "maximum_codesign_rounds": prereg["maximum_codesign_rounds"],
        "validation64_use_count": prereg["validation64_use_count"],
        "blind128_use_count": prereg["blind128_use_count"],
    }
    registry.setdefault("frozen_code", {}).update(code)
    registry.setdefault("active_train_side_code", {}).update(code)
    historical = dict(dict(registry.get("c3_source_binding") or {}).get("historical_pilot_binding") or {})
    if not historical:
        raise ValueError("registry has lost the historical C3 pilot binding")
    historical_hashes = dict(historical.get("historical_runner_hashes") or {})
    if not historical_hashes:
        raise ValueError("historical C3 runner hashes are missing")
    relations = {
        name: {
            "historical_sha256": historical_hashes.get(name),
            "current_sha256": row["sha256"],
            "relationship": (
                "same_hash_at_reconciliation_not_retroactive"
                if historical_hashes.get(name) == row["sha256"]
                else "current_code_diverged_after_historical_pilot_not_retroactive"
            ),
        }
        for name, row in code.items()
        if name in historical_hashes
    }
    registry["c3_source_binding"] = {
        "schema": "md_qd_swarm_t32_c3_source_binding_v2",
        "gate_status": "pass_c3_current_executor_source_metadata_bound",
        "current_executor_status": "current_code_bound_runtime_preflight_pending",
        "current_code": code,
        "historical_pilot_binding": historical,
        "historical_current_relation": relations,
        "historical_current_boundary": "historical_pilot_bindings_are_execution_facts_not_retroactive_current_code_claims",
        "claim_boundary": (
            "Current code bindings do not alter canonical L0 execution facts. The recovery branch "
            "is separate and its command smoke is CPU-only until long-budget preflight completes."
        ),
    }
    c3 = dict(registry.get("c3_development") or {})
    c3["historical_l0_status"] = "blocked_bounded_c3_pilot_runtime_opportunity_failure"
    c3["current_source_binding"] = {
        "registry_key": "c3_source_binding",
        "historical_pilot_status": "runtime_opportunity_scientific_negative_preserved",
        "does_not_authorize": ["full C3 collection", "C3 training", "C4", "C5", "validation64", "blind128"],
    }
    registry["c3_development"] = c3
    recovery_registry = {
        "schema": "md_qd_swarm_t32_rivermark_city_recovery_registry_v1",
        "status": "v10_corrected_generator_controller_dispatch_preflight_pending",
        "authorization": recovery["authorization"],
        "target_pair_static_audit": recovery["target_audit"],
        "runtime_binding_preflight": recovery["runtime_binding"],
        "dispatch_binding_owner": "CURRENT_STATUS_after_final_registry_write",
        "executor_smoke_binding_owner": "CURRENT_STATUS_after_final_registry_write",
        "fresh_train_side_seed": 2026079601,
        "initial_job": "single_lane_g0t1_candidate_discovery_u120",
        "permissions": {
            "single_lane_g0t1_discovery_after_long_budget_preflight": True,
            "forced_actions_after_strict_discovery": True,
            "full_c3_collection": False,
            "c3_training": False,
            "c4": False,
            "c5": False,
            "validation64": False,
            "blind128": False,
        },
        "claim_boundary": "Within-city train-side recovery evidence only; not a rerun of canonical L0 or a RL/QD/formal-evaluation claim.",
    }
    if V3_PRELAUNCH_FAILURE.is_file():
        recovery_registry["historical_v3_prelaunch_failure"] = _source(V3_PRELAUNCH_FAILURE)
    if V4_PREFLIGHT_SCHEMA_FAILURE.is_file():
        recovery_registry["historical_v4_preflight_schema_failure"] = _source(V4_PREFLIGHT_SCHEMA_FAILURE)
    registry["rivermark_city_recovery"] = recovery_registry
    registry["current_permission"] = {
        "c3_target_generation_allowed": False,
        "c3_collection_allowed": False,
        "c3_bounded_paired_pilot_allowed": False,
        "city_recovery_single_lane_discovery_allowed_after_long_budget_preflight": True,
        "c3_reason": "Canonical L0 and V9 remain negatives. The only live path is the V10 fresh-seed, corrected-generator/controller G0T1 discovery after final preflight.",
        "formal_training_allowed": False,
        "validation64_allowed": False,
        "blind128_allowed": False,
    }
    registry["generated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(REGISTRY, registry)
    return {"registry": _source(REGISTRY), "machine": _source(MACHINE), "recovery": recovery}


def write_status(recovery_source_binding: Path) -> dict[str, Any]:
    _canonical_binding_check()
    machine = _machine_check()
    recovery = _recovery_inputs(require_dispatch=True)
    recovery_preflight = _read(RECOVERY_PREFLIGHT)
    if recovery_preflight.get("gate_status") != "pass_rivermark_city_recovery_g0t1_long_budget_preflight":
        raise ValueError("recovery long-budget preflight is missing or failed")
    registry = _read(REGISTRY)
    dispatch = _read(DISPATCH)
    dispatch_registry = dict(dispatch.get("experiment_registry") or {})
    if str(dispatch_registry.get("sha256") or "") != _sha(REGISTRY):
        raise ValueError("recovery dispatch does not bind the current registry")
    source_binding = _read(recovery_source_binding)
    if (
        source_binding.get("gate_status")
        != "pass_rivermark_city_recovery_current_executor_source_binding"
        or source_binding.get("isaac_started") is not False
        or source_binding.get("long_rollout_started") is not False
    ):
        raise ValueError("current recovery source-binding audit is missing or not CPU-only")
    status = _read(STATUS_JSON)
    code = _current_code()
    status["authority_rule"] = "CURRENT_STATUS.json and the machine contract are dynamic authority; historical pilot facts remain immutable."
    status["machine_contract_sha256"] = _sha(MACHINE)
    status["machine_contract_version"] = machine["contract_version"]
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    status["one_sentence_status"] = (
        "The canonical self-built L0 C3 pilot remains an immutable runtime-opportunity negative. "
        "V10 Rivermark city recovery has passed corrected generator/profile static support, no-app Isaac runtime binding and "
        "CPU command smoke; one fresh G0T1 U120 discovery remains pending final long-budget preflight."
    )
    status["next_actions"] = [
        "Complete recovery smoke-field audit and long-budget preflight against the source-bound city dispatch.",
        "Report the one-lane G0T1/U120 recovery job details, then execute discovery only.",
        "If discovery has zero target discovery, stop and classify the recovery version before any forced action or scale-up.",
    ]
    prereg = dict(machine.get("preregistration_contract") or {})
    status["preregistration_status"] = {
        "active_study_version": prereg["active_study_version"],
        "codesign_round_index": prereg["codesign_round_index"],
        "codesign_round_status": prereg["codesign_round_status"],
        "maximum_codesign_rounds": prereg["maximum_codesign_rounds"],
        "validation64_use_count": prereg["validation64_use_count"],
        "blind128_use_count": prereg["blind128_use_count"],
    }
    sources = dict(status.get("sources") or {})
    sources.update({
        "active_document_authority": _source(AUTHORITY),
        "active_execution_authority": _source(ACTIVE / "00_INDEX_AND_AUTHORITY.md"),
        "experiment_registry": _source(REGISTRY),
        "rivermark_city_recovery_authorization": recovery["authorization"],
        "rivermark_city_recovery_target_pair_static_audit": recovery["target_audit"],
        "rivermark_city_recovery_runtime_binding_preflight": recovery["runtime_binding"],
        "rivermark_city_recovery_dispatch_manifest": recovery["dispatch"],
        "rivermark_city_recovery_executor_contract_smoke": recovery["executor_smoke"],
        "rivermark_city_recovery_source_binding_reconciliation_audit": _source(recovery_source_binding),
        "rivermark_city_recovery_g0t1_long_budget_preflight": _source(RECOVERY_PREFLIGHT),
        "c3_runtime_opportunity_headroom_audit": _source(
            CANONICAL_ROOT / "c3_runtime_opportunity_headroom_audit.json"
        ),
        "c3_bounded_paired_pilot_audit_contract_smoke": _source(
            CANONICAL_ROOT / "c3_bounded_paired_pilot_audit_contract_smoke.json"
        ),
    })
    if V3_PRELAUNCH_FAILURE.is_file():
        sources["rivermark_city_recovery_v3_prelaunch_failure"] = _source(V3_PRELAUNCH_FAILURE)
    if V4_PREFLIGHT_SCHEMA_FAILURE.is_file():
        sources["rivermark_city_recovery_v4_preflight_schema_failure"] = _source(V4_PREFLIGHT_SCHEMA_FAILURE)
    status["sources"] = sources
    status["c3_source_binding"] = {
        "schema": "md_qd_swarm_t32_c3_source_binding_v2",
        "gate_status": "pass_c3_current_executor_source_binding",
        "isaac_started": False,
        "registry_sha256": _sha(REGISTRY),
        "current_code": code,
        "recovery_source_binding": _source(recovery_source_binding),
        "historical_current_boundary": "historical_pilot_bindings_are_execution_facts_not_retroactive_current_code_claims",
        "claim_boundary": "This current-code binding does not modify the historical L0 pilot or authorize scale-up.",
    }
    status["current_permission"] = dict(registry["current_permission"])
    stages = dict(status.get("stage_status") or {})
    stages["return_supervised_training"] = {
        "status": "rivermark_city_recovery_v10_single_lane_discovery_ready",
        "reason": "Canonical L0 full C3 remains blocked: c3_runtime_opportunity_headroom_audit.json records zero target discovery events and c3_bounded_paired_pilot_audit_contract_smoke.json preserves its strict negative label chain. V9 restored the City USD but used standard/global-median targets and Phase-0 control, producing no legal U120 range/FOV opportunity. V10 uses fresh seed 2026079601, generator-index-bound opening-aware/local-surface targets and current-runner legacy_hover_pd while preserving U120, safety, reward and overlay contracts.",
    }
    stages["rivermark_city_recovery"] = {
        "status": "v10_pass_static_and_runtime_binding_command_smoke_preflight_pending",
        "reason": "Fresh seed 2026079601, original city, validated opening-aware target generator, legacy_hover_pd, G0T1 first, one process and U120 only. No C3 training/C4/C5/validation/blind permission.",
    }
    stages["actor_critic_training"] = {"status": "blocked", "reason": "C3 recovery discovery and inner-dev evidence are not complete."}
    stages["online_qd_closure"] = {"status": "blocked", "reason": "C4 and descriptor causality are not admitted."}
    stages["validation64"] = {"status": "sealed_one_shot", "reason": "No recovery output may tune or open validation."}
    stages["blind128"] = {"status": "sealed_final_only", "reason": "Blind remains unopened."}
    status["stage_status"] = stages
    _atomic_json(STATUS_JSON, status)
    _atomic_text(STATUS_MD, "\n".join([
        "# T32 Current Status",
        "",
        "## Active Recovery",
        "",
        "The immutable self-built L0 C3 pilot is a runtime-opportunity scientific negative.",
        "The active branch is the separately authorized original Rivermark city recovery.",
        "Static target support, no-app Isaac 5.1 runtime binding, and CPU command smokes pass.",
        "The next legal live operation is one fresh seed 2026079601 G0T1 discovery at U120 under the V10 corrected City-to-E8g adapter after final preflight.",
        "",
        "## Boundaries",
        "",
        "No canonical L0 mutation or rerun. No full C3 collection/training, C4, C5, validation64, or blind128.",
        "Recovery evidence is within-city train-side only and is not RL, QD, or cross-map evidence.",
        "",
        "## Sources",
        "",
        f"- Machine contract SHA-256: `{_sha(MACHINE)}`",
        f"- Registry SHA-256: `{_sha(REGISTRY)}`",
        f"- Recovery dispatch SHA-256: `{_sha(DISPATCH)}`",
        f"- Recovery command smoke SHA-256: `{_sha(RECOVERY_SMOKE)}`",
        f"- Recovery source-binding audit SHA-256: `{_sha(recovery_source_binding)}`",
        "",
    ]))
    return {"status": _source(STATUS_JSON), "status_markdown": _source(STATUS_MD), "recovery": recovery}


def write_post_pilot_registry() -> dict[str, Any]:
    """Record the completed V10 bounded pilot while keeping scale-up closed."""

    # This must precede the mutable registry write: the dispatch binds these
    # exact pre-pilot bytes, not a status document rewritten after execution.
    _snapshot_registry_at_dispatch()
    write_registry()
    recovery = _post_pilot_inputs()
    registry = _read(REGISTRY)
    c3 = dict(registry.get("c3_development") or {})
    c3.update({
        "status": "bounded_c3_paired_pilot_passed_collection_scale_review_required",
        "historical_l0_status": "blocked_bounded_c3_pilot_runtime_opportunity_failure",
        "recovery_bounded_paired_pilot_audit": recovery["paired_pilot_audit"],
        "recovery_bounded_paired_pilot_audit_contract_smoke": recovery[
            "paired_pilot_audit_contract_smoke"
        ],
        "recovery_runtime_opportunity_audits": {
            "G0T1": recovery["g0_runtime_opportunity_audit"],
            "G1T1": recovery["g1_runtime_opportunity_audit"],
        },
        "recovery_g1_supplemental_preflight": recovery["g1_supplemental_preflight"],
        "next_gate": "eligible_for_c3_collection_scale_review_not_training_ready",
        "collection_scale_review": {
            "allowed": True,
            "scope": "CPU-only construction and audit of a new train-side collection manifest; no Isaac rollout",
            "does_not_authorize": [
                "C3 collection rollout",
                "C3 training",
                "C4",
                "C5",
                "validation64",
                "blind128",
            ],
        },
    })
    registry["c3_development"] = c3
    source_binding = dict(registry.get("c3_source_binding") or {})
    source_binding["current_executor_status"] = (
        "current_code_bound_completed_v10_recovery_pilot_not_retroactive"
    )
    source_binding["recovery_dispatch_time_registry_snapshot"] = recovery[
        "dispatch_time_registry_snapshot"
    ]
    source_binding["recovery_dispatch_current_authority_boundary"] = (
        "completed_dispatch_binds_immutable_launch_time_registry_snapshot; current_registry_records "
        "the completed dispatch and cannot retroactively alter its execution facts"
    )
    registry["c3_source_binding"] = source_binding
    recovery_registry = dict(registry.get("rivermark_city_recovery") or {})
    recovery_registry.update({
        "status": "v10_bounded_paired_pilot_passed_collection_scale_review_required",
        "dispatch_manifest": recovery["dispatch"],
        "dispatch_time_registry_snapshot": recovery["dispatch_time_registry_snapshot"],
        "paired_pilot_audit": recovery["paired_pilot_audit"],
        "paired_pilot_audit_contract_smoke": recovery["paired_pilot_audit_contract_smoke"],
        "runtime_opportunity_audits": {
            "G0T1": recovery["g0_runtime_opportunity_audit"],
            "G1T1": recovery["g1_runtime_opportunity_audit"],
        },
        "g1_supplemental_preflight": recovery["g1_supplemental_preflight"],
        "next_gate": "eligible_for_c3_collection_scale_review_not_training_ready",
        "permissions": {
            "single_lane_g0t1_discovery_after_long_budget_preflight": False,
            "forced_actions_after_strict_discovery": False,
            "c3_collection_scale_review": True,
            "full_c3_collection": False,
            "c3_training": False,
            "c4": False,
            "c5": False,
            "validation64": False,
            "blind128": False,
        },
        "claim_boundary": (
            "The completed V10 paired pilot is within-city, fresh train-side forced-return evidence. "
            "It demonstrates strict label variation and runtime opportunity only; it is not C3 training, "
            "true RL, QD, cross-map, validation, or blind evidence."
        ),
    })
    registry["rivermark_city_recovery"] = recovery_registry
    registry["current_permission"] = {
        "c3_target_generation_allowed": False,
        "c3_collection_scale_review_allowed": True,
        "c3_collection_allowed": False,
        "c3_bounded_paired_pilot_allowed": False,
        "city_recovery_single_lane_discovery_allowed_after_long_budget_preflight": False,
        "c3_reason": (
            "The immutable L0 and V9 negatives remain preserved. V10 has completed a strict paired pilot "
            "with realized-return variation; only the CPU-only C3 collection-scale review is now allowed."
        ),
        "formal_training_allowed": False,
        "validation64_allowed": False,
        "blind128_allowed": False,
    }
    registry["generated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(REGISTRY, registry)
    return {
        "registry": _source(REGISTRY),
        "dispatch_time_registry_snapshot": recovery["dispatch_time_registry_snapshot"],
        "paired_pilot_audit": recovery["paired_pilot_audit"],
        "next_gate": "eligible_for_c3_collection_scale_review_not_training_ready",
    }


def write_post_pilot_status(recovery_source_binding: Path) -> dict[str, Any]:
    """Write the dynamic completion state after a fresh post-pilot source audit."""

    _canonical_binding_check()
    machine = _machine_check()
    recovery = _post_pilot_inputs()
    registry = _read(REGISTRY)
    permission = dict(registry.get("current_permission") or {})
    c3 = dict(registry.get("c3_development") or {})
    recovery_registry = dict(registry.get("rivermark_city_recovery") or {})
    source_binding = _read(recovery_source_binding)
    required = {
        "registry_status": c3.get("status")
        == "bounded_c3_paired_pilot_passed_collection_scale_review_required",
        "recovery_status": recovery_registry.get("status")
        == "v10_bounded_paired_pilot_passed_collection_scale_review_required",
        "next_gate": c3.get("next_gate")
        == "eligible_for_c3_collection_scale_review_not_training_ready",
        "scale_review_only": permission.get("c3_collection_scale_review_allowed") is True
        and permission.get("c3_collection_allowed") is False
        and permission.get("formal_training_allowed") is False,
        "fresh_source_binding": source_binding.get("gate_status")
        == "pass_rivermark_city_recovery_current_executor_source_binding"
        and source_binding.get("isaac_started") is False
        and source_binding.get("long_rollout_started") is False,
    }
    failed = sorted(name for name, passed in required.items() if passed is not True)
    if failed:
        raise ValueError(f"post-pilot status cannot be written: {failed}")
    status = _read(STATUS_JSON)
    code = _current_code()
    status["authority_rule"] = "CURRENT_STATUS.json and the machine contract are dynamic authority; historical pilot facts remain immutable."
    status["machine_contract_sha256"] = _sha(MACHINE)
    status["machine_contract_version"] = machine["contract_version"]
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    status["one_sentence_status"] = (
        "The canonical self-built L0 C3 pilot remains an immutable runtime-opportunity negative. "
        "The separately versioned V10 original-Rivermark-city paired pilot passed strict forced-return "
        "lineage with non-default realized-return variation; only a CPU-only C3 collection-scale review is next."
    )
    status["next_actions"] = [
        "Run the CPU-only C3 collection-scale review against a fresh train-side L0-L3/L4-L5 design; do not launch Isaac.",
        "If and only if that review passes, construct a new source-bound collection dispatch and complete its long-budget preflight.",
        "Keep C3 training, C4, C5, validation64 and blind128 closed until collection and map-disjoint inner-dev gates pass.",
    ]
    sources = dict(status.get("sources") or {})
    sources.update({
        "active_document_authority": _source(AUTHORITY),
        "active_execution_authority": _source(ACTIVE / "00_INDEX_AND_AUTHORITY.md"),
        "experiment_registry": _source(REGISTRY),
        "rivermark_city_recovery_authorization": recovery["authorization"],
        "rivermark_city_recovery_target_pair_static_audit": recovery["target_audit"],
        "rivermark_city_recovery_runtime_binding_preflight": recovery["runtime_binding"],
        "rivermark_city_recovery_dispatch_manifest": recovery["dispatch"],
        "rivermark_city_recovery_dispatch_time_registry_snapshot": recovery[
            "dispatch_time_registry_snapshot"
        ],
        "rivermark_city_recovery_executor_contract_smoke": recovery["executor_smoke"],
        "rivermark_city_recovery_source_binding_reconciliation_audit": _source(recovery_source_binding),
        "rivermark_city_recovery_g0t1_long_budget_preflight": _source(RECOVERY_PREFLIGHT),
        "rivermark_city_recovery_g1t1_supplemental_preflight": recovery[
            "g1_supplemental_preflight"
        ],
        "rivermark_city_recovery_g0t1_runtime_opportunity_audit": recovery[
            "g0_runtime_opportunity_audit"
        ],
        "rivermark_city_recovery_g1t1_runtime_opportunity_audit": recovery[
            "g1_runtime_opportunity_audit"
        ],
        "rivermark_city_recovery_bounded_paired_pilot_audit": recovery["paired_pilot_audit"],
        "rivermark_city_recovery_bounded_paired_pilot_audit_contract_smoke": recovery[
            "paired_pilot_audit_contract_smoke"
        ],
    })
    status["sources"] = sources
    status["c3_source_binding"] = {
        "schema": "md_qd_swarm_t32_c3_source_binding_v2",
        "gate_status": "pass_c3_current_executor_source_binding",
        "isaac_started": False,
        "registry_sha256": _sha(REGISTRY),
        "current_code": code,
        "recovery_source_binding": _source(recovery_source_binding),
        "historical_current_boundary": "historical_pilot_bindings_are_execution_facts_not_retroactive_current_code_claims",
        "claim_boundary": (
            "Current-code binding and the V10 pilot do not modify the canonical L0 pilot or authorize "
            "collection rollout, C3 training, C4, C5, validation, or blind evaluation."
        ),
    }
    status["current_permission"] = permission
    stages = dict(status.get("stage_status") or {})
    stages["return_supervised_training"] = {
        "status": "rivermark_city_recovery_v10_bounded_paired_pilot_passed_collection_scale_review_required",
        "reason": (
            "The canonical L0 runtime-opportunity negative remains immutable. V10 recovery used fresh seed "
            "2026079601, opening-aware/local-surface targets and legacy_hover_pd at U120. Its G0T1 and G1T1 "
            "discoveries recorded target opportunity, and all eight strict forced-return labels pass; non-default "
            "returns differ from the default. This is recovery-pilot evidence only, so collection rollout and "
            "training remain closed pending a separate collection-scale review."
        ),
    }
    stages["rivermark_city_recovery"] = {
        "status": "v10_bounded_paired_pilot_passed_collection_scale_review_required",
        "reason": (
            "G0T1 and G1T1 both passed strict discovery, runtime-opportunity and four-action forced-return lineage. "
            "The completed pilot is within-city train-side evidence; the next allowed action is CPU-only scale review."
        ),
    }
    stages["actor_critic_training"] = {
        "status": "blocked",
        "reason": "C3 collection and map-disjoint L4-L5 inner-dev selector evidence are not complete.",
    }
    stages["online_qd_closure"] = {
        "status": "blocked",
        "reason": "C4 and descriptor causality are not admitted.",
    }
    stages["validation64"] = {"status": "sealed_one_shot", "reason": "No recovery result may tune or open validation."}
    stages["blind128"] = {"status": "sealed_final_only", "reason": "Blind remains unopened."}
    status["stage_status"] = stages
    _atomic_json(STATUS_JSON, status)
    _atomic_text(STATUS_MD, "\n".join([
        "# T32 Current Status",
        "",
        "## Active Recovery",
        "",
        "The immutable self-built L0 C3 pilot remains a runtime-opportunity scientific negative.",
        "The separately versioned V10 original-Rivermark-city bounded paired pilot passed strict forced-return lineage with non-default realized-return variation.",
        "The next allowed action is a CPU-only C3 collection-scale review; collection rollout and training remain closed.",
        "",
        "## Boundaries",
        "",
        "No canonical L0 mutation or rerun. No C3 collection rollout/training, C4, C5, validation64, or blind128.",
        "Recovery evidence is within-city train-side only and is not RL, QD, map-disjoint, validation, or blind evidence.",
        "",
        "## Sources",
        "",
        f"- Machine contract SHA-256: `{_sha(MACHINE)}`",
        f"- Registry SHA-256: `{_sha(REGISTRY)}`",
        f"- Recovery dispatch SHA-256: `{_sha(DISPATCH)}`",
        f"- Recovery paired-pilot audit SHA-256: `{_sha(RECOVERY_PILOT_AUDIT)}`",
        f"- Recovery source-binding audit SHA-256: `{_sha(recovery_source_binding)}`",
        "",
    ]))
    return {
        "status": _source(STATUS_JSON),
        "status_markdown": _source(STATUS_MD),
        "paired_pilot_audit": recovery["paired_pilot_audit"],
        "next_gate": "eligible_for_c3_collection_scale_review_not_training_ready",
    }


def main() -> int:
    global RECOVERY_ROOT, TARGET_AUDIT, RUNTIME_BINDING, DISPATCH
    global RECOVERY_SMOKE, RECOVERY_SOURCE_BINDING, RECOVERY_PREFLIGHT, V4_PREFLIGHT_SCHEMA_FAILURE
    global RECOVERY_PILOT_AUDIT, RECOVERY_PILOT_AUDIT_SMOKE, RECOVERY_G0_RUNTIME_AUDIT
    global RECOVERY_G1_RUNTIME_AUDIT, RECOVERY_G1_SUPPLEMENTAL_PREFLIGHT, RECOVERY_REGISTRY_AT_DISPATCH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase",
        choices=("registry", "status", "post-pilot-registry", "post-pilot-status"),
        required=True,
    )
    parser.add_argument("--recovery-root", type=Path, required=True)
    parser.add_argument("--target-audit", type=Path)
    parser.add_argument("--recovery-source-binding", type=Path)
    args = parser.parse_args()
    target_audit = args.target_audit
    if target_audit is None:
        version_root_audit = (
            args.recovery_root.resolve().parent
            / "rivermark_city_recovery_target_pair_static_audit.json"
        )
        if version_root_audit.is_file():
            target_audit = version_root_audit
    bundle = bundle_contract.RecoveryBundle.create(args.recovery_root, target_audit)
    RECOVERY_ROOT = bundle.root
    TARGET_AUDIT = bundle.target_audit
    RUNTIME_BINDING = bundle.runtime_binding
    DISPATCH = bundle.dispatch
    RECOVERY_SMOKE = bundle.executor_smoke
    RECOVERY_SOURCE_BINDING = bundle.source_binding
    RECOVERY_PREFLIGHT = bundle.preflight
    RECOVERY_PILOT_AUDIT = RECOVERY_ROOT / "c3_bounded_paired_pilot_audit.json"
    RECOVERY_PILOT_AUDIT_SMOKE = RECOVERY_ROOT / "c3_bounded_paired_pilot_audit_contract_smoke.json"
    RECOVERY_G0_RUNTIME_AUDIT = RECOVERY_ROOT / "g0t1_runtime_opportunity_audit.json"
    RECOVERY_G1_RUNTIME_AUDIT = RECOVERY_ROOT / "g1t1_runtime_opportunity_audit.json"
    RECOVERY_G1_SUPPLEMENTAL_PREFLIGHT = RECOVERY_ROOT / "g1t1_discovery_supplemental_preflight_r2.json"
    RECOVERY_REGISTRY_AT_DISPATCH = RECOVERY_ROOT / "experiment_registry_at_recovery_dispatch_snapshot.json"
    V4_PREFLIGHT_SCHEMA_FAILURE = RECOVERY_ROOT / "historical_v4_preflight_nonboolean_check_failure.json"
    if args.phase == "registry":
        report = write_registry()
    elif args.phase == "post-pilot-registry":
        report = write_post_pilot_registry()
    elif args.phase == "status":
        if args.recovery_source_binding is None:
            parser.error("--recovery-source-binding is required for status reconciliation")
        report = write_status(args.recovery_source_binding.resolve())
    else:
        if args.recovery_source_binding is None:
            parser.error("--recovery-source-binding is required for post-pilot status reconciliation")
        report = write_post_pilot_status(args.recovery_source_binding.resolve())
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
