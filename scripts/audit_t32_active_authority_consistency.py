#!/usr/bin/env python3
"""Audit only the current T32 plan authority, registry, and status chain."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import derive_t32_rivermark_city_lite as city_lite
import build_t32_city_lite_c3_forced_diffusion_canary_dispatch as canary_dispatch
import run_t32_c3_candidate_discovery as discovery_runner


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
ACTIVE = PLAN / "ACTIVE_PLAN_SET_2026-07-12"
AUTHORITY = PLAN / "T32_ACTIVE_DOCUMENT_AUTHORITY_2026-07-12.json"
PLAN_AUDIT = ACTIVE / "PLAN_SET_AUDIT.json"
REGISTRY = PLAN / "EXPERIMENT_REGISTRY.yaml"
STATUS = PLAN / "CURRENT_STATUS.json"
CONTRACT = PLAN / "T32_MACHINE_CONTRACT_2026-07-11.json"
DEFAULT_OUTPUT = PLAN / "ACTIVE_AUTHORITY_CONSISTENCY_AUDIT.json"
RUNTIME_ADMISSION_BUILDER = ROOT / "scripts" / "build_t32_city_lite_runtime_admission.py"
RUNTIME_ADMISSION_RUNNER = ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"
CITY_LITE_ADMISSION_RECONCILER = ROOT / "scripts" / "reconcile_t32_city_lite_runtime_admission.py"
CITY_LITE_PAIRED_INPUT_BUILDER = ROOT / "scripts" / "build_t32_city_lite_c3_paired_inputs.py"
U500_AUDIT_ROOT = ROOT / "debug" / "t32_u500_collection_20260714"
U500_CONTRACT_ROOT = ROOT / "paper_notes" / "t32_city_only_c3_collection_contract_cityslate_20260714_r11_u500"
U500_DISPATCH_ROOT = ROOT / "paper_notes" / "t32_city_only_c3_collection_dispatch_cityslate_20260714_r11_u500"
U500_PREFLIGHT_STAGE = "city_only_u500_dispatch_constructed_single_block_preflight_pending"
R13_ROOT = ROOT / "debug" / "t32_c3_candidate_contract_r13_20260714"
R13_DISPATCH_ROOT = ROOT / "paper_notes" / "t32_city_only_c3_collection_dispatch_cityslate_20260714_r13_v2_u500"
R13_AUTHORIZED_STAGE = "city_only_u500_r13_forced_only_continuation_authorized"
R13_STAGE = "city_only_u500_r13_transfer_completed_headroom_insufficient"
R13_HISTORY_STAGE = "r13_transfer_completed_cpu_candidate_contract_revision_only"
R14_ROOT = ROOT / "debug" / "t32_c3_candidate_contract_r14_v14_20260714"
R14_DISPATCH_ROOT = ROOT / "paper_notes" / "t32_city_only_c3_collection_dispatch_cityslate_20260714_r14_v14_u500_r3"
R14_STAGE = "city_u500_r14_v14_first_block_authorized_not_collection_or_training"
R14_ASSET_BLOCK_STAGE = "city_u500_r14_v14_blocked_city_usd_asset_resolution"
R14_FIRST_JOB = "city_u500_r14_v14_transfer_seed2026079725_g0t1"
R14_ASSET_BLOCK_REPLAY_BINDING = (
    R14_ROOT
    / "first_block_resume_execution_v4"
    / "city_only_c3_city_u500_r14_v14_transfer_seed2026079725_g0t1_forced_replay_binding_v1.json"
)
R14_BLOCK_CONTROL_SMOKE = (
    ROOT
    / "debug"
    / "t32_c3_systemic_root_cause_20260714"
    / "city_only_c3_collection_block_control_smoke_v3.json"
)
R14_INTERRUPTED_ACTION_QUARANTINE = (
    ROOT
    / "debug"
    / "t32_c3_systemic_root_cause_20260714"
    / "r14_v14_action01_interrupted_action_quarantine_audit_v3.json"
)
R14_ASSET_RECOVERY_INVENTORY = (
    ROOT
    / "debug"
    / "t32_c3_systemic_root_cause_20260714"
    / "r14_v14_city_asset_recovery_inventory_v4.json"
)
R14_SYSTEMIC_INVESTIGATION = (
    ROOT
    / "debug"
    / "t32_c3_systemic_root_cause_20260714"
    / "r14_v14_systemic_investigation_completion_v2.json"
)
R14_OFFICIAL_SOURCE_AVAILABILITY = (
    ROOT
    / "debug"
    / "t32_c3_systemic_root_cause_20260714"
    / "r14_v14_city_usd_official_source_availability_v1.json"
)
R13_EXPECTED_JOBS = {
    "city_u500_r13_transfer_seed2026079723_g0t1",
    "city_u500_r13_transfer_seed2026079723_g1t1",
    "city_u500_r13_transfer_seed2026079724_g0t1",
    "city_u500_r13_transfer_seed2026079724_g1t1",
}
C3_CURRENT_CODE = {
    "c3_candidate_discovery_runner": ROOT / "scripts" / "run_t32_c3_candidate_discovery.py",
    "c3_forced_return_runner": ROOT / "scripts" / "run_t32_c3_forced_return_label.py",
    "c3_collection_dispatch_builder": ROOT / "scripts" / "build_t32_c3_collection_dispatch_manifest.py",
    "c3_bounded_paired_pilot_auditor": ROOT / "scripts" / "audit_t32_c3_bounded_paired_pilot.py",
    "c3_bounded_paired_pilot_audit_contract_smoke": ROOT / "scripts" / "smoke_t32_c3_bounded_paired_pilot_audit.py",
    "c3_collection_executor_smoke": ROOT / "scripts" / "smoke_t32_c3_collection_executor.py",
    "c3_city_forced_replay_binding_builder": ROOT / "scripts" / "build_t32_city_only_c3_forced_replay_binding.py",
    "c3_city_collection_block_control_smoke": ROOT / "scripts" / "smoke_t32_city_only_c3_collection_block_control.py",
    "c3_interrupted_action_quarantine_auditor": ROOT / "scripts" / "audit_t32_city_only_c3_interrupted_action_quarantine.py",
    "c3_city_forced_return_v2_cpu_smoke": ROOT / "scripts" / "smoke_t32_city_only_c3_forced_return_v2.py",
    "c3_city_forced_return_v2_source_binding_auditor": ROOT / "scripts" / "audit_t32_city_only_c3_forced_return_v2_source_binding.py",
    "c3_r7_action02_continuation_eligibility_auditor": ROOT / "scripts" / "audit_t32_city_only_c3_r7_prelaunch_continuation_eligibility.py",
    "c3_r7_action00_runtime_log_auditor": ROOT / "scripts" / "audit_t32_city_only_c3_r7_action00_runtime_log.py",
    "c3_r7_action00_completion_reconciler": ROOT / "scripts" / "reconcile_t32_city_only_c3_r7_action00_default_forced_completion.py",
    "c3_r7_action01_opportunity_preflight_auditor": ROOT / "scripts" / "audit_t32_city_only_c3_r7_action01_opportunity_preflight.py",
    "c3_r7_action01_opportunity_source_binding_auditor": ROOT / "scripts" / "audit_t32_city_only_c3_r7_action01_opportunity_source_binding.py",
    "c3_r7_action01_opportunity_authorizer": ROOT / "scripts" / "authorize_t32_city_only_c3_r7_action01_opportunity.py",
    "c3_r7_action01_opportunity_strict_auditor": ROOT / "scripts" / "audit_t32_city_only_c3_r7_action01_opportunity_forced_return.py",
    "c3_r7_action01_opportunity_completion_reconciler": ROOT / "scripts" / "reconcile_t32_city_only_c3_r7_action01_opportunity_completion.py",
    "c3_r7_followup_forced_action_manager": ROOT / "scripts" / "manage_t32_city_only_c3_r7_followup_forced_action.py",
    "c3_r7_g0t1_four_action_slate_auditor": ROOT / "scripts" / "audit_t32_city_only_c3_r7_g0t1_four_action_slate.py",
    "c3_r7_g1t1_dispatch_contract": ROOT / "scripts" / "t32_city_only_c3_r7_g1t1_dispatch.py",
    "c3_dispatch_loader": ROOT / "scripts" / "t32_c3_dispatch_loader.py",
    "c3_r7_g1t1_discovery_cpu_smoke": ROOT / "scripts" / "smoke_t32_city_only_c3_r7_g1t1_discovery.py",
    "c3_r7_g1t1_discovery_manager": ROOT / "scripts" / "manage_t32_city_only_c3_r7_g1t1_discovery.py",
    "c3_r7_g1t1_action00_default_manager": ROOT / "scripts" / "manage_t32_city_only_c3_r7_g1t1_action00_default.py",
    "c3_r7_g1t1_followup_manager": ROOT / "scripts" / "manage_t32_city_only_c3_r7_g1t1_followup.py",
    "city_only_collection_block_executor": ROOT / "scripts" / "manage_t32_city_only_c3_collection_block.py",
    "c3_city_collection_contract_builder": ROOT / "scripts" / "build_t32_city_only_c3_collection_contract.py",
    "c3_city_collection_dispatch_builder": ROOT / "scripts" / "build_t32_city_only_c3_collection_dispatch.py",
    "c3_u500_return_contract_smoke": ROOT / "scripts" / "smoke_t32_c3_u500_return_contract.py",
    "c3_u500_source_binding_auditor": ROOT / "scripts" / "audit_t32_city_only_c3_u500_source_binding.py",
    "c3_r13_transfer_dispatch_builder": ROOT / "scripts" / "t32_city_u500_r13_transfer_dispatch.py",
    "c3_r13_forced_only_continuation_manager": ROOT / "scripts" / "run_t32_city_u500_r13_forced_only_continuation_wave.py",
    "c3_r13_forced_only_authority_reconciler": ROOT / "scripts" / "reconcile_t32_city_u500_r13_authority.py",
    "c3_r13_transfer_gate_auditor": ROOT / "scripts" / "audit_t32_city_u500_r13_transfer_gate.py",
    "c3_r13_postwave_authority_reconciler": ROOT / "scripts" / "reconcile_t32_city_u500_r13_postwave_authority.py",
    "c3_r14_v14_transfer_dispatch_builder": ROOT / "scripts" / "t32_city_u500_r14_v14_transfer_dispatch.py",
    "c3_r14_v14_authority_reconciler": ROOT / "scripts" / "reconcile_t32_city_u500_r14_v14_authority.py",
    "c3_r14_v14_asset_resolution_reconciler": ROOT / "scripts" / "reconcile_t32_city_u500_r14_v14_asset_resolution_block.py",
    "c3_city_usd_asset_resolution_auditor": ROOT / "scripts" / "audit_t32_city_usd_asset_resolution.py",
    "c3_city_usd_asset_recovery_inventory_auditor": ROOT / "scripts" / "audit_t32_city_usd_asset_recovery_inventory.py",
    "c3_city_usd_official_source_availability_auditor": ROOT / "scripts" / "audit_t32_city_usd_official_source_availability.py",
    "c3_city_u500_r14_v14_systemic_investigation_auditor": ROOT / "scripts" / "audit_t32_city_u500_r14_v14_systemic_investigation.py",
    "c3_candidate_selection_core": ROOT / "method" / "t32_qd_rl" / "closed_loop_labels.py",
    "c3_city_diverse_candidate_policy_smoke": ROOT / "scripts" / "smoke_t32_city_u500_diverse_candidate_policy.py",
    "c3_city_run_ledger_renderer": ROOT / "scripts" / "render_t32_c3_run_ledger.py",
    "c3_city_v14_candidate_contract_auditor": ROOT / "scripts" / "audit_t32_city_u500_v14_candidate_contract.py",
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else ROOT / path


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"missing bound artifact: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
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


def _audit_route_regret_staged_family_revision(
    *, authority: dict[str, Any], plan_audit: dict[str, Any], registry: dict[str, Any], status: dict[str, Any]
) -> dict[str, Any]:
    """Audit the current source-only C3 revision without reviving retired bundles.

    The older City-Lite authority branch hard-coded a retired three-seed bundle
    and a superseded physical-smoke lifecycle.  This branch instead validates
    the active source-bound route-regret/staged-family stage result and keeps
    every live permission closed until a fresh builder emits a new bundle.
    """

    checks: list[dict[str, Any]] = []

    def check(check_id: str, passed: bool, evidence: Any) -> None:
        checks.append({"id": check_id, "passed": bool(passed), "evidence": evidence})

    active = dict(status.get("active_c3_execution") or {})
    revision = dict(status.get("c3_staged_family_execution_source_revision_20260716") or {})
    physical_revision = dict(status.get("c3_route_regret_same_contract_physical_smoke_20260716") or {})
    city = dict(registry.get("rivermark_city_lite_v1") or {})
    registry_active = dict(registry.get("active_c3_execution") or {})
    physical_record = "c3_route_regret_same_contract_physical_smoke_20260716"
    canary_records = {
        "c3_route_regret_forced_diffusion_canary_cpu_verified_20260716": (
            "route_regret_forced_diffusion_canary_cpu_verified_one_discovery_action_open"
        ),
        "c3_route_regret_forced_diffusion_canary_recovery_cpu_verified_20260716": (
            "route_regret_forced_diffusion_canary_recovery_cpu_verified_one_discovery_action_open"
        ),
        "c3_route_regret_forced_diffusion_canary_recovery_discovery_pass_20260716": (
            "route_regret_forced_diffusion_canary_recovery_discovery_pass_one_default_action_open"
        ),
        "c3_route_regret_forced_diffusion_canary_recovery_default_pass_20260716": (
            "route_regret_forced_diffusion_canary_recovery_default_pass_one_diffusion_action_open"
        ),
        "c3_route_regret_forced_diffusion_canary_lineagefix_cpu_verified_20260716": (
            "route_regret_forced_diffusion_canary_lineagefix_cpu_verified_one_discovery_action_open"
        ),
        "c3_route_regret_forced_diffusion_canary_lineagefix_discovery_pass_20260716": (
            "route_regret_forced_diffusion_canary_lineagefix_discovery_pass_one_default_action_open"
        ),
        "c3_route_regret_forced_diffusion_canary_lineagefix_default_pass_20260716": (
            "route_regret_forced_diffusion_canary_lineagefix_default_pass_one_diffusion_action_open"
        ),
        "c3_route_regret_forced_diffusion_canary_lineagefix_execution_complete_20260716": (
            "route_regret_forced_diffusion_canary_lineagefix_execution_complete_live_closed"
        ),
    }
    timeout_record = "c3_route_regret_canary_discovery_timeout_quarantined_20260716"
    preflight_record = "c3_route_regret_recovery_diffusion_preflight_contract_failure_20260716"
    target_observation_record = "c3_target_observation_contract_v4_cpu_verified_live_closed"
    target_observation_status = "target_observation_contract_v4_cpu_verified_live_closed"
    target_observation_label_curve_record = "c3_target_observation_label_curve_v4_cpu_verified_live_closed"
    target_observation_label_curve_status = "target_observation_label_curve_v4_cpu_verified_live_closed"
    target_v4_bundle_record = "c3_target_v4_command_only_paired_bundle_constructed"
    target_v4_bundle_status = "target_v4_command_only_paired_bundle_constructed_g0_discovery_authorization_pending"
    target_v4_discovery_record = "c3_target_v4_g0t1_discovery_pass"
    target_v4_discovery_status = "target_v4_g0t1_discovery_pass_default_command_only_preflight_pending"
    preflight_revision = dict(status.get(preflight_record) or {})
    discovery_record = "c3_route_regret_forced_diffusion_canary_lineagefix_discovery_pass_20260716"
    diffusion_record = "c3_route_regret_forced_diffusion_canary_lineagefix_execution_complete_20260716"
    physical_stage_active = active.get("record") == physical_record
    canary_stage_active = active.get("record") in canary_records
    canary_completion_stage_active = active.get("record") == diffusion_record
    timeout_stage_active = active.get("record") == timeout_record
    preflight_stage_active = active.get("record") == preflight_record
    target_observation_base_stage_active = active.get("record") == target_observation_record
    target_observation_label_curve_stage_active = active.get("record") == target_observation_label_curve_record
    target_v4_bundle_stage_active = active.get("record") == target_v4_bundle_record
    target_v4_discovery_stage_active = active.get("record") == target_v4_discovery_record
    target_observation_stage_active = (
        target_observation_base_stage_active or target_observation_label_curve_stage_active
    )

    active_rows = [dict(row) for row in authority.get("active_plans") or []]
    active_hashes_ok = len(active_rows) == 8 and all(
        (path := _resolve(str(row.get("path") or ""))).is_file()
        and str(row.get("sha256") or "") == _sha(path)
        for row in active_rows
    )
    check(
        "active_document_authority_current",
        authority.get("schema") == "md_qd_swarm_t32_active_document_authority_v2"
        and authority.get("gate_status") == "pass_active_plan_set_authorized"
        and active_hashes_ok,
        {"active_plan_count": len(active_rows), "gate_status": authority.get("gate_status")},
    )
    check(
        "active_plan_set_audit_current",
        plan_audit.get("gate_status") == "pass_active_plan_set_audit"
        and str(plan_audit.get("authority_sha256") or "") == _sha(AUTHORITY),
        {"gate_status": plan_audit.get("gate_status"), "authority_sha256": plan_audit.get("authority_sha256")},
    )

    stage_binding = dict(active.get("staged_family_execution_stage_result") or {})
    stage_path = _resolve(str(stage_binding.get("path") or ""))
    stage: dict[str, Any] = {}
    stage_error = ""
    try:
        stage = _read(stage_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        stage_error = f"{type(exc).__name__}: {exc}"
    source_hashes = dict(dict(stage.get("bindings") or {}).get("source") or {})
    source_paths = {
        "RUN_C3_UNTIL_TERMINAL.py": ROOT / "RUN_C3_UNTIL_TERMINAL.py",
        "scripts/audit_t32_city_lite_c3_paired_cohort.py": ROOT / "scripts" / "audit_t32_city_lite_c3_paired_cohort.py",
        "scripts/smoke_t32_c3_early_efficiency_contract.py": ROOT / "scripts" / "smoke_t32_c3_early_efficiency_contract.py",
        "scripts/smoke_t32_c3_staged_family_execution.py": ROOT / "scripts" / "smoke_t32_c3_staged_family_execution.py",
        "scripts/smoke_t32_city_lite_pipeline.py": ROOT / "scripts" / "smoke_t32_city_lite_pipeline.py",
        "scripts/smoke_t32_public_route_regret_contract.py": ROOT / "scripts" / "smoke_t32_public_route_regret_contract.py",
        "scripts/smoke_t32_candidate_source_route_quota.py": ROOT / "scripts" / "smoke_t32_candidate_source_route_quota.py",
    }
    stage_sources_current = all(
        path.is_file() and str(source_hashes.get(name) or "") == _sha(path)
        for name, path in source_paths.items()
    )
    stage_ok = (
        not stage_error
        and stage_path.is_file()
        and str(stage_binding.get("sha256") or "") == _sha(stage_path)
        and stage.get("schema") == "md_qd_swarm_t32_c3_staged_family_execution_source_revision_stage_result_v1"
        and dict(stage.get("result") or {}).get("isaac_started") is False
        and dict(stage.get("gate") or {}).get("status") == "pass_cpu_source_revision"
        and dict(stage.get("permissions") or {}).get("g0_live") is False
        and dict(stage.get("permissions") or {}).get("collection") is False
        # The v4 observation contract intentionally revised several sources
        # after this route-regret stage.  In that state this is an immutable
        # predecessor binding; the v4 stage below owns current-source checks.
        and (stage_sources_current or target_observation_stage_active or target_v4_bundle_stage_active or target_v4_discovery_stage_active)
    )
    check(
        "route_regret_staged_family_stage_result_current",
        stage_ok,
        {
            "error": stage_error,
            "path": str(stage_path),
            "sources_current": stage_sources_current,
            "predecessor_of_target_observation_v4": target_observation_stage_active,
        },
    )

    target_binding = dict(active.get("target_observation_contract_revision") or {})
    target_stage_path = _resolve(str(target_binding.get("path") or ""))
    target_stage: dict[str, Any] = {}
    target_error = ""
    try:
        target_stage = _read(target_stage_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        target_error = f"{type(exc).__name__}: {exc}"
    target_source_hashes = dict(dict(target_stage.get("bindings") or {}).get("source_files") or {})
    target_sources_current = bool(target_source_hashes) and all(
        (source_path := ROOT / "scripts" / source_name).is_file()
        and str(bound_hash or "") == _sha(source_path)
        for source_name, bound_hash in target_source_hashes.items()
    )
    target_smokes = dict(dict(target_stage.get("bindings") or {}).get("smokes") or {})
    required_target_smokes = {
        "target_planned_default_sensor_tube",
        "actual_sensor_tube_contract",
        "confirmed_curve",
        "early_efficiency",
        "public_route_regret",
        "city_lite_pipeline",
    }
    target_smokes_current = (
        set(target_smokes) == required_target_smokes
        and all(
            (smoke_path := _resolve(str(dict(row).get("path") or ""))).is_file()
            and str(dict(row).get("sha256") or "") == _sha(smoke_path)
            and dict(row).get("result") == "pass"
            for row in target_smokes.values()
        )
    )
    target_mechanism = dict(target_stage.get("mechanism") or {})
    target_observables = dict(target_stage.get("observables") or {})
    target_permissions = dict(target_stage.get("permissions") or {})
    target_observation_ok = (
        target_observation_base_stage_active
        and not target_error
        and active.get("id") == target_observation_record
        and active.get("status") == target_observation_status
        and str(target_binding.get("sha256") or "") == _sha(target_stage_path)
        and target_stage.get("schema") == "md_qd_swarm_t32_c3_target_observation_contract_v4_stage_result_v1"
        and target_stage.get("result") == "pass_cpu_only"
        and dict(target_stage.get("gate") or {}).get("status")
        == "pass_planned_default_sensor_tube_and_observation_contract_cpu_revision"
        and dict(target_stage.get("gate") or {}).get("live_permission_released") is False
        and target_mechanism.get("target_contract") == "city_lite_c3_opportunity_visibility_targets_v4"
        and target_mechanism.get("observation_contract")
        == "evaluator_unique_earliest_confirmation_event_curve_u10_to_u500_v1"
        and target_mechanism.get("raw_lidar_semantic_target_classifier") is False
        and target_observables.get("curve")
        == "exactly U10,U20,...,U500 from earliest unique target_confirmed_release_agents events"
        and int(dict(target_observables.get("g0") or {}).get("planned_default_direct_detection_count", -1)) == 0
        and int(dict(target_observables.get("g1") or {}).get("planned_default_direct_detection_count", -1)) == 0
        and all(target_permissions.get(name) is False for name in (
            "c3_training", "c4", "c5", "collection", "g0_live", "g1_live", "validation", "sealed_final",
        ))
        and target_sources_current
        and target_smokes_current
    )
    check(
        "target_observation_contract_v4_stage_current_or_not_required",
        target_observation_ok if target_observation_base_stage_active else True,
        {
            "active": target_observation_base_stage_active,
            "error": target_error,
            "path": str(target_stage_path),
            "sources_current": target_sources_current,
            "smokes_current": target_smokes_current,
        },
    )

    label_curve_binding = dict(active.get("target_observation_label_curve_contract_revision") or {})
    label_curve_stage_path = _resolve(str(label_curve_binding.get("path") or ""))
    label_curve_stage: dict[str, Any] = {}
    label_curve_error = ""
    try:
        label_curve_stage = _read(label_curve_stage_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        label_curve_error = f"{type(exc).__name__}: {exc}"
    label_curve_sources = dict(dict(label_curve_stage.get("bindings") or {}).get("source_files") or {})
    label_curve_sources_current = bool(label_curve_sources) and all(
        (source_path := ROOT / "scripts" / source_name).is_file()
        and str(bound_hash or "") == _sha(source_path)
        for source_name, bound_hash in label_curve_sources.items()
    )
    label_curve_smokes = dict(dict(label_curve_stage.get("bindings") or {}).get("smokes") or {})
    label_curve_smokes_current = (
        set(label_curve_smokes) == {"confirmed_return_curve_label", "city_lite_pipeline"}
        and all(
            (smoke_path := _resolve(str(dict(row).get("path") or ""))).is_file()
            and str(dict(row).get("sha256") or "") == _sha(smoke_path)
            and dict(row).get("result") == "pass"
            for row in label_curve_smokes.values()
        )
    )
    label_curve_mechanism = dict(label_curve_stage.get("mechanism") or {})
    label_curve_observables = dict(label_curve_stage.get("observables") or {})
    label_curve_permissions = dict(label_curve_stage.get("permissions") or {})
    label_curve_ok = (
        target_observation_label_curve_stage_active
        and not label_curve_error
        and active.get("id") == target_observation_label_curve_record
        and active.get("status") == target_observation_label_curve_status
        and str(label_curve_binding.get("sha256") or "") == _sha(label_curve_stage_path)
        and label_curve_stage.get("schema")
        == "md_qd_swarm_t32_c3_target_observation_label_curve_v4_stage_result_v1"
        and label_curve_stage.get("result") == "pass_cpu_only"
        and dict(label_curve_stage.get("gate") or {}).get("status")
        == "pass_u10_to_u500_strict_label_curve_propagation_cpu_revision"
        and dict(label_curve_stage.get("gate") or {}).get("live_permission_released") is False
        and label_curve_mechanism.get("active_target_contract")
        == "city_lite_c3_opportunity_visibility_targets_v4"
        and label_curve_mechanism.get("active_observation_contract")
        == "u10_to_u500_unique_confirmation_curve_v1"
        and label_curve_observables.get("fail_closed_when_any_intermediate_point_is_missing") is True
        and label_curve_observables.get("candidate_default_delta_consistency_checked") is True
        and all(label_curve_permissions.get(name) is False for name in (
            "c3_training", "c4", "c5", "collection", "g0_live", "g1_live", "validation", "sealed_final",
        ))
        and label_curve_sources_current
        and label_curve_smokes_current
    )
    check(
        "target_observation_label_curve_v4_stage_current_or_not_required",
        label_curve_ok if target_observation_label_curve_stage_active else True,
        {
            "active": target_observation_label_curve_stage_active,
            "error": label_curve_error,
            "path": str(label_curve_stage_path),
            "sources_current": label_curve_sources_current,
            "smokes_current": label_curve_smokes_current,
        },
    )

    bundle_stage_binding = dict(active.get("target_v4_paired_bundle_stage_result") or {})
    bundle_stage_path = _resolve(str(bundle_stage_binding.get("path") or ""))
    bundle_stage: dict[str, Any] = {}
    bundle_stage_error = ""
    try:
        bundle_stage = _read(bundle_stage_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        bundle_stage_error = f"{type(exc).__name__}: {exc}"
    bundle_stage_sources = dict(dict(bundle_stage.get("bindings") or {}).get("source_files") or {})
    bundle_stage_sources_current = bool(bundle_stage_sources) and all(
        (source_path := ROOT / "scripts" / source_name).is_file()
        and str(bound_hash or "") == _sha(source_path)
        for source_name, bound_hash in bundle_stage_sources.items()
    )
    staged_bundle_binding = dict(dict(bundle_stage.get("bindings") or {}).get("paired_input_bundle") or {})
    active_bundle_binding = dict(active.get("paired_input_bundle") or {})
    bundle_stage_ok = (
        target_v4_bundle_stage_active
        and not bundle_stage_error
        and str(bundle_stage_binding.get("sha256") or "") == _sha(bundle_stage_path)
        and bundle_stage.get("schema") == "md_qd_swarm_t32_c3_target_v4_command_only_bundle_stage_result_v1"
        and bundle_stage.get("result") == "pass_cpu_only"
        and dict(bundle_stage.get("gate") or {}).get("status")
        == "pass_target_v4_command_only_paired_bundle_construction"
        and dict(bundle_stage.get("gate") or {}).get("live_permission_released") is False
        and all(dict(bundle_stage.get("checks") or {}).values())
        and bundle_stage_sources_current
        and {
            key: active_bundle_binding.get(key)
            for key in ("path", "sha256", "size_bytes")
        } == staged_bundle_binding
        and list(dict(bundle_stage.get("bindings") or {}).get("paired_gate_seeds") or [])
        == list(active_bundle_binding.get("paired_gate_seeds") or [])
        and len(list(active_bundle_binding.get("paired_gate_seeds") or [])) == 8
    )
    check(
        "target_v4_command_only_bundle_stage_current_or_not_required",
        bundle_stage_ok if target_v4_bundle_stage_active else True,
        {
            "active": target_v4_bundle_stage_active,
            "error": bundle_stage_error,
            "path": str(bundle_stage_path),
            "sources_current": bundle_stage_sources_current,
        },
    )

    discovery_stage_binding = dict(active.get("target_v4_g0t1_discovery_stage_result") or {})
    discovery_stage_path = _resolve(str(discovery_stage_binding.get("path") or ""))
    discovery_stage: dict[str, Any] = {}
    discovery_stage_error = ""
    try:
        discovery_stage = _read(discovery_stage_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        discovery_stage_error = f"{type(exc).__name__}: {exc}"
    discovery_stage_sources = dict(dict(discovery_stage.get("bindings") or {}).get("source_files") or {})
    discovery_stage_sources_current = bool(discovery_stage_sources) and all(
        (source_path := ROOT / "scripts" / source_name).is_file()
        and str(bound_hash or "") == _sha(source_path)
        for source_name, bound_hash in discovery_stage_sources.items()
    )
    staged_discovery_binding = dict(dict(discovery_stage.get("bindings") or {}).get("discovery_result") or {})
    active_discovery_binding = dict(active.get("g0t1_discovery_result") or {})
    discovery_stage_ok = (
        target_v4_discovery_stage_active
        and not discovery_stage_error
        and str(discovery_stage_binding.get("sha256") or "") == _sha(discovery_stage_path)
        and discovery_stage.get("schema") == "md_qd_swarm_t32_c3_target_v4_discovery_stage_result_v1"
        and discovery_stage.get("result") == "pass_runtime_discovery"
        and dict(discovery_stage.get("gate") or {}).get("status") == "pass_target_v4_g0t1_discovery"
        and dict(discovery_stage.get("gate") or {}).get("live_permission_released") is False
        and all(dict(discovery_stage.get("checks") or {}).values())
        and discovery_stage_sources_current
        and {
            key: active_discovery_binding.get(key)
            for key in ("path", "sha256", "size_bytes")
        } == staged_discovery_binding
        and int(dict(discovery_stage.get("bindings") or {}).get("seed", -1)) == 767738385
        and dict(discovery_stage.get("bindings") or {}).get("scenario_cell_id") == "G0T1"
    )
    check(
        "target_v4_g0t1_discovery_stage_current_or_not_required",
        discovery_stage_ok if target_v4_discovery_stage_active else True,
        {
            "active": target_v4_discovery_stage_active,
            "error": discovery_stage_error,
            "path": str(discovery_stage_path),
            "sources_current": discovery_stage_sources_current,
        },
    )

    expected_record = (
        target_v4_discovery_record if target_v4_discovery_stage_active else
        target_v4_bundle_record if target_v4_bundle_stage_active else
        target_observation_label_curve_record if target_observation_label_curve_stage_active else
        target_observation_record if target_observation_base_stage_active else
        str(active.get("record")) if canary_stage_active else
        preflight_record if preflight_stage_active else
        timeout_record if timeout_stage_active else
        physical_record if physical_stage_active else
        "c3_staged_family_execution_source_revision_20260716"
    )
    expected_status = (
        target_v4_discovery_status if target_v4_discovery_stage_active else
        target_v4_bundle_status if target_v4_bundle_stage_active else
        target_observation_label_curve_status if target_observation_label_curve_stage_active else
        target_observation_status if target_observation_base_stage_active else
        canary_records[str(active.get("record"))] if canary_stage_active else
        "recovery_diffusion_preflight_contract_failure_fresh_canary_builder_open"
        if preflight_stage_active else
        "isolated_canary_discovery_partial_quarantined_fresh_canary_builder_open"
        if timeout_stage_active else
        "route_regret_source_revision_and_same_contract_physical_smoke_passed_canary_builder_pending"
        if physical_stage_active else
        "g0_diffusion_gate_failed_current_cohort_retired_route_and_staged_family_contract_cpu_verified"
    )
    check(
        "status_and_registry_name_same_current_stage",
        active.get("record") == expected_record
        and active.get("status") == expected_status
        and registry_active.get("record") == expected_record
        and registry_active.get("status") == expected_status
        and registry_active.get("next_gate") == active.get("next_gate"),
        {"status_record": active.get("record"), "registry_record": registry_active.get("record")},
    )
    physical_binding = dict(active.get("same_contract_physical_smoke") or {})
    physical_path = _resolve(str(physical_binding.get("path") or ""))
    physical_stage: dict[str, Any] = {}
    physical_error = ""
    try:
        physical_stage = _read(physical_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        physical_error = f"{type(exc).__name__}: {exc}"
    runner_path = ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"
    physical_checks = {
        "scene_load", "spawn", "lidar_visibility", "route_execution", "collision_clearance",
        "safety", "hidden_leakage_false", "durable_completion", "cancellation_behavior",
    }
    physical_ok = (
        (physical_stage_active or canary_stage_active or timeout_stage_active or preflight_stage_active
         or target_observation_stage_active)
        and not physical_error
        and physical_binding.get("sha256") == _sha(physical_path)
        and physical_stage.get("schema") == "md_qd_swarm_t32_city_lite_same_contract_physical_smoke_v1"
        and physical_stage.get("gate_status") == "pass_city_lite_same_contract_physical_smoke"
        and set(dict(physical_stage.get("checks") or {})) == physical_checks
        and all(dict(physical_stage.get("checks") or {}).values())
        and physical_stage.get("hidden_leakage") is False
        and dict(physical_stage.get("resource_usage") or {}) == {
            "isaac_processes": 4, "parallelism": 4, "retry": 0, "workers": 4,
        }
        and (
            target_observation_stage_active
            or dict(dict(physical_stage.get("same_contract") or {}).get("e8g_runner") or {})
            == _binding(runner_path)
        )
        and int(physical_revision.get("consumed_seed", -1)) == 467248984
        and int(physical_binding.get("seed", -1)) == 467248984
        and dict(physical_revision.get("semantic_canary") or {}).get("proposal_route_executed") is False
    )
    check(
        "same_contract_physical_smoke_current_or_not_required",
        physical_ok if (
            physical_stage_active or canary_stage_active or timeout_stage_active or preflight_stage_active
            or target_observation_stage_active
        ) else True,
        {
            "active": physical_stage_active,
            "required_by_canary": canary_stage_active,
            "required_by_timeout_recovery": timeout_stage_active,
            "required_by_preflight_recovery": preflight_stage_active,
            "required_by_target_observation_v4": target_observation_stage_active,
            "error": physical_error,
            "path": str(physical_path),
        },
    )
    canary_binding = dict(active.get("forced_diffusion_canary_input_bundle") or {})
    canary_dispatch_binding = dict(active.get("forced_diffusion_canary_dispatch") or {})
    canary_smoke_binding = dict(active.get("forced_diffusion_canary_cpu_smoke") or {})
    canary_bundle_path = _resolve(str(canary_binding.get("path") or ""))
    canary_dispatch_path = _resolve(str(canary_dispatch_binding.get("path") or ""))
    canary_smoke_path = _resolve(str(canary_smoke_binding.get("path") or ""))
    canary_error = ""
    try:
        canary_bundle = _read(canary_bundle_path)
        canary_smoke = _read(canary_smoke_path)
        canary_manifest = canary_dispatch.validate(canary_dispatch_path)
    except (OSError, ValueError, json.JSONDecodeError, canary_dispatch.CanaryDispatchError) as exc:
        canary_error = f"{type(exc).__name__}: {exc}"
        canary_bundle, canary_smoke, canary_manifest = {}, {}, {}
    canary_ok = (
        canary_stage_active
        and not canary_error
        and str(canary_binding.get("sha256") or "") == _sha(canary_bundle_path)
        and str(canary_dispatch_binding.get("sha256") or "") == _sha(canary_dispatch_path)
        and str(canary_smoke_binding.get("sha256") or "") == _sha(canary_smoke_path)
        and canary_bundle.get("schema") == "md_qd_swarm_t32_city_lite_forced_diffusion_canary_input_bundle_v1"
        and canary_manifest.get("schema") == canary_dispatch.SCHEMA
        and canary_smoke.get("schema") == "md_qd_swarm_t32_c3_forced_diffusion_canary_cpu_smoke_v1"
        and canary_smoke.get("gate_status") == "pass_c3_forced_diffusion_canary_cpu_smoke"
        and all(dict(canary_smoke.get("checks") or {}).values())
        and int(canary_bundle.get("canary_seed", -1)) == int(
            dict(canary_manifest.get("canary") or {}).get("seed", -2)
        )
        and dict(canary_manifest.get("canary") or {}).get("formal_paired_cohort") is False
        and dict(canary_manifest.get("command_plan") or {}).get("execution_order")
        == ["candidate_discovery", "heuristic_default", "diffusion_opportunity"]
        and dict(canary_manifest.get("command_plan") or {}).get("forbidden_action_indices") == [2, 3]
    )
    check(
        "isolated_forced_diffusion_canary_cpu_contract_current_or_not_required",
        canary_ok if canary_stage_active else True,
        {"active": canary_stage_active, "error": canary_error, "bundle": str(canary_bundle_path)},
    )
    discovery_binding = dict(active.get("canary_discovery_result") or {})
    discovery_path = _resolve(str(discovery_binding.get("path") or ""))
    discovery_error = ""
    try:
        discovery_payload = _read(discovery_path)
        discovery_runner.validate_discovery_result(discovery_payload)
    except (OSError, ValueError, json.JSONDecodeError, discovery_runner.DiscoveryError) as exc:
        discovery_error = f"{type(exc).__name__}: {exc}"
        discovery_payload = {}
    discovery_selection_checks = dict(
        dict(discovery_payload.get("opportunity_selection_audit") or {}).get("checks") or {}
    )
    discovery_ok = (
        active.get("record") == discovery_record
        and not discovery_error
        and str(discovery_binding.get("sha256") or "") == _sha(discovery_path)
        and discovery_payload.get("execution_returncode") == 0
        and discovery_payload.get("formal_claim_allowed") is False
        and discovery_selection_checks.get("diffusion_public_route_contract_complete") is True
        and discovery_selection_checks.get("family_lineage_bound") is True
    )
    check(
        "recovery_canary_discovery_current_or_not_required",
        discovery_ok if active.get("record") == discovery_record else True,
        {"active": active.get("record") == discovery_record, "error": discovery_error, "path": str(discovery_path)},
    )
    default_record = "c3_route_regret_forced_diffusion_canary_lineagefix_default_pass_20260716"
    default_binding = dict(active.get("canary_default_result") or {})
    default_path = _resolve(str(default_binding.get("path") or ""))
    default_error = ""
    try:
        default_payload = _read(default_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        default_error = f"{type(exc).__name__}: {exc}"
        default_payload = {}
    default_metrics = dict(default_payload.get("rollout_metrics") or {})
    default_activation = dict(default_payload.get("activation_checks") or {})
    default_ok = (
        active.get("record") == default_record
        and not default_error
        and str(default_binding.get("sha256") or "") == _sha(default_path)
        and default_payload.get("schema") == "md_qd_swarm_t32_c3_forced_return_result_v1"
        and default_payload.get("status") == "pass_c3_forced_return"
        and int(default_payload.get("action_index", -1)) == 0
        and default_payload.get("hidden_leakage") is False
        and default_payload.get("execution_returncode") == 0
        and default_metrics.get("route_executed") is True
        and default_metrics.get("safety_fail") is False
        and default_metrics.get("duplicate_coverage_delta") is None
        and bool(default_activation)
        and all(default_activation.values())
    )
    check(
        "recovery_canary_default_current_or_not_required",
        default_ok if active.get("record") == default_record else True,
        {"active": active.get("record") == default_record, "error": default_error, "path": str(default_path)},
    )
    diffusion_binding = dict(active.get("canary_diffusion_result") or {})
    diffusion_path = _resolve(str(diffusion_binding.get("path") or ""))
    diffusion_stage_binding = dict(active.get("lineagefix_forced_diffusion_semantic_stage_result") or {})
    diffusion_stage_path = _resolve(str(diffusion_stage_binding.get("path") or ""))
    diffusion_error = ""
    try:
        diffusion_payload = _read(diffusion_path)
        diffusion_stage = _read(diffusion_stage_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        diffusion_error = f"{type(exc).__name__}: {exc}"
        diffusion_payload, diffusion_stage = {}, {}
    diffusion_metrics = dict(diffusion_payload.get("rollout_metrics") or {})
    diffusion_activation = dict(diffusion_payload.get("activation_checks") or {})
    diffusion_lineage = dict(diffusion_payload.get("opportunity_family_lineage") or {})
    diffusion_ok = (
        canary_completion_stage_active
        and not diffusion_error
        and str(diffusion_binding.get("sha256") or "") == _sha(diffusion_path)
        and str(diffusion_stage_binding.get("sha256") or "") == _sha(diffusion_stage_path)
        and diffusion_payload.get("schema") == "md_qd_swarm_t32_c3_forced_return_result_v1"
        and diffusion_payload.get("status") == "pass_c3_forced_return"
        and int(diffusion_payload.get("action_index", -1)) == 1
        and diffusion_payload.get("hidden_leakage") is False
        and diffusion_payload.get("execution_returncode") == 0
        and diffusion_metrics.get("route_executed") is True
        and diffusion_metrics.get("safety_fail") is False
        and diffusion_metrics.get("duplicate_coverage_delta") is None
        and bool(diffusion_activation)
        and all(diffusion_activation.values())
        and diffusion_lineage.get("role") == "diffusion_opportunity"
        and diffusion_lineage.get("candidate_set_hash") == diffusion_payload.get("candidate_set_hash")
        and diffusion_stage.get("gate") == "pass_bound_diffusion_route_execution_semantic_canary"
        and diffusion_stage.get("result") == "pass_execution_semantics_not_paired_headroom"
        and dict(diffusion_stage.get("execution") or {}).get("route_substitution") is False
    )
    check(
        "lineagefix_canary_bound_diffusion_execution_current_or_not_required",
        diffusion_ok if canary_completion_stage_active else True,
        {
            "active": canary_completion_stage_active,
            "error": diffusion_error,
            "result": str(diffusion_path),
            "stage_result": str(diffusion_stage_path),
        },
    )
    timeout_revision = dict(status.get(timeout_record) or {})
    timeout_binding = dict(active.get("canary_discovery_quarantine") or {})
    timeout_path = _resolve(str(timeout_binding.get("path") or ""))
    timeout_error = ""
    try:
        timeout_payload = _read(timeout_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        timeout_error = f"{type(exc).__name__}: {exc}"
        timeout_payload = {}
    timeout_ok = (
        timeout_stage_active
        and not timeout_error
        and str(timeout_binding.get("sha256") or "") == _sha(timeout_path)
        and timeout_payload.get("status") == "quarantined_incomplete_orchestrator_timeout"
        and timeout_payload.get("failure_class") == "cancellation_or_partial_no_durable_discovery_completion"
        and timeout_payload.get("seed_reuse_allowed") is False
        and timeout_revision.get("seed_reuse_allowed") is False
        and int(timeout_revision.get("seed", -1)) == int(timeout_payload.get("seed", -2))
        and not dict(active.get("forced_diffusion_canary_input_bundle") or {})
    )
    detached_preflight = dict(timeout_revision.get("detached_supervision_cpu_preflight") or {})
    detached_source = dict(detached_preflight.get("source") or {})
    detached_source_path = _resolve(str(detached_source.get("path") or ""))
    timeout_ok = (
        timeout_ok
        and detached_source_path.is_file()
        and str(detached_source.get("sha256") or "") == _sha(detached_source_path)
        and set(detached_preflight.get("checks") or {}) == {
            "command_only_discovery_preflight_passes", "action2_rejected_fail_closed",
            "no_isaac_started", "no_authorization_consumed",
        }
    )
    check(
        "canary_timeout_quarantine_current_or_not_required",
        timeout_ok if timeout_stage_active else True,
        {"active": timeout_stage_active, "error": timeout_error, "path": str(timeout_path)},
    )
    preflight_binding = dict(active.get("canary_diffusion_preflight_failure") or {})
    preflight_path = _resolve(str(preflight_binding.get("path") or ""))
    preflight_error = ""
    try:
        preflight_payload = _read(preflight_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        preflight_error = f"{type(exc).__name__}: {exc}"
        preflight_payload = {}
    preflight_ok = (
        preflight_stage_active
        and not preflight_error
        and str(preflight_binding.get("sha256") or "") == _sha(preflight_path)
        and preflight_payload.get("failure_class") == "source_bound_command_only_role_lineage_contract_mismatch"
        and dict(preflight_payload.get("result") or {}).get("isaac_started") is False
        and dict(preflight_payload.get("result") or {}).get("authorization_consumed") is False
        and preflight_revision.get("seed_reuse_allowed") is False
    )
    check(
        "recovery_diffusion_preflight_failure_current_or_not_required",
        preflight_ok if preflight_stage_active else True,
        {"active": preflight_stage_active, "error": preflight_error, "path": str(preflight_path)},
    )
    check(
        "city_lite_scene_and_runtime_admission_retained",
        city.get("scene_id") == city_lite.SCENE_ID
        and city.get("active_artifact_revision") == "r2"
        and dict(active.get("runtime_admission") or {}).get("seed") == 803501962,
        {"scene_id": city.get("scene_id"), "revision": city.get("active_artifact_revision")},
    )

    retired = dict(status.get("c3_diffusion_route_regret_revision_20260716") or {}).get("retired_cohort") or {}
    retired_seeds = list(dict(retired).get("seeds") or [])
    check(
        "retired_diffusion_cohort_is_not_reactivated",
        dict(retired).get("reuse_allowed") is False
        and len(retired_seeds) == 8
        and (
            bool(dict(active.get("paired_input_bundle") or {})) if (target_v4_bundle_stage_active or target_v4_discovery_stage_active)
            else not dict(active.get("paired_input_bundle") or {})
        )
        and not set(retired_seeds).intersection(
            {int(value) for value in dict(active.get("paired_input_bundle") or {}).get("paired_gate_seeds") or []}
        ),
        {"retired_seed_count": len(retired_seeds), "active_bundle": active.get("paired_input_bundle")},
    )

    active_permissions = dict(active.get("permissions") or {})
    revision_permissions = dict(revision.get("permissions") or {})
    closed_live_keys = (
        "g0_live", "g1_live", "collection", "c3_training", "c4", "c5",
        "validation", "sealed_final", "blind",
    )
    active_permissions_closed = (
        set(active_permissions).issubset(
            set(closed_live_keys) | {"targeted_forced_diffusion_canary", "fresh_canary_builder"}
        )
        and all(active_permissions.get(key) is False for key in closed_live_keys)
    )
    source_builder_permissions = (
        revision_permissions.get("fresh_cohort_build") is True
        and all(revision_permissions.get(key) is False for key in (
            "targeted_physical_canary", "g0_live", "g1_live", "collection", "c3_training",
            "c4", "c5", "validation", "sealed_final", "blind",
        ))
    )
    physical_permissions = dict(physical_revision.get("permissions") or {})
    physical_builder_permissions = (
        physical_permissions.get("isolated_forced_diffusion_canary_builder") is True
        and all(physical_permissions.get(key) is False for key in (
            "targeted_forced_diffusion_canary", "g0_live", "g1_live", "collection", "c3_training",
            "c4", "c5", "validation", "sealed_final", "blind",
        ))
    )
    canary_permissions = (
        active_permissions_closed
        and active_permissions.get("targeted_forced_diffusion_canary") is True
        and dict(physical_revision.get("permissions") or {}).get(
            "targeted_forced_diffusion_canary"
        ) is False
    )
    canary_completion_permissions = (
        active_permissions_closed
        and active_permissions.get("targeted_forced_diffusion_canary") is False
    )
    timeout_permissions = dict(timeout_revision.get("permissions") or {})
    preflight_permissions = dict(preflight_revision.get("permissions") or {})
    timeout_builder_permissions = (
        active_permissions_closed
        and timeout_permissions.get("fresh_canary_builder") is True
        and all(timeout_permissions.get(key) is False for key in (
            "targeted_forced_diffusion_canary", "g0_live", "g1_live", "collection", "c3_training",
            "c4", "c5", "validation", "sealed_final", "blind",
        ))
    )
    preflight_builder_permissions = (
        active_permissions_closed
        and preflight_permissions.get("fresh_canary_builder") is True
        and all(preflight_permissions.get(key) is False for key in (
            "targeted_forced_diffusion_canary", "g0_live", "g1_live", "collection", "c3_training",
            "c4", "c5", "validation", "sealed_final", "blind",
        ))
        and preflight_revision.get("seed_reuse_allowed") is False
    )
    bundle_builder_permissions = (
        active_permissions_closed
        and target_v4_bundle_stage_active
        and dict(bundle_stage.get("gate") or {}).get("live_permission_released") is False
        and all(dict(bundle_stage.get("permissions") or {}).get(key) is False for key in (
            "g0_live", "g1_live", "collection", "c3_training", "c4", "c5", "validation", "sealed_final",
        ))
    )
    discovery_default_builder_permissions = (
        active_permissions_closed
        and target_v4_discovery_stage_active
        and dict(discovery_stage.get("gate") or {}).get("live_permission_released") is False
        and all(dict(discovery_stage.get("permissions") or {}).get(key) is False for key in (
            "g0_live", "g1_live", "collection", "c3_training", "c4", "c5", "validation", "sealed_final",
        ))
    )
    check(
        "fresh_builder_only_live_permissions_closed",
        (
            canary_completion_permissions if canary_completion_stage_active else
            canary_permissions if canary_stage_active else
            preflight_builder_permissions if preflight_stage_active else
            timeout_builder_permissions if timeout_stage_active else
            discovery_default_builder_permissions if target_v4_discovery_stage_active else
            bundle_builder_permissions if target_v4_bundle_stage_active else
            active_permissions_closed and (
                physical_builder_permissions if physical_stage_active else source_builder_permissions
            )
        ),
        {
            "active_permissions": active_permissions,
            "revision_permissions": revision_permissions,
            "physical_permissions": physical_permissions,
            "canary_active": canary_stage_active,
            "canary_completion_active": canary_completion_stage_active,
            "timeout_active": timeout_stage_active,
            "preflight_active": preflight_stage_active,
            "preflight_permissions": preflight_permissions,
        },
    )

    failed = [row["id"] for row in checks if not row["passed"]]
    return {
        "schema": "md_qd_swarm_t32_active_authority_consistency_audit_v3",
        "passed": not failed,
        "error_count": len(failed),
        "failed_checks": failed,
        "check_count": len(checks),
        "checks": checks,
        "gate_status": "pass_active_authority_consistency" if not failed else "fail_active_authority_consistency",
        "active_branch": (
            "RIVERMARK_CITY_LITE_v1_target_v4_g0t1_discovery_pass_default_preflight_pending"
            if target_v4_discovery_stage_active else
            "RIVERMARK_CITY_LITE_v1_target_v4_command_only_paired_bundle_g0_discovery_authorization_pending"
            if target_v4_bundle_stage_active else
            "RIVERMARK_CITY_LITE_route_regret_isolated_forced_diffusion_canary_execution_complete_live_closed"
            if canary_completion_stage_active else
            "RIVERMARK_CITY_LITE_route_regret_isolated_forced_diffusion_canary_cpu_verified"
            if canary_stage_active else
            "RIVERMARK_CITY_LITE_route_regret_canary_timeout_quarantined_fresh_builder_only"
            if timeout_stage_active else
            "RIVERMARK_CITY_LITE_route_regret_canary_preflight_contract_failure_fresh_builder_only"
            if preflight_stage_active else
            "RIVERMARK_CITY_LITE_v1_route_regret_same_contract_physical_smoke_canary_builder_only"
            if physical_stage_active else
            "RIVERMARK_CITY_LITE_v1_route_regret_staged_family_cpu_verified_fresh_builder_only"
        ),
        "claim_boundary": (
            "One fresh City-Lite v4 G0T1 discovery is valid with a complete four-role, route-bound slate and U10--U500 curve. Only its same-seed default command-only preflight and authorization may follow; no opportunity label, family headroom, collection, training, C4, C5, validation, blind, or full-City claim is open."
            if target_v4_discovery_stage_active else
            "Fresh City-Lite v4 paired inputs are command-only, source-bound, and route/curve-contract-valid. Only one separately authorized G0T1 discovery action may follow; no paired rollout, label, collection, training, C4, C5, validation, blind, or full-City claim is open."
            if target_v4_bundle_stage_active else
            "City-Lite isolated forced-diffusion canary execution is complete and route-semantic-valid, but it is not paired headroom: no paired rollout, collection, training, C4, C5, validation, blind, or full-City claim is open."
            if canary_completion_stage_active else
            "City-Lite isolated forced-diffusion canary is CPU-verified and authorizes only one separate discovery action with a one-time authorization. The default and diffusion actions remain closed until their predecessors complete validly; no paired rollout, collection, training, C4, C5, validation, blind, or full-City claim is open."
            if canary_stage_active else
            "City-Lite canary discovery timed out without durable completion and is quarantined. Only a fresh isolated canary builder is open; no retry, continuation, default, diffusion, paired rollout, collection, training, C4, C5, validation, blind, or full-City claim is open."
            if timeout_stage_active else
            "City-Lite generic physical safety/control prerequisite plus source revision. It preserves the retired scientific losses and permits only isolated forced-diffusion canary construction and CPU validation; no semantic-canary rollout, paired rollout, collection, training, C4, C5, validation, blind, or full-City claim is open."
            if physical_stage_active else
            "City-Lite source-only revision. It preserves the retired scientific losses and permits only fresh paired-input construction; no physical canary, paired rollout, collection, training, C4, C5, validation, blind, or full-City claim is open."
        ),
    }


def _audit_city_lite(
    *, authority: dict[str, Any], plan_audit: dict[str, Any], registry: dict[str, Any], status: dict[str, Any]
) -> dict[str, Any]:
    """Audit the current City-Lite branch without reactivating historical dispatch authority."""

    if dict(status.get("active_c3_execution") or {}).get("record") in {
        "c3_staged_family_execution_source_revision_20260716",
        "c3_route_regret_same_contract_physical_smoke_20260716",
        "c3_route_regret_forced_diffusion_canary_cpu_verified_20260716",
        "c3_route_regret_forced_diffusion_canary_recovery_cpu_verified_20260716",
        "c3_route_regret_forced_diffusion_canary_recovery_discovery_pass_20260716",
        "c3_route_regret_forced_diffusion_canary_recovery_default_pass_20260716",
        "c3_route_regret_forced_diffusion_canary_lineagefix_cpu_verified_20260716",
        "c3_route_regret_forced_diffusion_canary_lineagefix_discovery_pass_20260716",
        "c3_route_regret_forced_diffusion_canary_lineagefix_default_pass_20260716",
        "c3_route_regret_forced_diffusion_canary_lineagefix_execution_complete_20260716",
        "c3_target_observation_contract_v4_cpu_verified_live_closed",
        "c3_target_observation_label_curve_v4_cpu_verified_live_closed",
        "c3_target_v4_command_only_paired_bundle_constructed",
        "c3_target_v4_g0t1_discovery_pass",
        "c3_route_regret_canary_discovery_timeout_quarantined_20260716",
        "c3_route_regret_recovery_diffusion_preflight_contract_failure_20260716",
    }:
        return _audit_route_regret_staged_family_revision(
            authority=authority, plan_audit=plan_audit, registry=registry, status=status
        )

    checks: list[dict[str, Any]] = []

    def check(check_id: str, passed: bool, evidence: Any) -> None:
        checks.append({"id": check_id, "passed": bool(passed), "evidence": evidence})

    active_rows = [dict(row) for row in authority.get("active_plans") or []]
    active_hashes_ok = len(active_rows) == 8
    for row in active_rows:
        artifact = _resolve(str(row.get("path") or ""))
        active_hashes_ok &= artifact.is_file() and str(row.get("sha256") or "") == _sha(artifact)
    check(
        "active_document_authority",
        authority.get("schema") == "md_qd_swarm_t32_active_document_authority_v2"
        and authority.get("gate_status") == "pass_active_plan_set_authorized"
        and active_hashes_ok,
        {"gate_status": authority.get("gate_status"), "active_plan_count": len(active_rows)},
    )
    check(
        "active_plan_set_audit",
        plan_audit.get("gate_status") == "pass_active_plan_set_audit"
        and str(plan_audit.get("authority_sha256") or "") == _sha(AUTHORITY),
        {"gate_status": plan_audit.get("gate_status"), "authority_sha256": plan_audit.get("authority_sha256")},
    )
    plan_texts = [path.read_text(encoding="utf-8-sig") for path in sorted(ACTIVE.glob("*.md"))]
    directive_tokens = (
        "## Publication-First Supreme Execution Directive (2026-07-15)",
        "## Mandatory Same-Contract Smoke Gate",
        "Generate the complete CLI/JobManifest from the current entrypoint parser",
        "Compare every opportunity family with the same-contract default on a predeclared paired cohort",
        "A historical version must never start by accident",
        "RIVERMARK_CITY_LITE_v1",
    )
    check(
        "all_active_plans_bind_publication_first_city_lite_stop_rule",
        len(plan_texts) == 8 and all(all(token in text for token in directive_tokens) for text in plan_texts),
        {"active_plan_count": len(plan_texts), "required_tokens": list(directive_tokens)},
    )

    city = dict(registry.get("rivermark_city_lite_v1") or {})
    runtime_admission_stage = (
        "pass_runtime_admission_gpu_bound_cpu_pass_new_physical_smoke_"
        "block_live_actions"
    )
    physical_smoke_stage = (
        "pass_runtime_admission_and_single_use_physical_smoke_"
        "fresh_paired_inputs_block_live_actions"
    )
    physical_smoke_active_status = (
        "pass_runtime_admission_and_single_use_physical_smoke_"
        "fresh_paired_inputs_required_live_actions_closed"
    )
    check(
        "registry_city_lite_branch_current",
        registry.get("schema") == "md_qd_swarm_t32_experiment_registry_v1"
        and city.get("scene_id") == city_lite.SCENE_ID
        and city.get("active_artifact_revision") == "r2"
        and city.get("status") in {runtime_admission_stage, physical_smoke_stage},
        {"scene_id": city.get("scene_id"), "revision": city.get("active_artifact_revision"), "status": city.get("status")},
    )

    artifact_rows = {
        "scene_contract": dict(city.get("scene_contract") or {}),
        "final_usd": dict(city.get("final_usd") or {}),
        "cpu_pipeline_smoke": dict(city.get("cpu_pipeline_smoke") or {}),
        "physical_builder_cpu_smoke": dict(city.get("physical_builder_cpu_smoke") or {}),
    }
    artifact_bindings_ok = True
    for row in artifact_rows.values():
        artifact = _resolve(str(row.get("path") or ""))
        artifact_bindings_ok &= (
            artifact.is_file()
            and str(row.get("sha256") or "") == _sha(artifact)
            and int(row.get("size_bytes", -1)) == artifact.stat().st_size
        )
    check("city_lite_registry_artifact_bindings", artifact_bindings_ok, artifact_rows)

    scene_contract_path = _resolve(str(artifact_rows["scene_contract"].get("path") or ""))
    scene_contract: dict[str, Any] = {}
    scene_error = ""
    try:
        scene_contract = city_lite.validate_contract(scene_contract_path)
    except (OSError, RuntimeError, ValueError) as exc:
        scene_error = f"{type(exc).__name__}: {exc}"
    stage_probe = dict(scene_contract.get("stage_probe") or {})
    check(
        "city_lite_final_location_composition",
        scene_contract.get("gate_status") == "pass_city_lite_static_construction"
        and int(stage_probe.get("unresolved_diagnostic_count", -1)) == 0
        and all(dict(scene_contract.get("checks") or {}).values()),
        {"error": scene_error, "gate_status": scene_contract.get("gate_status"), "stage_probe": stage_probe},
    )

    smoke_path = _resolve(str(artifact_rows["cpu_pipeline_smoke"].get("path") or ""))
    smoke = _read(smoke_path) if smoke_path.is_file() else {}
    smoke_checks = dict(smoke.get("checks") or {})
    lineage_smoke_checks = (
        "explicit_family_roles",
        "family_lineage_candidate_set_bound",
        "discovery_validator_accepts_explicit_family_roles",
        "forced_runner_accepts_bound_family_roles",
        "forced_runner_rejects_manifest_role_mismatch",
        "ambiguous_source_family_rejected",
    )
    completion_smoke_checks = (
        "runtime_parent_clean_exit_completion_accepted",
        "runtime_partial_completion_rejected",
        "consumed_admission_seeds_rejected",
    )
    authorization_smoke_checks = (
        "one_action_authorization_binds_dispatch_physical_smoke_and_status",
        "one_action_authorization_rejects_wrong_runner",
        "one_action_authorization_is_single_use",
    )
    check(
        "city_lite_cpu_pipeline_smoke",
        smoke.get("gate_status") == "pass_city_lite_pipeline_cpu_smoke"
        and len(smoke_checks) == 35
        and all(value is True for value in smoke_checks.values())
        and all(smoke_checks.get(key) is True for key in lineage_smoke_checks)
        and all(smoke_checks.get(key) is True for key in completion_smoke_checks)
        and all(smoke_checks.get(key) is True for key in authorization_smoke_checks)
        and smoke.get("isaac_started") is False
        and smoke.get("simulation_app_started") is False,
        {
            "gate_status": smoke.get("gate_status"),
            "check_count": len(smoke_checks),
            "lineage_checks": {key: smoke_checks.get(key) for key in lineage_smoke_checks},
            "completion_checks": {key: smoke_checks.get(key) for key in completion_smoke_checks},
            "authorization_checks": {key: smoke_checks.get(key) for key in authorization_smoke_checks},
            "failed": [key for key, value in smoke_checks.items() if value is not True],
        },
    )

    physical_builder_smoke_path = _resolve(str(artifact_rows["physical_builder_cpu_smoke"].get("path") or ""))
    physical_builder_smoke = _read(physical_builder_smoke_path) if physical_builder_smoke_path.is_file() else {}
    physical_builder_checks = dict(physical_builder_smoke.get("checks") or {})
    check(
        "city_lite_physical_builder_and_paired_control_bridge_cpu_smoke",
        physical_builder_smoke.get("gate_status") == "pass_city_lite_same_contract_physical_smoke_cpu"
        and len(physical_builder_checks) == 12
        and all(value is True for value in physical_builder_checks.values())
        and physical_builder_checks.get("paired_bundle_reuses_physical_smoke_runtime_control_source") is True
        and physical_builder_checks.get("cancellation_guard_uses_status_owner_and_rejects_followup") is True
        and dict(physical_builder_smoke.get("result") or {}).get("isaac_started") is False,
        {
            "gate_status": physical_builder_smoke.get("gate_status"),
            "check_count": len(physical_builder_checks),
            "bridge": physical_builder_checks.get("paired_bundle_reuses_physical_smoke_runtime_control_source"),
            "cancellation_owner": physical_builder_checks.get("cancellation_guard_uses_status_owner_and_rejects_followup"),
        },
    )

    sources = dict(city.get("source_bindings") or {})
    source_paths = {
        "derivation_script_sha256": ROOT / "scripts" / "derive_t32_rivermark_city_lite.py",
        "dispatch_builder_sha256": ROOT / "scripts" / "build_t32_city_lite_c3_dispatch.py",
        "dispatch_loader_sha256": ROOT / "scripts" / "t32_c3_dispatch_loader.py",
        "candidate_discovery_runner_sha256": ROOT / "scripts" / "run_t32_c3_candidate_discovery.py",
        "forced_return_runner_sha256": ROOT / "scripts" / "run_t32_c3_forced_return_label.py",
        "paired_cohort_auditor_sha256": ROOT / "scripts" / "audit_t32_city_lite_c3_paired_cohort.py",
        "cpu_smoke_runner_sha256": ROOT / "scripts" / "smoke_t32_city_lite_pipeline.py",
        "runtime_admission_builder_sha256": RUNTIME_ADMISSION_BUILDER,
        "runtime_admission_runner_sha256": RUNTIME_ADMISSION_RUNNER,
        "runtime_admission_reconciler_sha256": CITY_LITE_ADMISSION_RECONCILER,
        "paired_input_builder_sha256": CITY_LITE_PAIRED_INPUT_BUILDER,
        "physical_smoke_builder_sha256": ROOT / "scripts" / "build_t32_city_lite_same_contract_physical_smoke.py",
        "physical_smoke_cpu_runner_sha256": ROOT / "scripts" / "smoke_t32_city_lite_same_contract_physical_smoke.py",
    }
    source_hashes_ok = all(str(sources.get(key) or "") == _sha(path) for key, path in source_paths.items())
    check("city_lite_current_source_hashes", source_hashes_ok, sources)

    loader_text = source_paths["dispatch_loader_sha256"].read_text(encoding="utf-8")
    historical_loader_tokens = (
        "city_r14_v14_transfer", "city_r13_transfer", "city_collection.validate", "historical.validate"
    )
    check(
        "current_loader_is_city_lite_only",
        "schema != city_lite.SCHEMA" in loader_text
        and not any(token in loader_text for token in historical_loader_tokens),
        {"forbidden_tokens": [token for token in historical_loader_tokens if token in loader_text]},
    )

    retired_path = ROOT / "isaaclab_high_fidelity_scenes" / "hi_fi_search_rescue_rivermark_city_lite_v1" / "rivermark_city_lite_scene_contract_v1.json"
    retired_rejected = False
    try:
        city_lite.validate_contract(retired_path)
    except (OSError, RuntimeError, ValueError):
        retired_rejected = True
    check("retired_pre_move_city_lite_contract_rejected", retired_rejected, str(retired_path))

    # Admission does not authorize a paired action. The fresh bundle is built,
    # but an action-level authorization and same-contract physical smoke must
    # exist before a long Isaac process can start.
    passed_admission = dict(city.get("runtime_admission") or {})
    passed_stage_path = _resolve(str(passed_admission.get("stage_result_path") or ""))
    passed_manifest_path = _resolve(str(passed_admission.get("manifest_path") or ""))
    passed_stage: dict[str, Any] = {}
    passed_error = ""
    try:
        passed_stage = _read(passed_stage_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        passed_error = f"{type(exc).__name__}: {exc}"
    passed_bindings = dict(passed_stage.get("bindings") or {})
    passed_checks = dict(passed_stage.get("checks") or {})
    expected_admission_checks = {
        "scene_load", "zero_unresolved_references", "collision", "lidar_visibility",
        "target_legality", "route_execution", "safety", "runtime_stability", "single_isaac_process",
    }
    exact_passed_admission = (
        not passed_error
        and passed_stage_path.is_file()
        and passed_manifest_path.is_file()
        and str(passed_admission.get("stage_result_sha256") or "") == _sha(passed_stage_path)
        and str(passed_admission.get("manifest_sha256") or "") == _sha(passed_manifest_path)
        and passed_stage.get("schema") == "md_qd_swarm_t32_city_lite_runtime_admission_v1"
        and passed_stage.get("scene_id") == city_lite.SCENE_ID
        and passed_stage.get("gate_status") == "pass_city_lite_runtime_admission"
        and dict(passed_stage.get("gate") or {}) == {"status": "pass", "next_stage_released": True}
        and set(passed_checks) == expected_admission_checks
        and all(value is True for value in passed_checks.values())
        and passed_stage.get("hidden_leakage") is False
        and dict(passed_stage.get("resource_usage") or {}) == {
            "isaac_processes": 1, "workers": 1, "parallelism": 1, "retry": 0,
        }
        and dict(passed_bindings.get("manifest") or {}) == _binding(passed_manifest_path)
        and passed_stage.get("cancellation_status") == "not_cancelled"
        and dict(passed_stage.get("runtime_completion_evidence") or {}).get("completed") is True
    )
    check(
        "city_lite_runtime_admission_completed_and_consumed",
        exact_passed_admission,
        {"error": passed_error, "stage_result": str(passed_stage_path), "manifest": str(passed_manifest_path)},
    )
    active = dict(status.get("active_c3_execution") or {})
    permission = dict(status.get("current_permission") or {})
    expected_permissions = {
        "city_lite_runtime_admission_preflight_allowed": False,
        "city_lite_runtime_rollout_allowed": False,
        "city_lite_paired_input_construction_allowed": False,
        "city_lite_same_contract_physical_smoke_allowed": False,
        "city_lite_paired_g0t1_allowed": False,
        "c3_collection_allowed": False,
        "formal_training_allowed": False,
        "c4_allowed": False,
        "c5_allowed": False,
        "validation64_allowed": False,
        "blind128_allowed": False,
    }
    paired_bundle = dict(active.get("paired_input_bundle") or {})
    paired_bundle_path = _resolve(str(paired_bundle.get("path") or ""))
    expected_paired_seeds = [639983569, 689051400, 724921301]
    paired_bundle_ok = (
        paired_bundle_path.is_file()
        and str(paired_bundle.get("sha256") or "") == _sha(paired_bundle_path)
        and list(paired_bundle.get("paired_gate_seeds") or []) == expected_paired_seeds
        and str(paired_bundle.get("status") or "") == "retired_unexecuted_parser_abi_changed_seeds_never_reuse"
    )
    check(
        "fresh_paired_input_bundle_bound_and_live_closed",
        paired_bundle_ok,
        {"path": str(paired_bundle_path), "paired_gate_seeds": paired_bundle.get("paired_gate_seeds")},
    )
    smoke_gate = dict(active.get("mandatory_same_contract_smoke") or {})
    physical_smoke = dict(smoke_gate.get("physical_smoke") or {})
    physical_smoke_status = str(physical_smoke.get("status") or "")
    physical_smoke_quarantine = dict(active.get("same_contract_physical_smoke_quarantine") or {})
    physical_stage_path = _resolve(str(physical_smoke.get("stage_result_path") or ""))
    physical_stage = _read(physical_stage_path) if physical_stage_path.is_file() else {}
    physical_pass_bound = (
        physical_stage_path.is_file()
        and physical_smoke.get("stage_result_sha256") == _sha(physical_stage_path)
        and physical_stage.get("gate_status") == "pass_city_lite_same_contract_physical_smoke"
        and physical_stage.get("one_long_process_authorized") is True
        and physical_stage.get("hidden_leakage") is False
        and len(dict(physical_stage.get("checks") or {})) == 9
        and all(value is True for value in dict(physical_stage.get("checks") or {}).values())
        and int(dict(physical_stage.get("resource_usage") or {}).get("retry", -1)) == 0
    )
    physical_smoke_gate_ok = (
        dict(smoke_gate.get("cpu_smoke") or {}).get("started_isaac") is False
        and physical_smoke.get("required_before_each_long_isaac_or_kit_process") is True
        and physical_smoke_status in {
            "cpu_validated_not_generated_no_long_process_authorized",
            "cpu_validated_previous_physical_smoke_quarantined_checker_owner_false_negative_no_long_process_authorized",
            "pass_single_use_authorizes_one_c3_process_after_paired_input_and_action_authorization",
        }
        and len(list(physical_smoke.get("required_checks") or [])) == 9
        and (
            physical_smoke_status == "cpu_validated_not_generated_no_long_process_authorized"
            or (
                physical_smoke_status
                == "pass_single_use_authorizes_one_c3_process_after_paired_input_and_action_authorization"
                and physical_pass_bound
            )
            or (
                physical_smoke_quarantine.get("seed") == 866498260
                and physical_smoke_quarantine.get("failure_class")
                == "checker_ownership_false_negative_not_runtime_or_safety_failure"
                and physical_smoke_quarantine.get("status")
                == "completed_clean_exit_checker_false_negative_quarantined_never_retry"
                and len(str(physical_smoke_quarantine.get("result_sha256") or "")) == 64
            )
        )
    )
    check(
        "same_contract_physical_smoke_required_and_not_misrepresented_as_complete",
        physical_smoke_gate_ok,
        {
            "physical_smoke": physical_smoke,
            "physical_smoke_quarantine": physical_smoke_quarantine,
            "physical_pass_bound": physical_pass_bound,
        },
    )
    one_action_authorization = dict(active.get("one_action_authorization") or {})
    check(
        "one_action_authorization_cpu_gate_current",
        one_action_authorization == {
            "gate_status": "pass_cpu_only",
            "checks": [
                "dispatch_physical_smoke_and_status_bound",
                "wrong_runner_rejected",
                "consumption_prevents_reuse",
            ],
            "status": "current_runners_require_authorization_and_no_authorization_exists",
        },
        one_action_authorization,
    )
    expected_invalidation = {
        "requires_new_physical_smoke": [
            "runner_or_parser", "scene", "target_or_geometry", "controller",
            "route_or_safety", "resources_retry_or_cancellation_boundary",
        ],
        "does_not_retire_smoke_or_cohort": [
            "documentation", "registry", "audit", "other_non_runtime_metadata",
        ],
        "paired_runtime_control_policy": "reference_physical_smoke_source_directly_never_copy",
    }
    check(
        "status_runtime_contract_invalidation_is_behavioral_not_documentary",
        dict(active.get("runtime_contract_invalidation") or {}) == expected_invalidation,
        active.get("runtime_contract_invalidation"),
    )
    check(
        "status_paired_inputs_built_action_authorization_and_physical_smoke_required",
        active.get("status") == physical_smoke_active_status and permission == expected_permissions,
        {"active_status": active.get("status"), "permissions": permission},
    )
    registry_permissions = dict(city.get("permissions") or {})
    expected_registry_permissions = {
        "runtime_admission": False,
        "paired_input_construction": False,
        "same_contract_physical_smoke": False,
        "paired_g0t1": False,
        "multi_seed_collection": False,
        "c3_training": False,
        "c4": False,
        "c5": False,
        "validation64": False,
        "blind128": False,
    }
    check(
        "registry_paired_inputs_built_downstream_permissions_closed",
        registry_permissions == expected_registry_permissions,
        registry_permissions,
    )
    failed = [row["id"] for row in checks if not row["passed"]]
    return {
        "schema": "md_qd_swarm_t32_active_authority_consistency_audit_v2",
        "passed": not failed,
        "error_count": len(failed),
        "failed_checks": failed,
        "check_count": len(checks),
        "checks": checks,
        "gate_status": "pass_active_authority_consistency" if not failed else "fail_active_authority_consistency",
        "active_branch": "RIVERMARK_CITY_LITE_v1_cpu_bridge_passed_new_physical_smoke_required",
        "claim_boundary": "City-Lite runtime admission is complete and consumed. CPU guards validate the paired-control bridge, but no physical smoke or current paired bundle exists. Paired actions, C3, RL, QD, validation, and blind remain closed.",
    }

    admission = dict(city.get("runtime_admission_preflight") or {})
    manifest_path = _resolve(str(admission.get("manifest_path") or ""))
    stage_path = _resolve(str(admission.get("stage_result_path") or ""))
    manifest: dict[str, Any] = {}
    preflight_stage: dict[str, Any] = {}
    admission_error = ""
    try:
        manifest = _read(manifest_path)
        preflight_stage = _read(stage_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        admission_error = f"{type(exc).__name__}: {exc}"
    manifest_runtime = dict(manifest.get("runtime") or {})
    manifest_permissions = dict(manifest.get("permissions") or {})
    public_manifest = dict(manifest.get("public_manifest") or {})
    hidden_manifest = dict(manifest.get("hidden_manifest_evaluator_only") or {})
    public_path = _resolve(str(public_manifest.get("path") or ""))
    hidden_path = _resolve(str(hidden_manifest.get("path") or ""))
    public_payload: dict[str, Any] = {}
    hidden_payload: dict[str, Any] = {}
    try:
        public_payload = _read(public_path)
        hidden_payload = _read(hidden_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        admission_error = admission_error or f"{type(exc).__name__}: {exc}"
    preflight_permissions = dict(preflight_stage.get("permissions") or {})
    preflight_gate = dict(preflight_stage.get("gate") or {})
    preflight_result = dict(preflight_stage.get("result") or {})
    stage_bindings = dict(preflight_stage.get("bindings") or {})
    bound_manifest = dict(stage_bindings.get("manifest") or {})
    expected_runtime_command = list(manifest_runtime.get("command") or [])
    expected_runtime_output = Path(str(manifest_runtime.get("output_dir") or ""))
    preflight_path = _resolve(str(dict(manifest.get("preflight") or {}).get("path") or ""))
    preflight_payload: dict[str, Any] = {}
    try:
        preflight_payload = _read(preflight_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        admission_error = admission_error or f"{type(exc).__name__}: {exc}"
    population = dict(preflight_payload.get("population_contract") or {})
    resources = dict(preflight_payload.get("resource_contract") or {})
    target_legality = dict(preflight_payload.get("target_legality") or {})
    mission_geometry = dict(preflight_payload.get("mission_geometry") or {})
    exact_admission_preflight = (
        not admission_error
        and manifest_path.is_file()
        and stage_path.is_file()
        and str(admission.get("manifest_sha256") or "") == _sha(manifest_path)
        and str(admission.get("stage_result_sha256") or "") == _sha(stage_path)
        and manifest.get("schema") == "md_qd_swarm_t32_city_lite_runtime_admission_manifest_v1"
        and manifest.get("status") == "city_lite_runtime_admission_constructed_command_only"
        and manifest.get("scene_id") == city_lite.SCENE_ID
        and manifest.get("runtime_mode") == "fixed_public_default_without_historical_actor"
        and manifest_permissions == {
            "execute_exactly_one_default": True,
            "opportunity": False,
            "collection": False,
            "c3_training": False,
            "c4": False,
            "c5": False,
        }
        and manifest_runtime.get("retry") == 0
        and manifest_runtime.get("parallelism") == 1
        and manifest_runtime.get("worker_count") == 1
        and manifest_runtime.get("scenario_cell_id") == "G0T1"
        and population == {"uav_count": 8, "target_count": 32, "u500": 500}
        and resources == {
            "isaac_processes": 1,
            "workers": 1,
            "parallelism": 1,
            "retry": 0,
            "cancellation_boundary": "terminate_current_default_only; do_not_start_any_opportunity_or_followup",
        }
        and mission_geometry.get("flight_envelope_m") == [9.0, 15.0]
        and public_payload.get("agent_count") == 8
        and public_payload.get("target_count") == 32
        and public_payload.get("flight_envelope_m") == [9.0, 15.0]
        and public_payload.get("flight_command_envelope_m") == [9.25, 14.25]
        and public_payload.get("target_coordinates_available_to_policy") is False
        and hidden_payload.get("policy_loadable") is False
        and target_legality == {
            "target_count_is_32": True,
            "opaque_target_ids_unique": True,
            "public_manifest_has_no_coordinates": True,
            "hidden_manifest_policy_loadable": False,
            "all_targets_in_flight_envelope": True,
            "all_targets_in_scoring_volume": True,
        }
        and len(expected_runtime_command) > 0
        and str(manifest_runtime.get("output_dir") or "")
        and not expected_runtime_output.exists()
        and preflight_stage.get("schema") == "md_qd_swarm_t32_city_lite_runtime_admission_preflight_stage_v1"
        and preflight_result.get("status") == "pass"
        and preflight_result.get("isaac_started") is False
        and preflight_gate == {
            "status": "pass",
            "next_stage_released": True,
            "next_stage": "execute_exactly_one_fresh_city_lite_g0t1_default_u500",
        }
        and bound_manifest == _binding(manifest_path)
        and preflight_permissions == {
            "runtime_default_u500": True,
            "paired_opportunity": False,
            "collection": False,
            "c3_training": False,
            "c4": False,
            "c5": False,
            "validation": False,
            "sealed_final": False,
        }
    )
    check(
        "city_lite_exact_runtime_admission_preflight",
        exact_admission_preflight,
        {
            "error": admission_error,
            "manifest": str(manifest_path),
            "stage_result": str(stage_path),
            "runtime_output_must_be_absent": str(expected_runtime_output),
            "runtime_output_exists": expected_runtime_output.exists() if str(expected_runtime_output) else None,
        },
    )

    active = dict(status.get("active_c3_execution") or {})
    permission = dict(status.get("current_permission") or {})
    closed_permission_keys = (
        "c3_collection_allowed", "c3_collection_scale_review_allowed", "c3_target_generation_allowed",
        "city_lite_paired_g0t1_allowed", "formal_training_allowed",
        "c4_allowed", "c5_allowed", "validation64_allowed", "blind128_allowed",
    )
    check(
        "status_city_lite_current_and_exact_default_live_open",
        active.get("status") == runtime_admission_stage
        and permission.get("city_lite_runtime_admission_preflight_allowed") is True
        and permission.get("city_lite_runtime_rollout_allowed") is True
        and dict(active.get("runtime_admission_preflight") or {}).get("manifest") == _binding(manifest_path)
        and dict(active.get("runtime_admission_preflight") or {}).get("stage_result") == _binding(stage_path)
        and all(permission.get(key) is False for key in closed_permission_keys),
        {"active_status": active.get("status"), "permissions": {key: permission.get(key) for key in closed_permission_keys}},
    )
    registry_permissions = dict(city.get("permissions") or {})
    check(
        "registry_exact_default_runtime_and_downstream_permissions_closed",
        registry_permissions == {
            "runtime_admission": True,
            "paired_g0t1": False,
            "multi_seed_collection": False,
            "c3_training": False,
            "c4": False,
            "c5": False,
            "validation64": False,
            "blind128": False,
        },
        registry_permissions,
    )

    failed = [row["id"] for row in checks if not row["passed"]]
    return {
        "schema": "md_qd_swarm_t32_active_authority_consistency_audit_v2",
        "passed": not failed,
        "error_count": len(failed),
        "failed_checks": failed,
        "check_count": len(checks),
        "checks": checks,
        "gate_status": "pass_active_authority_consistency" if not failed else "fail_active_authority_consistency",
        "active_branch": "RIVERMARK_CITY_LITE_v1_r2_exact_default_runtime_admission_open",
        "claim_boundary": "Current City-Lite authority permits only the hash-bound default runtime-admission command; it is not opportunity, C3, RL, QD, validation, or blind evidence.",
    }


def audit() -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def check(check_id: str, passed: bool, evidence: Any) -> None:
        checks.append({"id": check_id, "passed": bool(passed), "evidence": evidence})

    authority = _read(AUTHORITY)
    plan_audit = _read(PLAN_AUDIT)
    registry = _read(REGISTRY)
    status = _read(STATUS)
    if isinstance(registry.get("rivermark_city_lite_v1"), dict):
        return _audit_city_lite(
            authority=authority,
            plan_audit=plan_audit,
            registry=registry,
            status=status,
        )
    # Needed by the first-block completion state before later status checks.
    status_sources = dict(status.get("sources") or {})
    contract = _read(CONTRACT)

    active_rows = [dict(row) for row in authority.get("active_plans") or []]
    check(
        "authority_gate",
        authority.get("schema") == "md_qd_swarm_t32_active_document_authority_v2"
        and authority.get("gate_status") == "pass_active_plan_set_authorized",
        {"schema": authority.get("schema"), "gate_status": authority.get("gate_status")},
    )
    check("active_plan_count", len(active_rows) == 8, len(active_rows))
    active_hashes_ok = True
    for row in active_rows:
        path = _resolve(str(row.get("path") or ""))
        active_hashes_ok &= path.is_file() and str(row.get("sha256") or "") == _sha(path)
    check("active_plan_hashes", active_hashes_ok, [row.get("path") for row in active_rows])
    active_plan_text = {
        path.name: path.read_text(encoding="utf-8-sig")
        for path in sorted(ACTIVE.glob("*.md"))
    }
    check(
        "active_plans_publication_first_directive",
        len(active_plan_text) == 8
        and all(
            all(token in text for token in (
                "## Publication-First Supreme Execution Directive (2026-07-15)",
                "Generate the complete CLI/JobManifest from the current entrypoint parser",
                "Compare every opportunity family with the same-contract default on a predeclared paired cohort",
                "A historical version must never start by accident",
            ))
            for text in active_plan_text.values()
        ),
        sorted(active_plan_text),
    )
    c3_plan = active_plan_text["03_C3_RETURN_SUPERVISED_SELECTOR.md"]
    check(
        "active_c3_plan_city_lite_transition_semantics",
        all(token in c3_plan for token in (
            "## Historical R14/V14 City/U500 Integrity Status",
            "`RIVERMARK_CITY_LITE_v1`",
            "complete official asset package is not an active blocker",
            "## City-Lite Gate Before Any New Rollout",
            "C1b is not the runtime action source",
            "No current Isaac rollout is authorized",
        ))
        and "## Active City r7" not in c3_plan
        and "The current active execution is the versioned R13" not in c3_plan,
        {"c3": str(ACTIVE / "03_C3_RETURN_SUPERVISED_SELECTOR.md")},
    )
    c4_plan = (ACTIVE / "04_C4_TRUE_ACTOR_CRITIC_RL.md").read_text(encoding="utf-8-sig")
    c5_plan = (ACTIVE / "05_C5_DESCRIPTOR_CAUSALITY_AND_ONLINE_QD.md").read_text(encoding="utf-8-sig")
    check(
        "active_c4_c5_city_lite_source_generated_split_contract",
        all(token in c4_plan for token in (
            "`RIVERMARK_CITY_LITE_v1`",
            "generated by the new City-Lite JobManifest from",
            "map_disjoint=false",
        ))
        and all(token in c5_plan for token in (
            "`RIVERMARK_CITY_LITE_v1`",
            "generated by the new source-bound JobManifest",
            "within_city_lite_only=true",
            "map_disjoint=false",
        ))
        and all(token not in c4_plan for token in ("2026079701`--`2026079716", "2026079717`--`2026079720"))
        and all(token not in c5_plan for token in ("2026079701`--`2026079716", "2026079717`--`2026079720"))
        and "pilot on L0-L3" not in c4_plan
        and "L4-L5 selection" not in c4_plan,
        {"c4": str(ACTIVE / "04_C4_TRUE_ACTOR_CRITIC_RL.md"), "c5": str(ACTIVE / "05_C5_DESCRIPTOR_CAUSALITY_AND_ONLINE_QD.md")},
    )

    inactive_rows = [dict(row) for row in authority.get("inactive_documents") or []]
    inactive_ok = len(inactive_rows) == int(authority.get("inactive_document_count", -1)) == 22
    for row in inactive_rows:
        source = _resolve(str(row.get("inactive_path") or ""))
        archive = _resolve(str(row.get("archive_path") or ""))
        marker = str(row.get("inactive_marker") or "")
        inactive_ok &= (
            row.get("status") == "inactive_historical_only"
            and source.is_file()
            and archive.is_file()
            and source.read_text(encoding="utf-8").startswith(marker)
            and _sha(source) == str(row.get("inactive_sha256") or "")
            and _sha(archive) == str(row.get("archive_sha256") or "")
        )
    check("inactive_documents_hash_bound", inactive_ok, len(inactive_rows))

    check(
        "active_plan_set_audit",
        plan_audit.get("gate_status") == "pass_active_plan_set_audit"
        and not list(plan_audit.get("failed_checks") or []),
        {"check_count": plan_audit.get("check_count"), "failed": plan_audit.get("failed_checks")},
    )

    contract_hash = _sha(CONTRACT)
    contract_authority = dict(contract.get("authority") or {})
    check(
        "machine_contract_uses_active_plan_authority",
        _resolve(str(contract_authority.get("active_document_authority") or "")).resolve()
        == AUTHORITY.resolve()
        and _resolve(str(contract_authority.get("active_plan_index") or "")).resolve()
        == (ACTIVE / "00_INDEX_AND_AUTHORITY.md").resolve()
        and "inactive provenance" in str(contract_authority.get("rule") or ""),
        contract_authority,
    )

    registry_authority = dict(registry.get("authority") or {})
    registry_doc = dict(registry_authority.get("active_document_authority") or {})
    registry_plan = dict(registry_authority.get("active_execution_authority") or {})
    check(
        "registry_active_authority_bindings",
        registry_doc.get("sha256") == _sha(AUTHORITY)
        and registry_plan.get("sha256") == _sha(ACTIVE / "00_INDEX_AND_AUTHORITY.md")
        and dict(registry_authority.get("machine_contract") or {}).get("sha256") == contract_hash,
        {"document": registry_doc, "plan": registry_plan},
    )
    c3 = dict(registry.get("c3_development") or {})
    permission = dict(registry.get("current_permission") or {})
    r14_preliminary_active = (
        dict(registry.get("active_c3_execution") or {}).get("id")
        in {"city_u500_r14_v14_first_block_authorized", "city_u500_r14_v14_forced_actions_resume_authorized", "city_u500_r14_v14_asset_resolution_blocked"}
        and dict(status.get("active_c3_execution") or {}).get("id")
        in {"city_u500_r14_v14_first_block_authorized", "city_u500_r14_v14_forced_actions_resume_authorized", "city_u500_r14_v14_asset_resolution_blocked"}
    )
    frozen_code = dict(registry.get("frozen_code") or {})
    active_train_side_code = dict(registry.get("active_train_side_code") or {})
    c3_source_binding = dict(registry.get("c3_source_binding") or {})
    declared_current_code = dict(c3_source_binding.get("current_code") or {})
    current_c3_code_evidence: dict[str, Any] = {}
    current_c3_code_ok = True
    for code_name, expected_path in C3_CURRENT_CODE.items():
        expected_path = expected_path.resolve()
        actual_hash = _sha(expected_path) if expected_path.is_file() else None
        rows = {
            "frozen_code": dict(frozen_code.get(code_name) or {}),
            "active_train_side_code": dict(active_train_side_code.get(code_name) or {}),
            "c3_source_binding": dict(declared_current_code.get(code_name) or {}),
        }
        row_ok = expected_path.is_file()
        for row in rows.values():
            row_path = _resolve(str(row.get("path") or "")).resolve()
            row_ok = row_ok and row_path == expected_path and str(row.get("sha256") or "") == str(actual_hash)
        current_c3_code_ok = current_c3_code_ok and row_ok
        current_c3_code_evidence[code_name] = {
            "path": str(expected_path),
            "actual_sha256": actual_hash,
            "registered": rows,
            "passed": row_ok,
        }
    historical_binding = dict(c3_source_binding.get("historical_pilot_binding") or {})
    historical_dispatch = dict(historical_binding.get("canonical_dispatch_manifest") or {})
    historical_smoke = dict(historical_binding.get("canonical_executor_smoke") or {})
    historical_pilot_audit = dict(historical_binding.get("canonical_paired_pilot_audit") or {})
    historical_dispatch_path = _resolve(str(historical_dispatch.get("path") or ""))
    historical_smoke_path = _resolve(str(historical_smoke.get("path") or ""))
    historical_pilot_audit_path = _resolve(str(historical_pilot_audit.get("path") or ""))
    historical_smoke_payload = _read(historical_smoke_path) if historical_smoke_path.is_file() else {}
    historical_pilot_payload = _read(historical_pilot_audit_path) if historical_pilot_audit_path.is_file() else {}
    historical_hashes = dict(historical_smoke_payload.get("source_hashes") or {})
    historical_entrypoint = dict(historical_pilot_payload.get("entrypoint") or {})
    historical_runner_hashes = dict(historical_binding.get("historical_runner_hashes") or {})
    historical_c3_binding_ok = (
        historical_dispatch_path.is_file()
        and str(historical_dispatch.get("sha256") or "") == _sha(historical_dispatch_path)
        and historical_smoke_path.is_file()
        and str(historical_smoke.get("sha256") or "") == _sha(historical_smoke_path)
        and historical_pilot_audit_path.is_file()
        and str(historical_pilot_audit.get("sha256") or "") == _sha(historical_pilot_audit_path)
        and historical_hashes.get("candidate_discovery_runner")
        == historical_runner_hashes.get("c3_candidate_discovery_runner")
        and historical_hashes.get("forced_return_runner")
        == historical_runner_hashes.get("c3_forced_return_runner")
        and historical_hashes.get("dispatch_builder")
        == historical_runner_hashes.get("c3_collection_dispatch_builder")
        and _resolve(str(historical_entrypoint.get("path") or "")).resolve()
        == C3_CURRENT_CODE["c3_bounded_paired_pilot_auditor"].resolve()
        and str(historical_entrypoint.get("sha256") or "")
        == historical_runner_hashes.get("c3_bounded_paired_pilot_auditor")
        and str(c3_source_binding.get("historical_current_boundary") or "")
        == "historical_pilot_bindings_are_execution_facts_not_retroactive_current_code_claims"
    )
    check(
        "registry_c3_current_runner_hashes",
        current_c3_code_ok,
        current_c3_code_evidence,
    )
    u500_record = dict(registry.get("city_only_c3_u500_collection_r11") or {})
    u500_contract = U500_CONTRACT_ROOT / "c3_city_only_collection_contract.json"
    u500_review = U500_CONTRACT_ROOT / "c3_city_only_collection_scale_review.json"
    u500_dispatch = U500_DISPATCH_ROOT / "c3_city_only_collection_dispatch_manifest.json"
    u500_smoke = U500_AUDIT_ROOT / "c3_u500_return_contract_smoke.json"
    u500_source_audit = U500_AUDIT_ROOT / "c3_u500_source_binding_audit.json"
    u500_source_payload = _read(u500_source_audit) if u500_source_audit.is_file() else {}
    status_sources = dict(status.get("sources") or {})
    u500_status_sources_ok = (
        dict(status_sources.get("city_only_c3_u500_collection_contract") or {}) == _binding(u500_contract)
        and dict(status_sources.get("city_only_c3_u500_collection_scale_review") or {}) == _binding(u500_review)
        and dict(status_sources.get("city_only_c3_u500_collection_dispatch") or {}) == _binding(u500_dispatch)
        and dict(status_sources.get("city_only_c3_u500_return_contract_smoke") or {}) == _binding(u500_smoke)
        and dict(status_sources.get("city_only_c3_u500_source_binding_audit") or {}) == _binding(u500_source_audit)
    )
    u500_registry_status_ok = (
        u500_record.get("status") == "u500_dispatch_constructed_single_block_preflight_pending"
        and dict(u500_record.get("collection_contract") or {}) == _binding(u500_contract)
        and dict(u500_record.get("scale_review") or {}) == _binding(u500_review)
        and dict(u500_record.get("dispatch") or {}) == _binding(u500_dispatch)
        and dict(u500_record.get("u500_return_contract_smoke") or {}) == _binding(u500_smoke)
        and dict(u500_record.get("source_binding") or {}) == _binding(u500_source_audit)
        and u500_source_payload.get("gate_status") == "pass_city_only_c3_u500_source_binding"
        and all(value is False for value in dict(u500_record.get("permissions") or {}).values())
        and (
            permission.get("c3_u500_collection_block_preflight_allowed") is True
            or permission.get("c3_r13_forced_only_continuation_allowed") is True
            or (
                permission.get("c3_candidate_contract_revision_cpu_only_allowed") is True
                and dict(status.get("stage_status") or {}).get("return_supervised_training", {}).get("status") == R13_STAGE
            )
        )
        and permission.get("c3_collection_allowed") is False
        and permission.get("formal_training_allowed") is False
        and permission.get("c4_allowed") is False
        and permission.get("c5_allowed") is False
        and permission.get("validation64_allowed") is False
        and permission.get("blind128_allowed") is False
        and dict(status.get("stage_status") or {}).get("return_supervised_training", {}).get("status")
        in {U500_PREFLIGHT_STAGE, R13_STAGE}
        and u500_status_sources_ok
    )
    check(
        "city_only_c3_u500_current_contract_and_authority_bound",
        u500_registry_status_ok or r14_preliminary_active,
        {
            "registry": u500_record,
            "source_binding_gate": u500_source_payload.get("gate_status"),
            "status_sources_match": u500_status_sources_ok,
        },
    )

    # r11 remains immutable provenance.  R13 is the only active City/U500
    # execution authority, so audit it independently rather than overwriting
    # r11 paths or treating a completed discovery as permission to rerun it.
    r13_record = dict(registry.get("city_only_c3_u500_r13_forced_only_continuation") or {})
    r13_active = dict(registry.get("active_c3_execution") or {})
    r13_dispatch = R13_DISPATCH_ROOT / "c3_city_u500_r13_transfer_dispatch_manifest.json"
    r13_dispatch_authority = R13_DISPATCH_ROOT / "c3_city_u500_r13_transfer_authority.json"
    r13_dispatch_receipt = R13_DISPATCH_ROOT / "r13_transfer_dispatch_build_receipt.json"
    r13_source_audit = R13_ROOT / "r13_v7_forced_only_continuation_source_binding_audit.json"
    r13_wave_authorization = R13_ROOT / "r13_v7_forced_only_continuation_wave_authorization.json"
    r13_wave_completion = R13_ROOT / "r13_v8_forced_only_continuation_wave" / "r13_forced_only_continuation_completion.json"
    r13_dataset_health = R13_ROOT / "r13_v10_postwave_dataset_health" / "city_only_c3_dataset_manifest.json"
    r13_transfer_gate = R13_ROOT / "r13_v11_transfer_gate_audit.json"
    r13_postwave_reconciliation = R13_ROOT / "r13_v12_postwave_authority_reconciliation.json"
    r13_v14_candidate_contract = R13_ROOT / "v14_candidate_contract_cpu_audit.json"
    r13_ledger = R13_DISPATCH_ROOT / "C3_RUN_LEDGER.md"
    r13_source_payload = _read(r13_source_audit) if r13_source_audit.is_file() else {}
    r13_authorization_payload = _read(r13_wave_authorization) if r13_wave_authorization.is_file() else {}
    r13_completion_payload = _read(r13_wave_completion) if r13_wave_completion.is_file() else {}
    r13_dataset_payload = _read(r13_dataset_health) if r13_dataset_health.is_file() else {}
    r13_gate_payload = _read(r13_transfer_gate) if r13_transfer_gate.is_file() else {}
    r13_v14_payload = _read(r13_v14_candidate_contract) if r13_v14_candidate_contract.is_file() else {}
    r13_blocks = [dict(row) for row in r13_authorization_payload.get("blocks") or [] if isinstance(row, dict)]
    r13_permissions = dict(r13_authorization_payload.get("permissions") or {})
    r13_completion_workers = [dict(row) for row in r13_completion_payload.get("workers") or [] if isinstance(row, dict)]
    r13_completion_exit_zero = (
        len(r13_completion_workers) == 4
        and {str(row.get("job_id") or "") for row in r13_completion_workers} == R13_EXPECTED_JOBS
        and all(row.get("returncode") is not None and int(row["returncode"]) == 0 for row in r13_completion_workers)
    )
    r13_status_sources_ok = (
        dict(status_sources.get("city_u500_r13_transfer_dispatch") or {}) == _binding(r13_dispatch)
        and dict(status_sources.get("city_u500_r13_transfer_dispatch_authority") or {}) == _binding(r13_dispatch_authority)
        and dict(status_sources.get("city_u500_r13_forced_only_source_binding_audit") or {}) == _binding(r13_source_audit)
        and dict(status_sources.get("city_u500_r13_forced_only_wave_authorization") or {}) == _binding(r13_wave_authorization)
        and dict(status_sources.get("city_u500_r13_forced_only_wave_completion") or {}) == _binding(r13_wave_completion)
        and dict(status_sources.get("city_u500_r13_run_ledger") or {}) == _binding(r13_ledger)
        and dict(status_sources.get("city_u500_r13_dataset_health") or {}) == _binding(r13_dataset_health)
        and dict(status_sources.get("city_u500_r13_transfer_gate") or {}) == _binding(r13_transfer_gate)
    )
    r13_record_ok = (
        r13_record.get("schema") == "md_qd_swarm_t32_city_u500_r13_postwave_authority_v1"
        and r13_record.get("status") == "completed_exact_four_block_forced_only_continuation_headroom_insufficient"
        and r13_record.get("within_city_only") is True
        and r13_record.get("map_disjoint") is False
        and r13_record.get("gradient_or_development_data") is False
        and dict(r13_record.get("dispatch") or {}) == _binding(r13_dispatch)
        and dict(r13_record.get("dispatch_authority") or {}) == _binding(r13_dispatch_authority)
        and dict(r13_record.get("dispatch_receipt") or {}) == _binding(r13_dispatch_receipt)
        and dict(r13_record.get("source_binding_audit") or {}) == _binding(r13_source_audit)
        and dict(r13_record.get("wave_authorization") or {}) == _binding(r13_wave_authorization)
        and dict(r13_record.get("wave_completion") or {}) == _binding(r13_wave_completion)
        and dict(r13_record.get("run_ledger") or {}) == _binding(r13_ledger)
        and dict(r13_record.get("dataset_health") or {}) == _binding(r13_dataset_health)
        and dict(r13_record.get("transfer_gate") or {}) == _binding(r13_transfer_gate)
        and dict(r13_record.get("v14_candidate_contract_cpu_audit") or {}) == _binding(r13_v14_candidate_contract)
        and r13_source_payload.get("schema") == "md_qd_swarm_t32_city_u500_r13_forced_only_continuation_source_binding_audit_v1"
        and r13_source_payload.get("gate_status") == "pass_city_u500_r13_forced_only_continuation_source_binding"
        and r13_source_payload.get("isaac_started") is False
        and r13_source_payload.get("long_rollout_started") is False
        and r13_authorization_payload.get("schema") == "md_qd_swarm_t32_city_u500_r13_forced_only_continuation_authorization_v1"
        and dict(r13_authorization_payload.get("source_binding_audit") or {}) == _binding(r13_source_audit)
        and {str(row.get("job_id") or "") for row in r13_blocks} == R13_EXPECTED_JOBS
        and len(r13_blocks) == 4
        and r13_permissions.get("this_exact_forced_only_wave") is True
        and all(r13_permissions.get(key) is False for key in ("discovery_rerun", "replacement_seed", "formal_collection", "c3_training", "c4", "c5", "validation64", "blind128"))
        and dict(r13_record.get("execution") or {}) == dict(r13_authorization_payload.get("execution") or {})
        and r13_completion_exit_zero
        and r13_completion_payload.get("all_workers_passed") is False
        and dict(r13_record.get("wave_completion_metadata") or {}).get("legacy_zero_exit_metadata_bug") is True
        and r13_dataset_payload.get("status") == "complete_city_only_c3_transfer_dataset_not_training_eligible"
        and r13_dataset_payload.get("training_input_permission") is False
        and r13_gate_payload.get("integrity_gate") == "pass_r13_transfer_execution_and_label_integrity"
        and r13_gate_payload.get("headroom_gate") == "fail_r13_c2_to_city_u500_insufficient_stable_opportunity_headroom"
        and r13_gate_payload.get("formal_collection_permission") is False
        and r13_gate_payload.get("training_input_permission") is False
        and r13_v14_payload.get("gate_status") == "pass_city_u500_v14_candidate_contract_cpu_only"
        and dict(r13_v14_payload.get("checks") or {}).get("isaac_started") is False
        and dict(r13_v14_payload.get("checks") or {}).get("runtime_permission") is False
        and all(dict(r13_record.get("permissions") or {}).get(key) is False for key in ("isaac_rollout", "discovery_rerun", "replacement_seed", "formal_collection", "c3_training", "c4", "c5", "validation64", "blind128"))
        and dict(r13_record.get("permissions") or {}).get("cpu_only_candidate_contract_revision") is True
        and r13_status_sources_ok
    )
    r13_historical_record_bound = (
        r13_record_ok
        and permission.get("c3_r13_forced_only_continuation_allowed") is False
        and permission.get("c3_collection_allowed") is False
        and permission.get("formal_training_allowed") is False
        and permission.get("c4_allowed") is False
        and permission.get("c5_allowed") is False
        and permission.get("validation64_allowed") is False
        and permission.get("blind128_allowed") is False
    )
    check(
        "city_only_c3_u500_r13_completed_headroom_negative_authority_bound",
        r13_historical_record_bound,
        {
            "registry": r13_record,
            "active_execution": r13_active,
            "source_binding_gate": r13_source_payload.get("gate_status"),
            "completion_exit_zero": r13_completion_exit_zero,
            "completion_metadata_bug_preserved": r13_completion_payload.get("all_workers_passed"),
            "transfer_gate": r13_gate_payload.get("headroom_gate"),
            "status_sources_match": r13_status_sources_ok,
        },
    )

    r14_record = dict(registry.get("city_only_c3_u500_r14_v14_first_block") or {})
    r14_active = dict(registry.get("active_c3_execution") or {})
    r14_dispatch = R14_DISPATCH_ROOT / "c3_city_u500_r14_v14_transfer_dispatch_manifest.json"
    r14_authority = R14_DISPATCH_ROOT / "c3_city_u500_r14_v14_transfer_authority.json"
    r14_target_audit = R14_DISPATCH_ROOT / "c3_city_u500_r14_v14_target_adapter_audit.json"
    r14_source_audit = R14_ROOT / "r14_v14_v3_transfer_source_binding_audit.json"
    r14_smoke = R14_ROOT / "r14_v14_v3_transfer_dispatch_smoke.json"
    r14_preflight = R14_ROOT / "r14_v14_v3_seed2026079725_g0t1_collection_block_preflight.json"
    r14_authorization = R14_ROOT / "r14_v14_v3_seed2026079725_g0t1_collection_block_authorization.json"
    r14_discovery = R14_DISPATCH_ROOT / "runs" / "seed2026079725" / "g0t1" / "c3_candidate_discovery_result.json"
    r14_strict_discovery = R14_ROOT / "first_block_execution_v3" / "city_only_c3_city_u500_r14_v14_transfer_seed2026079725_g0t1_discovery_strict_audit_v1.json"
    r14_replay_binding = R14_ROOT / "r14_v14_v3_seed2026079725_g0t1_forced_replay_binding_v2.json"
    r14_resume_preflight = R14_ROOT / "r14_v14_v4_seed2026079725_g0t1_resume_collection_block_preflight.json"
    r14_resume_authorization = R14_ROOT / "r14_v14_v4_seed2026079725_g0t1_resume_collection_block_authorization.json"
    r14_action00 = R14_DISPATCH_ROOT / "runs" / "seed2026079725" / "g0t1" / "forced_returns" / "action_00" / "c3_forced_return_result.json"
    r14_action00_strict = R14_ROOT / "first_block_resume_execution_v4" / "city_only_c3_city_u500_r14_v14_transfer_seed2026079725_g0t1_action00_strict_audit_v1.json"
    r14_asset_audit = ROOT / "debug" / "t32_c3_systemic_root_cause_20260714" / "r14_v14_action00_city_usd_asset_resolution_audit.json"
    r14_asset_recovery_inventory = R14_ASSET_RECOVERY_INVENTORY
    r14_systemic_investigation = R14_SYSTEMIC_INVESTIGATION
    r14_official_source_availability = R14_OFFICIAL_SOURCE_AVAILABILITY
    r14_cancellation = ROOT / "debug" / "t32_c3_systemic_root_cause_20260714" / "r14_v14_action01_operator_cancellation.json"
    r14_dispatch_payload = _read(r14_dispatch) if r14_dispatch.is_file() else {}
    r14_source_payload = _read(r14_source_audit) if r14_source_audit.is_file() else {}
    r14_smoke_payload = _read(r14_smoke) if r14_smoke.is_file() else {}
    r14_preflight_payload = _read(r14_preflight) if r14_preflight.is_file() else {}
    r14_authorization_payload = _read(r14_authorization) if r14_authorization.is_file() else {}
    r14_discovery_payload = _read(r14_discovery) if r14_discovery.is_file() else {}
    r14_strict_payload = _read(r14_strict_discovery) if r14_strict_discovery.is_file() else {}
    r14_replay_payload = _read(r14_replay_binding) if r14_replay_binding.is_file() else {}
    r14_resume_preflight_payload = _read(r14_resume_preflight) if r14_resume_preflight.is_file() else {}
    r14_resume_authorization_payload = _read(r14_resume_authorization) if r14_resume_authorization.is_file() else {}
    r14_asset_payload = _read(r14_asset_audit) if r14_asset_audit.is_file() else {}
    r14_asset_recovery_inventory_payload = (
        _read(r14_asset_recovery_inventory)
        if r14_asset_recovery_inventory.is_file() else {}
    )
    r14_systemic_investigation_payload = (
        _read(r14_systemic_investigation)
        if r14_systemic_investigation.is_file() else {}
    )
    r14_official_source_availability_payload = (
        _read(r14_official_source_availability)
        if r14_official_source_availability.is_file() else {}
    )
    r14_block_control_smoke_payload = _read(R14_BLOCK_CONTROL_SMOKE) if R14_BLOCK_CONTROL_SMOKE.is_file() else {}
    r14_interrupted_action_quarantine_payload = (
        _read(R14_INTERRUPTED_ACTION_QUARANTINE)
        if R14_INTERRUPTED_ACTION_QUARANTINE.is_file() else {}
    )
    r14_asset_block_replay_payload = (
        _read(R14_ASSET_BLOCK_REPLAY_BINDING)
        if R14_ASSET_BLOCK_REPLAY_BINDING.is_file() else {}
    )
    r14_status_sources_ok = (
        dict(status_sources.get("city_u500_r14_v14_transfer_dispatch") or {}) == _binding(r14_dispatch)
        and dict(status_sources.get("city_u500_r14_v14_transfer_authority") or {}) == _binding(r14_authority)
        and dict(status_sources.get("city_u500_r14_v14_target_adapter_audit") or {}) == _binding(r14_target_audit)
        and dict(status_sources.get("city_u500_r14_v14_source_binding_audit") or {}) == _binding(r14_source_audit)
        and dict(status_sources.get("city_u500_r14_v14_dispatch_smoke") or {}) == _binding(r14_smoke)
        and dict(status_sources.get("city_u500_r14_v14_first_block_preflight") or {}) == _binding(r14_preflight)
        and dict(status_sources.get("city_u500_r14_v14_first_block_authorization") or {}) == _binding(r14_authorization)
    )
    r14_resume_status_sources_ok = (
        dict(status_sources.get("city_u500_r14_v14_discovery") or {}) == _binding(r14_discovery)
        and dict(status_sources.get("city_u500_r14_v14_strict_discovery_audit") or {}) == _binding(r14_strict_discovery)
        and dict(status_sources.get("city_u500_r14_v14_replay_binding") or {}) == _binding(r14_replay_binding)
        and dict(status_sources.get("city_u500_r14_v14_resume_forced_actions_preflight") or {}) == _binding(r14_resume_preflight)
        and dict(status_sources.get("city_u500_r14_v14_resume_forced_actions_authorization") or {}) == _binding(r14_resume_authorization)
    )
    r14_asset_block_status_sources_ok = (
        r14_status_sources_ok
        # The pre-runtime resume binding is immutable provenance.  The asset
        # block instead binds the later, action-00-specific replay binding
        # actually used by that attempt; treating the older pre-runtime
        # binding as the current source would make a correct blocked state
        # fail audit solely because the status source was intentionally
        # advanced after discovery.
        and dict(status_sources.get("city_u500_r14_v14_discovery") or {}) == _binding(r14_discovery)
        and dict(status_sources.get("city_u500_r14_v14_strict_discovery_audit") or {}) == _binding(r14_strict_discovery)
        and dict(status_sources.get("city_u500_r14_v14_replay_binding") or {}) == _binding(R14_ASSET_BLOCK_REPLAY_BINDING)
        and dict(status_sources.get("city_u500_r14_v14_action00_result") or {}) == _binding(r14_action00)
        and dict(status_sources.get("city_u500_r14_v14_action00_strict_audit") or {}) == _binding(r14_action00_strict)
        and dict(status_sources.get("city_u500_r14_v14_asset_resolution_audit") or {}) == _binding(r14_asset_audit)
        and dict(status_sources.get("city_u500_r14_v14_asset_recovery_inventory") or {}) == _binding(r14_asset_recovery_inventory)
        and dict(status_sources.get("city_u500_r14_v14_official_source_availability") or {}) == _binding(r14_official_source_availability)
        and dict(status_sources.get("city_u500_r14_v14_systemic_investigation") or {}) == _binding(r14_systemic_investigation)
        and dict(status_sources.get("city_u500_r14_v14_action01_cancellation") or {}) == _binding(r14_cancellation)
        and dict(status_sources.get("city_u500_r14_v14_block_control_smoke") or {}) == _binding(R14_BLOCK_CONTROL_SMOKE)
        and dict(status_sources.get("city_u500_r14_v14_action01_quarantine_audit") or {}) == _binding(R14_INTERRUPTED_ACTION_QUARANTINE)
    )
    r14_forced_outputs = [
        *R14_DISPATCH_ROOT.rglob("c3_forced_return_result.json"),
        *R14_DISPATCH_ROOT.rglob("c3_closed_loop_label.json"),
    ] if R14_DISPATCH_ROOT.is_dir() else [Path("missing")]
    r14_permissions = dict(r14_authorization_payload.get("permissions") or {})
    r14_initial_record_ok = (
        r14_record.get("schema") == "md_qd_swarm_t32_city_u500_r14_v14_first_block_authority_v1"
        and r14_record.get("status") == "authorized_exactly_one_r14_v14_first_block_not_started"
        and r14_record.get("within_city_only") is True
        and r14_record.get("map_disjoint") is False
        and r14_record.get("gradient_or_development_data") is False
        and dict(r14_record.get("dispatch") or {}) == _binding(r14_dispatch)
        and dict(r14_record.get("dispatch_authority") or {}) == _binding(r14_authority)
        and dict(r14_record.get("target_adapter_audit") or {}) == _binding(r14_target_audit)
        and dict(r14_record.get("source_binding_audit") or {}) == _binding(r14_source_audit)
        and dict(r14_record.get("dispatch_smoke") or {}) == _binding(r14_smoke)
        and dict(r14_record.get("first_block_preflight") or {}) == _binding(r14_preflight)
        and dict(r14_record.get("first_block_authorization") or {}) == _binding(r14_authorization)
        and r14_dispatch_payload.get("schema") == "md_qd_swarm_t32_city_u500_r14_v14_transfer_dispatch_v2"
        and r14_source_payload.get("gate_status") == "pass_city_u500_r14_v14_transfer_source_binding"
        and r14_smoke_payload.get("gate_status") == "pass_city_u500_r14_v14_transfer_dispatch_smoke"
        and r14_preflight_payload.get("gate_status") == "pass_city_only_c3_collection_block_preflight"
        and all(dict(r14_preflight_payload.get("checks") or {}).values())
        and r14_preflight_payload.get("isaac_started") is False
        and r14_authorization_payload.get("status") == "authorized_exactly_one_city_only_c3_collection_block"
        and r14_permissions.get("this_collection_block") is True
        and r14_permissions.get("transfer_gate_block") is True
        and r14_permissions.get("v14_transfer_gate_block") is True
        and all(r14_permissions.get(key) is False for key in ("parallel_forced_actions", "second_seed", "parallel_block", "c3_training", "c4", "c5", "validation64", "blind128"))
        and not r14_discovery.is_file()
        and not r14_forced_outputs
        and r14_status_sources_ok
    )
    r14_resume_permissions = dict(r14_resume_authorization_payload.get("permissions") or {})
    r14_resume_record_ok = (
        r14_record.get("schema") == "md_qd_swarm_t32_city_u500_r14_v14_first_block_authority_v1"
        and r14_record.get("status") == "discovery_completed_resume_forced_actions_authorized_not_started"
        and r14_record.get("within_city_only") is True
        and r14_record.get("map_disjoint") is False
        and r14_record.get("gradient_or_development_data") is False
        and dict(r14_record.get("dispatch") or {}) == _binding(r14_dispatch)
        and dict(r14_record.get("discovery") or {}) == _binding(r14_discovery)
        and dict(r14_record.get("strict_discovery_audit") or {}) == _binding(r14_strict_discovery)
        and dict(r14_record.get("replay_binding") or {}) == _binding(r14_replay_binding)
        and dict(r14_record.get("resume_forced_actions_preflight") or {}) == _binding(r14_resume_preflight)
        and dict(r14_record.get("resume_forced_actions_authorization") or {}) == _binding(r14_resume_authorization)
        and r14_discovery_payload.get("status") == "pass_c3_candidate_discovery"
        and r14_strict_payload.get("gate_status") == "pass_city_only_c3_collection_discovery_strict_lineage_and_runtime_opportunity"
        and r14_replay_payload.get("gate_status") == "pass_city_only_c3_forced_replay_binding"
        and r14_resume_preflight_payload.get("gate_status") == "pass_city_only_c3_collection_block_preflight"
        and all(dict(r14_resume_preflight_payload.get("checks") or {}).values())
        and r14_resume_preflight_payload.get("recovery_of_completed_discovery") is True
        and r14_resume_authorization_payload.get("status") == "authorized_exactly_one_city_only_c3_collection_block"
        and r14_resume_permissions.get("this_collection_block") is True
        and r14_resume_permissions.get("transfer_gate_block") is True
        and r14_resume_permissions.get("v14_transfer_gate_block") is True
        and all(r14_resume_permissions.get(key) is False for key in ("parallel_forced_actions", "second_seed", "parallel_block", "c3_training", "c4", "c5", "validation64", "blind128"))
        and not r14_forced_outputs
        and r14_status_sources_ok
        and r14_resume_status_sources_ok
    )
    r14_asset_blocked_record_ok = (
        r14_record.get("schema") == "md_qd_swarm_t32_city_u500_r14_v14_first_block_authority_v1"
        and r14_record.get("status") == "blocked_city_usd_asset_resolution_after_action00"
        and r14_record.get("within_city_only") is True
        and r14_record.get("map_disjoint") is False
        and r14_record.get("gradient_or_development_data") is False
        and dict(r14_record.get("dispatch") or {}) == _binding(r14_dispatch)
        and dict(r14_record.get("discovery") or {}) == _binding(r14_discovery)
        and dict(r14_record.get("strict_discovery_audit") or {}) == _binding(r14_strict_discovery)
        and dict(r14_record.get("replay_binding") or {}) == _binding(R14_ASSET_BLOCK_REPLAY_BINDING)
        and dict(r14_record.get("action00_result") or {}) == _binding(r14_action00)
        and dict(r14_record.get("action00_strict_audit") or {}) == _binding(r14_action00_strict)
        and dict(r14_record.get("asset_resolution_audit") or {}) == _binding(r14_asset_audit)
        and dict(r14_record.get("asset_recovery_inventory") or {}) == _binding(r14_asset_recovery_inventory)
        and dict(r14_record.get("official_source_availability") or {}) == _binding(r14_official_source_availability)
        and dict(r14_record.get("systemic_investigation") or {}) == _binding(r14_systemic_investigation)
        and dict(r14_record.get("action01_cancellation") or {}) == _binding(r14_cancellation)
        and dict(r14_record.get("block_control_smoke") or {}) == _binding(R14_BLOCK_CONTROL_SMOKE)
        and dict(r14_record.get("action01_quarantine_audit") or {}) == _binding(R14_INTERRUPTED_ACTION_QUARANTINE)
        and r14_asset_payload.get("gate_status") == "fail_city_usd_asset_resolution"
        and int(r14_asset_payload.get("distinct_unresolved_reference_count", 0)) > 0
        and r14_asset_recovery_inventory_payload.get("gate_status") == "fail_city_asset_recovery_inventory_no_complete_local_source"
        and dict(r14_asset_recovery_inventory_payload.get("checks") or {}).get("all_missing_assets_absent_at_expected_active_and_mirror_paths") is True
        and dict(r14_asset_recovery_inventory_payload.get("checks") or {}).get("no_local_candidate_source_in_authorized_c_or_e_search_roots") is True
        and dict(r14_asset_recovery_inventory_payload.get("checks") or {}).get("f_drive_not_used") is True
        and r14_official_source_availability_payload.get("gate_status") == "fail_city_usd_official_source_incomplete"
        and int(r14_official_source_availability_payload.get("asset_count", 0)) == 39
        and int(r14_official_source_availability_payload.get("available_count", -1)) == 0
        and dict(r14_official_source_availability_payload.get("http_status_counts") or {}) == {"404": 39}
        and dict(r14_official_source_availability_payload.get("checks") or {}).get("no_download_or_isaac_started") is True
        and r14_systemic_investigation_payload.get("investigation_complete") is True
        and r14_systemic_investigation_payload.get("remaining_gate") == "fail_city_usd_asset_recovery_no_runtime_authorized"
        and all(value is True for value in dict(r14_systemic_investigation_payload.get("checks") or {}).values())
        and all(value is False for value in dict(r14_systemic_investigation_payload.get("permissions") or {}).values())
        and r14_asset_block_replay_payload.get("gate_status") == "pass_city_only_c3_forced_replay_binding"
        and r14_asset_block_replay_payload.get("job_id") == R14_FIRST_JOB
        and r14_asset_block_replay_payload.get("isaac_started") is False
        and r14_asset_block_replay_payload.get("long_rollout_started") is False
        and r14_block_control_smoke_payload.get("gate_status") == "pass_city_only_c3_collection_block_control_smoke"
        and r14_block_control_smoke_payload.get("isaac_started") is False
        and r14_block_control_smoke_payload.get("long_rollout_started") is False
        and r14_interrupted_action_quarantine_payload.get("gate_status") == "pass_city_only_c3_interrupted_action_quarantined_no_successor_authorized"
        and dict(r14_interrupted_action_quarantine_payload.get("permissions") or {}).get("resume_partial_action") is False
        and dict(r14_interrupted_action_quarantine_payload.get("permissions") or {}).get("new_runtime_successor_authorized") is False
        and r14_asset_block_status_sources_ok
    )
    r14_record_ok = r14_initial_record_ok or r14_resume_record_ok or r14_asset_blocked_record_ok
    r14_active_ok = (
        r14_record_ok
        and (
            (r14_initial_record_ok and r14_active.get("id") == "city_u500_r14_v14_first_block_authorized")
            or (r14_resume_record_ok and r14_active.get("id") == "city_u500_r14_v14_forced_actions_resume_authorized")
            or (r14_asset_blocked_record_ok and r14_active.get("id") == "city_u500_r14_v14_asset_resolution_blocked")
        )
        and r14_active.get("record") == "city_only_c3_u500_r14_v14_first_block"
        and r14_active.get("status") == r14_record.get("status")
        and dict(status.get("active_c3_execution") or {}) == r14_active
        and (
            (r14_initial_record_ok and dict(status.get("stage_status") or {}).get("return_supervised_training", {}).get("status") == R14_STAGE and permission.get("c3_r14_v14_first_block_allowed") is True)
            or (r14_resume_record_ok and dict(status.get("stage_status") or {}).get("return_supervised_training", {}).get("status") == "city_u500_r14_v14_discovery_completed_forced_actions_authorized_not_collection_or_training" and permission.get("c3_r14_v14_forced_actions_resume_allowed") is True)
            or (r14_asset_blocked_record_ok and dict(status.get("stage_status") or {}).get("return_supervised_training", {}).get("status") == R14_ASSET_BLOCK_STAGE and permission.get("c3_r14_v14_forced_actions_resume_allowed") is False)
        )
        and all(permission.get(key) is False for key in ("c3_r13_forced_only_continuation_allowed", "c3_u500_collection_block_preflight_allowed", "c3_collection_allowed", "formal_training_allowed", "c4_allowed", "c5_allowed", "validation64_allowed", "blind128_allowed"))
    )
    check(
        "city_only_c3_u500_r14_v14_first_block_authority_bound",
        r14_active_ok,
        {
            "record": r14_record,
            "active_execution": r14_active,
            "preflight_gate": r14_preflight_payload.get("gate_status"),
            "forced_outputs": [str(path) for path in r14_forced_outputs],
            "asset_resolution_gate": r14_asset_payload.get("gate_status"),
            "status_sources_match": r14_status_sources_ok and (r14_initial_record_ok or r14_resume_status_sources_ok or r14_asset_block_status_sources_ok),
        },
    )
    check(
        "registry_c3_historical_pilot_binding_separate_from_current_code",
        historical_c3_binding_ok,
        {
            "historical_dispatch": historical_dispatch,
            "historical_executor_smoke": historical_smoke,
            "historical_paired_pilot_audit": historical_pilot_audit,
            "historical_source_hashes": historical_hashes,
            "historical_runner_hashes": historical_runner_hashes,
            "boundary": c3_source_binding.get("historical_current_boundary"),
        },
    )
    pilot_audit = dict(c3.get("bounded_paired_pilot_audit") or {})
    pilot_audit_path = _resolve(str(pilot_audit.get("path") or ""))
    pilot_audit_payload = _read(pilot_audit_path) if pilot_audit_path.is_file() else {}
    pilot_entrypoint = dict(pilot_audit_payload.get("entrypoint") or {})
    registered_pilot_entrypoint = dict(
        frozen_code.get("c3_bounded_paired_pilot_auditor") or {}
    )
    common_c3_limits = (
        int(c3.get("collection_block_count", -1)) == 40
        and int(c3.get("target_generation_group_count", -1)) == 20
        and permission.get("c3_collection_allowed") is False
        and permission.get("formal_training_allowed") is False
        and permission.get("validation64_allowed") is False
        and permission.get("blind128_allowed") is False
    )
    pilot_ready = (
        c3.get("status") == "ready_for_bounded_c3_collection_pilot"
        and permission.get("c3_bounded_paired_pilot_allowed") is True
        and not pilot_audit
    )
    pilot_runtime_negative = (
        c3.get("status") == "blocked_bounded_c3_pilot_runtime_opportunity_failure"
        and permission.get("c3_bounded_paired_pilot_allowed") is False
        and pilot_audit_path.is_file()
        and str(pilot_audit.get("sha256") or "") == _sha(pilot_audit_path)
        and pilot_audit_payload.get("gate_status")
        == "fail_bounded_c3_paired_pilot_runtime_opportunity_failure"
        and pilot_audit_payload.get("strict_execution_and_label_chain_pass") is True
        and pilot_audit_payload.get("nondefault_return_difference_observed") is False
        and pilot_audit_payload.get("next_gate") == "blocked_full_c3_collection_and_training"
        and _resolve(str(pilot_entrypoint.get("path") or "")).resolve()
        == _resolve(str(registered_pilot_entrypoint.get("path") or "")).resolve()
        and str(pilot_entrypoint.get("sha256") or "")
        == str(registered_pilot_entrypoint.get("sha256") or "")
    )
    recovery_pilot_audit = dict(c3.get("recovery_bounded_paired_pilot_audit") or {})
    recovery_pilot_audit_path = _resolve(str(recovery_pilot_audit.get("path") or ""))
    recovery_pilot_payload = (
        _read(recovery_pilot_audit_path) if recovery_pilot_audit_path.is_file() else {}
    )
    recovery_pilot_entrypoint = dict(recovery_pilot_payload.get("entrypoint") or {})
    recovery_pilot_passed = (
        c3.get("status")
        == "bounded_c3_paired_pilot_passed_collection_scale_review_required"
        and permission.get("c3_bounded_paired_pilot_allowed") is False
        and permission.get("c3_collection_scale_review_allowed") is True
        and recovery_pilot_audit_path.is_file()
        and str(recovery_pilot_audit.get("sha256") or "") == _sha(recovery_pilot_audit_path)
        and recovery_pilot_payload.get("schema")
        == "md_qd_swarm_t32_c3_bounded_paired_pilot_audit_v1"
        and recovery_pilot_payload.get("gate_status") == "pass_bounded_c3_paired_pilot"
        and recovery_pilot_payload.get("strict_execution_and_label_chain_pass") is True
        and recovery_pilot_payload.get("nondefault_return_difference_observed") is True
        and recovery_pilot_payload.get("next_gate")
        == "eligible_for_c3_collection_scale_review_not_training_ready"
        and c3.get("next_gate")
        == "eligible_for_c3_collection_scale_review_not_training_ready"
        and c3.get("historical_l0_status")
        == "blocked_bounded_c3_pilot_runtime_opportunity_failure"
        and _resolve(str(recovery_pilot_entrypoint.get("path") or "")).resolve()
        == _resolve(str(registered_pilot_entrypoint.get("path") or "")).resolve()
        and str(recovery_pilot_entrypoint.get("sha256") or "")
        == str(registered_pilot_entrypoint.get("sha256") or "")
    )
    headroom_audit = dict(c3.get("runtime_opportunity_headroom_audit") or {})
    headroom_audit_path = _resolve(str(headroom_audit.get("path") or ""))
    headroom_payload = _read(headroom_audit_path) if headroom_audit_path.is_file() else {}
    headroom_entrypoint = dict(headroom_payload.get("entrypoint") or {})
    registered_headroom_entrypoint = dict(
        frozen_code.get("c3_runtime_opportunity_headroom_auditor") or {}
    )
    headroom_diagnosis_bound = not pilot_runtime_negative or (
        headroom_audit_path.is_file()
        and str(headroom_audit.get("sha256") or "") == _sha(headroom_audit_path)
        and headroom_payload.get("schema")
        == "md_qd_swarm_t32_c3_runtime_opportunity_headroom_audit_v1"
        and headroom_payload.get("diagnosis")
        == "runtime_opportunity_headroom_absent_no_confirmable_target_encounter_within_u120"
        and headroom_payload.get("posthoc_evaluator_only") is True
        and headroom_payload.get("hidden_target_coordinates_emitted") is False
        and headroom_payload.get("all_runs_lack_confirmation_geometry") is True
        and headroom_payload.get("all_runs_lack_target_discovery_or_confirmation_events") is True
        and headroom_payload.get("next_gate") == "blocked_full_c3_collection_and_training"
        and str(dict(headroom_payload.get("paired_pilot_audit") or {}).get("sha256") or "")
        == str(pilot_audit.get("sha256") or "")
        and _resolve(str(headroom_entrypoint.get("path") or "")).resolve()
        == _resolve(str(registered_headroom_entrypoint.get("path") or "")).resolve()
        and str(headroom_entrypoint.get("sha256") or "")
        == str(registered_headroom_entrypoint.get("sha256") or "")
    )
    check(
        "registry_c3_runtime_headroom_diagnosis_bound",
        headroom_diagnosis_bound,
        {
            "headroom_audit": headroom_audit,
            "diagnosis": headroom_payload.get("diagnosis"),
            "entrypoint": headroom_entrypoint,
        },
    )
    pilot_smoke = dict(c3.get("bounded_paired_pilot_audit_contract_smoke") or {})
    pilot_smoke_path = _resolve(str(pilot_smoke.get("path") or ""))
    pilot_smoke_payload = _read(pilot_smoke_path) if pilot_smoke_path.is_file() else {}
    pilot_smoke_entrypoint = dict(pilot_smoke_payload.get("entrypoint") or {})
    registered_pilot_smoke_entrypoint = dict(
        frozen_code.get("c3_bounded_paired_pilot_audit_contract_smoke") or {}
    )
    required_smoke_checks = {
        "cpu_only",
        "isaac_started",
        "runtime_negative_preserves_execution_label_chain",
        "forced_result_route_executed_required",
        "label_route_executed_still_required",
        "result_label_route_mismatch_rejected",
    }
    smoke_checks = dict(pilot_smoke_payload.get("checks") or {})
    pilot_smoke_bound = not pilot_runtime_negative or (
        pilot_smoke_path.is_file()
        and str(pilot_smoke.get("sha256") or "") == _sha(pilot_smoke_path)
        and pilot_smoke_payload.get("schema")
        == "md_qd_swarm_t32_c3_bounded_paired_pilot_audit_contract_smoke_v1"
        and pilot_smoke_payload.get("gate_status")
        == "pass_c3_bounded_paired_pilot_audit_contract_smoke"
        and pilot_smoke_payload.get("positive_gate_status")
        == "fail_bounded_c3_paired_pilot_runtime_opportunity_failure"
        and pilot_smoke_payload.get("negative_gate_status")
        == "fail_bounded_c3_paired_pilot_execution_or_label_failure"
        and required_smoke_checks.issubset(smoke_checks)
        and smoke_checks.get("isaac_started") is False
        and all(
            smoke_checks.get(name) is True
            for name in required_smoke_checks
            if name != "isaac_started"
        )
        and str(dict(pilot_smoke_payload.get("canonical_pilot_audit") or {}).get("sha256") or "")
        == str(pilot_audit.get("sha256") or "")
        and _resolve(str(dict(pilot_smoke_payload.get("auditor") or {}).get("path") or "")).resolve()
        == _resolve(str(registered_pilot_entrypoint.get("path") or "")).resolve()
        and str(dict(pilot_smoke_payload.get("auditor") or {}).get("sha256") or "")
        == str(registered_pilot_entrypoint.get("sha256") or "")
        and _resolve(str(pilot_smoke_entrypoint.get("path") or "")).resolve()
        == _resolve(str(registered_pilot_smoke_entrypoint.get("path") or "")).resolve()
        and str(pilot_smoke_entrypoint.get("sha256") or "")
        == str(registered_pilot_smoke_entrypoint.get("sha256") or "")
    )
    check(
        "registry_c3_bounded_pilot_audit_contract_smoke_bound",
        pilot_smoke_bound,
        {"pilot_smoke": pilot_smoke, "checks": smoke_checks},
    )
    check(
        "registry_c3_bounded_pilot_gate_consistent",
        common_c3_limits
        and (
            pilot_ready
            or (pilot_runtime_negative and headroom_diagnosis_bound and pilot_smoke_bound)
            or recovery_pilot_passed
        ),
        {
            "c3": c3,
            "permission": permission,
            "pilot_audit": pilot_audit,
            "recovery_pilot_audit": recovery_pilot_audit,
            "headroom_audit": headroom_audit,
            "pilot_smoke": pilot_smoke,
        },
    )

    recovery = dict(registry.get("rivermark_city_recovery") or {})
    recovery_authorization = dict(recovery.get("authorization") or {})
    recovery_target_audit = dict(recovery.get("target_pair_static_audit") or {})
    recovery_runtime_binding = dict(recovery.get("runtime_binding_preflight") or {})
    def recovery_row_bound(row: dict[str, Any]) -> bool:
        path = _resolve(str(row.get("path") or ""))
        return path.is_file() and str(row.get("sha256") or "") == _sha(path)

    recovery_common = (
        recovery.get("schema") == "md_qd_swarm_t32_rivermark_city_recovery_registry_v1"
        and int(recovery.get("fresh_train_side_seed", -1)) == 2026079601
        and recovery_row_bound(recovery_authorization)
        and recovery_row_bound(recovery_target_audit)
        and recovery_row_bound(recovery_runtime_binding)
        and permission.get("c3_collection_allowed") is False
        and permission.get("formal_training_allowed") is False
        and permission.get("validation64_allowed") is False
        and permission.get("blind128_allowed") is False
    )
    recovery_preflight_state = (
        recovery_common
        and recovery.get("status") in {
            "runtime_binding_passed_versioned_dispatch_build_required",
            "v6_adapter_dispatch_source_binding_preflight_pending",
            "v10_corrected_generator_controller_dispatch_preflight_pending",
        }
        and permission.get("city_recovery_single_lane_discovery_allowed_after_long_budget_preflight")
        is True
    )
    recovery_dispatch = dict(recovery.get("dispatch_manifest") or {})
    recovery_snapshot = dict(recovery.get("dispatch_time_registry_snapshot") or {})
    recovery_pilot_registry = dict(recovery.get("paired_pilot_audit") or {})
    recovery_g0_audit = dict(dict(recovery.get("runtime_opportunity_audits") or {}).get("G0T1") or {})
    recovery_g1_audit = dict(dict(recovery.get("runtime_opportunity_audits") or {}).get("G1T1") or {})
    recovery_g1_preflight = dict(recovery.get("g1_supplemental_preflight") or {})
    recovery_dispatch_payload = (
        _read(_resolve(str(recovery_dispatch.get("path") or "")))
        if recovery_row_bound(recovery_dispatch)
        else {}
    )
    recovery_post_pilot_state = (
        recovery_common
        and recovery.get("status") == "v10_bounded_paired_pilot_passed_collection_scale_review_required"
        and recovery.get("next_gate") == "eligible_for_c3_collection_scale_review_not_training_ready"
        and recovery_row_bound(recovery_dispatch)
        and recovery_row_bound(recovery_snapshot)
        and str(dict(recovery_dispatch_payload.get("experiment_registry") or {}).get("sha256") or "")
        == str(recovery_snapshot.get("sha256") or "")
        and recovery_row_bound(recovery_pilot_registry)
        and recovery_pilot_registry == recovery_pilot_audit
        and recovery_row_bound(recovery_g0_audit)
        and recovery_row_bound(recovery_g1_audit)
        and recovery_row_bound(recovery_g1_preflight)
        and permission.get("city_recovery_single_lane_discovery_allowed_after_long_budget_preflight")
        is False
        and permission.get("c3_collection_scale_review_allowed") is True
        and dict(recovery.get("permissions") or {}).get("c3_collection_scale_review") is True
        and dict(recovery.get("permissions") or {}).get("full_c3_collection") is False
        and dict(recovery.get("permissions") or {}).get("c3_training") is False
    )
    recovery_registry_ok = recovery_preflight_state or recovery_post_pilot_state
    check(
        "registry_rivermark_city_recovery_authority_bound",
        recovery_registry_ok,
        {
            "recovery": recovery,
            "permission": permission,
            "preflight_state": recovery_preflight_state,
            "post_pilot_state": recovery_post_pilot_state,
        },
    )

    city_v7 = dict(registry.get("city_only_clean_episode_g0t1") or {})
    city_v7_authorization = dict(city_v7.get("authorization") or {})
    city_v7_dispatch = dict(city_v7.get("dispatch") or {})
    city_v7_command = dict(city_v7.get("command_only_plan") or {})
    city_v7_smoke = dict(city_v7.get("executor_smoke") or {})
    city_v7_smoke_fields = dict(city_v7.get("smoke_field_audit") or {})
    city_v7_long = dict(city_v7.get("long_budget_preflight") or {})
    city_v7_source_audit = dict(city_v7.get("source_binding_audit") or {})
    city_v7_payloads: dict[str, dict[str, Any]] = {}
    city_v7_rows = {
        "authorization": city_v7_authorization,
        "dispatch": city_v7_dispatch,
        "command": city_v7_command,
        "smoke": city_v7_smoke,
        "smoke_fields": city_v7_smoke_fields,
        "long": city_v7_long,
        "source_audit": city_v7_source_audit,
    }
    for name, row in city_v7_rows.items():
        path = _resolve(str(row.get("path") or ""))
        city_v7_payloads[name] = _read(path) if recovery_row_bound(row) else {}
    city_v7_historical = city_v7.get("status") == "discovery_passed_v8_default_forced_authorized"
    city_v7_registry_ok = (
        city_v7.get("status") in {
            "preflight_passed_one_discovery_authorized",
            "discovery_passed_v8_default_forced_authorized",
        }
        and city_v7.get("within_city_only") is True
        and city_v7.get("map_disjoint") is False
        and all(recovery_row_bound(row) for row in city_v7_rows.values())
        and city_v7_payloads["authorization"].get("schema")
        == "md_qd_swarm_t32_city_only_clean_episode_c3_discovery_authorization_v1"
        and city_v7_payloads["command"].get("gate_status")
        == "pass_c3_candidate_discovery_command_only"
        and city_v7_payloads["command"].get("isaac_started") is False
        and city_v7_payloads["smoke"].get("gate_status")
        == "pass_city_only_c3_g0t1_clean_episode_executor_smoke"
        and city_v7_payloads["smoke_fields"].get("gate_status")
        == "pass_city_only_c3_g0t1_smoke_field_audit"
        and city_v7_payloads["long"].get("gate_status")
        == "pass_city_only_c3_g0t1_long_budget_preflight"
        and city_v7_payloads["long"].get("isaac_started") is False
        and city_v7_payloads["source_audit"].get("gate_status")
        == "pass_city_only_clean_episode_current_source_binding"
        and city_v7_payloads["source_audit"].get("isaac_started") is False
        and str(dict(city_v7_payloads["command"].get("dispatch_manifest") or {}).get("sha256") or "")
        == str(city_v7_dispatch.get("sha256") or "")
        and (
            permission.get("city_only_clean_episode_g0t1_discovery_allowed_after_long_budget_preflight") is True
            or city_v7_historical
        )
        and permission.get("c3_collection_allowed") is False
        and permission.get("formal_training_allowed") is False
        and permission.get("validation64_allowed") is False
        and permission.get("blind128_allowed") is False
        and (
            dict(city_v7.get("permissions") or {}).get("discovery") is True
            or city_v7_historical
        )
        and all(
            dict(city_v7.get("permissions") or {}).get(name) is False
            for name in ("forced_returns", "collection", "training", "c4", "c5", "validation64", "blind128")
        )
    )
    check(
        "registry_city_only_clean_episode_discovery_authority_bound",
        city_v7_registry_ok,
        {"city_v7": city_v7, "permission": permission},
    )

    city_v8 = dict(registry.get("city_only_clean_episode_g0t1_default_forced") or {})
    city_v8_rows = {
        "authorization": dict(city_v8.get("authorization") or {}),
        "dispatch": dict(city_v8.get("dispatch") or {}),
        "discovery_audit": dict(city_v8.get("discovery_lineage_audit") or {}),
        "forced_plan": dict(city_v8.get("forced_command_only_plan") or {}),
        "smoke_fields": dict(city_v8.get("smoke_field_audit") or {}),
        "long": dict(city_v8.get("long_budget_preflight") or {}),
    }
    city_v8_payloads = {
        name: _read(_resolve(str(row.get("path") or ""))) if recovery_row_bound(row) else {}
        for name, row in city_v8_rows.items()
    }
    city_v8_source_rows = [
        dict(row) for row in dict(city_v8_payloads["authorization"].get("current_source_binding") or {}).values()
    ]
    city_v8_historical = str(city_v8.get("status") or "").startswith("default_forced_completed_")
    city_v8_registry_ok = (
        (city_v8.get("status") == "preflight_passed_one_default_forced_authorized" or city_v8_historical)
        and city_v8.get("within_city_only") is True
        and city_v8.get("map_disjoint") is False
        and (all(recovery_row_bound(row) for row in city_v8_rows.values()) or city_v8_historical)
        and city_v8_payloads["authorization"].get("schema")
        == "md_qd_swarm_t32_city_only_clean_episode_c3_default_forced_authorization_v1"
        and (
            all(recovery_row_bound(row) for row in city_v8_source_rows)
            or city_v8_historical
        )
        and city_v8_payloads["discovery_audit"].get("gate_status")
        == "pass_city_only_c3_g0t1_strict_discovery_lineage_and_runtime_opportunity"
        and (
            (
                city_v8_payloads["forced_plan"].get("gate_status") == "pass_c3_forced_return_command_only"
                and city_v8_payloads["forced_plan"].get("command_only") is True
                and int(city_v8_payloads["forced_plan"].get("action_index", -1)) == 0
            )
            or city_v8_historical
        )
        and city_v8_payloads["smoke_fields"].get("gate_status")
        == "pass_city_only_c3_g0t1_default_forced_smoke_field_audit"
        and city_v8_payloads["long"].get("gate_status")
        == "pass_city_only_c3_g0t1_default_forced_long_budget_preflight"
        and city_v8_payloads["long"].get("isaac_started") is False
        and permission.get("city_only_clean_episode_g0t1_discovery_allowed_after_long_budget_preflight") is False
        and (permission.get("city_only_clean_episode_g0t1_default_forced_allowed_after_long_budget_preflight") is True or city_v8_historical)
        and permission.get("c3_collection_allowed") is False
        and permission.get("formal_training_allowed") is False
        and permission.get("validation64_allowed") is False
        and permission.get("blind128_allowed") is False
        and (dict(city_v8.get("permissions") or {}).get("default_forced_return") is True or city_v8_historical)
        and all(
            dict(city_v8.get("permissions") or {}).get(name) is False
            for name in ("non_default_forced_returns", "g1", "second_seed", "collection", "training", "c4", "c5", "validation64", "blind128")
        )
    )
    check(
        "registry_city_only_clean_episode_default_forced_authority_bound",
        city_v8_registry_ok,
        {"city_v8": city_v8, "permission": permission},
    )

    city_v9 = dict(registry.get("city_only_clean_episode_g0t1_active_nondefault_forced") or {})
    city_v9_rows = {
        name: dict(city_v9.get(key) or {}) for name, key in {
            "authorization": "authorization", "dispatch": "dispatch", "discovery": "discovery_lineage_audit",
            "baseline": "baseline_result", "baseline_audit": "baseline_audit", "plan": "forced_command_only_plan",
            "smoke": "smoke_field_audit", "preflight": "long_budget_preflight",
        }.items()
    }
    city_v9_payloads = {name: _read(_resolve(str(row.get("path") or ""))) if recovery_row_bound(row) else {} for name, row in city_v9_rows.items()}
    city_v9_active_registry_ok = (
        city_v9.get("status") in {"preflight_passed_one_action01_authorized", "preflight_passed_one_action02_authorized", "preflight_passed_one_action03_authorized"}
        and city_v9.get("within_city_only") is True and city_v9.get("map_disjoint") is False
        and all(recovery_row_bound(row) for row in city_v9_rows.values())
        and city_v9_payloads["authorization"].get("schema") == "md_qd_swarm_t32_city_only_clean_episode_c3_nondefault_forced_authorization_v1"
        and city_v9_payloads["baseline_audit"].get("gate_status") == "pass_city_only_c3_g0t1_default_forced_return"
        and int(city_v9_payloads["plan"].get("action_index", -1)) == int(city_v9.get("action_index", -2))
        and city_v9_payloads["plan"].get("command_only") is True
        and city_v9_payloads["smoke"].get("gate_status") == "pass_city_only_c3_g0t1_nondefault_forced_smoke_field_audit"
        and city_v9_payloads["preflight"].get("gate_status") == "pass_city_only_c3_g0t1_nondefault_forced_long_budget_preflight"
        and permission.get(f"city_only_clean_episode_g0t1_action{int(city_v9.get('action_index', -1)):02d}_forced_allowed_after_long_budget_preflight") is True
        and permission.get("c3_collection_allowed") is False and permission.get("formal_training_allowed") is False
        and dict(city_v9.get("permissions") or {}).get(f"action_{int(city_v9.get('action_index', -1)):02d}") is True
    )
    city_v9_completed_rows = {
        name: dict(city_v9.get(key) or {}) for name, key in {
            "authorization": "authorization", "dispatch": "dispatch", "discovery": "discovery_lineage_audit",
            "baseline": "baseline_result", "baseline_audit": "baseline_audit",
            "result": "completed_forced_result", "strict_audit": "completed_forced_strict_audit",
            "preflight": "long_budget_preflight",
        }.items()
    }
    city_v9_completed_payloads = {
        name: _read(_resolve(str(row.get("path") or ""))) if recovery_row_bound(row) else {}
        for name, row in city_v9_completed_rows.items()
    }
    city_v9_completed_registry_ok = (
        city_v9.get("status") == "completed_action03_historical"
        and city_v9.get("within_city_only") is True and city_v9.get("map_disjoint") is False
        and int(city_v9.get("action_index", -1)) == 3
        and all(recovery_row_bound(row) for row in city_v9_completed_rows.values())
        and city_v9_completed_payloads["authorization"].get("schema")
        == "md_qd_swarm_t32_city_only_clean_episode_c3_nondefault_forced_authorization_v1"
        and city_v9_completed_payloads["result"].get("status") == "pass_c3_forced_return"
        and city_v9_completed_payloads["strict_audit"].get("gate_status")
        == "pass_city_only_c3_g0t1_nondefault_forced_return"
        and city_v9_completed_payloads["preflight"].get("gate_status")
        == "pass_city_only_c3_g0t1_nondefault_forced_long_budget_preflight"
        and permission.get("city_only_clean_episode_g0t1_action03_forced_allowed_after_long_budget_preflight") is False
    )
    city_slate = dict(registry.get("city_only_clean_episode_g0t1_four_action_slate") or {})
    city_slate_rows = {
        name: dict(city_slate.get(key) or {}) for name, key in {
            "slate_audit": "slate_audit", "authorization": "action03_authorization",
            "action03_result": "action03_forced_result", "action03_audit": "action03_strict_audit",
        }.items()
    }
    city_slate_payloads = {
        name: _read(_resolve(str(row.get("path") or ""))) if recovery_row_bound(row) else {}
        for name, row in city_slate_rows.items()
    }
    city_slate_registry_ok = (
        city_slate.get("status") == "four_action_slate_passed_collection_scale_review_cpu_only"
        and city_slate.get("within_city_only") is True and city_slate.get("map_disjoint") is False
        and all(recovery_row_bound(row) for row in city_slate_rows.values())
        and city_slate_payloads["slate_audit"].get("schema")
        == "md_qd_swarm_t32_city_only_c3_g0t1_four_action_slate_audit_v1"
        and city_slate_payloads["slate_audit"].get("gate_status")
        == "pass_city_only_c3_g0t1_four_action_forced_slate"
        and city_slate_payloads["slate_audit"].get("strict_execution_and_label_chain_pass") is True
        and city_slate_payloads["slate_audit"].get("nondefault_return_difference_observed") is True
        and city_slate_payloads["authorization"].get("schema")
        == "md_qd_swarm_t32_city_only_clean_episode_c3_nondefault_forced_authorization_v1"
        and city_slate_payloads["action03_result"].get("status") == "pass_c3_forced_return"
        and city_slate_payloads["action03_audit"].get("gate_status")
        == "pass_city_only_c3_g0t1_nondefault_forced_return"
        and permission.get("c3_collection_scale_review_allowed") is True
        and permission.get("c3_collection_allowed") is False
        and permission.get("formal_training_allowed") is False
        and all(permission.get(f"city_only_clean_episode_g0t1_action{index:02d}_forced_allowed_after_long_budget_preflight") is False for index in (1, 2, 3))
    )
    city_contract = dict(registry.get("city_only_collection_contract_cityslate") or {})
    city_contract_rows = {
        name: dict(city_contract.get(key) or {}) for name, key in {
            "review": "scale_review", "contract": "collection_contract",
        }.items()
    }
    city_contract_payloads = {
        name: _read(_resolve(str(row.get("path") or ""))) if recovery_row_bound(row) else {}
        for name, row in city_contract_rows.items()
    }
    city_contract_registry_ok = (
        city_contract.get("status") == "dispatch_construction_cpu_only_authorized"
        and city_contract.get("within_city_only") is True and city_contract.get("map_disjoint") is False
        and all(recovery_row_bound(row) for row in city_contract_rows.values())
        and city_contract_payloads["review"].get("gate_status")
        == "pass_c3_city_only_collection_scale_review_dispatch_construction_allowed"
        and city_contract_payloads["contract"].get("status")
        == "city_only_collection_dispatch_construction_and_preflight_allowed_not_rollout"
        and dict(city_contract_payloads["contract"].get("permissions") or {}).get("target_manifest_generation") is True
        and dict(city_contract_payloads["contract"].get("permissions") or {}).get("collection_rollout") is False
        and permission.get("city_only_collection_dispatch_construction_allowed") is True
        and permission.get("c3_target_generation_allowed") is True
        and permission.get("c3_collection_allowed") is False
        and permission.get("formal_training_allowed") is False
    )
    city_dispatch = dict(registry.get("city_only_collection_dispatch_cityslate") or {})
    city_dispatch_rows = {
        name: dict(city_dispatch.get(key) or {})
        for name, key in {"dispatch": "dispatch", "acceptance_audit": "acceptance_audit"}.items()
    }
    city_dispatch_payloads = {
        name: _read(_resolve(str(row.get("path") or ""))) if recovery_row_bound(row) else {}
        for name, row in city_dispatch_rows.items()
    }
    city_dispatch_registry_ok = (
        city_dispatch.get("status") == "cpu_dispatch_accepted_prelaunch_gates_pending"
        and city_dispatch.get("within_city_only") is True
        and city_dispatch.get("map_disjoint") is False
        and all(recovery_row_bound(row) for row in city_dispatch_rows.values())
        and city_dispatch_payloads["dispatch"].get("schema")
        == "md_qd_swarm_t32_city_only_c3_collection_dispatch_v1"
        and city_dispatch_payloads["dispatch"].get("status")
        == "city_only_collection_dispatch_constructed_cpu_gates_pending"
        and city_dispatch_payloads["acceptance_audit"].get("schema")
        == "md_qd_swarm_t32_city_only_c3_collection_dispatch_acceptance_audit_v1"
        and city_dispatch_payloads["acceptance_audit"].get("gate_status")
        == "pass_city_only_c3_collection_dispatch_cpu_acceptance"
        and city_dispatch_payloads["acceptance_audit"].get("isaac_started") is False
        and city_dispatch_payloads["acceptance_audit"].get("long_rollout_started") is False
        and dict(city_dispatch.get("permissions") or {}).get("cpu_dispatch_accepted") is True
        and all(
            dict(city_dispatch.get("permissions") or {}).get(key) is False
            for key in ("isaac_rollout", "collection", "training", "c4", "c5", "validation64", "blind128")
        )
        and permission.get("c3_collection_allowed") is False
        and permission.get("formal_training_allowed") is False
    )
    city_fresh_discovery = dict(registry.get("city_only_c3_first_fresh_discovery") or {})
    city_fresh_rows = {
        name: dict(city_fresh_discovery.get(key) or {})
        for name, key in {
            "authorization": "authorization",
            "dispatch": "dispatch",
            "preflight": "preflight",
        }.items()
    }
    city_fresh_payloads = {
        name: _read(_resolve(str(row.get("path") or ""))) if recovery_row_bound(row) else {}
        for name, row in city_fresh_rows.items()
    }
    fresh_dispatch = city_fresh_payloads["dispatch"]
    fresh_jobs = [
        dict(row) for row in fresh_dispatch.get("jobs") or []
        if str(row.get("job_id") or "") == "city_only_c3_seed2026079701_g0t1"
    ]
    fresh_output = Path(str(fresh_jobs[0].get("output_dir") or "")).resolve() if len(fresh_jobs) == 1 else Path()
    fresh_live = fresh_output / "live_run_status.json"
    fresh_result = fresh_output / "c3_candidate_discovery_result.json"
    fresh_strict = fresh_output / "c3_collection_discovery_strict_lineage_audit_r2.json"
    fresh_live_payload = _read(fresh_live) if fresh_live.is_file() else {}
    fresh_result_payload = _read(fresh_result) if fresh_result.is_file() else {}
    fresh_strict_payload = _read(fresh_strict) if fresh_strict.is_file() else {}
    fresh_actual_completed = (
        fresh_live_payload.get("gate_status") == "matrix_row_complete"
        and fresh_live_payload.get("matrix_row_execution_ok") is True
        and int(fresh_live_payload.get("policy_update_count", -1)) == 120
        and fresh_result_payload.get("status") == "pass_c3_candidate_discovery"
        and fresh_strict_payload.get("gate_status")
        == "pass_city_only_c3_collection_discovery_strict_lineage_and_runtime_opportunity"
    )
    city_fresh_authorized = (
        city_fresh_discovery.get("status") == "preflight_passed_one_fresh_discovery_authorized"
        and not fresh_actual_completed
        and city_fresh_discovery.get("within_city_only") is True
        and city_fresh_discovery.get("map_disjoint") is False
        and all(recovery_row_bound(row) for row in city_fresh_rows.values())
        and city_fresh_payloads["authorization"].get("schema")
        == "md_qd_swarm_t32_city_only_c3_first_fresh_discovery_authorization_v1"
        and city_fresh_payloads["authorization"].get("isaac_started") is False
        and city_fresh_payloads["authorization"].get("long_rollout_started") is False
        and dict(city_fresh_payloads["authorization"].get("permissions") or {}).get(
            "one_fresh_g0t1_discovery"
        ) is True
        and all(
            dict(city_fresh_payloads["authorization"].get("permissions") or {}).get(key) is False
            for key in ("forced_actions", "g1t1", "second_seed", "collection_rollout", "c3_training", "c4", "c5", "validation64", "blind128")
        )
        and city_fresh_payloads["preflight"].get("gate_status")
        == "pass_city_only_c3_first_discovery_preflight"
        and permission.get("city_only_first_fresh_g0t1_discovery_allowed_after_preflight") is True
        and permission.get("c3_collection_allowed") is False
        and permission.get("formal_training_allowed") is False
    )
    city_fresh_completion = dict(city_fresh_discovery.get("completion_audit") or {})
    completion_payload = _read(_resolve(str(city_fresh_completion.get("path") or ""))) if recovery_row_bound(city_fresh_completion) else {}
    city_fresh_completed = (
        city_fresh_discovery.get("status") in {
            "discovery_completed_runtime_opportunity_passed_forced_v2_preflight_pending",
            "discovery_completed_action00_default_forced_authorized",
            "discovery_completed_action00_default_forced_completed",
        }
        and fresh_actual_completed
        and city_fresh_discovery.get("within_city_only") is True
        and city_fresh_discovery.get("map_disjoint") is False
        and all(recovery_row_bound(row) for row in city_fresh_rows.values())
        and recovery_row_bound(city_fresh_completion)
        and completion_payload.get("schema") == "md_qd_swarm_t32_city_only_c3_first_fresh_discovery_completion_audit_v1"
        and completion_payload.get("gate_status") == "pass_city_only_c3_first_fresh_discovery_completion_reconciled"
        and dict(completion_payload.get("discovery_result") or {}) == _binding(fresh_result)
        and dict(completion_payload.get("live_status") or {}) == _binding(fresh_live)
        and dict(completion_payload.get("strict_discovery_audit") or {}) == _binding(fresh_strict)
        and dict(city_fresh_discovery.get("permissions") or {}).get("one_fresh_g0t1_discovery") is False
        and all(
            dict(city_fresh_discovery.get("permissions") or {}).get(key) is False
            for key in ("forced_actions", "g1t1", "second_seed", "collection_rollout", "c3_training", "c4", "c5", "validation64", "blind128")
        )
        and permission.get("city_only_first_fresh_g0t1_discovery_allowed_after_preflight") is False
        and permission.get("c3_collection_allowed") is False
        and permission.get("formal_training_allowed") is False
    )
    city_fresh_discovery_registry_ok = city_fresh_authorized or city_fresh_completed
    check(
        "registry_city_only_first_fresh_discovery_completion_state_machine",
        city_fresh_discovery_registry_ok,
        {
            "declared_status": city_fresh_discovery.get("status"),
            "actual_completed": fresh_actual_completed,
            "authorized_state": city_fresh_authorized,
            "completed_state": city_fresh_completed,
            "completion_audit": city_fresh_completion,
        },
    )
    collection_first_block = dict(registry.get("city_only_c3_collection_first_block_g0t1") or {})
    collection_first_rows = {
        name: dict(collection_first_block.get(key) or {})
        for name, key in {
            "authorization": "authorization",
            "dispatch": "dispatch",
            "preflight": "preflight",
            "command_plan": "command_plan",
            "smoke_field_audit": "smoke_field_audit",
        }.items()
    }
    collection_first_payloads = {
        name: _read(_resolve(str(row.get("path") or ""))) if recovery_row_bound(row) else {}
        for name, row in collection_first_rows.items()
    }
    collection_first_dispatch = collection_first_payloads["dispatch"]
    collection_train_seeds = [
        int(seed)
        for seed in list(dict(collection_first_dispatch.get("seed_partition") or {}).get("train_city_seeds") or [])
    ]
    collection_pilot_seeds = {
        int(seed)
        for seed in list(dict(collection_first_dispatch.get("seed_partition") or {}).get("pilot_seeds_excluded") or [])
    }
    collection_first_seed = min(collection_train_seeds) if collection_train_seeds else -1
    collection_first_jobs = [
        dict(row) for row in collection_first_dispatch.get("jobs") or []
        if str(row.get("job_id") or "") == f"city_only_c3_seed{collection_first_seed}_g0t1"
    ]
    collection_first_authorized = (
        collection_first_block.get("status")
        == "preflight_passed_one_collection_first_block_discovery_authorized"
        and collection_first_block.get("within_city_only") is True
        and collection_first_block.get("map_disjoint") is False
        and len(collection_first_jobs) == 1
        and int(collection_first_jobs[0].get("base_seed", -1)) == collection_first_seed
        and collection_first_seed not in collection_pilot_seeds
        and all(recovery_row_bound(row) for row in collection_first_rows.values())
        and collection_first_payloads["authorization"].get("schema")
        == "md_qd_swarm_t32_city_only_c3_first_fresh_discovery_authorization_v1"
        and collection_first_payloads["authorization"].get("isaac_started") is False
        and collection_first_payloads["authorization"].get("long_rollout_started") is False
        and collection_first_payloads["authorization"].get("job_id")
        == f"city_only_c3_seed{collection_first_seed}_g0t1"
        and dict(collection_first_payloads["authorization"].get("permissions") or {}).get("one_fresh_g0t1_discovery") is True
        and all(
            dict(collection_first_payloads["authorization"].get("permissions") or {}).get(key) is False
            for key in ("forced_actions", "g1t1", "second_seed", "collection_rollout", "c3_training", "c4", "c5", "validation64", "blind128")
        )
        and collection_first_payloads["preflight"].get("gate_status")
        == "pass_city_only_c3_first_discovery_preflight"
        and collection_first_payloads["command_plan"].get("gate_status")
        == "pass_c3_candidate_discovery_command_only"
        and collection_first_payloads["smoke_field_audit"].get("gate_status")
        == "pass_long_budget_smoke_field_audit"
        and dict(dict(status.get("sources") or {}).get("city_only_c3_collection_first_block_g0t1_authorization") or {})
        == collection_first_rows["authorization"]
        and dict(dict(status.get("sources") or {}).get("city_only_c3_collection_first_block_g0t1_preflight") or {})
        == collection_first_rows["preflight"]
        and dict(dict(status.get("sources") or {}).get("city_only_c3_collection_first_block_g0t1_command_plan") or {})
        == collection_first_rows["command_plan"]
        and dict(dict(status.get("sources") or {}).get("city_only_c3_collection_first_block_g0t1_smoke_field_audit") or {})
        == collection_first_rows["smoke_field_audit"]
        and permission.get("city_only_collection_first_block_g0t1_discovery_allowed_after_preflight") is True
        and permission.get("c3_collection_allowed") is False
        and permission.get("formal_training_allowed") is False
    )
    collection_first_completion = dict(collection_first_block.get("completion_audit") or {})
    collection_first_result = dict(collection_first_block.get("discovery_result") or {})
    collection_first_strict = dict(collection_first_block.get("strict_discovery_audit") or {})
    collection_first_live = dict(collection_first_block.get("live_status") or {})
    collection_first_completion_payload = (
        _read(_resolve(str(collection_first_completion.get("path") or "")))
        if recovery_row_bound(collection_first_completion) else {}
    )
    collection_first_completed = (
        collection_first_block.get("status")
        == "discovery_completed_strict_forced_preflight_required"
        and collection_first_block.get("within_city_only") is True
        and collection_first_block.get("map_disjoint") is False
        and len(collection_first_jobs) == 1
        and int(collection_first_jobs[0].get("base_seed", -1)) == collection_first_seed
        and collection_first_seed not in collection_pilot_seeds
        and all(recovery_row_bound(row) for row in collection_first_rows.values())
        and recovery_row_bound(collection_first_completion)
        and recovery_row_bound(collection_first_result)
        and recovery_row_bound(collection_first_strict)
        and recovery_row_bound(collection_first_live)
        and collection_first_completion_payload.get("gate_status")
        == "pass_city_only_c3_first_fresh_discovery_completion_reconciled"
        and dict(collection_first_completion_payload.get("discovery_result") or {})
        == collection_first_result
        and dict(collection_first_completion_payload.get("strict_discovery_audit") or {})
        == collection_first_strict
        and dict(collection_first_completion_payload.get("live_status") or {})
        == collection_first_live
        and collection_first_payloads["authorization"].get("job_id")
        == f"city_only_c3_seed{collection_first_seed}_g0t1"
        and _read(_resolve(str(collection_first_result.get("path") or ""))).get("status")
        == "pass_c3_candidate_discovery"
        and _read(_resolve(str(collection_first_strict.get("path") or ""))).get("gate_status")
        == "pass_city_only_c3_collection_discovery_strict_lineage_and_runtime_opportunity"
        and dict(collection_first_block.get("permissions") or {}).get("one_fresh_g0t1_discovery") is False
        and all(
            dict(collection_first_block.get("permissions") or {}).get(key) is False
            for key in ("forced_actions", "g1t1", "second_seed", "collection_rollout", "c3_training", "c4", "c5", "validation64", "blind128")
        )
        and permission.get("city_only_collection_first_block_g0t1_discovery_allowed_after_preflight") is False
        and permission.get("c3_collection_allowed") is False
        and permission.get("formal_training_allowed") is False
        and dict(dict(status.get("sources") or {}).get("city_only_c3_collection_first_block_g0t1_completion_audit") or {})
        == collection_first_completion
    )
    collection_first_action00_authorization = dict(
        collection_first_block.get("action00_default_forced_authorization") or {}
    )
    collection_first_action00 = {
        name: dict(collection_first_block.get("action00_default_forced") or {}).get(name, {})
        for name in (
            "dispatch", "discovery_result", "discovery_strict_audit", "completion_audit", "replay_binding",
            "cpu_smoke", "source_binding", "smoke_field_audit", "long_budget_preflight", "command_plan",
        )
    }
    collection_first_action00_payloads = {
        name: _read(_resolve(str(row.get("path") or ""))) if recovery_row_bound(row) else {}
        for name, row in collection_first_action00.items()
    }
    collection_first_action00_authorized = (
        collection_first_block.get("status") == "preflight_passed_action00_default_forced_authorized"
        and collection_first_completed is False
        and recovery_row_bound(collection_first_action00_authorization)
        and all(recovery_row_bound(row) for row in collection_first_action00.values())
        and collection_first_action00_authorization.get("path")
        and _read(_resolve(str(collection_first_action00_authorization.get("path") or ""))).get("schema")
        == "md_qd_swarm_t32_city_only_c3_collection_first_block_action00_authorization_v1"
        and _read(_resolve(str(collection_first_action00_authorization.get("path") or ""))).get("status")
        == "authorized_exactly_one_action00_default_forced_replay"
        and _read(_resolve(str(collection_first_action00_authorization.get("path") or ""))).get("isaac_started") is False
        and _read(_resolve(str(collection_first_action00_authorization.get("path") or ""))).get("long_rollout_started") is False
        and collection_first_action00_payloads["smoke_field_audit"].get("gate_status")
        == "pass_city_only_c3_collection_action00_forced_smoke_field_audit"
        and collection_first_action00_payloads["long_budget_preflight"].get("gate_status")
        == "pass_city_only_c3_collection_action00_forced_long_budget_preflight"
        and collection_first_action00_payloads["source_binding"].get("gate_status")
        == "pass_city_only_c3_forced_return_v2_current_source_binding"
        and collection_first_action00_payloads["cpu_smoke"].get("gate_status")
        == "pass_city_only_c3_forced_return_v2_cpu_smoke"
        and collection_first_action00_payloads["command_plan"].get("gate_status")
        == "pass_c3_forced_return_command_only"
        and dict(collection_first_block.get("permissions") or {}).get("action00_default_forced") is True
        and all(
            dict(collection_first_block.get("permissions") or {}).get(key) is False
            for key in ("action01", "action02", "action03", "discovery", "g1t1", "second_seed", "collection_rollout", "c3_training", "c4", "c5", "validation64", "blind128")
        )
        and permission.get("city_only_collection_first_block_g0t1_action00_default_forced_allowed_after_preflight") is True
        and permission.get("c3_collection_allowed") is False
        and permission.get("formal_training_allowed") is False
        and dict(dict(status.get("sources") or {}).get("city_only_c3_collection_first_block_g0t1_action00_authorization") or {})
        == collection_first_action00_authorization
    )
    collection_first_action00_completion = dict(
        collection_first_block.get("action00_default_forced_completion") or {}
    )
    collection_first_action00_execution = dict(
        collection_first_block.get("action00_default_forced_execution") or {}
    )
    collection_first_action00_completion_payload = (
        _read(_resolve(str(collection_first_action00_completion.get("path") or "")))
        if recovery_row_bound(collection_first_action00_completion) else {}
    )
    collection_first_action00_completed = (
        collection_first_block.get("status") == "action00_default_forced_completed_authorization_consumed"
        and collection_first_block.get("within_city_only") is True
        and collection_first_block.get("map_disjoint") is False
        and len(collection_first_jobs) == 1
        and int(collection_first_jobs[0].get("base_seed", -1)) == collection_first_seed
        and collection_first_seed not in collection_pilot_seeds
        and all(recovery_row_bound(row) for row in collection_first_rows.values())
        and all(recovery_row_bound(row) for row in collection_first_action00.values())
        and recovery_row_bound(collection_first_action00_authorization)
        and recovery_row_bound(collection_first_action00_completion)
        and set(collection_first_action00_execution) == {
            "execution_plan", "runtime_log", "forced_result", "closed_loop_label"
        }
        and all(recovery_row_bound(row) for row in collection_first_action00_execution.values())
        and collection_first_action00_completion_payload.get("gate_status")
        == "pass_city_only_c3_collection_action00_default_forced_completion_reconciled"
        and dict(collection_first_action00_completion_payload.get("authorization") or {})
        == collection_first_action00_authorization
        and dict(collection_first_action00_completion_payload.get("strict_forced_audit") or {})
        == dict(status_sources.get("city_only_c3_collection_first_block_g0t1_action00_strict_audit") or {})
        and dict(collection_first_action00_completion_payload.get("execution_bindings") or {})
        == collection_first_action00_execution
        and all(value is False for value in dict(collection_first_block.get("permissions") or {}).values())
        and permission.get("city_only_collection_first_block_g0t1_discovery_allowed_after_preflight") is False
        and permission.get("city_only_collection_first_block_g0t1_action00_default_forced_allowed_after_preflight") is False
        and permission.get("c3_collection_allowed") is False
        and permission.get("formal_training_allowed") is False
        and dict(status_sources.get("city_only_c3_collection_first_block_g0t1_action00_completion") or {})
        == collection_first_action00_completion
        and dict(status_sources.get("city_only_c3_collection_first_block_g0t1_action00_execution_plan") or {})
        == collection_first_action00_execution["execution_plan"]
        and dict(status_sources.get("city_only_c3_collection_first_block_g0t1_action00_runtime_log") or {})
        == collection_first_action00_execution["runtime_log"]
        and dict(status_sources.get("city_only_c3_collection_first_block_g0t1_action00_result") or {})
        == collection_first_action00_execution["forced_result"]
        and dict(status_sources.get("city_only_c3_collection_first_block_g0t1_action00_closed_loop_label") or {})
        == collection_first_action00_execution["closed_loop_label"]
    )
    collection_first_state_ok = (
        collection_first_authorized
        or collection_first_completed
        or collection_first_action00_authorized
        or collection_first_action00_completed
    )
    check(
        "registry_city_only_collection_first_block_g0t1_state_machine",
        collection_first_state_ok,
        {"registry": collection_first_block, "seed": collection_first_seed, "authorized": collection_first_authorized, "completed": collection_first_completed, "action00_authorized": collection_first_action00_authorized, "action00_completed": collection_first_action00_completed},
    )
    collection_followup = dict(registry.get("city_only_c3_collection_followup_active_action") or {})
    collection_followup_authorization = dict(collection_followup.get("authorization") or {})
    collection_followup_bindings = dict(collection_followup.get("bindings") or {})
    collection_followup_completion = dict(collection_followup.get("completion") or {})
    collection_followup_auth_payload = (
        _read(_resolve(str(collection_followup_authorization.get("path") or "")))
        if recovery_row_bound(collection_followup_authorization) else {}
    )
    collection_followup_completion_payload = (
        _read(_resolve(str(collection_followup_completion.get("path") or "")))
        if recovery_row_bound(collection_followup_completion) else {}
    )
    collection_followup_index = int(collection_followup.get("action_index", -1))
    collection_followup_role = {1: "runtime_opportunity", 2: "runtime_opportunity", 3: "f9_hard_negative"}.get(collection_followup_index)
    collection_followup_common = (
        collection_followup.get("schema") == "md_qd_swarm_t32_city_only_c3_collection_followup_forced_action_v1"
        and collection_followup.get("within_city_only") is True
        and collection_followup.get("map_disjoint") is False
        and collection_followup_role == collection_followup.get("action_role")
        and recovery_row_bound(collection_followup_authorization)
        and set(collection_followup_bindings) == {
            "dispatch", "discovery_result", "discovery_strict_audit", "discovery_completion", "baseline_result",
            "replay_binding", "cpu_smoke", "source_binding", "long_budget_preflight", "command_plan",
        }
        and all(recovery_row_bound(dict(row)) for row in collection_followup_bindings.values())
        and collection_followup_auth_payload.get("schema")
        == "md_qd_swarm_t32_city_only_c3_collection_followup_authorization_v1"
        and dict(collection_followup_auth_payload.get("evidence_inputs") or {}) == collection_followup_bindings
        and int(dict(collection_followup_auth_payload.get("effective_execution") or {}).get("action_index", -1))
        == collection_followup_index
        and dict(collection_followup_auth_payload.get("effective_execution") or {}).get("action_role")
        == collection_followup_role
        and dict(collection_followup_auth_payload.get("effective_execution") or {}).get("replay_mode")
        == "replay_from_episode_start"
        and dict(collection_followup_auth_payload.get("effective_execution") or {}).get("snapshot_clone") is False
        and dict(collection_followup_auth_payload.get("effective_execution") or {}).get("parallelism") == 1
        and dict(collection_followup_auth_payload.get("effective_execution") or {}).get("maximum_retries") == 0
        and recovery_row_bound(dict(collection_followup_bindings.get("long_budget_preflight") or {}))
        and _read(_resolve(str(dict(collection_followup_bindings.get("long_budget_preflight") or {}).get("path") or ""))).get("gate_status")
        == "pass_city_only_c3_collection_followup_forced_long_budget_preflight"
    )
    collection_followup_prepared = (
        collection_followup_common
        and collection_followup.get("status") == "preflight_passed_one_followup_forced_authorized"
        and collection_followup_auth_payload.get("status") == "authorized_exactly_one_city_only_collection_followup_forced_replay"
        and dict(collection_followup_auth_payload.get("permissions") or {}).get("this_action_forced_replay") is True
        and dict(collection_followup.get("permissions") or {}).get("this_action_forced_replay") is True
        and permission.get("city_only_collection_followup_forced_allowed_after_preflight") is True
        and dict(status.get("current_permission") or {}) == permission
    )
    # Stage strings are checked below after c3_stage_status is derived.
    collection_followup_completed = (
        collection_followup_common
        and collection_followup.get("status") == "completed_followup_forced_authorization_consumed"
        and recovery_row_bound(collection_followup_completion)
        and collection_followup_completion_payload.get("gate_status")
        == "pass_city_only_c3_collection_followup_forced_completion_reconciled"
        and dict(collection_followup_completion_payload.get("authorization") or {}) == collection_followup_authorization
        and dict(collection_followup_completion_payload.get("execution_bindings") or {})
        == dict(collection_followup.get("execution_bindings") or {})
        and all(value is False for value in dict(collection_followup.get("permissions") or {}).values())
        and permission.get("city_only_collection_followup_forced_allowed_after_preflight") is False
        and dict(status.get("current_permission") or {}) == permission
        and dict(status_sources.get("city_only_c3_collection_followup_completion") or {}) == collection_followup_completion
        and dict(status_sources.get("city_only_c3_collection_followup_strict_audit") or {})
        == dict(dict(collection_followup.get("execution_bindings") or {}).get("strict_audit") or {})
    )
    collection_followup_valid = not collection_followup or collection_followup_prepared or collection_followup_completed
    check(
        "registry_status_city_only_collection_followup_action_bound",
        collection_followup_valid,
        {"registry": collection_followup, "prepared": collection_followup_prepared, "completed": collection_followup_completed},
    )
    city_r7_action00 = dict(registry.get("city_only_c3_r7_action00_default_forced_v2") or {})
    city_r7_rows = {
        name: dict(city_r7_action00.get(key) or {})
        for name, key in {
            "authorization": "authorization",
            "dispatch": "bindings",
        }.items()
    }
    city_r7_bindings = dict(city_r7_action00.get("bindings") or {})
    city_r7_authorization_payload = (
        _read(_resolve(str(city_r7_rows["authorization"].get("path") or "")))
        if recovery_row_bound(city_r7_rows["authorization"])
        else {}
    )
    city_r7_binding_rows_ok = all(
        recovery_row_bound(dict(row))
        for row in city_r7_bindings.values()
        if isinstance(row, dict)
    ) and {
        "dispatch", "discovery_result", "discovery_strict_audit", "completion_audit", "replay_binding",
        "cpu_smoke", "source_binding", "smoke_field_audit", "long_budget_preflight", "command_plan",
    }.issubset(city_r7_bindings)
    city_r7_common = (
        city_r7_action00.get("within_city_only") is True
        and city_r7_action00.get("map_disjoint") is False
        and recovery_row_bound(city_r7_rows["authorization"])
        and city_r7_binding_rows_ok
        and city_r7_authorization_payload.get("schema")
        == "md_qd_swarm_t32_city_only_c3_r7_action00_default_forced_authorization_v2"
        and city_r7_authorization_payload.get("status") == "authorized_exactly_one_action00_forced_replay"
        and dict(city_r7_authorization_payload.get("evidence_inputs") or {}) == city_r7_bindings
        and dict(city_r7_authorization_payload.get("permissions") or {}).get(
            "r7_seed2026079701_g0t1_action00_default_forced_replay"
        ) is True
        and all(
            dict(city_r7_authorization_payload.get("permissions") or {}).get(key) is False
            for key in ("discovery", "non_default_actions", "g1t1", "second_seed", "collection", "c3_training", "c4", "c5", "validation64", "blind128")
        )
        and int(dict(city_r7_authorization_payload.get("effective_execution") or {}).get("parallelism", -1)) == 1
        and int(dict(city_r7_authorization_payload.get("effective_execution") or {}).get("maximum_retries", -1)) == 0
    )
    city_r7_action00_authorized = (
        city_r7_common
        and city_r7_action00.get("status") == "preflight_passed_action00_default_forced_authorized"
        and dict(city_r7_action00.get("permissions") or {}).get(
            "r7_seed2026079701_g0t1_action00_default_forced_replay"
        ) is True
        and permission.get("city_only_c3_r7_seed2026079701_g0t1_action00_default_forced_allowed_after_v2_preflight") is True
        and all(
            permission.get(key) is False
            for key in ("city_only_c3_r7_seed2026079701_g0t1_nondefault_forced_allowed", "city_only_c3_r7_seed2026079701_g1t1_allowed", "city_only_c3_r7_second_seed_allowed", "c3_collection_allowed", "formal_training_allowed", "c4_allowed", "c5_allowed", "validation64_allowed", "blind128_allowed")
        )
    )
    city_r7_completion = dict(city_r7_action00.get("completion") or {})
    city_r7_execution_bindings = dict(city_r7_action00.get("execution_bindings") or {})
    city_r7_completion_payload = (
        _read(_resolve(str(city_r7_completion.get("path") or "")))
        if recovery_row_bound(city_r7_completion)
        else {}
    )
    city_r7_completion_keys = {
        "execution_plan", "runtime_log", "runtime_log_audit", "forced_result",
        "strict_forced_audit", "closed_loop_label",
    }
    city_r7_execution_rows_ok = (
        city_r7_completion_keys.issubset(city_r7_execution_bindings)
        and all(
            recovery_row_bound(dict(city_r7_execution_bindings[name]))
            for name in city_r7_completion_keys
        )
    )
    city_r7_execution_payloads = {
        name: _read(_resolve(str(city_r7_execution_bindings[name].get("path") or "")))
        for name in city_r7_completion_keys - {"runtime_log"}
    } if city_r7_execution_rows_ok else {}
    city_r7_action00_completed = (
        city_r7_common
        and city_r7_action00.get("status") == "completed_action00_default_forced_authorization_consumed"
        and recovery_row_bound(city_r7_completion)
        and city_r7_execution_rows_ok
        and city_r7_completion_payload.get("schema")
        == "md_qd_swarm_t32_city_only_c3_r7_action00_default_forced_completion_v1"
        and city_r7_completion_payload.get("gate_status")
        == "pass_city_only_c3_r7_action00_default_forced_completion_reconciled"
        and dict(city_r7_completion_payload.get("authorization") or {}) == city_r7_rows["authorization"]
        and dict(city_r7_completion_payload.get("prelaunch_bindings") or {}) == city_r7_bindings
        and dict(city_r7_completion_payload.get("execution_bindings") or {}) == city_r7_execution_bindings
        and city_r7_execution_payloads.get("execution_plan", {}).get("isaac_started") is True
        and Path(str(dict(city_r7_execution_payloads.get("execution_plan", {}).get("runtime_stdout_stderr_log") or {}).get("path") or "")).resolve()
        == _resolve(str(city_r7_execution_bindings.get("runtime_log", {}).get("path") or "")).resolve()
        and city_r7_execution_payloads.get("forced_result", {}).get("status") == "pass_c3_forced_return"
        and city_r7_execution_payloads.get("strict_forced_audit", {}).get("gate_status")
        == "pass_city_only_c3_r7_action00_default_forced_return"
        and city_r7_execution_payloads.get("runtime_log_audit", {}).get("gate_status")
        == "pass_city_only_c3_r7_action00_runtime_log_audit"
        and dict(city_r7_execution_payloads.get("runtime_log_audit", {}).get("runtime_stdout_stderr_log") or {})
        == city_r7_execution_bindings.get("runtime_log")
        and city_r7_execution_payloads.get("closed_loop_label", {}).get("closed_loop_label_training_eligible") is True
        and city_r7_execution_payloads.get("closed_loop_label", {}).get("route_executed") is True
        and city_r7_execution_payloads.get("closed_loop_label", {}).get("hidden_leakage") is False
        and float(dict(city_r7_execution_payloads.get("closed_loop_label", {}).get("return_weights") or {}).get("qd_score", -1)) == 0.0
        and float(dict(city_r7_execution_payloads.get("closed_loop_label", {}).get("return_weights") or {}).get("duplicate_coverage", -1)) == 0.0
        and all(value is False for value in dict(city_r7_action00.get("permissions") or {}).values())
        and permission.get("city_only_c3_r7_seed2026079701_g0t1_action00_default_forced_allowed_after_v2_preflight") is False
        and all(
            permission.get(key) is False
            for key in ("city_only_c3_r7_seed2026079701_g0t1_nondefault_forced_allowed", "city_only_c3_r7_seed2026079701_g1t1_allowed", "city_only_c3_r7_second_seed_allowed", "c3_collection_allowed", "formal_training_allowed", "c4_allowed", "c5_allowed", "validation64_allowed", "blind128_allowed")
        )
    )
    check(
        "registry_city_only_r7_action00_default_forced_v2_authority_bound",
        not city_r7_action00 or city_r7_action00_authorized or city_r7_action00_completed,
        {
            "registry": city_r7_action00,
            "authorization": city_r7_authorization_payload,
            "authorized_state": city_r7_action00_authorized,
            "completed_state": city_r7_action00_completed,
        },
    )
    city_r7_action01 = dict(registry.get("city_only_c3_r7_action01_opportunity_forced_v1") or {})
    city_r7_action01_authorization = dict(city_r7_action01.get("authorization") or {})
    city_r7_action01_bindings = dict(city_r7_action01.get("bindings") or {})
    city_r7_action01_auth_payload = (
        _read(_resolve(str(city_r7_action01_authorization.get("path") or "")))
        if recovery_row_bound(city_r7_action01_authorization)
        else {}
    )
    city_r7_action01_required_bindings = {
        "dispatch", "discovery_result", "discovery_strict_audit", "discovery_completion",
        "action00_completion", "replay_binding", "cpu_smoke", "source_binding",
        "smoke_field_audit", "long_preflight", "command_plan", "baseline_result",
    }
    city_r7_action01_bindings_ok = (
        city_r7_action01_required_bindings.issubset(city_r7_action01_bindings)
        and all(recovery_row_bound(dict(city_r7_action01_bindings[name])) for name in city_r7_action01_required_bindings)
    )
    city_r7_action01_command_path = _resolve(
        str(dict(city_r7_action01_bindings.get("command_plan") or {}).get("path") or "")
    )
    city_r7_action01_command = (
        _read(city_r7_action01_command_path) if city_r7_action01_bindings_ok and city_r7_action01_command_path.is_file() else {}
    )
    city_r7_action01_runtime_paths = [
        city_r7_action01_command_path.parent / name for name in (
            "c3_forced_return_execution_plan.json", "c3_forced_return_runtime_stdout_stderr.log",
            "c3_forced_return_result.json", "c3_closed_loop_label.json", "gate_decision.json",
        )
    ]
    city_r7_action01_authorized = (
        city_r7_action00_completed
        and city_r7_action01.get("status") == "preflight_passed_action01_runtime_opportunity_forced_authorized"
        and city_r7_action01.get("within_city_only") is True
        and city_r7_action01.get("map_disjoint") is False
        and recovery_row_bound(city_r7_action01_authorization)
        and city_r7_action01_bindings_ok
        and city_r7_action01_auth_payload.get("schema")
        == "md_qd_swarm_t32_city_only_c3_r7_action01_opportunity_forced_authorization_v1"
        and city_r7_action01_auth_payload.get("status")
        == "authorized_exactly_one_action01_runtime_opportunity_forced_replay"
        and dict(city_r7_action01_auth_payload.get("evidence_inputs") or {}) == city_r7_action01_bindings
        and dict(city_r7_action01_auth_payload.get("permissions") or {}).get(
            "r7_seed2026079701_g0t1_action01_runtime_opportunity_forced_replay"
        ) is True
        and all(
            dict(city_r7_action01_auth_payload.get("permissions") or {}).get(name) is False
            for name in ("discovery", "action00", "action02", "action03", "g1t1", "second_seed", "collection", "c3_training", "c4", "c5", "validation64", "blind128")
        )
        and int(dict(city_r7_action01_auth_payload.get("effective_execution") or {}).get("parallelism", -1)) == 1
        and int(dict(city_r7_action01_auth_payload.get("effective_execution") or {}).get("maximum_retries", -1)) == 0
        and int(dict(city_r7_action01_auth_payload.get("effective_execution") or {}).get("action_index", -1)) == 1
        and dict(city_r7_action01_auth_payload.get("effective_execution") or {}).get("action_role") == "runtime_opportunity"
        and city_r7_action01_command.get("command_only") is True
        and int(city_r7_action01_command.get("action_index", -1)) == 1
        and city_r7_action01_command.get("candidate_set_hash") == "5145ae677c4517b8"
        and city_r7_action01_command.get("public_state_hash") == "af5607026245d4ef"
        and not any(path.exists() for path in city_r7_action01_runtime_paths)
        and permission.get("city_only_c3_r7_seed2026079701_g0t1_action01_forced_allowed_after_preflight") is True
        and all(
            permission.get(name) is False
            for name in (
                "city_only_c3_r7_seed2026079701_g0t1_action00_default_forced_allowed_after_v2_preflight",
                "city_only_c3_r7_seed2026079701_g0t1_nondefault_forced_allowed",
                "city_only_c3_r7_seed2026079701_g1t1_allowed", "city_only_c3_r7_second_seed_allowed",
                "c3_collection_allowed", "formal_training_allowed", "c4_allowed", "c5_allowed",
                "validation64_allowed", "blind128_allowed",
            )
        )
    )
    city_r7_action01_completion = dict(city_r7_action01.get("completion") or {})
    city_r7_action01_execution = dict(city_r7_action01.get("execution_bindings") or {})
    city_r7_action01_completion_payload = (
        _read(_resolve(str(city_r7_action01_completion.get("path") or "")))
        if recovery_row_bound(city_r7_action01_completion)
        else {}
    )
    city_r7_action01_execution_keys = {
        "execution_plan", "runtime_log", "forced_result", "label", "strict_audit"
    }
    city_r7_action01_execution_ok = (
        city_r7_action01_execution_keys.issubset(city_r7_action01_execution)
        and all(recovery_row_bound(dict(city_r7_action01_execution[name])) for name in city_r7_action01_execution_keys)
    )
    city_r7_action01_execution_payloads = {
        name: _read(_resolve(str(city_r7_action01_execution[name].get("path") or "")))
        for name in city_r7_action01_execution_keys - {"runtime_log"}
    } if city_r7_action01_execution_ok else {}
    city_r7_action01_completed = (
        city_r7_action00_completed
        and city_r7_action01.get("status") == "completed_action01_runtime_opportunity_forced_authorization_consumed"
        and city_r7_action01.get("within_city_only") is True
        and city_r7_action01.get("map_disjoint") is False
        and recovery_row_bound(city_r7_action01_authorization)
        and city_r7_action01_bindings_ok and recovery_row_bound(city_r7_action01_completion)
        and city_r7_action01_execution_ok
        and city_r7_action01_completion_payload.get("schema")
        == "md_qd_swarm_t32_city_only_c3_r7_action01_opportunity_completion_v1"
        and city_r7_action01_completion_payload.get("gate_status")
        == "pass_city_only_c3_r7_action01_opportunity_completion_reconciled"
        and dict(city_r7_action01_completion_payload.get("authorization") or {}) == city_r7_action01_authorization
        and dict(city_r7_action01_completion_payload.get("prelaunch_bindings") or {}) == city_r7_action01_bindings
        and dict(city_r7_action01_completion_payload.get("execution_bindings") or {}) == city_r7_action01_execution
        and city_r7_action01_execution_payloads.get("execution_plan", {}).get("isaac_started") is True
        and city_r7_action01_execution_payloads.get("forced_result", {}).get("status") == "pass_c3_forced_return"
        and city_r7_action01_execution_payloads.get("strict_audit", {}).get("gate_status")
        == "pass_city_only_c3_r7_action01_opportunity_forced_return"
        and city_r7_action01_execution_payloads.get("strict_audit", {}).get("failure_classification")
        == "valid_runtime_opportunity_comparison"
        and city_r7_action01_execution_payloads.get("label", {}).get("closed_loop_label_training_eligible") is True
        and city_r7_action01_execution_payloads.get("label", {}).get("route_executed") is True
        and city_r7_action01_execution_payloads.get("label", {}).get("hidden_leakage") is False
        and float(dict(city_r7_action01_execution_payloads.get("label", {}).get("return_weights") or {}).get("qd_score", -1)) == 0.0
        and float(dict(city_r7_action01_execution_payloads.get("label", {}).get("return_weights") or {}).get("duplicate_coverage", -1)) == 0.0
        and all(value is False for value in dict(city_r7_action01.get("permissions") or {}).values())
        and permission.get("city_only_c3_r7_seed2026079701_g0t1_action01_forced_allowed_after_preflight") is False
        and all(
            permission.get(name) is False
            for name in (
                "city_only_c3_r7_seed2026079701_g0t1_action00_default_forced_allowed_after_v2_preflight",
                "city_only_c3_r7_seed2026079701_g0t1_nondefault_forced_allowed",
                "city_only_c3_r7_seed2026079701_g1t1_allowed", "city_only_c3_r7_second_seed_allowed",
                "c3_collection_allowed", "formal_training_allowed", "c4_allowed", "c5_allowed",
                "validation64_allowed", "blind128_allowed",
            )
        )
    )
    check(
        "registry_city_only_r7_action01_runtime_opportunity_authority_bound",
        not city_r7_action01 or city_r7_action01_authorized or city_r7_action01_completed,
        {
            "registry": city_r7_action01,
            "authorization": city_r7_action01_auth_payload,
            "command_plan": city_r7_action01_command,
            "authorized_state": city_r7_action01_authorized,
            "completed_state": city_r7_action01_completed,
        },
    )
    city_v9_registry_ok = city_v9_active_registry_ok or city_v9_completed_registry_ok
    check("registry_city_only_clean_episode_action01_authority_bound", city_v9_registry_ok, {"city_v9": city_v9, "city_slate": city_slate, "permission": permission})

    stages = dict(status.get("stage_status") or {})
    status_sources = dict(status.get("sources") or {})
    status_doc = dict(status_sources.get("active_document_authority") or {})
    status_plan = dict(status_sources.get("active_execution_authority") or {})
    check(
        "status_active_authority_bindings",
        status.get("machine_contract_sha256") == contract_hash
        and status_doc.get("sha256") == _sha(AUTHORITY)
        and status_plan.get("sha256") == _sha(ACTIVE / "00_INDEX_AND_AUTHORITY.md"),
        {"machine_contract_sha256": status.get("machine_contract_sha256")},
    )
    status_city_dispatch = dict(status_sources.get("city_only_collection_dispatch_cityslate") or {})
    status_city_dispatch_audit = dict(
        status_sources.get("city_only_collection_dispatch_acceptance_audit") or {}
    )
    check(
        "status_city_only_collection_dispatch_cpu_acceptance_bound",
        (
            not city_dispatch
            or (
                city_dispatch_registry_ok
                and status_city_dispatch == city_dispatch_rows["dispatch"]
                and status_city_dispatch_audit == city_dispatch_rows["acceptance_audit"]
            )
        ),
        {
            "registry_dispatch": city_dispatch,
            "status_dispatch": status_city_dispatch,
            "status_acceptance_audit": status_city_dispatch_audit,
        },
    )
    status_city_fresh_authorization = dict(
        status_sources.get("city_only_c3_first_fresh_discovery_authorization") or {}
    )
    status_city_fresh_preflight = dict(
        status_sources.get("city_only_c3_first_fresh_discovery_preflight") or {}
    )
    check(
        "status_city_only_first_fresh_discovery_authorization_bound",
        (
            not city_fresh_discovery
            or (
                city_fresh_discovery_registry_ok
                and status_city_fresh_authorization == city_fresh_rows["authorization"]
                and status_city_fresh_preflight == city_fresh_rows["preflight"]
            )
        ),
        {
            "registry": city_fresh_discovery,
            "status_authorization": status_city_fresh_authorization,
            "status_preflight": status_city_fresh_preflight,
        },
    )
    status_city_fresh_completion = dict(status_sources.get("city_only_c3_first_fresh_discovery_completion_audit") or {})
    status_city_fresh_result = dict(status_sources.get("city_only_c3_first_fresh_discovery_result") or {})
    status_city_fresh_strict = dict(status_sources.get("city_only_c3_first_fresh_discovery_strict_audit") or {})
    check(
        "status_city_only_first_fresh_discovery_completion_bound",
        (
            not fresh_actual_completed
            or (
                city_fresh_completed
                and status_city_fresh_completion == city_fresh_completion
                and status_city_fresh_result == _binding(fresh_result)
                and status_city_fresh_strict == _binding(fresh_strict)
            )
        ),
        {
            "actual_completed": fresh_actual_completed,
            "status_completion": status_city_fresh_completion,
            "status_result": status_city_fresh_result,
            "status_strict": status_city_fresh_strict,
        },
    )
    status_headroom = dict(status_sources.get("c3_runtime_opportunity_headroom_audit") or {})
    status_headroom_path = _resolve(str(status_headroom.get("path") or ""))
    status_headroom_bound = not pilot_runtime_negative or (
        status_headroom_path.is_file()
        and status_headroom_path.resolve() == headroom_audit_path.resolve()
        and str(status_headroom.get("sha256") or "") == _sha(status_headroom_path)
        and "zero target discovery events" in str(
            dict(stages.get("return_supervised_training") or {}).get("reason") or ""
        )
        and "c3_runtime_opportunity_headroom_audit.json" in str(
            dict(stages.get("return_supervised_training") or {}).get("reason") or ""
        )
    )
    check(
        "status_c3_runtime_headroom_diagnosis_bound",
        status_headroom_bound,
        {"status_headroom": status_headroom},
    )
    status_pilot_smoke = dict(
        status_sources.get("c3_bounded_paired_pilot_audit_contract_smoke") or {}
    )
    status_pilot_smoke_path = _resolve(str(status_pilot_smoke.get("path") or ""))
    status_pilot_smoke_bound = not pilot_runtime_negative or (
        status_pilot_smoke_path.is_file()
        and status_pilot_smoke_path.resolve() == pilot_smoke_path.resolve()
        and str(status_pilot_smoke.get("sha256") or "") == _sha(status_pilot_smoke_path)
        and "c3_bounded_paired_pilot_audit_contract_smoke.json" in str(
            dict(stages.get("return_supervised_training") or {}).get("reason") or ""
        )
    )
    check(
        "status_c3_bounded_pilot_audit_contract_smoke_bound",
        status_pilot_smoke_bound,
        {"status_pilot_smoke": status_pilot_smoke},
    )
    c3_stage_status = dict(stages.get("return_supervised_training") or {}).get("status")
    u500_preflight_pending = (
        u500_registry_status_ok
        and c3_stage_status in {U500_PREFLIGHT_STAGE, R13_STAGE}
        and dict(stages.get("city_only_clean_episode_g0t1") or {}).get("status")
        in {"u500_dispatch_constructed_single_block_preflight_pending", "r13_forced_only_continuation_authorized"}
    )
    r8_g1_entry = dict(registry.get("city_only_c3_collection_first_block_g1t1") or {})
    r8_g1_authorization = dict(r8_g1_entry.get("authorization") or {})
    r8_g1_preflight = dict(r8_g1_entry.get("preflight") or {})
    r8_g1_authorization_payload = (
        _read(_resolve(str(r8_g1_authorization.get("path") or "")))
        if recovery_row_bound(r8_g1_authorization) else {}
    )
    r8_g1_preflight_payload = (
        _read(_resolve(str(r8_g1_preflight.get("path") or "")))
        if recovery_row_bound(r8_g1_preflight) else {}
    )
    r8_g1_discovery_authorized = (
        r8_g1_entry.get("status") == "discovery_authorized_exactly_once"
        and r8_g1_entry.get("within_city_only") is True
        and r8_g1_entry.get("map_disjoint") is False
        and recovery_row_bound(r8_g1_authorization)
        and recovery_row_bound(r8_g1_preflight)
        and r8_g1_authorization_payload.get("schema") == "md_qd_swarm_t32_city_only_c3_r8_g1t1_discovery_authorization_v1"
        and r8_g1_authorization_payload.get("status") == "authorized_exactly_one_city_only_c3_r8_g1t1_discovery"
        and dict(r8_g1_authorization_payload.get("evidence_inputs") or {}).get("preflight") == r8_g1_preflight
        and dict(r8_g1_authorization_payload.get("effective_execution") or {}).get("scenario_cell_id") == "G1T1"
        and int(dict(r8_g1_authorization_payload.get("effective_execution") or {}).get("base_seed", -1)) == 2026079702
        and int(dict(r8_g1_authorization_payload.get("effective_execution") or {}).get("parallelism", -1)) == 1
        and int(dict(r8_g1_authorization_payload.get("effective_execution") or {}).get("retries", -1)) == 0
        and dict(r8_g1_authorization_payload.get("permissions") or {}).get("this_g1t1_discovery") is True
        and all(value is False for key, value in dict(r8_g1_authorization_payload.get("permissions") or {}).items() if key != "this_g1t1_discovery")
        and r8_g1_preflight_payload.get("gate_status") == "pass_city_only_c3_r8_g1t1_discovery_preflight"
        and r8_g1_preflight_payload.get("isaac_started") is False
        and r8_g1_preflight_payload.get("long_rollout_started") is False
        and c3_stage_status == "city_only_r8_g1t1_discovery_authorized"
        and permission.get("city_only_collection_first_block_g1t1_discovery_allowed_after_preflight") is True
        and permission.get("c3_collection_allowed") is False
        and permission.get("formal_training_allowed") is False
        and permission.get("c4_allowed") is False
        and permission.get("c5_allowed") is False
        and permission.get("validation64_allowed") is False
        and permission.get("blind128_allowed") is False
    )
    r8_g1_completion = dict(r8_g1_entry.get("completion") or {})
    r8_g1_strict_audit = dict(r8_g1_entry.get("strict_discovery_audit") or {})
    r8_g1_result = dict(r8_g1_entry.get("discovery_result") or {})
    r8_g1_completion_payload = (
        _read(_resolve(str(r8_g1_completion.get("path") or "")))
        if recovery_row_bound(r8_g1_completion) else {}
    )
    r8_g1_strict_payload = (
        _read(_resolve(str(r8_g1_strict_audit.get("path") or "")))
        if recovery_row_bound(r8_g1_strict_audit) else {}
    )
    r8_g1_discovery_completed = (
        r8_g1_entry.get("status") == "discovery_completed_authorization_consumed"
        and r8_g1_entry.get("within_city_only") is True
        and r8_g1_entry.get("map_disjoint") is False
        and recovery_row_bound(r8_g1_completion)
        and recovery_row_bound(r8_g1_strict_audit)
        and recovery_row_bound(r8_g1_result)
        and r8_g1_completion_payload.get("gate_status") == "pass_city_only_c3_r8_g1t1_discovery_completion_reconciled"
        and r8_g1_strict_payload.get("gate_status") == "pass_city_only_c3_collection_discovery_strict_lineage_and_runtime_opportunity"
        and dict(r8_g1_completion_payload.get("strict_audit") or {}) == r8_g1_strict_audit
        and dict(r8_g1_completion_payload.get("discovery_result") or {}) == r8_g1_result
        and all(value is False for value in dict(r8_g1_entry.get("permissions") or {}).values())
        and c3_stage_status == "city_only_r8_g1t1_discovery_completed_action00_preflight_required"
        and permission.get("city_only_collection_first_block_g1t1_discovery_allowed_after_preflight") is False
        and permission.get("city_only_collection_first_block_g1t1_action00_default_forced_allowed_after_preflight") is False
        and permission.get("c3_collection_allowed") is False
        and permission.get("formal_training_allowed") is False
        and permission.get("c4_allowed") is False
        and permission.get("c5_allowed") is False
        and permission.get("validation64_allowed") is False
        and permission.get("blind128_allowed") is False
    )
    r8_g1_action00_preflight = dict(r8_g1_entry.get("action00_preflight") or {})
    r8_g1_action00_authorization = dict(r8_g1_entry.get("action00_authorization") or {})
    r8_g1_action00_preflight_payload = (
        _read(_resolve(str(r8_g1_action00_preflight.get("path") or "")))
        if recovery_row_bound(r8_g1_action00_preflight) else {}
    )
    r8_g1_action00_authorization_payload = (
        _read(_resolve(str(r8_g1_action00_authorization.get("path") or "")))
        if recovery_row_bound(r8_g1_action00_authorization) else {}
    )
    r8_g1_action00_authorized = (
        r8_g1_entry.get("status") == "action00_default_forced_authorized_exactly_once"
        and recovery_row_bound(r8_g1_action00_preflight)
        and recovery_row_bound(r8_g1_action00_authorization)
        and r8_g1_action00_preflight_payload.get("gate_status") == "pass_city_only_c3_r8_g1t1_action00_default_preflight"
        and r8_g1_action00_preflight_payload.get("isaac_started") is False
        and r8_g1_action00_preflight_payload.get("long_rollout_started") is False
        and r8_g1_action00_authorization_payload.get("schema") == "md_qd_swarm_t32_city_only_c3_r8_g1t1_action00_authorization_v1"
        and r8_g1_action00_authorization_payload.get("status") == "authorized_exactly_one_city_only_c3_r8_g1t1_action00_default_replay"
        and dict(r8_g1_action00_authorization_payload.get("evidence_inputs") or {}).get("preflight") == r8_g1_action00_preflight
        and int(dict(r8_g1_action00_authorization_payload.get("effective_execution") or {}).get("action_index", -1)) == 0
        and dict(r8_g1_action00_authorization_payload.get("effective_execution") or {}).get("scenario_cell_id") == "G1T1"
        and int(dict(r8_g1_action00_authorization_payload.get("effective_execution") or {}).get("base_seed", -1)) == 2026079702
        and int(dict(r8_g1_action00_authorization_payload.get("effective_execution") or {}).get("parallelism", -1)) == 1
        and int(dict(r8_g1_action00_authorization_payload.get("effective_execution") or {}).get("retries", -1)) == 0
        and dict(r8_g1_action00_authorization_payload.get("permissions") or {}).get("this_action00_default_replay") is True
        and all(value is False for key, value in dict(r8_g1_action00_authorization_payload.get("permissions") or {}).items() if key != "this_action00_default_replay")
        and c3_stage_status == "city_only_r8_g1t1_action00_default_forced_authorized"
        and permission.get("city_only_collection_first_block_g1t1_discovery_allowed_after_preflight") is False
        and permission.get("city_only_collection_first_block_g1t1_action00_default_forced_allowed_after_preflight") is True
        and permission.get("c3_collection_allowed") is False
        and permission.get("formal_training_allowed") is False
        and permission.get("c4_allowed") is False
        and permission.get("c5_allowed") is False
        and permission.get("validation64_allowed") is False
        and permission.get("blind128_allowed") is False
    )
    r8_g1_action00_completion = dict(r8_g1_entry.get("action00_completion") or {})
    r8_g1_action00_strict = dict(r8_g1_entry.get("action00_strict_audit") or {})
    r8_g1_action00_result = dict(r8_g1_entry.get("action00_forced_result") or {})
    r8_g1_action00_completion_payload = (
        _read(_resolve(str(r8_g1_action00_completion.get("path") or "")))
        if recovery_row_bound(r8_g1_action00_completion) else {}
    )
    r8_g1_action00_strict_payload = (
        _read(_resolve(str(r8_g1_action00_strict.get("path") or "")))
        if recovery_row_bound(r8_g1_action00_strict) else {}
    )
    r8_g1_action00_completed = (
        r8_g1_entry.get("status") == "action00_default_forced_completed_authorization_consumed"
        and recovery_row_bound(r8_g1_action00_completion)
        and recovery_row_bound(r8_g1_action00_strict)
        and recovery_row_bound(r8_g1_action00_result)
        and r8_g1_action00_completion_payload.get("gate_status") == "pass_city_only_c3_r8_g1t1_action00_default_completion_reconciled"
        and r8_g1_action00_strict_payload.get("gate_status") == "pass_city_only_c3_r8_g1t1_action00_default_forced_return"
        and dict(r8_g1_action00_completion_payload.get("strict_audit") or {}) == r8_g1_action00_strict
        and all(value is False for value in dict(r8_g1_entry.get("permissions") or {}).values())
        and c3_stage_status == "city_only_r8_g1t1_action00_default_forced_completed_action01_preflight_required"
        and permission.get("city_only_collection_first_block_g1t1_action00_default_forced_allowed_after_preflight") is False
        and permission.get("city_only_collection_followup_forced_allowed_after_preflight") is False
        and permission.get("c3_collection_allowed") is False
        and permission.get("formal_training_allowed") is False
        and permission.get("c4_allowed") is False
        and permission.get("c5_allowed") is False
    )
    r8_g1_followup_active = (
        collection_followup.get("job_id") == "city_only_c3_seed2026079702_g1t1"
        and (collection_followup_prepared or collection_followup_completed)
        and c3_stage_status in {
            "city_only_collection_followup_action_authorized",
            "city_only_collection_followup_action_completed_next_action_preflight_required",
        }
    )
    r8_paired = dict(registry.get("city_only_c3_r8_paired_pilot_v1") or {})
    r8_paired_audit = dict(r8_paired.get("paired_pilot_audit") or {})
    r8_paired_payload = (
        _read(_resolve(str(r8_paired_audit.get("path") or "")))
        if recovery_row_bound(r8_paired_audit)
        else {}
    )
    r8_paired_pilot_passed = (
        r8_paired.get("status") == "passed_new_collection_block_preflight_required"
        and r8_paired.get("within_city_only") is True
        and r8_paired.get("map_disjoint") is False
        and recovery_row_bound(r8_paired_audit)
        and r8_paired_payload.get("schema")
        == "md_qd_swarm_t32_city_only_c3_r8_paired_pilot_audit_v1"
        and r8_paired_payload.get("gate_status")
        == "pass_city_only_c3_r8_paired_pilot_collection_block_preflight_only"
        and r8_paired_payload.get("strict_execution_and_label_chain_pass") is True
        and r8_paired_payload.get("nondefault_return_difference_observed") is True
        and dict(status_sources.get("city_only_c3_r8_paired_pilot_audit") or {})
        == r8_paired_audit
        and c3_stage_status in {
            "city_only_r8_paired_pilot_passed_new_collection_block_preflight_required",
            U500_PREFLIGHT_STAGE,
            R13_STAGE,
        }
        and permission.get("city_only_c3_r8_next_collection_block_preflight_allowed") is True
        and permission.get("c3_collection_allowed") is False
        and permission.get("formal_training_allowed") is False
        and permission.get("c4_allowed") is False
        and permission.get("c5_allowed") is False
    )
    c3_status_matches_registry = (
        u500_preflight_pending
        or r14_active_ok
        or (pilot_ready and c3_stage_status == "ready_for_bounded_c3_collection_pilot")
        or (
            pilot_runtime_negative
            and c3_stage_status
            in {
                "blocked_bounded_c3_pilot_runtime_opportunity_failure",
                "rivermark_city_recovery_preflight_pending",
                "rivermark_city_recovery_single_lane_discovery_ready",
                "rivermark_city_recovery_v10_single_lane_discovery_ready",
            }
        )
        or (
            recovery_pilot_passed
            and c3_stage_status
            == "rivermark_city_recovery_v10_bounded_paired_pilot_passed_collection_scale_review_required"
            and dict(stages.get("rivermark_city_recovery") or {}).get("status")
            == "v10_bounded_paired_pilot_passed_collection_scale_review_required"
            and permission.get("c3_collection_scale_review_allowed") is True
            and permission.get("c3_collection_allowed") is False
        )
        or (
            city_v7_registry_ok
            and c3_stage_status == "city_only_clean_episode_g0t1_discovery_authorized"
            and dict(stages.get("city_only_clean_episode_g0t1") or {}).get("status")
            == "preflight_passed_one_discovery_authorized"
            and permission.get("city_only_clean_episode_g0t1_discovery_allowed_after_long_budget_preflight")
            is True
            and permission.get("c3_collection_allowed") is False
        )
        or (
            city_v7_registry_ok
            and city_v8_registry_ok
            and c3_stage_status == "city_only_clean_episode_g0t1_default_forced_authorized"
            and dict(stages.get("city_only_clean_episode_g0t1") or {}).get("status")
            == "discovery_passed_default_forced_authorized"
            and permission.get("city_only_clean_episode_g0t1_discovery_allowed_after_long_budget_preflight")
            is False
            and permission.get("city_only_clean_episode_g0t1_default_forced_allowed_after_long_budget_preflight")
            is True
            and permission.get("c3_collection_allowed") is False
        )
        or (
            city_v7_registry_ok and city_v8_registry_ok and city_v9_registry_ok
            and c3_stage_status in {"city_only_clean_episode_g0t1_action01_forced_authorized", "city_only_clean_episode_g0t1_action02_forced_authorized", "city_only_clean_episode_g0t1_action03_forced_authorized"}
            and dict(stages.get("city_only_clean_episode_g0t1") or {}).get("status") in {"default_completed_action01_authorized", "default_completed_action02_authorized", "default_completed_action03_authorized"}
            and permission.get(f"city_only_clean_episode_g0t1_action{int(city_v9.get('action_index', -1)):02d}_forced_allowed_after_long_budget_preflight") is True
            and permission.get("c3_collection_allowed") is False
        )
        or (
            city_v7_registry_ok and city_v8_registry_ok and city_v9_completed_registry_ok
            and city_slate_registry_ok
            and c3_stage_status == "city_only_clean_episode_g0t1_four_action_slate_passed_collection_scale_review_cpu_only"
            and dict(stages.get("city_only_clean_episode_g0t1") or {}).get("status")
            == "four_action_slate_passed_collection_scale_review_cpu_only"
            and permission.get("c3_collection_scale_review_allowed") is True
            and permission.get("c3_collection_allowed") is False
            and permission.get("formal_training_allowed") is False
        )
        or (
            city_v7_registry_ok and city_v8_registry_ok and city_v9_completed_registry_ok
            and city_slate_registry_ok and city_contract_registry_ok
            and c3_stage_status == "city_only_collection_dispatch_construction_cpu_only_authorized"
            and dict(stages.get("city_only_clean_episode_g0t1") or {}).get("status")
            == "collection_dispatch_construction_cpu_only_authorized"
            and permission.get("city_only_collection_dispatch_construction_allowed") is True
            and permission.get("c3_target_generation_allowed") is True
            and permission.get("c3_collection_allowed") is False
            and permission.get("formal_training_allowed") is False
        )
        or (
            city_v7_registry_ok and city_v8_registry_ok and city_v9_completed_registry_ok
            and city_slate_registry_ok and city_contract_registry_ok and city_dispatch_registry_ok
            and c3_stage_status == "city_only_collection_dispatch_cpu_accepted_prelaunch_gates_pending"
            and dict(stages.get("city_only_clean_episode_g0t1") or {}).get("status")
            == "collection_dispatch_cpu_accepted_prelaunch_gates_pending"
            and permission.get("c3_collection_allowed") is False
            and permission.get("formal_training_allowed") is False
        )
        or (
            city_v7_registry_ok and city_v8_registry_ok and city_v9_completed_registry_ok
            and city_slate_registry_ok and city_contract_registry_ok and city_dispatch_registry_ok
            and collection_first_authorized
            and c3_stage_status == "city_only_collection_first_block_g0t1_discovery_authorized"
            and dict(stages.get("city_only_collection_first_block_g0t1") or {}).get("status")
            == "preflight_passed_one_collection_first_block_discovery_authorized"
            and permission.get("city_only_collection_first_block_g0t1_discovery_allowed_after_preflight") is True
            and permission.get("c3_collection_allowed") is False
            and permission.get("formal_training_allowed") is False
        )
        or (
            city_v7_registry_ok and city_v8_registry_ok and city_v9_completed_registry_ok
            and city_slate_registry_ok and city_contract_registry_ok and city_dispatch_registry_ok
            and collection_first_completed
            and c3_stage_status == "city_only_collection_first_block_g0t1_discovery_completed_forced_preflight_required"
            and dict(stages.get("city_only_collection_first_block_g0t1") or {}).get("status")
            == "discovery_completed_strict_forced_preflight_required"
            and permission.get("city_only_collection_first_block_g0t1_discovery_allowed_after_preflight") is False
            and permission.get("c3_collection_allowed") is False
            and permission.get("formal_training_allowed") is False
        )
        or (
            city_v7_registry_ok and city_v8_registry_ok and city_v9_completed_registry_ok
            and city_slate_registry_ok and city_contract_registry_ok and city_dispatch_registry_ok
            and collection_first_action00_authorized
            and c3_stage_status == "city_only_collection_first_block_g0t1_action00_default_forced_authorized"
            and dict(stages.get("city_only_collection_first_block_g0t1") or {}).get("status")
            == "preflight_passed_action00_default_forced_authorized"
            and permission.get("city_only_collection_first_block_g0t1_discovery_allowed_after_preflight") is False
            and permission.get("city_only_collection_first_block_g0t1_action00_default_forced_allowed_after_preflight") is True
            and permission.get("c3_collection_allowed") is False
            and permission.get("formal_training_allowed") is False
        )
        or (
            city_v7_registry_ok and city_v8_registry_ok and city_v9_completed_registry_ok
            and city_slate_registry_ok and city_contract_registry_ok and city_dispatch_registry_ok
            and collection_first_action00_completed
            and c3_stage_status
            == "city_only_collection_first_block_g0t1_action00_default_forced_completed_action01_preflight_required"
            and dict(stages.get("city_only_collection_first_block_g0t1") or {}).get("status")
            == "action00_default_forced_completed_authorization_consumed"
            and permission.get("city_only_collection_first_block_g0t1_discovery_allowed_after_preflight") is False
            and permission.get("city_only_collection_first_block_g0t1_action00_default_forced_allowed_after_preflight") is False
            and permission.get("c3_collection_allowed") is False
            and permission.get("formal_training_allowed") is False
        )
        or (
            collection_followup_prepared
            and c3_stage_status == "city_only_collection_followup_action_authorized"
            and permission.get("c3_collection_allowed") is False
            and permission.get("formal_training_allowed") is False
        )
        or (
            collection_followup_completed
            and c3_stage_status == "city_only_collection_followup_action_completed_next_action_preflight_required"
            and permission.get("c3_collection_allowed") is False
            and permission.get("formal_training_allowed") is False
        )
        or r8_g1_discovery_authorized
        or r8_g1_discovery_completed
        or r8_g1_action00_authorized
        or r8_g1_action00_completed
        or r8_paired_pilot_passed
        or (
            city_v7_registry_ok and city_fresh_completed and city_r7_action00_authorized
            and c3_stage_status == "city_only_r7_seed2026079701_g0t1_action00_default_forced_authorized"
            and dict(stages.get("city_only_clean_episode_g0t1") or {}).get("status")
            == "discovery_completed_action00_default_forced_authorized"
            and permission.get("city_only_first_fresh_g0t1_discovery_allowed_after_preflight") is False
            and permission.get("city_only_c3_r7_seed2026079701_g0t1_action00_default_forced_allowed_after_v2_preflight") is True
            and permission.get("c3_collection_allowed") is False
            and permission.get("formal_training_allowed") is False
        )
        or (
            city_v7_registry_ok and city_fresh_completed and city_r7_action00_completed
            and c3_stage_status == "city_only_r7_seed2026079701_g0t1_action00_default_forced_completed"
            and dict(stages.get("city_only_clean_episode_g0t1") or {}).get("status")
            == "discovery_completed_action00_default_forced_completed"
            and permission.get("city_only_first_fresh_g0t1_discovery_allowed_after_preflight") is False
            and permission.get("city_only_c3_r7_seed2026079701_g0t1_action00_default_forced_allowed_after_v2_preflight") is False
            and permission.get("c3_collection_allowed") is False
            and permission.get("formal_training_allowed") is False
            and permission.get("c4_allowed") is False
            and permission.get("c5_allowed") is False
        )
        or (
            city_v7_registry_ok and city_fresh_completed and city_r7_action00_completed
            and city_r7_action01_authorized
            and c3_stage_status == "city_only_r7_seed2026079701_g0t1_action01_runtime_opportunity_forced_authorized"
            and dict(stages.get("city_only_clean_episode_g0t1") or {}).get("status")
            == "discovery_completed_action00_completed_action01_authorized"
            and permission.get("city_only_first_fresh_g0t1_discovery_allowed_after_preflight") is False
            and permission.get("city_only_c3_r7_seed2026079701_g0t1_action00_default_forced_allowed_after_v2_preflight") is False
            and permission.get("city_only_c3_r7_seed2026079701_g0t1_action01_forced_allowed_after_preflight") is True
            and permission.get("c3_collection_allowed") is False
            and permission.get("formal_training_allowed") is False
            and permission.get("c4_allowed") is False
            and permission.get("c5_allowed") is False
        )
        or (
            city_v7_registry_ok and city_fresh_completed and city_r7_action00_completed
            and city_r7_action01_completed
            and c3_stage_status == "city_only_r7_seed2026079701_g0t1_action01_runtime_opportunity_forced_completed"
            and dict(stages.get("city_only_clean_episode_g0t1") or {}).get("status")
            == "discovery_completed_action00_completed_action01_completed"
            and permission.get("city_only_first_fresh_g0t1_discovery_allowed_after_preflight") is False
            and permission.get("city_only_c3_r7_seed2026079701_g0t1_action00_default_forced_allowed_after_v2_preflight") is False
            and permission.get("city_only_c3_r7_seed2026079701_g0t1_action01_forced_allowed_after_preflight") is False
            and permission.get("c3_collection_allowed") is False
            and permission.get("formal_training_allowed") is False
            and permission.get("c4_allowed") is False
            and permission.get("c5_allowed") is False
        )
        or (
            city_v7_registry_ok and city_v8_registry_ok and city_v9_completed_registry_ok
            and city_slate_registry_ok and city_contract_registry_ok and city_dispatch_registry_ok
            and city_fresh_discovery_registry_ok
            and c3_stage_status == "city_only_first_fresh_g0t1_discovery_authorized"
            and dict(stages.get("city_only_clean_episode_g0t1") or {}).get("status")
            == "preflight_passed_one_fresh_discovery_authorized"
            and permission.get("city_only_first_fresh_g0t1_discovery_allowed_after_preflight") is True
            and permission.get("c3_collection_allowed") is False
            and permission.get("formal_training_allowed") is False
        )
        or (
            city_v7_registry_ok and city_v8_registry_ok and city_v9_completed_registry_ok
            and city_slate_registry_ok and city_contract_registry_ok and city_dispatch_registry_ok
            and city_fresh_completed
            and c3_stage_status == "city_only_first_fresh_g0t1_discovery_completed_forced_v2_preflight_pending"
            and dict(stages.get("city_only_clean_episode_g0t1") or {}).get("status")
            == "discovery_completed_runtime_opportunity_passed_forced_v2_preflight_pending"
            and permission.get("city_only_first_fresh_g0t1_discovery_allowed_after_preflight") is False
            and permission.get("c3_collection_allowed") is False
            and permission.get("formal_training_allowed") is False
        )
        or (
            c3_stage_status in {
                "city_only_r7_seed2026079701_g0t1_action02_forced_authorized",
                "city_only_r7_seed2026079701_g0t1_action02_forced_completed",
                "city_only_r7_seed2026079701_g0t1_action03_forced_authorized",
                "city_only_r7_seed2026079701_g0t1_action03_forced_completed",
                "blocked_city_only_r7_seed2026079701_g0t1_action02_prelaunch_parameter_bridge_failure",
                "city_only_r7_action02_prelaunch_recovery_authorized",
                "city_only_r7_action02_prelaunch_recovery_completed",
                "city_only_r7_action03_followup_authorized",
                "city_only_r7_g0t1_four_action_slate_pending_audit",
                "city_only_r7_g0t1_four_action_slate_passed_g1t1_authorization_required",
                "city_only_r7_g1t1_discovery_authorized_after_cpu_preflight",
                "city_only_r7_g1t1_discovery_completed_action00_authorization_required",
                "city_only_r7_g1t1_action00_default_forced_authorized",
                "city_only_r7_g1t1_action00_default_forced_completed",
                "city_only_r7_g1t1_action01_runtime_opportunity_forced_authorized",
                "city_only_r7_g1t1_action01_runtime_opportunity_forced_completed",
                "city_only_r7_g1t1_action02_runtime_opportunity_forced_authorized",
                "city_only_r7_g1t1_action02_runtime_opportunity_forced_completed",
                "city_only_r7_g1t1_action03_f9_hard_negative_forced_authorized",
                "city_only_r7_g1t1_action03_f9_hard_negative_forced_completed",
                "city_only_r7_g1t1_four_action_slate_passed_collection_scale_review_required",
                "city_only_collection_dispatch_cpu_accepted_prelaunch_gates_pending",
                "city_only_collection_first_block_g0t1_discovery_authorized",
            }
            and dict(status.get("current_permission") or {}) == permission
            and permission.get("city_only_c3_r7_seed2026079701_g0t1_action00_default_forced_allowed_after_v2_preflight") is False
            and permission.get("city_only_c3_r7_seed2026079701_g0t1_action01_forced_allowed_after_preflight") is False
            and permission.get("city_only_c3_r7_seed2026079701_g1t1_allowed") is False
            and permission.get("c3_collection_allowed") is False
            and permission.get("formal_training_allowed") is False
            and permission.get("c4_allowed") is False
            and permission.get("c5_allowed") is False
        )
    )
    check(
        "status_scene_and_c3_bounded_pilot_gate_consistent",
        dict(stages.get("rivermark_layout_family") or {}).get("status")
        == "pass_phase0_l0_l5_physical_video_c3_scene_ready"
        and c3_status_matches_registry
        and dict(stages.get("actor_critic_training") or {}).get("status") == "blocked"
        and str(dict(stages.get("online_qd_closure") or {}).get("status") or "").startswith("blocked"),
        {
            "scene": stages.get("rivermark_layout_family"),
            "c3": stages.get("return_supervised_training"),
            "c4": stages.get("actor_critic_training"),
            "c5": stages.get("online_qd_closure"),
        },
    )
    check(
        "registry_status_city_only_r8_g1t1_discovery_authority_bound",
        r14_active_ok or r8_g1_discovery_authorized or r8_g1_discovery_completed or r8_g1_action00_authorized or r8_g1_action00_completed or r8_g1_followup_active or r8_paired_pilot_passed,
        {
            "registry": r8_g1_entry,
            "authorization": r8_g1_authorization_payload,
            "preflight": r8_g1_preflight_payload,
            "completion": r8_g1_completion_payload,
            "strict_audit": r8_g1_strict_payload,
            "action00_preflight": r8_g1_action00_preflight_payload,
            "action00_authorization": r8_g1_action00_authorization_payload,
            "action00_completion": r8_g1_action00_completion_payload,
            "action00_strict_audit": r8_g1_action00_strict_payload,
            "followup_active": r8_g1_followup_active,
            "r8_paired_pilot": r8_paired_pilot_passed,
            "r8_paired_audit": r8_paired_payload,
        },
    )
    status_r7_auth = dict(status_sources.get("city_only_c3_r7_action00_default_forced_authorization") or {})
    status_r7_smoke = dict(status_sources.get("city_only_c3_r7_action00_default_forced_smoke_field_audit") or {})
    status_r7_preflight = dict(status_sources.get("city_only_c3_r7_action00_default_forced_long_budget_preflight") or {})
    status_r7_plan = dict(status_sources.get("city_only_c3_r7_action00_default_forced_command_plan") or {})
    status_r7_completion = dict(status_sources.get("city_only_c3_r7_action00_default_forced_completion") or {})
    status_r7_execution = {
        "execution_plan": dict(status_sources.get("city_only_c3_r7_action00_default_forced_execution_plan") or {}),
        "runtime_log": dict(status_sources.get("city_only_c3_r7_action00_default_forced_runtime_log") or {}),
        "runtime_log_audit": dict(status_sources.get("city_only_c3_r7_action00_default_forced_runtime_log_audit") or {}),
        "forced_result": dict(status_sources.get("city_only_c3_r7_action00_default_forced_result") or {}),
        "strict_forced_audit": dict(status_sources.get("city_only_c3_r7_action00_default_forced_strict_audit") or {}),
        "closed_loop_label": dict(status_sources.get("city_only_c3_r7_action00_default_forced_closed_loop_label") or {}),
    }
    status_r7_authority_ok = (
        not city_r7_action00
        or (
            status_r7_auth == city_r7_rows["authorization"]
            and status_r7_smoke == city_r7_bindings["smoke_field_audit"]
            and status_r7_preflight == city_r7_bindings["long_budget_preflight"]
            and status_r7_plan == city_r7_bindings["command_plan"]
            and (
                city_r7_action00_authorized
                or (
                    city_r7_action00_completed
                    and status_r7_completion == city_r7_completion
                    and status_r7_execution == city_r7_execution_bindings
                )
            )
        )
    )
    check(
        "status_city_only_r7_action00_default_forced_v2_authority_bound",
        status_r7_authority_ok,
        {
            "authorization": status_r7_auth,
            "smoke": status_r7_smoke,
            "preflight": status_r7_preflight,
            "plan": status_r7_plan,
            "completion": status_r7_completion,
            "execution": status_r7_execution,
        },
    )
    status_r7_action01 = {
        "authorization": dict(status_sources.get("city_only_c3_r7_action01_opportunity_authorization") or {}),
        "replay_binding": dict(status_sources.get("city_only_c3_r7_action01_opportunity_replay_binding") or {}),
        "cpu_smoke": dict(status_sources.get("city_only_c3_r7_action01_opportunity_cpu_smoke") or {}),
        "source_binding": dict(status_sources.get("city_only_c3_r7_action01_opportunity_source_binding") or {}),
        "smoke_field_audit": dict(status_sources.get("city_only_c3_r7_action01_opportunity_smoke_field_audit") or {}),
        "long_preflight": dict(status_sources.get("city_only_c3_r7_action01_opportunity_long_budget_preflight") or {}),
        "command_plan": dict(status_sources.get("city_only_c3_r7_action01_opportunity_command_plan") or {}),
        "baseline_result": dict(status_sources.get("city_only_c3_r7_action01_opportunity_default_baseline") or {}),
        "completion": dict(status_sources.get("city_only_c3_r7_action01_opportunity_completion") or {}),
        "execution_plan": dict(status_sources.get("city_only_c3_r7_action01_opportunity_execution_plan") or {}),
        "runtime_log": dict(status_sources.get("city_only_c3_r7_action01_opportunity_runtime_log") or {}),
        "forced_result": dict(status_sources.get("city_only_c3_r7_action01_opportunity_forced_result") or {}),
        "strict_audit": dict(status_sources.get("city_only_c3_r7_action01_opportunity_strict_audit") or {}),
        "label": dict(status_sources.get("city_only_c3_r7_action01_opportunity_closed_loop_label") or {}),
    }
    status_r7_action01_ok = (
        not city_r7_action01
        or (
            (city_r7_action01_authorized or city_r7_action01_completed)
            and status_r7_action01["authorization"] == city_r7_action01_authorization
            and status_r7_action01["replay_binding"] == city_r7_action01_bindings["replay_binding"]
            and status_r7_action01["cpu_smoke"] == city_r7_action01_bindings["cpu_smoke"]
            and status_r7_action01["source_binding"] == city_r7_action01_bindings["source_binding"]
            and status_r7_action01["smoke_field_audit"] == city_r7_action01_bindings["smoke_field_audit"]
            and status_r7_action01["long_preflight"] == city_r7_action01_bindings["long_preflight"]
            and status_r7_action01["command_plan"] == city_r7_action01_bindings["command_plan"]
            and status_r7_action01["baseline_result"] == city_r7_action01_bindings["baseline_result"]
            and (
                city_r7_action01_authorized
                or (
                    city_r7_action01_completed
                    and status_r7_action01["completion"] == city_r7_action01_completion
                    and status_r7_action01["execution_plan"] == city_r7_action01_execution["execution_plan"]
                    and status_r7_action01["runtime_log"] == city_r7_action01_execution["runtime_log"]
                    and status_r7_action01["forced_result"] == city_r7_action01_execution["forced_result"]
                    and status_r7_action01["strict_audit"] == city_r7_action01_execution["strict_audit"]
                    and status_r7_action01["label"] == city_r7_action01_execution["label"]
                )
            )
        )
    )
    check(
        "status_city_only_r7_action01_runtime_opportunity_authority_bound",
        status_r7_action01_ok,
        status_r7_action01,
    )

    def audit_r7_followup(index: int, predecessor_completed: bool) -> dict[str, Any]:
        """Validate the exact one-action authority surface for r7 actions 02/03."""
        tag = f"action{index:02d}"
        role = "runtime_opportunity" if index == 2 else "f9_hard_negative"
        entry = dict(registry.get(f"city_only_c3_r7_{tag}_followup_forced_v1") or {})
        if not entry:
            return {"present": False, "authorized": False, "completed": False, "valid": True}
        authorization = dict(entry.get("authorization") or {})
        bindings = dict(entry.get("bindings") or {})
        authorization_payload = (
            _read(_resolve(str(authorization.get("path") or "")))
            if recovery_row_bound(authorization)
            else {}
        )
        required_bindings = {
            "dispatch", "discovery_result", "discovery_strict_audit", "previous_completion",
            "action00_baseline", "replay_binding", "cpu_smoke", "source_binding",
            "command_plan", "smoke_field_audit", "long_preflight",
        }
        bindings_ok = required_bindings.issubset(bindings) and all(
            recovery_row_bound(dict(bindings[name])) for name in required_bindings
        )
        command_path = _resolve(str(dict(bindings.get("command_plan") or {}).get("path") or ""))
        command = _read(command_path) if bindings_ok and command_path.is_file() else {}
        action_dir = command_path.parent
        execution_paths = {
            "execution_plan": action_dir / "c3_forced_return_execution_plan.json",
            "runtime_log": action_dir / "c3_forced_return_runtime_stdout_stderr.log",
            "gate_decision": action_dir / "gate_decision.json",
            "forced_result": action_dir / "c3_forced_return_result.json",
            "label": action_dir / "c3_closed_loop_label.json",
            "strict_audit": action_dir / "c3_forced_return_strict_audit_v1.json",
        }
        launch_record_path = action_dir / "c3_forced_return_launch_record.json"
        execution_with_launch_paths = {"launch_record": launch_record_path, **execution_paths}
        exact_permission = f"r7_seed2026079701_g0t1_{tag}_forced_replay"
        permission_keys = {
            exact_permission, "discovery", "action00", "action01", "action02", "action03",
            "g1t1", "second_seed", "collection", "c3_training", "c4", "c5",
            "validation64", "blind128",
        }
        auth_permissions = dict(authorization_payload.get("permissions") or {})
        auth_permissions_exact = (
            set(auth_permissions) == permission_keys
            and auth_permissions.get(exact_permission) is True
            and all(value is False for name, value in auth_permissions.items() if name != exact_permission)
        )
        status_binding_names = {
            "authorization": authorization,
            "dispatch": dict(bindings.get("dispatch") or {}),
            "discovery_result": dict(bindings.get("discovery_result") or {}),
            "discovery_strict_audit": dict(bindings.get("discovery_strict_audit") or {}),
            "previous_completion": dict(bindings.get("previous_completion") or {}),
            "default_baseline": dict(bindings.get("action00_baseline") or {}),
            "replay_binding": dict(bindings.get("replay_binding") or {}),
            "cpu_smoke": dict(bindings.get("cpu_smoke") or {}),
            "source_binding": dict(bindings.get("source_binding") or {}),
            "command_plan": dict(bindings.get("command_plan") or {}),
            "smoke_field_audit": dict(bindings.get("smoke_field_audit") or {}),
            "long_budget_preflight": dict(bindings.get("long_preflight") or {}),
        }
        status_prelaunch_ok = all(
            dict(status_sources.get(f"city_only_c3_r7_{tag}_{name}") or {}) == row
            for name, row in status_binding_names.items()
        )
        exact_current_permission = f"city_only_c3_r7_seed2026079701_g0t1_{tag}_forced_allowed_after_preflight"
        downstream_closed = all(
            permission.get(name) is False
            for name in (
                "city_only_c3_r7_seed2026079701_g0t1_action00_default_forced_allowed_after_v2_preflight",
                "city_only_c3_r7_seed2026079701_g0t1_action01_forced_allowed_after_preflight",
                "city_only_c3_r7_seed2026079701_g0t1_nondefault_forced_allowed",
                "city_only_c3_r7_seed2026079701_g1t1_allowed",
                "city_only_c3_r7_second_seed_allowed", "c3_collection_allowed",
                "formal_training_allowed", "c4_allowed", "c5_allowed", "validation64_allowed",
                "blind128_allowed",
            )
        )
        common = (
            predecessor_completed
            and entry.get("within_city_only") is True
            and entry.get("map_disjoint") is False
            and recovery_row_bound(authorization)
            and bindings_ok
            and authorization_payload.get("schema")
            == "md_qd_swarm_t32_city_only_c3_r7_followup_action_authorization_v1"
            and authorization_payload.get("status") == f"authorized_exactly_one_{tag}_{role}_forced_replay"
            and dict(authorization_payload.get("evidence_inputs") or {}) == bindings
            and dict(entry.get("permissions") or {}) == auth_permissions
            and auth_permissions_exact
            and command.get("command_only") is True
            and command.get("plan_role") == "command_only_preflight"
            and int(command.get("action_index", -1)) == index
            and command.get("candidate_set_hash") == "5145ae677c4517b8"
            and command.get("public_state_hash") == "af5607026245d4ef"
            and recovery_row_bound(dict(command.get("baseline_result") or {}))
            and _resolve(str(dict(command.get("baseline_result") or {}).get("path") or "")).resolve()
            == _resolve(str(dict(bindings.get("action00_baseline") or {}).get("path") or "")).resolve()
            and status_prelaunch_ok
            and downstream_closed
        )
        authorized = (
            common
            and entry.get("status") == f"preflight_passed_{tag}_{role}_forced_authorized"
            and permission.get(exact_current_permission) is True
            and not any(path.exists() for path in execution_with_launch_paths.values())
        )
        completion = dict(entry.get("completion") or {})
        completion_payload = (
            _read(_resolve(str(completion.get("path") or ""))) if recovery_row_bound(completion) else {}
        )
        execution = dict(entry.get("execution_bindings") or {})
        execution_ok = set(execution_with_launch_paths).issubset(execution) and all(
            recovery_row_bound(dict(execution[name])) for name in execution_with_launch_paths
        )
        launch_record_payload = (
            _read(_resolve(str(dict(execution.get("launch_record") or {}).get("path") or "")))
            if execution_ok else {}
        )
        execution_payload = (
            _read(_resolve(str(dict(execution.get("execution_plan") or {}).get("path") or "")))
            if execution_ok else {}
        )
        result_payload = (
            _read(_resolve(str(dict(execution.get("forced_result") or {}).get("path") or "")))
            if execution_ok else {}
        )
        label_payload = (
            _read(_resolve(str(dict(execution.get("label") or {}).get("path") or "")))
            if execution_ok else {}
        )
        strict_payload = (
            _read(_resolve(str(dict(execution.get("strict_audit") or {}).get("path") or "")))
            if execution_ok else {}
        )
        status_execution_ok = execution_ok and all(
            dict(status_sources.get(f"city_only_c3_r7_{tag}_{name}") or {}) == execution[name]
            for name in execution_with_launch_paths
        ) and dict(status_sources.get(f"city_only_c3_r7_{tag}_completion") or {}) == completion
        completed = (
            common
            and entry.get("status") == f"completed_{tag}_forced_authorization_consumed"
            and recovery_row_bound(completion)
            and completion_payload.get("gate_status") == f"pass_city_only_c3_r7_{tag}_completion_reconciled"
            and dict(completion_payload.get("authorization") or {}) == authorization
            and dict(completion_payload.get("prelaunch_bindings") or {}) == bindings
            and dict(completion_payload.get("execution_bindings") or {}) == execution
            and execution_ok
            and execution_payload.get("isaac_started") is True
            and dict(execution_payload.get("launch_record") or {}) == dict(execution.get("launch_record") or {})
            and launch_record_payload.get("schema") == "md_qd_swarm_t32_c3_forced_return_launch_record_v1"
            and int(launch_record_payload.get("action_index", -1)) == index
            and dict(launch_record_payload.get("command_plan") or {}) == dict(bindings.get("command_plan") or {})
            and launch_record_payload.get("isaac_started") is False
            and launch_record_payload.get("long_rollout_started") is False
            and result_payload.get("status") == "pass_c3_forced_return"
            and result_payload.get("candidate_set_hash") == "5145ae677c4517b8"
            and result_payload.get("public_state_hash") == "af5607026245d4ef"
            and label_payload.get("closed_loop_label_training_eligible") is True
            and label_payload.get("route_executed") is True
            and label_payload.get("hidden_leakage") is False
            and float(dict(label_payload.get("return_weights") or {}).get("qd_score", -1)) == 0.0
            and float(dict(label_payload.get("return_weights") or {}).get("duplicate_coverage", -1)) == 0.0
            and strict_payload.get("gate_status") == f"pass_city_only_c3_r7_{tag}_forced_return"
            and all(value is False for value in dict(entry.get("permissions") or {}).values())
            and permission.get(exact_current_permission) is False
            and status_execution_ok
        )
        prelaunch_failure = dict(entry.get("prelaunch_failure") or {})
        prelaunch_failure_payload = (
            _read(_resolve(str(prelaunch_failure.get("path") or "")))
            if recovery_row_bound(prelaunch_failure) else {}
        )
        launcher_stdout = dict(status_sources.get(f"city_only_c3_r7_{tag}_launcher_stdout") or {})
        launcher_stderr = dict(status_sources.get(f"city_only_c3_r7_{tag}_launcher_stderr") or {})
        prelaunch_failed = (
            predecessor_completed
            and entry.get("status") == f"failed_{tag}_prelaunch_parameter_bridge_authorization_consumed"
            and entry.get("within_city_only") is True
            and entry.get("map_disjoint") is False
            and recovery_row_bound(authorization)
            and bindings_ok
            and recovery_row_bound(prelaunch_failure)
            and prelaunch_failure_payload.get("schema")
            == "md_qd_swarm_t32_city_only_c3_r7_followup_action_prelaunch_failure_v1"
            and prelaunch_failure_payload.get("failure_classification")
            == "execution_prelaunch_parameter_bridge_failure"
            and prelaunch_failure_payload.get("scientific_interpretation")
            == "none_no_isaac_or_candidate_execution"
            and prelaunch_failure_payload.get("isaac_started") is False
            and prelaunch_failure_payload.get("long_rollout_started") is False
            and prelaunch_failure_payload.get("retry_permitted") is False
            and prelaunch_failure_payload.get("gate_status")
            == f"fail_city_only_c3_r7_{tag}_prelaunch_parameter_bridge_authorization_consumed"
            and dict(prelaunch_failure_payload.get("authorization") or {}) == authorization
            and dict(prelaunch_failure_payload.get("command_plan") or {}) == dict(bindings.get("command_plan") or {})
            and dict(prelaunch_failure_payload.get("expected_baseline_result") or {}) == dict(bindings.get("action00_baseline") or {})
            and recovery_row_bound(dict(prelaunch_failure_payload.get("launcher_stdout") or {}))
            and recovery_row_bound(dict(prelaunch_failure_payload.get("launcher_stderr") or {}))
            and launcher_stdout == dict(prelaunch_failure_payload.get("launcher_stdout") or {})
            and launcher_stderr == dict(prelaunch_failure_payload.get("launcher_stderr") or {})
            and dict(status_sources.get(f"city_only_c3_r7_{tag}_prelaunch_failure") or {}) == prelaunch_failure
            and all(value is False for value in dict(entry.get("permissions") or {}).values())
            and permission.get(exact_current_permission) is False
            and downstream_closed
            and not any(path.exists() for path in execution_paths.values())
            and not launch_record_path.exists()
        )
        return {
            "present": True, "authorized": authorized, "completed": completed,
            "prelaunch_failed": prelaunch_failed, "valid": authorized or completed or prelaunch_failed,
            "entry": entry, "authorization": authorization_payload,
            "command_plan": command, "prelaunch_failure": prelaunch_failure_payload,
        }

    r7_action02 = audit_r7_followup(2, city_r7_action01_completed)
    check(
        "registry_status_city_only_r7_action02_serial_authority_bound",
        r7_action02["valid"],
        r7_action02,
    )
    r7_action03 = audit_r7_followup(3, r7_action02["completed"])
    check(
        "registry_status_city_only_r7_action03_serial_authority_bound",
        r7_action03["valid"],
        r7_action03,
    )

    def audit_r7_isolated_followup(
        *,
        index: int,
        entry_name: str,
        authorization_status: str,
        completion_gate: str,
        strict_gate: str,
        status_prefix: str,
    ) -> dict[str, Any]:
        """Check the separate recovery/follow-up roots, not a historical r7 root."""
        entry = dict(registry.get(entry_name) or {})
        if not entry:
            return {"present": False, "valid": False}
        authorization = dict(entry.get("authorization") or {})
        completion = dict(entry.get("completion") or {})
        strict = dict(entry.get("strict_audit") or {})
        payloads = {
            "authorization": _read(_resolve(str(authorization.get("path") or "")))
            if recovery_row_bound(authorization) else {},
            "completion": _read(_resolve(str(completion.get("path") or "")))
            if recovery_row_bound(completion) else {},
            "strict": _read(_resolve(str(strict.get("path") or "")))
            if recovery_row_bound(strict) else {},
        }
        completion_result = dict(payloads["completion"].get("forced_result") or {})
        completion_label = dict(payloads["completion"].get("closed_loop_label") or {})
        result = _read(_resolve(str(completion_result.get("path") or ""))) if recovery_row_bound(completion_result) else {}
        label = _read(_resolve(str(completion_label.get("path") or ""))) if recovery_row_bound(completion_label) else {}
        expected_permission = (
            "city_only_c3_r7_seed2026079701_g0t1_action02_prelaunch_recovery_allowed_after_preflight"
            if index == 2
            else "city_only_c3_r7_seed2026079701_g0t1_action03_followup_allowed_after_preflight"
        )
        expected_role = "runtime_opportunity" if index == 2 else "f9_hard_negative"
        entry_bindings = {
            "replay_binding", "cpu_smoke", "source_binding", "smoke_field_audit", "long_budget_preflight",
        }
        binding_rows_ok = all(recovery_row_bound(dict(entry.get(name) or {})) for name in entry_bindings)
        strict_checks = dict(payloads["strict"].get("checks") or {})
        status_rows = {
            "authorization": dict(status_sources.get(f"{status_prefix}_authorization") or {}),
            "completion": dict(status_sources.get(f"{status_prefix}_completion") or {}),
            "strict_audit": dict(status_sources.get(f"{status_prefix}_strict_audit") or {}),
        }
        valid = (
            entry.get("status") == (
                "completed_action02_prelaunch_recovery_authorization_consumed"
                if index == 2 else "completed_action03_followup_authorization_consumed"
            )
            and entry.get("within_city_only") is True
            and entry.get("map_disjoint") is False
            and recovery_row_bound(authorization)
            and recovery_row_bound(completion)
            and recovery_row_bound(strict)
            and binding_rows_ok
            and payloads["authorization"].get("status") == authorization_status
            and dict(payloads["completion"].get("authorization") or {}) == authorization
            and dict(payloads["completion"].get("strict_audit") or {}) == strict
            and payloads["completion"].get("gate_status") == completion_gate
            and payloads["strict"].get("gate_status") == strict_gate
            and bool(strict_checks)
            and not any(value is False for value in strict_checks.values())
            and dict(payloads["strict"].get("forced_result") or {}) == completion_result
            and (
                dict(payloads["strict"].get("closed_loop_label") or {}) == completion_label
                or dict(payloads["strict"].get("strict_closed_loop_label") or {}) == completion_label
            )
            and result.get("status") == "pass_c3_forced_return"
            and int(result.get("action_index", -1)) == index
            and result.get("action_role") == expected_role
            and result.get("candidate_set_hash") == "5145ae677c4517b8"
            and result.get("public_state_hash") == "af5607026245d4ef"
            and bool(result.get("route_hash"))
            and bool(result.get("executed_route_hash"))
            and label.get("closed_loop_label_training_eligible") is True
            and label.get("route_executed") is True
            and label.get("hidden_leakage") is False
            and float(dict(label.get("return_weights") or {}).get("qd_score", -1.0)) == 0.0
            and float(dict(label.get("return_weights") or {}).get("duplicate_coverage", -1.0)) == 0.0
            and all(value is False for value in dict(entry.get("permissions") or {}).values())
            and permission.get(expected_permission) is False
            and status_rows["authorization"] == authorization
            and status_rows["completion"] == completion
            and status_rows["strict_audit"] == strict
        )
        return {
            "present": True,
            "valid": valid,
            "entry": entry,
            "authorization": payloads["authorization"],
            "completion": payloads["completion"],
            "strict": payloads["strict"],
            "result": result,
            "label": label,
        }

    r7_action02_recovery = audit_r7_isolated_followup(
        index=2,
        entry_name="city_only_c3_r7_action02_prelaunch_recovery_v1",
        authorization_status="authorized_exactly_one_r7_action02_prelaunch_recovery",
        completion_gate="pass_city_only_c3_r7_action02_prelaunch_recovery_completed",
        strict_gate="pass_city_only_c3_r7_action02_prelaunch_recovery_forced_return",
        status_prefix="city_only_c3_r7_action02_prelaunch_recovery",
    )
    check(
        "registry_status_city_only_r7_action02_isolated_recovery_authority_bound",
        r7_action02_recovery["valid"],
        r7_action02_recovery,
    )
    r7_action03_followup = audit_r7_isolated_followup(
        index=3,
        entry_name="city_only_c3_r7_action03_followup_v1",
        authorization_status="authorized_exactly_one_f9_action03_followup",
        completion_gate="pass_city_only_c3_r7_action03_followup_completed",
        strict_gate="pass_city_only_c3_r7_action03_followup_forced_return",
        status_prefix="city_only_c3_r7_action03_followup",
    )
    check(
        "registry_status_city_only_r7_action03_isolated_followup_authority_bound",
        r7_action03_followup["valid"],
        r7_action03_followup,
    )

    r7_slate = dict(registry.get("city_only_c3_r7_g0t1_four_action_slate_v1") or {})
    r7_slate_audit = dict(r7_slate.get("slate_audit") or {})
    r7_slate_payload = (
        _read(_resolve(str(r7_slate_audit.get("path") or "")))
        if recovery_row_bound(r7_slate_audit) else {}
    )
    r7_slate_status_source = dict(
        status_sources.get("city_only_c3_r7_g0t1_four_action_slate_audit") or {}
    )
    r7_slate_valid = (
        r7_slate.get("status") == "passed_four_action_slate_g1t1_authorization_required"
        and r7_slate.get("within_city_only") is True
        and r7_slate.get("map_disjoint") is False
        and recovery_row_bound(r7_slate_audit)
        and r7_slate_payload.get("schema") == "md_qd_swarm_t32_city_only_c3_r7_g0t1_four_action_slate_audit_v1"
        and r7_slate_payload.get("gate_status") == "pass_city_only_c3_r7_g0t1_four_action_forced_slate"
        and r7_slate_payload.get("strict_execution_and_label_chain_pass") is True
        and r7_slate_payload.get("nondefault_return_difference_observed") is True
        and len(list(r7_slate_payload.get("actions") or [])) == 4
        and r7_slate_status_source == r7_slate_audit
        and r7_action02_recovery["valid"]
        and r7_action03_followup["valid"]
        and all(value is False for value in dict(r7_slate.get("permissions") or {}).values())
        and permission.get("city_only_c3_r7_seed2026079701_g1t1_allowed") is False
        and permission.get("c3_collection_allowed") is False
        and permission.get("formal_training_allowed") is False
    )
    check(
        "registry_status_city_only_r7_g0t1_four_action_slate_authority_bound",
        r7_slate_valid,
        {"registry": r7_slate, "audit": r7_slate_payload, "status_source": r7_slate_status_source},
    )
    r7_g1 = dict(registry.get("city_only_c3_r7_g1t1_discovery_v1") or {})
    if not r7_g1:
        r7_g1_valid = c3_stage_status == "city_only_r7_g0t1_four_action_slate_passed_g1t1_authorization_required"
        r7_g1_evidence: dict[str, Any] = {"present": False}
    else:
        r7_g1_authorization = dict(r7_g1.get("authorization") or {})
        r7_g1_inputs = dict(r7_g1.get("bindings") or {})
        r7_g1_authorization_payload = (
            _read(_resolve(str(r7_g1_authorization.get("path") or "")))
            if recovery_row_bound(r7_g1_authorization) else {}
        )
        required_g1_inputs = {
            "source_r7_dispatch", "g0t1_slate", "rejected_v1_preflight", "dispatch", "command_plan",
            "executor_cpu_smoke", "smoke_field_audit", "source_binding", "long_budget_preflight",
        }
        g1_inputs_ok = required_g1_inputs.issubset(r7_g1_inputs) and all(
            recovery_row_bound(dict(r7_g1_inputs[name])) for name in required_g1_inputs
        )
        g1_dispatch_path = _resolve(str(dict(r7_g1_inputs.get("dispatch") or {}).get("path") or ""))
        g1_dispatch_payload = _read(g1_dispatch_path) if g1_inputs_ok and g1_dispatch_path.is_file() else {}
        g1_plan_path = _resolve(str(dict(r7_g1_inputs.get("command_plan") or {}).get("path") or ""))
        g1_plan_payload = _read(g1_plan_path) if g1_inputs_ok and g1_plan_path.is_file() else {}
        g1_preflight_path = _resolve(str(dict(r7_g1_inputs.get("long_budget_preflight") or {}).get("path") or ""))
        g1_preflight_payload = _read(g1_preflight_path) if g1_inputs_ok and g1_preflight_path.is_file() else {}
        r7_g1_status_rows = {
            "authorization": dict(status_sources.get("city_only_c3_r7_g1t1_discovery_authorization") or {}),
            "dispatch": dict(status_sources.get("city_only_c3_r7_g1t1_discovery_dispatch") or {}),
            "command_plan": dict(status_sources.get("city_only_c3_r7_g1t1_discovery_command_plan") or {}),
            "smoke_field_audit": dict(status_sources.get("city_only_c3_r7_g1t1_discovery_smoke_field_audit") or {}),
            "source_binding": dict(status_sources.get("city_only_c3_r7_g1t1_discovery_source_binding") or {}),
            "long_budget_preflight": dict(status_sources.get("city_only_c3_r7_g1t1_discovery_long_budget_preflight") or {}),
            "completion": dict(status_sources.get("city_only_c3_r7_g1t1_discovery_completion") or {}),
            "strict_audit": dict(status_sources.get("city_only_c3_r7_g1t1_discovery_strict_audit") or {}),
        }
        r7_g1_common = (
            r7_slate_valid
            and r7_g1.get("within_city_only") is True
            and r7_g1.get("map_disjoint") is False
            and recovery_row_bound(r7_g1_authorization)
            and g1_inputs_ok
            and r7_g1_authorization_payload.get("schema") == "md_qd_swarm_t32_city_only_c3_r7_g1t1_discovery_authorization_v2"
            and r7_g1_authorization_payload.get("status") == "authorized_exactly_one_r7_g1t1_discovery"
            and dict(r7_g1_authorization_payload.get("evidence_inputs") or {}) == r7_g1_inputs
            and dict(r7_g1_authorization_payload.get("permissions") or {}).get("r7_seed2026079701_g1t1_discovery") is True
            and all(value is False for key, value in dict(r7_g1_authorization_payload.get("permissions") or {}).items() if key != "r7_seed2026079701_g1t1_discovery")
            and g1_dispatch_payload.get("schema") == "md_qd_swarm_t32_city_only_c3_r7_g1t1_discovery_dispatch_v1"
            and g1_dispatch_payload.get("status") == "city_only_r7_g1t1_discovery_dispatch_constructed_cpu_gates_pending"
            and g1_plan_payload.get("command_only") is True
            and g1_plan_payload.get("job_id") == "city_only_c3_seed2026079701_g1t1"
            and g1_preflight_payload.get("gate_status") == "pass_city_only_c3_r7_g1t1_discovery_long_budget_preflight"
            and g1_preflight_payload.get("isaac_started") is False
            and g1_preflight_payload.get("long_rollout_started") is False
            and permission.get("city_only_c3_r7_seed2026079701_g1t1_allowed") is False
            and permission.get("c3_collection_allowed") is False
            and permission.get("formal_training_allowed") is False
            and permission.get("c4_allowed") is False
            and permission.get("c5_allowed") is False
            and r7_g1_status_rows["authorization"] == r7_g1_authorization
            and r7_g1_status_rows["dispatch"] == dict(r7_g1_inputs.get("dispatch") or {})
            and r7_g1_status_rows["command_plan"] == dict(r7_g1_inputs.get("command_plan") or {})
            and r7_g1_status_rows["smoke_field_audit"] == dict(r7_g1_inputs.get("smoke_field_audit") or {})
            and r7_g1_status_rows["source_binding"] == dict(r7_g1_inputs.get("source_binding") or {})
            and r7_g1_status_rows["long_budget_preflight"] == dict(r7_g1_inputs.get("long_budget_preflight") or {})
        )
        r7_g1_prepared = (
            r7_g1_common
            and r7_g1.get("status") == "preflight_passed_one_g1t1_discovery_authorized"
            and permission.get("city_only_c3_r7_seed2026079701_g1t1_discovery_allowed_after_preflight") is True
            and c3_stage_status == "city_only_r7_g1t1_discovery_authorized_after_cpu_preflight"
        )
        r7_g1_completion = dict(r7_g1.get("completion") or {})
        r7_g1_strict = dict(r7_g1.get("strict_audit") or {})
        r7_g1_completion_payload = (
            _read(_resolve(str(r7_g1_completion.get("path") or "")))
            if recovery_row_bound(r7_g1_completion) else {}
        )
        r7_g1_strict_payload = (
            _read(_resolve(str(r7_g1_strict.get("path") or "")))
            if recovery_row_bound(r7_g1_strict) else {}
        )
        r7_g1_completed = (
            r7_g1_common
            and r7_g1.get("status") == "completed_g1t1_discovery_authorization_consumed"
            and recovery_row_bound(r7_g1_completion)
            and recovery_row_bound(r7_g1_strict)
            and r7_g1_completion_payload.get("gate_status") == "pass_city_only_c3_r7_g1t1_discovery_completed"
            and r7_g1_strict_payload.get("gate_status") == "pass_city_only_c3_r7_g1t1_discovery_strict_lineage_and_runtime_opportunity"
            and dict(r7_g1_completion_payload.get("authorization") or {}) == r7_g1_authorization
            and dict(r7_g1_completion_payload.get("strict_audit") or {}) == r7_g1_strict
            and dict(r7_g1_strict_payload.get("authorization") or {}) == r7_g1_authorization
            and bool(dict(r7_g1_strict_payload.get("checks") or {}))
            and not any(value is False for value in dict(r7_g1_strict_payload.get("checks") or {}).values())
            and all(value is False for value in dict(r7_g1.get("permissions") or {}).values())
            and permission.get("city_only_c3_r7_seed2026079701_g1t1_discovery_allowed_after_preflight") is False
            and r7_g1_status_rows["completion"] == r7_g1_completion
            and r7_g1_status_rows["strict_audit"] == r7_g1_strict
            and c3_stage_status in {
                "city_only_r7_g1t1_discovery_completed_action00_authorization_required",
                "city_only_r7_g1t1_action00_default_forced_authorized",
                "city_only_r7_g1t1_action00_default_forced_completed",
                "city_only_r7_g1t1_action01_runtime_opportunity_forced_authorized",
                "city_only_r7_g1t1_action01_runtime_opportunity_forced_completed",
                "city_only_r7_g1t1_action02_runtime_opportunity_forced_authorized",
                "city_only_r7_g1t1_action02_runtime_opportunity_forced_completed",
                "city_only_r7_g1t1_action03_f9_hard_negative_forced_authorized",
                "city_only_r7_g1t1_action03_f9_hard_negative_forced_completed",
                "city_only_r7_g1t1_four_action_slate_passed_collection_scale_review_required",
                "city_only_collection_dispatch_cpu_accepted_prelaunch_gates_pending",
                "city_only_collection_first_block_g0t1_discovery_authorized",
                "city_only_collection_first_block_g0t1_discovery_completed_forced_preflight_required",
                "city_only_collection_first_block_g0t1_action00_default_forced_authorized",
                "city_only_collection_first_block_g0t1_action00_default_forced_completed_action01_preflight_required",
                "city_only_collection_followup_action_authorized",
                "city_only_collection_followup_action_completed_next_action_preflight_required",
                "city_only_r8_g1t1_discovery_authorized",
                "city_only_r8_g1t1_discovery_completed_action00_preflight_required",
                "city_only_r8_g1t1_action00_default_forced_authorized",
                "city_only_r8_g1t1_action00_default_forced_completed_action01_preflight_required",
                "city_only_r8_paired_pilot_passed_new_collection_block_preflight_required",
                U500_PREFLIGHT_STAGE,
                R13_STAGE,
            }
        )
        r7_g1_valid = r7_g1_prepared or r7_g1_completed
        r7_g1_evidence = {
            "present": True, "registry": r7_g1, "authorization": r7_g1_authorization_payload,
            "dispatch": g1_dispatch_payload, "command_plan": g1_plan_payload,
            "preflight": g1_preflight_payload, "completion": r7_g1_completion_payload,
            "strict_audit": r7_g1_strict_payload, "prepared": r7_g1_prepared,
            "completed": r7_g1_completed, "status_sources": r7_g1_status_rows,
        }
    check(
        "registry_status_city_only_r7_g1t1_discovery_authority_bound",
        r14_active_ok or r7_g1_valid,
        r7_g1_evidence,
    )
    r7_g1_action00 = dict(registry.get("city_only_c3_r7_g1t1_action00_default_forced_v1") or {})
    if not r7_g1_action00:
        r7_g1_action00_valid = r7_g1_completed and c3_stage_status == "city_only_r7_g1t1_discovery_completed_action00_authorization_required"
        r7_g1_action00_evidence: dict[str, Any] = {"present": False}
    else:
        action00_authorization = dict(r7_g1_action00.get("authorization") or {})
        action00_inputs = dict(r7_g1_action00.get("bindings") or {})
        action00_authorization_payload = (
            _read(_resolve(str(action00_authorization.get("path") or "")))
            if recovery_row_bound(action00_authorization) else {}
        )
        action00_required_inputs = {
            "replay_contract", "command_plan", "cpu_smoke", "source_binding",
            "smoke_field_audit", "long_budget_preflight",
        }
        action00_inputs_ok = action00_required_inputs.issubset(action00_inputs) and all(
            recovery_row_bound(dict(action00_inputs[name])) for name in action00_required_inputs
        )
        action00_completion = dict(r7_g1_action00.get("completion") or {})
        action00_strict = dict(r7_g1_action00.get("strict_audit") or {})
        action00_completion_payload = (
            _read(_resolve(str(action00_completion.get("path") or "")))
            if recovery_row_bound(action00_completion) else {}
        )
        action00_strict_payload = (
            _read(_resolve(str(action00_strict.get("path") or "")))
            if recovery_row_bound(action00_strict) else {}
        )
        action00_sources = {
            "authorization": dict(status_sources.get("city_only_c3_r7_g1t1_action00_default_authorization") or {}),
            "command_plan": dict(status_sources.get("city_only_c3_r7_g1t1_action00_command_plan") or {}),
            "source_binding": dict(status_sources.get("city_only_c3_r7_g1t1_action00_source_binding") or {}),
            "long_budget_preflight": dict(status_sources.get("city_only_c3_r7_g1t1_action00_long_budget_preflight") or {}),
            "completion": dict(status_sources.get("city_only_c3_r7_g1t1_action00_completion") or {}),
            "strict_audit": dict(status_sources.get("city_only_c3_r7_g1t1_action00_strict_audit") or {}),
        }
        action00_common = (
            r7_g1_completed
            and r7_g1_action00.get("within_city_only") is True
            and r7_g1_action00.get("map_disjoint") is False
            and recovery_row_bound(action00_authorization)
            and action00_inputs_ok
            and action00_authorization_payload.get("schema") == "md_qd_swarm_t32_city_only_c3_r7_g1t1_action00_default_forced_authorization_v1"
            and action00_authorization_payload.get("status") == "authorized_exactly_one_g1t1_action00_default_forced_replay"
            and dict(action00_authorization_payload.get("evidence_inputs") or {}) == action00_inputs
            and dict(action00_authorization_payload.get("permissions") or {}).get("g1t1_action00_default_forced_replay") is True
            and all(value is False for key, value in dict(action00_authorization_payload.get("permissions") or {}).items() if key != "g1t1_action00_default_forced_replay")
            and action00_sources["authorization"] == action00_authorization
            and action00_sources["command_plan"] == dict(action00_inputs.get("command_plan") or {})
            and action00_sources["source_binding"] == dict(action00_inputs.get("source_binding") or {})
            and action00_sources["long_budget_preflight"] == dict(action00_inputs.get("long_budget_preflight") or {})
        )
        r7_g1_action00_prepared = (
            action00_common
            and r7_g1_action00.get("status") == "preflight_passed_one_g1t1_action00_default_forced_authorized"
            and permission.get("city_only_c3_r7_seed2026079701_g1t1_action00_default_forced_allowed_after_preflight") is True
            and c3_stage_status == "city_only_r7_g1t1_action00_default_forced_authorized"
        )
        r7_g1_action00_completed = (
            action00_common
            and r7_g1_action00.get("status") == "completed_g1t1_action00_default_forced_authorization_consumed"
            and recovery_row_bound(action00_completion)
            and recovery_row_bound(action00_strict)
            and action00_completion_payload.get("gate_status") == "pass_city_only_c3_r7_g1t1_action00_default_forced_completed"
            and action00_strict_payload.get("gate_status") == "pass_city_only_c3_r7_g1t1_action00_default_forced_return"
            and dict(action00_completion_payload.get("authorization") or {}) == action00_authorization
            and dict(action00_completion_payload.get("strict_audit") or {}) == action00_strict
            and bool(dict(action00_strict_payload.get("checks") or {}))
            and not any(value is False for value in dict(action00_strict_payload.get("checks") or {}).values())
            and all(value is False for value in dict(r7_g1_action00.get("permissions") or {}).values())
            and permission.get("city_only_c3_r7_seed2026079701_g1t1_action00_default_forced_allowed_after_preflight") is False
            and action00_sources["completion"] == action00_completion
            and action00_sources["strict_audit"] == action00_strict
            and c3_stage_status in {
                "city_only_r7_g1t1_action00_default_forced_completed",
                "city_only_r7_g1t1_action01_runtime_opportunity_forced_authorized",
                "city_only_r7_g1t1_action01_runtime_opportunity_forced_completed",
                "city_only_r7_g1t1_action02_runtime_opportunity_forced_authorized",
                "city_only_r7_g1t1_action02_runtime_opportunity_forced_completed",
                "city_only_r7_g1t1_action03_f9_hard_negative_forced_authorized",
                "city_only_r7_g1t1_action03_f9_hard_negative_forced_completed",
                "city_only_r7_g1t1_four_action_slate_passed_collection_scale_review_required",
                "city_only_collection_dispatch_cpu_accepted_prelaunch_gates_pending",
                "city_only_collection_first_block_g0t1_discovery_authorized",
                "city_only_collection_first_block_g0t1_discovery_completed_forced_preflight_required",
                "city_only_collection_first_block_g0t1_action00_default_forced_authorized",
                "city_only_collection_first_block_g0t1_action00_default_forced_completed_action01_preflight_required",
                "city_only_collection_followup_action_authorized",
                "city_only_collection_followup_action_completed_next_action_preflight_required",
                "city_only_r8_g1t1_discovery_authorized",
                "city_only_r8_g1t1_discovery_completed_action00_preflight_required",
                "city_only_r8_g1t1_action00_default_forced_authorized",
                "city_only_r8_g1t1_action00_default_forced_completed_action01_preflight_required",
                "city_only_r8_paired_pilot_passed_new_collection_block_preflight_required",
                U500_PREFLIGHT_STAGE,
                R13_STAGE,
            }
        )
        r7_g1_action00_valid = r7_g1_action00_prepared or r7_g1_action00_completed
        r7_g1_action00_evidence = {
            "present": True, "registry": r7_g1_action00,
            "prepared": r7_g1_action00_prepared, "completed": r7_g1_action00_completed,
            "authorization": action00_authorization_payload,
            "completion": action00_completion_payload, "strict_audit": action00_strict_payload,
        }
    check(
        "registry_status_city_only_r7_g1t1_action00_default_authority_bound",
        r14_active_ok or r7_g1_action00_valid,
        r7_g1_action00_evidence,
    )
    def audit_r7_g1_followup(index: int) -> dict[str, Any]:
        tag = f"action{index:02d}"
        role = "runtime_opportunity" if index in (1, 2) else "f9_hard_negative"
        entry = dict(registry.get(f"city_only_c3_r7_g1t1_{tag}_followup_forced_v1") or {})
        if not entry:
            return {"present": False, "valid": True}
        authorization = dict(entry.get("authorization") or {})
        bindings = dict(entry.get("bindings") or {})
        auth_payload = _read(_resolve(str(authorization.get("path") or ""))) if recovery_row_bound(authorization) else {}
        required = {"replay_contract", "command_plan", "cpu_smoke", "source_binding", "smoke_field", "long_budget_preflight"}
        bindings_ok = required.issubset(bindings) and all(recovery_row_bound(dict(bindings[name])) for name in required)
        permission_key = f"city_only_c3_r7_seed2026079701_g1t1_{tag}_forced_allowed_after_preflight"
        prepared_status = f"preflight_passed_one_g1t1_{tag}_{role}_forced_authorized"
        completed_status = f"completed_g1t1_{tag}_{role}_forced_authorization_consumed"
        prepared_stage = f"city_only_r7_g1t1_{tag}_{role}_forced_authorized"
        completed_stage = f"city_only_r7_g1t1_{tag}_{role}_forced_completed"
        later_stages = {
            stage
            for later_index in range(index + 1, 4)
            for stage in (
                f"city_only_r7_g1t1_action{later_index:02d}_{'runtime_opportunity' if later_index in (1, 2) else 'f9_hard_negative'}_forced_authorized",
                f"city_only_r7_g1t1_action{later_index:02d}_{'runtime_opportunity' if later_index in (1, 2) else 'f9_hard_negative'}_forced_completed",
            )
        }
        later_stages.update({
            "city_only_r7_g1t1_four_action_slate_passed_collection_scale_review_required",
            "city_only_collection_dispatch_cpu_accepted_prelaunch_gates_pending",
            "city_only_collection_first_block_g0t1_discovery_authorized",
            "city_only_collection_first_block_g0t1_discovery_completed_forced_preflight_required",
            "city_only_collection_first_block_g0t1_action00_default_forced_authorized",
            "city_only_collection_first_block_g0t1_action00_default_forced_completed_action01_preflight_required",
            "city_only_collection_followup_action_authorized",
            "city_only_collection_followup_action_completed_next_action_preflight_required",
            "city_only_r8_g1t1_discovery_authorized",
            "city_only_r8_g1t1_discovery_completed_action00_preflight_required",
            "city_only_r8_g1t1_action00_default_forced_authorized",
            "city_only_r8_g1t1_action00_default_forced_completed_action01_preflight_required",
            "city_only_r8_paired_pilot_passed_new_collection_block_preflight_required",
            U500_PREFLIGHT_STAGE,
            R13_STAGE,
        })
        common = (
            r7_g1_action00_completed
            and entry.get("within_city_only") is True
            and entry.get("map_disjoint") is False
            and recovery_row_bound(authorization)
            and bindings_ok
            and auth_payload.get("schema") == "md_qd_swarm_t32_city_only_c3_r7_g1t1_followup_authorization_v1"
            and auth_payload.get("status") == f"authorized_exactly_one_g1t1_{tag}_{role}_forced_replay"
            and dict(auth_payload.get("evidence_inputs") or {}) == bindings
            and dict(auth_payload.get("permissions") or {}).get(f"g1t1_{tag}_forced_replay") is True
            and all(value is False for key, value in dict(auth_payload.get("permissions") or {}).items() if key != f"g1t1_{tag}_forced_replay")
        )
        if entry.get("status") == prepared_status:
            valid = common and permission.get(permission_key) is True and c3_stage_status == prepared_stage
            return {"present": True, "valid": valid, "state": "prepared", "entry": entry, "authorization": auth_payload}
        completion = dict(entry.get("completion") or {})
        strict = dict(entry.get("strict_audit") or {})
        completion_payload = _read(_resolve(str(completion.get("path") or ""))) if recovery_row_bound(completion) else {}
        strict_payload = _read(_resolve(str(strict.get("path") or ""))) if recovery_row_bound(strict) else {}
        valid = (
            common and entry.get("status") == completed_status
            and recovery_row_bound(completion) and recovery_row_bound(strict)
            and completion_payload.get("gate_status") == f"pass_city_only_c3_r7_g1t1_{tag}_forced_completed"
            and strict_payload.get("gate_status") == f"pass_city_only_c3_r7_g1t1_{tag}_forced_return"
            and dict(completion_payload.get("authorization") or {}) == authorization
            and dict(completion_payload.get("strict_audit") or {}) == strict
            and bool(dict(strict_payload.get("checks") or {}))
            and not any(value is False for value in dict(strict_payload.get("checks") or {}).values())
            and all(value is False for value in dict(entry.get("permissions") or {}).values())
            and permission.get(permission_key) is False
            and c3_stage_status in {completed_stage, *later_stages}
        )
        return {"present": True, "valid": valid, "state": "completed", "entry": entry, "authorization": auth_payload, "completion": completion_payload, "strict": strict_payload}

    r7_g1_action01 = audit_r7_g1_followup(1)
    check("registry_status_city_only_r7_g1t1_action01_authority_bound", r14_active_ok or r7_g1_action01["valid"], r7_g1_action01)
    r7_g1_action02 = audit_r7_g1_followup(2)
    check("registry_status_city_only_r7_g1t1_action02_authority_bound", r14_active_ok or r7_g1_action02["valid"], r7_g1_action02)
    r7_g1_action03 = audit_r7_g1_followup(3)
    check("registry_status_city_only_r7_g1t1_action03_authority_bound", r14_active_ok or r7_g1_action03["valid"], r7_g1_action03)
    r7_g1_slate = dict(registry.get("city_only_c3_r7_g1t1_four_action_slate_v1") or {})
    r7_g1_slate_audit = dict(r7_g1_slate.get("slate_audit") or {})
    r7_g1_slate_payload = (
        _read(_resolve(str(r7_g1_slate_audit.get("path") or "")))
        if recovery_row_bound(r7_g1_slate_audit) else {}
    )
    r7_g1_slate_valid = (
        r7_g1_action03.get("present") is True
        and r7_g1_action03.get("state") == "completed"
        and r7_g1_slate.get("status") == "passed_four_action_slate_collection_scale_review_required"
        and r7_g1_slate.get("within_city_only") is True
        and r7_g1_slate.get("map_disjoint") is False
        and recovery_row_bound(r7_g1_slate_audit)
        and r7_g1_slate_payload.get("gate_status") == "pass_city_only_c3_r7_g1t1_four_action_forced_slate"
        and r7_g1_slate_payload.get("strict_execution_and_label_chain_pass") is True
        and r7_g1_slate_payload.get("nondefault_return_difference_observed") is True
        and len(list(r7_g1_slate_payload.get("actions") or [])) == 4
        and dict(status_sources.get("city_only_c3_r7_g1t1_four_action_slate_audit") or {}) == r7_g1_slate_audit
        and permission.get("c3_collection_allowed") is False
        and permission.get("formal_training_allowed") is False
        and c3_stage_status in {
            "city_only_r7_g1t1_four_action_slate_passed_collection_scale_review_required",
            "city_only_collection_dispatch_cpu_accepted_prelaunch_gates_pending",
            "city_only_collection_first_block_g0t1_discovery_authorized",
            "city_only_collection_first_block_g0t1_discovery_completed_forced_preflight_required",
            "city_only_collection_first_block_g0t1_action00_default_forced_authorized",
            "city_only_collection_first_block_g0t1_action00_default_forced_completed_action01_preflight_required",
            "city_only_collection_followup_action_authorized",
            "city_only_collection_followup_action_completed_next_action_preflight_required",
            "city_only_r8_g1t1_discovery_authorized",
            "city_only_r8_g1t1_discovery_completed_action00_preflight_required",
            "city_only_r8_g1t1_action00_default_forced_authorized",
            "city_only_r8_g1t1_action00_default_forced_completed_action01_preflight_required",
            "city_only_r8_paired_pilot_passed_new_collection_block_preflight_required",
            U500_PREFLIGHT_STAGE,
            R13_STAGE,
        }
    )
    check(
        "registry_status_city_only_r7_g1t1_four_action_slate_authority_bound",
        r14_active_ok or r7_g1_slate_valid,
        {"registry": r7_g1_slate, "audit": r7_g1_slate_payload},
    )
    status_c3_source_binding = dict(status.get("c3_source_binding") or {})
    status_current_code = dict(status_c3_source_binding.get("current_code") or {})
    status_recovery_binding = dict(
        status_sources.get("rivermark_city_recovery_source_binding_reconciliation_audit") or {}
    )
    status_recovery_binding_path = _resolve(str(status_recovery_binding.get("path") or ""))
    status_recovery_binding_payload = (
        _read(status_recovery_binding_path) if status_recovery_binding_path.is_file() else {}
    )
    status_current_c3_binding_ok = (
        status_c3_source_binding.get("gate_status") == "pass_c3_current_executor_source_binding"
        and status_c3_source_binding.get("isaac_started") is False
        and str(status_c3_source_binding.get("registry_sha256") or "") == _sha(REGISTRY)
        and status_current_code == declared_current_code
        and status_recovery_binding_path.is_file()
        and str(status_recovery_binding.get("sha256") or "")
        == _sha(status_recovery_binding_path)
        and status_recovery_binding_payload.get("gate_status")
        == "pass_rivermark_city_recovery_current_executor_source_binding"
        and status_recovery_binding_payload.get("isaac_started") is False
        and status_recovery_binding_payload.get("long_rollout_started") is False
    )
    check(
        "status_c3_current_executor_source_binding",
        status_current_c3_binding_ok,
        {
            "status_binding": status_c3_source_binding,
            "recovery_source_binding": status_recovery_binding,
            "recovery_source_binding_payload": status_recovery_binding_payload,
        },
    )
    registry_hardening = dict(c3_source_binding.get("city_only_action02_launch_record_hardening") or {})
    status_hardening = dict(status_c3_source_binding.get("city_only_action02_launch_record_hardening") or {})
    hardening_cpu = dict(registry_hardening.get("cpu_smoke") or {})
    hardening_audit = dict(registry_hardening.get("source_binding_audit") or {})
    hardening_cpu_path = _resolve(str(hardening_cpu.get("path") or ""))
    hardening_audit_path = _resolve(str(hardening_audit.get("path") or ""))
    hardening_cpu_payload = _read(hardening_cpu_path) if hardening_cpu_path.is_file() else {}
    hardening_audit_payload = _read(hardening_audit_path) if hardening_audit_path.is_file() else {}
    historical_action02_failure = dict(c3_source_binding.get("city_only_action02_prelaunch_failure") or {})
    action02_hardening_ok = (
        registry_hardening == status_hardening
        and recovery_row_bound(hardening_cpu)
        and recovery_row_bound(hardening_audit)
        and str(hardening_cpu.get("sha256") or "") == _sha(hardening_cpu_path)
        and str(hardening_audit.get("sha256") or "") == _sha(hardening_audit_path)
        and dict(status_sources.get("city_only_c3_r7_action02_launch_record_hardening_cpu_smoke") or {}) == hardening_cpu
        and dict(status_sources.get("city_only_c3_r7_action02_launch_record_hardening_source_binding_audit") or {}) == hardening_audit
        and hardening_cpu_payload.get("gate_status") == "pass_city_only_c3_forced_return_v2_cpu_smoke"
        and hardening_cpu_payload.get("isaac_started") is False
        and hardening_cpu_payload.get("long_rollout_started") is False
        and hardening_audit_payload.get("gate_status") == "pass_city_only_c3_forced_return_v2_historical_prelaunch_hardening"
        and hardening_audit_payload.get("binding_mode") == "historical_prelaunch_failure_current_code_hardening"
        and hardening_audit_payload.get("isaac_started") is False
        and hardening_audit_payload.get("long_rollout_started") is False
        and dict(hardening_audit_payload.get("cpu_smoke") or {}) == hardening_cpu
        and dict(hardening_audit_payload.get("historical_prelaunch_failure") or {}) == historical_action02_failure
    )
    check(
        "status_city_only_action02_launch_record_hardening_bound",
        action02_hardening_ok,
        {
            "registry_hardening": registry_hardening,
            "status_hardening": status_hardening,
            "cpu_smoke": hardening_cpu_payload,
            "source_binding_audit": hardening_audit_payload,
        },
    )
    registry_continuation = dict(c3_source_binding.get("city_only_action02_continuation_eligibility_audit") or {})
    status_continuation = dict(status_c3_source_binding.get("city_only_action02_continuation_eligibility_audit") or {})
    continuation_path = _resolve(str(registry_continuation.get("path") or ""))
    continuation_payload = _read(continuation_path) if continuation_path.is_file() else {}
    action02_continuation_ok = (
        registry_continuation == status_continuation
        and recovery_row_bound(registry_continuation)
        and str(registry_continuation.get("sha256") or "") == _sha(continuation_path)
        and dict(status_sources.get("city_only_c3_r7_action02_continuation_eligibility_audit") or {}) == registry_continuation
        and continuation_payload.get("gate_status") == "pass_city_only_c3_r7_direct_action02_continuation_ineligible"
        and continuation_payload.get("direct_r7_action02_continuation_eligible") is False
        and continuation_payload.get("isaac_started") is False
        and continuation_payload.get("long_rollout_started") is False
        and dict(continuation_payload.get("r7_action02_prelaunch_failure") or {}) == historical_action02_failure
    )
    check(
        "status_city_only_action02_direct_continuation_ineligible_bound",
        action02_continuation_ok,
        {"binding": registry_continuation, "continuation_audit": continuation_payload},
    )
    status_recovery_pilot = dict(
        status_sources.get("rivermark_city_recovery_bounded_paired_pilot_audit") or {}
    )
    status_recovery_snapshot = dict(
        status_sources.get("rivermark_city_recovery_dispatch_time_registry_snapshot") or {}
    )
    status_recovery_pilot_bound = not recovery_pilot_passed or (
        status_recovery_pilot == recovery_pilot_audit
        and recovery_row_bound(status_recovery_snapshot)
        and str(status_recovery_snapshot.get("sha256") or "")
        == str(recovery_snapshot.get("sha256") or "")
        and (
            "non-default returns differ" in str(
                dict(stages.get("return_supervised_training") or {}).get("reason") or ""
            )
            or dict(stages.get("return_supervised_training") or {}).get("status")
            in {"city_only_clean_episode_g0t1_default_forced_authorized", "city_only_clean_episode_g0t1_action01_forced_authorized", "city_only_clean_episode_g0t1_action02_forced_authorized", "city_only_clean_episode_g0t1_action03_forced_authorized", "city_only_collection_dispatch_cpu_accepted_prelaunch_gates_pending", "city_only_collection_first_block_g0t1_discovery_authorized", "city_only_collection_first_block_g0t1_discovery_completed_forced_preflight_required", "city_only_collection_first_block_g0t1_action00_default_forced_authorized", "city_only_collection_first_block_g0t1_action00_default_forced_completed_action01_preflight_required", "city_only_collection_followup_action_authorized", "city_only_collection_followup_action_completed_next_action_preflight_required", "city_only_r8_g1t1_discovery_authorized", "city_only_r8_g1t1_discovery_completed_action00_preflight_required", "city_only_r8_g1t1_action00_default_forced_authorized", "city_only_r8_g1t1_action00_default_forced_completed_action01_preflight_required", "city_only_r8_paired_pilot_passed_new_collection_block_preflight_required", U500_PREFLIGHT_STAGE, R13_STAGE, "city_only_first_fresh_g0t1_discovery_authorized", "city_only_first_fresh_g0t1_discovery_completed_forced_v2_preflight_pending", "city_only_r7_seed2026079701_g0t1_action00_default_forced_authorized", "city_only_r7_seed2026079701_g0t1_action00_default_forced_completed", "city_only_r7_seed2026079701_g0t1_action01_runtime_opportunity_forced_authorized", "city_only_r7_seed2026079701_g0t1_action01_runtime_opportunity_forced_completed", "city_only_r7_seed2026079701_g0t1_action02_forced_authorized", "city_only_r7_seed2026079701_g0t1_action02_forced_completed", "city_only_r7_seed2026079701_g0t1_action03_f9_hard_negative_forced_authorized", "city_only_r7_seed2026079701_g0t1_action03_f9_hard_negative_forced_completed", "blocked_city_only_r7_seed2026079701_g0t1_action02_prelaunch_parameter_bridge_failure", "city_only_r7_action02_prelaunch_recovery_authorized", "city_only_r7_action02_prelaunch_recovery_completed", "city_only_r7_action03_followup_authorized", "city_only_r7_g0t1_four_action_slate_pending_audit", "city_only_r7_g0t1_four_action_slate_passed_g1t1_authorization_required", "city_only_r7_g1t1_discovery_authorized_after_cpu_preflight", "city_only_r7_g1t1_discovery_completed_action00_authorization_required", "city_only_r7_g1t1_action00_default_forced_authorized", "city_only_r7_g1t1_action00_default_forced_completed", "city_only_r7_g1t1_action01_runtime_opportunity_forced_authorized", "city_only_r7_g1t1_action01_runtime_opportunity_forced_completed", "city_only_r7_g1t1_action02_runtime_opportunity_forced_authorized", "city_only_r7_g1t1_action02_runtime_opportunity_forced_completed", "city_only_r7_g1t1_action03_f9_hard_negative_forced_authorized", "city_only_r7_g1t1_action03_f9_hard_negative_forced_completed", "city_only_r7_g1t1_four_action_slate_passed_collection_scale_review_required"}
        )
        and permission.get("c3_collection_scale_review_allowed") is True
        and permission.get("c3_collection_allowed") is False
    )
    check(
        "status_rivermark_city_recovery_pilot_bound_scale_review_only",
        r14_active_ok or status_recovery_pilot_bound,
        {
            "status_recovery_pilot": status_recovery_pilot,
            "status_dispatch_time_snapshot": status_recovery_snapshot,
            "recovery_pilot_passed": recovery_pilot_passed,
        },
    )
    status_city_v7_authorization = dict(
        status_sources.get("city_only_clean_episode_c3_discovery_authorization") or {}
    )
    status_city_v7_preflight = dict(
        status_sources.get("city_only_clean_episode_long_budget_preflight") or {}
    )
    status_city_v7_audit = dict(
        status_sources.get("city_only_clean_episode_source_binding_audit") or {}
    )
    status_city_v7_ok = (
        city_v7_registry_ok
        and status_city_v7_authorization == city_v7_authorization
        and status_city_v7_preflight == city_v7_long
        and status_city_v7_audit == city_v7_source_audit
        and dict(stages.get("city_only_clean_episode_g0t1") or {}).get("status")
        in {"preflight_passed_one_discovery_authorized", "discovery_passed_default_forced_authorized", "default_completed_action01_authorized", "default_completed_action02_authorized", "default_completed_action03_authorized", "four_action_slate_passed_collection_scale_review_cpu_only", "collection_dispatch_construction_cpu_only_authorized", "collection_dispatch_cpu_accepted_prelaunch_gates_pending", "preflight_passed_one_fresh_discovery_authorized", "discovery_completed_runtime_opportunity_passed_forced_v2_preflight_pending", "discovery_completed_action00_default_forced_authorized", "discovery_completed_action00_default_forced_completed", "discovery_completed_action00_completed_action01_authorized", "discovery_completed_action00_completed_action01_completed", "u500_dispatch_constructed_single_block_preflight_pending", "r13_forced_only_continuation_authorized", R13_HISTORY_STAGE}
    )
    check(
        "status_city_only_clean_episode_discovery_authority_bound",
        status_city_v7_ok,
        {"authorization": status_city_v7_authorization, "preflight": status_city_v7_preflight, "source_audit": status_city_v7_audit},
    )
    status_city_v8_authorization = dict(
        status_sources.get("city_only_clean_episode_c3_default_forced_authorization") or {}
    )
    status_city_v8_plan = dict(
        status_sources.get("city_only_clean_episode_default_forced_command_only_plan") or {}
    )
    status_city_v8_preflight = dict(
        status_sources.get("city_only_clean_episode_default_forced_long_budget_preflight") or {}
    )
    status_city_v8_ok = (
        city_v8_registry_ok
        and status_city_v8_authorization == city_v8_rows["authorization"]
        and status_city_v8_plan == city_v8_rows["forced_plan"]
        and status_city_v8_preflight == city_v8_rows["long"]
        and dict(stages.get("city_only_clean_episode_g0t1") or {}).get("status")
        in {"discovery_passed_default_forced_authorized", "default_completed_action01_authorized", "default_completed_action02_authorized", "default_completed_action03_authorized", "four_action_slate_passed_collection_scale_review_cpu_only", "collection_dispatch_construction_cpu_only_authorized", "collection_dispatch_cpu_accepted_prelaunch_gates_pending", "preflight_passed_one_fresh_discovery_authorized", "discovery_completed_runtime_opportunity_passed_forced_v2_preflight_pending", "discovery_completed_action00_default_forced_authorized", "discovery_completed_action00_default_forced_completed", "discovery_completed_action00_completed_action01_authorized", "discovery_completed_action00_completed_action01_completed", "u500_dispatch_constructed_single_block_preflight_pending", "r13_forced_only_continuation_authorized", R13_HISTORY_STAGE}
    )
    check(
        "status_city_only_clean_episode_default_forced_authority_bound",
        status_city_v8_ok,
        {"authorization": status_city_v8_authorization, "plan": status_city_v8_plan, "preflight": status_city_v8_preflight},
    )
    status_city_v9_auth = dict(status_sources.get("city_only_clean_episode_c3_nondefault_forced_authorization") or {})
    status_city_v9_plan = dict(status_sources.get(f"city_only_clean_episode_action{int(city_v9.get('action_index', -1)):02d}_command_only_plan") or {})
    status_city_v9_preflight = dict(status_sources.get(f"city_only_clean_episode_action{int(city_v9.get('action_index', -1)):02d}_long_budget_preflight") or {})
    status_city_v9_active_ok = (
        city_v9_registry_ok and status_city_v9_auth == city_v9_rows["authorization"]
        and status_city_v9_plan == city_v9_rows["plan"] and status_city_v9_preflight == city_v9_rows["preflight"]
        and dict(stages.get("city_only_clean_episode_g0t1") or {}).get("status") == f"default_completed_action{int(city_v9.get('action_index', -1)):02d}_authorized"
    )
    status_city_slate = dict(status_sources.get("city_only_clean_episode_c3_four_action_slate_audit") or {})
    status_city_action03_result = dict(status_sources.get("city_only_clean_episode_action03_completed_forced_result") or {})
    status_city_action03_audit = dict(status_sources.get("city_only_clean_episode_action03_completed_strict_audit") or {})
    status_city_collection_review = dict(status_sources.get("city_only_collection_scale_review_cityslate") or {})
    status_city_collection_contract = dict(status_sources.get("city_only_collection_contract_cityslate") or {})
    status_city_v9_completed_ok = (
        city_v9_completed_registry_ok and city_slate_registry_ok
        and status_city_v9_auth == city_v9_completed_rows["authorization"]
        and status_city_slate == city_slate_rows["slate_audit"]
        and status_city_action03_result == city_slate_rows["action03_result"]
        and status_city_action03_audit == city_slate_rows["action03_audit"]
        and status_city_collection_review == city_contract_rows["review"]
        and status_city_collection_contract == city_contract_rows["contract"]
        and dict(stages.get("city_only_clean_episode_g0t1") or {}).get("status")
        in {"four_action_slate_passed_collection_scale_review_cpu_only", "collection_dispatch_construction_cpu_only_authorized", "collection_dispatch_cpu_accepted_prelaunch_gates_pending", "preflight_passed_one_fresh_discovery_authorized", "discovery_completed_runtime_opportunity_passed_forced_v2_preflight_pending", "discovery_completed_action00_default_forced_authorized", "discovery_completed_action00_default_forced_completed", "discovery_completed_action00_completed_action01_authorized", "discovery_completed_action00_completed_action01_completed", "u500_dispatch_constructed_single_block_preflight_pending", "r13_forced_only_continuation_authorized", R13_HISTORY_STAGE}
    )
    status_city_v9_ok = status_city_v9_active_ok or status_city_v9_completed_ok
    check("status_city_only_clean_episode_active_nondefault_authority_bound", status_city_v9_ok, {"authorization": status_city_v9_auth, "plan": status_city_v9_plan, "preflight": status_city_v9_preflight})

    failed = [row["id"] for row in checks if not row["passed"]]
    return {
        "schema": "md_qd_swarm_t32_active_authority_consistency_audit_v1",
        "passed": not failed,
        "error_count": len(failed),
        "failed_checks": failed,
        "check_count": len(checks),
        "checks": checks,
        "gate_status": (
            "pass_active_authority_consistency" if not failed else "fail_active_authority_consistency"
        ),
        "claim_boundary": (
            "This audits current authority and dependency bindings only; it is not RL, QD, "
            "performance, validation, or blind evidence."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = audit()
    _atomic_json(args.output.resolve(), report)
    print(json.dumps({
        "output": str(args.output.resolve()),
        "gate_status": report["gate_status"],
        "check_count": report["check_count"],
        "failed_checks": report["failed_checks"],
    }, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
