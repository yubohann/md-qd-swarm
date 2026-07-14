"""Regenerate the dependency-free T32 experiment preregistration registry.

The output is JSON syntax in a ``.yaml`` file. JSON is a YAML 1.2 subset, so
PowerShell and Python can parse it without adding a PyYAML dependency. The
machine contract remains the authority; this registry freezes its experiment-
specific subset together with exact code hashes used for the next study.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl.experiment_protocol import (  # noqa: E402
    DEFAULT_BEHAVIOR_PRESSURE_CONTRACT_PATH,
    DEFAULT_CONTRACT_PATH,
    load_t32_behavior_pressure_contract,
    load_t32_machine_contract,
)


PLAN_DIR = ROOT / "T32_SPLIT_PLANS_2026-07-07"
DEFAULT_OUTPUT = PLAN_DIR / "EXPERIMENT_REGISTRY.yaml"
ACTIVE_EXECUTION_AUTHORITY = PLAN_DIR / "ACTIVE_PLAN_SET_2026-07-12" / "00_INDEX_AND_AUTHORITY.md"
ACTIVE_DOCUMENT_AUTHORITY = PLAN_DIR / "T32_ACTIVE_DOCUMENT_AUTHORITY_2026-07-12.json"
GENERATOR = ROOT / "scripts" / "generate_s4_s5_city_target_density_manifolds.py"
STATIC_RUNNER = ROOT / "scripts" / "run_t32_plan02_v3_profile_static_sanity.py"
REALISM_REGISTRY = PLAN_DIR / "T32_REALISM_CALIBRATION_REGISTRY_2026-07-11.json"
SARENV_SOURCE_BUILDER = ROOT / "scripts" / "build_t32_sarenv_neutral_source_control.py"
SARENV_SOURCE_ARTIFACT = PLAN_DIR / "T32_SARENV_NEUTRAL_SOURCE_CONTROL_2026-07-11.json"
ACTOROFF_JOB_BUILDER = ROOT / "scripts" / "build_t32_actoroff_micro_job_manifest.py"
ACTOROFF_WRAPPER = ROOT / "scripts" / "run_t32_phase03_runtime_actoroff_collection.ps1"
ACTOROFF_PARALLEL_WRAPPER = ROOT / "scripts" / "run_t32_phase03_runtime_actoroff_collection_parallel_shards.ps1"
ACTOROFF_MICRO_LIVE_RUNNER = ROOT / "scripts" / "run_t32_phase03_actoroff_micro_live.py"
ACTOROFF_MICRO_PARALLEL_RUNNER = ROOT / "scripts" / "run_t32_actoroff_micro_parallel.py"
ACTOROFF_LINEAGE_AUDITOR = ROOT / "scripts" / "audit_t32_actoroff_micro_lineage.py"
C2_JOB_MANIFEST_BUILDER = ROOT / "scripts" / "build_t32_forced_oracle_job_manifest_v2.py"
C2_LIVE_RUNNER = ROOT / "scripts" / "run_t32_phase03_forced_oracle_live.py"
C2_PARALLEL_RUNNER = ROOT / "scripts" / "run_t32_phase03_forced_oracle_parallel.py"
C2_MICRO_AUDITOR = ROOT / "scripts" / "audit_t32_c2_forced_oracle_micro.py"
C2A_F9_DIAGNOSTIC_ANNOTATOR = ROOT / "scripts" / "annotate_t32_c2a_f9_diagnostic.py"
C2B_SLATE_BUILDER = ROOT / "scripts" / "build_t32_c2b_slate_job_manifest.py"
C2B_SLATE_LIVE_RUNNER = ROOT / "scripts" / "run_t32_c2b_slate_oracle_live.py"
C2B_SLATE_PARALLEL_RUNNER = ROOT / "scripts" / "run_t32_c2b_slate_oracle_parallel.py"
C2B_SLATE_AUDITOR = ROOT / "scripts" / "audit_t32_c2b_slate_oracle.py"
C2B_SLATE_CONTRACT_SMOKE = ROOT / "scripts" / "smoke_t32_c2b_slate_contract.py"
RUNTIME_LIVE_RUNNER = ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"
CANDIDATE_BUILDER = ROOT / "scripts" / "build_t32_candidate_action_dataset.py"
RUNTIME_PRESSURE_AUDIT = ROOT / "scripts" / "audit_t32_runtime_behavior_pressure.py"
FORMAL_MATRIX = ROOT / "scripts" / "run_s4_s5_e9_live_cf2x_formal_matrix.py"
EXTERNAL_INTERFACE_SMOKE = ROOT / "scripts" / "smoke_t32_external_baseline_interfaces.py"
EXTERNAL_INTERFACE_ARTIFACT = PLAN_DIR / "T32_EXTERNAL_BASELINE_INTERFACE_SMOKE_2026-07-11.json"
DESCRIPTOR_FORMAL_CONTROL_BLOCKER = (
    PLAN_DIR / "T32_DESCRIPTOR_FORMAL_CONTROL_MATRIX_BLOCKER_2026-07-11.json"
)
DESCRIPTOR_CAUSALITY_SMOKE_AUDITOR = ROOT / "scripts" / "audit_t32_descriptor_causality_smoke.py"
DESCRIPTOR_AUDITOR_ROUTE_CELLS_SMOKE = ROOT / "scripts" / "smoke_t32_descriptor_auditor_route_cells_contract.py"
C1B_DATASET_BUILDER = ROOT / "scripts" / "build_t32_c1b_actoroff_fixed_slate_counterfactual_dataset.py"
C1B_ACTOR_TRAINER = ROOT / "scripts" / "train_t32_descriptor_candidate_actor.py"
C1B_SENSITIVITY_AUDITOR = ROOT / "scripts" / "audit_t32_c1b_fixed_slate_actor_sensitivity.py"
C1B_LIVE_MANIFEST_BUILDER = ROOT / "scripts" / "build_t32_c1b_live_fixed_slate_smoke_manifest.py"
C1B_LIVE_ROW_RUNNER = ROOT / "scripts" / "run_t32_c1b_live_fixed_slate_smoke_row.py"
C1B_LIVE_PARALLEL_RUNNER = ROOT / "scripts" / "run_t32_c1b_live_fixed_slate_smoke_parallel.py"
C1B_LIVE_AUDITOR = ROOT / "scripts" / "audit_t32_c1b_live_fixed_slate_smoke.py"
C1B_LIVE_CONTRACT_SMOKE = ROOT / "scripts" / "smoke_t32_c1b_live_fixed_slate_contract.py"
VISUAL_SAFE_BUILDER = ROOT / "scripts" / "build_t32_visual_safe_e8g_runner.py"
VISUAL_SAFE_V2 = ROOT / "scripts" / "generated" / "run_s4_s5_e8g_live_cf2x_city_policy_visual_safe_v2.py"
VISUAL_SAFE_V3 = ROOT / "scripts" / "generated" / "run_s4_s5_e8g_live_cf2x_city_policy_visual_safe_v3.py"
C2D_VISUAL_GUARD_REPAIR_RUNNER = ROOT / "scripts" / "run_t32_c2d_visual_guard_repair_external_contact_live.py"
C2D_VISUAL_GUARD_REPAIR_SMOKE = ROOT / "scripts" / "smoke_t32_c2d_visual_guard_repair_contract.py"
C2B_V3_EXTERNAL_RUNNER = ROOT / "scripts" / "run_t32_c2b_v3_external_contact_live.py"
C2B_V3_MANIFEST_BUILDER = ROOT / "scripts" / "build_t32_c2b_v3_slate_job_manifest.py"
C2B_V3_LIVE_RUNNER = ROOT / "scripts" / "run_t32_c2b_v3_slate_oracle_live.py"
C2B_V3_PARALLEL_RUNNER = ROOT / "scripts" / "run_t32_c2b_v3_slate_oracle_parallel.py"
C2B_V3_AUDITOR = ROOT / "scripts" / "audit_t32_c2b_v3_slate_oracle.py"
C2B_V3_CONTRACT_SMOKE = ROOT / "scripts" / "smoke_t32_c2b_v3_visual_guard_contract.py"
C1B_DATASET_REPORT = ROOT / "paper_notes" / "t32_c1b_actoroff_fixed_slate_counterfactual_g1t1_20260711" / "dataset_report.json"
C1B_TRAINING_REPORT = ROOT / "paper_notes" / "t32_descriptor_candidate_actor_c1b_actoroff_fixedslate_balanced_g1t1_h384_e60_b16_20260711" / "training_report.json"
C1B_SENSITIVITY_GATE = C1B_TRAINING_REPORT.parent / "fixed_slate_actor_sensitivity.json"
C1B_LIVE_MANIFEST = ROOT / "paper_notes" / "t32_c1b_live_fixed_slate_smoke_v2_20260711" / "c1b_live_fixed_slate_job_manifest.json"
C1B_LIVE_CONTRACT_SMOKE_ARTIFACT = C1B_LIVE_MANIFEST.parent / "contract_smoke.json"
C2B_V3_MANIFEST = ROOT / "paper_notes" / "t32_c2bv3_slate_oracle_micro_20260711_r3" / "c2b_v3_slate_job_manifest.json"
C2B_V3_CONTRACT_SMOKE_ARTIFACT = C2B_V3_MANIFEST.parent / "visual_guard_contract_smoke.json"
C2B_CONFIRMATORY_V2_PREREGISTRATION = PLAN_DIR / "T32_C2B_CONFIRMATORY_PREREGISTRATION_V2_2026-07-11.json"
C2B_CONFIRMATORY_V2_AUDITOR = ROOT / "scripts" / "audit_t32_c2b_confirmatory_preregistration.py"
C2B_CONFIRMATORY_ACTIVE_MICRO_INHERITANCE_SMOKE_SCRIPT = (
    ROOT / "scripts" / "smoke_t32_c2b_confirmatory_active_micro_inheritance.py"
)
C2B_SEED_FRESHNESS_AUDITOR = ROOT / "scripts" / "audit_t32_c2_seed_freshness.py"
C2B_CONFIRMATORY_V2_ROOT = ROOT / "paper_notes" / "t32_c2b_confirmatory_preregistration_v2_20260711"
C2B_CONFIRMATORY_V2_AUDIT = C2B_CONFIRMATORY_V2_ROOT / "preregistration_audit.json"
C2B_CONFIRMATORY_ACTIVE_MICRO_INHERITANCE_SMOKE = (
    C2B_CONFIRMATORY_V2_ROOT / "active_micro_inheritance_smoke.json"
)
C2B_SEED_FRESHNESS_AUDIT = C2B_CONFIRMATORY_V2_ROOT / "c2_seed_freshness_audit.json"
C2B_CONFIRMATORY_STATUS_GUARD_SMOKE = C2B_CONFIRMATORY_V2_ROOT / "status_guard_smoke.json"
C2B_CONFIRMATORY_STATISTICS_MODULE = ROOT / "method" / "t32_qd_rl" / "c2b_confirmatory_statistics.py"
C2B_CONFIRMATORY_STATISTICS_SMOKE_SCRIPT = ROOT / "scripts" / "smoke_t32_c2b_confirmatory_statistics.py"
C2B_CONFIRMATORY_STATISTICS_SMOKE = C2B_CONFIRMATORY_V2_ROOT / "confirmatory_statistics_smoke.json"
C2B_CONFIRMATORY_MANIFEST_BUILDER = ROOT / "scripts" / "build_t32_c2b_confirmatory_slate_job_manifest.py"
C2B_CONFIRMATORY_LIVE_RUNNER = ROOT / "scripts" / "run_t32_c2b_confirmatory_slate_oracle_live.py"
C2B_CONFIRMATORY_PARALLEL_RUNNER = ROOT / "scripts" / "run_t32_c2b_confirmatory_slate_oracle_parallel.py"
C2B_CONFIRMATORY_ORACLE_AUDITOR = ROOT / "scripts" / "audit_t32_c2b_confirmatory_oracle.py"
C2B_CONFIRMATORY_EXECUTION_SMOKE_SCRIPT = ROOT / "scripts" / "smoke_t32_c2b_confirmatory_execution_contract.py"
C2B_CONFIRMATORY_EXECUTION_SMOKE = C2B_CONFIRMATORY_V2_ROOT / "confirmatory_execution_contract_smoke.json"
C3_TRAINING_EVIDENCE_BUILDER = ROOT / "scripts" / "build_t32_c3_training_evidence_manifest.py"
C3_DEVELOPMENT_MANIFEST_BUILDER = ROOT / "scripts" / "build_t32_c3_development_job_manifest.py"
C3_DEVELOPMENT_AUTHORIZATION = PLAN_DIR / "T32_C3_DEVELOPMENT_AUTHORIZATION_2026-07-12.json"
C3_DEVELOPMENT_MANIFEST = (
    ROOT / "paper_notes" / "t32_plan19_c3_development_collection_20260712" / "c3_development_job_manifest_v5.json"
)
C3_DEVELOPMENT_MANIFEST_SMOKE_SCRIPT = ROOT / "scripts" / "smoke_t32_c3_development_job_manifest.py"
C3_DEVELOPMENT_MANIFEST_SMOKE = (
    C3_DEVELOPMENT_MANIFEST.parent / "c3_development_manifest_contract_smoke_v5.json"
)
C3_COLLECTION_EXECUTOR_SMOKE = (
    C3_DEVELOPMENT_MANIFEST.parent / "c3_collection_executor_contract_smoke_v1.json"
)
C3_COLLECTION_DISPATCH_BUILDER = ROOT / "scripts" / "build_t32_c3_collection_dispatch_manifest.py"
C3_CANDIDATE_DISCOVERY_RUNNER = ROOT / "scripts" / "run_t32_c3_candidate_discovery.py"
C3_FORCED_RETURN_RUNNER = ROOT / "scripts" / "run_t32_c3_forced_return_label.py"
C3_COLLECTION_EXECUTOR_SMOKE_SCRIPT = ROOT / "scripts" / "smoke_t32_c3_collection_executor.py"
C3_RETURN_SUPERVISED_WRAPPER = ROOT / "scripts" / "run_t32_phase03_return_supervised_retrain.ps1"
C3_CONFIRMATORY_BRIDGE_SMOKE_SCRIPT = ROOT / "scripts" / "smoke_t32_c3_confirmatory_data_contract_bridge.py"
C3_STATUS_SCHEMA_BRIDGE_SMOKE_SCRIPT = ROOT / "scripts" / "smoke_t32_current_status_confirmatory_schema_bridge.py"
C3_CONFIRMATORY_BRIDGE_SMOKE = (
    ROOT / "paper_notes" / "t32_c3_contract_preflight_20260711" / "c2b_confirmatory_data_contract_bridge_smoke.json"
)
C3_STATUS_SCHEMA_BRIDGE_SMOKE = (
    ROOT / "paper_notes" / "t32_c3_contract_preflight_20260711" / "current_status_confirmatory_schema_bridge_smoke.json"
)
QD_ARCHIVE_MODULE = ROOT / "method" / "t32_qd_rl" / "qd_archive.py"
QD_ARCHIVE_PERSISTENCE_SMOKE_SCRIPT = ROOT / "scripts" / "smoke_t32_qd_archive_persistence.py"
C4_C5_STATUS_AUDITOR = ROOT / "scripts" / "audit_t32_c4_c5_implementation_status.py"
C4_C5_STATUS_ROOT = ROOT / "paper_notes" / "t32_c4_c5_implementation_status_20260711"
QD_ARCHIVE_PERSISTENCE_SMOKE = C4_C5_STATUS_ROOT / "qd_archive_persistence_smoke.json"
C4_C5_STATUS_ARTIFACT = PLAN_DIR / "T32_C4_C5_IMPLEMENTATION_STATUS_AUDIT_2026-07-11.json"
POST_C2BV4_HANDOFF_SUPERVISOR = ROOT / "scripts" / "run_t32_post_c2bv4_handoff.ps1"
POST_C2BV4_HANDOFF_STATUS = (
    ROOT / "paper_notes" / "t32_post_c2bv4_handoff_20260711" / "handoff_status.json"
)
C2B_V4_TIMEOUT_BUILDER = ROOT / "scripts" / "build_t32_c2b_v4_timeout_slate_job_manifest.py"
C2B_V4_TIMEOUT_LIVE_RUNNER = ROOT / "scripts" / "run_t32_c2b_v4_timeout_slate_oracle_live.py"
C2B_V4_TIMEOUT_PARALLEL_RUNNER = ROOT / "scripts" / "run_t32_c2b_v4_timeout_slate_oracle_parallel.py"
C2B_V4_TIMEOUT_AUDITOR = ROOT / "scripts" / "audit_t32_c2b_v4_timeout_slate_oracle.py"
C2B_V4_TIMEOUT_SMOKE_SCRIPT = ROOT / "scripts" / "smoke_t32_c2b_v4_timeout_contract.py"
C2B_V4_TIMEOUT_ROOT = ROOT / "paper_notes" / "t32_c2bv4_slate_oracle_micro_timeout7200_20260711_r4"
C2B_V4_TIMEOUT_MANIFEST = C2B_V4_TIMEOUT_ROOT / "c2b_v4_timeout_slate_job_manifest.json"
C2B_V4_TIMEOUT_SMOKE = C2B_V4_TIMEOUT_ROOT / "timeout_contract_smoke.json"
C2B_V4_EARLY_FUTILITY_AUDITOR = ROOT / "scripts" / "audit_t32_c2b_micro_early_futility.py"
C2B_V4_EARLY_FUTILITY_SUMMARY = C2B_V4_TIMEOUT_ROOT / "c2b_micro_early_futility_summary.json"
C2B_V4_EARLY_FUTILITY_GATE = C2B_V4_TIMEOUT_ROOT / "c2b_micro_gate.json"
C2C_VALUE_SLATE_MODULE = ROOT / "method" / "t32_qd_rl" / "candidate_value_slate.py"
C2C_VALUE_SLATE_SMOKE_SCRIPT = ROOT / "scripts" / "smoke_t32_c2c_value_slate.py"
C2C_VALUE_SLATE_SMOKE = ROOT / "debug" / "t32_c2c_value_slate_smoke_20260711" / "smoke.json"
C2D_U440_MANIFEST_BUILDER = ROOT / "scripts" / "build_t32_c2d_u440_manifest.py"
C2D_U440_SEED_SLATE_RUNNER = ROOT / "scripts" / "run_t32_c2d_u440_seed_slates.py"
C2D_U440_ORACLE_AUDITOR = ROOT / "scripts" / "audit_t32_c2d_u440_oracle.py"
LAYOUT_FAMILY_ROOT = ROOT / "paper_notes" / "t32_rivermark_layout_family_20260712"
LAYOUT_FAMILY_SUMMARY = LAYOUT_FAMILY_ROOT / "rivermark_layout_family.json"
LAYOUT_FAMILY_LIVE_VALIDATION = LAYOUT_FAMILY_ROOT / "rivermark_layout_family_live_validation_summary.json"
LAYOUT_SPLIT_CONTRACT = PLAN_DIR / "T32_LAYOUT_SPLIT_AND_BUDGET_CONTRACT_2026-07-12.json"
LAYOUT_COMPOSER = ROOT / "scripts" / "build_t32_rivermark_layout_family.py"
LAYOUT_SPLIT_BUILDER = ROOT / "scripts" / "build_t32_layout_split_allocation.py"
CROSS_MAP_QDRL_ANALYZER = ROOT / "scripts" / "analyze_t32_cross_map_qdrl_interaction.py"
LAYOUT_SARENV_GEOMETRY_EXPORTER = ROOT / "scripts" / "build_t32_rivermark_layout_sarenv_public_geometry.py"
LAYOUT_SARENV_GEOMETRY_INDEX = LAYOUT_FAMILY_ROOT / "sarenv_public_geometry" / "index.json"
LAYOUT_TARGET_PAIR_BUILDER = ROOT / "scripts" / "build_t32_rivermark_layout_target_pair_smoke.py"
LAYOUT_TARGET_PAIR_SMOKE = ROOT / "paper_notes" / "t32_rivermark_layout_target_pair_smoke_20260712" / "target_pair_smoke_index.json"
LAYOUT_PHASE1_ROOT = ROOT / "paper_notes" / "t32_rivermark_layout_live_target_guard_phase1_20260712"
LAYOUT_PHASE1_PHYSICAL_VIDEO_SUMMARY = LAYOUT_PHASE1_ROOT / "six_cell_phase1_physical_video_summary_v3.json"
LAYOUT_PHASE1_CERTIFIED_CELLS = {
    ("L0", "G0"),
    ("L0", "G1"),
    ("L3", "G0"),
    ("L3", "G1"),
    ("L4", "G0"),
    ("L4", "G1"),
}
LAYOUT_PHASE1_EXTENSION_SUMMARY = (
    ROOT
    / "paper_notes"
    / "t32_rivermark_layout_live_target_guard_required_l1_l2_l5_v3_20260712"
    / "phase0_l1_l2_l5_physical_video_summary_v1.json"
)
LAYOUT_PHASE1_EXTENSION_CELLS = {
    ("L1", "G0"),
    ("L1", "G1"),
    ("L2", "G0"),
    ("L2", "G1"),
    ("L5", "G0"),
    ("L5", "G1"),
}
LAYOUT_ALL_DEVELOPMENT_CERTIFIED_CELLS = (
    LAYOUT_PHASE1_CERTIFIED_CELLS | LAYOUT_PHASE1_EXTENSION_CELLS
)
LAYOUT_TRAIN_IDS = {"L0", "L1", "L2", "L3"}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _reject_non_finite(value: str) -> None:
    raise ValueError(f"Non-finite JSON number is forbidden: {value}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for key, value in pairs:
        if key in payload:
            raise ValueError(f"Duplicate JSON key is forbidden: {key!r}")
        payload[key] = value
    return payload


def _read_json_object(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as handle:
        payload = json.load(
            handle,
            parse_constant=_reject_non_finite,
            object_pairs_hook=_reject_duplicate_keys,
        )
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def _strict_json_text(payload: dict[str, Any]) -> str:
    # ASCII JSON remains unambiguous under Windows PowerShell 5's default ANSI read.
    return json.dumps(
        payload,
        indent=2,
        sort_keys=True,
        ensure_ascii=True,
        allow_nan=False,
    ) + "\n"


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path.resolve())


def _source(path: Path) -> dict[str, Any]:
    return {
        "path": _rel(path),
        "sha256": _sha256(path),
        "size_bytes": path.stat().st_size,
    }


def _assert_direct_dependencies(output: Path, dependencies: dict[str, Path]) -> None:
    output_resolved = output.resolve()
    status_paths = {
        (PLAN_DIR / "CURRENT_STATUS.json").resolve(),
        (PLAN_DIR / "CURRENT_STATUS.md").resolve(),
    }
    for name, path in dependencies.items():
        resolved = path.resolve()
        if resolved == output_resolved:
            raise ValueError(f"Registry dependency cycle: {name} points to {output}")
        if resolved in status_paths:
            raise ValueError(
                f"Registry must not depend on generated CURRENT_STATUS: {name}={path}"
            )
        if not resolved.is_file():
            raise FileNotFoundError(f"Registry dependency is missing: {name}={path}")


def _build_legacy_registry() -> dict[str, Any]:
    _read_json_object(Path(DEFAULT_CONTRACT_PATH))
    _read_json_object(Path(DEFAULT_BEHAVIOR_PRESSURE_CONTRACT_PATH))
    contract = load_t32_machine_contract(DEFAULT_CONTRACT_PATH)
    pressure = load_t32_behavior_pressure_contract(DEFAULT_BEHAVIOR_PRESSURE_CONTRACT_PATH)
    configured_output = ROOT / str(
        (contract.get("authority") or {}).get("experiment_registry") or ""
    )
    if configured_output.resolve() != DEFAULT_OUTPUT.resolve():
        raise ValueError(
            "Machine contract experiment_registry path does not match the canonical output: "
            f"{configured_output} != {DEFAULT_OUTPUT}"
        )
    dependencies = {
        "machine_contract": Path(DEFAULT_CONTRACT_PATH),
        "behavior_pressure_contract": Path(DEFAULT_BEHAVIOR_PRESSURE_CONTRACT_PATH),
        "realism_registry": REALISM_REGISTRY,
        "sarenv_source_artifact": SARENV_SOURCE_ARTIFACT,
        "external_interface_artifact": EXTERNAL_INTERFACE_ARTIFACT,
        "descriptor_formal_control_blocker": DESCRIPTOR_FORMAL_CONTROL_BLOCKER,
        "generator": GENERATOR,
        "static_runner": STATIC_RUNNER,
        "sarenv_source_builder": SARENV_SOURCE_BUILDER,
        "actoroff_job_builder": ACTOROFF_JOB_BUILDER,
        "actoroff_wrapper": ACTOROFF_WRAPPER,
        "actoroff_parallel_wrapper": ACTOROFF_PARALLEL_WRAPPER,
        "actoroff_micro_live_runner": ACTOROFF_MICRO_LIVE_RUNNER,
        "actoroff_micro_parallel_runner": ACTOROFF_MICRO_PARALLEL_RUNNER,
        "actoroff_lineage_auditor": ACTOROFF_LINEAGE_AUDITOR,
        "c2a_f9_diagnostic_annotator": C2A_F9_DIAGNOSTIC_ANNOTATOR,
        "c2b_slate_contract_smoke": C2B_SLATE_CONTRACT_SMOKE,
        "runtime_live_runner": RUNTIME_LIVE_RUNNER,
        "candidate_builder": CANDIDATE_BUILDER,
        "runtime_pressure_audit": RUNTIME_PRESSURE_AUDIT,
        "formal_matrix": FORMAL_MATRIX,
        "external_interface_smoke": EXTERNAL_INTERFACE_SMOKE,
        "descriptor_causality_smoke_auditor": DESCRIPTOR_CAUSALITY_SMOKE_AUDITOR,
        "descriptor_auditor_route_cells_smoke": DESCRIPTOR_AUDITOR_ROUTE_CELLS_SMOKE,
        "c2b_confirmatory_v2_preregistration": C2B_CONFIRMATORY_V2_PREREGISTRATION,
        "c2b_confirmatory_v2_auditor": C2B_CONFIRMATORY_V2_AUDITOR,
        "c2b_seed_freshness_auditor": C2B_SEED_FRESHNESS_AUDITOR,
        "c2b_confirmatory_v2_audit": C2B_CONFIRMATORY_V2_AUDIT,
        "c2b_seed_freshness_audit": C2B_SEED_FRESHNESS_AUDIT,
        "c2b_confirmatory_status_guard_smoke": C2B_CONFIRMATORY_STATUS_GUARD_SMOKE,
        "c2b_confirmatory_statistics_module": C2B_CONFIRMATORY_STATISTICS_MODULE,
        "c2b_confirmatory_statistics_smoke_script": C2B_CONFIRMATORY_STATISTICS_SMOKE_SCRIPT,
        "c2b_confirmatory_statistics_smoke": C2B_CONFIRMATORY_STATISTICS_SMOKE,
        "c2b_confirmatory_manifest_builder": C2B_CONFIRMATORY_MANIFEST_BUILDER,
        "c2b_confirmatory_live_runner": C2B_CONFIRMATORY_LIVE_RUNNER,
        "c2b_confirmatory_parallel_runner": C2B_CONFIRMATORY_PARALLEL_RUNNER,
        "c2b_confirmatory_oracle_auditor": C2B_CONFIRMATORY_ORACLE_AUDITOR,
        "c2b_confirmatory_execution_smoke_script": C2B_CONFIRMATORY_EXECUTION_SMOKE_SCRIPT,
        "c2b_confirmatory_execution_smoke": C2B_CONFIRMATORY_EXECUTION_SMOKE,
        "c2b_v4_timeout_builder": C2B_V4_TIMEOUT_BUILDER,
        "c2b_v4_timeout_live_runner": C2B_V4_TIMEOUT_LIVE_RUNNER,
        "c2b_v4_timeout_parallel_runner": C2B_V4_TIMEOUT_PARALLEL_RUNNER,
        "c2b_v4_timeout_auditor": C2B_V4_TIMEOUT_AUDITOR,
        "c2b_v4_timeout_smoke_script": C2B_V4_TIMEOUT_SMOKE_SCRIPT,
        "c2b_v4_timeout_manifest": C2B_V4_TIMEOUT_MANIFEST,
        "c2b_v4_timeout_smoke": C2B_V4_TIMEOUT_SMOKE,
        "c2b_v4_early_futility_auditor": C2B_V4_EARLY_FUTILITY_AUDITOR,
        "c2b_v4_early_futility_summary": C2B_V4_EARLY_FUTILITY_SUMMARY,
        "c2b_v4_early_futility_gate": C2B_V4_EARLY_FUTILITY_GATE,
        "c2c_value_slate_module": C2C_VALUE_SLATE_MODULE,
        "c2c_value_slate_smoke_script": C2C_VALUE_SLATE_SMOKE_SCRIPT,
        "c2c_value_slate_smoke": C2C_VALUE_SLATE_SMOKE,
        "c2d_u440_manifest_builder": C2D_U440_MANIFEST_BUILDER,
        "c2d_u440_seed_slate_runner": C2D_U440_SEED_SLATE_RUNNER,
        "c2d_u440_oracle_auditor": C2D_U440_ORACLE_AUDITOR,
        "c3_development_manifest_builder": C3_DEVELOPMENT_MANIFEST_BUILDER,
        "c3_development_authorization": C3_DEVELOPMENT_AUTHORIZATION,
        "c3_development_manifest": C3_DEVELOPMENT_MANIFEST,
        "c3_development_manifest_smoke_script": C3_DEVELOPMENT_MANIFEST_SMOKE_SCRIPT,
        "c3_development_manifest_smoke": C3_DEVELOPMENT_MANIFEST_SMOKE,
        "visual_safe_runner_v3": VISUAL_SAFE_V3,
        "c2d_visual_guard_repair_runner": C2D_VISUAL_GUARD_REPAIR_RUNNER,
        "c2d_visual_guard_repair_smoke": C2D_VISUAL_GUARD_REPAIR_SMOKE,
        "layout_family_summary": LAYOUT_FAMILY_SUMMARY,
        "layout_family_live_validation": LAYOUT_FAMILY_LIVE_VALIDATION,
        "layout_split_contract": LAYOUT_SPLIT_CONTRACT,
        "layout_composer": LAYOUT_COMPOSER,
        "layout_split_builder": LAYOUT_SPLIT_BUILDER,
        "cross_map_qdrl_analyzer": CROSS_MAP_QDRL_ANALYZER,
        "layout_sarenv_geometry_exporter": LAYOUT_SARENV_GEOMETRY_EXPORTER,
        "layout_sarenv_geometry_index": LAYOUT_SARENV_GEOMETRY_INDEX,
        "layout_target_pair_builder": LAYOUT_TARGET_PAIR_BUILDER,
        "layout_target_pair_smoke": LAYOUT_TARGET_PAIR_SMOKE,
        "layout_phase1_physical_video_summary": LAYOUT_PHASE1_PHYSICAL_VIDEO_SUMMARY,
    }
    _assert_direct_dependencies(DEFAULT_OUTPUT, dependencies)
    prereg = dict(contract["preregistration_contract"])
    split = dict(contract["split_contract"])
    profile = dict(contract["profile_contract"])
    codesign = dict(contract["codesign_contract"])
    resources = dict(contract["resource_contract"])
    c2b_micro_study = dict(contract["c2b_slate_micro_study"])
    combinations = pressure["combination_registry"]
    realism = _read_json_object(REALISM_REGISTRY)
    realism_promotion = dict(realism.get("promotion_evidence") or {})
    external_interface = _read_json_object(EXTERNAL_INTERFACE_ARTIFACT)
    external_counts = dict(external_interface.get("counts") or {})
    descriptor_formal_blocker = _read_json_object(DESCRIPTOR_FORMAL_CONTROL_BLOCKER)
    descriptor_matrix = dict(descriptor_formal_blocker.get("minimum_control_matrix_v2") or {})
    descriptor_permissions = dict(descriptor_formal_blocker.get("permissions") or {})
    layout_summary = _read_json_object(LAYOUT_FAMILY_SUMMARY)
    layout_live_validation = _read_json_object(LAYOUT_FAMILY_LIVE_VALIDATION)
    layout_split_contract = _read_json_object(LAYOUT_SPLIT_CONTRACT)
    layout_target_pair_smoke = _read_json_object(LAYOUT_TARGET_PAIR_SMOKE)
    layout_phase1_summary = _read_json_object(LAYOUT_PHASE1_PHYSICAL_VIDEO_SUMMARY)
    if (
        str(layout_summary.get("layout_version")) != "t32_rivermark_layout_family_v3_20260712"
        or len(list(layout_summary.get("layouts") or [])) != 10
        or str(layout_live_validation.get("gate_status"))
        != "pass_geometry_multiview_human_review_live_target_guards_pending"
        or int(layout_live_validation.get("captured_screenshot_count", 0)) != 80
        or str(layout_split_contract.get("gate_status")) != "pass_layout_split_budget_contract"
        or list(layout_split_contract.get("errors") or [])
        or str(layout_target_pair_smoke.get("gate_status"))
        != "pass_layout_local_g0_g1_target_pair_construction"
        or len(list(layout_target_pair_smoke.get("layouts") or [])) != 6
    ):
        raise ValueError("Rivermark layout v3 summary, visual family gate, or balanced split contract is stale")
    phase1_static_cells = {
        (str(row.get("layout_id")), str(row.get("geometry_owner")))
        for row in list(layout_phase1_summary.get("jobs") or [])
        if isinstance(row, dict)
    }
    phase1_physical_cells = {
        (str(row.get("layout_id")), str(row.get("geometry_owner"))): row
        for row in list(layout_phase1_summary.get("physical_jobs") or [])
        if isinstance(row, dict)
    }
    if (
        str(layout_phase1_summary.get("schema"))
        != "md_qd_swarm_t32_rivermark_layout_live_target_guard_summary_v1"
        or str(layout_phase1_summary.get("gate_status"))
        != "pass_phase1_layout_target_live_guard"
        or int(layout_phase1_summary.get("completed_job_count", -1)) != 6
        or int(layout_phase1_summary.get("expected_job_count", -1)) != 6
        or layout_phase1_summary.get("physical_contact_trajectory_video_guard_passed") is not True
        or phase1_static_cells != LAYOUT_PHASE1_CERTIFIED_CELLS
        or set(phase1_physical_cells) != LAYOUT_PHASE1_CERTIFIED_CELLS
    ):
        raise ValueError("Rivermark Phase-1 physical/video summary is stale or has unexpected cell coverage")
    for cell, row in phase1_physical_cells.items():
        checks = dict(row.get("checks") or {})
        video = dict(row.get("video") or {})
        observed = dict(row.get("observed") or {})
        segments = list(row.get("segments") or [])
        if (
            row.get("physical_execution_guard_passed") is not True
            or row.get("physical_contact_trajectory_video_guard_passed") is not True
            or int(video.get("nonblank_frame_count", 0)) != 16
            or len(list(video.get("keyframes") or [])) != 3
            or int(observed.get("physics_steps", 0)) <= 0
            or float(observed.get("max_aggregate_contact_force_n", float("inf"))) > 0.2
            or float(observed.get("min_proxy_clearance_m", -1.0)) < 0.75
            or not all(bool(value) for value in checks.values())
            or len(segments) != 3
            or any(
                not isinstance(segment, dict)
                or segment.get("reached") is not True
                or int(segment.get("physics_steps", 0)) <= 0
                for segment in segments
            )
        ):
            raise ValueError(f"Rivermark Phase-1 physical/video row is incomplete: {cell}")
    if (
        str(descriptor_formal_blocker.get("schema"))
        != "md_qd_swarm_t32_descriptor_formal_control_matrix_blocker_v1"
        or int(descriptor_matrix.get("minimum_complete_row_count", 0)) != 300
        or descriptor_permissions.get("formal_descriptor_execution_allowed") is not False
    ):
        raise ValueError("Descriptor formal-control blocker is missing, stale, or permissive")

    registered_hypotheses: dict[str, Any] = {}
    for combination_id in ("frozen_v2b_control", "qd_hypothesis", "rl_hypothesis", "hybrid_hypothesis"):
        row = dict(combinations[combination_id])
        registered_hypotheses[combination_id] = {
            "profile_id": row["profile_id"],
            "status": row["status"],
            "hypothesis_axes": list(row.get("hypothesis_axes") or []),
            "static_selection_axes": list(row.get("static_selection_axes") or []),
            "runtime_intervention_axes": list(row.get("runtime_intervention_axes") or []),
            "proposal_axes": list(row.get("proposal_axes") or []),
            "actoroff_micro_probe_allowed": bool(row.get("actoroff_micro_probe_allowed", False)),
        }

    expected_c2b_seeds = [2026079252, 2026079253, 2026079254, 2026079255]
    expected_c2b_combinations = {"G0T1": "rl_hypothesis", "G1T1": "hybrid_hypothesis"}
    c2b_cells = dict(c2b_micro_study.get("scenario_cells") or {})
    c2b_seed_block = list(c2b_micro_study.get("base_seed_block") or [])
    c2b_study_errors = []
    if str(c2b_micro_study.get("study_id")) != "t32_c2b_slate_micro_train_innerdev9252_9255_20260711":
        c2b_study_errors.append("unexpected C2b micro study id")
    if c2b_seed_block != expected_c2b_seeds:
        c2b_study_errors.append("C2b micro base seed block is not frozen")
    if not bool(c2b_micro_study.get("shared_base_seed_block_required")):
        c2b_study_errors.append("C2b micro must share the base seed block across G0T1/G1T1")
    if set(c2b_cells) != set(expected_c2b_combinations):
        c2b_study_errors.append("C2b micro scenario cells are incomplete")
    for scenario, combination_id in expected_c2b_combinations.items():
        row = dict(c2b_cells.get(scenario) or {})
        pressure_row = dict(combinations.get(combination_id) or {})
        if (
            str(row.get("combination_id")) != combination_id
            or str(row.get("profile_id")) != str(pressure_row.get("profile_id"))
            or list(row.get("base_seeds") or []) != expected_c2b_seeds
        ):
            c2b_study_errors.append(f"C2b micro {scenario} binding is stale")
    if (
        int(c2b_micro_study.get("jobs_per_scenario", 0)) != 4
        or int(c2b_micro_study.get("job_count", 0)) != 8
        or int(c2b_micro_study.get("live_action_row_count", 0)) != 32
        or str(c2b_micro_study.get("decision_context")) != "runtime_retask"
        or str(c2b_micro_study.get("decision_timing_selection_rule"))
        != "fixed_first_scheduled_runtime_retask_u24_v1"
        or int(c2b_micro_study.get("decision_update_index", -1)) != 24
    ):
        c2b_study_errors.append("C2b micro row/timing preregistration is stale")
    if not set(expected_c2b_seeds).issubset(set(split["train_partition"]["inner_dev_seeds"])):
        c2b_study_errors.append("C2b micro seeds are outside train_innerdev32")
    if c2b_study_errors:
        raise ValueError("Invalid c2b_slate_micro_study: " + "; ".join(c2b_study_errors))

    registry = {
        "schema": str(prereg["registry_schema"]),
        "serialization": str(prereg["serialization"]),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "authority": {
            "machine_contract": _source(Path(DEFAULT_CONTRACT_PATH)),
            "behavior_pressure_contract": _source(Path(DEFAULT_BEHAVIOR_PRESSURE_CONTRACT_PATH)),
            "descriptor_formal_control_blocker": _source(DESCRIPTOR_FORMAL_CONTROL_BLOCKER),
            "c3_development_authorization": _source(C3_DEVELOPMENT_AUTHORIZATION),
            "rule": "Regenerate this file after any contract or registered-code change; do not hand-edit experimental outcomes into it.",
        },
        "study": {
            "active_study_version": prereg["active_study_version"],
            "codesign_round_index": int(prereg["codesign_round_index"]),
            "codesign_round_status": prereg["codesign_round_status"],
            "maximum_codesign_rounds": int(prereg["maximum_codesign_rounds"]),
            "validation64_use_count": int(prereg["validation64_use_count"]),
            "validation64_study_claim_family_use_count": int(
                prereg["validation64_study_claim_family_use_count"]
            ),
            "validation64_study_claim_family_use_cap": int(
                prereg["validation64_study_claim_family_use_cap"]
            ),
            "validation64_version_bump_reset_allowed": bool(
                prereg["validation64_version_bump_reset_allowed"]
            ),
            "blind128_use_count": int(prereg["blind128_use_count"]),
        },
        "split_and_seeds": {
            "profile_calibration_seeds": list(split["profile_calibration_seeds"]),
            "profile_holdout_seeds": list(split["profile_holdout_seeds"]),
            "train_innerdev32_seeds": list(split["train_partition"]["inner_dev_seeds"]),
            "validation64_role": split["validation_partition"]["role"],
            "blind128_role": split["blind_partition"]["role"],
        },
        "layout_family_and_cross_map": {
            "layout_summary": _source(LAYOUT_FAMILY_SUMMARY),
            "layout_live_validation": _source(LAYOUT_FAMILY_LIVE_VALIDATION),
            "layout_split_contract": _source(LAYOUT_SPLIT_CONTRACT),
            "phase1_physical_video_summary": _source(LAYOUT_PHASE1_PHYSICAL_VIDEO_SUMMARY),
            "layout_version": "t32_rivermark_layout_family_v3_20260712",
            "train_layout_ids": ["L0", "L1", "L2", "L3"],
            "inner_dev_layout_ids": ["L4", "L5"],
            "validation_layout_ids": ["L6", "L7"],
            "blind_layout_ids": ["L8", "L9"],
            "primary_estimand": "map_macro_paired_method_QxR_interaction",
            "worst_layout_effect_required": True,
            "pooled_row_micro_average_primary_forbidden": True,
            "layout_composer": _source(LAYOUT_COMPOSER),
            "layout_split_builder": _source(LAYOUT_SPLIT_BUILDER),
            "cross_map_qdrl_analyzer": _source(CROSS_MAP_QDRL_ANALYZER),
            "sarenv_public_geometry_exporter": _source(LAYOUT_SARENV_GEOMETRY_EXPORTER),
            "sarenv_public_geometry_index": _source(LAYOUT_SARENV_GEOMETRY_INDEX),
            "target_pair_builder": _source(LAYOUT_TARGET_PAIR_BUILDER),
            "target_pair_construction_smoke": _source(LAYOUT_TARGET_PAIR_SMOKE),
            "phase1_certified_layout_cells": [
                {"layout_id": layout_id, "geometry_owner": geometry_owner}
                for layout_id, geometry_owner in sorted(LAYOUT_PHASE1_CERTIFIED_CELLS)
            ],
            "phase1_certified_layout_ids": ["L0", "L3", "L4"],
            "unguarded_train_layout_ids": sorted(LAYOUT_TRAIN_IDS - {"L0", "L3"}),
            "all_train_layout_live_guard_passed": False,
            "live_target_gate_boundary": "durable Phase-1 physical/replay pass covers L0/L3/L4 x G0/G1 only; L1/L2 x G0/G1 must pass the same guard before the frozen L0-L3 C3 collection may execute",
        },
        "registered_c2b_slate_micro_study": c2b_micro_study,
        "registered_c2b_confirmatory_v2": {
            "preregistration": _source(C2B_CONFIRMATORY_V2_PREREGISTRATION),
            "preregistration_audit": _source(C2B_CONFIRMATORY_V2_AUDIT),
            "seed_freshness_audit": _source(C2B_SEED_FRESHNESS_AUDIT),
            "status_guard_smoke": _source(C2B_CONFIRMATORY_STATUS_GUARD_SMOKE),
            "statistics_module": _source(C2B_CONFIRMATORY_STATISTICS_MODULE),
            "statistics_smoke": _source(C2B_CONFIRMATORY_STATISTICS_SMOKE),
            "frozen_micro_job_manifest": _source(C2B_V3_MANIFEST),
            "active_micro_job_manifest": _source(C2B_V4_TIMEOUT_MANIFEST),
            "active_micro_inheritance_smoke": _source(C2B_CONFIRMATORY_ACTIVE_MICRO_INHERITANCE_SMOKE),
            "rule": (
                "The historical machine-contract micro block is provenance only. Confirmatory disjointness "
                "is evaluated against the active C2b-v4 seeds after deterministic proof that v4 is only a "
                "timeout amendment of the frozen v3 science payload."
            ),
        },
        "registered_hypotheses": registered_hypotheses,
        "static_effect_gate": dict(profile["control_relative_effect_gate"]),
        "gate_registry": dict(contract["gate_registry"]),
        "statistics": {
            "sequential_look_rule": prereg["sequential_look_rule"],
            "power_analysis_rule": prereg["power_analysis_rule"],
            "multiple_comparison_rule": prereg["multiple_comparison_rule"],
            "profile_selection_rule": prereg["profile_selection_rule"],
        },
        "codesign": {
            "allowed_knobs": list(codesign["allowed_knobs"]),
            "forbidden_inputs": list(codesign["forbidden_inputs"]),
            "required_after_change": list(codesign["required_after_change"]),
            "permanent_stop_rule": prereg["permanent_stop_rule"],
        },
        "resources": resources,
        "descriptor_formal_control_matrix": {
            "artifact": _source(DESCRIPTOR_FORMAL_CONTROL_BLOCKER),
            "status": str(descriptor_formal_blocker.get("status") or ""),
            "legacy_row_count": int(
                dict(descriptor_formal_blocker.get("legacy_allocation") or {}).get("row_count", 0)
            ),
            "minimum_complete_row_count_v2": int(
                descriptor_matrix.get("minimum_complete_row_count", 0)
            ),
            "minimum_rows_over_legacy_cap": int(
                dict(descriptor_formal_blocker.get("budget_impact") or {}).get(
                    "minimum_rows_over_legacy_cap", 0
                )
            ),
            "formal_descriptor_execution_allowed": False,
            "formal_descriptor_causality_established": False,
            "rule": (
                "The frozen machine contract's 192 rows are historical provenance only. "
                "Formal execution remains blocked until a versioned v2 preregistration freezes "
                "fresh seeds, all four control arms, power, retries, GPU-hours and storage."
            ),
        },
        "realism_control": {
            "registry": _source(REALISM_REGISTRY),
            "source_adapter_artifact": _source(SARENV_SOURCE_ARTIFACT),
            "source_adapter_ready": bool(realism_promotion.get("source_adapter_ready")),
            "validated_realism_claim_ready": False,
            "pending_promotion_evidence": sorted(
                key
                for key, value in realism_promotion.items()
                if key != "source_adapter_ready" and value is not True
            ),
            "rule": "Source-adapter readiness does not unlock an empirical T32 realism claim.",
        },
        "external_baseline_interface": {
            "artifact": _source(EXTERNAL_INTERFACE_ARTIFACT),
            "interface_smoke_ready_method_count": int(
                external_counts.get("interface_smoke_ready", 0)
            ),
            "executable_model_smoke_ready_method_count": int(
                external_counts.get("executable_model_smoke_ready", 0)
            ),
            "adapter_implementation_present_method_count": int(
                external_counts.get("adapter_implementation_present", 0)
            ),
            "formal_ready_method_count": int(external_counts.get("formal_ready", 0)),
            "rule": "Interface readiness never implies executable-model, adapter or formal-baseline readiness.",
        },
        "frozen_code": {
            "generator": _source(GENERATOR),
            "static_profile_runner": _source(STATIC_RUNNER),
            "sarenv_neutral_source_builder": _source(SARENV_SOURCE_BUILDER),
            "actoroff_job_manifest_builder": _source(ACTOROFF_JOB_BUILDER),
            "actoroff_collection_wrapper": _source(ACTOROFF_WRAPPER),
            "actoroff_parallel_wrapper": _source(ACTOROFF_PARALLEL_WRAPPER),
            "actoroff_micro_live_runner": _source(ACTOROFF_MICRO_LIVE_RUNNER),
            "actoroff_micro_parallel_runner": _source(ACTOROFF_MICRO_PARALLEL_RUNNER),
            "actoroff_lineage_auditor": _source(ACTOROFF_LINEAGE_AUDITOR),
            "c2_job_manifest_builder": _source(C2_JOB_MANIFEST_BUILDER),
            "c2_live_runner": _source(C2_LIVE_RUNNER),
            "c2_parallel_runner": _source(C2_PARALLEL_RUNNER),
            "c2_micro_auditor": _source(C2_MICRO_AUDITOR),
            "c2a_f9_diagnostic_annotator": _source(C2A_F9_DIAGNOSTIC_ANNOTATOR),
            "c2b_slate_builder": _source(C2B_SLATE_BUILDER),
            "c2b_slate_live_runner": _source(C2B_SLATE_LIVE_RUNNER),
            "c2b_slate_parallel_runner": _source(C2B_SLATE_PARALLEL_RUNNER),
            "c2b_slate_auditor": _source(C2B_SLATE_AUDITOR),
            "c2b_slate_contract_smoke": _source(C2B_SLATE_CONTRACT_SMOKE),
            "runtime_live_runner": _source(RUNTIME_LIVE_RUNNER),
            "candidate_action_builder": _source(CANDIDATE_BUILDER),
            "runtime_pressure_audit": _source(RUNTIME_PRESSURE_AUDIT),
            "formal_matrix_runner": _source(FORMAL_MATRIX),
            "external_interface_smoke": _source(EXTERNAL_INTERFACE_SMOKE),
            "descriptor_causality_smoke_auditor": _source(DESCRIPTOR_CAUSALITY_SMOKE_AUDITOR),
            "descriptor_auditor_route_cells_smoke": _source(DESCRIPTOR_AUDITOR_ROUTE_CELLS_SMOKE),
        },
        "active_train_side_code": {
            "c1b_fixed_slate_dataset_builder": _source(C1B_DATASET_BUILDER),
            "c1b_actor_trainer": _source(C1B_ACTOR_TRAINER),
            "c1b_fixed_slate_sensitivity_auditor": _source(C1B_SENSITIVITY_AUDITOR),
            "c1b_live_fixed_slate_manifest_builder": _source(C1B_LIVE_MANIFEST_BUILDER),
            "c1b_live_fixed_slate_row_runner": _source(C1B_LIVE_ROW_RUNNER),
            "c1b_live_fixed_slate_parallel_runner": _source(C1B_LIVE_PARALLEL_RUNNER),
            "c1b_live_fixed_slate_auditor": _source(C1B_LIVE_AUDITOR),
            "c1b_live_fixed_slate_contract_smoke": _source(C1B_LIVE_CONTRACT_SMOKE),
            "visual_safe_runner_builder_v2": _source(VISUAL_SAFE_BUILDER),
            "visual_safe_runner_v2": _source(VISUAL_SAFE_V2),
            "visual_safe_runner_v3": _source(VISUAL_SAFE_V3),
            "c2d_visual_guard_repair_runner": _source(C2D_VISUAL_GUARD_REPAIR_RUNNER),
            "c2d_visual_guard_repair_smoke": _source(C2D_VISUAL_GUARD_REPAIR_SMOKE),
            "c2b_v3_external_contact_visual_runner": _source(C2B_V3_EXTERNAL_RUNNER),
            "c2b_v3_manifest_builder": _source(C2B_V3_MANIFEST_BUILDER),
            "c2b_v3_live_runner": _source(C2B_V3_LIVE_RUNNER),
            "c2b_v3_parallel_runner": _source(C2B_V3_PARALLEL_RUNNER),
            "c2b_v3_auditor": _source(C2B_V3_AUDITOR),
            "c2b_v3_contract_smoke": _source(C2B_V3_CONTRACT_SMOKE),
            "c2b_confirmatory_v2_preregistration_auditor": _source(C2B_CONFIRMATORY_V2_AUDITOR),
            "c2b_confirmatory_active_micro_inheritance_smoke": _source(
                C2B_CONFIRMATORY_ACTIVE_MICRO_INHERITANCE_SMOKE_SCRIPT
            ),
            "c2b_seed_freshness_auditor": _source(C2B_SEED_FRESHNESS_AUDITOR),
            "c2b_confirmatory_statistics_module": _source(C2B_CONFIRMATORY_STATISTICS_MODULE),
            "c2b_confirmatory_statistics_smoke": _source(C2B_CONFIRMATORY_STATISTICS_SMOKE_SCRIPT),
            "c2b_confirmatory_manifest_builder": _source(C2B_CONFIRMATORY_MANIFEST_BUILDER),
            "c2b_confirmatory_live_runner": _source(C2B_CONFIRMATORY_LIVE_RUNNER),
            "c2b_confirmatory_parallel_runner": _source(C2B_CONFIRMATORY_PARALLEL_RUNNER),
            "c2b_confirmatory_oracle_auditor": _source(C2B_CONFIRMATORY_ORACLE_AUDITOR),
            "c2b_confirmatory_execution_contract_smoke": _source(C2B_CONFIRMATORY_EXECUTION_SMOKE_SCRIPT),
            "c3_development_manifest_builder": _source(C3_DEVELOPMENT_MANIFEST_BUILDER),
            "c3_development_manifest_smoke": _source(C3_DEVELOPMENT_MANIFEST_SMOKE_SCRIPT),
            "c3_training_evidence_builder": _source(C3_TRAINING_EVIDENCE_BUILDER),
            "c3_return_supervised_wrapper": _source(C3_RETURN_SUPERVISED_WRAPPER),
            "c3_confirmatory_data_contract_bridge_smoke": _source(C3_CONFIRMATORY_BRIDGE_SMOKE_SCRIPT),
            "c3_current_status_schema_bridge_smoke": _source(C3_STATUS_SCHEMA_BRIDGE_SMOKE_SCRIPT),
            "qd_archive_module": _source(QD_ARCHIVE_MODULE),
            "qd_archive_persistence_smoke": _source(QD_ARCHIVE_PERSISTENCE_SMOKE_SCRIPT),
            "c4_c5_implementation_status_auditor": _source(C4_C5_STATUS_AUDITOR),
            "post_c2bv4_handoff_supervisor": _source(POST_C2BV4_HANDOFF_SUPERVISOR),
            "c2b_v4_timeout_builder": _source(C2B_V4_TIMEOUT_BUILDER),
            "c2b_v4_timeout_live_runner": _source(C2B_V4_TIMEOUT_LIVE_RUNNER),
            "c2b_v4_timeout_parallel_runner": _source(C2B_V4_TIMEOUT_PARALLEL_RUNNER),
            "c2b_v4_timeout_auditor": _source(C2B_V4_TIMEOUT_AUDITOR),
            "c2b_v4_timeout_contract_smoke": _source(C2B_V4_TIMEOUT_SMOKE_SCRIPT),
            "c2b_v4_early_futility_auditor": _source(C2B_V4_EARLY_FUTILITY_AUDITOR),
            "c2c_value_slate_module": _source(C2C_VALUE_SLATE_MODULE),
            "c2c_value_slate_smoke": _source(C2C_VALUE_SLATE_SMOKE_SCRIPT),
            "c2d_u440_manifest_builder": _source(C2D_U440_MANIFEST_BUILDER),
            "c2d_u440_seed_slate_runner": _source(C2D_U440_SEED_SLATE_RUNNER),
            "c2d_u440_oracle_auditor": _source(C2D_U440_ORACLE_AUDITOR),
            "rule": (
                "These hashes bind active train-side construction and execution amendments. "
                "They do not replace the frozen historical E8g hash or grant C3/C4/C5 permission."
            ),
        },
        "active_train_side_artifacts": {
            "c1b_fixed_slate_dataset_report": _source(C1B_DATASET_REPORT),
            "c1b_balanced_actor_training_report": _source(C1B_TRAINING_REPORT),
            "c1b_fixed_slate_sensitivity_gate": _source(C1B_SENSITIVITY_GATE),
            "c1b_live_fixed_slate_manifest": _source(C1B_LIVE_MANIFEST),
            "c1b_live_fixed_slate_contract_smoke": _source(C1B_LIVE_CONTRACT_SMOKE_ARTIFACT),
            "c2b_v3_visual_guard_amendment_manifest": _source(C2B_V3_MANIFEST),
            "c2b_v3_visual_guard_contract_smoke": _source(C2B_V3_CONTRACT_SMOKE_ARTIFACT),
            "c2b_v4_timeout_active_manifest": _source(C2B_V4_TIMEOUT_MANIFEST),
            "c2b_v4_timeout_active_smoke": _source(C2B_V4_TIMEOUT_SMOKE),
            "c2b_v4_early_futility_summary": _source(C2B_V4_EARLY_FUTILITY_SUMMARY),
            "c2b_v4_early_futility_gate": _source(C2B_V4_EARLY_FUTILITY_GATE),
            "c2c_value_slate_construction_smoke": _source(C2C_VALUE_SLATE_SMOKE),
            "c2b_confirmatory_execution_contract_smoke": _source(C2B_CONFIRMATORY_EXECUTION_SMOKE),
            "c3_confirmatory_data_contract_bridge_smoke": _source(C3_CONFIRMATORY_BRIDGE_SMOKE),
            "c3_current_status_schema_bridge_smoke": _source(C3_STATUS_SCHEMA_BRIDGE_SMOKE),
            "c3_development_job_manifest": _source(C3_DEVELOPMENT_MANIFEST),
            "c3_development_manifest_contract_smoke": _source(C3_DEVELOPMENT_MANIFEST_SMOKE),
            "qd_archive_persistence_smoke": _source(QD_ARCHIVE_PERSISTENCE_SMOKE),
            "c4_c5_implementation_status": _source(C4_C5_STATUS_ARTIFACT),
            "post_c2bv4_handoff_status": _source(POST_C2BV4_HANDOFF_STATUS),
            "rule": (
                "C1b artifacts are construction-only. C2b-v3 changes only the method-neutral visual guard shell; "
                "the 0.75 m visual gate, 0.20 N external-contact gate, slate, seeds, decision time and U440 horizon remain frozen. "
                "C2b-v3 was cancelled as an execution failure after the 2400 s row timer was shown to include deep-validation startup overhead. "
                "C2b-v4 terminated by preregistered mathematical futility after 12 valid action rows; it must not resume or scale. "
                "C2c value-slate code is construction-only and grants no live, C3, C4, C5, validation64, or blind128 permission. "
                "The C2d U440 auditor only recomputes the frozen U440 rule from immutable results; it cannot alter C2d seeds, slate composition, selection order, horizon, or thresholds."
            ),
        },
        "current_permission": {
            "formal_training_allowed": False,
            "validation64_allowed": False,
            "blind128_allowed": False,
            "rule": "Permissions come from CURRENT_STATUS and completed gate artifacts; this preregistration never unlocks a stage by itself.",
        },
    }
    return registry


def build_registry() -> dict[str, Any]:
    """Build the active registry without retired C2 execution dependencies.

    The previous registry treated historical C2b artifacts as mandatory inputs,
    so a deleted or archived C2 file could prevent the current Phase-0/C3
    authority from being regenerated.  C2 is no longer a runtime gate: its
    development conclusion is recorded in the separate authorization artifact,
    while this active registry binds only artifacts that can affect the next
    executable stage.
    """

    contract = load_t32_machine_contract(DEFAULT_CONTRACT_PATH)
    pressure = load_t32_behavior_pressure_contract(DEFAULT_BEHAVIOR_PRESSURE_CONTRACT_PATH)
    prereg = dict(contract["preregistration_contract"])
    split = dict(contract["split_contract"])
    combinations = dict(pressure["combination_registry"])

    layout_summary = _read_json_object(LAYOUT_FAMILY_SUMMARY)
    layout_split = _read_json_object(LAYOUT_SPLIT_CONTRACT)
    phase1 = _read_json_object(LAYOUT_PHASE1_PHYSICAL_VIDEO_SUMMARY)
    phase1_extension = _read_json_object(LAYOUT_PHASE1_EXTENSION_SUMMARY)
    c3_manifest = _read_json_object(C3_DEVELOPMENT_MANIFEST)
    c3_smoke = _read_json_object(C3_DEVELOPMENT_MANIFEST_SMOKE)
    c3_executor_smoke = _read_json_object(C3_COLLECTION_EXECUTOR_SMOKE)
    document_authority = _read_json_object(ACTIVE_DOCUMENT_AUTHORITY)
    active_plan_rows = [dict(row) for row in list(document_authority.get("active_plans") or [])]
    active_plan_bindings_current = len(active_plan_rows) == 8 and all(
        (lambda path, expected: path.is_file() and _sha256(path) == expected)(
            ROOT / str(row.get("path") or ""),
            str(row.get("sha256") or ""),
        )
        for row in active_plan_rows
    )
    if (
        not ACTIVE_EXECUTION_AUTHORITY.is_file()
        or str(document_authority.get("schema")) != "md_qd_swarm_t32_active_document_authority_v2"
        or str(document_authority.get("gate_status")) != "pass_active_plan_set_authorized"
        or int(document_authority.get("inactive_document_count", 0)) != 22
        or not active_plan_bindings_current
        or not any(
            str(row.get("path") or "").endswith("ACTIVE_PLAN_SET_2026-07-12/00_INDEX_AND_AUTHORITY.md")
            for row in active_plan_rows
        )
    ):
        raise ValueError("active-document authority is missing or stale")
    if (
        str(layout_summary.get("layout_version")) != "t32_rivermark_layout_family_v3_20260712"
        or len(list(layout_summary.get("layouts") or [])) != 10
        or str(layout_split.get("gate_status")) != "pass_layout_split_budget_contract"
        or list(layout_split.get("errors") or [])
    ):
        raise ValueError("layout-family or split contract is stale")
    for label, summary, expected_cells in (
        ("Phase-1 core", phase1, LAYOUT_PHASE1_CERTIFIED_CELLS),
        ("Phase-1 extension", phase1_extension, LAYOUT_PHASE1_EXTENSION_CELLS),
    ):
        physical_cells = {
            (str(row.get("layout_id")), str(row.get("geometry_owner"))): row
            for row in list(summary.get("physical_jobs") or [])
            if isinstance(row, dict)
        }
        if (
            str(summary.get("schema"))
            != "md_qd_swarm_t32_rivermark_layout_live_target_guard_summary_v1"
            or str(summary.get("gate_status")) != "pass_phase1_layout_target_live_guard"
            or summary.get("physical_contact_trajectory_video_guard_passed") is not True
            or set(physical_cells) != expected_cells
        ):
            raise ValueError(f"{label} physical/video contract is stale")
        for cell, row in physical_cells.items():
            checks = dict(row.get("checks") or {})
            video = dict(row.get("video") or {})
            observed = dict(row.get("observed") or {})
            segments = list(row.get("segments") or [])
            if (
                row.get("physical_execution_guard_passed") is not True
                or row.get("physical_contact_trajectory_video_guard_passed") is not True
                or int(video.get("nonblank_frame_count", 0)) != 16
                or len(list(video.get("keyframes") or [])) != 3
                or int(observed.get("physics_steps", 0)) <= 0
                or float(observed.get("max_aggregate_contact_force_n", float("inf"))) > 0.2
                or float(observed.get("min_proxy_clearance_m", -1.0)) < 0.75
                or not all(value is True for value in checks.values())
                or len(segments) != 3
                or any(
                    not isinstance(segment, dict)
                    or segment.get("reached") is not True
                    or int(segment.get("physics_steps", 0)) <= 0
                    for segment in segments
                )
            ):
                raise ValueError(f"{label} physical/video cell is incomplete: {cell}")
    if (
        str(c3_manifest.get("schema")) != "md_qd_swarm_t32_c3_development_job_manifest_v2"
        or str(c3_manifest.get("status")) != "ready_for_bounded_c3_development_collection"
        or len(list(c3_manifest.get("collection_blocks") or [])) != 40
        or len(list(c3_manifest.get("target_generation_groups") or [])) != 20
        or list(c3_manifest.get("unguarded_required_layout_ids") or [])
    ):
        raise ValueError("C3 development JobManifest is stale or unexpectedly executable")
    if (
        str(c3_smoke.get("schema")) != "md_qd_swarm_t32_c3_development_manifest_contract_smoke_v1"
        or str(c3_smoke.get("gate_status")) != "pass_c3_development_manifest_contract_smoke"
        or c3_smoke.get("passed") is not True
        or str(dict(c3_smoke.get("manifest") or {}).get("sha256") or "")
        != _sha256(C3_DEVELOPMENT_MANIFEST)
    ):
        raise ValueError("C3 development JobManifest smoke is stale")
    c3_executor_hashes = dict(c3_executor_smoke.get("source_hashes") or {})
    if (
        str(c3_executor_smoke.get("schema"))
        != "md_qd_swarm_t32_c3_collection_executor_contract_smoke_v1"
        or str(c3_executor_smoke.get("gate_status"))
        != "pass_c3_collection_executor_contract_smoke"
        or c3_executor_smoke.get("passed") is not True
        or c3_executor_smoke.get("isaac_started") is not False
        or c3_executor_smoke.get("long_rollout_started") is not False
        or len(dict(c3_executor_smoke.get("positive_checks") or {})) != 7
        or not all(value is True for value in dict(c3_executor_smoke.get("positive_checks") or {}).values())
        or len(dict(c3_executor_smoke.get("negative_checks") or {})) != 12
        or "e8g_gate_execution_failure_not_coverage"
        not in dict(c3_executor_smoke.get("negative_checks") or {})
        or c3_executor_hashes.get("dispatch_builder") != _sha256(C3_COLLECTION_DISPATCH_BUILDER)
        or c3_executor_hashes.get("candidate_discovery_runner") != _sha256(C3_CANDIDATE_DISCOVERY_RUNNER)
        or c3_executor_hashes.get("forced_return_runner") != _sha256(C3_FORCED_RETURN_RUNNER)
        or c3_executor_hashes.get("research_manifest") != _sha256(C3_DEVELOPMENT_MANIFEST)
        or c3_executor_hashes.get("machine_contract") != _sha256(Path(DEFAULT_CONTRACT_PATH))
        or c3_executor_hashes.get("experiment_registry") != _sha256(DEFAULT_OUTPUT)
    ):
        raise ValueError("C3 collection executor smoke is missing, stale, or permissive")
    descriptor_blocker = _read_json_object(DESCRIPTOR_FORMAL_CONTROL_BLOCKER)
    if (
        str(descriptor_blocker.get("schema"))
        != "md_qd_swarm_t32_descriptor_formal_control_matrix_blocker_v1"
        or dict(descriptor_blocker.get("permissions") or {}).get("formal_descriptor_execution_allowed")
        is not False
    ):
        raise ValueError("descriptor formal-control blocker is stale or permissive")

    registered_hypotheses: dict[str, Any] = {}
    for combination_id in ("frozen_v2b_control", "qd_hypothesis", "rl_hypothesis", "hybrid_hypothesis"):
        row = dict(combinations[combination_id])
        registered_hypotheses[combination_id] = {
            "profile_id": row["profile_id"],
            "status": row["status"],
            "hypothesis_axes": list(row.get("hypothesis_axes") or []),
            "static_selection_axes": list(row.get("static_selection_axes") or []),
            "runtime_intervention_axes": list(row.get("runtime_intervention_axes") or []),
            "proposal_axes": list(row.get("proposal_axes") or []),
            "actoroff_micro_probe_allowed": bool(row.get("actoroff_micro_probe_allowed", False)),
        }
    active_code = {
        "layout_composer": _source(LAYOUT_COMPOSER),
        "layout_split_builder": _source(LAYOUT_SPLIT_BUILDER),
        "layout_target_pair_builder": _source(LAYOUT_TARGET_PAIR_BUILDER),
        "phase1_live_flight_guard": _source(ROOT / "scripts" / "run_t32_rivermark_layout_live_flight_guard.py"),
        "phase1_execution_finalizer": _source(ROOT / "scripts" / "finalize_t32_rivermark_layout_physical_execution.py"),
        "phase1_trace_replay": _source(ROOT / "scripts" / "run_t32_rivermark_layout_physical_trace_replay.py"),
        "c3_development_manifest_builder": _source(C3_DEVELOPMENT_MANIFEST_BUILDER),
        "c3_development_manifest_smoke": _source(C3_DEVELOPMENT_MANIFEST_SMOKE_SCRIPT),
        "c3_collection_dispatch_builder": _source(C3_COLLECTION_DISPATCH_BUILDER),
        "c3_candidate_discovery_runner": _source(C3_CANDIDATE_DISCOVERY_RUNNER),
        "c3_forced_return_runner": _source(C3_FORCED_RETURN_RUNNER),
        "c3_collection_executor_smoke": _source(C3_COLLECTION_EXECUTOR_SMOKE_SCRIPT),
        "c3_training_evidence_builder": _source(C3_TRAINING_EVIDENCE_BUILDER),
        "c3_return_supervised_wrapper": _source(C3_RETURN_SUPERVISED_WRAPPER),
        "descriptor_formal_control_blocker": _source(DESCRIPTOR_FORMAL_CONTROL_BLOCKER),
        "qd_archive_module": _source(QD_ARCHIVE_MODULE),
        "cross_map_qdrl_analyzer": _source(CROSS_MAP_QDRL_ANALYZER),
    }
    return {
        "schema": str(prereg["registry_schema"]),
        "serialization": str(prereg["serialization"]),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "authority": {
            "machine_contract": _source(Path(DEFAULT_CONTRACT_PATH)),
            "behavior_pressure_contract": _source(Path(DEFAULT_BEHAVIOR_PRESSURE_CONTRACT_PATH)),
            "descriptor_formal_control_blocker": _source(DESCRIPTOR_FORMAL_CONTROL_BLOCKER),
            "c3_development_authorization": _source(C3_DEVELOPMENT_AUTHORIZATION),
            "active_execution_authority": _source(ACTIVE_EXECUTION_AUTHORITY),
            "active_document_authority": _source(ACTIVE_DOCUMENT_AUTHORITY),
            "rule": "This active registry contains only active execution dependencies. Historical studies are provenance only and cannot supply a runtime dependency or permission gate.",
        },
        "study": {
            "active_study_version": prereg["active_study_version"],
            "codesign_round_index": int(prereg["codesign_round_index"]),
            "codesign_round_status": prereg["codesign_round_status"],
            "maximum_codesign_rounds": int(prereg["maximum_codesign_rounds"]),
            "validation64_use_count": int(prereg["validation64_use_count"]),
            "blind128_use_count": int(prereg["blind128_use_count"]),
        },
        "split_and_seeds": {
            "profile_calibration_seeds": list(split["profile_calibration_seeds"]),
            "profile_holdout_seeds": list(split["profile_holdout_seeds"]),
            "train_innerdev32_seeds": list(split["train_partition"]["inner_dev_seeds"]),
            "validation64_role": split["validation_partition"]["role"],
            "blind128_role": split["blind_partition"]["role"],
        },
        "registered_hypotheses": registered_hypotheses,
        "layout_family_and_cross_map": {
            "layout_summary": _source(LAYOUT_FAMILY_SUMMARY),
            "layout_split_contract": _source(LAYOUT_SPLIT_CONTRACT),
            "phase1_physical_video_summary": _source(LAYOUT_PHASE1_PHYSICAL_VIDEO_SUMMARY),
            "phase1_extension_physical_video_summary": _source(LAYOUT_PHASE1_EXTENSION_SUMMARY),
            "phase1_certified_layout_cells": [
                {"layout_id": layout_id, "geometry_owner": geometry_owner}
                for layout_id, geometry_owner in sorted(LAYOUT_ALL_DEVELOPMENT_CERTIFIED_CELLS)
            ],
            "phase1_certified_layout_ids": ["L0", "L1", "L2", "L3", "L4", "L5"],
            "train_layout_ids": ["L0", "L1", "L2", "L3"],
            "unguarded_train_layout_ids": [],
            "inner_dev_layout_ids": ["L4", "L5"],
            "validation_layout_ids": ["L6", "L7"],
            "blind_layout_ids": ["L8", "L9"],
            "all_train_layout_live_guard_passed": True,
            "primary_estimand": "map_macro_paired_method_QxR_interaction",
            "live_target_gate_boundary": "L0-L5 x G0/G1 scene feasibility is complete; this admits bounded train/inner-dev C3 collection only.",
        },
        "c3_development": {
            "authorization": _source(C3_DEVELOPMENT_AUTHORIZATION),
            "job_manifest": _source(C3_DEVELOPMENT_MANIFEST),
            "contract_smoke": _source(C3_DEVELOPMENT_MANIFEST_SMOKE),
            "collection_block_count": 40,
            "target_generation_group_count": 20,
            "collection_executor_smoke_contract": {
                "path": _rel(C3_COLLECTION_EXECUTOR_SMOKE),
                "schema": "md_qd_swarm_t32_c3_collection_executor_contract_smoke_v1",
                "gate_status": "pass_c3_collection_executor_contract_smoke",
                "binding_owner": "CURRENT_STATUS_recomputes_all_source_hashes",
            },
            "status": "ready_for_bounded_c3_collection_pilot",
            "formal_claim_allowed": False,
            "validation64_allowed": False,
            "blind128_allowed": False,
        },
        "descriptor_and_archive": {
            "formal_control_blocker": _source(DESCRIPTOR_FORMAL_CONTROL_BLOCKER),
            "formal_descriptor_execution_allowed": False,
            "online_qd_closure": "blocked_until_descriptor_causality_and_live_ask_rollout_tell_next_ask",
        },
        "frozen_code": active_code,
        "active_train_side_code": active_code,
        "active_train_side_artifacts": {
            "phase1_physical_video_summary": _source(LAYOUT_PHASE1_PHYSICAL_VIDEO_SUMMARY),
            "phase1_extension_physical_video_summary": _source(LAYOUT_PHASE1_EXTENSION_SUMMARY),
            "c3_development_job_manifest": _source(C3_DEVELOPMENT_MANIFEST),
            "c3_development_manifest_contract_smoke": _source(C3_DEVELOPMENT_MANIFEST_SMOKE),
            "c3_collection_executor_contract": {
                "path": _rel(C3_COLLECTION_EXECUTOR_SMOKE),
                "schema": "md_qd_swarm_t32_c3_collection_executor_contract_smoke_v1",
                "binding_owner": "CURRENT_STATUS_recomputes_all_source_hashes",
            },
        },
        "current_permission": {
            "c3_target_generation_allowed": True,
            "c3_collection_allowed": False,
            "c3_bounded_paired_pilot_allowed": True,
            "c3_reason": "Only the source-bound single fresh-seed L0 G0T1/G1T1 CandidateSet-discovery and forced-return pilot is allowed after per-run preflight; full C3 collection and training remain blocked",
            "formal_training_allowed": False,
            "validation64_allowed": False,
            "blind128_allowed": False,
        },
    }


def main() -> int:
    if (PLAN_DIR / "T32_RIVERMARK_CITY_RECOVERY_AUTHORIZATION_V2_2026-07-13.json").is_file():
        raise RuntimeError(
            "Refusing the obsolete L0-only registry writer after city recovery authorization. "
            "Use reconcile_t32_rivermark_city_recovery_authority.py --phase registry before "
            "building a new immutable recovery dispatch."
        )
    output = DEFAULT_OUTPUT
    registry = build_registry()
    _atomic_write_text(output, _strict_json_text(registry))
    print(
        json.dumps(
            {
                "output": _rel(output),
                "schema": registry["schema"],
                "study": registry["study"],
                "machine_contract_sha256": registry["authority"]["machine_contract"]["sha256"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
