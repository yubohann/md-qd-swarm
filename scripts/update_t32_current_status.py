"""Regenerate the single authoritative T32 current-status JSON and Markdown."""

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
    DEFAULT_CONTRACT_PATH,
    load_t32_machine_contract,
)


PLAN_DIR = ROOT / "T32_SPLIT_PLANS_2026-07-07"
STATUS_JSON = PLAN_DIR / "CURRENT_STATUS.json"
STATUS_MD = PLAN_DIR / "CURRENT_STATUS.md"
ACTIVE_EXECUTION_AUTHORITY = (
    PLAN_DIR / "ACTIVE_PLAN_SET_2026-07-12" / "00_INDEX_AND_AUTHORITY.md"
)
ACTIVE_DOCUMENT_AUTHORITY = PLAN_DIR / "T32_ACTIVE_DOCUMENT_AUTHORITY_2026-07-12.json"
C2A_HISTORICAL_ROOT = (
    ROOT
    / "paper_notes"
    / "t32_phase03_forced_oracle_hybrid_lineagefix4_20260711"
)
C2A_F9_DIAGNOSTIC_GATE = C2A_HISTORICAL_ROOT / "c2a_f9_diagnostic_gate.json"
# The original v1 plan named both modes ``c2b_slate_oracle_gate.json``.
# The frozen v2 micro auditor writes the more explicit ``c2b_micro_gate.json``.
# Status authority must recognize both immutable artifact names rather than
# rendering a completed audited study as merely ``execution_complete``.
C2B_GATE_FILENAMES = (
    "c2b_slate_oracle_gate.json",
    "c2b_micro_gate.json",
    "c2b_confirmatory_gate.json",
)
C2B_GATE_SCHEMAS = {
    "md_qd_swarm_t32_c2b_slate_oracle_gate_v1",
    "md_qd_swarm_t32_c2b_slate_oracle_gate_v2",
    "md_qd_swarm_t32_c2b_confirmatory_oracle_gate_v1",
}
C2B_JOB_MANIFEST_SCHEMAS = {
    "md_qd_swarm_t32_c2b_slate_job_manifest_v2",
    "md_qd_swarm_t32_c2b_confirmatory_slate_job_manifest_v1",
    "md_qd_swarm_t32_c2b_v2_slate_job_manifest_v1",
    "md_qd_swarm_t32_c2b_v3_slate_job_manifest_v1",
    "md_qd_swarm_t32_c2b_v4_timeout_slate_job_manifest_v1",
}
C2B_PARALLEL_PLAN_FILENAME = "c2b_slate_parallel_plan.json"
C2B_LIVE_RESULT_FILENAME = "c2b_slate_live_result.json"
C2B_EXECUTION_CANCELLATION_FILENAME = "c2b_slate_execution_cancelled.json"
C2B_EXECUTION_CANCELLATION_SCHEMA = "md_qd_swarm_t32_c2b_execution_cancellation_v1"
C2B_CONFIRMATORY_PREREGISTRATION = (
    PLAN_DIR / "T32_C2B_CONFIRMATORY_PREREGISTRATION_V2_2026-07-11.json"
)
C2B_CONFIRMATORY_PREREGISTRATION_AUDIT = (
    ROOT
    / "paper_notes"
    / "t32_c2b_confirmatory_preregistration_v2_20260711"
    / "preregistration_audit.json"
)
C2B_CONFIRMATORY_EXECUTION_CONTRACT_SMOKE = (
    ROOT
    / "paper_notes"
    / "t32_c2b_confirmatory_preregistration_v2_20260711"
    / "confirmatory_execution_contract_smoke.json"
)
CONTACT_PROVENANCE_CALIBRATION_SUITE = (
    ROOT
    / "paper_notes"
    / "t32_contact_provenance_calibration_20260711"
    / "contact_provenance_calibration_summary.json"
)
CONTACT_EXACT_R7_COLLIDER_DIAGNOSTIC = (
    ROOT
    / "paper_notes"
    / "t32_c2b_contact_exact_diagnostic_20260711_r7_collider_classes"
    / "diagnostic_summary.json"
)
# External readiness is an evolving diagnostic authority, not part of the
# frozen C2b evidence DAG.  Bind CURRENT_STATUS to the newest audited snapshot
# explicitly so an older machine-contract convenience path cannot mask later
# executable-readiness findings.
EXTERNAL_BASELINE_READINESS_CURRENT = (
    ROOT
    / "paper_notes"
    / "t32_external_baseline_readiness_20260711e"
    / "external_baseline_readiness.json"
)
DESCRIPTOR_FORMAL_CONTROL_BLOCKER = (
    PLAN_DIR / "T32_DESCRIPTOR_FORMAL_CONTROL_MATRIX_BLOCKER_2026-07-11.json"
)
DESCRIPTOR_ACTIVATION_CURRENT_ROOT = (
    ROOT
    / "paper_notes"
    / "t32_phase03_descriptor_activation_smoke_g1t0_train_innerdev9256_9259_8token_20260711_r5"
)
DESCRIPTOR_PATHWAY_SEPARATION_AUDIT = (
    DESCRIPTOR_ACTIVATION_CURRENT_ROOT / "descriptor_pathway_separation_audit.json"
)
DESCRIPTOR_FIXED_SLATE_ACTOR_SENSITIVITY = (
    DESCRIPTOR_ACTIVATION_CURRENT_ROOT / "fixed_slate_actor_sensitivity.json"
)
DESCRIPTOR_ACTIVATION_PILOT_RESULT = (
    ROOT
    / "paper_notes"
    / "t32_phase03_descriptor_activation_smoke_g1t0_train_innerdev9256_9259_8token_20260711_r4"
    / "jobs"
    / "g1t0_seed_2026079256_token_00"
    / "descriptor_activation_row_result.json"
)
C1B_FIXED_SLATE_DATASET_REPORT = (
    ROOT / "paper_notes" / "t32_c1b_actoroff_fixed_slate_counterfactual_g1t1_20260711" / "dataset_report.json"
)
C1B_FIXED_SLATE_TRAINING_REPORT = (
    ROOT
    / "paper_notes"
    / "t32_descriptor_candidate_actor_c1b_actoroff_fixedslate_balanced_g1t1_h384_e60_b16_20260711"
    / "training_report.json"
)
C1B_FIXED_SLATE_SENSITIVITY_GATE = C1B_FIXED_SLATE_TRAINING_REPORT.parent / "fixed_slate_actor_sensitivity.json"
C1B_LIVE_FIXED_SLATE_ROOT = ROOT / "paper_notes" / "t32_c1b_live_fixed_slate_smoke_v2_20260711"
C1B_LIVE_FIXED_SLATE_MANIFEST = C1B_LIVE_FIXED_SLATE_ROOT / "c1b_live_fixed_slate_job_manifest.json"
C1B_LIVE_FIXED_SLATE_SUMMARY = C1B_LIVE_FIXED_SLATE_ROOT / "runs" / "c1b_fixed_slate_parallel_summary.json"
C1B_LIVE_FIXED_SLATE_GATE = C1B_LIVE_FIXED_SLATE_ROOT / "c1b_live_fixed_slate_smoke_gate.json"
QD_ARCHIVE_PERSISTENCE_SMOKE = (
    ROOT
    / "paper_notes"
    / "t32_c4_c5_implementation_status_20260711"
    / "qd_archive_persistence_smoke.json"
)
C4_C5_IMPLEMENTATION_STATUS = (
    PLAN_DIR / "T32_C4_C5_IMPLEMENTATION_STATUS_AUDIT_2026-07-11.json"
)
C2C_VALUE_SLATE_SMOKE = (
    ROOT / "debug" / "t32_c2c_value_slate_smoke_20260711" / "smoke.json"
)
C2C_DEVELOPMENT_U440 = (
    ROOT / "paper_notes" / "t32_c2c_development_u440_9264_9265_20260711"
    / "runs" / "c2c_value_long_parallel_summary.json"
)
C2C_VALUE_CALIBRATION = C2C_DEVELOPMENT_U440.parents[1] / "c2c_value_calibration.json"
C2D_PREREGISTRATION = PLAN_DIR / "T32_C2D_RACING_ORACLE_PREREGISTRATION_V2_2026-07-11.json"
C2D_STATIC_BATCH = (
    ROOT / "paper_notes" / "plan02_selected_family_batch_t32_c2d_racing_oracle_v2_g0_static_train_innerdev9241_9247_20260711"
    / "batch_summary.json"
)
C2D_ACTOROFF_SUMMARY = (
    ROOT / "paper_notes" / "t32_c2d_v2_actoroff_g0t1_9241_9247_20260711"
    / "c2b_v2_actoroff_parallel_summary.json"
)
C2D_U220_SUMMARY = (
    ROOT / "paper_notes" / "t32_c2d_v2_race_u220_9241_9247_20260711"
    / "c2d_u220_canonical_summary.json"
)
C2D_U440_SUMMARY = (
    ROOT / "paper_notes" / "t32_c2d_v2_u440_confirm_9241_9247_20260711"
    / "runs" / "c2d_u440_seed_slate_summary.json"
)
C2D_U440_MANIFEST = C2D_U440_SUMMARY.parents[1] / "c2d_u440_manifest.json"
C2D_U440_PROGRESS = C2D_U440_SUMMARY.parent / "c2d_u440_progress.json"
C2D_U440_ORACLE_GATE = C2D_U440_SUMMARY.parent / "c2d_u440_oracle_gate.json"
C2D_VISUAL_GUARD_REPAIR_RUNNER = ROOT / "scripts" / "run_t32_c2d_visual_guard_repair_external_contact_live.py"
C2D_VISUAL_GUARD_REPAIR_SMOKE = (
    ROOT / "paper_notes" / "t32_c2d_visual_guard_repair_20260712" / "visual_guard_repair_contract_smoke.json"
)
C3_DEVELOPMENT_AUTHORIZATION = (
    PLAN_DIR / "T32_C3_DEVELOPMENT_AUTHORIZATION_2026-07-12.json"
)
C3_DEVELOPMENT_ROOT = ROOT / "paper_notes" / "t32_plan19_c3_development_collection_20260712"
C3_DEVELOPMENT_JOB_MANIFEST = C3_DEVELOPMENT_ROOT / "c3_development_job_manifest_v5.json"
C3_DEVELOPMENT_MANIFEST_SMOKE = C3_DEVELOPMENT_ROOT / "c3_development_manifest_contract_smoke_v5.json"
C3_COLLECTION_EXECUTOR_SMOKE = C3_DEVELOPMENT_ROOT / "c3_collection_executor_contract_smoke_v1.json"
C3_COLLECTION_DISPATCH_BUILDER = ROOT / "scripts" / "build_t32_c3_collection_dispatch_manifest.py"
C3_CANDIDATE_DISCOVERY_RUNNER = ROOT / "scripts" / "run_t32_c3_candidate_discovery.py"
C3_FORCED_RETURN_RUNNER = ROOT / "scripts" / "run_t32_c3_forced_return_label.py"
RIVERMARK_LAYOUT_FAMILY_ROOT = ROOT / "paper_notes" / "t32_rivermark_layout_family_20260712"
RIVERMARK_LAYOUT_FAMILY_SUMMARY = RIVERMARK_LAYOUT_FAMILY_ROOT / "rivermark_layout_family.json"
RIVERMARK_LAYOUT_FAMILY_GATE = RIVERMARK_LAYOUT_FAMILY_ROOT / "rivermark_layout_family_gate.json"
RIVERMARK_L0_STAGE_AUDIT = RIVERMARK_LAYOUT_FAMILY_ROOT / "L0_final_stage_collision_bounds_audit.json"
RIVERMARK_LAYOUT_FAMILY_LIVE_VALIDATION = (
    RIVERMARK_LAYOUT_FAMILY_ROOT / "rivermark_layout_family_live_validation_summary.json"
)
RIVERMARK_LAYOUT_SPLIT_CONTRACT = PLAN_DIR / "T32_LAYOUT_SPLIT_AND_BUDGET_CONTRACT_2026-07-12.json"
RIVERMARK_TARGET_PAIR_SMOKE = (
    ROOT / "paper_notes" / "t32_rivermark_layout_target_pair_smoke_20260712" / "target_pair_smoke_index.json"
)
RIVERMARK_SCREENSHOT_PACKAGE_INDEX = (
    RIVERMARK_LAYOUT_FAMILY_ROOT / "visual_evidence_80_views" / "screenshot_index.json"
)
RIVERMARK_PHASE1_ROOT = (
    ROOT / "paper_notes" / "t32_rivermark_layout_live_target_guard_phase1_20260712"
)
RIVERMARK_PHASE1_PHYSICAL_VIDEO_SUMMARY = (
    RIVERMARK_PHASE1_ROOT / "six_cell_phase1_physical_video_summary_v3.json"
)
RIVERMARK_PHASE1_CERTIFIED_CELLS = {
    ("L0", "G0"),
    ("L0", "G1"),
    ("L3", "G0"),
    ("L3", "G1"),
    ("L4", "G0"),
    ("L4", "G1"),
}
RIVERMARK_PHASE1_EXTENSION_SUMMARY = (
    ROOT
    / "paper_notes"
    / "t32_rivermark_layout_live_target_guard_required_l1_l2_l5_v3_20260712"
    / "phase0_l1_l2_l5_physical_video_summary_v1.json"
)
RIVERMARK_PHASE1_EXTENSION_CELLS = {
    ("L1", "G0"),
    ("L1", "G1"),
    ("L2", "G0"),
    ("L2", "G1"),
    ("L5", "G0"),
    ("L5", "G1"),
}
RIVERMARK_TRAIN_LAYOUTS = {"L0", "L1", "L2", "L3"}

# This gate intentionally does not bind the machine contract.  It is a
# train-innerdev, static-only prerequisite for a separate descriptor smoke and
# must remain readable even while a frozen C2b gate is bound to the current
# machine-contract hash.  Promotion therefore depends on immutable source
# artifacts rather than an inferred directory name or a contract rewrite.
FRESH_STATIC_BINDING_V2_GATE_FILENAME = "fresh_static_binding_gate_v2.json"
FRESH_STATIC_BINDING_V2_GATE_SCHEMA = "md_qd_swarm_t32_descriptor_static_binding_gate_v2"
FRESH_STATIC_BINDING_V2_PASS_STATUS = "pass_fresh_train_innerdev_gxt_static_binding_v2"
FRESH_STATIC_BINDING_V2_MANIFEST_SCHEMA = "md_qd_swarm_t32_descriptor_static_binding_job_manifest_v2"
FRESH_STATIC_BINDING_V2_EXECUTION_SCHEMA = "md_qd_swarm_t32_descriptor_static_binding_execution_summary_v2"
FRESH_STATIC_BINDING_SEEDS = (2026079256, 2026079257, 2026079258, 2026079259)
FRESH_STATIC_BINDING_SCOPE = "fresh_train_innerdev_g0_g1_static_target_binding_only"
FRESH_STATIC_BINDING_UNLOCK = "descriptor_causality_smoke_job_manifest_construction_only"


def _validate_contact_provenance_calibration(payload: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if str(payload.get("schema")) != "md_qd_swarm_t32_contact_provenance_calibration_suite_v1":
        errors.append("contact calibration schema mismatch")
    if str(payload.get("gate_status")) != "pass_contact_provenance_calibration_suite":
        errors.append("contact calibration gate did not pass")
    if not bool(payload.get("passed")) or payload.get("errors") != []:
        errors.append("contact calibration suite contains errors")
    if not bool(payload.get("diagnostic_only")):
        errors.append("contact calibration must remain diagnostic-only")
    if bool(payload.get("training_or_oracle_permission")):
        errors.append("contact calibration must not grant training/oracle permission")
    if bool(payload.get("c2b_retry")) or bool(payload.get("c2b_gate_changed")):
        errors.append("contact calibration must not retry or change frozen C2b")
    if float(payload.get("hard_contact_threshold_n", -1.0)) != 0.2:
        errors.append("contact calibration threshold must remain 0.20 N")
    expected_polarity = {
        "empty_hover": False,
        "known_safe_near_pass": False,
        "known_collision": True,
    }
    cases = {
        str(row.get("case")): row
        for row in payload.get("cases") or []
        if isinstance(row, dict)
    }
    if set(cases) != set(expected_polarity):
        errors.append("contact calibration must contain exactly the three registered cases")
    for name, expected_hard_contact in expected_polarity.items():
        row = cases.get(name) or {}
        if row.get("errors") != []:
            errors.append(f"contact calibration case {name} contains errors")
        if bool(row.get("hard_contact")) != expected_hard_contact:
            errors.append(f"contact calibration case {name} has wrong contact polarity")
        if not _is_sha256(str(row.get("sha256") or "")):
            errors.append(f"contact calibration case {name} has no source hash")
    runner = payload.get("core_runtime_runner") or {}
    if not bool(runner.get("preserved")):
        errors.append("contact calibration did not preserve the frozen core runtime runner")
    if str(runner.get("sha256") or "") != str(runner.get("registry_sha256") or ""):
        errors.append("contact calibration core runtime runner hash differs from registry")
    return errors


def _reject_non_finite(value: str) -> None:
    raise ValueError(f"Non-finite JSON number is forbidden: {value}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for key, value in pairs:
        if key in payload:
            raise ValueError(f"Duplicate JSON key is forbidden: {key!r}")
        payload[key] = value
    return payload


def _read_json(path: Path) -> dict[str, Any]:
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


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else ROOT / path


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path.resolve())


def _is_sha256(value: object) -> bool:
    text = str(value or "").lower()
    return len(text) == 64 and all(char in "0123456789abcdef" for char in text)


def _source(path: Path, *, optional_pending: bool = False, pending_reason: str = "") -> dict[str, Any]:
    payload = {
        "path": _rel(path),
        "exists": path.is_file(),
        "sha256": _sha256(path) if path.is_file() else None,
        "size_bytes": path.stat().st_size if path.is_file() else None,
        "modified_utc": (
            datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()
            if path.is_file()
            else None
        ),
    }
    if optional_pending:
        payload["optional_pending"] = True
        payload["pending_reason"] = str(pending_reason)
    return payload


def _pending_source(path_label: str, pending_reason: str) -> dict[str, Any]:
    """Represent a not-yet-registered optional evidence artifact explicitly."""

    return {
        "path": path_label,
        "exists": False,
        "sha256": None,
        "size_bytes": None,
        "modified_utc": None,
        "optional_pending": True,
        "pending_reason": pending_reason,
    }


def _valid_hashed_source(source: object) -> bool:
    row = dict(source or {}) if isinstance(source, dict) else {}
    path_text = str(row.get("path") or "")
    if not path_text:
        return False
    path = _resolve(path_text)
    return path.is_file() and str(row.get("sha256") or "").lower() == _sha256(path)


def _read_rivermark_phase1_physical_video_summary(
    path: Path = RIVERMARK_PHASE1_PHYSICAL_VIDEO_SUMMARY,
    expected_cells: set[tuple[str, str]] = RIVERMARK_PHASE1_CERTIFIED_CELLS,
    label: str = "L0/L3/L4",
) -> tuple[dict[str, Any], list[str]]:
    """Validate the durable live execution section of the Phase-1 summary.

    ``jobs`` holds static-guard records by design.  Only ``physical_jobs``
    contains finalized physics traces and fresh-process replay evidence, so
    status authority must never infer a live pass from the former.
    """

    if not path.is_file():
        return {}, [f"Phase-1 {label} physical/video summary is missing"]
    try:
        summary = _read_json(path)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        return {}, [f"Phase-1 physical/video summary is unreadable: {exc}"]
    errors: list[str] = []
    if str(summary.get("schema")) != "md_qd_swarm_t32_rivermark_layout_live_target_guard_summary_v1":
        errors.append("Phase-1 physical/video summary schema mismatch")
    if str(summary.get("gate_status")) != "pass_phase1_layout_target_live_guard":
        errors.append("Phase-1 physical/video summary did not pass")
    if int(summary.get("completed_job_count", -1)) != 6 or int(summary.get("expected_job_count", -1)) != 6:
        errors.append("Phase-1 physical/video summary does not contain six completed jobs")
    if summary.get("physical_contact_trajectory_video_guard_passed") is not True:
        errors.append("Phase-1 physical/video aggregate pass is false")
    static_jobs = {
        (str(row.get("layout_id")), str(row.get("geometry_owner"))): row
        for row in list(summary.get("jobs") or [])
        if isinstance(row, dict)
    }
    physical_jobs = {
        (str(row.get("layout_id")), str(row.get("geometry_owner"))): row
        for row in list(summary.get("physical_jobs") or [])
        if isinstance(row, dict)
    }
    if set(static_jobs) != expected_cells:
        errors.append(f"Phase-1 static-job cell coverage differs from frozen {label} x G0/G1")
    if set(physical_jobs) != expected_cells:
        errors.append(f"Phase-1 physical-job cell coverage differs from frozen {label} x G0/G1")
    required_checks = {
        "aggregate_contact_never_exceeds_0_20_n",
        "all_positions_finite",
        "all_segments_reached",
        "frozen_static_guard_bound",
        "no_live_safety_termination",
        "per_step_trace_complete",
        "physical_proxy_clearance_at_least_0_75_m",
        "physical_trace_video_nonblank",
        "physical_video_has_three_keyframes",
        "static_contract_bound",
    }
    for cell in sorted(expected_cells):
        row = dict(physical_jobs.get(cell) or {})
        static_row = dict(static_jobs.get(cell) or {})
        if not row:
            continue
        if row.get("physical_execution_guard_passed") is not True:
            errors.append(f"Phase-1 physical execution did not pass for {cell}")
        if row.get("physical_contact_trajectory_video_guard_passed") is not True:
            errors.append(f"Phase-1 replay/video did not pass for {cell}")
        checks = dict(row.get("checks") or {})
        if not all(checks.get(name) is True for name in required_checks):
            errors.append(f"Phase-1 checks are incomplete for {cell}")
        observed = dict(row.get("observed") or {})
        if int(observed.get("physics_steps", 0)) <= 0:
            errors.append(f"Phase-1 trace has no physics steps for {cell}")
        if float(observed.get("max_aggregate_contact_force_n", float("inf"))) > 0.2:
            errors.append(f"Phase-1 contact threshold failed for {cell}")
        if float(observed.get("min_proxy_clearance_m", -1.0)) < 0.75:
            errors.append(f"Phase-1 clearance threshold failed for {cell}")
        video = dict(row.get("video") or {})
        if int(video.get("nonblank_frame_count", 0)) != 16 or len(list(video.get("keyframes") or [])) != 3:
            errors.append(f"Phase-1 replay frame/keyframe evidence is incomplete for {cell}")
        if str(row.get("static_contract_sha256") or "") != str(static_row.get("static_contract_sha256") or ""):
            errors.append(f"Phase-1 static-contract binding differs for {cell}")
        for key in ("physical_execution_result", "trace"):
            binding = dict(row.get(key) or {})
            bound_path = Path(str(binding.get("path") or ""))
            if not bound_path.is_file() or str(binding.get("sha256") or "") != _sha256(bound_path):
                errors.append(f"Phase-1 {key} binding is stale for {cell}")
    return summary, errors


def _read_c3_development_authorization() -> tuple[dict[str, Any], list[str]]:
    """Validate train-side authorization without relabeling scientific C2 evidence."""

    if not C3_DEVELOPMENT_AUTHORIZATION.is_file():
        return {}, ["C3 development authorization is missing"]
    try:
        payload = _read_json(C3_DEVELOPMENT_AUTHORIZATION)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        return {}, [f"C3 development authorization is unreadable: {exc}"]
    errors: list[str] = []
    if str(payload.get("schema")) != "md_qd_swarm_t32_c3_development_authorization_v1":
        errors.append("C3 development authorization schema mismatch")
    if str(payload.get("status")) != "pass_operator_authorized_c3_development":
        errors.append("C3 development authorization status is not a pass")
    if str(payload.get("authorizing_decision")) != "user_explicit_2026-07-12":
        errors.append("C3 development authorization lacks the explicit operator decision")
    if str(payload.get("authorization_scope")) != "train256_innerdev_only":
        errors.append("C3 development authorization scope is not train256/inner-dev only")
    if payload.get("historical_runtime_headroom_evidence_accepted_for_development") is not True:
        errors.append("C3 development authorization does not accept bounded runtime-headroom evidence")
    allowed = set(str(value) for value in payload.get("allows") or [])
    if not {
        "C3_development_data_collection",
        "C3_development_return_supervised_training",
    }.issubset(allowed):
        errors.append("C3 development authorization omits required C3 development permissions")
    forbidden = set(str(value) for value in payload.get("forbids") or [])
    if not {
        "validation64_access",
        "blind128_access",
        "formal_runtime_oracle_claim_from_development_evidence",
        "formal_C3_or_C4_main_table_promotion",
    }.issubset(forbidden):
        errors.append("C3 development authorization does not preserve formal-study protections")
    return payload, errors


def _read_c2a_f9_diagnostic() -> tuple[dict[str, Any], list[str]]:
    """Read the separate historical C2a interpretation without mutating it.

    C2a is deliberately allowed to bind a historical machine contract: it is
    diagnostic/no-unlock evidence, not a current retraining permission.
    """

    if not C2A_F9_DIAGNOSTIC_GATE.is_file():
        return {}, ["C2a F9 diagnostic annotation is not generated"]
    try:
        annotation = _read_json(C2A_F9_DIAGNOSTIC_GATE)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        return {}, [f"C2a F9 diagnostic annotation is unreadable: {exc}"]
    errors: list[str] = []
    if str(annotation.get("schema")) != "md_qd_swarm_t32_c2a_f9_diagnostic_annotation_v1":
        errors.append("C2a annotation schema is unsupported")
    if str(annotation.get("gate_status")) != "diagnostic_annotation_complete_no_unlock":
        errors.append("C2a annotation gate status is not diagnostic-only")
    if not bool(annotation.get("diagnostic_only")):
        errors.append("C2a annotation does not declare diagnostic_only")
    if annotation.get("unlocks") is not None or bool(annotation.get("retrain_permission")):
        errors.append("C2a annotation incorrectly grants an unlock")
    if bool(annotation.get("headroom_estimand_evaluable")):
        errors.append("C2a annotation incorrectly evaluates useful-slate headroom")
    for source_name, source in dict(annotation.get("sources") or {}).items():
        if not _valid_hashed_source(source):
            errors.append(f"C2a annotation source is stale: {source_name}")
    payload_hash = str(annotation.get("annotation_payload_sha256") or "")
    body = dict(annotation)
    body.pop("annotation_payload_sha256", None)
    computed_hash = hashlib.sha256(
        json.dumps(
            body,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    if payload_hash != computed_hash:
        errors.append("C2a annotation payload hash is stale")
    return annotation, errors


def _discover_current_c2b_gates(
    current_contract_hash: str,
    *,
    notes_root: Path | None = None,
) -> tuple[dict[str, tuple[Path, dict[str, Any]]], list[str]]:
    """Discover only unambiguous, source-bound C2b gates for the active contract.

    C2b outputs are study-specific and therefore cannot safely be guessed from
    a fixed directory name.  A historical or malformed gate is ignored for
    promotion and recorded as a discovery diagnostic rather than silently
    becoming current authority.
    """

    candidates: dict[str, list[tuple[Path, dict[str, Any], str]]] = {"micro": [], "confirmatory": []}
    diagnostics: list[str] = []
    notes_root = notes_root if notes_root is not None else ROOT / "paper_notes"
    if not notes_root.is_dir():
        return {}, ["paper_notes directory is missing; no C2b gate can be discovered"]
    paths = sorted(
        {
            path
            for filename in C2B_GATE_FILENAMES
            for path in notes_root.rglob(filename)
        }
    )
    for path in paths:
        try:
            gate = _read_json(path)
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            diagnostics.append(f"ignored unreadable C2b gate {path}: {exc}")
            continue
        if str(gate.get("schema")) not in C2B_GATE_SCHEMAS:
            diagnostics.append(f"ignored unsupported C2b gate schema at {path}")
            continue
        mode = str(gate.get("mode") or "")
        if mode not in candidates:
            diagnostics.append(f"ignored C2b gate with unsupported mode {mode!r} at {path}")
            continue
        if str(gate.get("machine_contract_sha256") or "").lower() != current_contract_hash:
            diagnostics.append(f"ignored stale-contract C2b {mode} gate at {path}")
            continue
        source_ok = True
        source_paths: dict[str, Path] = {}
        for key in ("job_manifest", "summary"):
            source_path = _resolve(str(gate.get(key) or ""))
            source_hash = str(gate.get(f"{key}_sha256") or "")
            if not source_path.is_file() or source_hash.lower() != _sha256(source_path):
                diagnostics.append(f"ignored stale-source C2b {mode} gate at {path}: {key}")
                source_ok = False
                break
            source_paths[key] = source_path
        if not source_ok:
            continue
        try:
            source_manifest = _read_json(source_paths["job_manifest"])
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            diagnostics.append(f"ignored unreadable C2b {mode} gate source manifest at {path}: {exc}")
            continue
        if str(source_manifest.get("schema")) not in C2B_JOB_MANIFEST_SCHEMAS or str(
            source_manifest.get("study_mode") or ""
        ) != mode:
            diagnostics.append(f"ignored C2b {mode} gate with mismatched source JobManifest at {path}")
            continue
        candidates[mode].append((path, gate, str(source_manifest.get("schema") or "")))
    selected: dict[str, tuple[Path, dict[str, Any]]] = {}
    for mode, rows in candidates.items():
        v4_rows = [
            row
            for row in rows
            if row[2] == "md_qd_swarm_t32_c2b_v4_timeout_slate_job_manifest_v1"
        ]
        v3_rows = [row for row in rows if row[2] == "md_qd_swarm_t32_c2b_v3_slate_job_manifest_v1"]
        v2_rows = [row for row in rows if row[2] == "md_qd_swarm_t32_c2b_v2_slate_job_manifest_v1"]
        eligible = v4_rows if v4_rows else v3_rows if v3_rows else v2_rows if v2_rows else rows
        if len(eligible) == 1:
            selected[mode] = (eligible[0][0], eligible[0][1])
            if (v4_rows or v3_rows or v2_rows) and len(rows) > 1:
                diagnostics.append(
                    f"retained {len(rows) - 1} superseded C2b {mode} gate(s); "
                    + (
                        "C2b-v4 timeout amendment is current"
                        if v4_rows
                        else "C2b-v3 execution amendment is current"
                        if v3_rows
                        else "C2b-v2 is current"
                    )
                )
        elif len(eligible) > 1:
            diagnostics.append(
                f"ambiguous current-contract C2b {mode} gates: "
                + ", ".join(str(path) for path, _gate, _schema in eligible)
            )
    return selected, diagnostics


def _discover_current_fresh_static_binding_gate(
    *, notes_root: Path | None = None
) -> tuple[Path | None, dict[str, Any], list[str]]:
    """Discover one fully source-bound fresh G0/G1 static-binding v2 gate.

    The descriptor branch is deliberately independent of the frozen C2b
    contract binding.  A pass is usable only for smoke-JobManifest
    construction, and only when its immutable gate, JobManifest, execution
    summary, holdout record, and promoted G1 manifest still agree.  A stale or
    ambiguous artifact is reported but never promoted into CURRENT_STATUS.
    """

    diagnostics: list[str] = []
    root = (notes_root if notes_root is not None else ROOT / "paper_notes").resolve()
    if not root.is_dir():
        return None, {}, ["paper_notes directory is missing; no fresh static-binding gate can be discovered"]

    candidates: list[tuple[Path, dict[str, Any]]] = []
    for gate_path in sorted(root.rglob(FRESH_STATIC_BINDING_V2_GATE_FILENAME)):
        try:
            gate = _read_json(gate_path)
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            diagnostics.append(f"ignored unreadable fresh static-binding gate {gate_path}: {exc}")
            continue

        errors: list[str] = []
        if str(gate.get("schema") or "") != FRESH_STATIC_BINDING_V2_GATE_SCHEMA:
            errors.append("unsupported_schema")
        if str(gate.get("gate_status") or "") != FRESH_STATIC_BINDING_V2_PASS_STATUS or not bool(
            gate.get("passed")
        ):
            errors.append("not_a_passing_gate")
        if str(gate.get("evidence_scope") or "") != FRESH_STATIC_BINDING_SCOPE:
            errors.append("wrong_evidence_scope")
        if str(gate.get("unlocks") or "") != FRESH_STATIC_BINDING_UNLOCK:
            errors.append("wrong_unlock_scope")
        if bool(gate.get("scientific_best_profile_selected")):
            errors.append("incorrect_best_profile_promotion")
        if bool(gate.get("fresh_binding_eligible_for_descriptor_smoke")) is not True:
            errors.append("descriptor_smoke_construction_not_permitted")
        if bool(gate.get("within_g_t0_t1_target_identity_verified")) is not True:
            errors.append("within_g_target_identity_not_verified")
        geometry = gate.get("g0_g1_fresh_geometry_manipulation") or {}
        if not isinstance(geometry, dict) or bool(geometry.get("pass")) is not True:
            errors.append("g0_g1_geometry_manipulation_not_verified")
        try:
            gate_seeds = tuple(int(seed) for seed in list(gate.get("seeds") or []))
        except (TypeError, ValueError):
            gate_seeds = ()
        if gate_seeds != FRESH_STATIC_BINDING_SEEDS:
            errors.append("seed_block_mismatch")

        manifest_path = _resolve(str(gate.get("job_manifest_path") or ""))
        if not manifest_path.is_file() or str(gate.get("job_manifest_sha256") or "").lower() != _sha256(
            manifest_path
        ):
            errors.append("job_manifest_source_stale")
            manifest: dict[str, Any] = {}
        else:
            try:
                manifest = _read_json(manifest_path)
            except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
                errors.append(f"job_manifest_unreadable:{exc}")
                manifest = {}
        if manifest:
            if str(manifest.get("schema") or "") != FRESH_STATIC_BINDING_V2_MANIFEST_SCHEMA:
                errors.append("job_manifest_schema_mismatch")
            if str(manifest.get("payload_sha256") or "") != str(gate.get("job_manifest_payload_sha256") or ""):
                errors.append("job_manifest_payload_mismatch")
            try:
                manifest_seeds = tuple(int(seed) for seed in list(manifest.get("seeds") or []))
            except (TypeError, ValueError):
                manifest_seeds = ()
            if manifest_seeds != FRESH_STATIC_BINDING_SEEDS:
                errors.append("job_manifest_seed_block_mismatch")
            execution = manifest.get("execution") or {}
            if not isinstance(execution, dict) or bool(execution.get("runtime_or_training_allowed")):
                errors.append("job_manifest_allows_runtime_or_training")

        def _bound_record(record: object, label: str) -> Path | None:
            item = dict(record or {}) if isinstance(record, dict) else {}
            path = _resolve(str(item.get("path") or ""))
            if not path.is_file() or str(item.get("sha256") or "").lower() != _sha256(path):
                errors.append(f"{label}_source_stale")
                return None
            return path

        summary_path = _bound_record(gate.get("execution_summary"), "execution_summary")
        if summary_path is not None:
            try:
                summary = _read_json(summary_path)
            except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
                errors.append(f"execution_summary_unreadable:{exc}")
                summary = {}
            if str(summary.get("schema") or "") != FRESH_STATIC_BINDING_V2_EXECUTION_SCHEMA:
                errors.append("execution_summary_schema_mismatch")
            if manifest and str(summary.get("job_manifest_sha256") or "").lower() != _sha256(manifest_path):
                errors.append("execution_summary_manifest_mismatch")
            if manifest and str(summary.get("job_manifest_payload_sha256") or "") != str(
                manifest.get("payload_sha256") or ""
            ):
                errors.append("execution_summary_payload_mismatch")
            if int(summary.get("execution_failure_count", -1)) != 0:
                errors.append("execution_summary_reports_failure")

        holdout_path = _bound_record(gate.get("holdout_static_eligibility"), "holdout_static_eligibility")
        if holdout_path is not None:
            try:
                holdout = _read_json(holdout_path)
            except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
                errors.append(f"holdout_static_eligibility_unreadable:{exc}")
                holdout = {}
            if str(holdout.get("gate_status") or "") != "pass_static_profile_eligibility":
                errors.append("holdout_static_eligibility_not_passing")

        g1_record = gate.get("g1_descriptor_target_manifest")
        g1_index_path = _bound_record(g1_record, "g1_descriptor_target_manifest")
        if g1_index_path is not None:
            cells = gate.get("logical_scenario_cells") or {}
            g1_cells = cells.get("G1") if isinstance(cells, dict) else None
            if not isinstance(g1_cells, dict) or bool(g1_cells.get("same_exact_target_index")) is not True:
                errors.append("g1_logical_cell_identity_missing")
            elif _resolve(str(g1_cells.get("target_manifest_index") or "")).resolve() != g1_index_path.resolve():
                errors.append("g1_logical_cell_target_index_mismatch")

        if errors:
            diagnostics.append(f"ignored fresh static-binding gate {gate_path}: {', '.join(errors)}")
            continue
        candidates.append((gate_path, gate))

    if len(candidates) == 1:
        return candidates[0][0], candidates[0][1], diagnostics
    if not candidates:
        diagnostics.append("no current source-bound fresh static-binding v2 gate was found")
    else:
        diagnostics.append(
            "ambiguous source-bound fresh static-binding v2 gates: "
            + ", ".join(str(path) for path, _gate in candidates)
        )
    return None, {}, diagnostics


def _discover_current_c2b_execution_progress(
    current_contract_hash: str,
    *,
    notes_root: Path | None = None,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Discover source-bound C2b execution progress without inferring a gate.

    A C2b gate is intentionally written only after every pre-registered action
    row has completed and the dedicated auditor has run.  Before that point,
    treating the absence of a gate as ``not_run`` loses important provenance:
    an interrupted or live study can otherwise look indistinguishable from an
    unlaunched study.  This helper therefore reads only the immutable
    JobManifest, the parallel-plan artifact, and source-bound live-result
    artifacts.  It never examines outcome values and never grants an unlock.
    """

    root = notes_root if notes_root is not None else ROOT / "paper_notes"
    candidates: dict[str, list[dict[str, Any]]] = {"micro": [], "confirmatory": []}
    diagnostics: list[str] = []
    if not root.is_dir():
        return {}, ["paper_notes directory is missing; no C2b execution progress can be discovered"]

    for plan_path in sorted(root.rglob(C2B_PARALLEL_PLAN_FILENAME)):
        try:
            parallel_plan = _read_json(plan_path)
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            diagnostics.append(f"ignored unreadable C2b parallel plan {plan_path}: {exc}")
            continue
        if str(parallel_plan.get("schema")) != "md_qd_swarm_t32_c2b_slate_parallel_plan_v2":
            diagnostics.append(f"ignored unsupported C2b parallel-plan schema at {plan_path}")
            continue

        cancellation_path = plan_path.parent / C2B_EXECUTION_CANCELLATION_FILENAME
        if cancellation_path.is_file():
            try:
                cancellation = _read_json(cancellation_path)
            except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
                diagnostics.append(f"invalid C2b execution cancellation {cancellation_path}: {exc}")
            else:
                cancellation_ok = (
                    str(cancellation.get("schema") or "") == C2B_EXECUTION_CANCELLATION_SCHEMA
                    and _resolve(str(cancellation.get("parallel_plan") or "")).resolve() == plan_path.resolve()
                    and str(cancellation.get("parallel_plan_sha256") or "").lower() == _sha256(plan_path)
                    and cancellation.get("scientific_outcome_inspected") is False
                    and str(cancellation.get("reason") or "")
                    in {
                        "pre_execution_contract_bug_decision_timing_preregistration_missing",
                        "visual_guard_restore_to_boundary_numeric_drift_reproduced_two_independent_seeds",
                        "row_timeout_included_deep_validation_startup_overhead",
                    }
                )
                if cancellation_ok:
                    diagnostics.append(f"ignored explicitly cancelled pre-outcome C2b execution plan at {plan_path}")
                    continue
                diagnostics.append(f"invalid C2b execution cancellation binding at {cancellation_path}")

        manifest_path = _resolve(str(parallel_plan.get("job_manifest") or ""))
        if not manifest_path.is_file():
            diagnostics.append(f"ignored C2b parallel plan with missing JobManifest at {plan_path}")
            continue
        try:
            manifest = _read_json(manifest_path)
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            diagnostics.append(f"ignored unreadable C2b JobManifest {manifest_path}: {exc}")
            continue
        manifest_schema = str(manifest.get("schema") or "")
        if manifest_schema not in C2B_JOB_MANIFEST_SCHEMAS:
            diagnostics.append(f"ignored unsupported C2b JobManifest schema at {manifest_path}")
            continue
        mode = str(manifest.get("study_mode") or "")
        if mode not in candidates:
            diagnostics.append(f"ignored C2b JobManifest with unsupported mode {mode!r} at {manifest_path}")
            continue
        contracts = dict(manifest.get("contracts") or {})
        if manifest_schema in {
            "md_qd_swarm_t32_c2b_slate_job_manifest_v2",
            "md_qd_swarm_t32_c2b_confirmatory_slate_job_manifest_v1",
        }:
            bound_contract_hash = str(dict(contracts.get("machine") or {}).get("sha256") or "").lower()
        else:
            prereg_record = dict(contracts.get("c2b_v2_preregistration") or {})
            prereg_path = _resolve(str(prereg_record.get("path") or ""))
            bound_contract_hash = ""
            if prereg_path.is_file() and str(prereg_record.get("sha256") or "").lower() == _sha256(prereg_path):
                try:
                    prereg = _read_json(prereg_path)
                except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
                    diagnostics.append(f"ignored unreadable C2b-v2 preregistration {prereg_path}: {exc}")
                else:
                    if str(prereg.get("schema") or "") == "md_qd_swarm_t32_c2b_v2_preregistration_v1":
                        bound_contract_hash = str(
                            dict(dict(prereg.get("parent_contracts") or {}).get("machine_contract") or {}).get(
                                "sha256"
                            )
                            or ""
                        ).lower()
            else:
                diagnostics.append(f"ignored stale C2b-v2 preregistration binding at {manifest_path}")
        if bound_contract_hash != current_contract_hash:
            diagnostics.append(f"ignored stale-contract C2b {mode} execution plan at {plan_path}")
            continue
        manifest_sha256 = _sha256(manifest_path)
        manifest_payload_sha256 = str(manifest.get("payload_sha256") or "").lower()
        if (
            str(parallel_plan.get("job_manifest_sha256") or "").lower() != manifest_sha256
            or str(parallel_plan.get("job_manifest_payload_sha256") or "").lower()
            != manifest_payload_sha256
        ):
            diagnostics.append(f"ignored stale-bound C2b {mode} parallel plan at {plan_path}")
            continue

        tasks = list(parallel_plan.get("tasks") or [])
        task_count = parallel_plan.get("task_count")
        if not isinstance(task_count, int) or task_count <= 0 or len(tasks) != task_count:
            diagnostics.append(f"ignored malformed C2b {mode} task count at {plan_path}")
            continue
        expected_keys: set[tuple[str, str]] = set()
        malformed_task = False
        for task in tasks:
            if not isinstance(task, dict):
                malformed_task = True
                break
            key = (str(task.get("job_id") or ""), str(task.get("action_role") or ""))
            if not all(key) or key in expected_keys:
                malformed_task = True
                break
            expected_keys.add(key)
        if malformed_task or len(expected_keys) != task_count:
            diagnostics.append(f"ignored malformed or duplicate C2b {mode} tasks at {plan_path}")
            continue

        observed_keys: set[tuple[str, str]] = set()
        invalid_result_count = 0
        unreadable_result_count = 0
        execution_ok_count = 0
        execution_failure_count = 0
        activation_pass_count = 0
        outcome_horizon_completed_count = 0
        newest_result_mtime: float | None = None
        for result_path in sorted(plan_path.parent.rglob(C2B_LIVE_RESULT_FILENAME)):
            try:
                result = _read_json(result_path)
            except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
                # The live runner writes one small result file at completion.
                # A concurrently refreshed status can observe a file during that
                # write, so an unreadable JSON file is intentionally not called
                # an algorithm or integrity failure until a later refresh can
                # distinguish a transient write from a persistent corruption.
                unreadable_result_count += 1
                continue
            if str(result.get("schema")) != "md_qd_swarm_t32_c2b_slate_live_result_v2":
                invalid_result_count += 1
                continue
            if (
                str(result.get("job_manifest_sha256") or "").lower() != manifest_sha256
                or str(result.get("job_manifest_payload_sha256") or "").lower()
                != manifest_payload_sha256
            ):
                # The same output directory may safely contain another study's
                # artifacts; it is not evidence for this JobManifest.
                continue
            key = (str(result.get("job_id") or ""), str(result.get("action_role") or ""))
            if key not in expected_keys or key in observed_keys:
                invalid_result_count += 1
                continue
            observed_keys.add(key)
            newest_result_mtime = max(newest_result_mtime or 0.0, result_path.stat().st_mtime)
            if bool(result.get("execution_ok")):
                execution_ok_count += 1
            else:
                execution_failure_count += 1
            if str(result.get("activation_gate_status") or "") == "pass_c2b_slate_activation":
                activation_pass_count += 1
            if bool(result.get("outcome_horizon_completed")):
                outcome_horizon_completed_count += 1

        observed_count = len(observed_keys)
        if invalid_result_count:
            execution_state = "execution_artifact_integrity_invalid"
        elif unreadable_result_count:
            execution_state = "execution_artifact_write_or_read_pending"
        elif observed_count == 0:
            execution_state = "registered_pending_execution"
        elif observed_count < task_count:
            execution_state = "execution_started_gate_pending"
        else:
            execution_state = "execution_complete_audit_pending"
        candidates[mode].append(
            {
                "execution_state": execution_state,
                "parallel_plan": _rel(plan_path),
                "parallel_plan_sha256": _sha256(plan_path),
                "job_manifest": _rel(manifest_path),
                "job_manifest_sha256": manifest_sha256,
                "job_manifest_payload_sha256": manifest_payload_sha256,
                "job_manifest_schema": manifest_schema,
                "expected_action_rows": task_count,
                "observed_action_rows": observed_count,
                "execution_ok_action_rows": execution_ok_count,
                "execution_failure_action_rows": execution_failure_count,
                "activation_pass_action_rows": activation_pass_count,
                "outcome_horizon_completed_action_rows": outcome_horizon_completed_count,
                "invalid_result_artifact_count": invalid_result_count,
                "unreadable_result_artifact_count": unreadable_result_count,
                "newest_result_utc": (
                    datetime.fromtimestamp(newest_result_mtime, timezone.utc).isoformat()
                    if newest_result_mtime is not None
                    else None
                ),
                "gate_status": None,
                "unlocks": None,
                "retrain_permission": False,
                "rule": (
                    "Execution progress is provenance only. No outcome value is read and no C2b "
                    "gate, scale permission, C3 permission, or C4 permission is inferred until "
                    "the dedicated C2b auditor writes a current-contract gate."
                ),
            }
        )

    selected: dict[str, dict[str, Any]] = {}
    for mode, rows in candidates.items():
        v4_rows = [
            row
            for row in rows
            if row.get("job_manifest_schema")
            == "md_qd_swarm_t32_c2b_v4_timeout_slate_job_manifest_v1"
        ]
        v3_rows = [
            row
            for row in rows
            if row.get("job_manifest_schema") == "md_qd_swarm_t32_c2b_v3_slate_job_manifest_v1"
        ]
        v2_rows = [
            row
            for row in rows
            if row.get("job_manifest_schema") == "md_qd_swarm_t32_c2b_v2_slate_job_manifest_v1"
        ]
        eligible = v4_rows if v4_rows else v3_rows if v3_rows else v2_rows if v2_rows else rows
        if len(eligible) == 1:
            selected[mode] = eligible[0]
            if (v4_rows or v3_rows or v2_rows) and len(rows) > 1:
                diagnostics.append(
                    f"retained {len(rows) - 1} superseded C2b {mode} execution plan(s); "
                    + (
                        "C2b-v4 timeout amendment is current"
                        if v4_rows
                        else "C2b-v3 execution amendment is current"
                        if v3_rows
                        else "C2b-v2 is current"
                    )
                )
        elif len(eligible) > 1:
            diagnostics.append(
                f"ambiguous current-contract C2b {mode} execution plans: "
                + ", ".join(str(row["parallel_plan"]) for row in eligible)
            )
    return selected, diagnostics


def _validate_c2b_confirmatory_preregistration(
    contract: dict[str, Any], active_micro_execution: dict[str, Any]
) -> tuple[bool, list[str]]:
    """Validate a version-isolated confirmatory study without rewriting C2b micro provenance.

    The micro JobManifest binds the current machine-contract hash. Embedding a
    later 12-seed study into that file would change the hash and make the just
    collected micro evidence look stale. The confirmatory study is therefore
    a separately versioned, machine/behavior-hash-bound registration.
    """

    errors: list[str] = []
    if not C2B_CONFIRMATORY_PREREGISTRATION.is_file():
        return False, ["No version-isolated C2b confirmatory preregistration exists"]
    try:
        study = _read_json(C2B_CONFIRMATORY_PREREGISTRATION)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        return False, [f"C2b confirmatory preregistration is unreadable: {exc}"]
    if str(study.get("schema")) != "md_qd_swarm_t32_c2b_slate_confirmatory_preregistration_v2":
        errors.append("C2b confirmatory study schema is unsupported")
    if study.get("created_before_micro_outcome_read") is not True:
        errors.append("C2b confirmatory study does not state pre-micro-outcome registration")
    frozen_against = study.get("frozen_against") or {}
    if not isinstance(frozen_against, dict):
        errors.append("C2b confirmatory study lacks frozen_against bindings")
        frozen_against = {}
    machine_binding = frozen_against.get("machine_contract") or {}
    expected_machine_hash = str(contract.get("_contract_sha256") or "").lower()
    if (
        not isinstance(machine_binding, dict)
        or str(machine_binding.get("sha256") or "").lower() != expected_machine_hash
        or _resolve(str(machine_binding.get("path") or "")).resolve()
        != Path(DEFAULT_CONTRACT_PATH).resolve()
    ):
        errors.append("C2b confirmatory study is not bound to the current frozen machine contract")
    authority = contract.get("authority") or {}
    behavior_path = _resolve(str(authority.get("behavior_pressure_contract") or ""))
    behavior_binding = frozen_against.get("behavior_pressure_contract") or {}
    if (
        not isinstance(behavior_binding, dict)
        or str(behavior_binding.get("sha256") or "").lower() != _sha256(behavior_path).lower()
        or _resolve(str(behavior_binding.get("path") or "")).resolve() != behavior_path.resolve()
    ):
        errors.append("C2b confirmatory study is not bound to the current behavior-pressure contract")
    active_micro_binding = frozen_against.get("active_micro_job_manifest") or {}
    active_micro_path = _resolve(str(active_micro_execution.get("job_manifest") or ""))
    frozen_micro_path = _resolve(
        str(active_micro_binding.get("path") or "")
        if isinstance(active_micro_binding, dict)
        else ""
    )
    active_micro_manifest: dict[str, Any] = {}
    if not active_micro_path.is_file():
        errors.append("No unique active C2b micro JobManifest is available for confirmatory disjointness")
    else:
        try:
            active_micro_manifest = _read_json(active_micro_path)
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            errors.append(f"Active C2b micro JobManifest is unreadable: {exc}")
        else:
            direct_binding = bool(
                isinstance(active_micro_binding, dict)
                and frozen_micro_path.resolve() == active_micro_path.resolve()
                and str(active_micro_binding.get("sha256") or "").lower()
                == _sha256(active_micro_path).lower()
                and str(active_micro_binding.get("payload_sha256") or "").lower()
                == str(active_micro_manifest.get("payload_sha256") or "").lower()
            )
            parent_binding = dict(active_micro_manifest.get("parent_c2b_v3_manifest") or {})
            inherited_binding = bool(
                str(active_micro_manifest.get("schema") or "")
                == "md_qd_swarm_t32_c2b_v4_timeout_slate_job_manifest_v1"
                and isinstance(active_micro_binding, dict)
                and _resolve(str(parent_binding.get("path") or "")).resolve()
                == frozen_micro_path.resolve()
                and str(parent_binding.get("sha256") or "").lower()
                == str(active_micro_binding.get("sha256") or "").lower()
                and str(parent_binding.get("payload_sha256") or "").lower()
                == str(active_micro_binding.get("payload_sha256") or "").lower()
                and dict(active_micro_manifest.get("timeout_execution_amendment") or {}).get(
                    "scientific_parameters_changed"
                )
                is False
            )
            if not (direct_binding or inherited_binding):
                errors.append(
                    "C2b confirmatory study is not bound to the active micro JobManifest or its unchanged v3 science parent"
                )
            if str(active_micro_manifest.get("study_mode") or "") != "micro":
                errors.append("C2b confirmatory active-micro binding does not point to a micro study")
    if not C2B_CONFIRMATORY_PREREGISTRATION_AUDIT.is_file():
        errors.append("C2b confirmatory preregistration audit is missing")
    else:
        try:
            preregistration_audit = _read_json(C2B_CONFIRMATORY_PREREGISTRATION_AUDIT)
            if (
                str(preregistration_audit.get("schema"))
                != "md_qd_swarm_t32_c2b_confirmatory_preregistration_audit_v2"
                or str(preregistration_audit.get("preregistration_sha256") or "").lower()
                != _sha256(C2B_CONFIRMATORY_PREREGISTRATION).lower()
                or str(preregistration_audit.get("gate_status"))
                != "pass_c2b_confirmatory_preregistration"
                or bool(preregistration_audit.get("execution_permission"))
            ):
                errors.append("C2b confirmatory preregistration audit is stale, failed, or grants execution")
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            errors.append(f"C2b confirmatory preregistration audit is unreadable: {exc}")
    if not C2B_CONFIRMATORY_EXECUTION_CONTRACT_SMOKE.is_file():
        errors.append("C2b confirmatory executable builder/runner/auditor contract smoke is missing")
    else:
        try:
            execution_smoke = _read_json(C2B_CONFIRMATORY_EXECUTION_CONTRACT_SMOKE)
            if (
                str(execution_smoke.get("schema"))
                != "md_qd_swarm_t32_c2b_confirmatory_execution_contract_smoke_v1"
                or str(execution_smoke.get("gate_status"))
                != "pass_c2b_confirmatory_execution_contract_smoke"
                or not all(value is True for value in dict(execution_smoke.get("checks") or {}).values())
            ):
                errors.append("C2b confirmatory executable contract smoke is incomplete or failed")
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            errors.append(f"C2b confirmatory executable contract smoke is unreadable: {exc}")
    if str(study.get("mode")) != "confirmatory":
        errors.append("C2b confirmatory study mode is not confirmatory")
    confirmatory_seeds = list(study.get("base_seed_block") or [])
    try:
        confirmatory_seed_values = [int(seed) for seed in confirmatory_seeds]
    except (TypeError, ValueError):
        confirmatory_seed_values = []
        errors.append("C2b confirmatory seed block is unreadable")
    if len(confirmatory_seed_values) != 12 or len(set(confirmatory_seed_values)) != 12:
        errors.append("C2b confirmatory study must freeze exactly 12 unique base seeds")
    micro_seeds: set[int] = set()
    try:
        active_micro_jobs = list(active_micro_manifest.get("jobs") or [])
        micro_seeds = {int(dict(job).get("seed")) for job in active_micro_jobs}
    except (TypeError, ValueError):
        errors.append("Active C2b micro JobManifest seed block is unreadable")
    if len(micro_seeds) != 4:
        errors.append("Active C2b micro JobManifest must bind exactly four base seeds")
    try:
        declared_micro_seeds = {
            int(seed)
            for seed in list((study.get("seed_disjointness") or {}).get("micro_base_seed_block") or [])
        }
    except (TypeError, ValueError, AttributeError):
        declared_micro_seeds = set()
        errors.append("C2b confirmatory declared micro seed block is unreadable")
    if declared_micro_seeds != micro_seeds:
        errors.append("C2b confirmatory declared micro seeds differ from the active JobManifest")
    confirmatory_seed_set = set(confirmatory_seed_values)
    if micro_seeds & confirmatory_seed_set:
        errors.append("C2b confirmatory seeds overlap the micro seed block")
    innerdev_seeds = {
        int(seed)
        for seed in list(
            (((contract.get("split_contract") or {}).get("train_partition") or {}).get("inner_dev_seeds"))
            or []
        )
    }
    if not confirmatory_seed_set.issubset(innerdev_seeds):
        errors.append("C2b confirmatory seeds are outside train_innerdev32")
    required_cells = {"G0T1", "G1T1"}
    if set(study.get("required_scenario_cells") or []) != required_cells:
        errors.append("C2b confirmatory scenario cells must be exactly G0T1 and G1T1")
    cell_rows = study.get("scenario_cells")
    if not isinstance(cell_rows, dict) or set(cell_rows) != required_cells:
        errors.append("C2b confirmatory scenario-cell bindings are incomplete")
    else:
        for cell in sorted(required_cells):
            row = cell_rows.get(cell)
            if not isinstance(row, dict) or {int(seed) for seed in list(row.get("base_seeds") or [])} != confirmatory_seed_set:
                errors.append(f"C2b confirmatory {cell} does not bind the frozen shared seed block")
    if int(study.get("jobs_per_scenario") or 0) != 12:
        errors.append("C2b confirmatory jobs_per_scenario must be 12")
    if int(study.get("job_count") or 0) != 24 or int(study.get("live_action_row_count") or 0) != 96:
        errors.append("C2b confirmatory job/row count must be 24 jobs and 96 live action rows")
    if str(study.get("decision_context")) != "runtime_retask":
        errors.append("C2b confirmatory must retain runtime_retask decision context")
    if int(study.get("decision_update_index") or -1) != 24:
        errors.append("C2b confirmatory must retain the preregistered U24 decision")
    execution = study.get("execution_contract") or {}
    if (
        not isinstance(execution, dict)
        or int(execution.get("maximum_parallel_isaac_processes") or -1) != 4
        or int(execution.get("maximum_retries_per_row") or -1) != 1
        or int(execution.get("outcome_horizon_updates") or -1) != 440
        or execution.get("early_stop_disabled") is not True
        or execution.get("single_forced_decision_only") is not True
        or "--t32-forced-all-decisions" not in list(execution.get("forbidden_source_flags") or [])
    ):
        errors.append("C2b confirmatory execution contract is incomplete")
    analysis = study.get("statistical_analysis") or {}
    gate = ((contract.get("gate_registry") or {}).get("G_C2B_SLATE_CONFIRMATORY") or {})
    if not isinstance(analysis, dict) or not isinstance(gate, dict):
        errors.append("C2b confirmatory statistical gate is missing")
    else:
        if str(analysis.get("implementation")) != (
            "method.t32_qd_rl.c2b_confirmatory_statistics.confirmatory_clustered_statistics"
        ):
            errors.append("C2b confirmatory clustered-statistics implementation is not frozen")
        for key in (
            "minimum_seeds_per_scenario",
            "minimum_positive_seed_fraction",
            "minimum_median_best_executed_useful_delta_confirmed_u440",
            "minimum_mean_best_executed_useful_delta_confirmed_u440",
        ):
            if analysis.get(key) != gate.get(key):
                errors.append(f"C2b confirmatory statistical threshold differs for {key}")
        if str(analysis.get("independent_unit")) != "paired_base_seed_cluster":
            errors.append("C2b confirmatory must use paired base-seed clusters")
        correction = analysis.get("multiple_comparison") or {}
        if not isinstance(correction, dict) or str(correction.get("procedure")) != "Holm":
            errors.append("C2b confirmatory must freeze Holm scenario-family correction")
    return not errors, errors


def _markdown(status: dict[str, Any]) -> str:
    interpretation = status["latest_profile_artifact_interpretation"]
    stages = status["stage_status"]
    combinations = status["behavior_pressure_combinations"]
    preregistration = status["preregistration_status"]
    lines = [
        "# T32 当前唯一状态",
        "",
        f"更新时间：`{status['updated_utc']}`",
        f"机器合同：`{status['machine_contract_version']}` / `{status['machine_contract_sha256']}`",
        "",
        "> 本文件与 `CURRENT_STATUS.json` 是当前状态入口；Plan 01–15 中冲突的旧状态、旧默认值和旧结论均不再生效。",
        "",
        "## 一句话结论",
        "",
        status["one_sentence_status"],
        "",
        "## 最新静态证据的正确解释",
        "",
        f"- artifact：`{interpretation['base_tag']}`",
        f"- 证据角色：`{interpretation['evidence_scope']}`",
        f"- 科学状态：`{interpretation['scientific_status']}`",
        f"- 已完成且静态审计合法的 candidate profiles：`{', '.join(interpretation['legal_candidate_aliases']) or 'none'}`",
        f"- frozen v2b holdout control：`{interpretation['frozen_control_status']}`",
        f"- anti-greedy diagnostic：`{interpretation['anti_greedy_status']}`",
        f"- 是否选出最佳 profile：`{str(interpretation['scientific_best_profile_selected']).lower()}`",
        f"- 历史 artifact contract 与当前解释合同是否不同：`{str(interpretation['artifact_contract_differs_from_current']).lower()}`",
        "",
        "## F1–F9 当前组合",
        "",
        "F1–F9 是相关的 behavior-pressure axes/proxies，不是九个独立 family。",
        "",
        "| 角色 | 组合 | 当前许可 |",
        "|---|---|---|",
    ]
    for name, row in combinations.items():
        axes = "+".join(str(axis).upper() for axis in row["hypothesis_axes"])
        lines.append(f"| `{name}` | `{axes}` | `{row['status']}` |")
    lines.extend(
        [
            "",
            "## 预注册边界",
            "",
            f"- co-design round：`{preregistration['codesign_round_index']}/{preregistration['maximum_codesign_rounds']}`",
            f"- validation64 use count：`{preregistration['validation64_use_count']}`",
            f"- blind128 use count：`{preregistration['blind128_use_count']}`",
            f"- 当前 study：`{preregistration['active_study_version']}`",
            "",
            "## 阶段状态",
            "",
            "| 阶段 | 状态 | 说明 |",
            "|---|---|---|",
        ]
    )
    for name, row in stages.items():
        lines.append(f"| `{name}` | `{row['status']}` | {row['reason']} |")
    lines.extend(["", "## 当前允许的下一步", ""])
    for index, item in enumerate(status["next_actions"], start=1):
        lines.append(f"{index}. {item}")
    lines.extend(["", "## 当前禁止", ""])
    for item in status["blocked_actions"]:
        lines.append(f"- {item}")
    lines.extend(["", "## 证据边界", ""])
    for item in status["claim_boundaries"]:
        lines.append(f"- {item}")
    lines.extend(["", "## 来源", ""])
    for name, source in status["sources"].items():
        lines.append(f"- `{name}`: `{source['path']}` / `{source['sha256'] or 'missing'}`")
    lines.append("")
    return "\n".join(lines)


def _current_status_markdown(status: dict[str, Any]) -> str:
    """Render an ASCII-only status view safe under every Windows console/editor.

    The JSON is the machine authority.  This companion view must stay readable
    even when a legacy Windows code page mishandles Chinese UTF-8 text.
    """
    interpretation = status["latest_profile_artifact_interpretation"]
    lines = [
        "# T32 Current Authoritative Status",
        "",
        f"Updated (UTC): `{status['updated_utc']}`",
        f"Machine contract: `{status['machine_contract_version']}` / `{status['machine_contract_sha256']}`",
        "",
        "> `CURRENT_STATUS.json` is the machine authority; this Markdown is its readable rendering. "
        "Narrative status/defaults in historical plans never authorize execution.",
        "",
        "## One-sentence conclusion",
        "",
        status["one_sentence_status"],
        "",
        "## Latest static-artifact interpretation",
        "",
        f"- artifact: `{interpretation['base_tag']}`",
        f"- evidence scope: `{interpretation['evidence_scope']}`",
        f"- scientific status: `{interpretation['scientific_status']}`",
        f"- legal static candidates: `{', '.join(interpretation['legal_candidate_aliases']) or 'none'}`",
        f"- frozen v2b control: `{interpretation['frozen_control_status']}`",
        f"- best profile selected: `{str(interpretation['scientific_best_profile_selected']).lower()}`",
        "",
        "## Registered behavior-pressure combinations",
        "",
        "F1-F9 are related behavior-pressure axes/proxies, not independent task families.",
        "",
        "| role | axes | current permission |",
        "|---|---|---|",
    ]
    for name, row in status["behavior_pressure_combinations"].items():
        axes = "+".join(str(axis).upper() for axis in row["hypothesis_axes"])
        lines.append(f"| `{name}` | `{axes}` | `{row['status']}` |")
    preregistration = status["preregistration_status"]
    lines.extend([
        "",
        "## Preregistration",
        "",
        f"- co-design round: `{preregistration['codesign_round_index']}/{preregistration['maximum_codesign_rounds']}`",
        f"- validation64 uses: `{preregistration['validation64_use_count']}`",
        f"- blind128 uses: `{preregistration['blind128_use_count']}`",
        f"- active study: `{preregistration['active_study_version']}`",
    ])
    lines.extend([
        "",
        "## Stage status",
        "",
        "| stage | status | reason |",
        "|---|---|---|",
    ])
    for name, row in status["stage_status"].items():
        lines.append(f"| `{name}` | `{row['status']}` | {row['reason']} |")
    lines.extend(["", "## Allowed next actions", ""])
    lines.extend(f"{index}. {item}" for index, item in enumerate(status["next_actions"], start=1))
    lines.extend(["", "## Prohibited actions", ""])
    lines.extend(f"- {item}" for item in status["blocked_actions"])
    lines.extend(["", "## Evidence boundaries", ""])
    lines.extend(f"- {item}" for item in status["claim_boundaries"])
    lines.extend(["", "## Source hashes", ""])
    lines.extend(
        f"- `{name}`: `{source['path']}` / `{source['sha256'] or 'missing'}`"
        for name, source in status["sources"].items()
    )
    return "\n".join(lines) + "\n"


def build_status() -> dict[str, Any]:
    _read_json(Path(DEFAULT_CONTRACT_PATH))
    contract = load_t32_machine_contract(DEFAULT_CONTRACT_PATH)
    authority = contract.get("authority") or {}
    configured_json = _resolve(str(authority.get("current_status_json") or ""))
    configured_markdown = _resolve(str(authority.get("current_status_markdown") or ""))
    if configured_json.resolve() != STATUS_JSON.resolve():
        raise ValueError(
            "Machine contract current_status_json path does not match the canonical output: "
            f"{configured_json} != {STATUS_JSON}"
        )
    if configured_markdown.resolve() != STATUS_MD.resolve():
        raise ValueError(
            "Machine contract current_status_markdown path does not match the canonical output: "
            f"{configured_markdown} != {STATUS_MD}"
        )
    artifact_paths = contract.get("artifacts") or {}
    summary_path = _resolve(str(artifact_paths["latest_profile_static_summary"]))
    run_results_path = _resolve(str(artifact_paths["latest_profile_static_run_results"]))
    runtime_pressure_path = _resolve(
        str(artifact_paths.get("runtime_behavior_pressure_readiness") or "")
    )
    summary = _read_json(summary_path) if summary_path.is_file() else {}
    run_results = _read_json(run_results_path) if run_results_path.is_file() else {}
    runtime_pressure = _read_json(runtime_pressure_path) if runtime_pressure_path.is_file() else {}
    registry_path = _resolve(str(authority.get("experiment_registry") or ""))
    if registry_path.resolve() in {STATUS_JSON.resolve(), STATUS_MD.resolve()}:
        raise ValueError("CURRENT_STATUS dependency cycle: experiment_registry points to status output")
    registry = _read_json(registry_path) if registry_path.is_file() else {}
    registered_hypotheses = registry.get("registered_hypotheses") or {}
    registry_study = registry.get("study") or {}
    registry_authority = registry.get("authority") or {}
    current_contract_hash = str(contract["_contract_sha256"]).lower()
    prerequisite_errors: list[str] = []
    registered_machine = registry_authority.get("machine_contract") or {}
    if str(registered_machine.get("sha256")).lower() != current_contract_hash:
        prerequisite_errors.append(
            "EXPERIMENT_REGISTRY machine-contract hash is stale"
        )
    behavior_path = _resolve(str(authority.get("behavior_pressure_contract") or ""))
    behavior_hash = _sha256(behavior_path) if behavior_path.is_file() else "missing"
    registered_behavior = registry_authority.get("behavior_pressure_contract") or {}
    if str(registered_behavior.get("sha256")).lower() != behavior_hash:
        prerequisite_errors.append(
            "EXPERIMENT_REGISTRY behavior-pressure hash is stale"
        )
    descriptor_formal_blocker = (
        _read_json(DESCRIPTOR_FORMAL_CONTROL_BLOCKER)
        if DESCRIPTOR_FORMAL_CONTROL_BLOCKER.is_file()
        else {}
    )
    registered_descriptor_blocker = (
        registry_authority.get("descriptor_formal_control_blocker") or {}
    )
    descriptor_blocker_hash = (
        _sha256(DESCRIPTOR_FORMAL_CONTROL_BLOCKER)
        if DESCRIPTOR_FORMAL_CONTROL_BLOCKER.is_file()
        else "missing"
    )
    if str(registered_descriptor_blocker.get("sha256")).lower() != descriptor_blocker_hash:
        prerequisite_errors.append(
            "EXPERIMENT_REGISTRY descriptor-formal-control blocker hash is stale"
        )
    descriptor_minimum_matrix = dict(
        descriptor_formal_blocker.get("minimum_control_matrix_v2") or {}
    )
    descriptor_formal_permissions = dict(descriptor_formal_blocker.get("permissions") or {})
    descriptor_formal_fail_closed = bool(
        str(descriptor_formal_blocker.get("status"))
        == "blocked_pending_v2_preregistration_and_resource_reallocation"
        and int(descriptor_minimum_matrix.get("minimum_complete_row_count", 0)) == 300
        and descriptor_formal_permissions.get("formal_descriptor_execution_allowed") is False
    )
    if not descriptor_formal_fail_closed:
        prerequisite_errors.append("descriptor formal-control matrix is not fail-closed")
    for code_name, row_any in (registry.get("frozen_code") or {}).items():
        row = row_any or {}
        code_path = _resolve(str(row.get("path") or ""))
        if not code_path.is_file() or str(row.get("sha256")) != _sha256(code_path):
            prerequisite_errors.append(
                f"EXPERIMENT_REGISTRY frozen-code hash is stale for {code_name}"
            )
        if code_path.resolve() in {STATUS_JSON.resolve(), STATUS_MD.resolve()}:
            raise ValueError(
                f"CURRENT_STATUS dependency cycle through frozen_code.{code_name}: {code_path}"
            )
    behavior_audit_path = PLAN_DIR / "BEHAVIOR_PRESSURE_CONTRACT_AUDIT.json"
    behavior_audit = _read_json(behavior_audit_path) if behavior_audit_path.is_file() else {}
    f2_audit_path = _resolve(
        str(artifact_paths.get("f2_opening_diagnostic_source_audit") or "")
    )
    f2_audit = _read_json(f2_audit_path) if f2_audit_path.is_file() else {}
    realism_audit_path = _resolve(
        str(artifact_paths.get("realism_calibration_audit") or "")
    )
    realism_audit = _read_json(realism_audit_path) if realism_audit_path.is_file() else {}
    external_readiness_path = EXTERNAL_BASELINE_READINESS_CURRENT
    external_readiness = (
        _read_json(external_readiness_path) if external_readiness_path.is_file() else {}
    )
    qd_persistence = (
        _read_json(QD_ARCHIVE_PERSISTENCE_SMOKE)
        if QD_ARCHIVE_PERSISTENCE_SMOKE.is_file()
        else {}
    )
    c4_c5_status = (
        _read_json(C4_C5_IMPLEMENTATION_STATUS)
        if C4_C5_IMPLEMENTATION_STATUS.is_file()
        else {}
    )
    qd_persistence_ready = bool(
        qd_persistence.get("gate_status") == "pass_qd_archive_persistence_smoke"
        and qd_persistence.get("c5_online_closure_established") is False
        and dict(qd_persistence.get("checks") or {})
        and all(value is True for value in dict(qd_persistence.get("checks") or {}).values())
        and str(dict(c4_c5_status.get("c5") or {}).get("status") or "")
        == "blocked_persistent_ask_rollout_tell_next_ask_loop_absent_persistence_ready"
    )
    c2c_value_slate_smoke = (
        _read_json(C2C_VALUE_SLATE_SMOKE) if C2C_VALUE_SLATE_SMOKE.is_file() else {}
    )
    c2c_value_slate_construction_ready = (
        c2c_value_slate_smoke.get("schema")
        == "md_qd_swarm_t32_c2c_value_slate_smoke_v1"
        and c2c_value_slate_smoke.get("status")
        == "pass_c2c_value_slate_construction_smoke"
        and dict(c2c_value_slate_smoke.get("slate") or {}).get(
            "candidate_rank_used_for_selection"
        )
        is False
        and dict(c2c_value_slate_smoke.get("slate") or {}).get(
            "f9_proxy_role_used_for_value"
        )
        is False
        and dict(c2c_value_slate_smoke.get("slate") or {}).get(
            "live_execution_permission"
        )
        is False
    )
    c2c_development_u440 = (
        _read_json(C2C_DEVELOPMENT_U440) if C2C_DEVELOPMENT_U440.is_file() else {}
    )
    c2c_value_calibration = (
        _read_json(C2C_VALUE_CALIBRATION) if C2C_VALUE_CALIBRATION.is_file() else {}
    )
    c2c_value_calibration_failed = bool(
        c2c_development_u440.get("gate_status") == "pass_c2c_development_u440_execution"
        and c2c_value_calibration.get("gate_status") == "fail_candidate_long_horizon_value_calibration"
        and c2c_value_calibration.get("confirmation_live_permission") is False
    )
    c2d_preregistration = (
        _read_json(C2D_PREREGISTRATION) if C2D_PREREGISTRATION.is_file() else {}
    )
    c2d_static = _read_json(C2D_STATIC_BATCH) if C2D_STATIC_BATCH.is_file() else {}
    c2d_actoroff = _read_json(C2D_ACTOROFF_SUMMARY) if C2D_ACTOROFF_SUMMARY.is_file() else {}
    c2d_u220 = _read_json(C2D_U220_SUMMARY) if C2D_U220_SUMMARY.is_file() else {}
    c2d_u440 = _read_json(C2D_U440_SUMMARY) if C2D_U440_SUMMARY.is_file() else {}
    c2d_u440_progress = _read_json(C2D_U440_PROGRESS) if C2D_U440_PROGRESS.is_file() else {}
    c2d_u440_gate = _read_json(C2D_U440_ORACLE_GATE) if C2D_U440_ORACLE_GATE.is_file() else {}
    c2d_visual_guard_repair = (
        _read_json(C2D_VISUAL_GUARD_REPAIR_SMOKE)
        if C2D_VISUAL_GUARD_REPAIR_SMOKE.is_file()
        else {}
    )
    c2d_visual_guard_repair_pass = bool(
        c2d_visual_guard_repair.get("schema")
        == "md_qd_swarm_t32_c2d_visual_guard_repair_contract_smoke_v1"
        and c2d_visual_guard_repair.get("gate_status")
        == "pass_c2d_visual_guard_repair_contract_smoke"
        and all(value is True for value in dict(c2d_visual_guard_repair.get("checks") or {}).values())
        and c2d_visual_guard_repair.get("live_execution_performed") is False
        and c2d_visual_guard_repair.get("c2_oracle_permission") is False
        and c2d_visual_guard_repair.get("training_permission") is False
    )
    c2d_preregistered = bool(
        c2d_preregistration.get("schema")
        == "md_qd_swarm_t32_c2d_racing_oracle_preregistration_v2"
        and c2d_preregistration.get("permissions", {}).get("c3_training") is False
    )
    c2d_pass = bool(
        c2d_u440.get("gate_status") == "pass_c2d_forced_oracle_headroom"
        and c2d_u440.get("c3_training_permission") is True
        and c2d_u440_gate.get("schema") == "md_qd_swarm_t32_c2d_u440_oracle_gate_v1"
        and c2d_u440_gate.get("gate_status") == "pass_c2d_forced_oracle_headroom"
        and c2d_u440_gate.get("c3_study_registration_permission") is True
        and c2d_u440_gate.get("c3_training_permission") is False
        and not list(c2d_u440_gate.get("validation_errors") or [])
    )
    c3_development_authorization, c3_development_authorization_errors = (
        _read_c3_development_authorization()
    )
    c3_development_authorized = bool(c3_development_authorization) and not (
        c3_development_authorization_errors
    )
    c3_development_manifest_smoke = (
        _read_json(C3_DEVELOPMENT_MANIFEST_SMOKE)
        if C3_DEVELOPMENT_MANIFEST_SMOKE.is_file()
        else {}
    )
    c3_development_manifest_ready = bool(
        C3_DEVELOPMENT_JOB_MANIFEST.is_file()
        and c3_development_manifest_smoke.get("schema")
        == "md_qd_swarm_t32_c3_development_manifest_contract_smoke_v1"
        and c3_development_manifest_smoke.get("gate_status")
        == "pass_c3_development_manifest_contract_smoke"
        and c3_development_manifest_smoke.get("passed") is True
        and str(dict(c3_development_manifest_smoke.get("manifest") or {}).get("sha256") or "")
        == _sha256(C3_DEVELOPMENT_JOB_MANIFEST)
        and bool(dict(c3_development_manifest_smoke.get("manifest") or {}).get("payload_sha256"))
    )
    c3_collection_executor_smoke = (
        _read_json(C3_COLLECTION_EXECUTOR_SMOKE)
        if C3_COLLECTION_EXECUTOR_SMOKE.is_file()
        else {}
    )
    c3_executor_source_hashes = dict(c3_collection_executor_smoke.get("source_hashes") or {})
    c3_collection_executor_ready = bool(
        c3_collection_executor_smoke.get("schema")
        == "md_qd_swarm_t32_c3_collection_executor_contract_smoke_v1"
        and c3_collection_executor_smoke.get("gate_status")
        == "pass_c3_collection_executor_contract_smoke"
        and c3_collection_executor_smoke.get("passed") is True
        and c3_collection_executor_smoke.get("isaac_started") is False
        and c3_collection_executor_smoke.get("long_rollout_started") is False
        and len(dict(c3_collection_executor_smoke.get("positive_checks") or {})) == 7
        and all(
            value is True
            for value in dict(c3_collection_executor_smoke.get("positive_checks") or {}).values()
        )
        and len(dict(c3_collection_executor_smoke.get("negative_checks") or {})) == 12
        and "e8g_gate_execution_failure_not_coverage"
        in dict(c3_collection_executor_smoke.get("negative_checks") or {})
        and all(
            isinstance(value, str) and bool(value)
            for value in dict(c3_collection_executor_smoke.get("negative_checks") or {}).values()
        )
        and c3_executor_source_hashes.get("dispatch_builder")
        == _sha256(C3_COLLECTION_DISPATCH_BUILDER)
        and c3_executor_source_hashes.get("candidate_discovery_runner")
        == _sha256(C3_CANDIDATE_DISCOVERY_RUNNER)
        and c3_executor_source_hashes.get("forced_return_runner")
        == _sha256(C3_FORCED_RETURN_RUNNER)
        and c3_executor_source_hashes.get("research_manifest")
        == _sha256(C3_DEVELOPMENT_JOB_MANIFEST)
        and c3_executor_source_hashes.get("machine_contract")
        == _sha256(Path(DEFAULT_CONTRACT_PATH))
        and c3_executor_source_hashes.get("experiment_registry")
        == _sha256(PLAN_DIR / "EXPERIMENT_REGISTRY.yaml")
    )
    rivermark_layout_summary = (
        _read_json(RIVERMARK_LAYOUT_FAMILY_SUMMARY)
        if RIVERMARK_LAYOUT_FAMILY_SUMMARY.is_file()
        else {}
    )
    rivermark_layout_gate = (
        _read_json(RIVERMARK_LAYOUT_FAMILY_GATE)
        if RIVERMARK_LAYOUT_FAMILY_GATE.is_file()
        else {}
    )
    rivermark_layout_static_pass = bool(
        rivermark_layout_gate.get("static_contract_passed") is True
        and rivermark_layout_gate.get("gate_status")
        == "pass_static_layout_family_contract_live_validation_pending"
        and rivermark_layout_summary.get("live_ready") is False
    )
    rivermark_l0_stage_audit = (
        _read_json(RIVERMARK_L0_STAGE_AUDIT)
        if RIVERMARK_L0_STAGE_AUDIT.is_file()
        else {}
    )
    rivermark_l0_stage_bounds_pass = bool(
        rivermark_l0_stage_audit.get("gate_status")
        == "pass_final_stage_collision_bounds_live_guard_pending"
        and rivermark_l0_stage_audit.get("final_stage_bounds_extracted") is True
        and not list(rivermark_l0_stage_audit.get("errors") or [])
    )
    rivermark_layout_live_validation = (
        _read_json(RIVERMARK_LAYOUT_FAMILY_LIVE_VALIDATION)
        if RIVERMARK_LAYOUT_FAMILY_LIVE_VALIDATION.is_file()
        else {}
    )
    rivermark_layout_visual_family_pass = bool(
        rivermark_layout_live_validation.get("gate_status")
        == "pass_geometry_multiview_human_review_live_target_guards_pending"
        and rivermark_layout_live_validation.get("machine_geometry_and_multiview_passed") is True
        and rivermark_layout_live_validation.get("human_multiview_review_passed") is True
        and int(rivermark_layout_live_validation.get("layout_count", 0)) == 10
        and int(rivermark_layout_live_validation.get("captured_screenshot_count", 0)) == 80
        and rivermark_layout_live_validation.get("live_contact_trajectory_guard_passed") is False
        and rivermark_layout_live_validation.get("target_legality_visibility_leakage_passed") is False
        and not list(rivermark_layout_live_validation.get("errors") or [])
    )
    rivermark_screenshot_package = (
        _read_json(RIVERMARK_SCREENSHOT_PACKAGE_INDEX)
        if RIVERMARK_SCREENSHOT_PACKAGE_INDEX.is_file()
        else {}
    )
    rivermark_screenshot_package_pass = bool(
        rivermark_screenshot_package.get("schema")
        == "md_qd_swarm_t32_rivermark_layout_visual_evidence_v1"
        and rivermark_screenshot_package.get("gate_status")
        == "pass_packaged_hash_verified_static_multiview_evidence"
        and rivermark_screenshot_package.get("hash_verified") is True
        and int(rivermark_screenshot_package.get("expected_screenshot_count", 0)) == 80
        and int(rivermark_screenshot_package.get("packaged_screenshot_count", 0)) == 80
        and len(list(rivermark_screenshot_package.get("screenshots") or [])) == 80
    )
    rivermark_layout_split_contract = (
        _read_json(RIVERMARK_LAYOUT_SPLIT_CONTRACT)
        if RIVERMARK_LAYOUT_SPLIT_CONTRACT.is_file()
        else {}
    )
    rivermark_layout_split_pass = bool(
        rivermark_layout_split_contract.get("gate_status") == "pass_layout_split_budget_contract"
        and str(rivermark_layout_split_contract.get("layout_version"))
        == "t32_rivermark_layout_family_v3_20260712"
        and not list(rivermark_layout_split_contract.get("errors") or [])
    )
    rivermark_target_pair_smoke = (
        _read_json(RIVERMARK_TARGET_PAIR_SMOKE)
        if RIVERMARK_TARGET_PAIR_SMOKE.is_file()
        else {}
    )
    rivermark_target_pair_smoke_pass = bool(
        rivermark_target_pair_smoke.get("gate_status")
        == "pass_layout_local_g0_g1_target_pair_construction"
        and len(list(rivermark_target_pair_smoke.get("layouts") or [])) == 6
        and not list(rivermark_target_pair_smoke.get("errors") or [])
    )
    rivermark_phase1_summary, rivermark_phase1_errors = (
        _read_rivermark_phase1_physical_video_summary()
    )
    rivermark_phase1_pass = bool(rivermark_phase1_summary) and not rivermark_phase1_errors
    rivermark_phase1_extension_summary, rivermark_phase1_extension_errors = (
        _read_rivermark_phase1_physical_video_summary(
            RIVERMARK_PHASE1_EXTENSION_SUMMARY,
            RIVERMARK_PHASE1_EXTENSION_CELLS,
            "L1/L2/L5",
        )
    )
    rivermark_phase1_extension_pass = (
        bool(rivermark_phase1_extension_summary) and not rivermark_phase1_extension_errors
    )
    rivermark_all_development_layouts_pass = (
        rivermark_phase1_pass and rivermark_phase1_extension_pass
    )
    rivermark_phase1_certified_layouts = sorted(
        {
            layout_id
            for layout_id, _ in (
                RIVERMARK_PHASE1_CERTIFIED_CELLS
                | (RIVERMARK_PHASE1_EXTENSION_CELLS if rivermark_phase1_extension_pass else set())
            )
        }
    )
    rivermark_unguarded_train_layouts = sorted(
        RIVERMARK_TRAIN_LAYOUTS - set(rivermark_phase1_certified_layouts)
    )
    contact_calibration_path = CONTACT_PROVENANCE_CALIBRATION_SUITE
    contact_calibration = (
        _read_json(contact_calibration_path) if contact_calibration_path.is_file() else {}
    )
    contact_calibration_errors = _validate_contact_provenance_calibration(
        contact_calibration
    )
    # C2 outcome evidence is intentionally outside the preregistration DAG.
    # The sole current authority must still distinguish frozen C2a F9
    # diagnostics from current-contract C2b useful-slate gates.
    c2a_annotation, c2a_errors = _read_c2a_f9_diagnostic()
    c2b_gates, c2b_discovery_diagnostics = _discover_current_c2b_gates(
        current_contract_hash
    )
    c2b_execution_progress, c2b_execution_discovery_diagnostics = (
        _discover_current_c2b_execution_progress(current_contract_hash)
    )
    fresh_static_binding_path, fresh_static_binding_gate, fresh_static_binding_diagnostics = (
        _discover_current_fresh_static_binding_gate()
    )
    c2b_micro_path, c2b_micro = c2b_gates.get("micro", (None, {}))
    c2b_confirmatory_path, c2b_confirmatory = c2b_gates.get("confirmatory", (None, {}))
    c2b_micro_execution = dict(c2b_execution_progress.get("micro") or {})
    c2b_confirmatory_execution = dict(c2b_execution_progress.get("confirmatory") or {})
    if (
        c2b_micro_path is not None
        and c2b_micro_execution.get("job_manifest_schema")
        in {
            "md_qd_swarm_t32_c2b_v2_slate_job_manifest_v1",
            "md_qd_swarm_t32_c2b_v3_slate_job_manifest_v1",
            "md_qd_swarm_t32_c2b_v4_timeout_slate_job_manifest_v1",
        }
    ):
        historical_manifest_path = _resolve(str(c2b_micro.get("job_manifest") or ""))
        historical_manifest = (
            _read_json(historical_manifest_path) if historical_manifest_path.is_file() else {}
        )
        active_schema = str(c2b_micro_execution.get("job_manifest_schema") or "")
        if str(historical_manifest.get("schema") or "") != active_schema:
            c2b_discovery_diagnostics.append(
                f"retained superseded C2b micro gate at {c2b_micro_path}; active {active_schema} execution is current"
            )
            c2b_micro_path, c2b_micro = None, {}
    c2b_confirmatory_preregistration_ready, c2b_confirmatory_preregistration_errors = (
        _validate_c2b_confirmatory_preregistration(contract, c2b_micro_execution)
    )
    c2b_micro_pass = (
        str(c2b_micro.get("gate_status")) == "pass_c2b_slate_oracle"
        and str(c2b_micro.get("mode")) == "micro"
        and str(c2b_micro.get("unlocks")) == "C2B_12_seed_confirmatory_oracle_only"
        and not bool(c2b_micro.get("retrain_permission"))
    )
    c2b_micro_futility_fail = (
        str(c2b_micro.get("gate_status"))
        == "fail_c2b_micro_futility_mathematically_unreachable"
        and c2b_micro.get("early_stop") is True
        and c2b_micro.get("scientific_failure_not_execution_failure") is True
        and not bool(c2b_micro.get("retrain_permission"))
        and c2b_micro.get("unlocks") is None
    )
    c2b_micro_pass_scale_authorized = (
        c2b_micro_pass and c2b_confirmatory_preregistration_ready
    )
    c2b_confirmatory_gate_pass = (
        str(c2b_confirmatory.get("schema")) == "md_qd_swarm_t32_c2b_confirmatory_oracle_gate_v1"
        and str(c2b_confirmatory.get("gate_status")) == "pass_c2b_confirmatory_oracle"
        and str(c2b_confirmatory.get("mode")) == "confirmatory"
        and str(c2b_confirmatory.get("unlocks")) == "C3_RETURN_SUPERVISED_DATA_CONTRACT_STUDY_ONLY"
        and bool(c2b_confirmatory.get("c3_data_contract_study_permission"))
        and not bool(c2b_confirmatory.get("retrain_permission"))
    )
    c2b_confirmatory_pass = (
        c2b_confirmatory_gate_pass and c2b_confirmatory_preregistration_ready
    )
    descriptor_static_binding_complete = fresh_static_binding_path is not None
    descriptor_static_binding_status = (
        "descriptor_static_binding_complete_smoke_manifest_allowed"
        if descriptor_static_binding_complete
        else "descriptor_static_binding_missing_or_invalid"
    )
    descriptor_activation_manifest_path = (
        DESCRIPTOR_ACTIVATION_CURRENT_ROOT / "descriptor_causality_smoke_job_manifest.json"
    )
    descriptor_activation_preflight_path = (
        DESCRIPTOR_ACTIVATION_CURRENT_ROOT / "descriptor_activation_smoke_preflight.json"
    )
    descriptor_activation_plan_path = (
        DESCRIPTOR_ACTIVATION_CURRENT_ROOT / "descriptor_causality_smoke_execution_plan.json"
    )
    descriptor_activation_summary_path = (
        DESCRIPTOR_ACTIVATION_CURRENT_ROOT / "descriptor_causality_smoke_execution_summary.json"
    )
    descriptor_activation_gate_path = (
        DESCRIPTOR_ACTIVATION_CURRENT_ROOT / "descriptor_causality_smoke_gate.json"
    )
    descriptor_activation_manifest = (
        _read_json(descriptor_activation_manifest_path)
        if descriptor_activation_manifest_path.is_file()
        else {}
    )
    descriptor_activation_preflight = (
        _read_json(descriptor_activation_preflight_path)
        if descriptor_activation_preflight_path.is_file()
        else {}
    )
    descriptor_activation_plan = (
        _read_json(descriptor_activation_plan_path)
        if descriptor_activation_plan_path.is_file()
        else {}
    )
    descriptor_activation_summary = (
        _read_json(descriptor_activation_summary_path)
        if descriptor_activation_summary_path.is_file()
        else {}
    )
    descriptor_activation_gate = (
        _read_json(descriptor_activation_gate_path)
        if descriptor_activation_gate_path.is_file()
        else {}
    )
    descriptor_pathway_separation = (
        _read_json(DESCRIPTOR_PATHWAY_SEPARATION_AUDIT)
        if DESCRIPTOR_PATHWAY_SEPARATION_AUDIT.is_file()
        else {}
    )
    descriptor_fixed_slate_sensitivity = (
        _read_json(DESCRIPTOR_FIXED_SLATE_ACTOR_SENSITIVITY)
        if DESCRIPTOR_FIXED_SLATE_ACTOR_SENSITIVITY.is_file()
        else {}
    )
    c1b_fixed_slate_dataset = (
        _read_json(C1B_FIXED_SLATE_DATASET_REPORT)
        if C1B_FIXED_SLATE_DATASET_REPORT.is_file()
        else {}
    )
    c1b_fixed_slate_training = (
        _read_json(C1B_FIXED_SLATE_TRAINING_REPORT)
        if C1B_FIXED_SLATE_TRAINING_REPORT.is_file()
        else {}
    )
    c1b_fixed_slate_sensitivity = (
        _read_json(C1B_FIXED_SLATE_SENSITIVITY_GATE)
        if C1B_FIXED_SLATE_SENSITIVITY_GATE.is_file()
        else {}
    )
    c1b_live_fixed_slate_manifest = (
        _read_json(C1B_LIVE_FIXED_SLATE_MANIFEST)
        if C1B_LIVE_FIXED_SLATE_MANIFEST.is_file()
        else {}
    )
    c1b_live_fixed_slate_summary = (
        _read_json(C1B_LIVE_FIXED_SLATE_SUMMARY)
        if C1B_LIVE_FIXED_SLATE_SUMMARY.is_file()
        else {}
    )
    c1b_live_fixed_slate_gate = (
        _read_json(C1B_LIVE_FIXED_SLATE_GATE)
        if C1B_LIVE_FIXED_SLATE_GATE.is_file()
        else {}
    )
    c1b_live_fixed_slate_status = (
        "live_smoke_complete"
        if str(c1b_live_fixed_slate_gate.get("gate_status") or "").startswith("pass_")
        else "live_smoke_complete_failed"
        if c1b_live_fixed_slate_gate
        else "live_smoke_execution_complete_audit_pending"
        if c1b_live_fixed_slate_summary
        else "live_smoke_registered_execution_pending"
        if c1b_live_fixed_slate_manifest
        else "not_registered"
    )
    descriptor_activation_pilot = (
        _read_json(DESCRIPTOR_ACTIVATION_PILOT_RESULT)
        if DESCRIPTOR_ACTIVATION_PILOT_RESULT.is_file()
        else {}
    )
    descriptor_activation_manifest_hash = (
        _sha256(descriptor_activation_manifest_path)
        if descriptor_activation_manifest_path.is_file()
        else ""
    )
    descriptor_activation_completed_rows = len(
        list(DESCRIPTOR_ACTIVATION_CURRENT_ROOT.glob("jobs/*/descriptor_activation_row_result.json"))
    )
    descriptor_activation_failed_rows = 0
    for descriptor_row_path in DESCRIPTOR_ACTIVATION_CURRENT_ROOT.glob(
        "jobs/*/descriptor_activation_row_result.json"
    ):
        descriptor_row = _read_json(descriptor_row_path)
        if (
            str(descriptor_row.get("job_manifest_sha256") or "")
            != descriptor_activation_manifest_hash
            or descriptor_row.get("passed") is not True
        ):
            descriptor_activation_failed_rows += 1
    descriptor_activation_binding_ok = bool(
        descriptor_activation_manifest
        and descriptor_activation_preflight.get("passed") is True
        and str(descriptor_activation_preflight.get("job_manifest_sha256") or "")
        == descriptor_activation_manifest_hash
        and str(descriptor_activation_plan.get("job_manifest_sha256") or "")
        == descriptor_activation_manifest_hash
    )
    if descriptor_activation_gate.get("passed") is True:
        descriptor_activation_status = "activation_smoke_complete"
    elif int(descriptor_activation_summary.get("completed_job_count") or 0) >= 32:
        descriptor_activation_status = "activation_smoke_complete_failed_or_inconclusive"
    elif descriptor_activation_plan.get("execution_started") is True:
        descriptor_activation_status = "activation_smoke_running"
    elif descriptor_activation_binding_ok:
        descriptor_activation_status = "activation_smoke_ready"
    else:
        descriptor_activation_status = "activation_smoke_missing_or_invalid"

    if not (
        bool(behavior_audit.get("passed"))
        and int(behavior_audit.get("error_count", -1)) == 0
        and str(behavior_audit.get("machine_contract_sha256")).lower()
        == current_contract_hash
        and str(behavior_audit.get("behavior_pressure_contract_sha256")).lower()
        == behavior_hash
    ):
        prerequisite_errors.append("BEHAVIOR_PRESSURE_CONTRACT_AUDIT is stale or failed")
    if not (
        bool(f2_audit.get("passed"))
        and int(f2_audit.get("error_count", -1)) == 0
        and bool(f2_audit.get("diagnostic_source_ready"))
        and not bool(f2_audit.get("validated_opening_contribution_ready"))
    ):
        prerequisite_errors.append("F2_OPENING_DIAGNOSTIC_SOURCE_AUDIT is missing or failed")
    if not (
        bool(runtime_pressure.get("passed"))
        and int(runtime_pressure.get("error_count", -1)) == 0
        and bool(runtime_pressure.get("synthetic_smoke_passed"))
        and str(runtime_pressure.get("machine_contract_sha256")).lower()
        == current_contract_hash
        and str(runtime_pressure.get("behavior_pressure_contract_sha256")).lower()
        == behavior_hash
    ):
        prerequisite_errors.append("RUNTIME_BEHAVIOR_PRESSURE_READINESS is stale or failed")
    if not (
        isinstance(realism_audit.get("consistency_errors"), list)
        and not realism_audit.get("consistency_errors")
        and str(realism_audit.get("machine_contract_sha256")).lower()
        == current_contract_hash
        and bool(realism_audit.get("source_adapter_ready"))
        and not bool(realism_audit.get("validated_realism_claim_ready"))
        and bool(realism_audit.get("missing_promotion_evidence"))
        and str(realism_audit.get("overall_status"))
        == "operationally_motivated_not_empirically_calibrated"
    ):
        prerequisite_errors.append(
            "REALISM_CALIBRATION_AUDIT is stale, failed, or overclaims promotion readiness"
        )
    if not (
        str(external_readiness.get("schema"))
        == "md_qd_swarm_t32_external_baseline_readiness_v3"
        and
        isinstance(external_readiness.get("consistency_errors"), list)
        and not external_readiness.get("consistency_errors")
        and str(external_readiness.get("machine_contract_sha256")).lower()
        == current_contract_hash
        and int(external_readiness.get("interface_smoke_ready_method_count", -1)) == 2
        and int(external_readiness.get("executable_model_smoke_ready_method_count", -1)) == 0
        and int(external_readiness.get("adapter_implementation_present_method_count", -1)) == 0
        and int(external_readiness.get("external_t32_bridge_ready_method_count", -1)) == 0
        and int(external_readiness.get("executable_t32_adapter_smoke_ready_method_count", -1)) == 0
        and int(external_readiness.get("formal_ready_method_count", -1)) == 0
        and int(external_readiness.get("model_cpu_preflight_ready_method_count", -1)) == 1
        and int(external_readiness.get("native_reproduction_ready_method_count", -1)) == 0
        and int(external_readiness.get("neutral_control_interface_smoke_ready_method_count", -1)) in {0, 1}
    ):
        prerequisite_errors.append(
            "EXTERNAL_BASELINE_READINESS is stale, failed, or overclaims executable/formal readiness"
        )
    if contact_calibration_errors:
        prerequisite_errors.extend(
            f"CONTACT_PROVENANCE_CALIBRATION: {error}"
            for error in contact_calibration_errors
        )

    artifact_contract_hash = str(
        summary.get("artifact_contract_sha256")
        or summary.get("machine_contract_sha256")
        or ""
    ).lower()
    interpretation_contract_hash = str(
        summary.get("interpretation_contract_sha256") or ""
    ).lower()
    interpretation_contract_version = str(
        summary.get("interpretation_contract_version") or ""
    )
    if not _is_sha256(artifact_contract_hash):
        prerequisite_errors.append(
            "Latest static summary has no valid artifact-generation contract hash; "
            "run annotate_t32_static_summary_interpretation.py"
        )
    if interpretation_contract_hash != current_contract_hash:
        prerequisite_errors.append(
            "Latest static summary interpretation contract is stale; "
            "run annotate_t32_static_summary_interpretation.py"
        )
    expected_differs = artifact_contract_hash != current_contract_hash
    if bool(summary.get("artifact_contract_differs_from_current")) != expected_differs:
        prerequisite_errors.append(
            "Latest static summary has an inconsistent artifact/current contract-difference flag."
        )
    if prerequisite_errors:
        raise ValueError(
            "CURRENT_STATUS prerequisites are not closed:\n- "
            + "\n- ".join(prerequisite_errors)
            + "\nRefresh source audits, then run update_t32_experiment_registry.py, "
            "annotate_t32_static_summary_interpretation.py, and this updater in dependency order."
        )

    profile_reports = [item for item in summary.get("profile_reports") or [] if isinstance(item, dict)]
    legal_candidates = [
        str(item.get("alias"))
        for item in profile_reports
        if item.get("profile_role") == "candidate" and bool(item.get("static_sanity_gate_pass"))
    ]
    candidate_signatures = {
        str(item.get("target_set_signature_sha256"))
        for item in profile_reports
        if item.get("profile_role") == "candidate" and item.get("target_set_signature_sha256")
    }
    control_report = next(
        (item for item in profile_reports if item.get("profile_role") == "frozen_control"),
        None,
    )
    run_rows = [item for item in run_results.get("results") or [] if isinstance(item, dict)]
    anti_row = next((item for item in run_rows if item.get("name") == "anti_greedy_control"), None)
    anti_status = "not_in_default_holdout_candidate_set"
    if anti_row is not None and int(anti_row.get("returncode", 1)) != 0:
        anti_status = f"execution_failure_returncode_{int(anti_row.get('returncode', 1))}_not_algorithm_result"

    evidence_scope = str(summary.get("evidence_scope") or "historical_unknown")
    control_status = (
        "present_and_legal"
        if control_report is not None and bool(control_report.get("static_sanity_gate_pass"))
        else "not_run_on_fresh_holdout"
    )
    gate_status = str(summary.get("gate_status") or "missing")
    scientific_status = (
        "holdout_static_eligibility_complete"
        if gate_status == "pass_static_profile_eligibility"
        else "calibration_diagnostic_only_no_collection_unlock"
    )
    best_selected = bool(summary.get("scientific_best_profile_selected", False))
    # v2 calibration used control_relative_gate.  The active v3 GxT
    # holdout intentionally uses scenario_factorial_gate instead; falling
    # back here keeps authority status aligned with the schema actually
    # pointed to by the machine contract.
    scenario_gate = summary.get("scenario_factorial_gate") or {}
    eligible_aliases = list(
        ((summary.get("control_relative_gate") or {}).get("eligible_candidate_aliases")
        or scenario_gate.get("actoroff_eligible_aliases")
        or []
    ))
    holdout_complete = scientific_status == "holdout_static_eligibility_complete"
    runtime_readiness_current = bool(
        runtime_pressure
        and runtime_pressure.get("passed")
        and int(runtime_pressure.get("error_count", -1)) == 0
        and runtime_pressure.get("synthetic_smoke_passed")
        and str(runtime_pressure.get("machine_contract_sha256")).lower()
        == current_contract_hash
        and str(runtime_pressure.get("behavior_pressure_contract_sha256")).lower()
        == behavior_hash
    )
    actoroff_probe_candidates: list[str] = []
    for identifier in eligible_aliases:
        identifier_text = str(identifier)
        matched_row = next(
            (
                row
                for name, row in registered_hypotheses.items()
                if isinstance(row, dict)
                and identifier_text in {str(name), str(row.get("profile_id") or "")}
            ),
            None,
        )
        if not isinstance(matched_row, dict) or not bool(
            matched_row.get("actoroff_micro_probe_allowed")
        ):
            continue
        runtime_axes = [str(axis) for axis in matched_row.get("runtime_intervention_axes") or []]
        if runtime_axes and not (
            runtime_readiness_current
            and all(
                bool((runtime_pressure.get("source_readiness") or {}).get(axis, {}).get("source_ready"))
                for axis in runtime_axes
            )
        ):
            continue
        actoroff_probe_candidates.append(identifier_text)
    actoroff_probe_preconditions_met = bool(
        holdout_complete and actoroff_probe_candidates
    )
    c2a_ready = bool(c2a_annotation) and not c2a_errors
    c2a_execution_status = str(c2a_annotation.get("execution_status") or "missing")
    c2a_status = (
        "diagnostic_complete_no_unlock"
        if c2a_ready
        else "diagnostic_annotation_invalid"
        if c2a_annotation
        else "diagnostic_annotation_pending"
    )
    if c2b_confirmatory_pass:
        forced_candidate_oracle_status = "c2b_confirmatory_pass_c3_evidence_manifest_required"
    elif c2b_micro_pass_scale_authorized:
        forced_candidate_oracle_status = "c2b_micro_pass_scale_to_registered_confirmatory_only"
    elif c2b_micro_pass:
        forced_candidate_oracle_status = "c2b_micro_pass_confirmatory_preregistration_required"
    elif c2b_micro_futility_fail:
        forced_candidate_oracle_status = "c2b_micro_failed_futility_no_retrain"
    elif c2b_micro_path is not None:
        # A dedicated immutable gate is controlling scientific authority.  The
        # action-row scanner remains provenance only and must never render this
        # terminal failure as ``audit_pending``.
        forced_candidate_oracle_status = "c2b_micro_failed_no_retrain"
    elif c2b_micro_execution.get("execution_state") == "registered_pending_execution":
        forced_candidate_oracle_status = "c2b_micro_registered_execution_pending"
    elif c2b_micro_execution.get("execution_state") == "execution_started_gate_pending":
        forced_candidate_oracle_status = "c2b_micro_execution_started_gate_pending"
    elif c2b_micro_execution.get("execution_state") == "execution_complete_audit_pending":
        forced_candidate_oracle_status = "c2b_micro_execution_complete_audit_pending"
    elif c2b_micro_execution.get("execution_state") == "execution_artifact_write_or_read_pending":
        forced_candidate_oracle_status = "c2b_micro_execution_artifact_write_or_read_pending"
    elif c2b_micro_execution.get("execution_state") == "execution_artifact_integrity_invalid":
        forced_candidate_oracle_status = "c2b_micro_execution_artifact_integrity_invalid"
    elif c2a_ready:
        forced_candidate_oracle_status = "c2a_diagnostic_complete_c2b_required"
    elif c2a_annotation:
        forced_candidate_oracle_status = "c2a_annotation_invalid_c2b_required"
    else:
        forced_candidate_oracle_status = "c2a_annotation_pending_c2b_required"
    if c2b_confirmatory_path is not None:
        c2b_confirmatory_status = (
            "pass_c3_data_manifest_required"
            if c2b_confirmatory_pass
            else "confirmatory_gate_pass_preregistration_invalid"
            if c2b_confirmatory_gate_pass
            else "confirmatory_failed_no_retrain"
        )
    else:
        c2b_confirmatory_status = str(
            c2b_confirmatory_execution.get("execution_state") or "not_run"
        )
    if c2b_micro_path is not None:
        c2b_micro_status = (
            "pass_scale_to_registered_confirmatory_only"
            if c2b_micro_pass_scale_authorized
            else "micro_pass_confirmatory_preregistration_required"
            if c2b_micro_pass
            else "micro_failed_futility_no_retrain"
            if c2b_micro_futility_fail
            else "micro_failed_no_retrain"
        )
    else:
        c2b_micro_status = str(c2b_micro_execution.get("execution_state") or "not_run")
    c2b_micro_source = (
        _source(c2b_micro_path)
        if c2b_micro_path is not None
        else _pending_source(
            "paper_notes/**/{c2b_slate_oracle_gate.json|c2b_micro_gate.json} [mode=micro,current-contract]",
            "No unique current-contract C2b micro gate is registered; C2a cannot substitute for it.",
        )
    )
    c2b_confirmatory_source = (
        _source(c2b_confirmatory_path)
        if c2b_confirmatory_path is not None
        else _pending_source(
            "paper_notes/**/{c2b_slate_oracle_gate.json|c2b_confirmatory_gate.json} [mode=confirmatory,current-contract]",
            "No unique current-contract 12-seed C2b confirmatory gate is registered.",
        )
    )
    c2a_source = (
        _source(C2A_F9_DIAGNOSTIC_GATE)
        if C2A_F9_DIAGNOSTIC_GATE.is_file()
        else _pending_source(
            _rel(C2A_F9_DIAGNOSTIC_GATE),
            "Historical C2a must be separately annotated before its execution status may inform CURRENT_STATUS.",
        )
    )
    fresh_static_binding_source = (
        _source(fresh_static_binding_path)
        if fresh_static_binding_path is not None
        else _pending_source(
            "paper_notes/**/fresh_static_binding_gate_v2.json [unique,source-bound]",
            "No unique passing fresh train-innerdev G0/G1 static-binding v2 gate is available.",
        )
    )
    contact_calibration_source = _source(contact_calibration_path)
    base_tag = str(summary.get("base_tag") or "missing")
    if c2b_micro_path is not None:
        c2b_micro_sentence = (
            "C2b micro passed only its screening gate and may scale solely to the already "
            "registered confirmatory study"
            if c2b_micro_pass_scale_authorized
            else "C2b micro passed its screen but the confirmatory preregistration is invalid"
            if c2b_micro_pass
            else "C2b-v4 micro stopped after 12/32 complete action rows because G0T1 could no longer reach the preregistered 3/4 positive-seed requirement; this is a scientific proxy-slate failure, not an execution failure"
            if c2b_micro_futility_fail
            else f"C2b micro gate={str(c2b_micro.get('gate_status') or 'missing')} and does not permit "
            "confirmatory scaling, C3, or C4"
        )
    elif c2b_micro_execution.get("execution_state") in {
        "registered_pending_execution",
        "execution_started_gate_pending",
        "execution_complete_audit_pending",
        "execution_artifact_write_or_read_pending",
    }:
        c2b_micro_sentence = (
            "C2b micro execution is registered and remains gate-pending "
            f"({int(c2b_micro_execution.get('observed_action_rows', 0))}/"
            f"{int(c2b_micro_execution.get('expected_action_rows', 0))} action rows observed)"
        )
    else:
        c2b_micro_sentence = "C2b micro has not produced a current-contract gate"
    descriptor_static_binding_sentence = (
        "Fresh descriptor static binding passed for the reserved train-innerdev block; it permits only "
        "construction of the bounded G1T0 descriptor-causality smoke JobManifest"
        if descriptor_static_binding_complete
        else "No source-bound fresh descriptor static-binding gate is available, so descriptor smoke construction is blocked"
    )
    contact_calibration_sentence = (
        "Contact provenance calibration passed its three diagnostic controls without changing C2b; "
        "the exact frozen failing-seed body/counterpart remains unresolved and requires a separately "
        "versioned instrumented diagnostic replay with no oracle or retraining unlock"
    )
    c3_development_sentence = (
        "The explicit operator authorization passes C2 for bounded train256/inner-dev C3 development only; "
        "it does not establish a formal C2 oracle claim or permit validation64, blind128, C4, or main-table promotion"
        if c3_development_authorized
        else "No valid operator C3 development authorization is registered; C3 remains controlled only by formal C2 evidence"
    )
    phase1_sentence = (
        "Phase-0 passed durable physical/replay guards for L0-L5 x G0/G1 (twelve cells); "
        "the scene-feasibility prerequisite for bounded train-side C3 collection is closed"
        if rivermark_all_development_layouts_pass
        else "Phase-0 passed durable physical/replay guards for L0/L3/L4 x G0/G1, but the L1/L2/L5 extension is incomplete"
        if rivermark_phase1_pass
        else "Phase-0 physical/replay authority is missing or invalid; C3 collection remains blocked"
    )

    if evidence_scope == "profile_calibration_debug_only":
        one_sentence_status = (
            f"`{base_tag}` establishes only that {len(legal_candidates)} legacy-v3 candidates "
            "can generate legal, separable static distributions on calibration seeds; it has no "
            "fresh-holdout frozen-v2b control, selects no scientific best profile, and unlocks no collection, oracle, or retraining."
        )
    elif holdout_complete:
        eligible_text = ", ".join(str(value) for value in eligible_aliases) or "none"
        one_sentence_status = (
            f"`{base_tag}` completed fresh-holdout frozen-control-relative static eligibility; "
            f"eligible candidates=`{eligible_text}`. Static evidence still selects no best profile "
             "and directly establishes neither runtime headroom, RL benefit, nor QD closure. "
             f"C2a={c2a_status}; {c2b_micro_sentence}. {contact_calibration_sentence}. "
             f"{descriptor_static_binding_sentence}. {phase1_sentence}. {c3_development_sentence}."
        )
    else:
        one_sentence_status = (
            f"Latest profile artifact `{base_tag}` did not pass fresh-holdout eligibility; "
            "no profile is promoted, collection/oracle remains locked, and retraining is not allowed."
        )

    status = {
        "schema": "md_qd_swarm_t32_current_status_v2",
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "authority_rule": (
            "CURRENT_STATUS.json plus T32_MACHINE_CONTRACT_2026-07-11.json override narrative "
            "status/defaults in Plans 01-15."
        ),
        "machine_contract_version": str(contract.get("contract_version")),
        "machine_contract_sha256": str(contract["_contract_sha256"]),
        "one_sentence_status": one_sentence_status,
        "behavior_pressure_combinations": {
            name: {
                "profile_id": str(row.get("profile_id") or "missing"),
                "hypothesis_axes": list(row.get("hypothesis_axes") or []),
                "status": str(row.get("status") or "missing"),
                "actoroff_micro_probe_allowed": bool(
                    row.get("actoroff_micro_probe_allowed", False)
                ),
            }
            for name, row in registered_hypotheses.items()
            if isinstance(row, dict)
        },
        "preregistration_status": {
            "active_study_version": str(registry_study.get("active_study_version") or "missing"),
            "codesign_round_index": int(registry_study.get("codesign_round_index", -1)),
            "codesign_round_status": str(registry_study.get("codesign_round_status") or "missing"),
            "maximum_codesign_rounds": int(registry_study.get("maximum_codesign_rounds", -1)),
            "validation64_use_count": int(registry_study.get("validation64_use_count", -1)),
            "blind128_use_count": int(registry_study.get("blind128_use_count", -1)),
            "registry_sha256": _sha256(registry_path) if registry_path.is_file() else None,
        },
        "latest_profile_artifact_interpretation": {
            "base_tag": base_tag,
            "summary_schema": str(summary.get("schema") or "missing"),
            "evidence_scope": evidence_scope,
            "gate_status": gate_status,
            "scientific_status": scientific_status,
            "legal_candidate_aliases": legal_candidates,
            "legal_v3_profile_aliases": legal_candidates,
            "v3_target_sets_distinct_on_calibration": len(candidate_signatures) >= 3,
            "frozen_control_status": control_status,
            "eligible_candidate_aliases": eligible_aliases,
            "scientific_best_profile_selected": best_selected,
            "anti_greedy_status": anti_status,
            "anti_greedy_returncode": None if anti_row is None else int(anti_row.get("returncode", 1)),
            "artifact_contract_sha256": artifact_contract_hash,
            "interpretation_contract_sha256": interpretation_contract_hash,
            "interpretation_contract_version": interpretation_contract_version,
            "artifact_contract_differs_from_current": expected_differs,
            "contract_binding_boundary": (
                "The artifact contract records historical generation/report provenance; the "
                "interpretation contract records the current rules. A historical calibration "
                "artifact may differ from the current contract only while remaining diagnostic/no-unlock."
            ),
            "interpretation_boundary": [
                "Calibration-seed separability is a generator diagnostic, not a profile-selection result.",
                "The anti-greedy return code is an execution failure, not evidence that the family is bad.",
                "Static pressure does not establish runtime retask oracle headroom, RL benefit or descriptor causality.",
            ],
        },
        "c2_oracle_authority": {
            "c2_development_authorization": {
                "status": (
                    "pass_operator_authorized_c2_development_gate"
                    if c3_development_authorized
                    else "missing_or_invalid_operator_authorization"
                ),
                "c2_development_gate_passed": c3_development_authorized,
                "authorization_scope": c3_development_authorization.get("authorization_scope"),
                "formal_c2_claim_established": False,
                "allows": c3_development_authorization.get("allows") or [],
                "forbids": c3_development_authorization.get("forbids") or [],
                "errors": c3_development_authorization_errors,
                "rule": (
                    "This explicit operator authorization permits bounded train256/inner-dev C3 development. "
                    "It does not convert any historical C2 artifact into a formal forced-oracle pass."
                ),
            },
            "c2a_f9_diagnostic": {
                "status": c2a_status,
                "execution_status": c2a_execution_status,
                "diagnostic_only": bool(c2a_annotation.get("diagnostic_only")),
                "unlocks": c2a_annotation.get("unlocks"),
                "retrain_permission": bool(c2a_annotation.get("retrain_permission")),
                "headroom_estimand_evaluable": bool(
                    c2a_annotation.get("headroom_estimand_evaluable")
                ),
                "errors": c2a_errors,
                "rule": (
                    "C2a is historical F9 diagnostic telemetry only. Its tie, positive delta, "
                    "failure, or version invalidation cannot establish or deny useful-slate headroom."
                ),
            },
            "contact_provenance_calibration": {
                "status": "pass_diagnostic_calibration_exact_counterpart_unresolved",
                "gate_status": str(contact_calibration.get("gate_status")),
                "diagnostic_only": True,
                "unlocks": "exact_failing_seed_instrumented_diagnostic_replay_only",
                "retrain_permission": False,
                "oracle_permission": False,
                "c2b_retry": False,
                "c2b_gate_changed": False,
                "hard_contact_threshold_n": float(
                    contact_calibration.get("hard_contact_threshold_n", 0.2)
                ),
                "rule": (
                    "The three-case suite rejects generic 0.20 N false-positive behavior in simple "
                    "safe controls and detects a known collision. It neither identifies the two frozen "
                    "failing-seed counterparts nor changes the failed C2b gate, and cannot unlock a retry, "
                    "confirmatory scaling, C3, C4, or oracle/training claims."
                ),
            },
            "c2b_slate_micro": {
                "status": c2b_micro_status,
                "gate_status": c2b_micro.get("gate_status") if c2b_micro else None,
                "early_stop": c2b_micro.get("early_stop") if c2b_micro else None,
                "scientific_failure_not_execution_failure": (
                    c2b_micro.get("scientific_failure_not_execution_failure")
                    if c2b_micro
                    else None
                ),
                "unlocks": c2b_micro.get("unlocks") if c2b_micro else None,
                "retrain_permission": bool(c2b_micro.get("retrain_permission")),
                "execution_progress": c2b_micro_execution or None,
                "confirmatory_preregistration_ready": c2b_confirmatory_preregistration_ready,
                "confirmatory_preregistration_errors": c2b_confirmatory_preregistration_errors,
                "rule": (
                    "A C2b micro pass can scale only to an already machine-registered, fresh, "
                    "disjoint 12-seed confirmatory C2b oracle; otherwise it remains a screening artifact."
                ),
            },
            "c2b_slate_confirmatory": {
                "status": c2b_confirmatory_status,
                "gate_status": c2b_confirmatory.get("gate_status") if c2b_confirmatory else None,
                "unlocks": c2b_confirmatory.get("unlocks") if c2b_confirmatory else None,
                "retrain_permission": bool(c2b_confirmatory.get("retrain_permission")),
                "execution_progress": c2b_confirmatory_execution or None,
                "rule": (
                    "Only a current-contract confirmatory C2b useful-slate pass can satisfy the "
                    "C2 prerequisite; C3 still requires its own registered training-evidence manifest."
                ),
            },
            "c2c_value_slate_construction": {
                "status": (
                    "failed_value_calibration_c2c_confirmation_forbidden"
                    if c2c_value_calibration_failed
                    else "pass_construction_only_live_value_evidence_pending"
                    if c2c_value_slate_construction_ready
                    else "not_ready"
                ),
                "live_execution_permission": False,
                "c3_permission": False,
                "c4_permission": False,
                "rule": (
                    "C2c completed fresh U440 development labels but its 106D LOSO value calibration failed. "
                    "Its confirmation seeds remain sealed and it cannot unlock C3/C4."
                    if c2c_value_calibration_failed
                    else "C2c ignores candidate_rank and F9 proxy roles, and accepts only calibrated "
                    "OOF train-side long-horizon value predictions. The CPU smoke does not supply "
                    "a real value model or fresh-seed U440 evidence."
                ),
            },
            "c2d_racing_forced_oracle": {
                "status": (
                    "pass_c2d_forced_oracle_headroom_c3_study_registration_allowed"
                    if c2d_pass
                    else str(c2d_u440.get("gate_status"))
                    if c2d_u440
                    else "u440_execution_in_progress"
                    if c2d_u440_progress.get("complete_seed_count") is not None
                    else "u440_manifest_ready_execution_pending"
                    if C2D_U440_MANIFEST.is_file()
                    else "u220_screen_complete_u440_manifest_pending"
                    if c2d_u220.get("gate_status") == "pass_c2d_u220_screen_execution"
                    else "actoroff_complete_u220_screen_pending"
                    if c2d_actoroff.get("gate_status") == "pass_c2b_v2_actoroff_collection"
                    else "fresh_static_complete_actoroff_pending"
                    if c2d_static.get("aggregate_gate_status") == "pass_selected_family_static_audits"
                    else "preregistered_fresh_static_pending"
                    if c2d_preregistered
                    else "not_registered"
                ),
                "gate_status": c2d_u440.get("gate_status") if c2d_u440 else None,
                "c3_permission": c2d_pass,
                "rule": (
                    "C2d uses U220 only as a bounded forced-oracle screen; it is not a learned selector or RL. "
                    "Only a fresh 3-of-4 U440 pass reproduced by the independent C2d audit may permit a separately registered C3 study."
                ),
                "visual_guard_execution_amendment": {
                    "status": (
                        "pass_versioned_contract_smoke_live_replay_pending"
                        if c2d_visual_guard_repair_pass
                        else "missing_or_invalid_contract_smoke"
                    ),
                    "runner": _rel(C2D_VISUAL_GUARD_REPAIR_RUNNER),
                    "rule": (
                        "The v3 guard commits a future restore state only after the 0.77 m effective clearance check, "
                        "while preserving the 0.75 m rendered-state gate. This is execution-only repair evidence; "
                        "it changes no current U440 result, selection, threshold, C2 gate, or C3 permission."
                    ),
                    "c2_oracle_permission": False,
                    "training_permission": False,
                },
            },
            "c2b_gate_discovery_diagnostics": c2b_discovery_diagnostics,
            "c2b_execution_discovery_diagnostics": c2b_execution_discovery_diagnostics,
        },
        "descriptor_causality_authority": {
            "fresh_static_binding": {
                "status": descriptor_static_binding_status,
                "gate_status": (
                    fresh_static_binding_gate.get("gate_status")
                    if descriptor_static_binding_complete
                    else None
                ),
                "unlocks": (
                    fresh_static_binding_gate.get("unlocks")
                    if descriptor_static_binding_complete
                    else None
                ),
                "seed_block": list(FRESH_STATIC_BINDING_SEEDS),
                "descriptor_causality_completed": False,
                "formal_qd_archive_claim_unlocked": False,
                "runtime_or_training_permission": False,
                "rule": (
                    "A source-bound fresh static binding verifies train-innerdev target ownership and "
                    "G0/G1 geometry manipulation only. It permits bounded descriptor-smoke JobManifest "
                    "construction, not rollout interpretation, formal causality, C5, runtime oracle, C3/C4, "
                    "validation64, or blind128."
                ),
                "discovery_diagnostics": fresh_static_binding_diagnostics,
            },
            "formal_control_matrix": {
                "status": str(descriptor_formal_blocker.get("status") or "missing"),
                "legacy_192_row_allocation_is_sufficient": False,
                "minimum_complete_row_count_v2": int(
                    descriptor_minimum_matrix.get("minimum_complete_row_count", 0)
                ),
                "formal_descriptor_execution_allowed": False,
                "formal_descriptor_causality_established": False,
                "artifact": _source(DESCRIPTOR_FORMAL_CONTROL_BLOCKER),
                "rule": (
                    "The 32-row activation smoke cannot reduce the formal control floor. "
                    "Formal scale remains blocked until a versioned v2 preregistration freezes "
                    "fresh seeds, true/shuffled/zero/reference arms, power and resource budgets."
                ),
            },
            "activation_smoke": {
                "status": descriptor_activation_status,
                "pilot_row_passed": descriptor_activation_pilot.get("passed") is True,
                "execution_started": descriptor_activation_plan.get("execution_started") is True,
                "execution_completed": descriptor_activation_plan.get("execution_completed") is True,
                "planned_row_count": int(descriptor_activation_plan.get("planned_job_count", 0) or 0),
                "completed_row_count": int(descriptor_activation_completed_rows),
                "failed_row_count": int(descriptor_activation_failed_rows),
                "manifest_binding_ok": descriptor_activation_binding_ok,
                "gate_status": descriptor_activation_gate.get("gate_status"),
                "fixed_slate_pathway_status": descriptor_pathway_separation.get("status"),
                "candidate_generator_descriptor_dependence_detected": bool(
                    descriptor_pathway_separation.get(
                        "candidate_generator_descriptor_dependence_detected"
                    )
                ),
                "token_contaminated_hash_response_detected": bool(
                    descriptor_pathway_separation.get(
                        "token_contaminated_hash_response_detected"
                    )
                ),
                "selector_only_causality_established": False,
                "fixed_slate_actor_sensitivity_status": descriptor_fixed_slate_sensitivity.get("status"),
                "fixed_slate_blended_sensitive_seed_block_count": int(
                    descriptor_fixed_slate_sensitivity.get(
                        "blended_sensitive_seed_block_count", 0
                    )
                ),
                "formal_descriptor_causality_established": False,
                "formal_qd_archive_claim_unlocked": False,
                "rule": (
                    "This is a learned-checkpoint end-to-end activation probe only. The current "
                    "pathway sidecar detects descriptor-dependent CandidateSet construction and "
                    "token-contaminated raw action/route hashes, so it cannot establish fixed-slate "
                    "selector causality. A passing 32-row execution grid also does not satisfy the "
                    "300-row formal true/shuffled/zero/reference control matrix."
                ),
            },
            "c1b_diverse_fixed_slate": {
                "status": c1b_live_fixed_slate_status,
                "dataset_gate_status": c1b_fixed_slate_dataset.get("gate_status"),
                "dataset_block_count": int(c1b_fixed_slate_dataset.get("block_count", 0) or 0),
                "training_gate_status": c1b_fixed_slate_training.get("gate_status"),
                "offline_sensitivity_gate_status": c1b_fixed_slate_sensitivity.get("gate_status"),
                "offline_blended_sensitive_block_count": int(
                    c1b_fixed_slate_sensitivity.get("blended_sensitive_block_count", 0) or 0
                ),
                "offline_blended_sensitive_fraction": float(
                    c1b_fixed_slate_sensitivity.get("blended_sensitive_fraction", 0.0) or 0.0
                ),
                "live_manifest_payload_sha256": c1b_live_fixed_slate_manifest.get("payload_sha256"),
                "live_expected_row_count": int(
                    dict(c1b_live_fixed_slate_manifest.get("execution") or {}).get("expected_row_count", 0)
                    or 0
                ),
                "live_execution_gate_status": c1b_live_fixed_slate_summary.get("execution_gate_status"),
                "live_gate_status": c1b_live_fixed_slate_gate.get("gate_status"),
                "formal_descriptor_causality_established": False,
                "formal_qd_archive_claim_unlocked": False,
                "c3_permission": False,
                "c4_permission": False,
                "rule": (
                    "The diverse fixed-slate C1b branch repairs the offline selector-confounding bug and may run only "
                    "an 8-row matched train-side route-construction smoke. It remains proxy warm-start evidence, not "
                    "native live Actor causality, formal descriptor causality, C3/RL, or C5 archive closure."
                ),
            },
        },
        "stage_status": {
            "profile_calibration": {
                "status": "diagnostic_complete" if evidence_scope == "profile_calibration_debug_only" else "historical",
                "reason": (
                    f"{len(legal_candidates)} candidate profiles are statically legal in the latest calibration artifact; "
                    "calibration never unlocks collection."
                ),
            },
            "profile_holdout_control": {
                "status": "complete" if holdout_complete else "not_run",
                "reason": (
                    f"Fresh-holdout eligibility artifact exists; eligible={eligible_aliases}."
                    if holdout_complete
                    else "Fresh seeds 2026070212-2026070223 plus frozen v2b control are still required."
                ),
            },
            "descriptor_static_binding": {
                "status": descriptor_static_binding_status,
                "reason": (
                    "A unique source-bound r4 gate fixes G0/G1 target ownership for fresh train-innerdev "
                    "seeds 2026079256-2026079259 and permits only the separate bounded G1T0 descriptor "
                    "smoke JobManifest. Descriptor causality, formal archive closure, runtime evidence, "
                    "and retraining remain blocked."
                    if descriptor_static_binding_complete
                    else "No unique source-bound fresh static-binding v2 gate is available; do not construct or run descriptor smoke."
                ),
            },
            "descriptor_causality_smoke": {
                "status": descriptor_activation_status if descriptor_static_binding_complete else "blocked",
                "reason": (
                    f"The source-bound 4-seed x 8-token G1T0 activation smoke is {descriptor_activation_status}; "
                    f"completed_rows={descriptor_activation_completed_rows}/32, failed_rows={descriptor_activation_failed_rows}. "
                    f"fixed_slate_pathway={descriptor_pathway_separation.get('status') or 'not_audited'}. "
                    f"fixed_slate_actor={descriptor_fixed_slate_sensitivity.get('status') or 'not_scored'}. "
                    "It remains end-to-end activation-only and cannot unlock fixed-slate selector "
                    "causality, formal descriptor causality, or C5."
                    if descriptor_static_binding_complete
                    else "Fresh static binding must pass before descriptor smoke construction."
                ),
            },
            "c1b_diverse_fixed_slate_smoke": {
                "status": c1b_live_fixed_slate_status,
                "reason": (
                    f"C1b diverse fixed-slate dataset={c1b_fixed_slate_dataset.get('gate_status') or 'missing'}; "
                    f"balanced Actor training={c1b_fixed_slate_training.get('gate_status') or 'missing'}; "
                    f"offline fixed-slate sensitivity={c1b_fixed_slate_sensitivity.get('gate_status') or 'missing'}; "
                    f"live smoke={c1b_live_fixed_slate_status}. This branch is construction-only and cannot unlock "
                    "formal descriptor causality, C3/C4, or C5."
                ),
            },
            "runtime_pressure_readiness": {
                "status": (
                    "source_paths_ready_evidence_pending"
                    if runtime_pressure
                    and all(
                        bool((runtime_pressure.get("source_readiness") or {}).get(axis, {}).get("source_ready"))
                        for axis in ("f4", "f5", "f6", "f9")
                    )
                    else "partial_source_ready"
                    if runtime_pressure
                    else "missing"
                ),
                "reason": (
                    "Source statuses: "
                    + "; ".join(
                        f"{axis.upper()}={(runtime_pressure.get('source_readiness') or {}).get(axis, {}).get('source_status', 'missing')}"
                        for axis in ("f4", "f5", "f6", "f9")
                    )
                    + ". Source readiness is not paired mechanism evidence and does not unlock RL/hybrid collection."
                    if runtime_pressure
                    else "Runtime behavior-pressure readiness audit is missing."
                ),
            },
            "realism_calibration": {
                "status": (
                    "source_adapter_ready_empirical_calibration_pending"
                    if bool(realism_audit.get("source_adapter_ready"))
                    and not bool(realism_audit.get("validated_realism_claim_ready"))
                    else "validated"
                    if bool(realism_audit.get("validated_realism_claim_ready"))
                    else "missing_or_not_ready"
                ),
                "reason": (
                    "SAREnv 60-dataset source statistics and public-only mapping spec are ready; "
                    "versioned T32 neutral manifests, distribution distance, sensitivity and ranking robustness remain pending."
                    if realism_audit
                    else "Realism calibration audit is missing."
                ),
            },
            "external_baseline_adapters": {
                "status": (
                    "phase03_adapter_work_pending"
                    if int(external_readiness.get("formal_ready_method_count", 0)) == 0
                    else "partial_ready"
                ),
                "reason": (
                    f"formal-ready external methods={int(external_readiness.get('formal_ready_method_count', 0))}; "
                    f"interface-smoke-ready={int(external_readiness.get('interface_smoke_ready_method_count', 0))}; "
                    f"CPU model-preflight-ready={int(external_readiness.get('model_cpu_preflight_ready_method_count', 0))}; "
                    f"executable T32 adapters={int(external_readiness.get('executable_t32_adapter_smoke_ready_method_count', 0))}. "
                    "MARVEL has synthetic CPU checkpoint-forward evidence but no T32 action-to-executor lineage; "
                    "DARE lacks checkpoint/dependency prerequisites; QDAC remains runtime/task-incompatible; "
                    "SAREnv is a neutral realism interface, not a policy baseline; FUEL/RACER remain style-only."
                    if external_readiness
                    else "External-baseline readiness audit is missing."
                ),
            },
            "contact_provenance_calibration": {
                "status": "pass_diagnostic_calibration_exact_counterpart_unresolved",
                "reason": (
                    "Empty hover and known-safe near-pass stayed below 0.20 N while the known-collision "
                    "control exceeded it. Generic sensor-noise polarity is less likely, but the exact body/"
                    "counterpart in frozen failing seeds 2026079253 and 2026079254 remains unresolved. "
                    "The suite is diagnostic-only and grants no C2b retry, scaling, oracle, or retraining permission."
                ),
            },
            "actoroff_micro_probe": {
                "status": (
                    "c2b_micro_gate_passed"
                    if c2b_micro_path is not None and c2b_micro_pass
                    else "c2b_micro_failed_futility_no_retrain"
                    if c2b_micro_futility_fail
                    else "c2b_micro_gate_failed"
                    if c2b_micro_path is not None
                    else "c2b_execution_started_gate_pending"
                    if c2b_micro_execution.get("execution_state")
                    in {
                        "execution_started_gate_pending",
                        "execution_complete_audit_pending",
                        "execution_artifact_write_or_read_pending",
                    }
                    else
                    "preconditions_ready_jobmanifest_required"
                    if actoroff_probe_preconditions_met
                    else "blocked"
                ),
                "reason": (
                    "The current-contract C2b micro gate passed only as a screening result; it may not unlock C3/C4. "
                    "Use solely the registered confirmatory path."
                    if c2b_micro_path is not None and c2b_micro_pass
                    else "C2b-v4 retained 12 valid action rows (three complete G0T1 slates), but only one seed had useful-delta > 0. With one G0T1 seed remaining, the maximum was 2/4, below the frozen 3/4 gate. Four started rows are interrupted execution and sixteen G1T1 rows were not launched; neither group is imputed as an outcome. Confirmatory scaling and formal C3/C4 promotion remain blocked; the separate operator authorization governs bounded C3 development."
                    if c2b_micro_futility_fail
                    else "The current-contract C2b micro gate failed. The three-case contact calibration passed, "
                    "so the next bounded step is a separately versioned exact failing-seed instrumented diagnostic "
                    "replay for body/counterpart/point/force/pose/velocity/geometry/guard provenance. Do not retry, "
                    "tune, scale, or train from the frozen result."
                    if c2b_micro_path is not None
                    else "A current-contract C2b micro JobManifest has source-bound execution artifacts; "
                    f"{int(c2b_micro_execution.get('observed_action_rows', 0))}/"
                    f"{int(c2b_micro_execution.get('expected_action_rows', 0))} action rows are observed. "
                    "This is execution provenance only: do not inspect a scientific outcome, change the slate, "
                    "or start C3/C4 before the complete study is audited."
                    if c2b_micro_execution.get("execution_state")
                    in {
                        "execution_started_gate_pending",
                        "execution_complete_audit_pending",
                        "execution_artifact_write_or_read_pending",
                    }
                    else
                    "Fresh static eligibility and current runtime-source bindings permit JobManifest construction "
                    f"for at most two complementary probes from: {actoroff_probe_candidates}. Execution remains "
                    "blocked until a validated mandatory JobManifest exists."
                    if actoroff_probe_preconditions_met
                    else "Fresh static eligibility plus current per-axis source readiness have not produced an actor-off-micro candidate."
                ),
            },
            "forced_candidate_oracle": {
                "status": forced_candidate_oracle_status,
                "reason": (
                    "C2b confirmatory useful-slate oracle passed its registered effect gate. C3 remains blocked until "
                    "a separate C3 training-evidence manifest and grouped train-side split validate."
                    if c2b_confirmatory_pass
                    else "C2b micro passed its four-seed useful-slate screen and has a distinct, pre-registered "
                    "12-seed confirmatory study; it cannot directly unlock C3/C4."
                    if c2b_micro_pass_scale_authorized
                    else "C2b micro passed its screen, but no valid independent 12-seed confirmatory preregistration "
                    "exists. It cannot scale or unlock C3/C4 until that study is frozen without using micro outcomes."
                    if c2b_micro_pass
                    else "C2b-v4 falsified the frozen proxy-ranked four-action slate as a reliable headroom screen: G0T1 became mathematically unable to meet the preregistered positive-seed fraction after three complete slates. The completed rows passed lineage, U440, visual-integrity and external-contact checks, so this is a mechanism/scientific failure rather than an execution failure. Build no confirmatory study and make no formal C3/C4 claim; bounded C3 development is governed only by the separate operator authorization and must use fresh labels."
                    if c2b_micro_futility_fail
                    else "A registered C2b micro gate exists but did not pass. Generic contact-sensor calibration "
                    "passed; exact failing-seed contact counterpart and trajectory-guard provenance remain unresolved. "
                    "Complete the separate diagnostic replay before proposing a new-version micro study; C3/C4 remain blocked."
                    if c2b_micro_path is not None
                    else "The active C2b micro execution amendment is manifest-bound and registered but has not completed an action row. "
                    "Execution provenance grants no scientific outcome or C3/C4 permission."
                    if c2b_micro_execution.get("execution_state") == "registered_pending_execution"
                    else "A current-contract C2b micro execution is incomplete. It has no scientific outcome "
                    "until all registered action rows finish and the dedicated auditor writes a gate; C3/C4 remain blocked."
                    if c2b_micro_execution.get("execution_state") == "execution_started_gate_pending"
                    else "All registered C2b micro action rows are present but the dedicated auditor has not written a gate. "
                    "C3/C4 remain blocked and the result must not be interpreted before that audit."
                    if c2b_micro_execution.get("execution_state") == "execution_complete_audit_pending"
                    else "At least one C2b result artifact is currently unreadable. This may be a concurrent write; "
                    "refresh status after the write settles. Do not interpret it as an algorithm failure or start C3/C4."
                    if c2b_micro_execution.get("execution_state") == "execution_artifact_write_or_read_pending"
                    else "C2b execution artifacts have an integrity conflict. Treat this as an execution/contract failure, "
                    "not an algorithm result; C3/C4 remain blocked."
                    if c2b_micro_execution.get("execution_state") == "execution_artifact_integrity_invalid"
                    else "Historical C2a is classified as F9 diagnostic-only with no useful-slate estimand. "
                    f"execution_status={c2a_execution_status}; fresh G0T1/G1T1 full-replay actor-off traces and a C2b slate are required."
                    if c2a_ready
                    else "C2a annotation is missing or invalid. No historical one-alternative C2 result may be used to unlock C3/C4."
                ),
            },
            "c2c_value_slate_construction": {
                "status": (
                    "failed_value_calibration_c2c_confirmation_forbidden"
                    if c2c_value_calibration_failed
                    else "pass_construction_only_live_value_evidence_pending"
                    if c2c_value_slate_construction_ready
                    else "not_ready"
                ),
                "reason": (
                    "C2c obtained 8/8 valid fresh U440 development rows and two positive development seeds, but the preregistered 106D LOSO value calibration failed; C2c confirmation and formal C3/C4 promotion remain forbidden. This does not replace the separate operator authorization for fresh C3 development data."
                    if c2c_value_calibration_failed
                    else "The fail-closed C2c selector mechanically ignores candidate_rank/F9 proxy names and rejects non-OOF, validation64, mixed-model, or inconsistent-LCB predictions. A calibrated real value model and fresh train-side live pilot are still absent, so no runtime or training stage is unlocked."
                    if c2c_value_slate_construction_ready
                    else "The C2c value-diverse slate construction smoke is missing or invalid."
                ),
            },
            "c2d_racing_forced_oracle": {
                "status": (
                    "pass_c2d_forced_oracle_headroom_c3_study_registration_allowed"
                    if c2d_pass
                    else str(c2d_u440.get("gate_status"))
                    if c2d_u440
                    else "u440_execution_in_progress"
                    if c2d_u440_progress.get("complete_seed_count") is not None
                    else "u440_manifest_ready_execution_pending"
                    if C2D_U440_MANIFEST.is_file()
                    else "u220_screen_complete_u440_manifest_pending"
                    if c2d_preregistered
                    else "not_registered"
                ),
                "reason": (
                    "Fresh C2d passed the 3-of-4 U440 bounded forced-oracle gate. This permits only a separately registered C3 return-supervised study."
                    if c2d_pass
                    else "C2d is a fresh-seed bounded forced-oracle repair. U220 racing is screening telemetry only and cannot be reported as a learned selector, RL, or paper-main evidence. Formal C3 remains blocked until the U440 gate passes; bounded C3 development follows the separate operator authorization."
                ),
            },
            "c2_development_authorization": {
                "status": (
                    "pass_operator_authorized_c2_development_gate"
                    if c3_development_authorized
                    else "missing_or_invalid_operator_authorization"
                ),
                "reason": (
                    "The user explicitly accepts C2 as sufficient for bounded train256/inner-dev C3 development. "
                    "Formal C2 oracle evidence remains unproven; validation64, blind128, C4, and main-table promotion stay blocked."
                    if c3_development_authorized
                    else "No valid explicit authorization is present; C3 remains governed only by the formal C2 gate."
                ),
            },
            "rivermark_layout_family": {
                "status": (
                    "pass_phase0_l0_l5_physical_video_c3_scene_ready"
                    if rivermark_all_development_layouts_pass
                    else
                    "pass_phase1_l0_l3_l4_physical_video_l1_l2_train_guard_pending"
                    if rivermark_phase1_pass
                    else
                    "pass_geometry_multiview_human_review_live_target_guards_pending"
                    if rivermark_layout_static_pass and rivermark_layout_visual_family_pass and rivermark_layout_split_pass and rivermark_target_pair_smoke_pass
                    else
                    "pass_static_layout_and_l0_stage_bounds_live_validation_pending"
                    if rivermark_layout_static_pass and rivermark_l0_stage_bounds_pass
                    else
                    "pass_static_layout_family_contract_live_validation_pending"
                    if rivermark_layout_static_pass
                    else "not_built_or_static_audit_failed"
                ),
                "reason": (
                    "Independent source-bound artifacts pass physical execution and fresh-process replay for L0-L5 x G0/G1: all twelve cells have complete traces, exact 16/16 nonblank replay frames, three keyframes, contact at or below 0.20 N, and clearance at least 0.75 m. This closes only the C3 scene-feasibility prerequisite; it is not RL/QD evidence."
                    if rivermark_all_development_layouts_pass
                    else
                    "The final six-cell Phase-1 artifact passes source-bound physical execution and fresh-process replay for L0/L3/L4 x G0/G1: each row has a complete per-step trace, 16 nonblank frames, 3 keyframes, no contact above 0.20 N, and clearance at least 0.75 m. This is scene-feasibility evidence only. L1/L2 x G0/G1 have not completed equivalent live guards, so the frozen four-layout C3 collection must remain blocked rather than silently treating a six-cell subset as all train layouts."
                    if rivermark_phase1_pass
                    else
                    "L0-L9 are 108 m x 108 m, exceed the 92 m x 92 m Rivermark scoring extent, and passed final-stage visual/proxy geometry plus 80-view pixel and human static review. The balanced map-disjoint split contract passes. L0-L5 also pass a target-private G0/G1 32-point construction smoke with canonical AABB route/LOS checks. Dynamic Isaac contact/trajectory/video and formal layout-local target visibility/leakage remain required before training use."
                    if rivermark_layout_static_pass and rivermark_layout_visual_family_pass and rivermark_layout_split_pass and rivermark_target_pair_smoke_pass
                    else
                    "L0 has been composed in Isaac and its final USD collision-proxy bounds match the MapSpec. "
                    "L0 target legality/visibility/leakage, live contact/trajectory/visual guards, video review, and all L1-L9 gates remain required before multi-layout C3 scale."
                    if rivermark_layout_static_pass and rivermark_l0_stage_bounds_pass
                    else
                    "L0-L3 train, L4-L5 map-disjoint inner-dev, L6-L7 validation, and L8-L9 blind are deterministically composed from the same official assets. "
                    "Final-stage bounds extraction, per-layout target audits, Isaac contact/trajectory/visual guards, and video review remain required before multi-layout C3 scale."
                    if rivermark_layout_static_pass
                    else "The deterministic layout-family composer and its static audit are missing or invalid."
                ),
            },
            "rivermark_static_visual_evidence_package": {
                "status": (
                    "pass_packaged_hash_verified_static_multiview_evidence"
                    if rivermark_screenshot_package_pass
                    else "missing_or_invalid_static_multiview_evidence_package"
                ),
                "reason": (
                    "The 80 canonical L0-L9 static views are copied without recompression and are bound by source/destination SHA-256 in screenshot_index.json. This is a review/transfer artifact only; live contact, trajectory, target visibility and leakage guards remain pending."
                    if rivermark_screenshot_package_pass
                    else "The hash-verified 80-frame static visual evidence package is missing or invalid."
                ),
            },
            "return_supervised_training": {
                "status": (
                    "ready_for_bounded_c3_collection_pilot"
                    if c3_development_authorized and rivermark_all_development_layouts_pass and c3_development_manifest_ready and c3_collection_executor_ready
                    else "c3_scene_and_contract_ready_collection_executor_smoke_required"
                    if c3_development_authorized and rivermark_all_development_layouts_pass and c3_development_manifest_ready
                    else
                    "c2_oracle_pass_c3_evidence_manifest_required"
                    if c2b_confirmatory_pass or c2d_pass
                    else "operator_authorized_c3_development_l1_l2_live_guard_required"
                    if c3_development_authorized and rivermark_phase1_pass
                    else "operator_authorized_c3_development_evidence_manifest_required"
                    if c3_development_authorized
                    else "blocked"
                ),
                "reason": (
                    "The source-bound C3 v5 research contract, C1b warm start, all L0-L5 scene guards, and the source/hash-bound C3 CandidateSet plus forced-return executor smoke pass. Only the preregistered single fresh-seed G0T1/G1T1 paired pilot may start after per-run dispatch, smoke-field audit and preflight; full collection/training, validation64, blind128, C4 and C5 remain blocked."
                    if c3_development_authorized and rivermark_all_development_layouts_pass and c3_development_manifest_ready and c3_collection_executor_ready
                    else "The L0-L5 scene guards and source-bound C3 v5 research contract pass, but no C3-specific collection executor has passed a command-only same-contract smoke. Historical actor-off builders reject the fresh 2026079400+ seed block and are not authorized substitutes. Implement and bind CandidateSet discovery plus forced-return label execution before any long rollout."
                    if c3_development_authorized and rivermark_all_development_layouts_pass and c3_development_manifest_ready
                    else
                    "A fresh forced-oracle gate passed, but C3 still requires a registered grouped train-fit/inner-dev "
                    "training-evidence manifest; no small-label bypass is allowed."
                    if c2b_confirmatory_pass or c2d_pass
                    else "The source-bound non-formal C3 manifest and its CPU contract smoke pass: it has 32 T1 collection rows, 16 isolated paired target-generation groups, no validation/blind permission, and refuses overwrites. Its own fail-closed rule blocks scale because L1/L2 x G0/G1 lack live physical/replay guards."
                    if c3_development_authorized and rivermark_phase1_pass and c3_development_manifest_ready
                    else "C3 development is operator-authorized and the L0/L3/L4 Phase-1 feasibility artifact is complete, but the frozen train split also includes L1/L2. Their G0/G1 live physical/replay guards must pass before a 32-block multi-layout collection, so no unguarded-layout data may enter C3."
                    if c3_development_authorized and rivermark_phase1_pass
                    else "The user explicitly authorizes bounded train-side C3 development despite unresolved formal C2 evidence. "
                    "C3 still needs a new source-bound development JobManifest, closed-loop labels, layout guard, and train-fit/inner-dev split; it cannot make a formal RL or oracle claim."
                    if c3_development_authorized
                    else "No fresh forced-oracle headroom gate has passed; C2a/C2b/C2c development telemetry cannot substitute."
                ),
            },
            "actor_critic_training": {
                "status": "blocked",
                "reason": "C3 and explicit C4 implementation/evidence are absent.",
            },
            "online_qd_closure": {
                "status": (
                    "blocked_persistence_ready_live_loop_absent"
                    if qd_persistence_ready
                    else "blocked"
                ),
                "reason": (
                    "Archive state/config/RNG persistence is lossless and hash-bound, but C5 still lacks a source-bound "
                    "ask-before-rollout, asked descriptor authority, tell/hash transition, second executed next-ask, "
                    "and repeated-evaluation corrected archive. Persistence alone is not online QD closure."
                    if qd_persistence_ready
                    else "C5 ask-rollout-tell-next-ask closure has not passed; posthoc archive counts do not qualify."
                ),
            },
            "validation64": {
                "status": "sealed_one_shot",
                "reason": "No reward/profile/candidate/checkpoint tuning is allowed on validation64.",
            },
            "blind128": {
                "status": "sealed_final_only",
                "reason": "Blind remains unopened until the entire method and narrative are frozen.",
            },
        },
        "next_actions": (
            [
                "Preserve the completed Phase-0 artifact: L0/L3/L4 x G0/G1 passed durable physical execution and fresh-process replay. Do not label it RL/QD evidence or rerun it merely to change C3 settings.",
                "Run the same manifest-bound physical plus fresh-process replay guard for L1/G0, L1/G1, L2/G0 and L2/G1. Each launch requires preflight, source/output/hash audit, smoke and an isolated output directory.",
                "Build and validate the C3 development JobManifest only after its Phase-1 binding is current. It must declare L1/L2 as unguarded until the extension artifact passes and must not use validation64/blind128.",
                "After all L0-L3 x G0/G1 train-layout live guards pass, collect new closed-loop C3 development labels with actor-off/on pairing, route execution lineage and candidate-set hashes; do not reuse C2 proxy labels as return labels.",
                "Keep C2d and descriptor causality as independent formal evidence tracks. No C3 development result may be promoted into a formal C2, C4, C5, validation64, blind128, or main-table claim.",
            ]
            if c3_development_authorized
            else (
            [
                "Preserve C2b-v4 as a terminal train-innerdev scientific failure: do not resume its interrupted rows, generate its G1T1 rows, or launch the registered confirmatory study.",
                "Replace the frozen F9 useful/hard-negative interpretation with neutral higher/lower proxy-risk terminology. Candidate rank is generator order, never an action-value estimate.",
                "Use the 12 complete rows only for failure decomposition and train-side value-model development. A C2c study must use fresh train-side seeds and a preregistered long-horizon value signal (return-supervised, short-horizon racing, or successor-feature/value critic) before any new U440 confirmation.",
                "Run only a bounded C2c construction smoke first. C3 return-supervised training, C4 actor-critic training, C2b confirmatory scaling, validation64 and blind128 remain blocked.",
                "Continue independent descriptor-causality and external-adapter interface work without claiming C5 online-QD closure or QD+RL synergy.",
            ]
            if c2b_micro_futility_fail
            else
            [
                "Preserve the frozen failed C2b micro gate and the passed diagnostic contact-calibration suite; run a separately versioned exact failing-seed instrumented diagnostic replay for seeds 2026079253 and 2026079254.",
                "The diagnostic replay must record exact body prim, counterpart prim/body, contact point and force, pose/velocity, nearest geometry, and trajectory-guard distance. It must not modify the frozen E8g runner, write into t32_c2b_preflight_20260711, retry C2b, or count as oracle evidence.",
                "Do not generate or execute the registered 12-seed confirmatory study, retrain C3/C4, lower the 0.20 N threshold, alter the frozen slate, or reinterpret positive raw deltas as safe useful-slate evidence.",
                "Continue the independent G1T0 descriptor-causality static branch; its artifact gate remains separate from the failed C2b runtime branch.",
                "Only after exact contact/guard provenance is classified may a new-version runtime scenario/candidate/safety study be preregistered with fresh train-side seeds and a stop rule.",
            ]
            if c2b_micro_path is not None and not c2b_micro_pass
            else [
                "Treat the historical C2a annotation as F9 telemetry only; preserve its frozen artifacts and do not retry it by editing frozen hashes.",
                "Scale only to the separately registered fresh 12-seed confirmatory C2b study; C3/C4 remain blocked until that gate and the C3 data contract pass.",
                "Keep F4/F5 runtime paths and F6 telemetry under paired audit; F9 remains a post-build public-state sampling stratum rather than a main-table family or Actor feature.",
            ]
            if c2b_micro_pass_scale_authorized
            else [
                "Treat the historical C2a annotation as F9 telemetry only; preserve its frozen artifacts and do not retry it by editing frozen hashes.",
                "Do execution-health monitoring only while the registered C2b micro action rows are incomplete: do not inspect a scientific outcome, change the frozen slate, or start C3/C4.",
                "After all registered C2b micro action rows finish, run the dedicated C2b audit. Only a micro pass may scale to the already registered fresh 12-seed confirmatory study; C3/C4 remain blocked until confirmatory evidence plus C3 data-contract checks pass.",
                "Keep F4/F5 runtime paths and F6 telemetry under paired audit; F9 remains a post-build public-state sampling stratum rather than a main-table family or Actor feature.",
            ]
            if c2b_micro_execution.get("execution_state")
            in {
                "registered_pending_execution",
                "execution_started_gate_pending",
                "execution_complete_audit_pending",
                "execution_artifact_write_or_read_pending",
            }
            else [
                "Treat the historical C2a annotation as F9 telemetry only; preserve its frozen artifacts and do not retry it by editing frozen hashes.",
                "Build fresh train-side G0T1 and G1T1 actor-off JobManifests after the per-decision full-replay trace update, then collect four source-bound seeds per cell.",
                "Build and command-only validate one C2b four-action slate manifest before live execution: default, F9 hard-negative diagnostic, paired F9 useful peer, and independent mixed opportunity candidate.",
                "Run the C2b micro under its registered 4-seed-per-cell gate. Only a pass can scale to its 12-seed confirmatory gate; C3/C4 remain blocked until confirmatory evidence plus C3 data-contract checks pass.",
                "Keep F4/F5 runtime paths and F6 telemetry under paired audit; F9 remains a post-build public-state sampling stratum rather than a main-table family or Actor feature.",
            ]
            )
        ),
        "blocked_actions": [
            "Do not report rl_retask_core, any v3 calibration alias, or any v4 hypothesis as the best profile from static evidence.",
            "Do not treat F7/F8 proposal scores or the F9 post-build detector as independent implemented families or main-table evidence.",
            "Do not treat F4/F5/F6 static correlates as runtime coordination mechanisms.",
            "Do not reinterpret the repaired F2 source wiring as fresh opening-aware support or a paired method contribution.",
            "Do not use validation64 to tune rewards, profiles, checkpoints, descriptor tokens or candidate sources.",
            "Do not promote C3 development runs to formal C3/C4 evidence before an independent formal C2 oracle gate, a frozen C3 evidence contract, and the required layout live guards pass.",
            "Do not treat the contact-provenance calibration pass as a C2b retry/pass, oracle-headroom evidence, or permission for confirmatory scaling or retraining.",
            "Do not call diagnostic single-row quality a formal QD-score.",
            "Do not execute the historical 192-row descriptor design as formal causality; the complete v2 control floor is at least 300 rows and still lacks a frozen power/resource allocation.",
            "Do not open blind128.",
        ],
        "claim_boundaries": list(contract.get("claim_boundaries") or []),
        "sources": {
            "machine_contract": _source(Path(DEFAULT_CONTRACT_PATH)),
            "latest_profile_static_summary": _source(summary_path),
            "latest_profile_static_run_results": _source(run_results_path),
            "historical_pitfall_registry": _source(
                PLAN_DIR / "T32_HISTORICAL_PITFALL_REGISTRY_2026-07-11.json"
            ),
            "behavior_pressure_contract": _source(
                PLAN_DIR / "T32_BEHAVIOR_PRESSURE_CONTRACT_2026-07-11.json"
            ),
            "behavior_pressure_contract_audit": _source(
                PLAN_DIR / "BEHAVIOR_PRESSURE_CONTRACT_AUDIT.json"
            ),
            "f2_opening_diagnostic_source_audit": _source(
                PLAN_DIR / "F2_OPENING_DIAGNOSTIC_SOURCE_AUDIT.json"
            ),
            "runtime_behavior_pressure_readiness": _source(
                PLAN_DIR / "RUNTIME_BEHAVIOR_PRESSURE_READINESS.json"
            ),
            "experiment_registry": _source(
                registry_path
            ),
            "realism_calibration_registry": _source(
                PLAN_DIR / "T32_REALISM_CALIBRATION_REGISTRY_2026-07-11.json"
            ),
            "sarenv_neutral_source_control": _source(
                PLAN_DIR / "T32_SARENV_NEUTRAL_SOURCE_CONTROL_2026-07-11.json"
            ),
            "realism_calibration_audit": _source(realism_audit_path),
            "external_baseline_readiness": _source(external_readiness_path),
            "contact_provenance_calibration_suite": contact_calibration_source,
            "contact_exact_r7_collider_class_diagnostic": _source(
                CONTACT_EXACT_R7_COLLIDER_DIAGNOSTIC
            ),
            "descriptor_formal_control_matrix_blocker": _source(
                DESCRIPTOR_FORMAL_CONTROL_BLOCKER
            ),
            "descriptor_activation_pilot_result": _source(
                DESCRIPTOR_ACTIVATION_PILOT_RESULT,
                optional_pending=True,
                pending_reason="106-feature direct-E8g pilot result pending",
            ),
            "descriptor_activation_current_manifest": _source(
                descriptor_activation_manifest_path,
                optional_pending=True,
                pending_reason="current activation JobManifest pending",
            ),
            "descriptor_activation_current_preflight": _source(
                descriptor_activation_preflight_path,
                optional_pending=True,
                pending_reason="current activation preflight pending",
            ),
            "descriptor_activation_current_execution_plan": _source(
                descriptor_activation_plan_path,
                optional_pending=True,
                pending_reason="current activation execution plan pending",
            ),
            "descriptor_activation_current_execution_summary": _source(
                descriptor_activation_summary_path,
                optional_pending=True,
                pending_reason="current activation execution summary pending",
            ),
            "descriptor_activation_current_gate": _source(
                descriptor_activation_gate_path,
                optional_pending=True,
                pending_reason="current activation gate pending",
            ),
            "descriptor_pathway_separation_audit": _source(
                DESCRIPTOR_PATHWAY_SEPARATION_AUDIT,
            ),
            "descriptor_fixed_slate_actor_sensitivity": _source(
                DESCRIPTOR_FIXED_SLATE_ACTOR_SENSITIVITY,
            ),
            "c1b_diverse_fixed_slate_dataset_report": _source(
                C1B_FIXED_SLATE_DATASET_REPORT,
            ),
            "c1b_diverse_fixed_slate_training_report": _source(
                C1B_FIXED_SLATE_TRAINING_REPORT,
            ),
            "c1b_diverse_fixed_slate_sensitivity_gate": _source(
                C1B_FIXED_SLATE_SENSITIVITY_GATE,
            ),
            "c1b_live_fixed_slate_manifest": _source(
                C1B_LIVE_FIXED_SLATE_MANIFEST,
            ),
            "c1b_live_fixed_slate_parallel_summary": _source(
                C1B_LIVE_FIXED_SLATE_SUMMARY,
                optional_pending=True,
                pending_reason="C1b live fixed-slate smoke execution pending",
            ),
            "c1b_live_fixed_slate_gate": _source(
                C1B_LIVE_FIXED_SLATE_GATE,
                optional_pending=True,
                pending_reason="C1b live fixed-slate paired route audit pending",
            ),
            "external_baseline_interface_smoke": _source(
                PLAN_DIR / "T32_EXTERNAL_BASELINE_INTERFACE_SMOKE_2026-07-11.json"
            ),
            "c3_development_authorization": _source(C3_DEVELOPMENT_AUTHORIZATION),
            "active_execution_authority": _source(ACTIVE_EXECUTION_AUTHORITY),
            "active_document_authority": _source(ACTIVE_DOCUMENT_AUTHORITY),
            "c3_development_job_manifest": _source(
                C3_DEVELOPMENT_JOB_MANIFEST,
                optional_pending=True,
                pending_reason="source-bound non-formal C3 development JobManifest pending",
            ),
            "c3_development_manifest_contract_smoke": _source(
                C3_DEVELOPMENT_MANIFEST_SMOKE,
                optional_pending=True,
                pending_reason="C3 development JobManifest contract smoke pending",
            ),
            "c3_collection_executor_contract_smoke": _source(
                C3_COLLECTION_EXECUTOR_SMOKE,
                optional_pending=True,
                pending_reason="C3 collection executor command-only contract smoke pending",
            ),
            "rivermark_layout_family_summary": _source(
                RIVERMARK_LAYOUT_FAMILY_SUMMARY,
                optional_pending=True,
                pending_reason="layout-family static composer has not generated a summary",
            ),
            "rivermark_layout_family_gate": _source(
                RIVERMARK_LAYOUT_FAMILY_GATE,
                optional_pending=True,
                pending_reason="layout-family static audit has not generated a gate",
            ),
            "rivermark_l0_final_stage_bounds_audit": _source(
                RIVERMARK_L0_STAGE_AUDIT,
                optional_pending=True,
                pending_reason="L0 has not completed final-stage collision-proxy bounds extraction",
            ),
            "rivermark_layout_family_live_validation": _source(
                RIVERMARK_LAYOUT_FAMILY_LIVE_VALIDATION,
            ),
            "rivermark_layout_split_contract": _source(
                RIVERMARK_LAYOUT_SPLIT_CONTRACT,
            ),
            "rivermark_target_pair_smoke": _source(
                RIVERMARK_TARGET_PAIR_SMOKE,
            ),
            "rivermark_phase1_physical_video_summary": _source(
                RIVERMARK_PHASE1_PHYSICAL_VIDEO_SUMMARY,
                optional_pending=True,
                pending_reason="durable L0/L3/L4 x G0/G1 Phase-1 physical/video summary pending",
            ),
            "rivermark_phase1_extension_physical_video_summary": _source(
                RIVERMARK_PHASE1_EXTENSION_SUMMARY,
                optional_pending=True,
                pending_reason="durable L1/L2/L5 x G0/G1 Phase-1 physical/video extension summary pending",
            ),
            "rivermark_static_visual_evidence_package": _source(
                RIVERMARK_SCREENSHOT_PACKAGE_INDEX,
                optional_pending=True,
                pending_reason="the hash-verified 80-frame static visual evidence package has not been generated",
            ),
            "c2a_f9_diagnostic_gate": c2a_source,
            "c2b_slate_micro_gate": c2b_micro_source,
            "c2b_slate_confirmatory_gate": c2b_confirmatory_source,
            "fresh_static_binding_gate_v2": fresh_static_binding_source,
            "c2b_confirmatory_preregistration": _source(
                C2B_CONFIRMATORY_PREREGISTRATION
            ),
            "c2b_confirmatory_preregistration_audit": _source(
                C2B_CONFIRMATORY_PREREGISTRATION_AUDIT
            ),
            "qd_archive_persistence_smoke": _source(QD_ARCHIVE_PERSISTENCE_SMOKE),
            "c4_c5_implementation_status": _source(C4_C5_IMPLEMENTATION_STATUS),
            "c2c_value_slate_construction_smoke": _source(
                C2C_VALUE_SLATE_SMOKE,
                optional_pending=True,
                pending_reason="C2c value-slate CPU construction smoke pending",
            ),
            "c2c_development_u440": _source(C2C_DEVELOPMENT_U440),
            "c2c_value_calibration": _source(C2C_VALUE_CALIBRATION),
            "c2d_preregistration": _source(C2D_PREREGISTRATION),
            "c2d_static_batch": _source(
                C2D_STATIC_BATCH,
                optional_pending=True,
                pending_reason="C2d fresh static batch pending",
            ),
            "c2d_actoroff_summary": _source(
                C2D_ACTOROFF_SUMMARY,
                optional_pending=True,
                pending_reason="C2d actor-off collection pending",
            ),
            "c2d_u220_summary": _source(
                C2D_U220_SUMMARY,
                optional_pending=True,
                pending_reason="C2d U220 screen pending",
            ),
            "c2d_u440_summary": _source(
                C2D_U440_SUMMARY,
                optional_pending=True,
                pending_reason="C2d U440 seed-slate gate pending",
            ),
            "c2d_u440_manifest": _source(
                C2D_U440_MANIFEST,
                optional_pending=True,
                pending_reason="C2d U440 JobManifest pending",
            ),
            "c2d_u440_progress": _source(
                C2D_U440_PROGRESS,
                optional_pending=True,
                pending_reason="C2d U440 execution has not completed a seed slate",
            ),
            "c2d_u440_oracle_gate": _source(
                C2D_U440_ORACLE_GATE,
                optional_pending=True,
                pending_reason="C2d independent U440 oracle audit pending",
            ),
            "c2d_visual_guard_repair_runner": _source(C2D_VISUAL_GUARD_REPAIR_RUNNER),
            "c2d_visual_guard_repair_contract_smoke": _source(
                C2D_VISUAL_GUARD_REPAIR_SMOKE,
                optional_pending=True,
                pending_reason="C2d visual-guard repair live replay pending",
            ),
        },
    }
    # C2 is retired from the active execution authority.  Historical artifacts
    # remain on disk for provenance, but publishing them in CURRENT_STATUS kept
    # reintroducing a non-blocking retired phase as if it were a live gate.
    status.pop("c2_oracle_authority", None)
    stages = status.get("stage_status")
    if not isinstance(stages, dict):
        raise ValueError("CURRENT_STATUS stage_status is not an object")
    for key in (
        "actoroff_micro_probe",
        "forced_candidate_oracle",
        "contact_provenance_calibration",
        "c2_development_authorization",
        "c2c_value_slate_construction",
        "c2d_racing_forced_oracle",
    ):
        stages.pop(key, None)
    status["blocked_actions"] = [
        item for item in list(status.get("blocked_actions") or []) if "C2" not in str(item)
    ]
    status["claim_boundaries"] = [
        item for item in list(status.get("claim_boundaries") or []) if "C2" not in str(item)
    ]
    sources = dict(status.get("sources") or {})
    status["sources"] = {
        key: value
        for key, value in sources.items()
        if not str(key).lower().startswith("c2")
        and "c2" not in str(dict(value or {}).get("path") or "").lower()
    }
    if rivermark_all_development_layouts_pass:
        status["one_sentence_status"] = (
            "Phase-0 Rivermark scene feasibility passed for L0-L5 x G0/G1: twelve cells have durable physical execution, complete traces and independent exact-frame replay. The next action is to refresh the C3 development JobManifest and run a bounded G0T1/G1T1 collection pilot. No C3 training, C4/C5, validation64 or blind128 access has occurred."
        )
        status["next_actions"] = [
            "Preserve the source-bound L0-L5 x G0/G1 Phase-0 artifacts as scene-feasibility evidence only; do not relabel them RL/QD evidence.",
            "Refresh the C3 development JobManifest so it binds both the L0/L3/L4 core summary and the L1/L2/L5 extension summary, then rerun its contract smoke.",
            "Run one bounded train-side C3 collection pilot on G0T1/G1T1 with the frozen C1b warm start, actor-on/off pairing, route lineage, CandidateSet hashes, F6 telemetry-only and F9 detector-only semantics.",
            "Keep descriptor causality, C4 actor-critic and C5 online archive as later independent gates; do not access validation64 or blind128 during development.",
        ]
    else:
        status["one_sentence_status"] = (
            "Phase-0 Rivermark scene feasibility passed for L0/L3/L4 x G0/G1, but the L1/L2/L5 physical/replay extension remains incomplete. No C3/C4/C5 training, validation64 or blind128 access has occurred."
        )
        status["next_actions"] = [
            "Preserve the completed L0/L3/L4 x G0/G1 Phase-0 artifact as scene-feasibility evidence only.",
            "Complete manifest-bound physical and fresh-process replay guards for L1/L2/L5 x G0/G1.",
            "Refresh the C3 JobManifest only after all L0-L5 development-layout guards pass.",
        ]
    return status


def main() -> int:
    if (PLAN_DIR / "T32_RIVERMARK_CITY_RECOVERY_AUTHORIZATION_V2_2026-07-13.json").is_file():
        raise RuntimeError(
            "Refusing the obsolete L0-only status writer after city recovery authorization. "
            "Use reconcile_t32_rivermark_city_recovery_authority.py --phase status with the "
            "versioned recovery source-binding audit."
        )
    status = build_status()
    status_json_text = _strict_json_text(status)
    status_markdown_text = _current_status_markdown(status)
    _atomic_write_text(STATUS_MD, status_markdown_text)
    _atomic_write_text(STATUS_JSON, status_json_text)
    print(
        json.dumps(
            {
                "status_json": _rel(STATUS_JSON),
                "status_markdown": _rel(STATUS_MD),
                "scientific_status": status["latest_profile_artifact_interpretation"]["scientific_status"],
                "machine_contract_sha256": status["machine_contract_sha256"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
