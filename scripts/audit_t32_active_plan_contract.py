"""Strong active-contract audit for T32 code, status and plan entry points."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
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
from scripts.audit_t32_qd_archive_semantics import run_audit as run_qd_archive_audit  # noqa: E402


PLAN_DIR = ROOT / "T32_SPLIT_PLANS_2026-07-07"
DEFAULT_OUTPUT = PLAN_DIR / "ACTIVE_CONTRACT_AUDIT.json"


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig")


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
    return json.dumps(
        payload,
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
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


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else ROOT / path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--no-fail", action="store_true")
    parser.add_argument(
        "--legacy-deep-audit",
        action="store_true",
        help="Explicitly run the retired historical contract checks.",
    )
    args = parser.parse_args()

    if not args.legacy_deep_audit:
        from scripts.audit_t32_active_authority_consistency import audit as audit_active

        report = audit_active()
        report["compatibility_schema"] = "md_qd_swarm_t32_active_contract_audit_v1"
        report["legacy_deep_audit_executed"] = False
        output_path = Path(args.output).resolve()
        _atomic_write_text(output_path, _strict_json_text(report))
        print(json.dumps({
            "output": str(output_path),
            "gate_status": report["gate_status"],
            "check_count": report["check_count"],
            "failed_checks": report["failed_checks"],
        }, indent=2))
        return 0 if report["passed"] or args.no_fail else 1

    checks: list[dict[str, Any]] = []

    def check(check_id: str, passed: bool, evidence: str, *, severity: str = "error") -> None:
        checks.append(
            {
                "id": check_id,
                "passed": bool(passed),
                "severity": severity,
                "evidence": evidence,
            }
        )

    try:
        _read_json(Path(DEFAULT_CONTRACT_PATH))
        contract = load_t32_machine_contract(DEFAULT_CONTRACT_PATH)
        check("A01_MACHINE_CONTRACT_VALID", True, str(DEFAULT_CONTRACT_PATH))
    except Exception as exc:  # fail-closed audit, not production error swallowing
        contract = {}
        check("A01_MACHINE_CONTRACT_VALID", False, repr(exc))

    authority = contract.get("authority") or {}
    for key in (
        "current_status_json",
        "current_status_markdown",
        "method_contract",
        "experiment_protocol",
        "innovation_claim_map",
        "behavior_pressure_contract",
        "experiment_registry",
        "runtime_behavior_pressure_readiness",
        "f2_opening_diagnostic_source_audit",
        "sarenv_neutral_source_control",
        "realism_calibration_audit",
        "external_baseline_readiness",
        "external_baseline_interface_smoke",
    ):
        path = _resolve(str(authority.get(key) or ""))
        check(f"A02_AUTHORITY_{key.upper()}", path.is_file(), str(path))

    status_path = _resolve(str(authority.get("current_status_json") or ""))
    try:
        status = _read_json(status_path) if status_path.is_file() else {}
        check("A03_STATUS_JSON_STRICT", bool(status), str(status_path))
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        status = {}
        check("A03_STATUS_JSON_STRICT", False, repr(exc))
    check(
        "A03_STATUS_CONTRACT_HASH",
        str(status.get("machine_contract_sha256")) == str(contract.get("_contract_sha256")),
        f"status={status.get('machine_contract_sha256')} contract={contract.get('_contract_sha256')}",
    )
    status_sources = status.get("sources") or {}
    for source_name in (
        "latest_profile_static_summary",
        "latest_profile_static_run_results",
        "behavior_pressure_contract",
        "behavior_pressure_contract_audit",
        "runtime_behavior_pressure_readiness",
        "experiment_registry",
        "realism_calibration_registry",
        "external_baseline_readiness",
        "contact_provenance_calibration_suite",
        "c2a_f9_diagnostic_gate",
    ):
        source = status_sources.get(source_name) or {}
        path = _resolve(str(source.get("path") or ""))
        check(
            f"A04_STATUS_SOURCE_HASH_{source_name.upper()}",
            path.is_file() and str(source.get("sha256")) == _sha(path),
            f"path={path} recorded={source.get('sha256')}",
        )

    artifact_paths = contract.get("artifacts") or {}
    summary_path = _resolve(str(artifact_paths.get("latest_profile_static_summary") or ""))
    summary = _read_json(summary_path) if summary_path.is_file() else {}
    # v2 is the frozen calibration schema; v3 adds the explicit G-by-T
    # factorial sharing/effect gate used by the active fresh-holdout study.
    # Accepting only v2 would incorrectly reject the more constrained active
    # artifact after the contract pointer advances.
    check(
        "A05_STATIC_SUMMARY_SUPPORTED_SCHEMA",
        str(summary.get("schema", ""))
        in {
            "md_qd_swarm_t32_plan02_profile_static_control_v2",
            "md_qd_swarm_t32_plan02_profile_static_control_v3",
        },
        str(summary.get("schema")),
    )
    check("A06_STATIC_NO_BEST_PROFILE_KEY", "best_profile" not in summary and "best_profile_alias" not in summary, str(summary_path))
    check(
        "A07_CALIBRATION_NO_UNLOCK",
        str(summary.get("evidence_scope")) != "profile_calibration_debug_only"
        or int(summary.get("eligible_candidate_count", 0)) == 0,
        f"scope={summary.get('evidence_scope')} eligible={summary.get('eligible_candidate_count')}",
    )

    static_runner = _read_text(ROOT / "scripts" / "run_t32_plan02_v3_profile_static_sanity.py")
    check("A08_STATIC_DEFAULT_FRESH_HOLDOUT", 'DEFAULT_SEEDS = "2026070212-2026070223"' in static_runner, "static runner defaults")
    check(
        "A09_STATIC_HISTORICAL_ANCHOR_REQUIRED",
        "frozen_v2b_control" in static_runner
        and "exactly one frozen v2b historical anchor" in static_runner
        and "not G0" in static_runner,
        "static runner contract-derived v2b historical anchor outside the factorial G0 control",
    )
    check("A10_STATIC_CALIBRATION_GUARD", "--allow-calibration-seeds-debug" in static_runner and "calibration_debug_cannot_unlock_collection" in static_runner, "static runner calibration guard")
    check(
        "A11_STATIC_SCENARIO_MANIPULATION_AND_SHARING_GATE",
        "def _apply_scenario_factorial_gate" in static_runner
        and "g0_g1_geometry_effect_below_threshold" in static_runner
        and "exact T0/T1 manifest reuse within each G level" in static_runner,
        "static runner verifies G0/G1 manipulation and within-G T0/T1 manifest identity without selecting a best profile",
    )
    check("A12_STATIC_NO_BEST_PROFILE_OUTPUT", '"best_profile":' not in static_runner and '"top_ranked_profile":' not in static_runner, "static runner JSON keys")

    generator = _read_text(ROOT / "scripts" / "generate_s4_s5_city_target_density_manifolds.py")
    check(
        "A13_V2B_SCORE_FROZEN",
        "static_geometry_owner == DEFAULT_SELECTED_COMPOSITE_PROFILE" in generator
        and "return base_score" in generator,
        "generator frozen-control branch",
    )
    check("A14_V3_SCORE_VERSIONED", "nearest_challenge_plus_profile_focus_v3" in generator, "generator metadata")

    actoroff_paths = [
        ROOT / "scripts" / "run_t32_phase03_runtime_actoroff_collection.ps1",
        ROOT / "scripts" / "run_t32_phase03_runtime_actoroff_collection_parallel_shards.ps1",
    ]
    mandatory_job_re = re.compile(
        r"Parameter\(Mandatory\s*=\s*\$true\).*?string\]\$JobManifest",
        re.I | re.S,
    )
    for path in actoroff_paths:
        text = _read_text(path)
        stem = path.stem.upper()
        preamble = text.split('$ErrorActionPreference = "Stop"', 1)[0]
        legacy_parameters = [
            token
            for token in (
                "$TargetManifestRoot",
                "$Seeds",
                "$RuntimeMaxDecisions",
                "$TargetCount",
                "$CandidateTopKPerSource",
            )
            if token in preamble
        ]
        check(f"A15_{stem}_JOB_MANIFEST_MANDATORY", bool(mandatory_job_re.search(text)), str(path))
        check(
            f"A16_{stem}_JOB_MANIFEST_VALIDATED",
            "build_t32_actoroff_micro_job_manifest.py" in text
            and "validate --job-manifest" in text,
            str(path),
        )
        check(
            f"A17_{stem}_NO_LEGACY_SCIENTIFIC_PARAMETERS",
            not legacy_parameters,
            f"path={path} legacy_parameters={legacy_parameters}",
        )
        check(
            f"A18_{stem}_JOB_BOUND_EXECUTION",
            "actoroff_micro_job_manifest.json" in text
            and "validation64" not in preamble.lower()
            and "blind128" not in preamble.lower(),
            str(path),
        )

    actoroff_single_text = _read_text(actoroff_paths[0])
    actoroff_parallel_text = _read_text(actoroff_paths[1])
    check(
        "A18A_ACTOROFF_CURRENT_NONLEGACY_RUNNER",
        "run_t32_phase03_actoroff_micro_live.py" in actoroff_single_text
        and "run_s4_s5_e9_live_cf2x_formal_matrix.py" not in actoroff_single_text
        and "legacy_e9_runner_used = $false" in actoroff_single_text,
        "actor-off wrapper uses the current E8g micro runner rather than legacy E9",
    )
    check(
        "A18B_ACTOROFF_STRICT_LINEAGE_AUDIT",
        "audit_t32_actoroff_micro_lineage.py" in actoroff_single_text
        and "audit_t32_actoroff_micro_lineage.py" in actoroff_parallel_text
        and "strict CandidateSet-to-route lineage" in actoroff_parallel_text,
        "single and parallel wrappers must fail closed on mechanical route lineage",
    )

    candidate_wrapper = _read_text(ROOT / "scripts" / "run_t32_phase03_candidate_actor_contract.ps1")
    descriptor_wrapper = _read_text(ROOT / "scripts" / "run_t32_phase03_descriptor_causality_gate.ps1")
    for name, text in (("CANDIDATE", candidate_wrapper), ("DESCRIPTOR", descriptor_wrapper)):
        preamble = text.split('$ErrorActionPreference = "Stop"', 1)[0]
        if name == "DESCRIPTOR":
            check(
                "A19_DESCRIPTOR_TRAIN_BINDING_MANDATORY",
                "[Parameter(Mandatory = $true)]" in preamble
                and "$TargetManifestRoot" in preamble
                and "$StaticEligibilityArtifact" in preamble
                and "v4_qd_hypothesis_f1_f3_diag_f2_f6" in text,
                "descriptor wrapper requires explicit G1 train manifest plus passing static eligibility",
            )
        else:
            check(f"A19_{name}_TRAIN_DEFAULT", "train256_openingaware_route_los" in preamble and "202608" not in preamble, name)
        check(f"A20_{name}_VALIDATION_REJECT", 'validation64|blind128' in text and "train256/train_innerdev" in text, name)
        check(f"A21_{name}_PARALLEL_CAP", "ValidateRange(1, 4)" in text, name)
    check("A22_ACTOR_ON_DECISION_CAP_3", "ValidateRange(1, 3)" in candidate_wrapper and "RuntimeRetaskMaxDecisions = 3" in candidate_wrapper, "candidate wrapper")
    check("A23_INITIAL_PARITY_DYNAMIC_TRACE", "initial_same_state_candidate_pool_parity_ok" in candidate_wrapper and "full_episode_candidate_pool_hash_equality_required = $false" in candidate_wrapper and "per_branch_decision_trace_complete_ok" in candidate_wrapper, "candidate wrapper")
    check("A24_TRAIN_WRAPPER_NO_PAPER_PERMISSION", "$paperPermission = $false" in candidate_wrapper and "not_evaluated_by_train_side_wrapper" in candidate_wrapper, "candidate wrapper")

    protocol_module = _read_text(ROOT / "method" / "t32_qd_rl" / "experiment_protocol.py")
    live_runner = _read_text(ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py")
    check("A25_QD_QUALITY_CENTRAL", "QD_QUALITY_VERSION = \"t32_qd_quality_v1\"" in protocol_module and "compute_t32_qd_quality" in protocol_module, "experiment_protocol.py")
    check("A26_LIVE_RUNNER_USES_CENTRAL_QUALITY", "compute_t32_qd_quality(" in live_runner and "10.0 * float(len(confirmed))" not in live_runner, "live runner")
    check("A27_PARTIAL_QD_NOT_FORMAL", '"formal_archive_admission_allowed"' in live_runner and '"diagnostic_qd_score"' in live_runner, "live runner")

    resources = contract.get("resource_contract") or {}
    check("A28_RESOURCE_PARALLEL_CAP", int(resources.get("maximum_parallel_isaac_processes", 0)) == 4, str(resources.get("maximum_parallel_isaac_processes")))
    check("A29_RESOURCE_DECISION_CAPS", int(resources.get("actoroff_collection_runtime_decision_cap", 0)) == 8 and int(resources.get("actor_on_evaluation_runtime_decision_cap", 0)) == 3, str(resources))
    check(
        "A29A_CONFIRMATORY_CAP_SCOPE",
        int(resources.get("confirmatory_evidence_episode_count_preregistered", 0)) == 2032
        and int(resources.get("confirmatory_evidence_episode_cap", 0)) == 2048
        and "does not budget training environment steps" in str(
            resources.get("confirmatory_evidence_episode_cap_scope") or ""
        ),
        str(resources.get("confirmatory_evidence_episode_cap_scope")),
    )
    budget_domains = resources.get("budget_domains") or {}
    check(
        "A29B_UNRESOLVED_RESOURCE_DOMAINS_FAIL_CLOSED",
        set(budget_domains)
        == {
            "training",
            "qd_search_and_correction",
            "external_reproduction",
            "realism_control",
            "storage",
        }
        and all(
            str((domain or {}).get("status")) in {"frozen", "unresolved_fail_closed"}
            for domain in budget_domains.values()
        )
        and str((contract.get("gate_registry") or {}).get("G_RESOURCE_BUDGET_FREEZE", {}).get("current_status"))
        == "blocked_unresolved_budgets",
        str(budget_domains),
    )
    primary_archive = (contract.get("qd_contract") or {}).get("formal_primary_archive") or {}
    sensitivity_archive = (contract.get("qd_contract") or {}).get("train_side_sensitivity_archive") or {}
    check(
        "A29C_PRIMARY_ARCHIVE_BUDGET_AND_AXIS_GATE",
        int(primary_archive.get("dimension", 0)) == 2
        and int(primary_archive.get("bins_per_axis", 0)) == 8
        and int(primary_archive.get("dense_cell_count", 0)) == 64
        and str(primary_archive.get("design_status"))
        == "axis_selection_unresolved_fail_closed"
        and primary_archive.get("archive_measure_indices") is None
        and not bool(primary_archive.get("formal_archive_admission_allowed"))
        and list(sensitivity_archive.get("archive_measure_indices") or []) == [0, 1, 2, 3]
        and not bool(sensitivity_archive.get("formal_archive_admission_allowed")),
        str(primary_archive),
    )
    formal_runner_contract = contract.get("formal_runner_contract") or {}
    legacy_formal_runner = _read_text(
        ROOT / "scripts" / "run_s4_s5_e9_live_cf2x_formal_matrix.py"
    )
    check(
        "A29D_LEGACY_FORMAL_RUNNER_FAILS_CLOSED",
        not bool(formal_runner_contract.get("current_formal_runner_ready", True))
        and not bool(formal_runner_contract.get("legacy_runner_paper_permission_allowed", True))
        and "--allow-legacy-diagnostic-runner" in legacy_formal_runner
        and "CURRENT_FORMAL_EVIDENCE_ALLOWED = False" in legacy_formal_runner
        and "formal_pass = False" in legacy_formal_runner,
        str(formal_runner_contract),
    )
    check("A30_CODESIGN_CAP", int((contract.get("codesign_contract") or {}).get("maximum_rounds_before_freeze_or_downgrade", 0)) == 2, str(contract.get("codesign_contract")))

    plan10 = _read_text(PLAN_DIR / "10_CURRENT_CORRECTION_AND_NEXT_ACTIONS_2026-07-10.md")
    plan15 = _read_text(PLAN_DIR / "15_QDRL_FAMILY_COMBINATION_REALISM_AND_INNOVATION_2026-07-11.md")
    check("A31_PLAN10_HISTORICAL_ONLY", "historical append-only" in plan10.lower() or "历史追加日志" in plan10, "Plan10 header")
    check("A32_PLAN15_PROXY_LANGUAGE", "behavior-pressure" in plan15 and "operationally motivated" in plan15 and "not empirically calibrated" in plan15, "Plan15")

    pitfalls = _read_json(PLAN_DIR / "T32_HISTORICAL_PITFALL_REGISTRY_2026-07-11.json")
    check("A33_PITFALL_REGISTRY_FULL", len(pitfalls.get("root_cause_classes") or []) >= 25, str(len(pitfalls.get("root_cause_classes") or [])))
    check("A34_EXTERNAL_READINESS_EXISTS", (PLAN_DIR / "EXTERNAL_BASELINE_READINESS.json").is_file(), "external readiness artifact")
    check("A35_REALISM_AUDIT_EXISTS", (PLAN_DIR / "REALISM_CALIBRATION_AUDIT.json").is_file(), "realism audit artifact")

    try:
        _read_json(Path(DEFAULT_BEHAVIOR_PRESSURE_CONTRACT_PATH))
        pressure_contract = load_t32_behavior_pressure_contract(DEFAULT_BEHAVIOR_PRESSURE_CONTRACT_PATH)
        check("A36_BEHAVIOR_PRESSURE_CONTRACT_VALID", True, pressure_contract["_contract_path"])
    except Exception as exc:
        pressure_contract = {}
        check("A36_BEHAVIOR_PRESSURE_CONTRACT_VALID", False, repr(exc))
    combinations = pressure_contract.get("combination_registry") or {}
    check(
        "A37_BEHAVIOR_PRESSURE_COMBINATIONS_FROZEN",
        list((combinations.get("qd_hypothesis") or {}).get("hypothesis_axes") or []) == ["f1", "f3"]
        and list((combinations.get("rl_hypothesis") or {}).get("hypothesis_axes") or []) == ["f4", "f5", "f9"]
        and list((combinations.get("hybrid_hypothesis") or {}).get("hypothesis_axes") or [])
        == ["f1", "f3", "f4", "f5", "f9"]
        and list((combinations.get("generator_neutral_control") or {}).get("hypothesis_axes") or []) == []
        and list((combinations.get("hybrid_hypothesis") or {}).get("telemetry_only_axes") or []) == ["f6"],
        str(combinations),
    )
    pressure_audit_path = PLAN_DIR / "BEHAVIOR_PRESSURE_CONTRACT_AUDIT.json"
    pressure_audit = _read_json(pressure_audit_path) if pressure_audit_path.is_file() else {}
    check(
        "A38_BEHAVIOR_PRESSURE_AUDIT_PASS",
        bool(pressure_audit.get("passed")) and int(pressure_audit.get("error_count", -1)) == 0,
        str(pressure_audit_path),
    )

    registry_path = _resolve(str(authority.get("experiment_registry") or ""))
    try:
        # EXPERIMENT_REGISTRY.yaml deliberately uses JSON syntax, which is valid
        # YAML 1.2 and keeps this audit dependency-free.
        registry = _read_json(registry_path)
        check("A39_EXPERIMENT_REGISTRY_VALID", True, str(registry_path))
    except Exception as exc:  # fail-closed authority audit
        registry = {}
        check("A39_EXPERIMENT_REGISTRY_VALID", False, repr(exc))
    registry_authority = registry.get("authority") or {}
    registry_machine = registry_authority.get("machine_contract") or {}
    registry_pressure = registry_authority.get("behavior_pressure_contract") or {}
    registry_descriptor_blocker = registry_authority.get("descriptor_formal_control_blocker") or {}
    pressure_path = _resolve(str(authority.get("behavior_pressure_contract") or ""))
    check(
        "A40_REGISTRY_MACHINE_CONTRACT_HASH",
        str(registry_machine.get("sha256")) == str(contract.get("_contract_sha256")),
        f"registry={registry_machine.get('sha256')} current={contract.get('_contract_sha256')}",
    )
    check(
        "A41_REGISTRY_BEHAVIOR_PRESSURE_HASH",
        pressure_path.is_file() and str(registry_pressure.get("sha256")) == _sha(pressure_path),
        f"registry={registry_pressure.get('sha256')} path={pressure_path}",
    )
    descriptor_blocker_path = (
        PLAN_DIR / "T32_DESCRIPTOR_FORMAL_CONTROL_MATRIX_BLOCKER_2026-07-11.json"
    )
    descriptor_blocker = (
        _read_json(descriptor_blocker_path) if descriptor_blocker_path.is_file() else {}
    )
    registry_descriptor_matrix = registry.get("descriptor_formal_control_matrix") or {}
    check(
        "A41B_REGISTRY_DESCRIPTOR_CONTROL_BLOCKER_HASH",
        descriptor_blocker_path.is_file()
        and str(registry_descriptor_blocker.get("sha256")) == _sha(descriptor_blocker_path),
        f"registry={registry_descriptor_blocker.get('sha256')} path={descriptor_blocker_path}",
    )
    check(
        "A41C_DESCRIPTOR_FORMAL_MATRIX_FAIL_CLOSED",
        str(descriptor_blocker.get("status"))
        == "blocked_pending_v2_preregistration_and_resource_reallocation"
        and int(
            ((descriptor_blocker.get("minimum_control_matrix_v2") or {}).get(
                "minimum_complete_row_count", 0
            ))
        )
        == 300
        and int(registry_descriptor_matrix.get("legacy_row_count", 0)) == 192
        and int(registry_descriptor_matrix.get("minimum_complete_row_count_v2", 0)) == 300
        and registry_descriptor_matrix.get("formal_descriptor_execution_allowed") is False,
        str(registry_descriptor_matrix),
    )
    preregistration = contract.get("preregistration_contract") or {}
    registry_study = registry.get("study") or {}
    check(
        "A42_REGISTRY_CODESIGN_ROUND_BOUND",
        int(registry_study.get("codesign_round_index", -1))
        == int(preregistration.get("codesign_round_index", -2))
        and int(registry_study.get("maximum_codesign_rounds", 0))
        == int(preregistration.get("maximum_codesign_rounds", 0))
        and 0 < int(registry_study.get("codesign_round_index", 0))
        <= int(registry_study.get("maximum_codesign_rounds", 0)),
        f"registry={registry_study} contract={preregistration}",
    )

    runtime_path = _resolve(str(authority.get("runtime_behavior_pressure_readiness") or ""))
    runtime_readiness = _read_json(runtime_path) if runtime_path.is_file() else {}
    runtime_sources = runtime_readiness.get("source_readiness") or {}
    pressure_axes = pressure_contract.get("axes") or {}
    f9_axis = pressure_axes.get("f9") or {}
    f9_contract_version = str(f9_axis.get("post_build_detector_version") or "")
    candidate_builder = _read_text(ROOT / "scripts" / "build_t32_candidate_action_dataset.py")
    contracts_module = _read_text(ROOT / "method" / "t32_qd_rl" / "contracts.py")
    check(
        "A43_F9_IMPLEMENTATION_VERSION_BOUND",
        f9_contract_version == "f9_public_state_ambiguity_pair_detector_v2"
        and f9_contract_version in contracts_module
        and "F9_PUBLIC_STATE_DETECTOR_VERSION" in candidate_builder
        and "def _annotate_f9_public_state_ambiguity_pairs" in candidate_builder
        and not bool(f9_axis.get("candidate_membership_changed", True))
        and not bool(f9_axis.get("actor_feature_included", True))
        and str((runtime_sources.get("f9") or {}).get("source_status"))
        == "post_build_public_state_ambiguity_pair_detector_v2_ready",
        f"contract={f9_contract_version} runtime={runtime_sources.get('f9')}",
    )
    check(
        "A44_RUNTIME_READINESS_AUDIT_HEALTHY",
        bool(runtime_readiness.get("passed"))
        and int(runtime_readiness.get("error_count", -1)) == 0
        and int(runtime_readiness.get("row_count", -1)) >= 0
        and bool(runtime_readiness.get("synthetic_smoke_passed"))
        and str(runtime_readiness.get("machine_contract_sha256"))
        == str(contract.get("_contract_sha256"))
        and str(runtime_readiness.get("behavior_pressure_contract_sha256"))
        == str(pressure_contract.get("_contract_sha256")),
        str(runtime_path),
    )
    check(
        "A45_RUNTIME_READINESS_IS_NOT_MECHANISM_PERMISSION",
        not bool((combinations.get("qd_hypothesis") or {}).get("actoroff_micro_probe_allowed"))
        and bool((combinations.get("rl_hypothesis") or {}).get("actoroff_micro_probe_allowed"))
        and bool((combinations.get("hybrid_hypothesis") or {}).get("actoroff_micro_probe_allowed"))
        and not bool(
            (combinations.get("frozen_v2b_control") or {}).get("actoroff_micro_probe_allowed")
        )
        and any("not scientific mechanism evidence" in str(item).lower() for item in runtime_readiness.get("claim_boundary") or []),
        "Bounded micro-probe permission is separate from paired runtime/oracle mechanism evidence",
    )
    frozen_code = registry.get("frozen_code") or {}
    frozen_code_ok = True
    frozen_code_evidence: list[str] = []
    required_frozen_code = {
        "generator",
        "static_profile_runner",
        "sarenv_neutral_source_builder",
        "actoroff_job_manifest_builder",
        "actoroff_collection_wrapper",
        "actoroff_parallel_wrapper",
        "actoroff_micro_live_runner",
        "actoroff_micro_parallel_runner",
        "actoroff_lineage_auditor",
        "c2_job_manifest_builder",
        "c2_live_runner",
        "c2_parallel_runner",
        "c2_micro_auditor",
        "c2a_f9_diagnostic_annotator",
        "c2b_slate_builder",
        "c2b_slate_live_runner",
        "c2b_slate_parallel_runner",
        "c2b_slate_auditor",
        "c2b_slate_contract_smoke",
        "runtime_live_runner",
        "candidate_action_builder",
        "descriptor_causality_smoke_auditor",
        "descriptor_auditor_route_cells_smoke",
        "runtime_pressure_audit",
        "formal_matrix_runner",
        "external_interface_smoke",
    }
    if set(frozen_code) != required_frozen_code:
        frozen_code_ok = False
        frozen_code_evidence.append(
            f"registered keys={sorted(frozen_code)} expected={sorted(required_frozen_code)}"
        )
    for code_name, row_any in frozen_code.items():
        row = row_any or {}
        code_path = _resolve(str(row.get("path") or ""))
        actual_hash = _sha(code_path) if code_path.is_file() else None
        row_ok = code_path.is_file() and str(row.get("sha256")) == str(actual_hash)
        frozen_code_ok = frozen_code_ok and row_ok
        frozen_code_evidence.append(
            f"{code_name}: path={code_path} registered={row.get('sha256')} actual={actual_hash}"
        )
    check(
        "A46_REGISTRY_FROZEN_CODE_HASHES",
        frozen_code_ok,
        "; ".join(frozen_code_evidence),
    )
    f2_audit_path = PLAN_DIR / "F2_OPENING_DIAGNOSTIC_SOURCE_AUDIT.json"
    f2_audit = _read_json(f2_audit_path) if f2_audit_path.is_file() else {}
    check(
        "A47_F2_DIAGNOSTIC_SOURCE_WIRING",
        bool(f2_audit.get("passed"))
        and bool(f2_audit.get("diagnostic_source_ready"))
        and not bool(f2_audit.get("validated_opening_contribution_ready"))
        and int(f2_audit.get("f2_tag_threshold_count", 0)) > 0,
        str(f2_audit_path),
    )
    sarenv_source_path = PLAN_DIR / "T32_SARENV_NEUTRAL_SOURCE_CONTROL_2026-07-11.json"
    sarenv_source = _read_json(sarenv_source_path) if sarenv_source_path.is_file() else {}
    realism_audit_path = PLAN_DIR / "REALISM_CALIBRATION_AUDIT.json"
    realism_audit = _read_json(realism_audit_path) if realism_audit_path.is_file() else {}
    pending_realism = sarenv_source.get("promotion_evidence") or {}
    check(
        "A48_SARENV_SOURCE_READY_REALISM_STILL_BLOCKED",
        bool((sarenv_source.get("source_adapter_readiness") or {}).get("ready"))
        and bool((sarenv_source.get("dataset_integrity") or {}).get("passed"))
        and all(value is False for value in pending_realism.values())
        and bool(realism_audit.get("source_adapter_ready"))
        and not bool(realism_audit.get("validated_realism_claim_ready")),
        f"source={sarenv_source_path}; audit={realism_audit_path}",
    )
    actoroff_job_contract = contract.get("actoroff_job_contract") or {}
    actoroff_job_builder = _read_text(
        ROOT / "scripts" / "build_t32_actoroff_micro_job_manifest.py"
    )
    check(
        "A49_ACTOROFF_JOB_MANIFEST_FAIL_CLOSED",
        str(actoroff_job_contract.get("schema"))
        == "md_qd_swarm_t32_actoroff_micro_job_v1"
        and str(actoroff_job_contract.get("wrapper_scientific_parameter_source"))
        == "mandatory JobManifest only"
        and set(actoroff_job_contract.get("required_decision_contexts") or [])
        == {"route_start", "runtime_retask", "post_confirm"}
        and str(actoroff_job_contract.get("post_confirm_missing_actor_policy"))
        == "fail_closed"
        and "actoroff_micro_probe_allowed" in actoroff_job_builder
        and "_runtime_readiness_errors" in actoroff_job_builder
        and "machine contract hash is stale" in actoroff_job_builder
        and "behavior-pressure contract hash is stale" in actoroff_job_builder
        and "is not source_ready" in actoroff_job_builder
        and int((contract.get("resource_contract") or {}).get("actoroff_micro_row_cap", 0)) == 8
        and "validation64" in actoroff_job_builder
        and "blind128" in actoroff_job_builder
        and "payload_sha256" in actoroff_job_builder
        and "post_confirm_missing_actor_policy must be fail_closed" in actoroff_job_builder,
        "JobManifest binds contracts, eligibility, split, seeds, budgets, checkpoints and all decision contexts",
    )
    c2a_annotation_path = (
        ROOT
        / "paper_notes"
        / "t32_phase03_forced_oracle_hybrid_lineagefix4_20260711"
        / "c2a_f9_diagnostic_gate.json"
    )
    c2a_annotation = _read_json(c2a_annotation_path) if c2a_annotation_path.is_file() else {}
    c2a_sources = c2a_annotation.get("sources") or {}
    c2a_sources_valid = all(
        _resolve(str((row or {}).get("path") or "")).is_file()
        and str((row or {}).get("sha256") or "")
        == _sha(_resolve(str((row or {}).get("path") or "")))
        for row in c2a_sources.values()
        if isinstance(row, dict)
    )
    c2a_gate = dict((contract.get("gate_registry") or {}).get("G_C2A_F9_DIAGNOSTIC") or {})
    check(
        "A49A_C2A_HISTORICAL_F9_DIAGNOSTIC_NO_UNLOCK",
        str(c2a_annotation.get("schema"))
        == "md_qd_swarm_t32_c2a_f9_diagnostic_annotation_v1"
        and str(c2a_annotation.get("gate_status")) == "diagnostic_annotation_complete_no_unlock"
        and bool(c2a_annotation.get("diagnostic_only"))
        and c2a_annotation.get("unlocks") is None
        and not bool(c2a_annotation.get("retrain_permission"))
        and not bool(c2a_annotation.get("headroom_estimand_evaluable"))
        and str(c2a_annotation.get("execution_status"))
        == "partial_execution_invalidated_by_source_runner_version_change"
        and int((c2a_annotation.get("execution_counts") or {}).get("stale_source_runner_rows", 0))
        == 3
        and c2a_sources_valid
        and str(c2a_gate.get("unlocks")) == "none",
        f"annotation={c2a_annotation_path}; c2a_gate={c2a_gate}",
    )
    c2b_micro_study = dict(contract.get("c2b_slate_micro_study") or {})
    registry_c2b_micro_study = dict(registry.get("registered_c2b_slate_micro_study") or {})
    expected_c2b_seeds = [2026079252, 2026079253, 2026079254, 2026079255]
    expected_c2b_cells = {"G0T1": "rl_hypothesis", "G1T1": "hybrid_hypothesis"}
    c2b_cells = dict(c2b_micro_study.get("scenario_cells") or {})
    c2b_study_ok = (
        str(c2b_micro_study.get("schema"))
        == "md_qd_swarm_t32_c2b_slate_micro_preregistration_v1"
        and str(c2b_micro_study.get("study_id"))
        == "t32_c2b_slate_micro_train_innerdev9252_9255_20260711"
        and str(c2b_micro_study.get("status"))
        == "preregistered_pending_fresh_actoroff_source_artifacts"
        and list(c2b_micro_study.get("base_seed_block") or []) == expected_c2b_seeds
        and bool(c2b_micro_study.get("shared_base_seed_block_required"))
        and list(c2b_micro_study.get("required_scenario_cells") or []) == ["G0T1", "G1T1"]
        and int(c2b_micro_study.get("jobs_per_scenario", 0)) == 4
        and int(c2b_micro_study.get("job_count", 0)) == 8
        and int(c2b_micro_study.get("live_action_row_count", 0)) == 32
        and str(c2b_micro_study.get("decision_context")) == "runtime_retask"
        and int(c2b_micro_study.get("decision_update_index", -1)) == 24
        and str(c2b_micro_study.get("decision_timing_selection_rule"))
        == "fixed_first_scheduled_runtime_retask_u24_v1"
        and str(c2b_micro_study.get("required_actoroff_trace_schema"))
        == "per_decision_full_replay_binding_v2"
        and set(c2b_cells) == set(expected_c2b_cells)
        and all(
            str((c2b_cells.get(cell) or {}).get("combination_id")) == combination
            and list((c2b_cells.get(cell) or {}).get("base_seeds") or []) == expected_c2b_seeds
            and str((c2b_cells.get(cell) or {}).get("profile_id"))
            == str((combinations.get(combination) or {}).get("profile_id"))
            for cell, combination in expected_c2b_cells.items()
        )
        and registry_c2b_micro_study == c2b_micro_study
    )
    check(
        "A49B_C2B_MICRO_STUDY_SEED_AND_TIMING_PREREGISTERED",
        c2b_study_ok,
        json.dumps(c2b_micro_study, sort_keys=True),
    )
    c2b_micro_gate = dict((contract.get("gate_registry") or {}).get("G_C2B_SLATE_MICRO") or {})
    c2b_confirmatory_gate = dict(
        (contract.get("gate_registry") or {}).get("G_C2B_SLATE_CONFIRMATORY") or {}
    )
    c2b_builder_source = _read_text(ROOT / "scripts" / "build_t32_c2b_slate_job_manifest.py")
    c2b_auditor_source = _read_text(ROOT / "scripts" / "audit_t32_c2b_slate_oracle.py")
    c2b_smoke_source = _read_text(ROOT / "scripts" / "smoke_t32_c2b_slate_contract.py")
    check(
        "A49C_C2B_USEFUL_SLATE_GATES_SEPARATE_FROM_F9_NEGATIVE",
        list(c2b_micro_gate.get("required_scenario_cells") or []) == ["G0T1", "G1T1"]
        and int(c2b_micro_gate.get("minimum_seeds_per_scenario", 0)) == 4
        and str(c2b_micro_gate.get("unlocks")) == "C2B_12_seed_confirmatory_oracle_only"
        and list(c2b_confirmatory_gate.get("required_scenario_cells") or []) == ["G0T1", "G1T1"]
        and int(c2b_confirmatory_gate.get("minimum_seeds_per_scenario", 0)) == 12
        and str(c2b_confirmatory_gate.get("unlocks")) == "C3_return_supervised_training"
        and "exclude f9_tempting_hard_negative" in str(c2b_micro_gate.get("headroom_estimand"))
        and "def registered_micro_study" in c2b_builder_source
        and "study-id must match the frozen C2b micro preregistration" in c2b_builder_source
        and "requires exactly one complete U" in c2b_builder_source
        and "def require_current_actoroff_runner" in c2b_builder_source
        and "source actor-off result was produced by a stale runner" in c2b_builder_source
        and "USEFUL_ROLES" in c2b_auditor_source
        and "f9_tempting_hard_negative" in c2b_auditor_source,
        "C2b headroom is a useful-slate maximum; the F9 hard negative remains diagnostic.",
    )
    check(
        "A49D_C2B_CONTRACT_SMOKE_COVERS_U24_LINEAGE_AND_NO_EARLY_STOP",
        "frozen_u24" in c2b_smoke_source
        and "trace_report_crosscheck" in c2b_smoke_source
        and "no_early_stop_execution_config" in c2b_smoke_source
        and "missing_safety_not_accepted" in c2b_smoke_source,
        "C2b smoke asserts the frozen U24 stratum, per-decision lineage, stale actor-off rejection, no early stop and strict safety handling.",
    )
    confirmatory_auditor_source = _read_text(
        ROOT / "scripts" / "audit_t32_c2b_confirmatory_oracle.py"
    )
    c3_evidence_builder_source = _read_text(
        ROOT / "scripts" / "build_t32_c3_training_evidence_manifest.py"
    )
    c3_wrapper_source = _read_text(
        ROOT / "scripts" / "run_t32_phase03_return_supervised_retrain.ps1"
    )
    status_updater_source = _read_text(ROOT / "scripts" / "update_t32_current_status.py")
    check(
        "A49E_C2B_CONFIRMATORY_TO_C3_DATA_CONTRACT_ONLY",
        '"schema": "md_qd_swarm_t32_c2b_confirmatory_oracle_gate_v1"'
        in confirmatory_auditor_source
        and '"unlocks": "C3_RETURN_SUPERVISED_DATA_CONTRACT_STUDY_ONLY"'
        in confirmatory_auditor_source
        and '"retrain_permission": False' in confirmatory_auditor_source
        and 'C2B_SCHEMA = "md_qd_swarm_t32_c2b_confirmatory_oracle_gate_v1"'
        in c3_evidence_builder_source
        and 'C2B_CONFIRMATORY_UNLOCK = "C3_RETURN_SUPERVISED_DATA_CONTRACT_STUDY_ONLY"'
        in c3_evidence_builder_source
        and 'pass_c3_training_evidence_contract' in c3_evidence_builder_source
        and 'md_qd_swarm_t32_c2b_confirmatory_oracle_gate_v1' in c3_wrapper_source
        and 'C3_RETURN_SUPERVISED_DATA_CONTRACT_STUDY_ONLY' in c3_wrapper_source
        and 'md_qd_swarm_t32_c2b_confirmatory_oracle_gate_v1' in status_updater_source
        and 'C3_RETURN_SUPERVISED_DATA_CONTRACT_STUDY_ONLY' in status_updater_source,
        "Confirmatory headroom only unlocks a separate C3 evidence contract; it never directly grants retraining.",
    )
    external_interface_path = (
        PLAN_DIR / "T32_EXTERNAL_BASELINE_INTERFACE_SMOKE_2026-07-11.json"
    )
    external_interface = (
        _read_json(external_interface_path) if external_interface_path.is_file() else {}
    )
    external_counts = external_interface.get("counts") or {}
    external_readiness_path = (
        ROOT
        / "paper_notes"
        / "t32_external_baseline_readiness_20260711e"
        / "external_baseline_readiness.json"
    )
    external_readiness = (
        _read_json(external_readiness_path) if external_readiness_path.is_file() else {}
    )
    external_status_source = status_sources.get("external_baseline_readiness") or {}
    external_status_path = _resolve(str(external_status_source.get("path") or ""))
    check(
        "A50_EXTERNAL_INTERFACE_READY_FORMAL_STILL_BLOCKED",
        int(external_counts.get("interface_smoke_ready", -1)) == 2
        and int(external_counts.get("executable_model_smoke_ready", -1)) == 0
        and int(external_counts.get("adapter_implementation_present", -1)) == 0
        and int(external_counts.get("formal_ready", -1)) == 0
        and str(external_readiness.get("schema"))
        == "md_qd_swarm_t32_external_baseline_readiness_v3"
        and int(external_readiness.get("interface_smoke_ready_method_count", -1)) == 2
        and int(external_readiness.get("model_cpu_preflight_ready_method_count", -1)) == 1
        and int(external_readiness.get("external_t32_bridge_ready_method_count", -1)) == 0
        and int(external_readiness.get("executable_t32_adapter_smoke_ready_method_count", -1)) == 0
        and int(external_readiness.get("native_reproduction_ready_method_count", -1)) == 0
        and int(external_readiness.get("neutral_control_interface_smoke_ready_method_count", -1)) == 1
        and int(external_readiness.get("formal_ready_method_count", -1)) == 0,
        f"interface={external_interface_path}; readiness={external_readiness_path}; "
        f"status_source={external_status_path}",
    )
    check(
        "A50A_EXTERNAL_READINESS_STATUS_BINDS_LATEST_AUDIT",
        external_status_path.resolve() == external_readiness_path.resolve()
        and external_readiness_path.is_file()
        and str(external_status_source.get("sha256") or "")
        == _sha(external_readiness_path),
        f"expected={external_readiness_path}; status={external_status_source}",
    )
    contact_calibration_path = (
        ROOT
        / "paper_notes"
        / "t32_contact_provenance_calibration_20260711"
        / "contact_provenance_calibration_summary.json"
    )
    contact_calibration = (
        _read_json(contact_calibration_path) if contact_calibration_path.is_file() else {}
    )
    contact_status_source = status_sources.get("contact_provenance_calibration_suite") or {}
    contact_status_path = _resolve(str(contact_status_source.get("path") or ""))
    contact_authority = dict(
        ((status.get("c2_oracle_authority") or {}).get("contact_provenance_calibration") or {})
    )
    contact_r7_path = (
        ROOT
        / "paper_notes"
        / "t32_c2b_contact_exact_diagnostic_20260711_r7_collider_classes"
        / "diagnostic_summary.json"
    )
    contact_r7 = _read_json(contact_r7_path) if contact_r7_path.is_file() else {}
    contact_r7_source = status_sources.get("contact_exact_r7_collider_class_diagnostic") or {}
    contact_r7_source_path = _resolve(str(contact_r7_source.get("path") or ""))
    contact_r7_provenance_ok = True
    contact_r7_provenance_count = 0
    for row in contact_r7.get("rows") or []:
        provenance_path = Path(str(row.get("provenance_path") or ""))
        if not provenance_path.is_file():
            contact_r7_provenance_ok = False
            continue
        provenance = _read_json(provenance_path)
        first = provenance.get("first_hard_contact") or {}
        details = first.get("aggregate_force_details") or {}
        inventory = provenance.get("collision_inventory") or {}
        static_filter = details.get("static_scene_filter") or {}
        robot_filter = details.get("robot_collider_filter") or {}
        nonstatic_filter = details.get("nonstatic_world_filter") or {}
        row_ok = (
            provenance.get("original_e8g_runner_unchanged") is True
            and float(provenance.get("hard_contact_threshold_n") or -1.0) == 0.2
            and static_filter.get("mount_error") is None
            and robot_filter.get("mount_error") is None
            and nonstatic_filter.get("mount_error") is None
            and float(static_filter.get("max_filtered_normal_force_n") or 0.0) == 0.0
            and float(robot_filter.get("max_filtered_normal_force_n") or 0.0) == 0.0
            and not bool(nonstatic_filter.get("filtered_contact_detected"))
            and len(inventory.get("other_world_collision_prim_paths") or []) == 0
            and len(first.get("physx_contact_events") or []) == 0
            and float(first.get("aggregate_max_net_force_n") or 0.0) > 0.2
        )
        contact_r7_provenance_ok = contact_r7_provenance_ok and row_ok
        contact_r7_provenance_count += 1
    check(
        "A50B_CONTACT_CALIBRATION_DIAGNOSTIC_ONLY_NO_UNLOCK",
        contact_status_path.resolve() == contact_calibration_path.resolve()
        and contact_calibration_path.is_file()
        and str(contact_status_source.get("sha256") or "") == _sha(contact_calibration_path)
        and str(contact_calibration.get("gate_status"))
        == "pass_contact_provenance_calibration_suite"
        and bool(contact_calibration.get("diagnostic_only"))
        and not bool(contact_calibration.get("training_or_oracle_permission"))
        and not bool(contact_calibration.get("c2b_retry"))
        and not bool(contact_calibration.get("c2b_gate_changed"))
        and contact_r7_source_path.resolve() == contact_r7_path.resolve()
        and contact_r7_path.is_file()
        and str(contact_r7_source.get("sha256") or "") == _sha(contact_r7_path)
        and contact_r7_provenance_count == 2
        and contact_r7_provenance_ok
        and contact_r7.get("original_e8g_runner_unchanged") is True
        and float(contact_r7.get("hard_contact_threshold_n") or -1.0) == 0.2
        and not bool(contact_r7.get("c2b_retry"))
        and not bool(contact_r7.get("training_or_oracle_permission"))
        and str(contact_authority.get("status"))
        == "pass_diagnostic_calibration_exact_counterpart_unresolved"
        and str(contact_authority.get("unlocks"))
        == "exact_failing_seed_instrumented_diagnostic_replay_only"
        and not bool(contact_authority.get("retrain_permission"))
        and not bool(contact_authority.get("oracle_permission")),
        (
            f"calibration={contact_calibration_path}; r7={contact_r7_path}; "
            f"r7_provenance_ok={contact_r7_provenance_ok}; "
            f"r7_provenance_count={contact_r7_provenance_count}; status={contact_authority}"
        ),
    )

    status_output_paths = {
        _resolve(str(authority.get("current_status_json") or "")).resolve(),
        _resolve(str(authority.get("current_status_markdown") or "")).resolve(),
    }
    registry_dependency_paths = {
        _resolve(str((row or {}).get("path") or "")).resolve()
        for row in [
            registry_machine,
            registry_pressure,
            *((registry.get("frozen_code") or {}).values()),
        ]
        if isinstance(row, dict) and str(row.get("path") or "").strip()
    }
    registry_output_path = registry_path.resolve()
    status_source_paths = {
        _resolve(str((row or {}).get("path") or "")).resolve()
        for row in status_sources.values()
        if isinstance(row, dict) and str(row.get("path") or "").strip()
    }
    registry_updater_source = _read_text(
        ROOT / "scripts" / "update_t32_experiment_registry.py"
    )
    status_updater_source = _read_text(ROOT / "scripts" / "update_t32_current_status.py")
    static_cycle_guards_ok = (
        "Registry must not depend on generated CURRENT_STATUS" in registry_updater_source
        and "Registry dependency cycle" in registry_updater_source
        and "CURRENT_STATUS dependency cycle: experiment_registry points to status output"
        in status_updater_source
        and '"experiment_registry": _source(' in status_updater_source
    )
    dependency_graph_ok = (
        registry_output_path not in registry_dependency_paths
        and not (status_output_paths & registry_dependency_paths)
        and static_cycle_guards_ok
    )
    # A03/A04 independently validate the generated status and all recorded
    # source hashes.  A51 audits the dependency graph encoded by the two
    # generators, so a stale/broken CURRENT_STATUS cannot create a cascade that
    # obscures whether the graph itself is cyclic.
    check(
        "A51_AUTHORITY_DEPENDENCY_DAG",
        dependency_graph_ok,
        (
            "machine/behavior/code -> EXPERIMENT_REGISTRY -> CURRENT_STATUS; updater cycle guards are present; "
            f"status_sources_available={bool(status_sources)}"
        ),
    )
    try:
        qd_archive_audit = run_qd_archive_audit()
        qd_archive_audit_ok = bool(qd_archive_audit.get("passed")) and int(
            qd_archive_audit.get("error_count", -1)
        ) == 0
        qd_archive_evidence = json.dumps(
            {
                "passed": qd_archive_audit.get("passed"),
                "error_count": qd_archive_audit.get("error_count"),
            },
            sort_keys=True,
        )
    except Exception as exc:
        qd_archive_audit_ok = False
        qd_archive_evidence = repr(exc)
    check(
        "A52_QD_ARCHIVE_FORMAL_SCORE_FAILS_CLOSED",
        qd_archive_audit_ok,
        qd_archive_evidence,
    )

    error_count = sum(1 for item in checks if not item["passed"] and item["severity"] == "error")
    warning_count = sum(1 for item in checks if not item["passed"] and item["severity"] == "warning")
    report = {
        "schema": "md_qd_swarm_t32_active_contract_audit_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "machine_contract_sha256": contract.get("_contract_sha256"),
        "check_count": len(checks),
        "error_count": error_count,
        "warning_count": warning_count,
        "passed": error_count == 0,
        "checks": checks,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(output, _strict_json_text(report))
    print(json.dumps({"output": str(output), "check_count": len(checks), "error_count": error_count, "warning_count": warning_count, "passed": report["passed"]}, indent=2))
    return 0 if error_count == 0 or args.no_fail else 1


if __name__ == "__main__":
    raise SystemExit(main())
