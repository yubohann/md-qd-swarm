"""Audit watchdog-bound fresh G0/G1 static targets before descriptor smoke."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from audit_t32_descriptor_static_binding import (
    MAX_G0_G1_MEAN_TARGET_JACCARD,
    _audit_batch,
    _check_holdout_record,
    _jaccard,
)
from build_t32_descriptor_static_binding_job_manifest_v2 import (
    ATTEMPT_PROMOTION_SCHEMA,
    BATCH_TIMEOUT_SEC,
    attempt_artifact_paths,
    directory_tree_record,
    validate_job_manifest,
    verify_static_binding_v2_code_hashes,
)
from run_t32_descriptor_static_binding_v2 import SUMMARY_SCHEMA
from t32_descriptor_causality_contract import ContractError, file_sha256, load_json, resolve_repo_path, write_json


GATE_SCHEMA = "md_qd_swarm_t32_descriptor_static_binding_gate_v2"
PASS_STATUS = "pass_fresh_train_innerdev_gxt_static_binding_v2"
FAIL_STATUS = "fail_or_incomplete_fresh_train_innerdev_gxt_static_binding_v2"
RUNNER_PATH = Path(__file__).with_name("run_t32_descriptor_static_binding_v2.py")


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _artifact_record(path: Path) -> dict[str, str]:
    return {"path": str(path), "sha256": file_sha256(path)}


def _immutable_write_gate(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise ContractError(f"Refusing to overwrite immutable fresh-static v2 gate: {path}")
    write_json(path, payload)


def _verify_promoted_file(recorded: object, expected_path: str, *, label: str) -> None:
    if not isinstance(recorded, dict):
        raise ContractError(f"{label} promotion artifact record is malformed")
    actual = resolve_repo_path(expected_path)
    recorded_path = resolve_repo_path(str(recorded.get("path") or ""))
    if not actual.is_file() or recorded_path.resolve() != actual.resolve():
        raise ContractError(f"{label} promotion artifact path is stale")
    if str(recorded.get("sha256") or "").lower() != file_sha256(actual).lower():
        raise ContractError(f"{label} promotion artifact hash is stale")


def _load_promotion(manifest_path: Path, manifest: dict[str, Any], job: dict[str, Any]) -> dict[str, Any]:
    path = manifest_path.parent / "batch_promotions" / f"{job['job_id']}.json"
    if not path.is_file():
        raise ContractError(f"Missing immutable attempt promotion for {job['job_id']}: {path}")
    promotion = load_json(path)
    if str(promotion.get("schema") or "") != ATTEMPT_PROMOTION_SCHEMA:
        raise ContractError(f"{job['job_id']} promotion schema is invalid")
    if str(promotion.get("job_manifest_sha256") or "").lower() != file_sha256(manifest_path).lower():
        raise ContractError(f"{job['job_id']} promotion manifest hash is stale")
    if str(promotion.get("job_manifest_payload_sha256") or "") != str(manifest.get("payload_sha256") or ""):
        raise ContractError(f"{job['job_id']} promotion manifest payload is stale")
    if str(promotion.get("job_id") or "") != str(job["job_id"]):
        raise ContractError(f"{job['job_id']} promotion job binding is invalid")
    if str(promotion.get("geometry_level") or "") != str(job["geometry_level"]):
        raise ContractError(f"{job['job_id']} promotion geometry binding is invalid")
    if str(promotion.get("canonical_tag") or "") != str(job["canonical_tag"]):
        raise ContractError(f"{job['job_id']} promotion canonical tag is invalid")
    attempt = int(promotion.get("attempt", 0))
    if attempt not in (1, 2):
        raise ContractError(f"{job['job_id']} promotion attempt is invalid")
    expected_artifacts = attempt_artifact_paths(job, attempt)
    artifacts = promotion.get("attempt_artifacts")
    if not isinstance(artifacts, dict) or artifacts != expected_artifacts:
        raise ContractError(f"{job['job_id']} promotion attempt artifact paths are invalid")
    expected_tag = str(Path(expected_artifacts["batch_summary"]).parent.name).replace(
        "plan02_selected_family_batch_", ""
    )
    if str(promotion.get("attempt_tag") or "") != expected_tag:
        raise ContractError(f"{job['job_id']} promotion attempt tag is invalid")
    if str(promotion.get("promotion_status") or "") != "promoted_immutable_attempt_pointer":
        raise ContractError(f"{job['job_id']} promotion status is invalid")
    if bool(promotion.get("canonical_outputs_materialized")):
        raise ContractError(f"{job['job_id']} promotion must not materialize mutable canonical outputs")
    records = promotion.get("artifact_records")
    if not isinstance(records, dict):
        raise ContractError(f"{job['job_id']} promotion lacks artifact records")
    for key, expected_path in expected_artifacts.items():
        if key == "target_manifest_root":
            continue
        _verify_promoted_file(records.get(key), expected_path, label=f"{job['job_id']}:{key}")
    tree = promotion.get("target_manifest_tree")
    if not isinstance(tree, dict):
        raise ContractError(f"{job['job_id']} promotion lacks target-tree provenance")
    current_tree = directory_tree_record(resolve_repo_path(expected_artifacts["target_manifest_root"]))
    if tree != current_tree:
        raise ContractError(f"{job['job_id']} promoted target tree is stale")
    return {
        "path": path,
        "sha256": file_sha256(path),
        "promotion": promotion,
        "attempt_artifacts": expected_artifacts,
    }


def _execution_errors(
    summary_path: Path, manifest_path: Path, manifest: dict[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    if not summary_path.is_file():
        return {}, ["execution_summary_missing"]
    summary = load_json(summary_path)
    if str(summary.get("schema") or "") != SUMMARY_SCHEMA:
        errors.append("execution_summary_schema_invalid")
    if str(summary.get("job_manifest_sha256") or "") != file_sha256(manifest_path):
        errors.append("execution_summary_manifest_hash_stale")
    if str(summary.get("job_manifest_payload_sha256") or "") != str(manifest.get("payload_sha256") or ""):
        errors.append("execution_summary_manifest_payload_hash_stale")
    if str(summary.get("runner_sha256") or "") != file_sha256(RUNNER_PATH):
        errors.append("execution_summary_runner_hash_stale")
    if int(summary.get("batch_timeout_sec", 0)) != BATCH_TIMEOUT_SEC:
        errors.append("execution_summary_timeout_contract_invalid")
    expected_jobs = {str(job["job_id"]) for job in manifest["batch_jobs"]}
    final = [dict(row) for row in summary.get("final_records") or [] if isinstance(row, dict)]
    final_by_id = {str(row.get("job_id") or ""): row for row in final}
    if set(final_by_id) != expected_jobs or len(final) != len(expected_jobs):
        errors.append("execution_summary_final_job_set_invalid")
    for job_id in sorted(expected_jobs):
        row = final_by_id.get(job_id) or {}
        if str(row.get("status") or "") != "completed_and_promoted" or int(row.get("returncode", -1)) != 0:
            errors.append(f"{job_id}:final_execution_failed")
        if bool(row.get("timed_out")):
            errors.append(f"{job_id}:final_execution_timed_out")
        if int(row.get("batch_timeout_sec", 0)) != BATCH_TIMEOUT_SEC:
            errors.append(f"{job_id}:final_timeout_contract_invalid")
        if int(row.get("attempt", 0)) not in (1, 2):
            errors.append(f"{job_id}:final_attempt_count_invalid")
        if not isinstance(row.get("promotion"), dict):
            errors.append(f"{job_id}:final_attempt_promotion_missing")
    if int(summary.get("execution_failure_count", -1)) != 0:
        errors.append("execution_summary_reports_final_failure")
    return summary, errors


def audit_manifest(
    manifest_path: Path,
    *,
    execution_summary_path: Path | None = None,
    write_gate: bool = False,
) -> dict[str, Any]:
    manifest_path = manifest_path.resolve()
    manifest = load_json(manifest_path)
    validate_job_manifest(manifest)
    verify_static_binding_v2_code_hashes(manifest.get("static_code_sha256"))
    errors: list[str] = []
    summary_path = execution_summary_path or manifest_path.parent / "fresh_static_binding_execution_summary_v2.json"
    summary, summary_errors = _execution_errors(summary_path.resolve(), manifest_path, manifest)
    errors.extend(summary_errors)
    holdout_path = _check_holdout_record(manifest, errors)
    seeds = [int(seed) for seed in manifest.get("seeds") or []]

    batch_rows: dict[str, dict[str, Any]] = {}
    for job in manifest.get("batch_jobs") or []:
        try:
            promotion = _load_promotion(manifest_path, manifest, job)
            effective_job = dict(job)
            effective_job["expected_artifacts"] = promotion["attempt_artifacts"]
            row, batch_errors = _audit_batch(effective_job, seeds)
            row["attempt_promotion"] = {
                "path": str(promotion["path"]),
                "sha256": str(promotion["sha256"]),
                "attempt": int(promotion["promotion"]["attempt"]),
                "attempt_tag": str(promotion["promotion"]["attempt_tag"]),
            }
            row["target_manifest_tree"] = dict(promotion["promotion"]["target_manifest_tree"])
        except ContractError as exc:
            row = {
                "job_id": str(job.get("job_id") or ""),
                "geometry_level": str(job.get("geometry_level") or ""),
                "geometry_owner_profile_id": str(job.get("geometry_owner_profile_id") or ""),
                "scenario_cells": list(job.get("scenario_cells") or []),
                "target_sets": {},
                "errors": [f"attempt_promotion_invalid:{exc}"],
            }
            batch_errors = list(row["errors"])
        level = str(row.get("geometry_level") or "")
        batch_rows[level] = row
        errors.extend(f"{level}:{item}" for item in batch_errors)

    same_g_identity: dict[str, dict[str, Any]] = {}
    cells = manifest.get("logical_scenario_cells") or {}
    for level in ("G0", "G1"):
        left, right = cells.get(f"{level}T0") or {}, cells.get(f"{level}T1") or {}
        actual = batch_rows.get(level) or {}
        actual_index = (actual.get("target_manifest_index") or {}).get("path")
        same = (
            bool(actual_index)
            and str(left.get("target_manifest_index_expected") or "")
            == str(right.get("target_manifest_index_expected") or "")
            and str(left.get("target_manifest_identity_group") or "") == level
            and str(right.get("target_manifest_identity_group") or "") == level
            and not bool(left.get("task_pressure_overlay_applied_in_static_stage"))
            and not bool(right.get("task_pressure_overlay_applied_in_static_stage"))
        )
        same_g_identity[level] = {
            "t0_cell": f"{level}T0",
            "t1_cell": f"{level}T1",
            "target_manifest_index": actual_index,
            "target_manifest_index_sha256": (actual.get("target_manifest_index") or {}).get("sha256"),
            "same_exact_target_index": same,
        }
        if not same:
            errors.append(f"{level}:within_g_t0_t1_target_identity_failed")

    g0_sets = (batch_rows.get("G0") or {}).get("target_sets") or {}
    g1_sets = (batch_rows.get("G1") or {}).get("target_sets") or {}
    shared = sorted(set(g0_sets) & set(g1_sets))
    jaccards = {str(seed): _jaccard(g0_sets[seed], g1_sets[seed]) for seed in shared}
    mean_jaccard = sum(jaccards.values()) / len(jaccards) if jaccards else None
    geometry_effect_pass = (
        shared == seeds
        and mean_jaccard is not None
        and float(mean_jaccard) <= MAX_G0_G1_MEAN_TARGET_JACCARD
        and any(value < 1.0 for value in jaccards.values())
    )
    if not geometry_effect_pass:
        errors.append("g0_g1_fresh_geometry_manipulation_not_observed")

    g1_index = dict((batch_rows.get("G1") or {}).get("target_manifest_index") or {})
    g1_tree = (batch_rows.get("G1") or {}).get("target_manifest_tree")
    if isinstance(g1_tree, dict):
        g1_index["target_manifest_tree"] = g1_tree
    passed = not errors
    gate = {
        "schema": GATE_SCHEMA,
        "created_at_utc": _timestamp(),
        "job_manifest_path": str(manifest_path),
        "job_manifest_sha256": file_sha256(manifest_path),
        "job_manifest_payload_sha256": manifest["payload_sha256"],
        "static_code_sha256": manifest.get("static_code_sha256"),
        "execution_summary": _artifact_record(summary_path.resolve()) if summary_path.is_file() else None,
        "execution_recovered_after_retry_count": sum(
            1 for row in summary.get("final_records") or [] if int(dict(row).get("attempt", 0)) == 2
        ),
        "evidence_scope": "fresh_train_innerdev_g0_g1_static_target_binding_only",
        "seeds": seeds,
        "holdout_static_eligibility": _artifact_record(holdout_path) if holdout_path is not None else None,
        "gate_status": PASS_STATUS if passed else FAIL_STATUS,
        "passed": passed,
        "batch_rows": {
            level: {key: value for key, value in row.items() if key != "target_sets"}
            for level, row in batch_rows.items()
        },
        "logical_scenario_cells": same_g_identity,
        "within_g_t0_t1_target_identity_verified": all(
            bool(item.get("same_exact_target_index")) for item in same_g_identity.values()
        ),
        "g0_g1_fresh_geometry_manipulation": {
            "shared_seed_count": len(shared),
            "per_seed_target_jaccard": jaccards,
            "mean_target_jaccard": mean_jaccard,
            "maximum_mean_target_jaccard": MAX_G0_G1_MEAN_TARGET_JACCARD,
            "pass": geometry_effect_pass,
            "is_static_manipulation_check_only": True,
        },
        "g1_descriptor_target_manifest": g1_index,
        "fresh_binding_eligible_for_descriptor_smoke": passed,
        "unlocks": "descriptor_causality_smoke_job_manifest_construction_only",
        "does_not_unlock": [
            "formal_descriptor_causality",
            "online_qd_archive",
            "forced_candidate_oracle",
            "return_supervised_training",
            "actor_critic_training",
            "validation64",
            "blind128",
        ],
        "scientific_best_profile_selected": False,
        "failure_reasons": errors,
        "claim_boundary": [
            "Fresh static v2 binding confirms auditable target ownership, execution completeness, and static geometry manipulation only.",
            "It does not apply T1 runtime overlays, choose a best profile, or establish QD/RL efficacy.",
            "The G1 index may be consumed only by the separately bounded G1T0 descriptor smoke JobManifest.",
        ],
    }
    if write_gate:
        _immutable_write_gate(manifest_path.parent / "fresh_static_binding_gate_v2.json", gate)
    return gate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", required=True)
    parser.add_argument("--execution-summary", default="")
    parser.add_argument(
        "--write-gate",
        action="store_true",
        help="Atomically write the immutable gate after a completed execution summary has been verified.",
    )
    args = parser.parse_args(argv)
    try:
        gate = audit_manifest(
            Path(args.job_manifest),
            execution_summary_path=Path(args.execution_summary).resolve() if args.execution_summary else None,
            write_gate=bool(args.write_gate),
        )
    except ContractError as exc:
        print(f"fresh-static binding v2 audit blocked: {exc}")
        return 2
    print(gate["gate_status"])
    return 0 if bool(gate["passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
