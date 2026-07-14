"""Audit fresh G0/G1 static targets before a G1T0 descriptor smoke can bind them."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from build_t32_descriptor_static_binding_job_manifest import (
    G0_PROFILE_ID,
    G1_PROFILE_ID,
    SCHEMA,
    validate_job_manifest,
    verify_static_binding_code_hashes,
)
from t32_descriptor_causality_contract import (
    SMOKE_SEED_BLOCK,
    ContractError,
    file_sha256,
    load_json,
    relative_to_repo,
    resolve_repo_path,
    write_json,
)


GATE_SCHEMA = "md_qd_swarm_t32_descriptor_static_binding_gate_v1"
PASS_STATUS = "pass_fresh_train_innerdev_gxt_static_binding"
FAIL_STATUS = "fail_or_incomplete_fresh_train_innerdev_gxt_static_binding"
MAX_G0_G1_MEAN_TARGET_JACCARD = 0.90


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", required=True)
    parser.add_argument("--output", default="")
    return parser.parse_args(argv)


def _artifact_record(path: Path) -> dict[str, str]:
    return {
        "path": str(path),
        "relative_path": relative_to_repo(path),
        "sha256": file_sha256(path),
    }


def _resolved(path_text: object) -> Path:
    return resolve_repo_path(str(path_text or ""))


def _load_gate(path_text: object, expected_status: str, errors: list[str], label: str) -> tuple[Path | None, dict[str, Any]]:
    path = _resolved(path_text)
    if not path.is_file():
        errors.append(f"{label}:missing")
        return None, {}
    try:
        payload = load_json(path)
    except ContractError as exc:
        errors.append(f"{label}:invalid_json:{exc}")
        return path, {}
    if str(payload.get("gate_status") or "") != expected_status:
        errors.append(f"{label}:gate_status={payload.get('gate_status')!r}")
    return path, payload


def _index_seeds(index: dict[str, Any]) -> list[int]:
    values: list[int] = []
    for raw in index.get("seeds") or []:
        try:
            values.append(int(raw))
        except (TypeError, ValueError):
            continue
    for row in index.get("manifests") or []:
        if isinstance(row, dict) and row.get("seed") is not None:
            try:
                values.append(int(row["seed"]))
            except (TypeError, ValueError):
                pass
    return sorted(set(values))


def _point3(value: object) -> tuple[float, float, float]:
    if not isinstance(value, list) or len(value) < 3:
        raise ContractError(f"Target coordinate is not xyz: {value!r}")
    return tuple(round(float(item), 3) for item in value[:3])


def _target_sets(index: dict[str, Any]) -> dict[int, set[tuple[float, float, float]]]:
    target_sets: dict[int, set[tuple[float, float, float]]] = {}
    for row in index.get("manifests") or []:
        if not isinstance(row, dict):
            continue
        try:
            seed = int(row.get("seed"))
        except (TypeError, ValueError):
            continue
        hidden_path = _resolved(row.get("hidden_manifest"))
        hidden = load_json(hidden_path)
        targets = hidden.get("targets") or []
        if not isinstance(targets, list):
            raise ContractError(f"Hidden manifest targets are malformed: {hidden_path}")
        target_sets[seed] = {_point3(target) for target in targets}
    return target_sets


def _target_set_hash(targets: set[tuple[float, float, float]]) -> str:
    payload = [[float(value) for value in point] for point in sorted(targets)]
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def _jaccard(lhs: set[tuple[float, float, float]], rhs: set[tuple[float, float, float]]) -> float:
    union = lhs | rhs
    return 1.0 if not union else float(len(lhs & rhs)) / float(len(union))


def _check_holdout_record(manifest: dict[str, Any], errors: list[str]) -> Path | None:
    record = (manifest.get("input_artifacts") or {}).get("holdout_static_eligibility") or {}
    path = Path(str(record.get("path") or ""))
    if not path.is_file():
        errors.append("holdout_static_eligibility_missing")
        return None
    if str(record.get("sha256") or "").lower() != file_sha256(path).lower():
        errors.append("holdout_static_eligibility_hash_stale")
    payload = load_json(path)
    if str(payload.get("schema") or "") != "md_qd_swarm_t32_plan02_profile_static_control_v3":
        errors.append("holdout_static_eligibility_schema_invalid")
    if str(payload.get("gate_status") or "") != "pass_static_profile_eligibility":
        errors.append("holdout_static_eligibility_not_pass")
    g1_rows = [
        row
        for row in payload.get("profile_reports") or []
        if isinstance(row, dict)
        and str(row.get("profile") or "") == G1_PROFILE_ID
        and bool(row.get("descriptor_causality_probe_allowed"))
        and bool(row.get("eligible_for_descriptor_causality_smoke"))
    ]
    if len(g1_rows) != 1:
        errors.append("holdout_static_eligibility_g1_descriptor_row_invalid")
    return path


def _audit_batch(job: dict[str, Any], seeds: list[int]) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    expected = job.get("expected_artifacts") or {}
    summary_path = _resolved(expected.get("batch_summary"))
    summary: dict[str, Any] = {}
    if not summary_path.is_file():
        errors.append("batch_summary_missing")
    else:
        summary = load_json(summary_path)
        if str(summary.get("schema") or "") != "md_qd_swarm_plan02_selected_family_batch_runner_v1":
            errors.append("batch_summary_schema_invalid")
        if str(summary.get("gate_status") or "") != "pass":
            errors.append("batch_summary_gate_not_pass")
        if sorted(int(value) for value in summary.get("seeds") or []) != seeds:
            errors.append("batch_summary_seed_block_mismatch")
        if str(summary.get("selected_composite_profile") or "") != str(job.get("geometry_owner_profile_id") or ""):
            errors.append("batch_summary_profile_mismatch")
        if list(summary.get("target_counts") or []) != [32]:
            errors.append("batch_summary_target_count_mismatch")

    expected_gate_statuses = {
        "obstacle_gate": "pass",
        "visibility_gate": "pass",
        "leakage_gate": "pass",
        "aggregate_gate": "pass_selected_family_static_audits",
        "diversity_gate": "pass",
    }
    gate_records: dict[str, Any] = {}
    for key, status in expected_gate_statuses.items():
        gate_path, gate = _load_gate(expected.get(key), status, errors, key)
        gate_records[key] = _artifact_record(gate_path) if gate_path is not None and gate_path.is_file() else None

    index_path = _resolved(expected.get("target_manifest_index"))
    index: dict[str, Any] = {}
    target_sets: dict[int, set[tuple[float, float, float]]] = {}
    if not index_path.is_file():
        errors.append("target_manifest_index_missing")
    else:
        index = load_json(index_path)
        if str(index.get("gate_status") or "") != "pass_static_generation":
            errors.append("target_manifest_index_gate_not_pass")
        constraints = index.get("constraints") or {}
        if str(constraints.get("selected_composite_profile") or "") != str(job.get("geometry_owner_profile_id") or ""):
            errors.append("target_manifest_index_profile_mismatch")
        if _index_seeds(index) != seeds:
            errors.append("target_manifest_index_seed_block_mismatch")
        if list(index.get("target_counts") or []) != [32]:
            errors.append("target_manifest_index_target_count_mismatch")
        if len(index.get("manifests") or []) != len(seeds):
            errors.append("target_manifest_index_layout_count_mismatch")
        try:
            target_sets = _target_sets(index)
        except ContractError as exc:
            errors.append(f"target_manifest_hidden_target_read_failed:{exc}")
        if sorted(target_sets) != seeds:
            errors.append("target_manifest_target_set_seed_mismatch")
        if any(len(target_sets.get(seed) or set()) != 32 for seed in seeds):
            errors.append("target_manifest_target_set_count_mismatch")

    return (
        {
            "job_id": str(job.get("job_id") or ""),
            "geometry_level": str(job.get("geometry_level") or ""),
            "geometry_owner_profile_id": str(job.get("geometry_owner_profile_id") or ""),
            "scenario_cells": list(job.get("scenario_cells") or []),
            "batch_summary": _artifact_record(summary_path) if summary_path.is_file() else None,
            "target_manifest_index": _artifact_record(index_path) if index_path.is_file() else None,
            "gate_artifacts": gate_records,
            "target_set_hashes_by_seed": {str(seed): _target_set_hash(target_sets[seed]) for seed in sorted(target_sets)},
            "target_sets": target_sets,
            "errors": errors,
        },
        errors,
    )


def audit_manifest(manifest_path: Path, output_path: Path | None = None) -> dict[str, Any]:
    manifest_path = manifest_path.resolve()
    manifest = load_json(manifest_path)
    validate_job_manifest(manifest)
    verify_static_binding_code_hashes(manifest.get("static_code_sha256"))
    errors: list[str] = []
    holdout_path = _check_holdout_record(manifest, errors)
    seeds = [int(seed) for seed in manifest.get("seeds") or []]
    if seeds != list(SMOKE_SEED_BLOCK):
        errors.append("fresh_seed_block_not_preregistered_descriptor_smoke_block")

    batch_rows: dict[str, dict[str, Any]] = {}
    for job in manifest.get("batch_jobs") or []:
        row, batch_errors = _audit_batch(job, seeds)
        level = str(row.get("geometry_level") or "")
        batch_rows[level] = row
        errors.extend(f"{level}:{item}" for item in batch_errors)

    same_g_identity: dict[str, dict[str, Any]] = {}
    cells = manifest.get("logical_scenario_cells") or {}
    for level in ("G0", "G1"):
        left = cells.get(f"{level}T0") or {}
        right = cells.get(f"{level}T1") or {}
        actual = batch_rows.get(level) or {}
        actual_index = ((actual.get("target_manifest_index") or {}).get("path"))
        expected_path = str(left.get("target_manifest_index_expected") or "")
        expected_resolved = str(_resolved(expected_path)) if expected_path else ""
        same = (
            bool(actual_index)
            and str(actual_index) == expected_resolved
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
    mean_jaccard = (sum(jaccards.values()) / len(jaccards)) if jaccards else None
    geometry_effect_pass = (
        shared == seeds
        and mean_jaccard is not None
        and float(mean_jaccard) <= MAX_G0_G1_MEAN_TARGET_JACCARD
        and any(value < 1.0 for value in jaccards.values())
    )
    if not geometry_effect_pass:
        errors.append("g0_g1_fresh_geometry_manipulation_not_observed")

    g1_row = batch_rows.get("G1") or {}
    g1_index = g1_row.get("target_manifest_index") or {}
    passed = not errors
    gate = {
        "schema": GATE_SCHEMA,
        "created_at_utc": _timestamp(),
        "job_manifest_path": str(manifest_path),
        "job_manifest_sha256": file_sha256(manifest_path),
        "static_code_sha256": manifest.get("static_code_sha256"),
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
            "Fresh static binding confirms auditable target ownership and static geometry manipulation only.",
            "It does not apply T1 runtime overlays, choose a best profile, or establish QD/RL efficacy.",
            "The G1 index may be consumed only by the separately bounded G1T0 descriptor smoke JobManifest.",
        ],
    }
    destination = output_path or manifest_path.parent / "fresh_static_binding_gate.json"
    write_json(destination, gate)
    return gate


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        gate = audit_manifest(
            Path(args.job_manifest), Path(args.output).resolve() if str(args.output).strip() else None
        )
    except ContractError as exc:
        print(f"fresh-static binding audit blocked: {exc}")
        return 2
    print(gate["gate_status"])
    return 0 if bool(gate["passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
