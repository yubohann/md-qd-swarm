"""Build the watchdog-bound v2 fresh G0/G1 static-binding JobManifest.

Version 1 remains immutable as a command-only historical preflight.  This
version adds an explicit batch timeout and retry contract before any fresh
static target generation is allowed to run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from build_t32_descriptor_static_binding_job_manifest import (
    DEFAULT_GEOMETRY_DIR,
    DEFAULT_HOLDOUT_ELIGIBILITY,
    DEFAULT_HOST_PYTHON,
    DEFAULT_ISAACLAB_BAT,
    G0_PROFILE_ID,
    _command,
    _expected_batch_paths,
    _validate_holdout_eligibility,
)
from t32_descriptor_causality_contract import (
    G1_PROFILE_ID,
    SMOKE_SEED_BLOCK,
    ContractError,
    file_sha256,
    parse_int_values,
    relative_to_repo,
    require_file,
    resolve_repo_path,
    validate_smoke_seeds,
    write_json,
)


SCHEMA = "md_qd_swarm_t32_descriptor_static_binding_job_manifest_v2"
DEFAULT_STUDY_ID = "t32_descriptor_static_binding_train_innerdev9256_9259_20260711_r4"
DEFAULT_OUTPUT_DIR = f"paper_notes/{DEFAULT_STUDY_ID}"
BATCH_TIMEOUT_SEC = 2400
MAX_PARALLEL_STATIC_BATCHES = 2
MAX_RETRIES_PER_BATCH = 1
ATTEMPT_PROMOTION_SCHEMA = "md_qd_swarm_t32_descriptor_static_binding_attempt_promotion_v1"

# The selected-family runner is an orchestrator. Bind every script it launches,
# not only the orchestrator and target generator, so a rebuilt manifest is
# required when a static audit changes.
STATIC_BINDING_CODE_PATHS = {
    "static_binding_contract_helpers": "scripts/t32_descriptor_causality_contract.py",
    "static_binding_v1_builder_helpers": "scripts/build_t32_descriptor_static_binding_job_manifest.py",
    "static_binding_v1_audit_helpers": "scripts/audit_t32_descriptor_static_binding.py",
    "static_binding_v2_builder": "scripts/build_t32_descriptor_static_binding_job_manifest_v2.py",
    "static_binding_v2_runner": "scripts/run_t32_descriptor_static_binding_v2.py",
    "static_binding_v2_auditor": "scripts/audit_t32_descriptor_static_binding_v2.py",
    "selected_family_static_runner": "scripts/run_t32_plan02_selected_family_audit_batch.py",
    "target_generator": "scripts/generate_s4_s5_city_target_density_manifolds.py",
    "target_obstacle_auditor": "scripts/audit_s4_s5_e8_city_target_obstacle_overlap.py",
    "target_visibility_auditor": "scripts/audit_s4_s5_e10_target_visibility_reachability.py",
    "target_leakage_auditor": "scripts/audit_s4_s5_e8_city_manifest_leakage.py",
    "target_diversity_auditor": "scripts/audit_t32_target_manifest_diversity.py",
    "target_aggregate_auditor": "scripts/audit_t32_target_manifest_plan02.py",
}


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def _artifact_record(path: Path) -> dict[str, str]:
    return {
        "path": str(path),
        "relative_path": relative_to_repo(path),
        "sha256": file_sha256(path),
    }


def directory_tree_record(path: Path) -> dict[str, Any]:
    """Return a stable, content-addressed record for a small geometry tree."""
    if not path.is_dir():
        raise ContractError(f"Geometry provenance directory is missing: {path}")
    files: list[dict[str, Any]] = []
    for item in sorted(path.rglob("*"), key=lambda candidate: candidate.relative_to(path).as_posix()):
        if item.is_file():
            files.append(
                {
                    "relative_path": item.relative_to(path).as_posix(),
                    "sha256": file_sha256(item),
                    "size_bytes": int(item.stat().st_size),
                }
            )
    if not files:
        raise ContractError(f"Geometry provenance directory is empty: {path}")
    return {
        "path": str(path),
        "relative_path": relative_to_repo(path),
        "file_count": len(files),
        "files": files,
        "tree_sha256": _canonical_sha(files),
    }


def verify_directory_tree_record(recorded: object, *, label: str) -> None:
    if not isinstance(recorded, dict):
        raise ContractError(f"{label} provenance record is malformed")
    path = Path(str(recorded.get("path") or ""))
    current = directory_tree_record(path)
    expected = str(recorded.get("tree_sha256") or "").lower()
    if not expected or expected != str(current["tree_sha256"]).lower():
        raise ContractError(f"{label} provenance is stale; build a new immutable JobManifest")
    if int(recorded.get("file_count", -1)) != int(current["file_count"]):
        raise ContractError(f"{label} file count is stale; build a new immutable JobManifest")
    if recorded.get("files") != current["files"]:
        raise ContractError(f"{label} file manifest is stale; build a new immutable JobManifest")


def attempt_tag(canonical_tag: str, attempt: int) -> str:
    if int(attempt) < 1:
        raise ContractError("Static-binding attempts are one-indexed")
    return f"{canonical_tag}__attempt_{int(attempt):02d}"


def attempt_artifact_paths(job: dict[str, Any], attempt: int) -> dict[str, str]:
    return _expected_batch_paths(
        family_stem_label=str(job["family_stem_label"]),
        tag=attempt_tag(str(job["canonical_tag"]), attempt),
    )


def attempt_output_roots(artifacts: dict[str, str]) -> list[Path]:
    """Roots that must be absent before an isolated inner-batch attempt starts."""
    values = (
        artifacts["target_manifest_root"],
        str(Path(artifacts["obstacle_gate"]).parent),
        str(Path(artifacts["visibility_gate"]).parent),
        str(Path(artifacts["leakage_gate"]).parent),
        str(Path(artifacts["aggregate_gate"]).parent),
        str(Path(artifacts["diversity_gate"]).parent),
        str(Path(artifacts["batch_summary"]).parent),
    )
    return [resolve_repo_path(value) for value in values]


def current_static_binding_v2_code_hashes() -> dict[str, str]:
    return {
        label: file_sha256(require_file(resolve_repo_path(relative), f"static binding code {label}"))
        for label, relative in STATIC_BINDING_CODE_PATHS.items()
    }


def verify_static_binding_v2_code_hashes(recorded: object) -> None:
    if not isinstance(recorded, dict):
        raise ContractError("Static-binding v2 JobManifest lacks static_code_sha256")
    current = current_static_binding_v2_code_hashes()
    missing = sorted(set(current) - set(recorded))
    unexpected = sorted(set(recorded) - set(current))
    stale = [
        label for label, digest in current.items() if str(recorded.get(label) or "").lower() != digest.lower()
    ]
    if missing or unexpected or stale:
        raise ContractError(
            "Stale fresh-static binding v2 code: "
            f"missing={missing}, unexpected={unexpected}, stale={stale}. Build a new JobManifest."
        )


def verify_input_artifacts(recorded: object) -> None:
    if not isinstance(recorded, dict):
        raise ContractError("Static-binding v2 JobManifest lacks input_artifacts")
    required = {"holdout_static_eligibility", "host_python", "isaaclab_bat", "opening_aware_geometry"}
    missing = sorted(required - set(recorded))
    if missing:
        raise ContractError(f"Static-binding v2 JobManifest lacks input artifacts: {missing}")
    stale: list[str] = []
    for label in sorted(required - {"opening_aware_geometry"}):
        item = recorded.get(label)
        if not isinstance(item, dict):
            stale.append(f"{label}:malformed")
            continue
        path = Path(str(item.get("path") or ""))
        expected = str(item.get("sha256") or "").lower()
        if not path.is_file():
            stale.append(f"{label}:missing")
        elif not expected or file_sha256(path).lower() != expected:
            stale.append(f"{label}:stale")
    if stale:
        raise ContractError(f"Static-binding v2 input artifacts are stale: {stale}")
    verify_directory_tree_record(recorded.get("opening_aware_geometry"), label="opening-aware geometry")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-id", default=DEFAULT_STUDY_ID)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seeds", nargs="+", required=True)
    parser.add_argument("--host-python", default=str(DEFAULT_HOST_PYTHON))
    parser.add_argument("--isaaclab-bat", default=str(DEFAULT_ISAACLAB_BAT))
    parser.add_argument("--opening-aware-geometry-dir", default=DEFAULT_GEOMETRY_DIR)
    parser.add_argument("--holdout-static-eligibility", default=DEFAULT_HOLDOUT_ELIGIBILITY)
    return parser.parse_args(argv)


def build_manifest(args: argparse.Namespace) -> Path:
    seeds = validate_smoke_seeds(parse_int_values(args.seeds))
    study_id = str(args.study_id).strip()
    if not study_id:
        raise ContractError("--study-id must be non-empty")
    output_dir = resolve_repo_path(args.output_dir)
    output_path = output_dir / "fresh_static_binding_job_manifest_v2.json"
    if output_path.exists() or (output_dir.exists() and any(output_dir.iterdir())):
        raise ContractError(
            f"Refusing to reuse fresh-static v2 output directory: {output_dir}. "
            "Use a new immutable study directory."
        )

    host_python = require_file(resolve_repo_path(args.host_python), "bound host Python")
    isaaclab_bat = require_file(resolve_repo_path(args.isaaclab_bat), "isaaclab.bat")
    geometry_dir = resolve_repo_path(args.opening_aware_geometry_dir)
    if not geometry_dir.is_dir():
        raise ContractError(f"Missing opening-aware geometry directory: {geometry_dir}")
    holdout = resolve_repo_path(args.holdout_static_eligibility)
    _validate_holdout_eligibility(holdout)

    jobs: list[dict[str, Any]] = []
    for geometry_level, profile, label, cells in (
        ("G0", G0_PROFILE_ID, "g0_generator_neutral_base", ["G0T0", "G0T1"]),
        ("G1", G1_PROFILE_ID, "g1_f1_f3_geometry_owner", ["G1T0", "G1T1"]),
    ):
        tag = f"{study_id}_{geometry_level.lower()}"
        paths = _expected_batch_paths(family_stem_label=label, tag=tag)
        jobs.append(
            {
                "job_id": f"{geometry_level.lower()}_fresh_static_targets",
                "geometry_level": geometry_level,
                "geometry_owner_profile_id": profile,
                "family_stem_label": label,
                "scenario_cells": cells,
                "target_manifest_identity_group": geometry_level,
                "canonical_tag": tag,
                "expected_artifacts": paths,
                "command": _command(
                    host_python=host_python,
                    isaaclab_bat=isaaclab_bat,
                    geometry_dir=geometry_dir,
                    seeds=seeds,
                    tag=tag,
                    family_stem_label=label,
                    profile=profile,
                ),
            }
        )

    logical_cells = {
        cell: {
            "geometry_level": job["geometry_level"],
            "geometry_owner_profile_id": job["geometry_owner_profile_id"],
            "target_manifest_identity_group": job["target_manifest_identity_group"],
            "target_manifest_index_expected": job["expected_artifacts"]["target_manifest_index"],
            "task_pressure_overlay_applied_in_static_stage": False,
        }
        for job in jobs
        for cell in job["scenario_cells"]
    }
    manifest: dict[str, Any] = {
        "schema": SCHEMA,
        "created_at_utc": _timestamp(),
        "study_id": study_id,
        "evidence_scope": "fresh_train_innerdev_g0_g1_static_target_binding_only",
        "seeds": seeds,
        "seed_block_role": "fresh_train_innerdev_descriptor_smoke_reserved_block",
        "seed_block_preregistered": list(SMOKE_SEED_BLOCK),
        "excluded_seed_blocks": {
            "legacy_or_prior_g1_descriptor": "2026079237-2026079251",
            "active_c2b_slate_micro": "2026079252-2026079255",
        },
        "execution": {
            "max_parallel_static_batches": MAX_PARALLEL_STATIC_BATCHES,
            "target_count": 32,
            "runtime_or_training_allowed": False,
            "max_retries_per_batch": MAX_RETRIES_PER_BATCH,
            "batch_timeout_sec": BATCH_TIMEOUT_SEC,
            "timeout_policy": "terminate_process_tree_then_retry_once",
        },
        "input_artifacts": {
            "holdout_static_eligibility": _artifact_record(holdout),
            "host_python": _artifact_record(host_python),
            "isaaclab_bat": _artifact_record(isaaclab_bat),
            "opening_aware_geometry": directory_tree_record(geometry_dir),
        },
        "static_code_sha256": current_static_binding_v2_code_hashes(),
        "attempt_promotion_contract": {
            "schema": ATTEMPT_PROMOTION_SCHEMA,
            "attempt_tag_rule": "{canonical_tag}__attempt_{attempt:02d}",
            "attempt_output_policy": "attempt_isolated_no_reuse",
            "promotion_policy": "atomic_immutable_pointer_after_inner_batch_success",
            "canonical_outputs_materialized": False,
        },
        "batch_jobs": jobs,
        "logical_scenario_cells": logical_cells,
        "claim_boundary": [
            "This v2 JobManifest launches only fresh G0/G1 target generation and static audits for the descriptor-smoke seed block.",
            "G0T0/G0T1 and G1T0/G1T1 must bind the exact same target index within their geometry level; T1 overlays are not applied here.",
            "Every batch has an explicit 2400-second watchdog and one bounded retry; execution failure is not scientific evidence.",
            "The four seeds are not a profile selection study and cannot reopen holdout, validation64, blind128, oracle, or training gates.",
        ],
    }
    manifest["payload_sha256"] = _canonical_sha(manifest)
    write_json(output_path, manifest)
    return output_path


def validate_job_manifest(manifest: dict[str, Any]) -> None:
    if str(manifest.get("schema") or "") != SCHEMA:
        raise ContractError(f"Unexpected fresh-static v2 JobManifest schema: {manifest.get('schema')!r}")
    payload = dict(manifest)
    recorded_payload_sha = str(payload.pop("payload_sha256", ""))
    if recorded_payload_sha != _canonical_sha(payload):
        raise ContractError("Fresh-static v2 JobManifest payload hash is stale")
    validate_smoke_seeds(manifest.get("seeds") or [])
    if str(manifest.get("evidence_scope") or "") != "fresh_train_innerdev_g0_g1_static_target_binding_only":
        raise ContractError("Fresh-static v2 JobManifest has an unsupported evidence scope")
    execution = dict(manifest.get("execution") or {})
    if bool(execution.get("runtime_or_training_allowed")):
        raise ContractError("Fresh-static v2 JobManifest must forbid runtime and training")
    if int(execution.get("max_parallel_static_batches", 0)) != MAX_PARALLEL_STATIC_BATCHES:
        raise ContractError("Fresh-static v2 JobManifest must cap static batches at two")
    if int(execution.get("max_retries_per_batch", -1)) != MAX_RETRIES_PER_BATCH:
        raise ContractError("Fresh-static v2 JobManifest must retain exactly one retry")
    if int(execution.get("batch_timeout_sec", 0)) != BATCH_TIMEOUT_SEC:
        raise ContractError("Fresh-static v2 JobManifest must retain the 2400-second watchdog")
    if str(execution.get("timeout_policy") or "") != "terminate_process_tree_then_retry_once":
        raise ContractError("Fresh-static v2 JobManifest timeout policy is invalid")
    promotion = dict(manifest.get("attempt_promotion_contract") or {})
    if str(promotion.get("schema") or "") != ATTEMPT_PROMOTION_SCHEMA:
        raise ContractError("Fresh-static v2 JobManifest has an invalid attempt-promotion schema")
    if str(promotion.get("attempt_tag_rule") or "") != "{canonical_tag}__attempt_{attempt:02d}":
        raise ContractError("Fresh-static v2 JobManifest has an invalid attempt-tag rule")
    if str(promotion.get("attempt_output_policy") or "") != "attempt_isolated_no_reuse":
        raise ContractError("Fresh-static v2 JobManifest must isolate retry output roots")
    if str(promotion.get("promotion_policy") or "") != "atomic_immutable_pointer_after_inner_batch_success":
        raise ContractError("Fresh-static v2 JobManifest has an invalid promotion policy")
    if bool(promotion.get("canonical_outputs_materialized")):
        raise ContractError("Fresh-static v2 JobManifest must not materialize mutable canonical outputs")
    verify_input_artifacts(manifest.get("input_artifacts"))
    jobs = manifest.get("batch_jobs") or []
    if not isinstance(jobs, list) or len(jobs) != 2:
        raise ContractError("Fresh-static v2 JobManifest must contain exactly G0 and G1 batches")
    expected = {"G0": G0_PROFILE_ID, "G1": G1_PROFILE_ID}
    seen: set[str] = set()
    for job in jobs:
        if not isinstance(job, dict):
            raise ContractError("Fresh-static v2 batch job must be an object")
        level = str(job.get("geometry_level") or "")
        if level not in expected or level in seen:
            raise ContractError(f"Fresh-static v2 geometry level is missing or duplicated: {level!r}")
        seen.add(level)
        if str(job.get("geometry_owner_profile_id") or "") != expected[level]:
            raise ContractError(f"Fresh-static v2 {level} profile binding is invalid")
        if list(job.get("scenario_cells") or []) != [f"{level}T0", f"{level}T1"]:
            raise ContractError(f"Fresh-static v2 {level} has invalid scenario ownership")
        if not isinstance(job.get("command"), list) or not job["command"]:
            raise ContractError(f"Fresh-static v2 {level} lacks an executable command")
        canonical_tag = str(job.get("canonical_tag") or "")
        if canonical_tag != f"{str(manifest.get('study_id') or '')}_{level.lower()}":
            raise ContractError(f"Fresh-static v2 {level} canonical tag is invalid")
        if dict(job.get("expected_artifacts") or {}) != _expected_batch_paths(
            family_stem_label=str(job.get("family_stem_label") or ""), tag=canonical_tag
        ):
            raise ContractError(f"Fresh-static v2 {level} canonical expected artifacts are invalid")
        command = [str(value) for value in job["command"]]
        try:
            tag_index = command.index("--tag")
            command_tag = command[tag_index + 1]
        except (ValueError, IndexError) as exc:
            raise ContractError(f"Fresh-static v2 {level} command lacks a bound --tag") from exc
        if command_tag != canonical_tag:
            raise ContractError(f"Fresh-static v2 {level} command tag is not canonically bound")
    if seen != set(expected):
        raise ContractError("Fresh-static v2 JobManifest lacks G0 or G1")
    cells = manifest.get("logical_scenario_cells") or {}
    for level in expected:
        left, right = cells.get(f"{level}T0") or {}, cells.get(f"{level}T1") or {}
        if left.get("target_manifest_index_expected") != right.get("target_manifest_index_expected"):
            raise ContractError(f"Fresh-static v2 {level} T0/T1 must share one target manifest index")
        if left.get("target_manifest_identity_group") != level or right.get("target_manifest_identity_group") != level:
            raise ContractError(f"Fresh-static v2 {level} logical identity group is invalid")
        if bool(left.get("task_pressure_overlay_applied_in_static_stage")) or bool(
            right.get("task_pressure_overlay_applied_in_static_stage")
        ):
            raise ContractError("T1 overlays must not be applied in the static stage")


def main(argv: list[str] | None = None) -> int:
    try:
        path = build_manifest(_parse_args(argv))
    except ContractError as exc:
        print(f"fresh-static binding v2 JobManifest blocked: {exc}")
        return 2
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
