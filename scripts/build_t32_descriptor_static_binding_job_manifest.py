"""Build the immutable fresh G0/G1 static-target job manifest for descriptor smoke.

This is intentionally narrower than profile-holdout eligibility.  The holdout
artifact establishes the scenario design; this manifest materializes a fresh,
reserved train-innerdev seed block and binds the exact target indices which a
later G1T0 descriptor intervention will consume.  It never selects a profile,
runs a runtime policy, or unlocks training by itself.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from t32_descriptor_causality_contract import (
    G1_PROFILE_ID,
    SMOKE_SEED_BLOCK,
    ContractError,
    file_sha256,
    load_json,
    parse_int_values,
    relative_to_repo,
    require_file,
    resolve_repo_path,
    validate_smoke_seeds,
    write_json,
)


SCHEMA = "md_qd_swarm_t32_descriptor_static_binding_job_manifest_v1"
G0_PROFILE_ID = "v4_g0_generator_neutral_base_diag_f1_f2_f3_f4_f5_f6"
DEFAULT_STUDY_ID = "t32_descriptor_static_binding_train_innerdev9256_9259_20260711"
DEFAULT_OUTPUT_DIR = f"paper_notes/{DEFAULT_STUDY_ID}"
DEFAULT_HOST_PYTHON = Path.home() / "anaconda3" / "envs" / "env_isaaclab" / "python.exe"
DEFAULT_ISAACLAB_BAT = Path(r"C:\\Users\\Administrator\\IsaacLab\\isaaclab.bat")
DEFAULT_GEOMETRY_DIR = (
    "paper_notes/opening_aware_city_geometry_20260704_seed0108_liveartifact_v2"
)
DEFAULT_HOLDOUT_ELIGIBILITY = (
    "paper_notes/t32_plan02_v3_profile_static_sanity_behavior_pressure_v4_"
    "holdout_static_control_20260711/profile_static_sanity_summary.json"
)


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _artifact_record(path: Path) -> dict[str, str]:
    return {
        "path": str(path),
        "relative_path": relative_to_repo(path),
        "sha256": file_sha256(path),
    }


def _expected_batch_paths(*, family_stem_label: str, tag: str) -> dict[str, str]:
    stem = f"T32_{family_stem_label}_{tag}_openingaware_route_los"
    manifest_root = f"paper_notes/s4_s5_e10_target_density_{stem}"
    return {
        "target_manifest_root": manifest_root,
        "target_manifest_index": f"{manifest_root}/manifest_index.json",
        "batch_summary": f"paper_notes/plan02_selected_family_batch_{tag}/batch_summary.json",
        "obstacle_gate": f"paper_notes/s4_s5_e10_target_obstacle_{stem}_indexaudit/gate_decision.json",
        "visibility_gate": f"paper_notes/s4_s5_e10_target_visibility_{stem}_indexaudit/gate_decision.json",
        "leakage_gate": f"paper_notes/s4_s5_e10_target_leakage_{stem}_indexaudit/gate_decision.json",
        "aggregate_gate": f"paper_notes/t32_target_manifest_plan02_selected_family_audit_{tag}/gate_decision.json",
        "diversity_gate": f"paper_notes/t32_target_manifest_plan02_selected_family_diversity_{tag}/gate_decision.json",
    }


def _validate_holdout_eligibility(path: Path) -> None:
    payload = load_json(require_file(path, "GxT holdout static eligibility artifact"))
    if str(payload.get("schema")) != "md_qd_swarm_t32_plan02_profile_static_control_v3":
        raise ContractError("Holdout eligibility schema is not the expected GxT static-control schema")
    if str(payload.get("gate_status")) != "pass_static_profile_eligibility":
        raise ContractError("Fresh static binding requires a passing GxT holdout eligibility artifact")
    matches = [
        row
        for row in payload.get("profile_reports") or []
        if isinstance(row, dict)
        and str(row.get("profile")) == G1_PROFILE_ID
        and bool(row.get("descriptor_causality_probe_allowed"))
        and bool(row.get("eligible_for_descriptor_causality_smoke"))
    ]
    if len(matches) != 1:
        raise ContractError("Holdout eligibility lacks exactly one eligible G1T0 descriptor-causality row")


def current_static_binding_code_hashes() -> dict[str, str]:
    paths = {
        "static_binding_builder": "scripts/build_t32_descriptor_static_binding_job_manifest.py",
        "static_binding_runner": "scripts/run_t32_descriptor_static_binding.py",
        "static_binding_auditor": "scripts/audit_t32_descriptor_static_binding.py",
        "selected_family_static_runner": "scripts/run_t32_plan02_selected_family_audit_batch.py",
        "target_generator": "scripts/generate_s4_s5_city_target_density_manifolds.py",
    }
    return {
        label: file_sha256(require_file(resolve_repo_path(relative), f"static binding code {label}"))
        for label, relative in paths.items()
    }


def verify_static_binding_code_hashes(recorded: object) -> None:
    if not isinstance(recorded, dict):
        raise ContractError("Static binding JobManifest lacks static_code_sha256")
    current = current_static_binding_code_hashes()
    missing = sorted(set(current) - set(recorded))
    unexpected = sorted(set(recorded) - set(current))
    stale = [
        label for label, digest in current.items() if str(recorded.get(label) or "").lower() != digest.lower()
    ]
    if missing or unexpected or stale:
        raise ContractError(
            "Stale fresh-static binding code: "
            f"missing={missing}, unexpected={unexpected}, stale={stale}. Build a new JobManifest."
        )


def _resolve_record_path(value: str) -> Path:
    return resolve_repo_path(value)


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


def _command(
    *,
    host_python: Path,
    isaaclab_bat: Path,
    geometry_dir: Path,
    seeds: list[int],
    tag: str,
    family_stem_label: str,
    profile: str,
) -> list[str]:
    return [
        str(host_python),
        "scripts\\run_t32_plan02_selected_family_audit_batch.py",
        "--host-python",
        str(host_python),
        "--isaaclab-bat",
        str(isaaclab_bat),
        "--opening-aware-geometry-dir",
        str(geometry_dir),
        "--seeds",
        ",".join(str(seed) for seed in seeds),
        "--tag",
        tag,
        "--family-stem-label",
        family_stem_label,
        "--selected-composite-profile",
        profile,
        "--target-counts",
        "32",
        "--target-candidate-xy-step-m",
        "4.0",
        "--max-selection-attempts",
        "8",
        "--nearest-challenge-selection-pool-size",
        "6",
        "--nearest-challenge-selection-score-window",
        "0.12",
        "--min-diversity-layout-count",
        "4",
        "--max-diversity-pairwise-jaccard",
        "0.85",
        "--max-diversity-mean-jaccard",
        "0.60",
    ]


def build_manifest(args: argparse.Namespace) -> Path:
    seeds = validate_smoke_seeds(parse_int_values(args.seeds))
    study_id = str(args.study_id).strip()
    if not study_id:
        raise ContractError("--study-id must be non-empty")
    output_dir = resolve_repo_path(args.output_dir)
    output_path = output_dir / "fresh_static_binding_job_manifest.json"
    if output_path.exists():
        raise ContractError(f"Refusing to overwrite fresh-static JobManifest: {output_path}")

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
                "tag": tag,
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
    manifest = {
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
            "max_parallel_static_batches": 2,
            "target_count": 32,
            "runtime_or_training_allowed": False,
            "max_retries_per_batch": 1,
        },
        "input_artifacts": {
            "holdout_static_eligibility": _artifact_record(holdout),
            "host_python": _artifact_record(host_python),
            "isaaclab_bat": _artifact_record(isaaclab_bat),
        },
        "static_code_sha256": current_static_binding_code_hashes(),
        "batch_jobs": jobs,
        "logical_scenario_cells": logical_cells,
        "claim_boundary": [
            "This JobManifest launches only fresh G0/G1 target generation and static audits for the descriptor-smoke seed block.",
            "G0T0/G0T1 and G1T0/G1T1 must bind the exact same target index within their geometry level; T1 overlays are not applied here.",
            "The four seeds are not a profile selection study and cannot reopen holdout, validation64, blind128, oracle, or training gates.",
            "A batch execution failure is an execution failure, not evidence about G0/G1, QD, or RL.",
        ],
    }
    write_json(output_path, manifest)
    return output_path


def validate_job_manifest(manifest: dict[str, Any]) -> None:
    if str(manifest.get("schema")) != SCHEMA:
        raise ContractError(f"Unexpected fresh-static JobManifest schema: {manifest.get('schema')!r}")
    validate_smoke_seeds(manifest.get("seeds") or [])
    if str(manifest.get("evidence_scope")) != "fresh_train_innerdev_g0_g1_static_target_binding_only":
        raise ContractError("Fresh-static JobManifest has an unsupported evidence scope")
    execution = manifest.get("execution") or {}
    if bool(execution.get("runtime_or_training_allowed")):
        raise ContractError("Fresh-static JobManifest must forbid runtime and training")
    if int(execution.get("max_parallel_static_batches", 0)) != 2:
        raise ContractError("Fresh-static JobManifest must cap static batches at two")
    jobs = manifest.get("batch_jobs") or []
    if not isinstance(jobs, list) or len(jobs) != 2:
        raise ContractError("Fresh-static JobManifest must contain exactly G0 and G1 batches")
    expected = {"G0": G0_PROFILE_ID, "G1": G1_PROFILE_ID}
    seen: set[str] = set()
    for job in jobs:
        if not isinstance(job, dict):
            raise ContractError("Fresh-static batch job must be an object")
        level = str(job.get("geometry_level") or "")
        if level not in expected or level in seen:
            raise ContractError(f"Fresh-static geometry level is missing or duplicated: {level!r}")
        seen.add(level)
        if str(job.get("geometry_owner_profile_id") or "") != expected[level]:
            raise ContractError(f"Fresh-static {level} profile binding is invalid")
        expected_cells = [f"{level}T0", f"{level}T1"]
        if list(job.get("scenario_cells") or []) != expected_cells:
            raise ContractError(f"Fresh-static {level} must own exactly {expected_cells}")
        if str(job.get("target_manifest_identity_group") or "") != level:
            raise ContractError(f"Fresh-static {level} target identity group is invalid")
        if not isinstance(job.get("command"), list) or not job["command"]:
            raise ContractError(f"Fresh-static {level} lacks an executable command")
        artifacts = job.get("expected_artifacts") or {}
        if not str(artifacts.get("target_manifest_index") or "") or not str(artifacts.get("batch_summary") or ""):
            raise ContractError(f"Fresh-static {level} lacks expected static artifact paths")
    if seen != set(expected):
        raise ContractError("Fresh-static JobManifest lacks G0 or G1")
    cells = manifest.get("logical_scenario_cells") or {}
    for level in expected:
        left = cells.get(f"{level}T0") or {}
        right = cells.get(f"{level}T1") or {}
        if left.get("target_manifest_index_expected") != right.get("target_manifest_index_expected"):
            raise ContractError(f"Fresh-static {level} T0/T1 must share one target manifest index")
        if left.get("target_manifest_identity_group") != level or right.get("target_manifest_identity_group") != level:
            raise ContractError(f"Fresh-static {level} logical identity group is invalid")
        if bool(left.get("task_pressure_overlay_applied_in_static_stage")) or bool(
            right.get("task_pressure_overlay_applied_in_static_stage")
        ):
            raise ContractError("T1 overlays must not be applied in the static stage")


def main(argv: list[str] | None = None) -> int:
    try:
        path = build_manifest(_parse_args(argv))
    except ContractError as exc:
        print(f"fresh-static binding JobManifest blocked: {exc}")
        return 2
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
