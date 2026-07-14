"""Synthetic fail-closed smoke for attempt-isolated fresh-static binding v2."""

from __future__ import annotations

import copy
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from audit_t32_descriptor_static_binding_v2 import PASS_STATUS, audit_manifest
from build_t32_descriptor_static_binding_job_manifest_v2 import (
    ATTEMPT_PROMOTION_SCHEMA,
    BATCH_TIMEOUT_SEC,
    G0_PROFILE_ID,
    SCHEMA,
    _canonical_sha,
    attempt_artifact_paths,
    current_static_binding_v2_code_hashes,
    directory_tree_record,
    validate_job_manifest,
)
from run_t32_descriptor_static_binding_v2 import (
    SUMMARY_SCHEMA,
    _command_for_attempt,
    _promote_attempt,
    main as runner_main,
    terminate_process_tree,
)
from smoke_t32_descriptor_static_binding import _record, _write_batch
from t32_descriptor_causality_contract import ContractError, G1_PROFILE_ID, SMOKE_SEED_BLOCK, file_sha256, write_json


SEEDS = list(SMOKE_SEED_BLOCK)


def _fake_expected_paths(root: Path, *, family_stem_label: str, tag: str) -> dict[str, str]:
    batch_root = root / "attempt_outputs" / family_stem_label / tag
    target_root = batch_root / "targets"
    return {
        "target_manifest_root": str(target_root),
        "target_manifest_index": str(target_root / "manifest_index.json"),
        "obstacle_gate": str(batch_root / "obstacle_gate.json"),
        "visibility_gate": str(batch_root / "visibility_gate.json"),
        "leakage_gate": str(batch_root / "leakage_gate.json"),
        "aggregate_gate": str(batch_root / "aggregate_gate.json"),
        "diversity_gate": str(batch_root / "diversity_gate.json"),
        "batch_summary": str(batch_root / "plan02_selected_family_batch" / f"plan02_selected_family_batch_{tag}" / "batch_summary.json"),
    }


def _write_attempt_batch(root: Path, *, artifacts: dict[str, str], level: str, profile: str) -> None:
    # Reuse the prior synthetic data writer, then map its compact fixture onto
    # the exact paths recorded by an isolated attempt promotion.
    fixture = _write_batch(root / f"fixture_{level}", level=level, profile=profile)
    target_root = Path(artifacts["target_manifest_root"])
    target_root.mkdir(parents=True, exist_ok=True)
    for source in Path(fixture["target_manifest_root"]).rglob("*"):
        destination = target_root / source.relative_to(fixture["target_manifest_root"])
        if source.is_dir():
            destination.mkdir(parents=True, exist_ok=True)
        else:
            destination.write_bytes(source.read_bytes())
    for key in ("obstacle_gate", "visibility_gate", "leakage_gate", "aggregate_gate", "diversity_gate", "batch_summary"):
        destination = Path(artifacts[key])
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(Path(fixture[key]).read_bytes())
    index = Path(artifacts["target_manifest_index"])
    index.write_bytes(Path(fixture["target_manifest_index"]).read_bytes())


def _manifest(root: Path, expected) -> tuple[Path, dict]:
    holdout = root / "holdout.json"
    write_json(
        holdout,
        {
            "schema": "md_qd_swarm_t32_plan02_profile_static_control_v3",
            "gate_status": "pass_static_profile_eligibility",
            "profile_reports": [
                {
                    "profile": G1_PROFILE_ID,
                    "descriptor_causality_probe_allowed": True,
                    "eligible_for_descriptor_causality_smoke": True,
                }
            ],
        },
    )
    geometry = root / "geometry"
    geometry.mkdir()
    (geometry / "geometry_contract.json").write_text('{"version": 1}\n', encoding="ascii")
    isaaclab_bat = root / "isaaclab.bat"
    isaaclab_bat.write_text("@echo off\n", encoding="ascii")
    jobs = []
    for level, profile, label in (
        ("G0", G0_PROFILE_ID, "g0_generator_neutral_base"),
        ("G1", G1_PROFILE_ID, "g1_f1_f3_geometry_owner"),
    ):
        canonical_tag = f"synthetic_v2_{level.lower()}"
        paths = expected(family_stem_label=label, tag=canonical_tag)
        jobs.append(
            {
                "job_id": f"{level.lower()}_fresh_static_targets",
                "geometry_level": level,
                "geometry_owner_profile_id": profile,
                "family_stem_label": label,
                "scenario_cells": [f"{level}T0", f"{level}T1"],
                "target_manifest_identity_group": level,
                "canonical_tag": canonical_tag,
                "expected_artifacts": paths,
                "command": [sys.executable, "-c", "pass", "--tag", canonical_tag],
            }
        )
    manifest = {
        "schema": SCHEMA,
        "study_id": "synthetic_v2",
        "evidence_scope": "fresh_train_innerdev_g0_g1_static_target_binding_only",
        "seeds": SEEDS,
        "seed_block_role": "fresh_train_innerdev_descriptor_smoke_reserved_block",
        "seed_block_preregistered": SEEDS,
        "excluded_seed_blocks": {
            "legacy_or_prior_g1_descriptor": "2026079237-2026079251",
            "active_c2b_slate_micro": "2026079252-2026079255",
        },
        "execution": {
            "max_parallel_static_batches": 2,
            "target_count": 32,
            "runtime_or_training_allowed": False,
            "max_retries_per_batch": 1,
            "batch_timeout_sec": BATCH_TIMEOUT_SEC,
            "timeout_policy": "terminate_process_tree_then_retry_once",
        },
        "input_artifacts": {
            "holdout_static_eligibility": _record(holdout),
            "host_python": _record(Path(sys.executable)),
            "isaaclab_bat": _record(isaaclab_bat),
            "opening_aware_geometry": directory_tree_record(geometry),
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
        "logical_scenario_cells": {
            cell: {
                "target_manifest_index_expected": job["expected_artifacts"]["target_manifest_index"],
                "target_manifest_identity_group": job["geometry_level"],
                "task_pressure_overlay_applied_in_static_stage": False,
            }
            for job in jobs
            for cell in job["scenario_cells"]
        },
    }
    manifest["payload_sha256"] = _canonical_sha(manifest)
    path = root / "fresh_static_binding_job_manifest_v2.json"
    write_json(path, manifest)
    return path, manifest


def _summary(root: Path, manifest_path: Path, manifest: dict, promotions: dict[str, dict]) -> Path:
    final = []
    for job in manifest["batch_jobs"]:
        promotion = promotions[str(job["job_id"])]
        final.append(
            {
                "job_id": job["job_id"],
                "geometry_level": job["geometry_level"],
                "scenario_cells": job["scenario_cells"],
                "attempt": 2,
                "attempt_tag": promotion["attempt_tag"],
                "attempt_artifacts": promotion["attempt_artifacts"],
                "returncode": 0,
                "batch_timeout_sec": BATCH_TIMEOUT_SEC,
                "timed_out": False,
                "termination_method": "not_required",
                "status": "completed_and_promoted",
                "promotion": promotion["record"],
            }
        )
    path = root / "fresh_static_binding_execution_summary_v2.json"
    write_json(
        path,
        {
            "schema": SUMMARY_SCHEMA,
            "job_manifest_sha256": file_sha256(manifest_path),
            "job_manifest_payload_sha256": manifest["payload_sha256"],
            "runner_sha256": file_sha256(Path(__file__).with_name("run_t32_descriptor_static_binding_v2.py")),
            "batch_timeout_sec": BATCH_TIMEOUT_SEC,
            "execution_failure_count": 0,
            "records": final,
            "final_records": final,
        },
    )
    return path


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="t32_descriptor_static_binding_v2_") as temporary:
        root = Path(temporary)

        def expected(*, family_stem_label: str, tag: str) -> dict[str, str]:
            return _fake_expected_paths(root, family_stem_label=family_stem_label, tag=tag)

        with patch("build_t32_descriptor_static_binding_job_manifest_v2._expected_batch_paths", expected):
            manifest_path, manifest = _manifest(root, expected)
            validate_job_manifest(manifest)
            assert runner_main(["--job-manifest", str(manifest_path), "--command-only"]) == 0
            assert not (root / "fresh_static_binding_execution_plan_v2.json").exists()

            promotions: dict[str, dict] = {}
            for job in manifest["batch_jobs"]:
                first = attempt_artifact_paths(job, 1)
                second = attempt_artifact_paths(job, 2)
                assert set(first.values()).isdisjoint(set(second.values()))
                _write_attempt_batch(root, artifacts=second, level=job["geometry_level"], profile=job["geometry_owner_profile_id"])
                _, second_tag, _ = _command_for_attempt(job, 2)
                record = _promote_attempt(
                    manifest_path=manifest_path,
                    manifest=manifest,
                    job=job,
                    attempt_number=2,
                    attempt_tag=second_tag,
                    artifacts=second,
                    output_dir=root,
                )
                promotions[str(job["job_id"])] = {
                    "record": record,
                    "attempt_tag": second_tag,
                    "attempt_artifacts": second,
                }
                try:
                    _promote_attempt(
                        manifest_path=manifest_path,
                        manifest=manifest,
                        job=job,
                        attempt_number=2,
                        attempt_tag=second_tag,
                        artifacts=second,
                        output_dir=root,
                    )
                except ContractError:
                    pass
                else:
                    raise AssertionError("immutable attempt promotion must reject overwrite")

            summary_path = _summary(root, manifest_path, manifest, promotions)
            gate = audit_manifest(manifest_path, execution_summary_path=summary_path)
            assert gate["passed"] and gate["gate_status"] == PASS_STATUS, gate["failure_reasons"]
            assert not (root / "fresh_static_binding_gate_v2.json").exists()

            stale_geometry = copy.deepcopy(manifest)
            Path(stale_geometry["input_artifacts"]["opening_aware_geometry"]["path"]).joinpath("geometry_contract.json").write_text(
                '{"version": 2}\n', encoding="ascii"
            )
            assert runner_main(["--job-manifest", str(manifest_path), "--command-only"]) == 2

        sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        termination_method = terminate_process_tree(sleeper)
        sleeper.wait(timeout=15)
        assert sleeper.poll() is not None
    print(f"t32 descriptor fresh-static v2 retry smoke: pass ({termination_method})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
