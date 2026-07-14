"""Synthetic fail-closed smoke for fresh G0/G1 descriptor static binding."""

from __future__ import annotations

import tempfile
from pathlib import Path

from audit_t32_descriptor_static_binding import PASS_STATUS, audit_manifest
from build_t32_descriptor_static_binding_job_manifest import (
    G0_PROFILE_ID,
    G1_PROFILE_ID,
    SCHEMA,
    current_static_binding_code_hashes,
)
from run_t32_descriptor_static_binding import main as runner_main
from t32_descriptor_causality_contract import SMOKE_SEED_BLOCK, file_sha256, load_json, write_json


SEEDS = list(SMOKE_SEED_BLOCK)


def _record(path: Path) -> dict[str, str]:
    return {"path": str(path), "sha256": file_sha256(path)}


def _write_gate(path: Path, status: str = "pass") -> None:
    write_json(path, {"gate_status": status})


def _write_batch(root: Path, *, level: str, profile: str) -> dict[str, str]:
    batch_root = root / level.lower()
    target_root = batch_root / "targets"
    target_root.mkdir(parents=True)
    manifests = []
    for offset, seed in enumerate(SEEDS):
        layout = target_root / f"seed_{seed}"
        layout.mkdir()
        shift = 0.0 if level == "G0" else 100.0
        targets = [[shift + float(offset * 10 + index), float(index), 10.0] for index in range(32)]
        hidden = layout / "hidden.json"
        write_json(hidden, {"targets": targets})
        manifests.append({"seed": seed, "hidden_manifest": str(hidden)})
    index = target_root / "manifest_index.json"
    write_json(index, {
        "gate_status": "pass_static_generation",
        "seeds": SEEDS,
        "target_counts": [32],
        "constraints": {"selected_composite_profile": profile},
        "manifests": manifests,
    })
    paths = {"target_manifest_index": str(index)}
    statuses = {
        "obstacle_gate": "pass",
        "visibility_gate": "pass",
        "leakage_gate": "pass",
        "aggregate_gate": "pass_selected_family_static_audits",
        "diversity_gate": "pass",
    }
    for label, status in statuses.items():
        path = batch_root / f"{label}.json"
        _write_gate(path, status)
        paths[label] = str(path)
    summary = batch_root / "batch_summary.json"
    write_json(summary, {
        "schema": "md_qd_swarm_plan02_selected_family_batch_runner_v1",
        "gate_status": "pass",
        "seeds": SEEDS,
        "selected_composite_profile": profile,
        "target_counts": [32],
    })
    paths["batch_summary"] = str(summary)
    paths["target_manifest_root"] = str(target_root)
    return paths


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="t32_descriptor_static_binding_") as temporary:
        root = Path(temporary)
        holdout = root / "holdout.json"
        write_json(holdout, {
            "schema": "md_qd_swarm_t32_plan02_profile_static_control_v3",
            "gate_status": "pass_static_profile_eligibility",
            "profile_reports": [{
                "profile": G1_PROFILE_ID,
                "descriptor_causality_probe_allowed": True,
                "eligible_for_descriptor_causality_smoke": True,
            }],
        })
        g0 = _write_batch(root, level="G0", profile=G0_PROFILE_ID)
        g1 = _write_batch(root, level="G1", profile=G1_PROFILE_ID)
        manifest = {
            "schema": SCHEMA,
            "evidence_scope": "fresh_train_innerdev_g0_g1_static_target_binding_only",
            "seeds": SEEDS,
            "execution": {
                "max_parallel_static_batches": 2,
                "target_count": 32,
                "runtime_or_training_allowed": False,
                "max_retries_per_batch": 1,
            },
            "input_artifacts": {"holdout_static_eligibility": _record(holdout)},
            "static_code_sha256": current_static_binding_code_hashes(),
            "batch_jobs": [
                {
                    "job_id": "g0_fresh_static_targets",
                    "geometry_level": "G0",
                    "geometry_owner_profile_id": G0_PROFILE_ID,
                    "family_stem_label": "g0_generator_neutral_base",
                    "scenario_cells": ["G0T0", "G0T1"],
                    "target_manifest_identity_group": "G0",
                    "command": ["python", "synthetic_g0"],
                    "expected_artifacts": g0,
                },
                {
                    "job_id": "g1_fresh_static_targets",
                    "geometry_level": "G1",
                    "geometry_owner_profile_id": G1_PROFILE_ID,
                    "family_stem_label": "g1_f1_f3_geometry_owner",
                    "scenario_cells": ["G1T0", "G1T1"],
                    "target_manifest_identity_group": "G1",
                    "command": ["python", "synthetic_g1"],
                    "expected_artifacts": g1,
                },
            ],
            "logical_scenario_cells": {
                "G0T0": {"target_manifest_index_expected": g0["target_manifest_index"], "target_manifest_identity_group": "G0", "task_pressure_overlay_applied_in_static_stage": False},
                "G0T1": {"target_manifest_index_expected": g0["target_manifest_index"], "target_manifest_identity_group": "G0", "task_pressure_overlay_applied_in_static_stage": False},
                "G1T0": {"target_manifest_index_expected": g1["target_manifest_index"], "target_manifest_identity_group": "G1", "task_pressure_overlay_applied_in_static_stage": False},
                "G1T1": {"target_manifest_index_expected": g1["target_manifest_index"], "target_manifest_identity_group": "G1", "task_pressure_overlay_applied_in_static_stage": False},
            },
        }
        manifest_path = root / "fresh_static_binding_job_manifest.json"
        write_json(manifest_path, manifest)
        assert runner_main(["--job-manifest", str(manifest_path), "--command-only"]) == 0
        passing = audit_manifest(manifest_path)
        assert passing["passed"], passing["failure_reasons"]
        assert passing["gate_status"] == PASS_STATUS
        assert passing["within_g_t0_t1_target_identity_verified"]

        _write_gate(Path(g1["visibility_gate"]), "fail")
        failing = audit_manifest(manifest_path)
        assert not failing["passed"]
        assert any("G1:visibility_gate" in item for item in failing["failure_reasons"])
        assert not failing["fresh_binding_eligible_for_descriptor_smoke"]
    print("t32 descriptor fresh-static binding smoke: pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
