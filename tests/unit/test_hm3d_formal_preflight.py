from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from aerocity_method.contracts.io import canonical_sha256
from aerocity_method.evaluation.hm3d_preflight import (
    FORMAL_MATRIX_METHODS,
    MECHANISM_VARIANTS,
    METHOD_CORE,
    PHASE_SPECS,
    PREFLIGHT_ARTIFACT_SCHEMA_VERSION,
    PREFLIGHT_EVIDENCE_SCHEMA_VERSION,
    TASK_VALIDITY_METHODS,
    HM3DFormalPreflightEvidence,
    audit_hm3d_formal_preflight,
    audit_preflight_contract,
    load_preflight_protocol,
)
from aerocity_method.runtime.sensors import SENSOR_PILOT_MODES, SensorProfile

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = ROOT / "configs" / "hm3d" / "hm3d_formal_preflight_protocol.json"
SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, content: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return _sha(path)


def _profile(mode: str) -> SensorProfile:
    if mode == "physics_only":
        return SensorProfile("physics", mode, 0.0, (), ())
    if mode == "sparse_range_3d":
        return SensorProfile(
            "range",
            mode,
            10.0,
            ("transit", "observe", "dwell", "map_update"),
            ("range_points", "source_observation_id"),
            range_enabled=True,
        )
    if mode == "low_resolution_depth":
        return SensorProfile(
            "depth-low",
            mode,
            5.0,
            ("transit", "observe", "dwell"),
            ("depth", "source_observation_id"),
            width=96,
            height=96,
            depth_enabled=True,
        )
    if mode == "depth_256":
        return SensorProfile(
            "depth-control",
            mode,
            5.0,
            ("transit", "observe", "dwell"),
            ("depth", "source_observation_id"),
            width=256,
            height=256,
            depth_enabled=True,
        )
    return SensorProfile(
        "rgbd-event",
        mode,
        5.0,
        ("observe", "dwell"),
        ("rgb", "depth", "source_observation_id"),
        width=128,
        height=128,
        rgb_enabled=True,
        depth_enabled=True,
    )


def _sensor_row(fleet_size: int, mode: str) -> dict[str, Any]:
    profile = _profile(mode)
    observations = [0] * fleet_size if mode == "physics_only" else [10] * fleet_size
    return {
        "comparison_id": "h15-real-run",
        "scene_id": "scene-train",
        "episode_id": "episode-h15",
        "fleet_size": fleet_size,
        "profile": profile.to_dict(),
        "physics_dt_s": 0.01,
        "planned_episodes": 1,
        "executed_episodes": 1,
        "failed_episodes": 0,
        "physics_real_time_factor": 1.0,
        "environment_steps_per_s": 100.0,
        "sensor_frames_per_s": 0.0 if mode == "physics_only" else 20.0,
        "render_time_s": 0.0 if mode == "physics_only" else 0.2,
        "transfer_time_s": 0.0 if mode == "physics_only" else 0.1,
        "gpu_memory_mb": 100.0,
        "cpu_memory_mb": 200.0,
        "dropped_frames": 0,
        "observations_per_agent": observations,
        "confirmed_recall_auc_time": 0.4,
        "wall_clock_to_quality_s": 2.0,
    }


def _runtime_identity() -> dict[str, Any]:
    return {
        "evidence_class": "real_runtime_measurement",
        "runtime_run_id": "hm3d-run-20260731-001",
        "runtime_command_sha256": SHA_A,
    }


def _denominator() -> dict[str, int]:
    return {
        "planned": 1,
        "executed": 1,
        "failed": 0,
        "timeout": 0,
        "oom": 0,
        "other_failed": 0,
    }


def _artifact(
    root: Path,
    phase_id: str,
    kind: str,
    origin: str,
    payload: dict[str, Any],
) -> dict[str, str]:
    path = root / "artifacts" / f"{phase_id}.json"
    envelope = {
        "schema_version": PREFLIGHT_ARTIFACT_SCHEMA_VERSION,
        "phase_id": phase_id,
        "kind": kind,
        "origin": origin,
        "measured": True,
        "synthetic": False,
        "denominator_complete": True,
        "payload": payload,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(envelope), encoding="utf-8")
    return {
        "phase_id": phase_id,
        "kind": kind,
        "origin": origin,
        "path": str(path.relative_to(root)),
        "sha256": _sha(path),
    }


def _build_evidence(tmp_path: Path, *, include_results: bool = False) -> dict[str, Any]:
    protocol = load_preflight_protocol(PROTOCOL_PATH)
    license_path = tmp_path / "private_assets" / "HM3D_LICENSE.txt"
    license_hash = _write(license_path, "HM3D access and license audit record")
    scene_files: dict[str, Path] = {}
    scene_splits = {
        "scene-train": "train",
        "scene-validation": "validation",
        "scene-test": "test",
    }
    for scene_id in scene_splits:
        path = tmp_path / "private_assets" / f"{scene_id}.glb"
        _write(path, f"official HM3D bytes for {scene_id}")
        scene_files[scene_id] = path
    scene_rows = [
        {
            "scene_id": scene_id,
            "split": split,
            "asset_origin": "official_hm3d",
            "path": str(scene_files[scene_id].relative_to(tmp_path)),
            "sha256": _sha(scene_files[scene_id]),
        }
        for scene_id, split in scene_splits.items()
    ]
    assignments = [
        {
            "scene_id": row["scene_id"],
            "split": row["split"],
            "asset_sha256": row["sha256"],
        }
        for row in scene_rows
    ]
    assignments.sort(key=lambda row: row["scene_id"])
    split_hash = canonical_sha256(assignments)
    flight_hashes = {
        scene_id: hashlib.sha256(f"flight-{scene_id}".encode()).hexdigest()
        for scene_id in scene_splits
    }
    target_generator_hash = SHA_B

    p01 = {
        "evidence_class": "source_license_audit",
        "dataset_version": "hm3d-v0.2",
        "license_id": "HM3D-DATA-TERMS",
        "license_record_path": str(license_path.relative_to(tmp_path)),
        "license_sha256": license_hash,
        "source_url": "https://aihabitat.org/datasets/hm3d/",
        "raw_assets_redistributed": False,
        "repository_included": False,
        "conversion_tool": {"tool_id": "habitat-sim", "version": "0.3.3", "sha256": SHA_C},
        "scenes": scene_rows,
    }
    p02 = {
        **_runtime_identity(),
        "length_unit_m": 1.0,
        "source_up_axis": "Y",
        "runtime_up_axis": "Z",
        "coordinate_transform_sha256": SHA_A,
        "gravity_m_s2": [0.0, 0.0, -9.81],
        "vehicle_envelope_m": [0.11, 0.11, 0.04],
        "simulator_id": "habitat-sim-isaac-bridge",
        "simulator_version": "runtime-v1",
        "controller_sha256": SHA_B,
        "dynamics_sha256": SHA_C,
        "vehicle_collider_sha256": SHA_A,
        "aba_reset": {
            "scene_a_id": "scene-train",
            "scene_b_id": "scene-validation",
            "a1_fingerprint": SHA_A,
            "b_fingerprint": SHA_B,
            "a2_fingerprint": SHA_A,
            "components": [
                "scene",
                "collider",
                "contact",
                "sensor",
                "rng",
                "controller",
                "reset_state",
            ],
            "passed": True,
        },
    }
    p03_scenes = []
    for row in scene_rows:
        if row["split"] == "test":
            continue
        p03_scenes.append(
            {
                "scene_id": row["scene_id"],
                "source_geometry_sha256": row["sha256"],
                "flight_space_manifest_hash": flight_hashes[row["scene_id"]],
                "representation": "voxel_esdf_3d",
                "dimension": 3,
                "resolution_m": 0.05,
                "collision_geometry_sha256": SHA_A,
                "free_flight_validated": True,
                "generator_version": "flight-space-v1",
                "vehicle_clearance_m": 0.1,
                "vertical_span_m": 3.0,
                "free_flight_volume_m3": 100.0,
                "connected_height_band_count": 3,
                "vertical_opportunity_fraction": 0.2,
                "fixed_altitude_control_run": True,
                "fixed_altitude_control_delta": 0.1,
                "aerial_view_count": 20,
                "mesh_collision_consistent": True,
                "collision_replay_passed": True,
                "invalid_depth_fraction": 0.01,
                "mesh_hole_fraction": 0.01,
            }
        )
    p03 = {
        **_runtime_identity(),
        "navmesh_authorizes_flight": False,
        "admission_scope": "stratified_development_cohort",
        "scenes": p03_scenes,
    }
    p04_episodes = []
    for scene_id in ("scene-train", "scene-validation"):
        p04_episodes.append(
            {
                "episode_id": f"opportunity-{scene_id}",
                "scene_id": scene_id,
                "source_geometry_sha256": _sha(scene_files[scene_id]),
                "flight_space_manifest_hash": flight_hashes[scene_id],
                "targets_total": 8,
                "observable_targets": 8,
                "opportunities_total": 16,
                "zero_opportunity_targets": 0,
                "source_observation_ids_total": 32,
                "reachable": True,
                "range": True,
                "fov": True,
                "los": True,
                "surface_orientation": True,
                "dwell": True,
                "source_observation_binding": True,
                "method_private_truth_fields": [],
            }
        )
    p04 = {
        **_runtime_identity(),
        "target_generator_sha256": target_generator_hash,
        "split_manifest_sha256": split_hash,
        "episodes": p04_episodes,
    }
    p05 = {
        "evidence_class": "source_license_audit",
        "official_split_provenance": "official-hm3d-scene-split-v0.2",
        "dataset_version": "hm3d-v0.2",
        "scene_assignments": assignments,
        "split_manifest_sha256": split_hash,
        "target_generator_sha256": target_generator_hash,
        "target_seed_manifest_sha256": SHA_A,
        "difficulty_distribution_sha256": SHA_B,
        "run_partition": "development",
        "test_used_for_development": False,
        "test_access_count_before_freeze": 0,
    }
    selected = _profile("sparse_range_3d")
    comparison_methods = set(FORMAL_MATRIX_METHODS) | set(MECHANISM_VARIANTS)
    p06 = {
        **_runtime_identity(),
        "source_observation_binding": True,
        "selection_partition": "validation",
        "records": [
            _sensor_row(fleet, mode)
            for fleet in (2, 4, 6)
            for mode in SENSOR_PILOT_MODES
        ],
        "selected_profile": selected.to_dict(),
        "entitlements": [
            {"method_id": method, "profile_hash": selected.entitlement_hash}
            for method in sorted(comparison_methods)
        ],
    }
    p07_rows = []
    for index, method in enumerate(TASK_VALIDITY_METHODS):
        is_oracle = method == "evaluator_oracle"
        p07_rows.append(
            {
                "method_id": method,
                "deployed": True,
                "reads_private_truth": is_oracle,
                "oracle_only": is_oracle,
                "ranked": not is_oracle,
                "budget_sha256": SHA_A,
                "sensor_profile_sha256": selected.entitlement_hash,
                **_denominator(),
                "confirmed_recall_auc_time": 0.1 + 0.05 * index,
                "final_confirmed_recall": 0.1 + 0.1 * index,
            }
        )
    p07 = {
        **_runtime_identity(),
        "partition": "validation",
        "budget_sha256": SHA_A,
        "sensor_profile_sha256": selected.entitlement_hash,
        "primary_metric": "Episode-Confirmed-Recall-AUC_time",
        "rows": p07_rows,
        "task_validity_passed": True,
    }
    variant_auc = {
        "no_qd": 0.30,
        "realised_qd": 0.42,
        "no_rfg": 0.34,
        "rfg": 0.46,
        "rb_sf_sac_reference": 0.39,
        "rb_sf_sac_selected": 0.50,
    }
    p08_rows = [
        {
            "variant_id": variant,
            "configuration_sha256": hashlib.sha256(variant.encode()).hexdigest(),
            "budget_sha256": SHA_A,
            "sensor_profile_sha256": selected.entitlement_hash,
            **_denominator(),
            "confirmed_recall_auc_time": variant_auc[variant],
            "receipt_only_supervision": variant in {"rfg", "rb_sf_sac_selected"},
        }
        for variant in MECHANISM_VARIANTS
    ]
    method_core_hash = SHA_C
    p08 = {
        **_runtime_identity(),
        "partition": "validation",
        "budget_sha256": SHA_A,
        "sensor_profile_sha256": selected.entitlement_hash,
        "primary_metric": "Episode-Confirmed-Recall-AUC_time",
        "paired_independent_units": 6,
        "rows": p08_rows,
        "selection_gain": 0.12,
        "selection_regret": 0.03,
        "archive_build_time_s": 10.0,
        "archive_bytes": 1024,
        "receipt_utilization": 0.7,
        "negative_transfer_rate": 0.05,
        "negative_transfer_limit": 0.1,
        "calibration_error": 0.08,
        "tuning_iterations": 1,
        "adjustment_log": [
            {
                "iteration": 1,
                "change": "validation-only descriptor and fragment audit",
                "partition": "validation",
                "configuration_sha256": method_core_hash,
            }
        ],
        "selected_method_core_sha256": method_core_hash,
        "mainline_components_removed": [],
        "mechanism_pilot_passed": True,
    }
    p09 = {
        "evidence_class": "frozen_protocol",
        "frozen": True,
        "freeze_timestamp": "2026-07-31T23:59:00+08:00",
        "protocol_hash": protocol.protocol_hash,
        "code_snapshot_sha256": SHA_A,
        "scene_manifest_sha256": split_hash,
        "target_generator_sha256": target_generator_hash,
        "sensor_profile_sha256": selected.entitlement_hash,
        "dynamics_sha256": SHA_C,
        "controller_sha256": SHA_B,
        "method_core_sha256": method_core_hash,
        "budget_sha256": SHA_A,
        "physical_time_s": 120.0,
        "planner_calls": 120,
        "candidate_count": 16,
        "compute_cap_s": 1.0,
        "memory_cap_mb": 12000.0,
        "seeds": [11, 22, 33],
        "primary_metric": "Episode-Confirmed-Recall-AUC_time",
        "coverage_role": "diagnostic_only",
        "statistical_test": "paired-bootstrap-with-holm-correction",
        "alpha": 0.05,
        "target_power": 0.8,
        "test_access_count_before_freeze": 0,
        "aerocity_bench_accesses": [],
    }
    p09["freeze_sha256"] = canonical_sha256(p09)
    payloads = [p01, p02, p03, p04, p05, p06, p07, p08, p09]
    artifacts = [
        _artifact(tmp_path, phase, kind, origin, payload)
        for (phase, kind, origin), payload in zip(PHASE_SPECS[:9], payloads, strict=True)
    ]
    if include_results:
        result_rows = []
        for method in FORMAL_MATRIX_METHODS:
            for fleet in (2, 4, 6):
                for seed in p09["seeds"]:
                    is_oracle = method == "evaluator_oracle"
                    raw_result = (
                        tmp_path
                        / "raw_results"
                        / f"{method}-{fleet}-scene-test-{seed}.json"
                    )
                    raw_payload = {
                        "method_id": method,
                        "fleet_size": fleet,
                        "scene_id": "scene-test",
                        "seed": seed,
                        "confirmed_recall_auc_time": 0.5,
                        "status": "SUCCESS",
                    }
                    raw_hash = _write(raw_result, json.dumps(raw_payload))
                    result_rows.append(
                        {
                            "method_id": method,
                            "fleet_size": fleet,
                            "scene_id": "scene-test",
                            "seed": seed,
                            "budget_sha256": SHA_A,
                            "sensor_profile_sha256": selected.entitlement_hash,
                            "reads_private_truth": is_oracle,
                            "ranked": not is_oracle,
                            **_denominator(),
                            "confirmed_recall_auc_time": 0.5,
                            "collision_count": 0,
                            "communication_failure_count": 0,
                            "energy_used_j": 100.0,
                            "raw_result_path": str(raw_result.relative_to(tmp_path)),
                            "raw_result_sha256": raw_hash,
                        }
                    )
        p10 = {
            **_runtime_identity(),
            "freeze_sha256": p09["freeze_sha256"],
            "run_partition": "test",
            "scene_ids": ["scene-test"],
            "seeds": p09["seeds"],
            "fleet_sizes": [2, 4, 6],
            "method_ids": list(FORMAL_MATRIX_METHODS),
            "test_scene_admissions": [
                {
                    "scene_id": "scene-test",
                    "source_geometry_sha256": _sha(scene_files["scene-test"]),
                    "representation": "voxel_esdf_3d",
                    "dimension": 3,
                    "free_flight_validated": True,
                    "vertical_span_m": 3.0,
                    "free_flight_volume_m3": 100.0,
                    "connected_height_band_count": 3,
                    "aerial_view_count": 20,
                    "mesh_collision_consistent": True,
                    "collision_replay_passed": True,
                    "invalid_depth_fraction": 0.01,
                    "mesh_hole_fraction": 0.01,
                }
            ],
            "rows": result_rows,
        }
        artifacts.append(_artifact(tmp_path, *PHASE_SPECS[9], p10))
    return {
        "schema_version": PREFLIGHT_EVIDENCE_SCHEMA_VERSION,
        "protocol_hash": protocol.protocol_hash,
        "requested_gate": "formal_results" if include_results else "formal_experiment_start",
        "method_core": METHOD_CORE,
        "aerocity_bench_accesses": [],
        "artifacts": artifacts,
    }


def _audit(tmp_path: Path, evidence_payload: dict[str, Any]) -> dict[str, Any]:
    protocol = load_preflight_protocol(PROTOCOL_PATH)
    evidence = HM3DFormalPreflightEvidence.from_dict(evidence_payload)
    return audit_hm3d_formal_preflight(protocol, evidence, evidence_root=tmp_path)


def _mutate_artifact(
    tmp_path: Path,
    evidence: dict[str, Any],
    phase_id: str,
    mutate: Any,
) -> None:
    reference = next(row for row in evidence["artifacts"] if row["phase_id"] == phase_id)
    path = tmp_path / reference["path"]
    envelope = json.loads(path.read_text(encoding="utf-8"))
    mutate(envelope)
    path.write_text(json.dumps(envelope), encoding="utf-8")
    reference["sha256"] = _sha(path)


def test_contract_is_complete_without_claiming_runtime():
    protocol = load_preflight_protocol(PROTOCOL_PATH)
    report = audit_preflight_contract(protocol)
    assert report["status"] == "CONTRACT_PASS"
    assert report["formal_experiment_start_requires"] == [row[0] for row in PHASE_SPECS[:9]]
    assert report["formal_results_require"] == [row[0] for row in PHASE_SPECS]


def test_missing_runtime_evidence_is_not_ready(tmp_path):
    protocol = load_preflight_protocol(PROTOCOL_PATH)
    report = audit_hm3d_formal_preflight(protocol, None, evidence_root=tmp_path)
    assert report["status"] == "RUNTIME_NOT_READY"
    assert report["formal_experiment_start_authorized"] is False
    assert report["formal_results_authorized"] is False
    assert report["failure_attribution_status"] == "ATTRIBUTION_UNRESOLVED"


def test_p01_through_p09_authorize_start_but_not_results(tmp_path):
    report = _audit(tmp_path, _build_evidence(tmp_path))
    assert report["status"] == "FORMAL_EXPERIMENT_READY"
    assert report["formal_experiment_start_authorized"] is True
    assert report["formal_results_authorized"] is False
    assert report["phases"][-1]["reasons"] == ["EVIDENCE_MISSING"]


def test_complete_holdout_matrix_authorizes_results(tmp_path):
    report = _audit(tmp_path, _build_evidence(tmp_path, include_results=True))
    assert report["status"] == "FORMAL_RESULTS_READY"
    assert report["formal_results_authorized"] is True


@pytest.mark.parametrize(
    ("phase_id", "mutate", "message"),
    [
        ("P01", lambda row: row["payload"].update(raw_assets_redistributed=True), "redistributed"),
        ("P02", lambda row: row["payload"].update(length_unit_m=0.01), "meters"),
        (
            "P02",
            lambda row: row["payload"]["aba_reset"].update(a2_fingerprint=SHA_C),
            "fingerprints differ",
        ),
        ("P03", lambda row: row["payload"].update(navmesh_authorizes_flight=True), "navmesh"),
        (
            "P04",
            lambda row: row["payload"]["episodes"][0].update(zero_opportunity_targets=1),
            "zero-opportunity",
        ),
        (
            "P04",
            lambda row: row["payload"]["episodes"][0].update(source_observation_binding=False),
            "opportunity chain",
        ),
        ("P05", lambda row: row["payload"].update(test_used_for_development=True), "test scenes"),
        ("P06", lambda row: row["payload"]["records"].pop(), "H15 pilot"),
        ("P07", lambda row: row["payload"]["rows"][0].update(deployed=False), "undeployed"),
        (
            "P08",
            lambda row: row["payload"].update(mainline_components_removed=["rfg"]),
            "cannot delete",
        ),
        (
            "P09",
            lambda row: row["payload"].update(test_access_count_before_freeze=1),
            "test scenes",
        ),
    ],
)
def test_preflight_fails_closed_for_invalid_phase_evidence(
    tmp_path, phase_id, mutate, message
):
    evidence = _build_evidence(tmp_path)
    _mutate_artifact(tmp_path, evidence, phase_id, mutate)
    report = _audit(tmp_path, evidence)
    phase = next(row for row in report["phases"] if row["phase_id"] == phase_id)
    assert phase["status"] == "RUNTIME_NOT_READY"
    assert message.casefold() in " ".join(phase["reasons"]).casefold()
    assert report["formal_experiment_start_authorized"] is False


def test_asset_hash_is_recomputed_from_the_real_file(tmp_path):
    evidence = _build_evidence(tmp_path)
    (tmp_path / "private_assets" / "scene-train.glb").write_text("changed", encoding="utf-8")
    report = _audit(tmp_path, evidence)
    p01 = report["phases"][0]
    assert p01["status"] == "RUNTIME_NOT_READY"
    assert "hash mismatch" in " ".join(p01["reasons"])


def test_synthetic_envelope_and_fixture_runtime_identity_are_rejected(tmp_path):
    evidence = _build_evidence(tmp_path)
    _mutate_artifact(tmp_path, evidence, "P03", lambda row: row.update(synthetic=True))
    report = _audit(tmp_path, evidence)
    assert "synthetic" in " ".join(report["phases"][2]["reasons"])

    evidence = _build_evidence(tmp_path / "second")
    _mutate_artifact(
        tmp_path / "second",
        evidence,
        "P03",
        lambda row: row["payload"].update(runtime_run_id="fixture-run"),
    )
    report = _audit(tmp_path / "second", evidence)
    assert "fixture" in " ".join(report["phases"][2]["reasons"])


def test_sensor_entitlement_mismatch_is_rejected(tmp_path):
    evidence = _build_evidence(tmp_path)
    _mutate_artifact(
        tmp_path,
        evidence,
        "P06",
        lambda row: row["payload"]["entitlements"][0].update(profile_hash=SHA_A),
    )
    report = _audit(tmp_path, evidence)
    assert "unequal sensor" in " ".join(report["phases"][5]["reasons"])
    assert report["failure_attribution_status"] == "TASK_INVALID_OR_UNCALIBRATED"


def test_tampered_freeze_hash_and_incomplete_holdout_denominator_are_rejected(tmp_path):
    evidence = _build_evidence(tmp_path, include_results=True)
    _mutate_artifact(
        tmp_path,
        evidence,
        "P09",
        lambda row: row["payload"].update(physical_time_s=121.0),
    )
    report = _audit(tmp_path, evidence)
    assert "tampered" in " ".join(report["phases"][8]["reasons"])
    assert report["formal_results_authorized"] is False

    evidence = _build_evidence(tmp_path / "denominator", include_results=True)
    _mutate_artifact(
        tmp_path / "denominator",
        evidence,
        "P10",
        lambda row: row["payload"]["rows"][0].update(planned=2),
    )
    report = _audit(tmp_path / "denominator", evidence)
    assert "denominator" in " ".join(report["phases"][9]["reasons"])


def test_evidence_manifest_forbids_aerocity_bench_access(tmp_path):
    payload = _build_evidence(tmp_path)
    payload["aerocity_bench_accesses"] = ["read-scene"]
    with pytest.raises(ValueError, match="AeroCityBench"):
        HM3DFormalPreflightEvidence.from_dict(payload)
