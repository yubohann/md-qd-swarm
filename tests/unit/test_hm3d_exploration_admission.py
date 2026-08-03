from __future__ import annotations

from copy import deepcopy

import pytest

from aerocity_method.contracts.io import canonical_sha256
from aerocity_method.evaluation.hm3d_exploration_admission import (
    P04_SCHEMA_VERSION,
    P05_SCHEMA_VERSION,
    assemble_p04_public_contract,
    assemble_p05_freeze,
    assemble_target_free_p03_p04_p05,
)
from aerocity_method.runtime.sensors import SensorProfile


def _p01() -> dict[str, object]:
    rows = [
        ("00001-alpha", "train"),
        ("00002-beta", "validation"),
        ("00003-gamma", "test"),
    ]
    return {
        "kind": "asset_lock",
        "payload": {
            "dataset_version": "hm3d-v0.2",
            "license_id": "academic",
            "scenes": [
                {"scene_id": scene, "split": split, "sha256": canonical_sha256(scene)}
                for scene, split in rows
            ],
        },
    }


def _p06(*, camera: bool = False) -> dict[str, object]:
    profile = (
        SensorProfile(
            "depth-diagnostic",
            "low_resolution_depth",
            5.0,
            ("transit", "observe"),
            ("depth", "source_observation_id"),
            width=96,
            height=96,
            depth_enabled=True,
        )
        if camera
        else SensorProfile(
            "sparse-range-3d-vfov90",
            "sparse_range_3d",
            10.0,
            ("transit", "observe"),
            ("range_points", "source_observation_id"),
            range_enabled=True,
        )
    )
    return {
        "evidence_class": "real_runtime_measurement",
        "runtime_run_id": "real-isaac-h15",
        "source_observation_binding": True,
        "selected_profile": profile.to_dict(),
        "selected_profile_hash": profile.entitlement_hash,
    }


def test_p04_p05_freeze_target_free_camera_free_common_protocol() -> None:
    p04 = assemble_p04_public_contract(_p01(), _p06())
    p05 = assemble_p05_freeze(_p01(), p04)
    assert p04["schema_version"] == P04_SCHEMA_VERSION
    assert p04["no_manual_per_scene_goal_points"] is True
    assert p04["sensor_profile"]["depth_enabled"] is False
    assert p05["schema_version"] == P05_SCHEMA_VERSION
    assert p05["scene_counts"] == {"test": 1, "train": 1, "validation": 1}
    assert p05["evaluation_contract"]["metric_id"] == "Explored-Free-Flight-Volume-AUC_time"
    assert p05["test_used_for_development"] is False


def test_p04_rejects_camera_or_non_runtime_p06() -> None:
    with pytest.raises(ValueError, match="sparse_range_3d"):
        assemble_p04_public_contract(_p01(), _p06(camera=True))
    invalid = _p06()
    invalid["evidence_class"] = "protocol_only"
    with pytest.raises(ValueError, match="real runtime"):
        assemble_p04_public_contract(_p01(), invalid)


def test_p05_rejects_wrong_p04_and_empty_split() -> None:
    with pytest.raises(ValueError, match="requires a P04"):
        assemble_p05_freeze(_p01(), {"schema_version": "wrong"})
    invalid_p01 = deepcopy(_p01())
    payload = invalid_p01["payload"]
    assert isinstance(payload, dict)
    scenes = payload["scenes"]
    assert isinstance(scenes, list)
    scenes[-1]["split"] = "train"
    with pytest.raises(ValueError, match="nonempty"):
        assemble_p05_freeze(invalid_p01, assemble_p04_public_contract(_p01(), _p06()))


def _p02() -> dict[str, object]:
    return {
        "kind": "runtime_aba_reset",
        "measured": True,
        "synthetic": False,
        "payload": {
            "evidence_class": "real_runtime_measurement",
            "vehicle_collider_sha256": "b" * 64,
            "aba_reset": {"passed": True},
        },
    }


def _scene_witnesses(scene_id: str, source_hash: str) -> tuple[dict[str, object], ...]:
    collision_hash = "c" * 64
    flight_hash = "d" * 64
    audit = {
        "schema_version": "hm3d-collision-flight-space-audit-v1",
        "synthetic": False,
        "scene_id": scene_id,
        "source_glb_sha256": source_hash,
        "collision_usd_sha256": collision_hash,
        "flight_space_manifest_hash": flight_hash,
        "audit_sha256": "e" * 64,
        "dimension": 3,
        "representation": "voxel_esdf_3d",
        "resolution_m": 0.25,
        "vehicle_clearance_m": 0.30,
        "flight_space": {
            "flight_space_manifest_hash": "f" * 64,
            "free_flight_volume_m3": 11.5,
            "representation": "voxel_esdf_3d",
            "resolution_m": 0.25,
            "vehicle_clearance_m": 0.30,
            "outside_space_rejected": True,
            "physx_collision_replay_required": True,
        },
    }
    replay = {
        "schema_version": "hm3d-cf2x-physx-collision-replay-v1",
        "status": "COLLISION_REPLAY_PASSED",
        "passed": True,
        "measured": True,
        "synthetic": False,
        "scene_id": scene_id,
        "source_glb_sha256": source_hash,
        "collision_usd_sha256": collision_hash,
        "cf2x_usd_sha256": "b" * 64,
    }
    vertical = {
        "schema_version": "hm3d-p03-target-free-vertical-counterfactual-v1",
        "status": "P03_VERTICAL_COUNTERFACTUAL_COMPLETE",
        "evidence_class": "real_runtime",
        "synthetic": False,
        "scene_id": scene_id,
        "source_glb_sha256": source_hash,
        "collision_usd_sha256": collision_hash,
        "flight_space_manifest_hash": flight_hash,
        "sensor_profile": "sparse-range-3d-vfov90",
        "counterfactual_sha256": "a" * 64,
        "fixed_altitude_counterfactual": {"run": True},
        "vertical_geometry_probe": {"free_height_only_confirmed_free_voxels": 4},
        "free_height": {"accepted_range_receipts_total": 8},
        "fixed_height": {"accepted_range_receipts_total": 7},
    }
    return audit, replay, vertical


def test_target_free_p03_p04_p05_binds_real_scene_evidence_without_depth_or_goals() -> None:
    p01 = _p01()
    payload = p01["payload"]
    assert isinstance(payload, dict)
    train = payload["scenes"][0]
    validation = payload["scenes"][1]
    train_witnesses = _scene_witnesses(train["scene_id"], train["sha256"])
    validation_witnesses = _scene_witnesses(validation["scene_id"], validation["sha256"])
    p03, p04, p05 = assemble_target_free_p03_p04_p05(
        p01,
        _p02(),
        _p06(),
        (train_witnesses[0], validation_witnesses[0]),
        (train_witnesses[1], validation_witnesses[1]),
        (train_witnesses[2], validation_witnesses[2]),
    )
    signed_p03 = dict(p03)
    assert signed_p03.pop("p03_artifact_sha256") == canonical_sha256(signed_p03)
    signed_p04 = dict(p04)
    assert signed_p04.pop("public_contract_sha256") == canonical_sha256(signed_p04)
    assert p04["evaluation_denominator_sha256"] == canonical_sha256(p03["scenes"])
    assert p05["p03_artifact_sha256"] == p03["p03_artifact_sha256"]
    assert p05["public_contract_sha256"] == p04["public_contract_sha256"]
    assert all("depth" not in row and "goal" not in row for row in p03["scenes"])


def test_target_free_p03_rejects_collision_hash_drift() -> None:
    p01 = _p01()
    payload = p01["payload"]
    assert isinstance(payload, dict)
    train = payload["scenes"][0]
    validation = payload["scenes"][1]
    train_witnesses = _scene_witnesses(train["scene_id"], train["sha256"])
    validation_witnesses = _scene_witnesses(validation["scene_id"], validation["sha256"])
    bad_replay = deepcopy(validation_witnesses[1])
    bad_replay["collision_usd_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="collision replay"):
        assemble_target_free_p03_p04_p05(
            p01,
            _p02(),
            _p06(),
            (train_witnesses[0], validation_witnesses[0]),
            (train_witnesses[1], bad_replay),
            (train_witnesses[2], validation_witnesses[2]),
        )
