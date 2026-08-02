from __future__ import annotations

from copy import deepcopy

import pytest

from aerocity_method.contracts.io import canonical_sha256
from aerocity_method.evaluation.hm3d_exploration_admission import (
    P04_SCHEMA_VERSION,
    P05_SCHEMA_VERSION,
    assemble_p04_public_contract,
    assemble_p05_freeze,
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
