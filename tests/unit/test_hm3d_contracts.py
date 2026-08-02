from __future__ import annotations

import json
from pathlib import Path

import pytest

from aerocity_method.adapters.hm3d import (
    HM3DFlightSpaceRecord,
    HM3DOpportunityRecord,
    HM3DSceneRecord,
    HM3DSplitManifest,
    HM3DTaskEpisodeRecord,
    HM3DThreeDAdmission,
    HM3DThreeDSuitabilityAudit,
    load_hm3d_protocol,
)
from aerocity_method.contracts.io import canonical_sha256
from aerocity_method.contracts.privacy import PublicBoundaryError, walk_public_payload

_HASH = "a" * 64


def _scene(scene_id: str, split: str) -> HM3DSceneRecord:
    return HM3DSceneRecord(
        scene_id=scene_id,
        split=split,
        asset_sha256=_HASH,
        source_version="hm3d-v0.2",
        coordinate_frame="hm3d-meters-y-up",
        bounds_m=(10.0, 8.0, 3.0),
        flight_space_manifest_hash=_HASH,
    )


def _flight_space(scene_id: str) -> HM3DFlightSpaceRecord:
    return HM3DFlightSpaceRecord(
        scene_id=scene_id,
        source_geometry_sha256=_HASH,
        manifest_hash=_HASH,
        representation="voxel_esdf_3d",
        dimension=3,
        resolution_m=0.1,
        collision_geometry_sha256=_HASH,
        free_flight_validated=True,
        generator_version="flight-gen-v1",
    )


def _eligible_audit(scene_id: str) -> HM3DThreeDSuitabilityAudit:
    return HM3DThreeDSuitabilityAudit(
        scene_id=scene_id,
        source_geometry_sha256=_HASH,
        flight_space_manifest_hash=_HASH,
        vehicle_clearance_m=0.2,
        vertical_span_m=2.5,
        free_flight_volume_m3=24.0,
        connected_height_band_count=3,
        vertical_opportunity_fraction=0.4,
        fixed_altitude_control_delta=0.12,
        fixed_altitude_comparison="material_3d_pressure",
        verdict="eligible",
        audit_version="audit-v1",
        evidence_sha256=_HASH,
    )


def test_hm3d_protocol_is_explicitly_protocol_only():
    root = Path(__file__).resolve().parents[2]
    protocol = load_hm3d_protocol(
        root / "configs" / "hm3d" / "hm3d_multi_uav_search_protocol.json"
    )
    assert protocol["status"] == "protocol_only"
    assert protocol["task_interface"].endswith("active-search-3d")
    assert all(protocol["three_d_admission"].values())


def test_hm3d_protocol_rejects_a_weakened_3d_admission_contract(tmp_path):
    root = Path(__file__).resolve().parents[2]
    payload = json.loads(
        (root / "configs" / "hm3d" / "hm3d_multi_uav_search_protocol.json").read_text(
            encoding="utf-8"
        )
    )
    payload["three_d_admission"]["requires_fixed_altitude_control"] = False
    path = tmp_path / "weakened_protocol.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="cannot be weakened"):
        load_hm3d_protocol(path)


def test_split_manifest_rejects_scene_overlap_after_canonicalization():
    manifest = HM3DSplitManifest("HM3D", "v0.2", "manifest-v1", (_scene("scene-a", "train"),))
    manifest.validate_disjoint()
    with pytest.raises(ValueError, match="unique"):
        HM3DSplitManifest(
            "HM3D",
            "v0.2",
            "manifest-v1",
            (_scene("scene-a", "train"), _scene("scene-a", "test")),
        )

    with pytest.raises(ValueError, match="unique"):
        HM3DSplitManifest(
            "HM3D",
            "v0.2",
            "manifest-v1",
            (_scene("scene-a", "train"), _scene(" scene-a ", "test")),
        )


def test_2d_navmesh_cannot_authorize_free_flight():
    with pytest.raises(ValueError, match="3D"):
        HM3DFlightSpaceRecord(
            scene_id="scene-a",
            source_geometry_sha256=_HASH,
            manifest_hash=_HASH,
            representation="2d_navmesh",
            dimension=2,
            resolution_m=0.1,
            collision_geometry_sha256=_HASH,
            free_flight_validated=True,
            generator_version="flight-gen-v1",
        )


def test_unvalidated_flight_space_fails_closed():
    with pytest.raises(ValueError, match="unvalidated"):
        HM3DFlightSpaceRecord(
            scene_id="scene-a",
            source_geometry_sha256=_HASH,
            manifest_hash=_HASH,
            representation="voxel_esdf_3d",
            dimension=3,
            resolution_m=0.1,
            collision_geometry_sha256=_HASH,
            free_flight_validated=False,
            generator_version="flight-gen-v1",
        )


def test_only_official_hm3d_assets_may_enter_an_hm3d_manifest():
    with pytest.raises(ValueError, match="official_hm3d"):
        HM3DSceneRecord(
            scene_id="synthetic-room-a",
            split="train",
            asset_sha256=_HASH,
            source_version="synthetic-v1",
            coordinate_frame="meters-y-up",
            bounds_m=(8.0, 8.0, 3.0),
            flight_space_manifest_hash=_HASH,
            asset_origin="procedural",
        )


def test_eligible_audit_requires_measured_vertical_pressure():
    with pytest.raises(ValueError, match="fixed-altitude"):
        HM3DThreeDSuitabilityAudit(
            scene_id="scene-a",
            source_geometry_sha256=_HASH,
            flight_space_manifest_hash=_HASH,
            vehicle_clearance_m=0.2,
            vertical_span_m=2.5,
            free_flight_volume_m3=24.0,
            connected_height_band_count=3,
            vertical_opportunity_fraction=0.4,
            fixed_altitude_control_delta=0.0,
            fixed_altitude_comparison="no_material_difference",
            verdict="eligible",
            audit_version="audit-v1",
            evidence_sha256=_HASH,
        )


def test_3d_admission_rejects_missing_three_dimensional_evidence():
    scene = _scene("scene-a", "train")
    with pytest.raises(ValueError, match="validated_3d"):
        HM3DThreeDAdmission(
            scenes=(scene,),
            flight_spaces=(_flight_space("scene-a"),),
            suitability_audits=(_eligible_audit("scene-a"),),
            run_partition="development",
        )


def test_3d_admission_accepts_audited_official_development_scene():
    scene = HM3DSceneRecord(
        scene_id="scene-a",
        split="train",
        asset_sha256=_HASH,
        source_version="hm3d-v0.2",
        coordinate_frame="hm3d-meters-y-up",
        bounds_m=(10.0, 8.0, 3.0),
        flight_space_manifest_hash=_HASH,
        flight_space_status="validated_3d",
    )
    admission = HM3DThreeDAdmission(
        scenes=(scene,),
        flight_spaces=(_flight_space("scene-a"),),
        suitability_audits=(_eligible_audit("scene-a"),),
        run_partition="development",
    )
    assert admission.scene_ids() == ("scene-a",)


def test_3d_admission_forbids_test_scene_during_development():
    scene = HM3DSceneRecord(
        scene_id="scene-a",
        split="test",
        asset_sha256=_HASH,
        source_version="hm3d-v0.2",
        coordinate_frame="hm3d-meters-y-up",
        bounds_m=(10.0, 8.0, 3.0),
        flight_space_manifest_hash=_HASH,
        flight_space_status="validated_3d",
    )
    with pytest.raises(ValueError, match="run partition"):
        HM3DThreeDAdmission(
            scenes=(scene,),
            flight_spaces=(_flight_space("scene-a"),),
            suitability_audits=(_eligible_audit("scene-a"),),
            run_partition="development",
        )


def test_opportunity_requires_geometry_evidence_and_public_projection():
    opportunity = HM3DOpportunityRecord(
        opportunity_id="opp-1",
        scene_id="scene-a",
        source_observation_id="obs-1",
        range_m=4.0,
        fov_ok=True,
        los_ok=True,
        surface_facing_cosine=0.9,
        dwell_seconds=1.0,
        min_range_m=0.5,
        max_range_m=8.0,
        min_surface_facing_cosine=0.5,
    )
    evidence = opportunity.to_public_evidence()
    assert evidence["valid"] is True
    with pytest.raises(PublicBoundaryError):
        walk_public_payload({"target_coordinates": (1.0, 2.0, 3.0)})


def test_episode_bootstrap_excludes_split_seed_and_target_truth():
    episode = HM3DTaskEpisodeRecord(
        episode_id="episode-1",
        scene_id="scene-a",
        split="train",
        episode_seed=7,
        generator_version="task-gen-v1",
        generator_sha256=_HASH,
        flight_space_manifest_hash=_HASH,
        dynamics_version="quadrotor-v1",
        sensor_version="lidar-rgbd-v1",
        target_generator_version="target-gen-v1",
    )
    bootstrap = episode.to_method_bootstrap()
    assert "episode_seed" not in bootstrap
    assert "split" not in bootstrap
    assert "target_generator_version" not in bootstrap
    walk_public_payload(bootstrap)


def test_split_manifest_round_trip_and_hash_are_deterministic(tmp_path):
    payload = {
        "schema_version": "hm3d-multi-uav-search-v1",
        "dataset_id": "HM3D",
        "dataset_version": "v0.2",
        "manifest_version": "manifest-v1",
        "scenes": [_scene("scene-a", "train").to_dict()],
    }
    path = tmp_path / "splits.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    manifest = HM3DSplitManifest.load(path)
    assert manifest.manifest_hash == canonical_sha256(manifest.to_dict())
    assert manifest.scene_ids("train") == ("scene-a",)
