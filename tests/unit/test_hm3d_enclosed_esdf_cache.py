from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh

from aerocity_method.adapters.hm3d_runtime import (
    enclosed_esdf_cache_path,
    file_sha256,
    load_or_build_enclosed_esdf_cache,
)


def _box_mesh() -> trimesh.Trimesh:
    return trimesh.creation.box(extents=(4.0, 4.0, 4.0))


def test_enclosed_esdf_cache_rebuilds_once_then_verifies_a_hit(tmp_path: Path) -> None:
    collision_usd = tmp_path / "collision.usd"
    collision_usd.write_bytes(b"synthetic-collider-v1")
    source_hash = file_sha256(collision_usd)
    cache = enclosed_esdf_cache_path(
        collision_usd,
        resolution_m=0.25,
        vehicle_clearance_m=0.30,
        min_component_voxels=1,
    )

    rebuilt_arrays, rebuilt_report, rebuilt_audit = load_or_build_enclosed_esdf_cache(
        _box_mesh(),
        collision_usd=collision_usd,
        collision_usd_sha256=source_hash,
        resolution_m=0.25,
        vehicle_clearance_m=0.30,
        min_component_voxels=1,
    )
    hit_arrays, hit_report, hit_audit = load_or_build_enclosed_esdf_cache(
        _box_mesh(),
        collision_usd=collision_usd,
        collision_usd_sha256=source_hash,
        resolution_m=0.25,
        vehicle_clearance_m=0.30,
        min_component_voxels=1,
        expected_flight_space_manifest_hash=rebuilt_report["flight_space_manifest_hash"],
    )

    assert rebuilt_audit["status"] == "rebuilt_cache"
    assert hit_audit["status"] == "verified_cache_hit"
    assert cache.is_file()
    assert hit_report == rebuilt_report
    for name in rebuilt_arrays:
        assert np.array_equal(hit_arrays[name], rebuilt_arrays[name])


def test_enclosed_esdf_cache_rejects_a_stale_collider_binding(tmp_path: Path) -> None:
    collision_usd = tmp_path / "collision.usd"
    collision_usd.write_bytes(b"synthetic-collider-v1")
    first_hash = file_sha256(collision_usd)
    _, first_report, _ = load_or_build_enclosed_esdf_cache(
        _box_mesh(),
        collision_usd=collision_usd,
        collision_usd_sha256=first_hash,
        resolution_m=0.25,
        vehicle_clearance_m=0.30,
        min_component_voxels=1,
    )

    collision_usd.write_bytes(b"synthetic-collider-v2")
    second_hash = file_sha256(collision_usd)
    _, rebuilt_report, audit = load_or_build_enclosed_esdf_cache(
        _box_mesh(),
        collision_usd=collision_usd,
        collision_usd_sha256=second_hash,
        resolution_m=0.25,
        vehicle_clearance_m=0.30,
        min_component_voxels=1,
        expected_flight_space_manifest_hash=first_report["flight_space_manifest_hash"],
    )

    assert audit["status"] == "rebuilt_cache"
    assert audit["previous_cache_state"] == "invalid_cache:ValueError"
    assert rebuilt_report["flight_space_manifest_hash"] == first_report["flight_space_manifest_hash"]
