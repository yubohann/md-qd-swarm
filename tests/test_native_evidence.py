from __future__ import annotations

import hashlib
import json

import pytest

from md_qd_swarm.native_evidence import (
    NATIVE_GEOMETRY_KIND,
    NATIVE_RAYCAST_GEOMETRY_KIND,
    NATIVE_SCAN_SCHEMA,
    NativeEvidenceError,
    NativeGeometryScan,
    generate_native_targets,
    native_manifest,
    parse_native_manifest,
    validate_n1_observations,
)


def _box(
    minimum: tuple[float, float, float], maximum: tuple[float, float, float], path: str, kind: str
) -> dict:
    return {"min": list(minimum), "max": list(maximum), "path": path, "source_kind": kind}


def _scan_payload() -> dict:
    domains = [
        {
            "domain_id": "facade-a",
            "structure_type": "facade",
            "aabb": _box(
                (-8.0, -2.0, 2.0),
                (-4.0, 2.0, 16.0),
                "/World/City/facade_a",
                "rivermark_structural_visual",
            ),
            "occupancy_fraction": 0.42,
            "voxel_resolution_m": 0.25,
            "mesh_sha256": "a" * 64,
        },
        {
            "domain_id": "rubble-b",
            "structure_type": "rubble-edge",
            "aabb": _box(
                (4.0, 4.0, 4.0), (8.0, 8.0, 12.0), "/World/City/rubble_b", "city_task_obstacle"
            ),
            "occupancy_fraction": 0.31,
            "voxel_resolution_m": 0.25,
            "mesh_sha256": "b" * 64,
        },
        {
            "domain_id": "roof-c",
            "structure_type": "roof",
            "aabb": _box(
                (-2.0, 6.0, 10.0),
                (3.0, 10.0, 15.0),
                "/World/City/roof_c",
                "rivermark_structural_visual",
            ),
            "occupancy_fraction": 0.55,
            "voxel_resolution_m": 0.25,
            "mesh_sha256": "c" * 64,
        },
    ]
    payload = {
        "schema": NATIVE_SCAN_SCHEMA,
        "geometry_evidence_kind": NATIVE_GEOMETRY_KIND,
        "scene_id": "RIVERMARK_CITY_LITE_v1",
        "scene_content_sha256": "d" * 64,
        "generator_version": "native-targetgen-test-v1",
        "conditioning_dependencies": ["frozen_scene", "seed"],
        "bounds": _box(
            (-20.0, -20.0, 0.0), (20.0, 20.0, 20.0), "/World/FlightVolume", "flight_volume"
        ),
        "protected_boxes": [domain["aabb"] for domain in domains],
        "domains": domains,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
    payload["scan_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    return payload


def test_native_scan_and_target_generation_are_three_dimensional_and_route_free() -> None:
    scan = NativeGeometryScan.from_payload(_scan_payload())
    targets = generate_native_targets(
        scan,
        scenario_hash="e" * 64,
        target_count=8,
        seed=17,
    )

    assert len(targets) == 8
    assert len({target.target_id for target in targets}) == 8
    assert len({target.altitude_band for target in targets}) >= 3
    assert all(target.local_occupancy > 0.0 for target in targets)
    assert all("route" not in target.provenance for target in targets)
    assert min(
        target.position[0] >= -20.0
        and target.position[0] <= 20.0
        and target.position[1] >= -20.0
        and target.position[1] <= 20.0
        and target.position[2] >= 0.0
        and target.position[2] <= 20.0
        for target in targets
    )

    other_seed = generate_native_targets(scan, scenario_hash="e" * 64, target_count=8, seed=18)
    assert {target.target_id for target in targets}.isdisjoint(
        target.target_id for target in other_seed
    )


def test_native_scan_rejects_cpu_proxy_and_method_conditioning() -> None:
    payload = _scan_payload()
    payload["geometry_evidence_kind"] = "cpu-cylinder-ray-v2"
    with pytest.raises(NativeEvidenceError, match="mesh/voxel"):
        NativeGeometryScan.from_payload(payload)

    payload = _scan_payload()
    payload["conditioning_dependencies"] = ["route"]
    payload["scan_sha256"] = hashlib.sha256(
        (
            json.dumps(
                {key: value for key, value in payload.items() if key != "scan_sha256"},
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
        ).encode()
    ).hexdigest()
    with pytest.raises(NativeEvidenceError, match="forbidden"):
        NativeGeometryScan.from_payload(payload)


def test_native_scan_rejects_ray_dependent_evidence_kind() -> None:
    payload = _scan_payload()
    payload["geometry_evidence_kind"] = NATIVE_RAYCAST_GEOMETRY_KIND
    canonical = json.dumps(
        {key: value for key, value in payload.items() if key != "scan_sha256"},
        sort_keys=True,
        separators=(",", ":"),
    ) + "\n"
    payload["scan_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    with pytest.raises(NativeEvidenceError, match="mesh/voxel"):
        NativeGeometryScan.from_payload(payload)


def test_n1_requires_three_resolutions_and_matching_native_visibility() -> None:
    scan = NativeGeometryScan.from_payload(_scan_payload())
    targets = generate_native_targets(scan, scenario_hash="f" * 64, target_count=8, seed=4)
    rows = []
    for target in targets:
        rows.append(
            {
                "target_id": target.target_id,
                "raycast_witness_ids": [f"{target.target_id}-w0"],
                "rendered_depth_witness_ids": [f"{target.target_id}-w0"],
                "visible_area_fraction": 0.20,
                "occlusion_ratio": 0.40,
            }
        )
    observations = {
        "schema": "md-qd-swarm.native-viewpose-sweep.v1",
        "geometry_evidence_kind": NATIVE_RAYCAST_GEOMETRY_KIND,
        "resolutions": [
            {"resolution_id": "coarse", "targets": rows},
            {"resolution_id": "medium", "targets": rows},
            {"resolution_id": "fine", "targets": rows},
        ],
    }
    report = validate_n1_observations(targets, observations)
    assert report["n1_ids"] == sorted(target.target_id for target in targets)
    assert report["loss_sets"]["N0->N1"] == []
    assert report["raycast_depth_agreement"] is True

    bad = json.loads(json.dumps(observations))
    bad["resolutions"][2]["targets"][0]["rendered_depth_witness_ids"] = []
    with pytest.raises(NativeEvidenceError, match="witness mismatch"):
        validate_n1_observations(targets, bad)


def test_n1_does_not_accept_two_resolution_sweep() -> None:
    scan = NativeGeometryScan.from_payload(_scan_payload())
    targets = generate_native_targets(scan, scenario_hash="1" * 64, target_count=8, seed=9)
    with pytest.raises(NativeEvidenceError, match="at least coarse"):
        validate_n1_observations(
            targets,
            {
                "schema": "md-qd-swarm.native-viewpose-sweep.v1",
                "geometry_evidence_kind": NATIVE_RAYCAST_GEOMETRY_KIND,
                "resolutions": [
                    {"resolution_id": "coarse", "targets": []},
                    {"resolution_id": "fine", "targets": []},
                ],
            },
        )


def test_n1_rejects_missing_required_resolution_and_unconverged_target() -> None:
    scan = NativeGeometryScan.from_payload(_scan_payload())
    targets = generate_native_targets(scan, scenario_hash="2" * 64, target_count=8, seed=9)
    rows = [
        {
            "target_id": target.target_id,
            "raycast_witness_ids": [f"{target.target_id}-w0"],
            "rendered_depth_witness_ids": [f"{target.target_id}-w0"],
            "visible_area_fraction": 0.10,
            "occlusion_ratio": 0.40,
        }
        for target in targets
    ]
    base = {
        "schema": "md-qd-swarm.native-viewpose-sweep.v1",
        "geometry_evidence_kind": NATIVE_RAYCAST_GEOMETRY_KIND,
    }
    missing = dict(base, resolutions=[{"resolution_id": "coarse", "targets": rows}])
    with pytest.raises(NativeEvidenceError, match="coarse, medium, and fine"):
        validate_n1_observations(targets, missing)

    unconverged = dict(
        base,
        resolutions=[
            {"resolution_id": "coarse", "targets": rows},
            {"resolution_id": "medium", "targets": rows},
            {
                "resolution_id": "fine",
                "targets": [dict(row, visible_area_fraction=0.50) for row in rows],
            },
        ],
    )
    with pytest.raises(NativeEvidenceError, match="has not converged"):
        validate_n1_observations(targets, unconverged)


def test_manifest_is_regenerated_and_tampering_is_rejected() -> None:
    scan = NativeGeometryScan.from_payload(_scan_payload())
    targets = generate_native_targets(scan, scenario_hash="3" * 64, target_count=8, seed=12)
    manifest = native_manifest(
        scan,
        targets,
        scenario_hash="3" * 64,
        seed=12,
        min_target_separation_m=1.75,
        obstacle_clearance_m=1.0,
        minimum_occupancy_fraction=0.08,
    )
    assert parse_native_manifest(scan, manifest) == targets
    manifest["targets"][0]["position_w_m"][0] += 0.01
    with pytest.raises(NativeEvidenceError, match="not reproducible"):
        parse_native_manifest(scan, manifest)
