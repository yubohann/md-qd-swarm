from __future__ import annotations

import hashlib
import json
import math

import pytest

from md_qd_swarm.native_evidence import (
    NATIVE_GEOMETRY_KIND,
    NATIVE_RAYCAST_GEOMETRY_KIND,
    NATIVE_SCAN_SCHEMA,
    NativeEvidenceError,
    NativeGeometryScan,
    evaluate_n1_diagnostic_sweep,
    generate_native_targets,
    native_manifest,
    normalize_n1_diagnostic_sweep,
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
    for domain in domains:
        resolution = 2.0
        minimum = domain["aabb"]["min"]
        maximum = domain["aabb"]["max"]
        shape = [
            max(1, int(math.ceil((maximum[axis] - minimum[axis]) / resolution)))
            for axis in range(3)
        ]
        occupied = sorted(
            {
                (x, y, z)
                for x in range(shape[0])
                for y in range(shape[1])
                for z in range(shape[2])
                if x in (0, shape[0] - 1) or y in (0, shape[1] - 1)
            }
        )
        domain["voxel_resolution_m"] = resolution
        domain["voxel_grid_shape"] = shape
        domain["occupied_voxel_count"] = len(occupied)
        domain["occupied_voxel_indices"] = [list(index) for index in occupied]
        domain["occupancy_fraction"] = len(occupied) / math.prod(shape)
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
    domain_by_id = {domain.domain_id: domain for domain in scan.domains}
    assert all(
        domain_by_id[target.domain_id].geometry.minimum[2]
        <= target.position[2]
        <= domain_by_id[target.domain_id].geometry.maximum[2]
        for target in targets
    )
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


def test_native_scan_rejects_missing_surface_voxel_provenance() -> None:
    payload = _scan_payload()
    payload.pop("scan_sha256")
    payload["domains"][0].pop("occupied_voxel_indices")
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n"
    payload["scan_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()
    with pytest.raises(NativeEvidenceError, match="occupied_voxel_indices"):
        NativeGeometryScan.from_payload(payload)


def test_mixed_generation_seeds_each_cluster_before_remainder() -> None:
    scan = NativeGeometryScan.from_payload(_scan_payload())
    targets = generate_native_targets(
        scan,
        scenario_hash="9" * 64,
        target_count=8,
        seed=20260725,
        spatial_pattern="mixed",
        vertical_profile="balanced-3d",
        cluster_count=2,
        cluster_radius_m=6.0,
        cluster_fraction=0.5,
    )
    cluster_sizes = {
        cluster_id: sum(target.cluster_id == cluster_id for target in targets)
        for cluster_id in {target.cluster_id for target in targets if target.cluster_id}
    }
    assert set(cluster_sizes) == {"cluster-0", "cluster-1"}
    assert sum(cluster_sizes.values()) == 4
    assert all(size >= 1 for size in cluster_sizes.values())
    assert sum(target.spatial_component == "dispersed" for target in targets) == 4


def test_mixed_low_count_allows_one_target_per_cluster() -> None:
    scan = NativeGeometryScan.from_payload(_scan_payload())
    targets = generate_native_targets(
        scan,
        scenario_hash="7" * 64,
        target_count=8,
        seed=20260726,
        spatial_pattern="mixed",
        vertical_profile="balanced-3d",
        cluster_count=4,
        cluster_radius_m=6.0,
        cluster_fraction=0.5,
    )
    cluster_sizes = {
        cluster_id: sum(target.cluster_id == cluster_id for target in targets)
        for cluster_id in {target.cluster_id for target in targets if target.cluster_id}
    }
    assert sum(cluster_sizes.values()) == 4
    assert set(cluster_sizes) == {"cluster-0", "cluster-1", "cluster-2", "cluster-3"}


def test_native_occlusion_levels_change_measured_geometric_exposure() -> None:
    scan = NativeGeometryScan.from_payload(_scan_payload())
    exposure_by_level = {}
    for level in ("low", "medium", "high"):
        targets = generate_native_targets(
            scan,
            scenario_hash="8" * 64,
            target_count=8,
            seed=31,
            occlusion=level,
        )
        assert {target.occlusion_level for target in targets} == {level}
        exposure_by_level[level] = sum(
            target.geometric_exposure_fraction for target in targets
        ) / len(targets)
    assert exposure_by_level["low"] > exposure_by_level["medium"]
    assert exposure_by_level["medium"] > exposure_by_level["high"]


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


def _n1_diagnostic(
    targets: tuple, *, visible_by_resolution: dict[str, set[str]], complete: bool = True
) -> dict:
    rows = []
    for resolution_id in ("coarse", "medium", "fine"):
        for target in targets:
            witness_id = f"{resolution_id}-{target.target_id}-w0"
            visible = target.target_id in visible_by_resolution[resolution_id]
            checked = [
                {
                    "witness_id": witness_id,
                    "rendered_depth": {"visible": visible},
                }
            ] if complete else []
            rows.append(
                {
                    "resolution_id": resolution_id,
                    "target_id": target.target_id,
                    "raycast_candidate_count": 1,
                    "render_checked_count": len(checked),
                    "render_complete": complete,
                    "render_unchecked_witness_ids": [] if complete else [witness_id],
                    "render_rejected_witness_ids": [witness_id] if complete and not visible else [],
                    "raycast_witness_ids": [witness_id],
                    "rendered_depth_witness_ids": [witness_id] if complete and visible else [],
                    "witnesses": checked,
                }
            )
    return {
        "schema": "md-qd-swarm.native-n1-diagnostic-sweep.v2",
        "formal": False,
        "geometry_evidence_kind": NATIVE_RAYCAST_GEOMETRY_KIND,
        "scan_sha256": "a" * 64,
        "scenario_hash": "b" * 64,
        "seed": 9,
        "target_count": len(targets),
        "sampling": {"resolution_spacing_m": {"coarse": 12.0, "medium": 8.0, "fine": 4.0}},
        "camera": {"yaw_step_deg": 45.0, "pitch_down_deg": 15.0},
        "claim_boundary": {
            "full_public_viewpose_universe": False,
            "target_independent_orientation": True,
            "formal_n1": False,
        },
        "resolutions": rows,
    }


def _upgrade_n1_v3(observations: dict) -> dict:
    observations["schema"] = "md-qd-swarm.native-n1-diagnostic-sweep.v3"
    observations["source_revision"] = "4" * 40
    observations["source_tree_clean"] = True
    observations["tool_sha256"] = "5" * 64
    observations["sampling"] = {
        "kind": "native-flight-volume-lattice-v2",
        "resolution_spacing_m": {"coarse": 16.0, "medium": 8.0, "fine": 4.0},
        "vertical_interval_counts": {"coarse": 2, "medium": 4, "fine": 8},
        "yaw_values_deg": [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0],
        "pitch_mode": "fixed-episode-camera-mount",
        "bounds_endpoint_inclusive": True,
        "resolution_position_counts": {key: 8 for key in ("coarse", "medium", "fine")},
        "resolution_viewpose_counts": {key: 64 for key in ("coarse", "medium", "fine")},
        "resolution_viewpose_sha256": {
            "coarse": "1" * 64,
            "medium": "2" * 64,
            "fine": "3" * 64,
        },
    }
    for row_index, row in enumerate(observations["resolutions"]):
        witness_id = f"{row['resolution_id']}-p{row_index:05d}-y000"
        original_ids = row["raycast_witness_ids"]
        row["raycast_witness_ids"] = [witness_id]
        row["rendered_depth_witness_ids"] = (
            [witness_id] if row["rendered_depth_witness_ids"] else []
        )
        row["render_unchecked_witness_ids"] = (
            [witness_id] if row["render_unchecked_witness_ids"] else []
        )
        row["render_rejected_witness_ids"] = (
            [witness_id] if row["render_rejected_witness_ids"] else []
        )
        if row["witnesses"]:
            assert len(original_ids) == 1
            row["witnesses"][0]["witness_id"] = witness_id
            row["witnesses"][0]["position_w_m"] = [
                0.0,
                0.0,
                float(row_index % 8),
            ]
    return observations


def test_n1_diagnostic_separates_raycast_candidates_from_rendered_n1() -> None:
    scan = NativeGeometryScan.from_payload(_scan_payload())
    targets = generate_native_targets(scan, scenario_hash="f" * 64, target_count=8, seed=4)
    target_ids = [target.target_id for target in targets]
    observations = _n1_diagnostic(
        targets,
        visible_by_resolution={
            "coarse": set(target_ids[:3]),
            "medium": set(target_ids[:6]),
            "fine": set(target_ids[:7]),
        },
    )
    normalized = normalize_n1_diagnostic_sweep(targets, observations)
    assert normalized["schema"] == "md-qd-swarm.native-n1-rendered-diagnostic.v1"
    report = evaluate_n1_diagnostic_sweep(targets, observations)
    assert report["rendered_n1_ids_at_fine"] == target_ids[:7]
    assert report["per_resolution"]["fine"]["raycast_only_target_ids"] == [target_ids[7]]
    assert report["position_membership_convergence"]["symmetric_difference_ids"] == [
        target_ids[6]
    ]
    assert report["position_membership_convergence"]["converged"] is False
    assert report["formal"] is False
    with pytest.raises(NativeEvidenceError, match="rendered target membership has not converged"):
        validate_n1_observations(targets, observations)


def test_n1_v3_requires_endpoint_complete_target_independent_viewpose_metadata() -> None:
    scan = NativeGeometryScan.from_payload(_scan_payload())
    targets = generate_native_targets(scan, scenario_hash="e" * 64, target_count=8, seed=6)
    target_ids = {target.target_id for target in targets}
    observations = _upgrade_n1_v3(
        _n1_diagnostic(
            targets,
            visible_by_resolution={key: target_ids for key in ("coarse", "medium", "fine")},
        )
    )
    normalized = normalize_n1_diagnostic_sweep(targets, observations)
    assert normalized["source_schema"].endswith(".v3")
    observations["resolutions"][0]["raycast_witness_ids"] = [
        f"coarse-p00000-y000-t{targets[0].target_id}"
    ]
    with pytest.raises(NativeEvidenceError, match="target-independent"):
        normalize_n1_diagnostic_sweep(targets, observations)


def test_n1_v3_rejects_non_nested_vertical_refinement() -> None:
    scan = NativeGeometryScan.from_payload(_scan_payload())
    targets = generate_native_targets(scan, scenario_hash="e" * 64, target_count=8, seed=7)
    target_ids = {target.target_id for target in targets}
    observations = _upgrade_n1_v3(
        _n1_diagnostic(
            targets,
            visible_by_resolution={key: target_ids for key in ("coarse", "medium", "fine")},
        )
    )
    observations["sampling"]["vertical_interval_counts"] = {
        "coarse": 2,
        "medium": 3,
        "fine": 8,
    }

    with pytest.raises(NativeEvidenceError, match="vertical grids must be nested"):
        normalize_n1_diagnostic_sweep(targets, observations)


def test_n1_v3_rejects_positive_witness_without_camera_position() -> None:
    scan = NativeGeometryScan.from_payload(_scan_payload())
    targets = generate_native_targets(scan, scenario_hash="d" * 64, target_count=8, seed=8)
    target_ids = {target.target_id for target in targets}
    observations = _upgrade_n1_v3(
        _n1_diagnostic(
            targets,
            visible_by_resolution={key: target_ids for key in ("coarse", "medium", "fine")},
        )
    )
    observations["resolutions"][0]["witnesses"][0].pop("position_w_m")

    with pytest.raises(NativeEvidenceError, match="lacks a camera position"):
        normalize_n1_diagnostic_sweep(targets, observations)


def test_n1_diagnostic_reports_effective_2d_visibility_from_camera_heights() -> None:
    scan = NativeGeometryScan.from_payload(_scan_payload())
    targets = generate_native_targets(scan, scenario_hash="c" * 64, target_count=8, seed=10)
    target_ids = {target.target_id for target in targets}
    observations = _upgrade_n1_v3(
        _n1_diagnostic(
            targets,
            visible_by_resolution={key: target_ids for key in ("coarse", "medium", "fine")},
        )
    )
    fine_rows = [
        row for row in observations["resolutions"] if row["resolution_id"] == "fine"
    ]
    for index, row in enumerate(fine_rows):
        row["witnesses"][0]["position_w_m"][2] = 10.0 if index < 7 else 14.0

    report = evaluate_n1_diagnostic_sweep(targets, observations)
    effective_2d = report["effective_2d_visibility"]
    assert effective_2d["status"] == "measured"
    assert effective_2d["best_single_height_m"] == 10.0
    assert effective_2d["best_single_height_visible_target_count"] == 7
    assert effective_2d["all_height_visible_target_count"] == 8
    assert effective_2d["fraction"] == 0.875
    assert effective_2d["admitted"] is False
    assert any("explained by one camera height" in item for item in report["formal_blockers"])


def test_n1_effective_2d_threshold_is_strictly_less_than_two_thirds() -> None:
    scan = NativeGeometryScan.from_payload(_scan_payload())
    targets = generate_native_targets(scan, scenario_hash="b" * 64, target_count=8, seed=11)
    target_ids = {target.target_id for target in targets}
    observations = _upgrade_n1_v3(
        _n1_diagnostic(
            targets,
            visible_by_resolution={key: target_ids for key in ("coarse", "medium", "fine")},
        )
    )
    fine_rows = [
        row for row in observations["resolutions"] if row["resolution_id"] == "fine"
    ]
    for index, row in enumerate(fine_rows):
        row["witnesses"][0]["position_w_m"][2] = 10.0 if index < 4 else 14.0 + index
    for row in fine_rows[6:]:
        row["rendered_depth_witness_ids"] = []
        row["render_rejected_witness_ids"] = [row["witnesses"][0]["witness_id"]]
        row["witnesses"][0]["rendered_depth"]["visible"] = False

    report = evaluate_n1_diagnostic_sweep(targets, observations)
    effective_2d = report["effective_2d_visibility"]
    assert effective_2d["best_single_height_visible_target_count"] == 4
    assert effective_2d["all_height_visible_target_count"] == 6
    assert effective_2d["fraction"] == pytest.approx(2.0 / 3.0)
    assert effective_2d["admitted"] is False


def test_n1_diagnostic_rejects_partial_render_as_a_formal_receipt() -> None:
    scan = NativeGeometryScan.from_payload(_scan_payload())
    targets = generate_native_targets(scan, scenario_hash="1" * 64, target_count=8, seed=9)
    target_ids = {target.target_id for target in targets}
    observations = _n1_diagnostic(
        targets,
        visible_by_resolution={key: target_ids for key in ("coarse", "medium", "fine")},
        complete=False,
    )
    report = evaluate_n1_diagnostic_sweep(targets, observations)
    assert report["per_resolution"]["fine"]["render_complete"] is False
    with pytest.raises(NativeEvidenceError, match="unrendered raycast candidates"):
        validate_n1_observations(targets, observations)


def test_n1_diagnostic_rejects_missing_resolution_and_invalid_partition() -> None:
    scan = NativeGeometryScan.from_payload(_scan_payload())
    targets = generate_native_targets(scan, scenario_hash="2" * 64, target_count=8, seed=9)
    target_ids = {target.target_id for target in targets}
    observations = _n1_diagnostic(
        targets,
        visible_by_resolution={key: target_ids for key in ("coarse", "medium", "fine")},
    )
    observations["resolutions"] = [
        row for row in observations["resolutions"] if row["resolution_id"] != "fine"
    ]
    with pytest.raises(NativeEvidenceError, match="coarse, medium, and fine"):
        evaluate_n1_diagnostic_sweep(targets, observations)

    observations = _n1_diagnostic(
        targets,
        visible_by_resolution={key: target_ids for key in ("coarse", "medium", "fine")},
    )
    observations["resolutions"][0]["render_rejected_witness_ids"] = []
    observations["resolutions"][0]["rendered_depth_witness_ids"] = []
    with pytest.raises(NativeEvidenceError, match="rejected witnesses"):
        normalize_n1_diagnostic_sweep(targets, observations)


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
