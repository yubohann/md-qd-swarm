from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def _module():
    root = Path(__file__).resolve().parents[2]
    path = root / "scripts" / "audit_hm3d_aerial_depth_consistency.py"
    spec = importlib.util.spec_from_file_location("hm3d_aerial_depth_consistency_audit", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sample_pixels_uses_valid_image_coordinates() -> None:
    module = _module()

    assert module._sample_pixels(width=8, height=6, stride=4) == ((2, 2), (6, 2))
    with pytest.raises(ValueError, match="positive"):
        module._sample_pixels(width=0, height=6, stride=4)


def test_aerial_depth_audit_requires_camera_rendering() -> None:
    module = _module()

    with pytest.raises(ValueError, match="--enable_cameras"):
        module._validate_runtime_args(SimpleNamespace(enable_cameras=False))
    module._validate_runtime_args(SimpleNamespace(enable_cameras=True))


def test_pointcloud_index_matches_isaaclab_u_major_depth_order() -> None:
    module = _module()

    assert module._pointcloud_index(u=0, v=0, width=4, height=3) == 0
    assert module._pointcloud_index(u=2, v=1, width=4, height=3) == 7
    assert module._pointcloud_index(u=3, v=2, width=4, height=3) == 11
    with pytest.raises(ValueError, match="outside"):
        module._pointcloud_index(u=4, v=0, width=4, height=3)


def test_retain_largest_residuals_is_bounded_and_deterministic() -> None:
    module = _module()
    rays = [
        {"u": 1, "v": 3, "distance_residual_m": 0.2},
        {"u": 2, "v": 1, "distance_residual_m": None},
        {"u": 1, "v": 1, "distance_residual_m": 0.7},
        {"u": 0, "v": 1, "distance_residual_m": 0.7},
    ]

    kept = module._retain_largest_residuals(rays, sample_count=3)

    assert [(row["u"], row["v"]) for row in kept] == [(0, 1), (1, 1), (1, 3)]
    with pytest.raises(ValueError, match="must not be negative"):
        module._retain_largest_residuals(rays, sample_count=-1)


def test_load_reused_positions_requires_identical_geometry_contract(tmp_path: Path) -> None:
    module = _module()
    evidence = tmp_path / "previous.json"
    evidence.write_text(
        json.dumps(
            {
                "scene_id": "scene-1",
                "source_glb_sha256": "source-hash",
                "collision_usd_sha256": "collision-hash",
                "flight_space": {
                    "resolution_m": 0.25,
                    "vehicle_clearance_m": 0.3,
                    "flight_space_manifest_hash": "flight-hash",
                },
                "views": [
                    {"camera_position_w_m": [1.0, 2.0, 3.0]},
                    {"camera_position_w_m": [4.0, 5.0, 6.0]},
                ],
            }
        ),
        encoding="utf-8",
    )

    positions, source = module._load_reused_positions(
        evidence,
        scene_id="scene-1",
        source_sha256="source-hash",
        collision_sha256="collision-hash",
        resolution_m=0.25,
        vehicle_clearance_m=0.3,
        view_count=2,
    )

    assert positions.tolist() == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    assert source["reused"] is True
    with pytest.raises(ValueError, match="source GLB hash mismatch"):
        module._load_reused_positions(
            evidence,
            scene_id="scene-1",
            source_sha256="wrong",
            collision_sha256="collision-hash",
            resolution_m=0.25,
            vehicle_clearance_m=0.3,
            view_count=2,
        )


def test_load_reused_positions_accepts_only_no_transform_collision_derivative(
    tmp_path: Path,
) -> None:
    module = _module()
    evidence = tmp_path / "previous.json"
    derivative = tmp_path / "derivative.json"
    evidence.write_text(
        json.dumps(
            {
                "scene_id": "scene-1",
                "source_glb_sha256": "source-hash",
                "collision_usd_sha256": "parent-collision-hash",
                "flight_space": {"resolution_m": 0.25, "vehicle_clearance_m": 0.3},
                "views": [{"camera_position_w_m": [1.0, 2.0, 3.0]}],
            }
        ),
        encoding="utf-8",
    )
    derivative.write_text(
        json.dumps(
            {
                "source_glb_sha256": "source-hash",
                "source_collision_usd_sha256": "parent-collision-hash",
                "output_usd_sha256": "two-sided-collision-hash",
                "derivative": {
                    "operation": "duplicate_each_triangle_with_reverse_winding",
                    "changes_vertex_positions": False,
                    "changes_world_transform": False,
                },
            }
        ),
        encoding="utf-8",
    )

    positions, source = module._load_reused_positions(
        evidence,
        scene_id="scene-1",
        source_sha256="source-hash",
        collision_sha256="two-sided-collision-hash",
        resolution_m=0.25,
        vehicle_clearance_m=0.3,
        view_count=1,
        collision_derivative_manifest=derivative,
    )

    assert positions.shape == (1, 3)
    assert source["collision_derivative_provenance"]["operation"] == (
        "duplicate_each_triangle_with_reverse_winding"
    )


def test_validate_conversion_accepts_only_a_proven_no_transform_derivative(tmp_path: Path) -> None:
    module = _module()
    source = tmp_path / "scene.glb"
    original_collision = tmp_path / "original.usd"
    derived_collision = tmp_path / "derived.usd"
    manifest = tmp_path / "original-manifest.json"
    derivative = tmp_path / "derivative-manifest.json"
    for path, content in (
        (source, b"source"),
        (original_collision, b"original"),
        (derived_collision, b"derived"),
    ):
        path.write_bytes(content)
    manifest.write_text(
        json.dumps(
            {
                "scene_id": "scene-1",
                "source_glb": str(source),
                "source_glb_sha256": module._sha256(source),
                "output_usd": str(original_collision),
                "output_usd_sha256": module._sha256(original_collision),
                "coordinate_transform_sha256": "coordinate-hash",
            }
        ),
        encoding="utf-8",
    )
    derivative.write_text(
        json.dumps(
            {
                "source_glb_sha256": module._sha256(source),
                "source_collision_usd": str(original_collision),
                "source_collision_usd_sha256": module._sha256(original_collision),
                "output_usd": str(derived_collision),
                "output_usd_sha256": module._sha256(derived_collision),
                "derivative": {
                    "operation": "duplicate_each_triangle_with_reverse_winding",
                    "changes_vertex_positions": False,
                    "changes_world_transform": False,
                },
            }
        ),
        encoding="utf-8",
    )

    conversion, provenance = module._validate_conversion(
        manifest,
        "scene-1",
        source,
        derived_collision,
        collision_derivative_manifest=derivative,
    )

    assert conversion["coordinate_transform_sha256"] == "coordinate-hash"
    assert provenance is not None
