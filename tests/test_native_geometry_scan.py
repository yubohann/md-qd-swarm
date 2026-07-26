from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


def _scanner_module():
    path = Path(__file__).parents[1] / "tools" / "native_geometry_scan.py"
    spec = importlib.util.spec_from_file_location("native_geometry_scan", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load native geometry scanner")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cube_mesh() -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    vertices = [
        (-1.0, -1.0, -1.0),
        (1.0, -1.0, -1.0),
        (1.0, 1.0, -1.0),
        (-1.0, 1.0, -1.0),
        (-1.0, -1.0, 1.0),
        (1.0, -1.0, 1.0),
        (1.0, 1.0, 1.0),
        (-1.0, 1.0, 1.0),
    ]
    faces = [
        (0, 1, 2),
        (0, 2, 3),
        (4, 6, 5),
        (4, 7, 6),
        (0, 4, 5),
        (0, 5, 1),
        (1, 5, 6),
        (1, 6, 2),
        (2, 6, 7),
        (2, 7, 3),
        (3, 7, 4),
        (3, 4, 0),
    ]
    return vertices, faces


def test_native_triangle_surface_sampling_is_bounded_and_deterministic() -> None:
    scanner = _scanner_module()
    vertices, faces = _cube_mesh()
    first = scanner._voxel_metrics(vertices, faces, (-2.0, -2.0, -2.0), (2.0, 2.0, 2.0), 0.5)
    second = scanner._voxel_metrics(vertices, faces, (-2.0, -2.0, -2.0), (2.0, 2.0, 2.0), 0.5)
    assert first == second
    assert 0 < first["occupied_voxel_count"] <= first["voxel_grid_count"]
    assert len(first["occupied_voxel_indices"]) == first["occupied_voxel_count"]
    assert first["occupied_voxel_indices"] == sorted(first["occupied_voxel_indices"])
    assert 0.0 < first["occupancy_fraction"] <= 1.0
    assert first["voxelization"] == "native_triangle_surface_sampling_clipped_to_domain"


def test_native_triangle_surface_sampling_rejects_non_triangles() -> None:
    scanner = _scanner_module()
    with pytest.raises(RuntimeError, match="faces must be triangles"):
        scanner._voxel_metrics(
            [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)],
            [(0, 1, 2, 3)],
            (-1.0, -1.0, -1.0),
            (1.0, 1.0, 1.0),
            0.5,
        )


def test_native_triangle_surface_sampling_rejects_oversized_grid() -> None:
    scanner = _scanner_module()
    vertices, faces = _cube_mesh()
    with pytest.raises(RuntimeError, match="exceeds bounded scan capacity"):
        scanner._voxel_metrics(vertices, faces, (0.0, 0.0, 0.0), (200.0, 200.0, 200.0), 0.1)


def test_geometry_scanner_rejects_artifacts_outside_project_native_root(
    tmp_path: Path,
) -> None:
    scanner = _scanner_module()
    output = tmp_path / "external-scan.json"

    assert scanner.main(["--output", str(output)]) == 1
    assert not output.exists()


def test_geometry_scanner_supervisor_rejects_failure_artifact_even_after_zero_exit(
    tmp_path: Path,
) -> None:
    scanner = _scanner_module()
    output = tmp_path / "failure.json"
    output.write_text(
        json.dumps(
            {
                "schema": scanner._FAILURE_SCHEMA,
                "status": "failed",
                "formal": False,
                "error": "support domain has no triangle mesh",
            }
        ),
        encoding="utf-8",
    )

    code, error = scanner._artifact_exit_code(output)

    assert code == 1
    assert error == "support domain has no triangle mesh"


def test_geometry_scanner_supervisor_accepts_only_complete_scan_artifact(
    tmp_path: Path,
) -> None:
    scanner = _scanner_module()
    output = tmp_path / "scan.json"
    output.write_text(
        json.dumps(
            {
                "schema": scanner._SCAN_SCHEMA,
                "domains": [{"domain_id": "native-domain-0000"}],
                "scan_sha256": "a" * 64,
            }
        ),
        encoding="utf-8",
    )

    assert scanner._artifact_exit_code(output) == (0, "")

    output.write_text("{}", encoding="utf-8")
    code, error = scanner._artifact_exit_code(output)
    assert code == 1
    assert "incomplete" in error
