from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = ROOT / "scripts" / "audit_hm3d_aerial_depth_consistency.py"


def _module():
    spec = importlib.util.spec_from_file_location("hm3d_aerial_depth", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_distance_consistency_requires_residual_inliers():
    module = _module()
    summary = module._distance_consistency_summary([0.01, 0.20, 0.30], max_distance_residual_m=0.25)
    assert summary["distance_residual_inlier_count"] == 2
    assert summary["distance_residual_inlier_fraction"] == pytest.approx(2.0 / 3.0)
    assert summary["distance_residual_outlier_count"] == 1
    assert summary["distance_residual_outlier_fraction"] == pytest.approx(1.0 / 3.0)
    assert summary["distance_residual_max_m"] == pytest.approx(0.30)


def test_distance_consistency_rejects_invalid_threshold():
    module = _module()
    with pytest.raises(ValueError, match="positive"):
        module._distance_consistency_summary([0.1], max_distance_residual_m=0.0)


def test_surface_geometry_equivalence_ignores_winding_duplicates_and_vertex_order() -> None:
    module = _module()

    class Mesh:
        def __init__(self, vertices, faces) -> None:
            self.vertices = vertices
            self.faces = faces

    vertices = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    visual = module._surface_geometry_fingerprint(Mesh(vertices, [[0, 1, 2]]))
    reordered_vertices = [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    collision = module._surface_geometry_fingerprint(
        Mesh(reordered_vertices, [[1, 0, 2], [1, 2, 0]])
    )

    assert module._surface_geometries_equivalent(visual, collision)
    assert collision["triangle_count"] == 2
    assert collision["canonical_triangle_count"] == 1


def test_surface_geometry_equivalence_rejects_vertex_drift() -> None:
    module = _module()

    class Mesh:
        def __init__(self, vertices, faces) -> None:
            self.vertices = vertices
            self.faces = faces

    visual = module._surface_geometry_fingerprint(
        Mesh([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[0, 1, 2]])
    )
    collision = module._surface_geometry_fingerprint(
        Mesh([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [0.0, 1.0, 0.0]], [[0, 1, 2]])
    )

    assert not module._surface_geometries_equivalent(visual, collision)
