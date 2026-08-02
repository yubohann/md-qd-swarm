from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def _load_module(root: Path):
    path = root / "scripts" / "external_smoke_helpers" / "c2_progress_metrics.py"
    spec = importlib.util.spec_from_file_location("c2_progress_metrics", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_team_occupied_surface_union_uses_a_post_warmup_baseline_and_deduplicates_agents():
    root = Path(__file__).resolve().parents[2]
    module = _load_module(root)
    ledger = module.TeamOccupiedSurfaceVoxelLedger((1, 2))

    ledger.record(1, "occupied_surface", {(0, 0, 0), (1, 0, 0), (2, 0, 0)}, 3)
    ledger.record(2, "occupied_surface", {(1, 0, 0), (3, 0, 0), (4, 0, 0)}, 3)
    ledger.record(
        1,
        "occupied_surface",
        {(0, 0, 0), (1, 0, 0), (2, 0, 0), (5, 0, 0)},
        4,
    )

    summary = ledger.summary()
    assert summary["all_streams_ready"] is True
    assert summary["baseline_team_occupied_surface_voxel_union"] == 5
    assert summary["final_team_occupied_surface_voxel_union"] == 6
    assert summary["team_occupied_surface_voxel_union_growth"] == 1


def test_quantization_is_symmetric_and_rejects_nonfinite_coordinates():
    root = Path(__file__).resolve().parents[2]
    module = _load_module(root)

    assert module.quantize_point(0.05, -0.05, 0.0, 0.1) == (1, -1, 0)
    try:
        module.quantize_point(float("nan"), 0.0, 0.0, 0.1)
    except ValueError as exc:
        assert "finite" in str(exc)
    else:
        raise AssertionError("nonfinite coordinates must fail closed")
