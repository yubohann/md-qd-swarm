from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


def _load_metrics():
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "c2_public_sweep_metrics",
        root / "scripts" / "external_smoke_helpers" / "c2_public_sweep_metrics.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _pcd(path: Path) -> None:
    path.write_text(
        "\n".join(
            (
                "# .PCD v0.7 - Point Cloud Data file format",
                "VERSION 0.7",
                "FIELDS x y z",
                "SIZE 4 4 4",
                "TYPE F F F",
                "COUNT 1 1 1",
                "WIDTH 3",
                "HEIGHT 1",
                "POINTS 3",
                "DATA ascii",
                "2.5 2.5 1.0",
                "2.5 3.0 1.0",
                "2.5 3.5 1.0",
                "",
            )
        ),
        encoding="ascii",
    )


def _config(path: Path) -> Path:
    payload = {
        "schema_version": "c2-public-geometry-sweep-v1",
        "benchmark_id": "C2-Explorer-MARSIM",
        "scene_id": "cubicle_office",
        "pcd_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "world_min": [0.0, 0.0, 0.5],
        "world_max": [6.0, 6.0, 2.0],
        "initial_positions": [[0.5, 0.5, 1.0], [0.5, 5.5, 1.0]],
        "flight_z_m": 1.0,
        "grid_resolution_m": 0.5,
        "horizontal_clearance_m": 0.5,
        "vertical_clearance_m": 0.4,
        "candidate_spacing_m": 1.0,
        "max_route_length_m": 8.0,
        "segment_duration_seconds": 0.5,
        "command_rate_hz": 20.0,
        "claim_limit": "Public geometry only.",
    }
    config = path.with_suffix(".json")
    config.write_text(json.dumps(payload), encoding="utf-8")
    return config


def test_public_sweep_uses_only_frozen_pcd_and_generates_safe_routes(tmp_path: Path):
    pcd = tmp_path / "map.pcd"
    _pcd(pcd)
    metrics = _load_metrics()
    planner = metrics.C2PublicGeometrySweep(
        metrics.PublicSweepConfig.load(_config(pcd)),
        str(pcd),
    )

    routes = planner.plan()
    summary = planner.public_summary(routes)

    assert len(routes) == 2
    assert all(len(route) > 1 for route in routes)
    assert all(length <= 8.0 + 1e-9 for length in summary["route_lengths_m"])
    assert "target" not in repr(routes).lower()
    assert summary["target_visibility"] == "public_geometry_only"


def test_public_sweep_fails_closed_when_pcd_changes_after_freeze(tmp_path: Path):
    pcd = tmp_path / "map.pcd"
    _pcd(pcd)
    config = _config(pcd)
    pcd.write_text(pcd.read_text(encoding="ascii") + "# changed\n", encoding="ascii")

    with pytest.raises(ValueError, match="PCD hash mismatch"):
        _load_metrics().C2PublicGeometrySweep(
            _load_metrics().PublicSweepConfig.load(config),
            str(pcd),
        )
