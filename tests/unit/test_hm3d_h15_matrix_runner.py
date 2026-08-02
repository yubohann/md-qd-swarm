from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MATRIX_RUNNER = ROOT / "scripts" / "run_hm3d_h15_sensor_matrix.py"


def _load_runner():
    spec = importlib.util.spec_from_file_location("hm3d_h15_matrix_runner", MATRIX_RUNNER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_matrix_runner_has_complete_serial_matrix_plan(tmp_path: Path):
    module = _load_runner()
    assert [(fleet, mode) for fleet in module.FLEET_SIZES for mode in module.SENSOR_PILOT_MODES] == [
        (2, "physics_only"), (2, "sparse_range_3d"), (2, "low_resolution_depth"), (2, "depth_256"), (2, "event_driven_rgbd"),
        (4, "physics_only"), (4, "sparse_range_3d"), (4, "low_resolution_depth"), (4, "depth_256"), (4, "event_driven_rgbd"),
        (6, "physics_only"), (6, "sparse_range_3d"), (6, "low_resolution_depth"), (6, "depth_256"), (6, "event_driven_rgbd"),
    ]
    assert module._row_path(tmp_path, 6, "event_driven_rgbd").name == "row_N6_event_driven_rgbd_v1.json"


def test_matrix_runner_rejects_invalid_runtime_arguments(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    module = _load_runner()
    missing = tmp_path / "missing.exe"
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_hm3d_h15_sensor_matrix.py", "--isaac-python", str(missing), "--scene-id", "scene",
            "--visual-usd", str(missing), "--collision-usd", str(missing), "--camera-positions-json", str(missing),
            "--rows-dir", str(tmp_path / "rows"), "--p06-output", str(tmp_path / "p06.json"),
            "--audit-output", str(tmp_path / "audit.json"), "--ledger-output", str(tmp_path / "ledger.json"),
        ],
    )
    with pytest.raises(FileNotFoundError, match="Isaac Python"):
        module.main()
