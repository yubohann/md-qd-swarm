from __future__ import annotations

import importlib.util
import json
from argparse import Namespace
from pathlib import Path

import pytest


def _module():
    root = Path(__file__).resolve().parents[2]
    path = root / "scripts" / "run_hm3d_h15_sensor_pilot.py"
    spec = importlib.util.spec_from_file_location("hm3d_h15_sensor_pilot", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _args(tmp_path: Path, scene_id: str) -> Namespace:
    visual = tmp_path / "visual.usd"
    collision = tmp_path / "collision.usd"
    positions = tmp_path / "positions.json"
    visual.write_bytes(b"visual")
    collision.write_bytes(b"collision")
    positions.write_text(
        json.dumps(
            {
                "scene_id": scene_id,
                "views": [{"camera_position_w_m": [0.0, 0.0, 0.0]}] * 6,
            }
        ),
        encoding="utf-8",
    )
    return Namespace(
        visual_usd=visual,
        collision_usd=collision,
        camera_positions_json=positions,
        scene_id=scene_id,
    )


def test_static_input_check_rejects_scene_mismatch_before_isaac_launch(tmp_path: Path):
    module = _module()
    args = _args(tmp_path, "requested-scene")
    args.camera_positions_json.write_text(
        json.dumps({"scene_id": "wrong-scene", "views": [{}] * 6}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="before Isaac launch"):
        module._validate_static_inputs(args)


def test_static_input_check_accepts_six_views(tmp_path: Path):
    module = _module()
    module._validate_static_inputs(_args(tmp_path, "scene-1"))
