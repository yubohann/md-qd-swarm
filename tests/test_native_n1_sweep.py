from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


def _sweep_module():
    path = Path(__file__).parents[1] / "tools" / "native_n1_sweep.py"
    spec = importlib.util.spec_from_file_location("native_n1_sweep", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load native N1 sweep")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_semantic_target_ids_require_search_target_label() -> None:
    sweep = _sweep_module()
    metadata = {
        "per_camera": [
            {
                "idToLabels": {
                    "0": {"class": "BACKGROUND"},
                    "6": {"class": "prop_structure"},
                    "8": {"class": "search_target"},
                }
            }
        ]
    }
    assert sweep._semantic_target_ids(metadata) == (8,)


def test_semantic_target_ids_reject_non_integer_renderer_id() -> None:
    sweep = _sweep_module()
    with pytest.raises(RuntimeError, match="non-integer id"):
        sweep._semantic_target_ids({"idToLabels": {"target": {"class": "search_target"}}})


def test_semantic_observation_requires_a_positive_pixel() -> None:
    sweep = _sweep_module()
    assert sweep._observed_semantic_id({"semantic_ok": False, "semantic_value": 8}) is None
    assert sweep._observed_semantic_id({"semantic_ok": True, "semantic_value": 8}) == 8
    with pytest.raises(RuntimeError, match="not an integer"):
        sweep._observed_semantic_id({"semantic_ok": True, "semantic_value": 8.5})


def test_lattice_is_three_dimensional_and_clamped() -> None:
    sweep = _sweep_module()

    class Bounds:
        minimum = (-1.0, -1.0, 2.0)
        maximum = (1.0, 1.0, 4.0)

    points = sweep._lattice(Bounds(), 1.0)
    assert len(points) == 27
    assert len({point[2] for point in points}) == 3
    assert all(-1.0 <= point[0] <= 1.0 for point in points)
    assert all(-1.0 <= point[1] <= 1.0 for point in points)
    assert all(2.0 <= point[2] <= 4.0 for point in points)


def test_pitch_fov_rejects_target_outside_vertical_band() -> None:
    sweep = _sweep_module()
    assert sweep._elevation_in_pitch_fov((0.0, 0.0, 10.0), (5.0, 0.0, 8.0), 15.0, 74.0)
    assert not sweep._elevation_in_pitch_fov((0.0, 0.0, 10.0), (0.1, 0.0, 30.0), 15.0, 20.0)
