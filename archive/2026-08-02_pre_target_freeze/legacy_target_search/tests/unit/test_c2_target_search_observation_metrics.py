from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


def _load_metrics():
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "c2_target_search_observation_metrics",
        root / "scripts" / "external_smoke_helpers" / "c2_target_search_observation_metrics.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_evaluation_window_discards_warmup_and_normalizes_ros_wall_clock_time():
    window = _load_metrics().C2EvaluationWindow()

    assert window.relative_timestamp(100.0) is None
    window.begin(100.0)
    assert window.relative_timestamp(99.999) is None
    assert window.relative_timestamp(100.0) == pytest.approx(0.0)
    assert window.relative_timestamp(112.5) == pytest.approx(12.5)
    with pytest.raises(ValueError, match="only once"):
        window.begin(101.0)
