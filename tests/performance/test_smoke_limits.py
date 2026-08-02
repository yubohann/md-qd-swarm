from __future__ import annotations

from pathlib import Path

from aerocity_method.contracts.io import read_json_object
from aerocity_method.evaluation.performance import run_performance_smoke_trials

ROOT = Path(__file__).resolve().parents[2]


def test_frozen_m0_performance_smoke_limits():
    config = read_json_object(ROOT / "configs" / "toy" / "performance_limits.json")
    report = run_performance_smoke_trials(config)
    assert report["dependency_ready"] is True
    assert report["status"] == "PASS", report
