from __future__ import annotations

import importlib.util
import json
from pathlib import Path


def _load_auditor():
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "c2_runtime_opportunities",
        root / "scripts" / "audit_c2_runtime_opportunities.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_runtime_opportunity_audit_rejects_absolute_ros_timestamps_before_scoring(
    tmp_path: Path,
):
    witness_path = tmp_path / "legacy.private.json"
    witness_path.write_text(json.dumps({"map": "cubicle_office"}), encoding="utf-8")

    report = _load_auditor().audit(
        Path(__file__).resolve().parents[2],
        witness_path,
        config_path=tmp_path / "unused.json",
        evaluation_horizon_seconds=30.0,
    )

    assert report["status"] == "NOT_READY"
    assert report["reason"] == "EVALUATION_TIMESTAMP_BASIS_MISSING"
    assert "confirmed_recall" not in report
