from __future__ import annotations

import json
from pathlib import Path

from aerocity_method.adapters.c2_observation_schema import audit_c2_observation_schema


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_observation_schema_repository_passes_with_three_runtime_witnesses():
    root = Path(__file__).resolve().parents[2]
    report = audit_c2_observation_schema(
        root,
        root / "configs" / "external" / "c2_observation_schema_gate.json",
    )
    assert report["status"] == "PASS"
    assert report["case_count"] == 3
    assert report["errors"] == []


def test_observation_schema_fails_closed_on_scene_coverage_mismatch(tmp_path: Path):
    root = Path(__file__).resolve().parents[2]
    config = json.loads(
        (root / "configs" / "external" / "c2_observation_schema_gate.json").read_text()
    )
    config["protocol_path"] = str(root / "configs" / "external" / "c2_protocol.json")
    config["cases"] = config["cases"][:-1]
    config_path = tmp_path / "config.json"
    _write(config_path, config)
    report = audit_c2_observation_schema(tmp_path, config_path)
    assert report["status"] == "NOT_READY"
    assert "SCENE_COVERAGE_MISMATCH" in report["errors"]
