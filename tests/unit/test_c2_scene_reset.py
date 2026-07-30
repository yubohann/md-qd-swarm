from __future__ import annotations

import json
from pathlib import Path

from aerocity_method.adapters.c2_scene_reset import audit_c2_scene_reset


def test_c2_scene_reset_fails_closed_when_a_sequence_run_is_removed(tmp_path: Path):
    root = Path(__file__).resolve().parents[2]
    config = json.loads(
        (root / "configs" / "external" / "c2_scene_reset_gate.json").read_text(
            encoding="utf-8"
        )
    )
    config["scenes"][0]["reset_witnesses"] = config["scenes"][0]["reset_witnesses"][:2]
    config_path = tmp_path / "c2_scene_reset_gate.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    report = audit_c2_scene_reset(root, config_path)
    assert report["status"] == "NOT_READY"
    assert any(
        error.startswith("open_plan_office:RESET_SEQUENCE_MUST_HAVE_THREE_RUNS")
        for error in report["errors"]
    )


def test_repository_scene_reset_gate_passes_after_runtime_aba_runs_exist():
    root = Path(__file__).resolve().parents[2]
    report = audit_c2_scene_reset(
        root,
        root / "configs" / "external" / "c2_scene_reset_gate.json",
    )
    assert report["status"] == "PASS"
    assert report["scene_validator_passed"] is True
    assert report["asset_closure_passed"] is True
    assert report["reset_stable"] is True
