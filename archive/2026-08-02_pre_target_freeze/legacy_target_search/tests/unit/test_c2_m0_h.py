from __future__ import annotations

import json
from pathlib import Path

from aerocity_method.adapters.c2_m0_h import audit_c2_m0_h


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _config(evidence: str = "evidence.json", status: str = "PASS") -> dict[str, object]:
    return {
        "schema_version": "c2-m0-h-history-gate-v1",
        "source_registry": "registry.json",
        "checks": [
            {
                "pitfall_id": "P01_STATUS_DRIFT",
                "status": status,
                "control": "lock",
                "falsifier": "drift",
                "evidence": [evidence],
            }
        ],
    }


def test_c2_m0_h_repository_gate_passes():
    root = Path(__file__).resolve().parents[2]
    report = audit_c2_m0_h(
        root,
        root / "configs" / "external" / "c2_m0_h_history_gate.json",
    )
    assert report["status"] == "PASS"
    assert report["check_count"] == 15
    assert report["errors"] == []


def test_c2_m0_h_fails_closed_on_missing_evidence(tmp_path: Path):
    _write(tmp_path / "registry.json", {"root_cause_classes": [{"id": "P01"}]})
    config_path = tmp_path / "config.json"
    _write(config_path, _config())
    report = audit_c2_m0_h(tmp_path, config_path)
    assert report["status"] == "NOT_READY"
    assert "P01_STATUS_DRIFT:EVIDENCE_PATH_MISSING" in report["errors"]


def test_c2_m0_h_fails_closed_on_open_or_failed_declaration(tmp_path: Path):
    _write(tmp_path / "registry.json", {"root_cause_classes": [{"id": "P01"}]})
    _write(tmp_path / "evidence.json", {})
    config_path = tmp_path / "config.json"
    _write(config_path, _config(status="OPEN"))
    report = audit_c2_m0_h(tmp_path, config_path)
    assert report["status"] == "NOT_READY"
    assert "P01_STATUS_DRIFT:DECLARED_OPEN" in report["errors"]
