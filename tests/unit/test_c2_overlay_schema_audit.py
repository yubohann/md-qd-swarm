from __future__ import annotations

import importlib.util
import json
from pathlib import Path


def _load_module(root: Path):
    path = root / "scripts" / "audit_c2_overlay_schema.py"
    spec = importlib.util.spec_from_file_location("audit_c2_overlay_schema", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_overlay_schema_audit_passes_for_bounded_selection_contract():
    root = Path(__file__).resolve().parents[2]
    module = _load_module(root)
    report = module.audit_c2_overlay_schema(
        root / "configs" / "external" / "c2_overlay_schema.json"
    )
    assert report["status"] == "PASS"
    assert report["admission_status"] == "SCHEMA_ONLY"
    assert "existing legal candidate ID" in report["enforced_properties"][1]


def test_overlay_schema_audit_fails_closed_when_selection_uses_masked_candidate(tmp_path: Path):
    root = Path(__file__).resolve().parents[2]
    module = _load_module(root)
    payload = json.loads(
        (root / "configs" / "external" / "c2_overlay_schema.json").read_text(encoding="utf-8")
    )
    payload["selection"]["candidate_id"] = "candidate-002"
    path = tmp_path / "config.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    report = module.audit_c2_overlay_schema(path)
    assert report["status"] == "NOT_READY"
    assert report["errors"] == ["SCHEMA_WITNESS_INVALID:ValueError"]
