from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_builder():
    root = Path(__file__).resolve().parents[2]
    script = root / "scripts" / "build_benchmark_qualification_evidence.py"
    spec = importlib.util.spec_from_file_location("benchmark_evidence_builder", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_missing_marvel_checkout_is_not_reported_as_a_historical_reproduction():
    root = Path(__file__).resolve().parents[2]
    builder = _load_builder()
    row = {
        "benchmark_id": "marvel",
        "spatial_dimension": 2,
        "checkout": "external/baselines/marvel",
        "commit": "318c2a6016d0f2d1dbb0dd08b3f8f8224b361e4c",
        "license_status": "clear",
        "claim_limit": "test",
        "scores": {},
        "score_justifications": {},
    }
    report = builder._marvel(root, row)
    assert report["source_locked"] is False
    assert report["reproduction_status"] == "not_deployed"
    assert report["reproduction_attempted"] is False
    assert report["evidence_artifacts"] == []


def test_missing_falcon_checkout_is_not_reported_as_a_historical_reproduction():
    root = Path(__file__).resolve().parents[2]
    builder = _load_builder()
    row = {
        "benchmark_id": "falcon",
        "spatial_dimension": 3,
        "checkout": "external/baselines/falcon-official",
        "commit": "312eb4d32c6c7af1a482f94a0a204aa2bb150cca",
        "license_status": "unresolved",
        "claim_limit": "test",
        "scores": {},
        "score_justifications": {},
    }
    report = builder._falcon(root, row)
    assert report["source_locked"] is False
    assert report["reproduction_status"] == "not_deployed"
    assert report["reproduction_attempted"] is False
    assert report["evidence_artifacts"] == []
