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


def test_missing_caric_checkout_is_not_reported_as_a_historical_reproduction(tmp_path: Path):
    builder = _load_builder()
    row = {
        "benchmark_id": "caric",
        "spatial_dimension": 3,
        "checkout": "external/baselines/caric-mission",
        "commit": "f051ae630c5dda1b750bdc717fa467650e2b30e7",
        "license_status": "unresolved",
        "claim_limit": "test",
        "scores": {},
        "score_justifications": {},
    }
    report = builder._static_repository_candidate(tmp_path, row)
    assert report["source_locked"] is False
    assert report["license_audit_attempted"] is False
    assert report["reproduction_status"] == "not_deployed"
    assert report["reproduction_attempted"] is False
    assert report["evidence_artifacts"] == []


def test_missing_aerial_gym_checkout_is_not_reported_as_a_historical_reproduction(
    tmp_path: Path,
):
    builder = _load_builder()
    row = {
        "benchmark_id": "aerial-gym-simulator",
        "spatial_dimension": 3,
        "checkout": "external/baselines/aerial-gym-simulator",
        "commit": "f0d0f05283f7897bab5a1bcc7b19b91cebbab218",
        "license_status": "clear",
        "claim_limit": "test",
        "scores": {},
        "score_justifications": {},
    }
    report = builder._static_repository_candidate(tmp_path, row)
    assert report["source_locked"] is False
    assert report["license_audit_attempted"] is False
    assert report["reproduction_status"] == "not_deployed"
    assert report["reproduction_attempted"] is False
    assert report["evidence_artifacts"] == []
