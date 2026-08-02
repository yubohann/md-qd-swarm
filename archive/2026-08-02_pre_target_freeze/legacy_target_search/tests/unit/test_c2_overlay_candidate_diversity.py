from __future__ import annotations

import json
from pathlib import Path

from aerocity_method.adapters.c2_overlay_candidate_diversity import (
    audit_c2_overlay_candidate_diversity,
)


def _aggregate(*, windows: int, multi_legal: int, digest: str) -> dict[str, object]:
    return {
        "schema_version": "c2-overlay-runtime-admission-v1",
        "status": "PASS",
        "evidence_scope": "aggregate_only",
        "source_runtime_evidence_sha256": digest,
        "agent_count": 2,
        "observed_agent_count": 2,
        "decision_windows": windows,
        "windows_with_any_legal_candidate": windows,
        "windows_with_two_or_more_legal_candidates": multi_legal,
        "candidate_count": {"total": windows * 2, "minimum_per_window": 2, "maximum_per_window": 2},
        "legal_mask": {"legal_entries": windows * 2, "masked_entries": 0},
        "actions_issued": windows,
        "receipts": {"bound": windows, "applied": windows, "rejected": 0},
        "execution_agents_with_commands": 2,
        "execution_agents_with_measured_motion": 2,
        "candidate_diversity_status": "NOT_SUFFICIENT_FOR_BENCHMARK_ADMISSION",
        "issues": [],
        "claim_limit": "aggregate only",
    }


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _config(runs: list[dict[str, str]]) -> dict[str, object]:
    return {
        "schema_version": "c2-overlay-candidate-diversity-v1",
        "criteria": {
            "minimum_development_scenes": 2,
            "minimum_decision_windows_per_scene": 2,
            "minimum_legal_candidates_per_window": 2,
            "forbid_frozen_holdout": True,
        },
        "runs": runs,
    }


def test_public_multi_scene_audit_passes_without_copying_private_runtime_data(tmp_path: Path):
    _write(tmp_path / "one.json", _aggregate(windows=3, multi_legal=3, digest="a" * 64))
    _write(tmp_path / "two.json", _aggregate(windows=2, multi_legal=2, digest="b" * 64))
    config_path = tmp_path / "config.json"
    _write(
        config_path,
        _config(
            [
                {"scene_id": "scene_one", "role": "development", "report_path": "one.json"},
                {"scene_id": "scene_two", "role": "development", "report_path": "two.json"},
            ]
        ),
    )

    report = audit_c2_overlay_candidate_diversity(tmp_path, config_path)

    assert report["status"] == "PASS"
    assert report["development_scene_count"] == 2
    assert set(report["scene_summaries"][0]) == {
        "scene_id",
        "role",
        "source_runtime_evidence_sha256",
        "decision_windows",
        "windows_with_any_legal_candidate",
        "windows_with_two_or_more_legal_candidates",
        "candidate_count",
        "legal_mask",
        "receipts",
    }
    rendered = json.dumps(report)
    assert "frontier_1" not in rendered
    assert "private-source-observation-1" not in rendered


def test_diagnostic_scene_does_not_satisfy_development_diversity_requirement(tmp_path: Path):
    _write(tmp_path / "one.json", _aggregate(windows=3, multi_legal=2, digest="a" * 64))
    _write(tmp_path / "two.json", _aggregate(windows=3, multi_legal=3, digest="b" * 64))
    config_path = tmp_path / "config.json"
    _write(
        config_path,
        _config(
            [
                {"scene_id": "scene_one", "role": "development", "report_path": "one.json"},
                {"scene_id": "scene_two", "role": "diagnostic_only", "report_path": "two.json"},
            ]
        ),
    )

    report = audit_c2_overlay_candidate_diversity(tmp_path, config_path)

    assert report["status"] == "NOT_READY"
    assert "DEVELOPMENT_SCENE_COUNT_BELOW_MINIMUM" in report["issues"]
    assert "scene_one:WINDOW_WITHOUT_TWO_LEGAL_CANDIDATES" in report["issues"]
