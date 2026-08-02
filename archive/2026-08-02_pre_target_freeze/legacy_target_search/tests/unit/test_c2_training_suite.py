from __future__ import annotations

import json
from pathlib import Path

import pytest

from aerocity_method.adapters.c2_training_suite import (
    C2CompatibleSceneManifest,
    C2TrainingSuite,
    audit_c2_training_suite,
)


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_repository_training_suite_is_explicitly_blocked_until_c2b_c2c_and_map_admission():
    root = Path(__file__).resolve().parents[2]
    report = audit_c2_training_suite(
        root, root / "configs" / "external" / "c2_training_suite.json"
    )
    assert report["status"] == "TRAINING_NOT_READY"
    assert report["official_training_roles"] == {
        "development": ["cubicle_office", "open_plan_office"],
        "frozen_holdout": ["octa_maze"],
    }
    assert report["compatible_family"]["status"] == "PLANNED"
    assert "C2B_RUNTIME_CLOSURE_NOT_READY" in report["open_blockers"]
    assert "C2C_COMMON_BUDGET_NOT_READY" in report["open_blockers"]
    assert "C2_COMPATIBLE_SCENE_FAMILY_NOT_REGISTERED" in report["open_blockers"]


def test_training_suite_rejects_an_official_scene_assigned_to_the_wrong_split(tmp_path: Path):
    root = Path(__file__).resolve().parents[2]
    payload = json.loads(
        (root / "configs" / "external" / "c2_training_suite.json").read_text(encoding="utf-8")
    )
    payload["official_training_roles"]["development"] = ["cubicle_office", "octa_maze"]
    payload["official_training_roles"]["frozen_holdout"] = ["open_plan_office"]
    path = tmp_path / "suite.json"
    _write(path, payload)
    with pytest.raises(ValueError, match="frozen v1 split"):
        C2TrainingSuite.load(path)


def test_planned_compatible_manifest_refuses_fabricated_map_entries(tmp_path: Path):
    payload = {
        "schema_version": "c2-compatible-scene-manifest-v1",
        "family_id": "test-family",
        "status": "PLANNED",
        "generation_contract": {},
        "maps": [
            {
                "scene_id": "invented",
                "split_role": "development",
                "pcd_path": "maps/invented.pcd",
                "pcd_sha256": "a" * 64,
                "source_license": "Apache-2.0",
                "source_reference": "unit",
                "layout_family": "office",
                "structural_axes": ["connectivity", "occlusion"],
            }
        ],
        "claim_limit": "unit",
    }
    path = tmp_path / "manifest.json"
    _write(path, payload)
    with pytest.raises(ValueError, match="must not list invented maps"):
        C2CompatibleSceneManifest.load(path)
