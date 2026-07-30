from __future__ import annotations

import json
from pathlib import Path

import pytest

from aerocity_method.adapters.c2_target_task_contract import C2TargetSearchContract
from aerocity_method.contracts.privacy import FORBIDDEN_PUBLIC_KEYS, walk_public_payload


def test_c2_target_search_contract_has_a_target_free_method_bootstrap():
    root = Path(__file__).resolve().parents[2]
    contract = C2TargetSearchContract.load(
        root / "configs" / "external" / "c2_target_search_contract.json"
    )
    bootstrap = contract.to_method_bootstrap()
    walk_public_payload(bootstrap, canaries=("private_surface_001", "private_target_001"))
    assert bootstrap["task_interface"] == "geometry-search-3d"
    assert not set(bootstrap).intersection(FORBIDDEN_PUBLIC_KEYS)
    assert bootstrap["observation_contract"]["dwell_seconds"] == 1.0


def test_c2_sensor_contract_matches_the_upstream_exploration_lidar():
    root = Path(__file__).resolve().parents[2]
    contract = C2TargetSearchContract.load(
        root / "configs" / "external" / "c2_target_search_contract.json"
    )
    assert contract.sensor_contract.horizontal_fov_degrees == 360.0
    assert contract.sensor_contract.vertical_fov_degrees == 90.0


def test_c2_target_search_contract_fails_closed_on_private_boundary_change(tmp_path: Path):
    root = Path(__file__).resolve().parents[2]
    payload = json.loads(
        (root / "configs" / "external" / "c2_target_search_contract.json").read_text(
            encoding="utf-8"
        )
    )
    payload["private_evaluator_fields"].remove("oracle_outcome")
    contract_path = tmp_path / "c2_target_search_contract.json"
    contract_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="private evaluator field boundary"):
        C2TargetSearchContract.load(contract_path)


def test_c2_target_search_contract_fails_closed_on_observation_schema_drift(tmp_path: Path):
    root = Path(__file__).resolve().parents[2]
    payload = json.loads(
        (root / "configs" / "external" / "c2_target_search_contract.json").read_text(
            encoding="utf-8"
        )
    )
    payload["observation_contract"]["target_count"] = 1
    contract_path = tmp_path / "c2_target_search_contract.json"
    contract_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="observation contract fields"):
        C2TargetSearchContract.load(contract_path)
