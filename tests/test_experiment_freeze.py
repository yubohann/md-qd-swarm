import json
from pathlib import Path

import pytest

from md_qd_swarm.experiment_freeze import (
    load_and_validate_freeze,
    validate_experiment_freeze,
    validate_private_test_seeds,
)

ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "examples" / "five_day_experiment_freeze.json"


def test_committed_five_day_freeze_is_complete() -> None:
    _payload, summary = load_and_validate_freeze(FREEZE)
    assert summary["paired_scored_samples_per_condition"] == 10
    assert summary["experiment_blocks"] == 12


def test_freeze_rejects_missing_arm_and_blind_rerun() -> None:
    payload = json.loads(FREEZE.read_text(encoding="utf-8"))
    del payload["methods"]["arms"]["Q0R0"]
    with pytest.raises(ValueError, match="method arms"):
        validate_experiment_freeze(payload)

    payload = json.loads(FREEZE.read_text(encoding="utf-8"))
    payload["runtime_policy"]["rerun_blind_test"] = True
    with pytest.raises(ValueError, match="blind test reruns"):
        validate_experiment_freeze(payload)

    payload = json.loads(FREEZE.read_text(encoding="utf-8"))
    payload["authority"]["catalogue_hash"] = "stale"
    with pytest.raises(ValueError, match="catalogue_hash"):
        validate_experiment_freeze(payload)


def test_freeze_rejects_incomplete_generator_identity_and_quality_gates() -> None:
    payload = json.loads(FREEZE.read_text(encoding="utf-8"))
    del payload["design"]["target_generation"]["minimum_local_occupancy"]
    with pytest.raises((KeyError, ValueError), match="minimum_local_occupancy"):
        validate_experiment_freeze(payload)

    payload = json.loads(FREEZE.read_text(encoding="utf-8"))
    payload["quality_gates"]["minimum_n1_over_n0"] = 1.1
    with pytest.raises(ValueError, match="minimum_n1_over_n0"):
        validate_experiment_freeze(payload)


def test_freeze_requires_haze_main_condition_and_paired_visual_calibration() -> None:
    payload = json.loads(FREEZE.read_text(encoding="utf-8"))
    payload["design"]["center_candidate"]["visibility_profile"] = "clear"
    with pytest.raises(ValueError, match="main visibility"):
        validate_experiment_freeze(payload)

    payload = json.loads(FREEZE.read_text(encoding="utf-8"))
    payload["design"]["visual_limited_calibration"][
        "same_geometry_route_required"
    ] = False
    with pytest.raises(ValueError, match="geometry and route"):
        validate_experiment_freeze(payload)


def test_private_test_seed_tampering_and_split_overlap_fail_closed() -> None:
    payload, _ = load_and_validate_freeze(FREEZE)
    private = {
        "split_role": "test",
        "scenario_seeds": [9001, 9002, 9003, 9004, 9005],
        "commitment_salt": "test-only",
    }
    from md_qd_swarm.experiment_freeze import private_test_seed_commitment

    payload["splits"]["blind_test_seed_file_sha256"] = private_test_seed_commitment(private)
    assert len(validate_private_test_seeds(payload, private)) == 5
    private["scenario_seeds"][0] = payload["splits"]["train_scenario_seeds"][0]
    with pytest.raises(ValueError, match="commitment mismatch|overlap"):
        validate_private_test_seeds(payload, private)
