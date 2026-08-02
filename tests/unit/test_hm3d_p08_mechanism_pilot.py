from __future__ import annotations

import json
from pathlib import Path

import pytest

from aerocity_method.contracts.io import canonical_sha256
from aerocity_method.evaluation.hm3d_exploration_plan import (
    PublicExplorationExecutionPlan,
    PublicRoutePlan,
    PublicTeamCandidatePlan,
)
from scripts.run_hm3d_p08_mechanism_pilot import _load_inputs, run_pilot


def _plan() -> PublicExplorationExecutionPlan:
    routes_a = (
        PublicRoutePlan("uav0", ((0.0, 0.0, 1.0), (1.0, 0.0, 1.0)), 2.0, 3.0),
        PublicRoutePlan("uav1", ((0.0, 1.0, 1.0), (1.0, 1.0, 1.0)), 2.0, 3.0),
    )
    routes_b = (
        PublicRoutePlan("uav0", ((0.0, 0.0, 1.0), (0.0, 0.0, 2.0)), 1.0, 4.0),
        PublicRoutePlan("uav1", ((0.0, 1.0, 1.0), (0.0, 1.0, 2.0)), 1.0, 4.0),
    )
    return PublicExplorationExecutionPlan(
        plan_id="p08-plan",
        scene_id="scene-p08",
        episode_id="episode-p08",
        decision_duration_s=4.0,
        candidates=(
            PublicTeamCandidatePlan("candidate-a", routes_a),
            PublicTeamCandidatePlan("fixed-altitude-control", routes_b, fixed_altitude_control=True),
        ),
    )


def _ledger(plan: PublicExplorationExecutionPlan, selected: str, index: int) -> dict[str, object]:
    return {
        "status": "P07_EXPLORATION_EXECUTION_COMPLETE",
        "synthetic": False,
        "formal_result": False,
        "scene_id": plan.scene_id,
        "public_plan_sha256": plan.digest,
        "selection": {"selected_candidate_id": selected},
        "sensor_profile": {
            "mode": "sparse_range_3d",
            "rgb_enabled": False,
            "depth_enabled": False,
            "range_enabled": True,
        },
        "runtime": {"failure_denominator_complete": True},
        "communication": {"outcome_count": 2, "delivered_count": 2},
        "flight_space_audit_sha256": canonical_sha256({"flight_space": index}),
        "execution_receipt": {
            "observation_ids": [f"range-{index}-0"],
            "agent_outcomes": [{"agent_id": "uav0", "collision": False}],
            "realised_descriptor": (0.2 + index * 0.1, 0.4, 0.8),
            "unrecoverable_failure": False,
        },
        "metric_report": {
            "explored_free_flight_volume_auc_time": 0.2 + index * 0.1,
            "energy_j": 10.0 + index,
        },
    }


def _write_inputs(tmp_path: Path) -> tuple[Path, tuple[Path, ...]]:
    plan = _plan()
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan.to_dict()), encoding="utf-8")
    ledger_paths = []
    for index, selected in enumerate(("candidate-a", "fixed-altitude-control", "candidate-a")):
        path = tmp_path / f"ledger-{index}.json"
        path.write_text(json.dumps(_ledger(plan, selected, index)), encoding="utf-8")
        ledger_paths.append(path)
    return plan_path, tuple(ledger_paths)


def test_p08_pilot_runs_both_selectors_without_camera_inputs(tmp_path: Path):
    plan_path, ledger_paths = _write_inputs(tmp_path)
    payload = run_pilot(plan_path, ledger_paths)

    assert payload["status"] == "P08_MECHANISM_PILOT_COMPLETE_NOT_FORMAL_RESULT"
    assert payload["formal_result"] is False
    assert payload["sensor_profile"] == "sparse_range_3d_camera_free"
    assert payload["selector"]["vanilla_masked_sac"]["last_diagnostics"]["sf_loss"] == 0.0
    assert payload["selector"]["rb_sf_sac"]["last_diagnostics"]["sf_loss"] >= 0.0
    assert payload["rfg"]["credit_transfer_allowed"] is False
    assert payload["rfg"]["exploration_receipts_are_fragment_receipts"] is False


def test_p08_loader_rejects_camera_enabled_ledger(tmp_path: Path):
    plan_path, ledger_paths = _write_inputs(tmp_path)
    payload = json.loads(ledger_paths[0].read_text(encoding="utf-8"))
    payload["sensor_profile"]["depth_enabled"] = True
    ledger_paths[0].write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="camera-enabled"):
        _load_inputs(plan_path, ledger_paths)

