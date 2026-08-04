from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from aerocity_method.adapters.hm3d_baselines import (
    ConservativeTransitTimingModel,
    PublicAgentPose,
    PublicFrontier,
    PublicSearchState,
    build_public_candidate_pool,
    identity_path_guard,
)
from aerocity_method.contracts.models import PublicMethodContext

ROOT = Path(__file__).resolve().parents[2]
CALIBRATOR = ROOT / "scripts" / "calibrate_hm3d_cf2x_transit_timing.py"


def _context() -> PublicMethodContext:
    return PublicMethodContext(
        context_id="timing-context",
        episode_id="timing-episode",
        decision_id="timing-decision",
        agent_features=(("uav0", (0.0,)),),
    )


def test_public_candidate_timing_uses_the_receipt_calibrated_upper_envelope() -> None:
    model = ConservativeTransitTimingModel("unit-timing", 1.0, 0.5)
    state = PublicSearchState(
        context=_context(),
        agents=(PublicAgentPose("uav0", (0.0, 0.0, 1.0), 1.0, 0),),
        frontiers=(PublicFrontier("frontier0", (4.0, 0.0, 1.0), 1.0, 0.0),),
        decision_start_s=0.0,
        decision_duration_s=6.0,
        transit_timing_model=model,
        observe_dwell_s=0.5,
    )
    manifest = build_public_candidate_pool(state, identity_path_guard, candidate_limit=1)[0]
    transit = next(
        row for row in manifest.fragments if row.type_signature.fragment_type == "transit"
    )
    assert transit.planned_end == pytest.approx(4.5)
    assert manifest.cost_hint == pytest.approx(4.5)
    assert "transit_timing_model" in state.to_dict()


def _agent(
    *,
    agent_id: str,
    endpoint_x: float,
    completed_at_s: float | None,
    incomplete_reason: str | None = "transit_timeout",
    minimum_static_mesh_clearance_m: float = 0.40,
    static_clearance_contract_violation: bool = False,
) -> dict[str, object]:
    return {
        "agent_id": agent_id,
        "command_path_m": [[0.0, 0.0, 0.0], [endpoint_x, 0.0, 0.0]],
        "transit_completed": completed_at_s is not None,
        "transit_completed_at_s": completed_at_s,
        "transit_failure_reason": (None if completed_at_s is not None else incomplete_reason),
        "transit_collision": False,
        "transit_out_of_bounds": False,
        "observation_collision": False,
        "observation_out_of_bounds": False,
        "minimum_static_mesh_clearance_m": minimum_static_mesh_clearance_m,
        "static_clearance_contract_required_m": 0.30,
        "static_clearance_contract_violation": static_clearance_contract_violation,
    }


def _receipt_payload(
    agents: list[dict[str, object]],
    *,
    horizontal_approach_speed_gain_mps_per_m: float = 0.4,
    waypoint_settle_speed_mps: float = 0.3,
    tracking_clearance_margin_m: float = 0.15,
    maximum_yaw_rate_deg_s: float = 10.0,
    execution_deadline_s: float = 20.0,
    calibration_only_timeout_probe: bool = False,
) -> dict[str, object]:
    return {
        "schema_version": "hm3d-p07-physx-execution-smoke-v1",
        "synthetic": False,
        "formal_result": False,
        "cf2x_usd_sha256": "f" * 64,
        "fleet_size": 2,
        "action_budget_s": 20.0,
        "execution_deadline_s": execution_deadline_s,
        "calibration_only_timeout_probe": calibration_only_timeout_probe,
        "arrival_tolerance_m": 0.1,
        "physics_dt_s": 1.0 / 120.0,
        "engineering_debug": {
            "execution": {
                "execution_deadline_s": execution_deadline_s,
                "calibration_only_timeout_probe": calibration_only_timeout_probe,
                "agents": agents,
                "controller_tracking": {
                    "attitude_control": "force-rate-limited-yaw-so3-v2",
                    "maximum_yaw_rate_deg_s": maximum_yaw_rate_deg_s,
                    "horizontal_approach_speed_gain_mps_per_m": (
                        horizontal_approach_speed_gain_mps_per_m
                    ),
                    "waypoint_settle_speed_mps": waypoint_settle_speed_mps,
                    "tracking_clearance_margin_m": tracking_clearance_margin_m,
                },
                "static_trace_clearance": {
                    "method": "unit-exact-static-mesh-trace-v1",
                    "scope": "unit physics trace",
                    "static_clearance_contract_required_m": 0.30,
                    "static_clearance_contract_passed": all(
                        agent["static_clearance_contract_violation"] is False for agent in agents
                    ),
                },
            }
        },
    }


def test_calibrator_keeps_censored_timeout_and_rejects_it_under_the_shared_budget(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    output = tmp_path / "timing.json"
    first.write_text(
        json.dumps(
            _receipt_payload(
                [
                    _agent(agent_id="uav0", endpoint_x=4.0, completed_at_s=7.5),
                    _agent(agent_id="uav1", endpoint_x=8.0, completed_at_s=13.0),
                ]
            )
        ),
        encoding="utf-8",
    )
    second.write_text(
        json.dumps(
            _receipt_payload(
                [
                    _agent(agent_id="uav0", endpoint_x=10.0, completed_at_s=16.0),
                    _agent(agent_id="uav1", endpoint_x=12.0, completed_at_s=None),
                ]
            )
        ),
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            sys.executable,
            str(CALIBRATOR),
            "--input",
            str(first),
            "--input",
            str(second),
            "--output",
            str(output),
            "--decision-budget-s",
            "20",
            "--observation-dwell-s",
            "0.5",
            "--tracking-margin-s",
            "0.5",
            "--calibration-id",
            "unit-calibration",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "CALIBRATION_PASS" in result.stdout
    calibration = json.loads(output.read_text(encoding="utf-8"))
    assert calibration["status"] == "CALIBRATION_PASS"
    assert len(calibration["completed_transit_checks"]) == 3
    timeout = calibration["censored_timeout_checks"]
    assert len(timeout) == 1
    assert timeout[0]["predicted_transit_seconds"] + 0.5 > 20.0
    assert calibration["identifiability"]["turn_penalty"] == "unidentified_not_imputed"
    assert calibration["controller_tracking_profile"] == {
        "attitude_control": "force-rate-limited-yaw-so3-v2",
        "maximum_yaw_rate_deg_s": 10.0,
        "horizontal_approach_speed_gain_mps_per_m": 0.4,
        "waypoint_settle_speed_mps": 0.3,
        "tracking_clearance_margin_m": 0.15,
    }
    assert calibration["execution_profile"] == {
        "cf2x_usd_sha256": "f" * 64,
        "fleet_size": 2,
        "physics_dt_s": 1.0 / 120.0,
        "arrival_tolerance_m": 0.1,
        "controller_tracking": calibration["controller_tracking_profile"],
    }
    assert calibration["static_trace_safety_contract"] == {
        "static_clearance_contract_required_m": 0.30,
        "source_trace_method": "unit-exact-static-mesh-trace-v1",
        "source_trace_scope": "unit physics trace",
    }


def test_calibrator_accepts_the_current_camera_free_execution_receipt_schema(
    tmp_path: Path,
) -> None:
    first = tmp_path / "current-first.json"
    second = tmp_path / "current-second.json"
    output = tmp_path / "timing.json"
    for path, agents in (
        (
            first,
            [
                _agent(agent_id="uav0", endpoint_x=4.0, completed_at_s=7.5),
                _agent(agent_id="uav1", endpoint_x=8.0, completed_at_s=13.0),
            ],
        ),
        (
            second,
            [
                _agent(agent_id="uav0", endpoint_x=10.0, completed_at_s=16.0),
                _agent(agent_id="uav1", endpoint_x=12.0, completed_at_s=None),
            ],
        ),
    ):
        payload = _receipt_payload(agents)
        payload["schema_version"] = "hm3d-p07-camera-free-exploration-execution-v1"
        payload["status"] = "P07_EXPLORATION_EXECUTION_COMPLETE"
        path.write_text(json.dumps(payload), encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            str(CALIBRATOR),
            "--input",
            str(first),
            "--input",
            str(second),
            "--output",
            str(output),
            "--decision-budget-s",
            "20",
            "--observation-dwell-s",
            "0.5",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "CALIBRATION_PASS" in result.stdout
    assert json.loads(output.read_text(encoding="utf-8"))["status"] == "CALIBRATION_PASS"


def test_calibrator_uses_a_real_short_probe_deadline_as_the_timeout_lower_bound(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first.json"
    second = tmp_path / "timeout-probe.json"
    third = tmp_path / "third.json"
    output = tmp_path / "timing.json"
    first.write_text(
        json.dumps(
            _receipt_payload(
                [
                    _agent(agent_id="uav0", endpoint_x=4.0, completed_at_s=7.5),
                    _agent(agent_id="uav1", endpoint_x=8.0, completed_at_s=13.0),
                ]
            )
        ),
        encoding="utf-8",
    )
    timed_out = _agent(agent_id="uav1", endpoint_x=12.0, completed_at_s=None)
    timed_out["transit_attempted"] = True
    timed_out["transit_attempt_actual_end_s"] = 10.0
    second.write_text(
        json.dumps(
            _receipt_payload(
                [
                    timed_out,
                ],
                execution_deadline_s=10.0,
                calibration_only_timeout_probe=True,
            )
        ),
        encoding="utf-8",
    )
    third.write_text(
        json.dumps(
            _receipt_payload(
                [
                    _agent(agent_id="uav0", endpoint_x=10.0, completed_at_s=16.0),
                    _agent(agent_id="uav1", endpoint_x=11.0, completed_at_s=18.0),
                ]
            )
        ),
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            sys.executable,
            str(CALIBRATOR),
            "--input",
            str(first),
            "--input",
            str(second),
            "--input",
            str(third),
            "--output",
            str(output),
            "--decision-budget-s",
            "21",
            "--observation-dwell-s",
            "0.5",
            "--tracking-margin-s",
            "0.5",
            "--calibration-id",
            "unit-short-deadline",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "CALIBRATION_PASS" in result.stdout
    calibration = json.loads(output.read_text(encoding="utf-8"))
    timeout = calibration["censored_timeout_checks"]
    assert timeout[0]["source_decision_budget_s"] == pytest.approx(20.0)
    assert timeout[0]["source_execution_deadline_s"] == pytest.approx(10.0)
    assert timeout[0]["lower_bound_transit_seconds"] == pytest.approx(10.0)
    assert timeout[0]["predicted_transit_seconds"] + 0.5 > 10.0
    assert timeout[0]["calibration_only_timeout_probe"] is True


def test_calibrator_rejects_mixed_controller_tracking_profiles(tmp_path: Path) -> None:
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    output = tmp_path / "timing.json"
    first.write_text(
        json.dumps(
            _receipt_payload(
                [
                    _agent(agent_id="uav0", endpoint_x=4.0, completed_at_s=7.5),
                    _agent(agent_id="uav1", endpoint_x=8.0, completed_at_s=13.0),
                ]
            )
        ),
        encoding="utf-8",
    )
    second.write_text(
        json.dumps(
            _receipt_payload(
                [
                    _agent(agent_id="uav0", endpoint_x=10.0, completed_at_s=16.0),
                    _agent(agent_id="uav1", endpoint_x=12.0, completed_at_s=None),
                ],
                horizontal_approach_speed_gain_mps_per_m=0.8,
            )
        ),
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            sys.executable,
            str(CALIBRATOR),
            "--input",
            str(first),
            "--input",
            str(second),
            "--output",
            str(output),
            "--decision-budget-s",
            "20",
            "--observation-dwell-s",
            "0.5",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "different execution profiles" in result.stderr
    assert not output.exists()


def test_calibrator_rejects_non_timeout_as_a_speed_censor(tmp_path: Path) -> None:
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    output = tmp_path / "timing.json"
    first.write_text(
        json.dumps(
            _receipt_payload(
                [
                    _agent(agent_id="uav0", endpoint_x=4.0, completed_at_s=7.5),
                    _agent(agent_id="uav1", endpoint_x=8.0, completed_at_s=13.0),
                ]
            )
        ),
        encoding="utf-8",
    )
    second.write_text(
        json.dumps(
            _receipt_payload(
                [
                    _agent(agent_id="uav0", endpoint_x=10.0, completed_at_s=16.0),
                    _agent(
                        agent_id="uav1",
                        endpoint_x=12.0,
                        completed_at_s=None,
                        incomplete_reason="collision",
                    ),
                ]
            )
        ),
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            sys.executable,
            str(CALIBRATOR),
            "--input",
            str(first),
            "--input",
            str(second),
            "--output",
            str(output),
            "--decision-budget-s",
            "20",
            "--observation-dwell-s",
            "0.5",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "explicit transit_timeout reason" in result.stderr
    assert not output.exists()


def test_calibrator_rejects_a_completed_trace_that_breaches_static_clearance(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    output = tmp_path / "timing.json"
    first.write_text(
        json.dumps(
            _receipt_payload(
                [
                    _agent(agent_id="uav0", endpoint_x=4.0, completed_at_s=7.5),
                    _agent(agent_id="uav1", endpoint_x=8.0, completed_at_s=13.0),
                ]
            )
        ),
        encoding="utf-8",
    )
    second.write_text(
        json.dumps(
            _receipt_payload(
                [
                    _agent(
                        agent_id="uav0",
                        endpoint_x=10.0,
                        completed_at_s=16.0,
                        minimum_static_mesh_clearance_m=0.25,
                        static_clearance_contract_violation=True,
                    ),
                    _agent(agent_id="uav1", endpoint_x=12.0, completed_at_s=None),
                ]
            )
        ),
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            sys.executable,
            str(CALIBRATOR),
            "--input",
            str(first),
            "--input",
            str(second),
            "--output",
            str(output),
            "--decision-budget-s",
            "20",
            "--observation-dwell-s",
            "0.5",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "failed static clearance contract" in result.stderr
    assert not output.exists()
