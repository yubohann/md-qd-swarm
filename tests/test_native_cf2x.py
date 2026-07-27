from __future__ import annotations

import inspect
import math
from dataclasses import dataclass

import pytest
import torch

from md_qd_swarm.method.policy_contract import unavailable_public_route_features
from md_qd_swarm.native_backend import NativeExecutionUnavailable
from md_qd_swarm.native_cf2x import (
    MAX_THRUST_PER_ROTOR_N,
    _bounded_vertical_targets,
    _camera_aperture,
    _camera_frame_metrics,
    _camera_pitch_quaternion_wxyz,
    _fixed_safe_thrust,
    _flight_altitude_bounds,
    _ideal_induced_energy_j,
    _resolve_action_token_routes,
    _start_pose_rows,
    _yaw_quaternion_wxyz,
)
from md_qd_swarm.native_isaac_session import (
    _public_route_feature_evidence,
    _require_complete_communication_window,
)
from md_qd_swarm.runtime.local_belief import OnlineViewPose
from md_qd_swarm.runtime.receipts import ActionToken


def _catalogue() -> dict:
    return {
        "start_poses": [
            {
                "pose_id": "start-a",
                "position_w_m": [1.0, 2.0, 3.0],
                "heading_deg": 90.0,
            },
            {
                "pose_id": "start-b",
                "position_w_m": [4.0, 5.0, 6.0],
                "heading_deg": -45.0,
            },
        ]
    }


def test_camera_aperture_reconstructs_requested_fov() -> None:
    focal_length = 24.0
    for fov in (45.0, 60.0, 90.0):
        aperture = _camera_aperture(focal_length, fov)
        reconstructed = math.degrees(2.0 * math.atan(aperture / (2.0 * focal_length)))
        assert reconstructed == pytest.approx(fov)


def test_ideal_induced_energy_proxy_is_positive_and_time_additive() -> None:
    step = [[[0.06935, 0.06935, 0.06935, 0.06935]]]
    one = _ideal_induced_energy_j(step, dt_s=1.0 / 60.0)
    two = _ideal_induced_energy_j(step * 2, dt_s=1.0 / 60.0)

    assert one > 0.0
    assert two == pytest.approx(2.0 * one)
    with pytest.raises(ValueError, match="invalid rotor thrust"):
        _ideal_induced_energy_j([[[-0.1]]], dt_s=1.0)


@pytest.mark.parametrize("fov", [0.0, 180.0, -1.0, 200.0])
def test_camera_aperture_rejects_nonphysical_fov(fov: float) -> None:
    with pytest.raises(ValueError, match="camera FOV"):
        _camera_aperture(24.0, fov)


def test_camera_frame_metrics_distinguish_scene_content_from_far_clip() -> None:
    output = {
        "rgb": torch.tensor(
            [[[[0, 10, 20], [30, 40, 50]], [[60, 70, 80], [90, 100, 110]]]],
            dtype=torch.uint8,
        ),
        "distance_to_image_plane": torch.tensor(
            [[[[20.0], [4.0]], [[20.0], [8.0]]]], dtype=torch.float32
        ),
        "semantic_segmentation": torch.tensor(
            [[[[0], [0]], [[2], [2]]]], dtype=torch.int32
        ),
    }

    row = _camera_frame_metrics(output, far_clip_m=20.0)[0]

    assert row["rgb_min"] == 0.0
    assert row["rgb_max"] == 110.0
    assert row["rgb_std"] > 0.0
    assert row["finite_depth_fraction"] == 1.0
    assert row["non_far_depth_fraction"] == 0.5
    assert row["finite_depth_min_m"] == 4.0
    assert row["finite_depth_max_m"] == 20.0
    assert row["semantic_unique_id_count"] == 2


def test_camera_frame_metrics_reject_shape_drift() -> None:
    with pytest.raises(ValueError, match="admitted ABI"):
        _camera_frame_metrics(
            {
                "rgb": torch.zeros((1, 2, 2, 4)),
                "distance_to_image_plane": torch.zeros((1, 2, 2, 1)),
                "semantic_segmentation": torch.zeros((1, 2, 2, 1)),
            },
            far_clip_m=20.0,
        )


def test_heading_and_camera_pitch_quaternions_are_normalized() -> None:
    yaw = _yaw_quaternion_wxyz(90.0)
    pitch = _camera_pitch_quaternion_wxyz(15.0)
    assert yaw == pytest.approx((math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)))
    assert pitch == pytest.approx(
        (math.cos(math.radians(7.5)), 0.0, math.sin(math.radians(7.5)), 0.0)
    )
    assert sum(value * value for value in yaw) == pytest.approx(1.0)
    assert sum(value * value for value in pitch) == pytest.approx(1.0)


def test_start_pose_rows_preserve_public_order_and_values() -> None:
    rows = _start_pose_rows(
        _catalogue(),
        {"agent_start_pose_ids": ["start-b", "start-a"], "fleet_size": 2},
    )
    assert [row["pose_id"] for row in rows] == ["start-b", "start-a"]
    assert rows[0]["position_w_m"] == [4.0, 5.0, 6.0]
    assert rows[0]["heading_deg"] == -45.0


def test_start_pose_rows_reject_missing_pose_and_fleet_mismatch() -> None:
    with pytest.raises(ValueError, match="absent"):
        _start_pose_rows(
            _catalogue(),
            {"agent_start_pose_ids": ["missing"], "fleet_size": 1},
        )
    with pytest.raises(ValueError, match="fleet size"):
        _start_pose_rows(
            _catalogue(),
            {"agent_start_pose_ids": ["start-a"], "fleet_size": 2},
        )


@pytest.mark.parametrize(
    "position,heading",
    [
        ([1.0, 2.0], 0.0),
        ([1.0, True, 3.0], 0.0),
        ([1.0, "2", 3.0], 0.0),
        ([1.0, 2.0, 3.0], True),
        ([1.0, 2.0, 3.0], "north"),
    ],
)
def test_start_pose_rows_reject_malformed_values(position, heading) -> None:
    catalogue = _catalogue()
    catalogue["start_poses"][0]["position_w_m"] = position
    catalogue["start_poses"][0]["heading_deg"] = heading
    with pytest.raises(ValueError, match="malformed"):
        _start_pose_rows(
            catalogue,
            {"agent_start_pose_ids": ["start-a"], "fleet_size": 1},
        )


def test_flight_altitude_bounds_and_vertical_targets_stay_inside_envelope() -> None:
    catalogue = {
        "flight_bounds_w_m": {
            "minimum": [-10.0, -10.0, 8.9],
            "maximum": [10.0, 10.0, 15.0],
        }
    }
    assert _flight_altitude_bounds(catalogue) == (8.9, 15.0)
    starts = torch.tensor([[0.0, 0.0, 9.9], [0.0, 0.0, 14.8]])
    targets = _bounded_vertical_targets(
        starts,
        minimum_altitude_m=8.9,
        maximum_altitude_m=15.0,
    )
    assert targets[:, 2].tolist() == pytest.approx([10.35, 14.35])
    assert torch.equal(targets[:, :2], starts[:, :2])


@pytest.mark.parametrize(
    "catalogue",
    [
        {},
        {"flight_bounds_w_m": {"minimum": [0, 0], "maximum": [1, 1, 2]}},
        {"flight_bounds_w_m": {"minimum": [0, 0, 3], "maximum": [1, 1, 2]}},
    ],
)
def test_flight_altitude_bounds_reject_malformed_catalogue(catalogue: dict) -> None:
    with pytest.raises(ValueError, match="flight bounds|altitude bounds"):
        _flight_altitude_bounds(catalogue)


class _FakeRobotData:
    def __init__(self) -> None:
        self.root_pos_w = torch.tensor([[0.0, 0.0, 9.9], [1.0, 2.0, 9.9]])
        self.root_lin_vel_w = torch.zeros((2, 3))
        self.root_quat_w = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(2, 1)
        self.root_ang_vel_b = torch.zeros((2, 3))


class _FakeRobot:
    def __init__(self) -> None:
        self.data = _FakeRobotData()
        self.device = "cpu"
        self.num_instances = 2
        self.num_thrusters = 4
        arm = 0.046
        yaw_ratio = 0.006
        self.allocation_matrix = torch.tensor(
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0, 1.0],
                [-arm, arm, arm, -arm],
                [-arm, -arm, arm, arm],
                [yaw_ratio, -yaw_ratio, yaw_ratio, -yaw_ratio],
            ]
        )


def test_fixed_safe_thrust_is_batched_finite_and_legally_bounded() -> None:
    robot = _FakeRobot()
    target = robot.data.root_pos_w + torch.tensor([[0.2, 0.0, 0.45]])
    command = _fixed_safe_thrust(
        robot=robot,
        target_xyz=target,
        target_yaw_deg=torch.tensor([0.0, 25.0]),
    )

    assert command.thrust.shape == (2, 4)
    assert torch.isfinite(command.thrust).all()
    assert torch.all(command.thrust >= 0.0)
    assert torch.all(command.thrust <= MAX_THRUST_PER_ROTOR_N)
    assert command.desired_velocity_w.shape == (2, 3)
    assert command.attitude_allocation_scale.shape == (2, 1)
    assert command.yaw_allocation_scale.shape == (2, 1)


def test_fixed_safe_thrust_rejects_wrong_batch_shape() -> None:
    robot = _FakeRobot()
    with pytest.raises(ValueError, match="target positions"):
        _fixed_safe_thrust(
            robot=robot,
            target_xyz=torch.zeros((1, 3)),
            target_yaw_deg=0.0,
        )


def test_native_reset_renders_without_advancing_physics() -> None:
    from md_qd_swarm.native_cf2x import NativeCF2XSwarm

    source = inspect.getsource(NativeCF2XSwarm.spawn)
    assert "sim.forward()" in source
    assert "sim.render()" in source
    assert "sim.step(" not in source


def test_action_token_execution_applies_the_frozen_waypoint_settle_contract() -> None:
    from md_qd_swarm.native_cf2x import NativeCF2XSwarm

    signature = inspect.signature(NativeCF2XSwarm.run_action_token_diagnostic)
    source = inspect.getsource(NativeCF2XSwarm.run_action_token_diagnostic)
    assert "waypoint_settle_time_s" in signature.parameters
    assert "settle_remaining" in source
    assert "required_settle_steps_by_agent" in source
    assert "all_waypoint_holds_completed" in source
    assert '"timing_model_id": "stop-to-stop-trapezoidal-v1"' in source


def test_native_online_update_physically_executes_the_followup_token() -> None:
    from md_qd_swarm.native_isaac_session import _PersistentIsaacRuntime

    source = inspect.getsource(_PersistentIsaacRuntime.execute)
    assert "execute_followup_action(" in source
    assert "while True:" in source
    assert "terminal_update = not final_decision.should_continue" in source
    assert "rolling_executions.append(next_execution)" in source
    assert '"rolling_horizon_updates"' in source
    assert '"fov_modified_by_atmosphere": False' in source
    assert '"navigation_depth_degraded_by_atmosphere": False' in source
    assert '"cumulative_n5_count"' in source
    assert '"native_rolling_realized_qd"' in source
    assert "except OnlineCandidatePoolUnavailable as error" in source
    assert '"native_episode_execution_receipt"' in source
    assert '"online_n3_admission": online_admission_evidence' in source


def test_action_token_routes_require_bound_pose_and_heading() -> None:
    pose = OnlineViewPose(
        "frontier-a",
        (1.0, 2.0, 3.0),
        (2.0, 2.0, 3.0),
        1,
        2.0,
        (1, 2, 3),
    )
    token = ActionToken(
        "action",
        "a" * 64,
        "b" * 64,
        "c" * 64,
        "d" * 64,
        10.0,
        (0.2, 0.3, 0.4),
        ((pose.pose_id,),),
        ((pose.heading_deg,),),
    )

    assert _resolve_action_token_routes(token, (pose,), fleet_size=1) == ((pose,),)
    with pytest.raises(ValueError, match="unknown pose"):
        _resolve_action_token_routes(token, (), fleet_size=1)
    bad_heading = ActionToken(
        "action",
        "a" * 64,
        "b" * 64,
        "c" * 64,
        "d" * 64,
        10.0,
        (0.2, 0.3, 0.4),
        ((pose.pose_id,),),
        ((45.0,),),
    )
    with pytest.raises(ValueError, match="heading contradicts"):
        _resolve_action_token_routes(bad_heading, (pose,), fleet_size=1)


def _communication_execution_evidence() -> dict:
    return {
        "route_completed": True,
        "route_completed_step": 1,
        "communication_hold_steps": 2,
        "communication_hold_completed": True,
        "applied_agent_positions_w_m": [
            [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 0.0, 1.0]],
            [[0.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
        ],
        "evidence_canary": "preserved",
    }


def test_complete_communication_window_uses_measured_post_route_samples() -> None:
    step, hold_steps, window = _require_complete_communication_window(
        _communication_execution_evidence()
    )
    assert (step, hold_steps) == (1, 2)
    assert window[0] == ((1.0, 0.0, 1.0), (1.0, 0.0, 1.0))


def test_incomplete_route_preserves_native_execution_evidence() -> None:
    evidence = _communication_execution_evidence()
    evidence.update(route_completed=False, route_completed_step=None)
    with pytest.raises(NativeExecutionUnavailable, match="route did not complete") as caught:
        _require_complete_communication_window(evidence)
    assert caught.value.execution_evidence["evidence_canary"] == "preserved"


def test_incomplete_communication_hold_preserves_native_execution_evidence() -> None:
    evidence = _communication_execution_evidence()
    evidence["communication_hold_completed"] = False
    with pytest.raises(NativeExecutionUnavailable, match="hold did not complete") as caught:
        _require_complete_communication_window(evidence)
    assert caught.value.execution_evidence["evidence_canary"] == "preserved"


def test_short_communication_window_preserves_native_execution_evidence() -> None:
    evidence = _communication_execution_evidence()
    evidence["applied_agent_positions_w_m"][1].pop()
    with pytest.raises(NativeExecutionUnavailable, match="missing applied position") as caught:
        _require_complete_communication_window(evidence)
    assert caught.value.execution_evidence["evidence_canary"] == "preserved"


@dataclass(frozen=True)
class _CandidateDigestStub:
    candidate_sha256: str

    def digest(self) -> str:
        return self.candidate_sha256


def test_public_route_feature_evidence_binds_the_ordered_candidate_pool() -> None:
    candidates = (_CandidateDigestStub("a" * 64), _CandidateDigestStub("b" * 64))
    features = tuple(
        unavailable_public_route_features(candidate.digest()) for candidate in candidates
    )
    evidence = _public_route_feature_evidence(candidates, features)
    assert evidence["feature_count"] == 2
    assert evidence["candidate_digest_alignment_verified"] is True
    assert evidence["private_target_information_used"] is False
    assert [row["candidate_sha256"] for row in evidence["features"]] == [
        "a" * 64,
        "b" * 64,
    ]
    with pytest.raises(ValueError, match="not aligned"):
        _public_route_feature_evidence(tuple(reversed(candidates)), features)
