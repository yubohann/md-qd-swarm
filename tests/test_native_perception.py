from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch

from md_qd_swarm.native_perception import (
    aggregate_native_perception_sequence,
    evaluate_native_camera_snapshot,
)

TOKEN_SHA256 = "b" * 64


class _Camera:
    def __init__(self) -> None:
        rgb = torch.zeros((2, 7, 9, 3), dtype=torch.uint8)
        rgb[0, 3, 4] = 255
        depth = torch.full((2, 7, 9, 1), 20.0)
        depth[0, 3, 4, 0] = 5.0
        semantic = torch.zeros((2, 7, 9, 1), dtype=torch.int32)
        semantic[0, 3, 4, 0] = 17
        intrinsic = torch.tensor(
            [[5.0, 0.0, 4.0], [0.0, 5.0, 3.0], [0.0, 0.0, 1.0]]
        ).repeat(2, 1, 1)
        self.cfg = SimpleNamespace(width=9, height=7)
        self.data = SimpleNamespace(
            output={
                "rgb": rgb,
                "distance_to_image_plane": depth,
                "semantic_segmentation": semantic,
            },
            intrinsic_matrices=intrinsic,
            pos_w=torch.zeros((2, 3)),
            quat_w_world=torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(2, 1),
            info={
                "semantic_segmentation": {
                    "idToLabels": {
                        "17": {"class": "search_target", "target_id": "target-a"}
                    }
                }
            },
        )


def test_native_snapshot_keeps_raw_detection_separate_from_episode_n5() -> None:
    evidence = evaluate_native_camera_snapshot(
        camera=_Camera(),
        target_positions_w_m={
            "target-a": (5.0, 0.0, 0.0),
            "target-b": (5.0, 0.0, 0.0),
        },
        recognition_range_m=10.0,
        declared_visibility_profile="haze",
        minimum_rgb_contrast=0.10,
        required_confirmation_frames=3,
        timestamp_ns=1_000_000,
        action_token_sha256=TOKEN_SHA256,
    )

    assert evidence["n4_inside_frustum_ids"] == ["target-a", "target-b"]
    assert evidence["raw_semantic_depth_ids"] == ["target-a"]
    assert evidence["degraded_semantic_depth_ids"] == ["target-a"]
    assert evidence["n4_without_raw_detection_ids"] == ["target-b"]
    assert evidence["episode_n5_admitted"] is False
    assert len(evidence["episode_n5_blockers"]) == 2
    assert evidence["target_semantic_mapping"]["missing_target_ids"] == ["target-b"]
    assert evidence["target_semantic_mapping"]["frame_instance_mapping_verified"] is True
    assert len(evidence["per_camera"]) == 2


def test_native_snapshot_accepts_a_frame_with_no_target_semantic_ids() -> None:
    camera = _Camera()
    camera.data.output["semantic_segmentation"].zero_()
    camera.data.info = {"semantic_segmentation": {"idToLabels": {"0": "BACKGROUND"}}}

    evidence = evaluate_native_camera_snapshot(
        camera=camera,
        target_positions_w_m={"target-a": (5.0, 0.0, 0.0)},
        recognition_range_m=10.0,
        declared_visibility_profile="clear",
        minimum_rgb_contrast=0.05,
        required_confirmation_frames=1,
        timestamp_ns=1,
        action_token_sha256=TOKEN_SHA256,
    )

    assert evidence["n4_count"] == 1
    assert evidence["raw_semantic_depth_count"] == 0
    assert evidence["episode_n5_admitted"] is False


def test_native_snapshot_sequence_uses_consecutive_frame_confirmation() -> None:
    snapshots = [
        evaluate_native_camera_snapshot(
            camera=_Camera(),
            target_positions_w_m={"target-a": (5.0, 0.0, 0.0)},
            recognition_range_m=10.0,
            declared_visibility_profile="haze",
            minimum_rgb_contrast=0.10,
            required_confirmation_frames=3,
            timestamp_ns=timestamp,
            action_token_sha256=TOKEN_SHA256,
        )
        for timestamp in (1, 2, 3)
    ]

    evidence = aggregate_native_perception_sequence(
        snapshots,
        required_confirmation_frames=3,
        authorized_action_token_sha256=TOKEN_SHA256,
        route_completed=True,
        timed_out=False,
        guard_intervention_count=0,
        return_failed=False,
    )

    assert evidence["sensor_confirmed_ids"] == ["target-a"]
    assert evidence["perception_frame_count"] == 3
    assert evidence["rgb_frame_count"] == 3
    assert evidence["action_token_sha256"] == TOKEN_SHA256
    assert evidence["episode_n5_admitted"] is True
    assert evidence["episode_n5_blockers"] == []


def test_native_sequence_rejects_foreign_token_tampering_and_replay() -> None:
    snapshots = [
        evaluate_native_camera_snapshot(
            camera=_Camera(),
            target_positions_w_m={"target-a": (5.0, 0.0, 0.0)},
            recognition_range_m=10.0,
            declared_visibility_profile="haze",
            minimum_rgb_contrast=0.10,
            required_confirmation_frames=2,
            timestamp_ns=timestamp,
            action_token_sha256=TOKEN_SHA256,
        )
        for timestamp in (1, 2)
    ]
    arguments = {
        "required_confirmation_frames": 2,
        "authorized_action_token_sha256": TOKEN_SHA256,
        "route_completed": True,
        "timed_out": False,
        "guard_intervention_count": 0,
        "return_failed": False,
    }

    foreign = copy.deepcopy(snapshots)
    foreign[1]["action_token_sha256"] = "c" * 64
    with pytest.raises(ValueError, match="foreign action token"):
        aggregate_native_perception_sequence(foreign, **arguments)

    retimed = copy.deepcopy(snapshots)
    retimed[1]["timestamp_ns"] = 3
    with pytest.raises(ValueError, match="evidence hash mismatch"):
        aggregate_native_perception_sequence(retimed, **arguments)

    replayed = [snapshots[0], copy.deepcopy(snapshots[0])]
    with pytest.raises(ValueError, match="strictly increasing"):
        aggregate_native_perception_sequence(replayed, **arguments)


def test_native_sequence_fails_admission_when_execution_is_unsafe() -> None:
    snapshot = evaluate_native_camera_snapshot(
        camera=_Camera(),
        target_positions_w_m={"target-a": (5.0, 0.0, 0.0)},
        recognition_range_m=10.0,
        declared_visibility_profile="clear",
        minimum_rgb_contrast=0.05,
        required_confirmation_frames=1,
        timestamp_ns=1,
        action_token_sha256=TOKEN_SHA256,
    )
    evidence = aggregate_native_perception_sequence(
        [snapshot],
        required_confirmation_frames=1,
        authorized_action_token_sha256=TOKEN_SHA256,
        route_completed=False,
        timed_out=True,
        guard_intervention_count=1,
        return_failed=True,
    )

    assert evidence["episode_n5_admitted"] is False
    assert len(evidence["episode_n5_blockers"]) == 4
