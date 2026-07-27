"""Evaluator-private adapter from Isaac camera tensors to N4/N5 diagnostics."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

from .citylite_adapter import target_semantic_mapping_evidence
from .contracts import Vec3
from .runtime.atmosphere import apply_visibility_profile
from .runtime.perception import (
    CameraIntrinsics,
    ConfirmationTracker,
    FrameDetections,
    evaluate_camera_frame,
    merge_synchronized_frames,
)


def _tensor_sha256(value: Any) -> str:
    tensor = value.detach().contiguous().cpu()
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )


def _snapshot_evidence_sha256(snapshot: Mapping[str, Any]) -> str:
    excluded = {
        "snapshot_evidence_sha256",
        "episode_n5_admitted",
        "episode_n5_blockers",
    }
    payload = {key: value for key, value in snapshot.items() if key not in excluded}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def evaluate_native_camera_snapshot(
    *,
    camera: Any,
    target_positions_w_m: Mapping[str, Sequence[float]],
    recognition_range_m: float,
    declared_visibility_profile: str,
    minimum_rgb_contrast: float,
    required_confirmation_frames: int,
    timestamp_ns: int,
    action_token_sha256: str,
) -> dict[str, Any]:
    """Evaluate one synchronized raw frame without promoting it to episode N5."""

    if not target_positions_w_m:
        raise ValueError("native perception snapshot requires private target positions")
    if (
        not isinstance(required_confirmation_frames, int)
        or isinstance(required_confirmation_frames, bool)
        or required_confirmation_frames < 1
    ):
        raise ValueError("native confirmation frame count must be positive")
    if any(len(position) != 3 for position in target_positions_w_m.values()):
        raise ValueError("native target positions must be three-dimensional")
    if not _is_sha256(action_token_sha256):
        raise ValueError("native perception requires an authorized ActionToken SHA-256")
    target_positions = {
        str(target_id): Vec3(*(float(value) for value in position))
        for target_id, position in target_positions_w_m.items()
    }
    mapping = target_semantic_mapping_evidence(camera, tuple(target_positions))
    if mapping["frame_instance_mapping_verified"] is not True:
        raise ValueError(
            "native frame contains a search-target semantic ID without one exact target mapping"
        )
    per_target_ids = {
        target_id: frozenset(int(value) for value in semantic_ids)
        for target_id, semantic_ids in mapping["target_semantic_ids"].items()
        if semantic_ids
    }
    search_ids = frozenset(int(value) for value in mapping["search_target_semantic_ids"])
    output = camera.data.output
    rgb = output["rgb"]
    depth = output["distance_to_image_plane"]
    semantic = output["semantic_segmentation"]
    intrinsics = camera.data.intrinsic_matrices
    camera_positions = camera.data.pos_w
    camera_quaternions = camera.data.quat_w_world
    fleet_size = int(rgb.shape[0])
    if any(int(value.shape[0]) != fleet_size for value in (depth, semantic, intrinsics)):
        raise ValueError("native camera tensor batch dimensions disagree")

    raw_frames = []
    degraded_frames = []
    frame_rows: list[dict[str, Any]] = []
    for agent_index in range(fleet_size):
        matrix = intrinsics[agent_index].detach().cpu()
        depth_image = depth[agent_index, ..., 0].detach().cpu().tolist()
        semantic_image = semantic[agent_index, ..., 0].detach().cpu().tolist()
        rgb_image = rgb[agent_index].detach().cpu().tolist()
        common = {
            "timestamp_ns": timestamp_ns,
            "target_positions": target_positions,
            "camera_position": Vec3(
                *(float(value) for value in camera_positions[agent_index].detach().cpu().tolist())
            ),
            "camera_quaternion_wxyz": tuple(
                float(value)
                for value in camera_quaternions[agent_index].detach().cpu().tolist()
            ),
            "intrinsics": CameraIntrinsics(
                width=int(camera.cfg.width),
                height=int(camera.cfg.height),
                fx=float(matrix[0, 0].item()),
                fy=float(matrix[1, 1].item()),
                cx=float(matrix[0, 2].item()),
                cy=float(matrix[1, 2].item()),
            ),
            "recognition_range_m": float(recognition_range_m),
            "depth_image_m": depth_image,
            "semantic_image": semantic_image,
            "search_target_semantic_ids": search_ids,
            "target_semantic_ids": per_target_ids,
        }
        raw_frame = evaluate_camera_frame(
            **common,
            visibility_profile="clear",
        )
        atmospheric = apply_visibility_profile(
            rgb_image,
            depth_image,
            declared_visibility_profile,
        )
        degraded_frame = evaluate_camera_frame(
            **common,
            rgb_image=atmospheric.rgb_image,
            visibility_profile=declared_visibility_profile,
            minimum_rgb_contrast=minimum_rgb_contrast,
        )
        raw_frames.append(raw_frame)
        degraded_frames.append(degraded_frame)
        frame_rows.append(
            {
                "agent_index": agent_index,
                "inside_frustum_ids": sorted(raw_frame.inside_frustum_ids),
                "raw_semantic_depth_ids": sorted(raw_frame.semantic_depth_ids),
                "degraded_semantic_depth_ids": sorted(
                    degraded_frame.semantic_depth_ids
                ),
                "degraded_rgb_contrast_by_target": list(
                    degraded_frame.rgb_contrast_by_target
                ),
                "atmospheric_forward_model": atmospheric.metadata(),
                "rgb_sha256": _tensor_sha256(rgb[agent_index]),
                "depth_sha256": _tensor_sha256(depth[agent_index]),
                "semantic_sha256": _tensor_sha256(semantic[agent_index]),
            }
        )
    raw_merged = merge_synchronized_frames(raw_frames)
    degraded_merged = merge_synchronized_frames(degraded_frames)
    contrast_by_target = dict(degraded_merged.rgb_contrast_by_target)
    attenuated_hashes = sorted(
        str(row["atmospheric_forward_model"]["attenuated_rgb_sha256"])
        for row in frame_rows
    )
    degraded_rgb_bundle_sha256 = hashlib.sha256(
        "".join(attenuated_hashes).encode("ascii")
    ).hexdigest()
    blockers = ["one snapshot is not a complete token execution sequence"]
    if required_confirmation_frames > 1:
        blockers.append("one synchronized frame cannot satisfy consecutive-frame confirmation")
    evidence = {
        "formal": False,
        "evaluator_private": True,
        "action_token_sha256": action_token_sha256,
        "timestamp_ns": timestamp_ns,
        "declared_visibility_profile": declared_visibility_profile,
        "evaluated_sensor_profile": (
            "native-rendered-rgb-plus-depth-conditioned-atmospheric-forward-model"
        ),
        "minimum_rgb_contrast": float(minimum_rgb_contrast),
        "required_confirmation_frames": required_confirmation_frames,
        "target_semantic_mapping": mapping,
        "n4_inside_frustum_ids": sorted(raw_merged.inside_frustum_ids),
        "raw_semantic_depth_ids": sorted(raw_merged.semantic_depth_ids),
        "degraded_semantic_depth_ids": sorted(degraded_merged.semantic_depth_ids),
        "degraded_rgb_contrast_by_target": sorted(contrast_by_target.items()),
        "degraded_rgb_bundle_sha256": degraded_rgb_bundle_sha256,
        "n4_count": len(raw_merged.inside_frustum_ids),
        "raw_semantic_depth_count": len(raw_merged.semantic_depth_ids),
        "degraded_semantic_depth_count": len(degraded_merged.semantic_depth_ids),
        "n4_without_raw_detection_ids": sorted(
            raw_merged.inside_frustum_ids - raw_merged.semantic_depth_ids
        ),
        "raw_detection_lost_after_attenuation_ids": sorted(
            raw_merged.semantic_depth_ids - degraded_merged.semantic_depth_ids
        ),
        "per_camera": frame_rows,
        "episode_n5_admitted": not blockers,
        "episode_n5_blockers": blockers,
    }
    evidence["snapshot_evidence_sha256"] = _snapshot_evidence_sha256(evidence)
    return evidence


def aggregate_native_perception_sequence(
    snapshots: Sequence[Mapping[str, Any]],
    *,
    required_confirmation_frames: int,
    authorized_action_token_sha256: str,
    route_completed: bool,
    timed_out: bool,
    guard_intervention_count: int,
    return_failed: bool,
) -> dict[str, Any]:
    """Apply the production consecutive-frame tracker to native diagnostic snapshots."""

    if not snapshots:
        raise ValueError("native perception sequence must not be empty")
    if not _is_sha256(authorized_action_token_sha256):
        raise ValueError("native sequence requires an authorized ActionToken SHA-256")
    if (
        not isinstance(guard_intervention_count, int)
        or isinstance(guard_intervention_count, bool)
        or guard_intervention_count < 0
    ):
        raise ValueError("guard intervention count must be a non-negative integer")
    tracker = ConfirmationTracker(required_confirmation_frames)
    final = None
    for snapshot in snapshots:
        if snapshot.get("action_token_sha256") != authorized_action_token_sha256:
            raise ValueError("native perception sequence contains a foreign action token")
        if snapshot.get("snapshot_evidence_sha256") != _snapshot_evidence_sha256(snapshot):
            raise ValueError("native perception snapshot evidence hash mismatch")
        frame = FrameDetections(
            timestamp_ns=int(snapshot["timestamp_ns"]),
            inside_frustum_ids=frozenset(snapshot["n4_inside_frustum_ids"]),
            semantic_depth_ids=frozenset(snapshot["degraded_semantic_depth_ids"]),
            rgb_contrast_by_target=tuple(
                (str(target_id), float(value))
                for target_id, value in snapshot["degraded_rgb_contrast_by_target"]
            ),
            visibility_profile=str(snapshot["declared_visibility_profile"]),
            rgb_frame_sha256=str(snapshot["degraded_rgb_bundle_sha256"]),
            action_token_sha256=authorized_action_token_sha256,
        )
        final = tracker.observe(frame)
    assert final is not None
    blockers = []
    if not route_completed:
        blockers.append("authorized route did not complete")
    if timed_out:
        blockers.append("authorized route timed out")
    if guard_intervention_count:
        blockers.append("safety guard intervened during the authorized route")
    if return_failed:
        blockers.append("authorized route did not complete its explicit return")
    return {
        "formal": False,
        "evaluator_private": True,
        "snapshot_count": len(snapshots),
        "required_confirmation_frames": required_confirmation_frames,
        "inside_frustum_ids": sorted(final.inside_frustum_ids),
        "degraded_semantic_depth_ids": sorted(final.semantic_depth_ids),
        "sensor_confirmed_ids": sorted(final.confirmed_ids),
        "perception_frame_count": final.perception_frame_count,
        "rgb_frame_count": final.rgb_frame_count,
        "perception_evidence_sha256": final.perception_evidence_sha256,
        "action_token_sha256": final.action_token_sha256,
        "episode_n5_admitted": not blockers,
        "episode_n5_blockers": blockers,
    }
