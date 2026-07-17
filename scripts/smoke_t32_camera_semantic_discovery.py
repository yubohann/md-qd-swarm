"""CPU acceptance smoke for the City-Lite camera-semantic discovery contract.

No Isaac/Kit process is started.  This validates the camera-frame math and the
state-machine boundary before the real TiledCamera/semantic-render U10 smoke.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl.camera_semantic_discovery import (
    CameraIntrinsics,
    CameraPose,
    ConsecutiveObservationLedger,
    SemanticFrameEvidence,
    executor_waypoint_from_public_measurement,
    project_hidden_target,
    quantized_public_measurement,
    semantic_class_ids_from_metadata,
    semantic_metadata_diagnostics,
)


def _write_new(path: Path, value: dict) -> None:
    if path.exists():
        raise ValueError(f"refusing to overwrite camera semantic smoke: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _main() -> dict:
    intrinsics = CameraIntrinsics(width=100, height=80, fx=50.0, fy=50.0, cx=50.0, cy=40.0)
    identity = CameraPose.from_values(xyz_w=(0.0, 0.0, 0.0), quat_w_world=(1.0, 0.0, 0.0, 0.0))
    forward = project_hidden_target(camera=identity, intrinsics=intrinsics, target_xyz_w=(5.0, 0.0, 0.0), max_depth_m=8.0)
    behind = project_hidden_target(camera=identity, intrinsics=intrinsics, target_xyz_w=(-5.0, 0.0, 0.0), max_depth_m=8.0)
    right = project_hidden_target(camera=identity, intrinsics=intrinsics, target_xyz_w=(5.0, -4.0, 0.0), max_depth_m=8.0)
    left = project_hidden_target(camera=identity, intrinsics=intrinsics, target_xyz_w=(5.0, 4.0, 0.0), max_depth_m=8.0)
    edge = project_hidden_target(camera=identity, intrinsics=intrinsics, target_xyz_w=(5.0, -5.0, 0.0), max_depth_m=8.0)
    yaw_left = CameraPose.from_values(
        xyz_w=(0.0, 0.0, 0.0),
        quat_w_world=(0.7071067811865476, 0.0, 0.0, 0.7071067811865475),
    )
    turned_front = project_hidden_target(camera=yaw_left, intrinsics=intrinsics, target_xyz_w=(0.0, 5.0, 0.0), max_depth_m=8.0)
    evidence = SemanticFrameEvidence(
        semantic_pixel_count=5,
        depth_m=5.02,
        expected_depth_m=5.0,
        depth_tolerance_m=0.10,
        line_of_sight_clear=True,
    )
    blocked = SemanticFrameEvidence(
        semantic_pixel_count=5,
        depth_m=5.0,
        expected_depth_m=5.0,
        depth_tolerance_m=0.10,
        line_of_sight_clear=False,
    )
    insufficient = SemanticFrameEvidence(
        semantic_pixel_count=2,
        depth_m=5.0,
        expected_depth_m=5.0,
        depth_tolerance_m=0.10,
        line_of_sight_clear=True,
    )
    ledger = ConsecutiveObservationLedger(required_frames=3)
    first = ledger.observe(agent_id=0, target_index=4, policy_update_index=10, frame_visible=True)
    second = ledger.observe(agent_id=0, target_index=4, policy_update_index=11, frame_visible=True)
    other_agent = ledger.observe(agent_id=1, target_index=4, policy_update_index=12, frame_visible=True)
    third = ledger.observe(agent_id=0, target_index=4, policy_update_index=12, frame_visible=True)
    reset = ledger.observe(agent_id=0, target_index=5, policy_update_index=20, frame_visible=True)
    reset = ledger.observe(agent_id=0, target_index=5, policy_update_index=21, frame_visible=False)
    post_reset = ledger.observe(agent_id=0, target_index=5, policy_update_index=22, frame_visible=True)
    measurement = quantized_public_measurement(projection=forward, range_bin_m=0.25, angle_bin_deg=2.0)
    reconstructed = executor_waypoint_from_public_measurement(camera=identity, measurement=measurement)
    tiled_info = {
        "semantic_segmentation": {
            "idToLabels": {
                "0": {"class": "BACKGROUND"},
                "47": {"class": "rescue_target"},
            }
        }
    }
    regular_info = [{"semantic_segmentation": {"idToLabels": {"91": {"class": "rescue_target"}}}}]
    tiled_ids = semantic_class_ids_from_metadata(info=tiled_info, semantic_class="rescue_target")
    regular_ids = semantic_class_ids_from_metadata(info=regular_info, semantic_class="rescue_target")
    missing_metadata_rejected = False
    try:
        semantic_class_ids_from_metadata(info={"semantic_segmentation": {}}, semantic_class="rescue_target")
    except ValueError:
        missing_metadata_rejected = True
    tiled_diagnostics = semantic_metadata_diagnostics(tiled_info)
    checks = {
        "front_target_projects_to_image_centre": forward.visible_frustum and abs(float(forward.pixel_u) - 50.0) < 1.0e-9 and abs(float(forward.pixel_v) - 40.0) < 1.0e-9,
        "behind_target_rejected": behind.reason == "behind_camera" and not behind.visible_frustum,
        "left_and_right_are_distinct_image_sides": right.visible_frustum and left.visible_frustum and float(right.pixel_u) > 50.0 > float(left.pixel_u),
        "edge_target_rejected": edge.reason == "outside_image" and not edge.visible_frustum,
        "camera_quaternion_rotates_forward_frustum": turned_front.visible_frustum and abs(float(turned_front.pixel_u) - 50.0) < 1.0e-6,
        "semantic_pixels_depth_and_los_required": evidence.visible(minimum_semantic_pixels=3)[0] and not blocked.visible(minimum_semantic_pixels=3)[0] and not insufficient.visible(minimum_semantic_pixels=3)[0],
        "same_agent_three_contiguous_frames_required": not first["newly_discovered"] and not second["newly_discovered"] and not other_agent["newly_discovered"] and third["newly_discovered"],
        "occlusion_or_miss_resets_consecutive_counter": reset["consecutive_frames"] == 0 and post_reset["consecutive_frames"] == 1 and not post_reset["newly_discovered"],
        "public_measurement_has_no_coordinate_field": all("xyz" not in key.lower() and "coordinate" not in key.lower() for key in measurement) and measurement["hidden_geometry_present"] is False,
        "measurement_is_bearing_elevation_range_only": set(measurement) == {"schema", "measurement_type", "range_m", "bearing_deg", "elevation_deg", "hidden_geometry_present"},
        "executor_waypoint_reconstructs_only_from_quantized_public_measurement": all(abs(reconstructed[index] - (5.0, 0.0, 0.0)[index]) < 1.0e-9 for index in range(3)),
        "tiled_camera_dict_metadata_resolves_semantic_class": tiled_ids == {47},
        "regular_camera_list_metadata_remains_compatible": regular_ids == {91},
        "missing_semantic_metadata_fails_closed": missing_metadata_rejected,
        "metadata_diagnostics_are_non_geometric": tiled_diagnostics == {
            "metadata_type": "dict",
            "top_level_keys": ["semantic_segmentation"],
            "semantic_segmentation_keys": ["idToLabels"],
            "semantic_id_mapping_key": "idToLabels",
            "semantic_id_mapping_count": 2,
            "semantic_label_payloads": ['{"class": "BACKGROUND"}', '{"class": "rescue_target"}'],
        },
    }
    return {
        "schema": "md_qd_swarm_t32_camera_semantic_discovery_cpu_smoke_v1",
        "checks": checks,
        "projection_audits": {"front": forward.to_audit(), "behind": behind.to_audit(), "right": right.to_audit(), "left": left.to_audit(), "edge": edge.to_audit(), "turned_front": turned_front.to_audit()},
        "result": "pass" if all(checks.values()) else "fail",
        "claim_boundary": "CPU-only camera-frame and continuity verification. No IsaacLab camera, target marker, target manifest, runtime admission, action result or C3 performance claim is produced.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    payload = _main()
    _write_new(args.output.resolve(), payload)
    print(json.dumps({"result": payload["result"], "checks": payload["checks"]}, sort_keys=True))
    return 0 if payload["result"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
