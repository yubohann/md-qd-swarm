"""Static CPU smoke for the low-cost C3 viewpoint sensor-runtime contract."""

from __future__ import annotations

import ast
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"
MOUNTS = ROOT / "scripts" / "s4_s5_city_rescue_sensor_mounts.py"


def _function(tree: ast.AST, name: str) -> ast.FunctionDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"missing function {name}")


def main() -> int:
    runner_source = RUNNER.read_text(encoding="utf-8-sig")
    mounts_source = MOUNTS.read_text(encoding="utf-8-sig")
    runner_tree = ast.parse(runner_source)
    mounts_tree = ast.parse(mounts_source)
    semantic_camera = _function(mounts_tree, "_make_semantic_camera")
    camera_calls = [
        node for node in ast.walk(semantic_camera)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "TiledCameraCfg"
    ]
    assert len(camera_calls) == 1
    data_types = next(keyword.value for keyword in camera_calls[0].keywords if keyword.arg == "data_types")
    assert ast.literal_eval(data_types) == ["semantic_segmentation", "distance_to_image_plane"]
    confirmation_start = runner_source.index("root_rows_for_confirm =")
    confirmation_end = runner_source.index("if close_agents:", confirmation_start)
    confirmation_block = runner_source[confirmation_start:confirmation_end]
    # Source-level assertions deliberately avoid importing the live runner,
    # because importing it launches Isaac through its cf2x bridge.
    checks = {
        "semantic_camera_excludes_rgb": 'data_types=["semantic_segmentation", "distance_to_image_plane"]' in mounts_source,
        "generic_sensor_update_does_not_force_every_recompute": "force_recompute=bool(force_recompute)" in mounts_source,
        "semantic_camera_requires_explicit_update_flag": "update_semantic_camera: bool = False" in mounts_source,
        "viewpoint_route_rejects_online_voxel_mapping": "camera-viewpoint-route C3 prohibits --enable-online-lidar-voxel-map" in runner_source,
        "voxel_integration_is_guarded": "if voxel_map is not None:\n                _integrate_lidar_to_map(" in runner_source,
        "inner_transit_disables_semantic_render": "render_semantic_camera = False" in runner_source,
        "semantic_discovery_restricted_to_duty_observers": "allowed_agent_ids=set(dwell_decision.semantic_camera_agent_ids)" in runner_source,
        "route_and_yaw_hashes_required_before_render": "PublicViewPoseDwell(" in runner_source and "proposal_yaw_schedule_hash" in runner_source,
        "three_frame_dwell_comes_from_public_schedule": "sensor_duty_cycle.frames_for" in runner_source,
        "renderer_metadata_warmup_is_one_time_and_viewpoint_bound": (
            "semantic_metadata_warmup_frames_rendered < SEMANTIC_METADATA_WARMUP_RENDER_FRAMES" in runner_source
            and "any(request.arrived for request in public_dwell_requests)" in runner_source
        ),
        "stale_full_frame_audit_disabled_for_viewpoint_contract": "if not viewpoint_sensor_duty_cycle_active:" in runner_source,
        "confirmation_binds_new_public_pose_from_quantized_measurement": (
            "public_confirmation_view_pose(" in runner_source
            and "known_target_camera_measurements" in runner_source
            and "known_target_discovery_cameras" in runner_source
        ),
        "confirmation_uses_fresh_scheduled_camera_frames_only": (
            "confirmation_frame_results.get(" in confirmation_block
            and "fresh_scheduled_confirmation_dwell" in confirmation_block
            and "_semantic_camera_frame(" not in confirmation_block
        ),
        "confirmation_requires_separate_three_frame_ledger": (
            "confirmation_camera_ledger = ConsecutiveObservationLedger(" in runner_source
            and "confirmation_camera_ledger.observe(" in runner_source
        ),
        "legacy_confirmation_frame_reuse_removed": "target_confirmation_semantic_camera_check" not in runner_source,
        "local_lidar_feeds_trajectory_protection_without_map_retention": (
            "_local_lidar_safety_snapshot(" in runner_source
            and "local_lidar_safety_events.append(" in runner_source
            and "robot.write_root_velocity_to_sim(" in runner_source
            and "local_lidar_safety_ring(" in runner_source
        ),
    }
    payload = {
        "schema": "md_qd_swarm_t32_camera_viewpoint_sensor_runtime_contract_cpu_smoke_v1",
        "checks": checks,
        "result": "pass" if all(checks.values()) else "fail",
        "claim_boundary": "Static source verification only. No Isaac process, map, target, route execution, seed, C3 label or performance result is produced.",
    }
    print(json.dumps(payload, sort_keys=True))
    return 0 if payload["result"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
