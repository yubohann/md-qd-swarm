"""CPU smoke proving v3 target sampling accepts only bound public ViewPose routes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for path in (ROOT, SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from method.t32_qd_rl.camera_viewpoint_route import build_view_poses, viewpoint_route_payload  # noqa: E402
from method.t32_qd_rl.camera_semantic_discovery import CameraIntrinsics  # noqa: E402
from method.t32_qd_rl.camera_viewpoint_coverage import PublicCameraViewpointCoverageContract  # noqa: E402
from method.t32_qd_rl.camera_viewpoint_plan import build_fleet_viewpoint_plan  # noqa: E402
import t32_city_lite_legal_free_space_targets as targets  # noqa: E402


def main() -> int:
    cell_xyz = [(float(index), float(agent), 9.0 + float(index % 2)) for agent in range(8) for index in range(3)]
    routes = []
    for agent_id in range(8):
        base = agent_id * 3
        poses = build_view_poses(
            route_cells=[base, base + 1, base + 2],
            public_cell_xyz=cell_xyz,
            start_xyz=(float(base - 1), float(agent_id), 9.0),
        )
        contract = {
            "camera_viewpoint_route_schema": "md_qd_swarm_t32_camera_semantic_viewpoint_route_v3",
            "proposal_route_cells": [base, base + 1, base + 2],
            **viewpoint_route_payload(poses),
        }
        routes.append({"agent_id": agent_id, "public_route_contract": contract})
    canonical = [
        {
            "agent_id": row["agent_id"],
            "proposal_viewpoint_route_hash": row["public_route_contract"]["proposal_viewpoint_route_hash"],
            "proposal_yaw_schedule_hash": row["public_route_contract"]["proposal_yaw_schedule_hash"],
            "viewpoint_coverage_id": row["public_route_contract"]["viewpoint_coverage_id"],
        }
        for row in routes
    ]
    digest = hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    payload = {
        "schema": targets.CAMERA_VIEWPOINT_ROUTE_PLAN_SCHEMA,
        "viewpoint_routes": routes,
        "viewpoint_routes_sha256": digest,
    }
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "public_viewpoint_route_plan.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        loaded_routes, audit = targets._load_pre_registered_viewpoint_camera_routes(plan_path=path)
    assert len(loaded_routes) == 8 and all(len(route) == 3 for route in loaded_routes)
    assert audit["target_coordinates_or_outcomes_consumed"] is False
    # The unified plan must exclude a target exposed during default transit,
    # rather than checking only the route endpoint.  This is the historical
    # false-negative gap fixed by v3's camera sweep audit.
    unified_xyz = [[float(index), 0.0, 10.0] for index in range(24)]
    unified_starts = [[float(agent_id * 2 - 1), 0.0, 10.0] for agent_id in range(8)]
    camera = PublicCameraViewpointCoverageContract(
        intrinsics=CameraIntrinsics(width=128, height=96, fx=80.0, fy=80.0, cx=64.0, cy=48.0),
        maximum_depth_m=8.0,
        calibration_sha256="d" * 64,
        source="cpu_sweep_fixture",
    )
    unified = build_fleet_viewpoint_plan(
        public_cell_xyz=unified_xyz,
        agent_start_xyz=unified_starts,
        fixed_default_route_cells_by_agent=[[agent_id * 2, agent_id * 2 + 1] for agent_id in range(8)],
        off_default_survey_route_cells_by_agent=[[agent_id * 2 + 8, agent_id * 2 + 9] for agent_id in range(8)],
        dwell_camera_frames=3,
        scene_contract={"path": "scene.json", "sha256": "e" * 64, "size_bytes": 1},
        runner={"path": "runner.py", "sha256": "f" * 64, "size_bytes": 1},
        coverage_contract={**camera.to_dict(), "contract_hash": camera.contract_hash},
        generation={"target_coordinates_or_outcomes_consumed": False},
    )
    with tempfile.TemporaryDirectory() as temp_dir:
        unified_path = Path(temp_dir) / "unified_fleet_plan.json"
        unified_path.write_text(json.dumps(unified), encoding="utf-8")
        _, default_sweeps, _, intrinsics, depth, unified_audit = (
            targets._load_unified_camera_viewpoint_route_plan(plan_path=unified_path)
        )
    assert len(default_sweeps) == 8 and len(default_sweeps[0]) > 2
    # It lies ahead of agent 0 at its bound start-to-first-pose sweep, but is
    # behind both endpoint cameras; an endpoint-only audit would miss it.
    transit_target = (-0.5, 0.0, 10.0)
    assert targets._actual_camera_trace_frustum_exposure_count(
        transit_target,
        camera_routes=default_sweeps,
        intrinsics_by_agent=intrinsics,
        maximum_depth_m=depth,
        boxes=[],
        line_of_sight_clearance_m=0.2,
    ) > 0
    assert unified_audit["camera_viewpoint_default_sweep_pose_count_by_agent"][0] > 2
    print(json.dumps({"result": "pass", "viewpoint_routes_sha256": digest, "default_sweep_exposure_rejected": True}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
