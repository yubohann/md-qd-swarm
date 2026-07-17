"""CPU smoke for target-free, yaw-aware public camera viewpoint coverage."""

from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl.camera_semantic_discovery import CameraIntrinsics  # noqa: E402
from method.t32_qd_rl.camera_viewpoint_coverage import (  # noqa: E402
    PublicCameraViewpointCoverageContract,
    coverage_for_view_pose,
)
from method.t32_qd_rl.camera_viewpoint_route import build_view_poses  # noqa: E402
from method.t32_qd_rl.public_route_regret import build_public_route_contract  # noqa: E402


def main() -> int:
    xyz = [
        (0.0, 0.0, 9.0),
        (4.0, 0.0, 9.0),
        (0.0, 4.0, 9.0),
        (-4.0, 0.0, 9.0),
        (4.0, 5.0, 9.0),
    ]
    camera = PublicCameraViewpointCoverageContract(
        intrinsics=CameraIntrinsics(width=100, height=80, fx=50.0, fy=50.0, cx=50.0, cy=40.0),
        maximum_depth_m=8.0,
        calibration_sha256="cpu_smoke_actual_tiled_camera_calibration",
        source="cpu_smoke",
    )
    forward_pose = build_view_poses(
        route_cells=[0, 1], public_cell_xyz=xyz, start_xyz=(-4.0, 0.0, 9.0)
    )[0]
    north_pose = build_view_poses(
        route_cells=[0, 2], public_cell_xyz=xyz, start_xyz=(0.0, -4.0, 9.0)
    )[0]
    forward = coverage_for_view_pose(
        forward_pose,
        public_cell_xyz=xyz,
        contract=camera,
        line_of_sight_clear=lambda _origin, _query: True,
    )
    north = coverage_for_view_pose(
        north_pose,
        public_cell_xyz=xyz,
        contract=camera,
        line_of_sight_clear=lambda _origin, _query: True,
    )
    blocked = coverage_for_view_pose(
        forward_pose,
        public_cell_xyz=xyz,
        contract=camera,
        line_of_sight_clear=lambda _origin, query: query != xyz[1],
    )
    assert 1 in forward and 3 not in forward and 2 not in forward, forward
    assert 2 in north and 3 not in north, north
    assert 1 not in blocked, blocked

    route_contract = build_public_route_contract(
        agent_id=0,
        candidate_route_cells=[2],
        candidate_route_report={"route_found": True, "route_length_m": 4.0, "route_cost_m": 4.0},
        current_route_chains=[[1]],
        starts=[[0.0, 0.0, 9.0]],
        public_cell_xyz=xyz,
        public_route_graph={1: [(0, 4.0, 4.0)], 2: [(0, 4.0, 4.0)]},
        observed_cell_positions=set(),
        sensor_radius_m=99.0,
        max_distance_per_policy_update_m=2.0,
        decision_update_index=0,
        public_viewpoint_visibility_query=lambda pose: coverage_for_view_pose(
            pose,
            public_cell_xyz=xyz,
            contract=camera,
            line_of_sight_clear=lambda _origin, _query: True,
        ),
        camera_frames_per_policy_update=3,
        camera_yaw_rate_deg_per_policy_update=90.0,
    )
    assert route_contract["public_visibility_utility_mode"] == "public_camera_intrinsic_frustum_yaw_los_v1"
    assert route_contract["public_visibility_relation_hash"]
    assert route_contract["camera_viewpoint_dwell_updates"] == 1
    print(
        json.dumps(
            {
                "result": "pass",
                "forward": list(forward),
                "north": list(north),
                "utility_mode": route_contract["public_visibility_utility_mode"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
