"""CPU smoke for the v3 frozen fleet-plan execution bridge."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl.camera_semantic_discovery import CameraIntrinsics
from method.t32_qd_rl.camera_viewpoint_coverage import PublicCameraViewpointCoverageContract
from method.t32_qd_rl.camera_viewpoint_execution import (
    CameraViewpointExecutionError,
    load_fleet_viewpoint_execution_plan,
)
from method.t32_qd_rl.camera_viewpoint_plan import (
    ROLE_FIXED_DEFAULT,
    ROLE_OFF_DEFAULT_SURVEY,
    build_fleet_viewpoint_plan,
)


def _expect_fail(**kwargs: object) -> None:
    try:
        load_fleet_viewpoint_execution_plan(**kwargs)  # type: ignore[arg-type]
    except CameraViewpointExecutionError:
        return
    raise AssertionError("expected fail-closed fleet execution binding")


def main() -> int:
    xyz = [[float(index), 0.0, 10.0] for index in range(16)]
    starts = [[float(index), -1.0, 10.0] for index in range(8)]
    camera = PublicCameraViewpointCoverageContract(
        intrinsics=CameraIntrinsics(width=64, height=48, fx=40.0, fy=40.0, cx=32.0, cy=24.0),
        maximum_depth_m=6.0,
        calibration_sha256="a" * 64,
        source="cpu_fixture",
        camera_mount_offset_body_m=(0.2, -0.1, 0.05),
        camera_optical_yaw_offset_deg=7.0,
    )
    plan = build_fleet_viewpoint_plan(
        public_cell_xyz=xyz,
        agent_start_xyz=starts,
        fixed_default_route_cells_by_agent=[[index, index + 8] for index in range(8)],
        off_default_survey_route_cells_by_agent=[[index + 8, index] for index in range(8)],
        dwell_camera_frames=3,
        scene_contract={"path": "scene.json", "sha256": "b" * 64, "size_bytes": 1},
        runner={"path": "runner.py", "sha256": "c" * 64, "size_bytes": 1},
        coverage_contract={**camera.to_dict(), "contract_hash": camera.contract_hash},
        generation={"target_coordinates_or_outcomes_consumed": False},
        camera_mount_offset_body_m=camera.camera_mount_offset_body_m,
        camera_optical_yaw_offset_deg=camera.camera_optical_yaw_offset_deg,
    )
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "fleet_plan.json"
        path.write_text(json.dumps(plan, sort_keys=True), encoding="utf-8")
        bound = load_fleet_viewpoint_execution_plan(
            plan_path=path,
            role=ROLE_FIXED_DEFAULT,
            runtime_public_cell_xyz=xyz,
            runtime_agent_start_xyz=starts,
            runtime_coverage_contract=camera,
        )
        assert bound["role"] == ROLE_FIXED_DEFAULT
        assert len(bound["route_contracts_by_agent"]) == 8
        first = bound["route_contracts_by_agent"][0]
        assert first["proposal_view_poses"][0]["camera_xyz_m"] != first["proposal_view_poses"][0]["xyz_m"]
        assert first["proposal_view_poses"][0]["camera_yaw_deg"] != first["proposal_view_poses"][0]["yaw_deg"]
        _expect_fail(
            plan_path=path,
            role=ROLE_OFF_DEFAULT_SURVEY,
            runtime_public_cell_xyz=list(reversed(xyz)),
            runtime_agent_start_xyz=starts,
            runtime_coverage_contract=camera,
        )
        mismatched = copy.deepcopy(camera)
        object.__setattr__(mismatched, "camera_optical_yaw_offset_deg", 0.0)
        _expect_fail(
            plan_path=path,
            role=ROLE_OFF_DEFAULT_SURVEY,
            runtime_public_cell_xyz=xyz,
            runtime_agent_start_xyz=starts,
            runtime_coverage_contract=mismatched,
        )
    print(json.dumps({"result": "pass", "checks": ["binding", "order", "calibration", "no_targets"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
