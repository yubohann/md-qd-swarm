"""CPU smoke for the public-only fixed-default/survey fleet ViewPose plan."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl.camera_semantic_discovery import CameraIntrinsics  # noqa: E402
from method.t32_qd_rl.camera_viewpoint_coverage import (  # noqa: E402
    PublicCameraViewpointCoverageContract,
)
from method.t32_qd_rl.camera_viewpoint_plan import (  # noqa: E402
    CameraViewpointPlanError,
    ROLE_FIXED_DEFAULT,
    ROLE_OFF_DEFAULT_SURVEY,
    build_fleet_viewpoint_plan,
    validate_fleet_viewpoint_plan,
)
import t32_city_lite_legal_free_space_targets as targets  # noqa: E402


def _binding(name: str) -> dict[str, object]:
    return {"path": name, "sha256": "a" * 64, "size_bytes": 1}


def main() -> int:
    cells = [(float(index), float(index % 2) * 4.0, 9.0 + float(index % 3)) for index in range(24)]
    starts = [(float(index * 2), -3.0, 9.0) for index in range(8)]
    coverage = PublicCameraViewpointCoverageContract(
        intrinsics=CameraIntrinsics(width=160, height=120, fx=100.0, fy=100.0, cx=80.0, cy=60.0),
        maximum_depth_m=8.0,
        calibration_sha256="b" * 64,
        source="cpu_smoke_passed_u10_calibration",
    )
    payload = build_fleet_viewpoint_plan(
        public_cell_xyz=cells,
        agent_start_xyz=starts,
        fixed_default_route_cells_by_agent=[[agent_id] for agent_id in range(8)],
        off_default_survey_route_cells_by_agent=[[agent_id + 8, agent_id + 16] for agent_id in range(8)],
        dwell_camera_frames=3,
        scene_contract=_binding("scene_contract.json"),
        runner=_binding("runner.py"),
        coverage_contract={**coverage.to_dict(), "contract_hash": coverage.contract_hash},
        generation={"algorithm": "cpu_public_geometry_only", "target_coordinates_or_outcomes_consumed": False},
    )
    validated = validate_fleet_viewpoint_plan(payload)
    assert set(validated["roles"]) == {ROLE_FIXED_DEFAULT, ROLE_OFF_DEFAULT_SURVEY}
    assert len(validated["roles"][ROLE_FIXED_DEFAULT]) == 8
    assert len(validated["roles"][ROLE_OFF_DEFAULT_SURVEY]) == 8
    assert all(
        row["public_route_contract"]["proposal_view_poses"]
        for row in validated["roles"][ROLE_OFF_DEFAULT_SURVEY]
    )
    assert "target_xyz" not in json.dumps(payload, sort_keys=True).lower()

    mutated = copy.deepcopy(payload)
    mutated["route_roles"][ROLE_OFF_DEFAULT_SURVEY][0]["public_route_contract"]["proposal_route_cells"] = [0]
    try:
        validate_fleet_viewpoint_plan(mutated)
    except CameraViewpointPlanError:
        pass
    else:
        raise AssertionError("mutated route plan did not fail closed")
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "unified_public_viewpoint_plan.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        default_roots, default_cameras, survey_cameras, intrinsics, maximum_depth, audit = (
            targets._load_unified_camera_viewpoint_route_plan(plan_path=path)
        )
    assert len(default_roots) == len(default_cameras) == len(survey_cameras) == 8
    assert len(intrinsics) == 8 and maximum_depth == 8.0
    assert audit["target_coordinates_or_outcomes_consumed"] is False
    print(json.dumps({"result": "pass", "plan_sha256": payload["fleet_viewpoint_plan_sha256"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
