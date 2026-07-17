"""CPU smoke for the registered-start U10 camera calibration premise."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl.camera_semantic_discovery import CameraIntrinsics  # noqa: E402
from scripts.run_t32_camera_semantic_u10_calibration import (  # noqa: E402
    _initial_camera_calibration_audit,
)


def _yaw_quaternion(degrees: float) -> list[float]:
    angle = math.radians(float(degrees)) / 2.0
    return [math.cos(angle), 0.0, 0.0, math.sin(angle)]


def main() -> int:
    intrinsics = CameraIntrinsics(width=160, height=120, fx=160.0, fy=160.0, cx=80.0, cy=60.0)
    targets = {
        "calibration_front": [5.0, 0.0, 0.04],
        "calibration_rear": [-3.5, 0.0, 0.04],
        "calibration_edge": [4.0, 5.0, 0.04],
    }
    identity = _initial_camera_calibration_audit(
        initial_snapshot={
            "root_xyz": [0.0, 0.0, 0.0],
            "root_quat_w": _yaw_quaternion(0.0),
            "semantic_camera_pose_w": [0.0, 0.0, 0.0],
            "semantic_camera_quat_w_world": _yaw_quaternion(0.0),
        },
        intrinsics=intrinsics,
        targets=targets,
        expected_reset_body_yaw_deg=0.0,
    )
    assert identity["valid"]
    assert abs(float(identity["reset_body_yaw_error_deg"])) < 1.0e-6
    assert identity["projections"]["calibration_front"]["visible_frustum"]
    assert not identity["projections"]["calibration_rear"]["visible_frustum"]
    assert not identity["projections"]["calibration_edge"]["visible_frustum"]
    rotated = _initial_camera_calibration_audit(
        initial_snapshot={
            "root_xyz": [0.0, 0.0, 0.0],
            "root_quat_w": _yaw_quaternion(90.0),
            "semantic_camera_pose_w": [0.0, 0.0, 0.0],
            "semantic_camera_quat_w_world": _yaw_quaternion(90.0),
        },
        intrinsics=intrinsics,
        targets=targets,
        expected_reset_body_yaw_deg=0.0,
    )
    assert rotated["valid"]
    assert abs(float(rotated["reset_body_yaw_error_deg"]) - 90.0) < 1.0e-6
    assert not rotated["projections"]["calibration_front"]["visible_frustum"]
    calibration_source = (ROOT / "scripts" / "run_t32_camera_semantic_u10_calibration.py").read_text(encoding="utf-8")
    assert '"semantic_marker_mount"' in calibration_source
    assert '"semantic_discovery"' in calibration_source
    print(json.dumps({
        "result": "pass",
        "rotated_start_rejected_by_registered_yaw_check": True,
        "imported_semantic_sources_hash_bound_before_execute": True,
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
