"""Freeze public v3 camera coverage geometry from a passed IsaacLab U10 calibration."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl.camera_semantic_discovery import CameraIntrinsics  # noqa: E402
from method.t32_qd_rl.camera_viewpoint_coverage import (  # noqa: E402
    PublicCameraViewpointCoverageContract,
)


def _read(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid JSON: {path}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"JSON object required: {path}")
    return raw


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(*, calibration_result: Path) -> dict[str, Any]:
    result = _read(calibration_result)
    if result.get("status_name") != "pass_camera_semantic_u10_calibration" or not all(
        bool(value) for value in dict(result.get("checks") or {}).values()
    ):
        raise ValueError("camera viewpoint coverage requires a fully passed U10 semantic-camera calibration")
    gate_binding = dict(result.get("gate") or {})
    gate_path = Path(str(gate_binding.get("path") or "")).resolve()
    if not gate_path.is_file() or str(gate_binding.get("sha256") or "") != _sha(gate_path):
        raise ValueError("calibration gate binding is missing or drifted")
    gate = _read(gate_path)
    semantic = dict(gate.get("camera_semantic_discovery_contract") or {})
    matrices = list(semantic.get("camera_intrinsic_matrices") or [])
    shape = list(semantic.get("camera_image_shape_px") or [])
    if (
        semantic.get("schema") != "md_qd_swarm_t32_camera_semantic_discovery_v2"
        or len(shape) != 2
        or len(matrices) != 8
    ):
        raise ValueError("passed U10 calibration lacks eight actual camera intrinsic matrices")
    intrinsics = [
        CameraIntrinsics.from_matrix(width=int(shape[1]), height=int(shape[0]), matrix=matrix)
        for matrix in matrices
    ]
    first = intrinsics[0].to_dict()
    if any(item.to_dict() != first for item in intrinsics[1:]):
        raise ValueError("per-agent camera intrinsics differ; v3 requires an explicit per-agent coverage model")
    mount = dict(result.get("camera_mount_calibration") or {})
    mount_offset = list(mount.get("camera_mount_offset_body_m") or [])
    if (
        mount.get("valid") is not True
        or len(mount_offset) != 3
        or not all(isinstance(value, (int, float)) for value in mount_offset)
        or not isinstance(mount.get("camera_optical_yaw_offset_deg"), (int, float))
    ):
        raise ValueError("passed U10 calibration lacks stable actual camera extrinsics")
    calibration_sha = _sha(gate_path)
    contract = PublicCameraViewpointCoverageContract(
        intrinsics=intrinsics[0],
        maximum_depth_m=float(semantic["maximum_depth_m"]),
        calibration_sha256=calibration_sha,
        source=str(gate_path),
        camera_mount_offset_body_m=tuple(float(value) for value in mount_offset),
        camera_optical_yaw_offset_deg=float(mount["camera_optical_yaw_offset_deg"]),
    )
    return {
        **contract.to_dict(),
        "contract_hash": contract.contract_hash,
        "calibration_result": {
            "path": str(calibration_result.resolve()),
            "sha256": _sha(calibration_result),
        },
        "calibration_gate": {"path": str(gate_path), "sha256": calibration_sha},
        "agent_count": 8,
        "target_coordinates_or_outcomes_consumed": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise SystemExit(f"refusing to overwrite existing coverage contract: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = build(calibration_result=args.calibration_result.resolve())
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"result": "pass", "output": str(output), "contract_hash": payload["contract_hash"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
