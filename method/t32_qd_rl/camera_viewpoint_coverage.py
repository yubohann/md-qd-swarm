"""Target-free camera-viewpoint coverage used by C3 v3 route scoring.

The evaluator remains the only component that sees hidden rescue-target
coordinates.  This module deliberately evaluates only public map cells from a
source-bound TiledCamera calibration contract.  It is shared by candidate
ranking and by sampler preflight, so the planner cannot optimize the retired
360-degree range-ball proxy while execution relies on a forward camera.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Callable, Iterable, Mapping, Sequence

from .camera_viewpoint_route import ViewPose
from .camera_semantic_discovery import CameraIntrinsics


SCHEMA = "md_qd_swarm_t32_camera_viewpoint_coverage_contract_v1"
UTILITY_MODE = "public_camera_intrinsic_frustum_yaw_los_v1"


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), sort_keys=True)


def hash_payload(value: Any, *, length: int = 16) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()[: int(length)]


def _xyz(value: Iterable[float], *, name: str) -> tuple[float, float, float]:
    row = tuple(float(item) for item in value)
    if len(row) != 3 or not all(math.isfinite(item) for item in row):
        raise ValueError(f"{name} must contain three finite coordinates")
    return row  # type: ignore[return-value]


@dataclass(frozen=True)
class PublicCameraViewpointCoverageContract:
    """A public camera model copied from a passed, actual TiledCamera calibration."""

    intrinsics: CameraIntrinsics
    maximum_depth_m: float
    calibration_sha256: str
    source: str
    camera_mount_offset_body_m: tuple[float, float, float] = (0.12, 0.0, 0.04)
    camera_optical_yaw_offset_deg: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.maximum_depth_m)) or float(self.maximum_depth_m) <= 0.0:
            raise ValueError("maximum_depth_m must be positive and finite")
        if not str(self.calibration_sha256):
            raise ValueError("calibration_sha256 is required")
        if not str(self.source):
            raise ValueError("source is required")
        offset = _xyz(self.camera_mount_offset_body_m, name="camera_mount_offset_body_m")
        if not all(math.isfinite(float(value)) for value in offset):
            raise ValueError("camera_mount_offset_body_m must be finite")
        if not math.isfinite(float(self.camera_optical_yaw_offset_deg)):
            raise ValueError("camera_optical_yaw_offset_deg must be finite")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "utility_mode": UTILITY_MODE,
            "intrinsics": self.intrinsics.to_dict(),
            "maximum_depth_m": float(self.maximum_depth_m),
            "calibration_sha256": str(self.calibration_sha256),
            "source": str(self.source),
            "camera_mount_offset_body_m": [
                round(float(value), 6) for value in self.camera_mount_offset_body_m
            ],
            "camera_optical_yaw_offset_deg": round(float(self.camera_optical_yaw_offset_deg), 6),
        }

    @property
    def contract_hash(self) -> str:
        return hash_payload(self.to_dict())

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "PublicCameraViewpointCoverageContract":
        if str(raw.get("schema") or "") != SCHEMA:
            raise ValueError("wrong camera-viewpoint coverage schema")
        if str(raw.get("utility_mode") or "") != UTILITY_MODE:
            raise ValueError("wrong camera-viewpoint coverage utility mode")
        intrinsics_raw = raw.get("intrinsics")
        if not isinstance(intrinsics_raw, Mapping):
            raise ValueError("camera-viewpoint coverage contract has no intrinsics")
        intrinsics = CameraIntrinsics(
            width=int(intrinsics_raw["width"]),
            height=int(intrinsics_raw["height"]),
            fx=float(intrinsics_raw["fx"]),
            fy=float(intrinsics_raw["fy"]),
            cx=float(intrinsics_raw["cx"]),
            cy=float(intrinsics_raw["cy"]),
        )
        contract = cls(
            intrinsics=intrinsics,
            maximum_depth_m=float(raw["maximum_depth_m"]),
            calibration_sha256=str(raw.get("calibration_sha256") or ""),
            source=str(raw.get("source") or ""),
            camera_mount_offset_body_m=tuple(
                float(value)
                for value in list(raw.get("camera_mount_offset_body_m") or (0.12, 0.0, 0.04))[:3]
            ),
            camera_optical_yaw_offset_deg=float(raw.get("camera_optical_yaw_offset_deg", 0.0)),
        )
        if str(raw.get("contract_hash") or contract.contract_hash) != contract.contract_hash:
            raise ValueError("camera-viewpoint coverage contract hash mismatch")
        return contract


def coverage_for_view_pose(
    pose: ViewPose,
    *,
    public_cell_xyz: Sequence[Sequence[float]],
    contract: PublicCameraViewpointCoverageContract,
    line_of_sight_clear: Callable[[tuple[float, float, float], tuple[float, float, float]], bool],
) -> tuple[int, ...]:
    """Return public query-cell positions in the real calibrated camera frustum.

    The yaw comes from the CandidateSet-bound ViewPose, while image boundaries
    come from the actual calibration.  The callback receives only public
    points, so it may use public collision geometry without reading targets.
    """

    origin = _xyz(pose.camera_xyz_m, name="view pose camera xyz")
    yaw = math.radians(float(getattr(pose, "camera_yaw_deg", pose.yaw_deg)))
    forward_xy = (math.cos(yaw), math.sin(yaw))
    right_xy = (-math.sin(yaw), math.cos(yaw))
    intrinsics = contract.intrinsics
    visible: list[int] = []
    for index, raw_query in enumerate(public_cell_xyz):
        query = _xyz(raw_query, name=f"public_cell_xyz[{index}]")
        dx, dy, dz = query[0] - origin[0], query[1] - origin[1], query[2] - origin[2]
        forward = forward_xy[0] * dx + forward_xy[1] * dy
        if forward <= 1.0e-6 or forward > float(contract.maximum_depth_m):
            continue
        right = right_xy[0] * dx + right_xy[1] * dy
        u = float(intrinsics.cx + intrinsics.fx * (right / forward))
        v = float(intrinsics.cy - intrinsics.fy * (dz / forward))
        if not (0.0 <= u < float(intrinsics.width) and 0.0 <= v < float(intrinsics.height)):
            continue
        if not bool(line_of_sight_clear(origin, query)):
            continue
        visible.append(int(index))
    return tuple(visible)
