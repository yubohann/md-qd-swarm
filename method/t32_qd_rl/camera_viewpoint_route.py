"""Public camera-viewpoint routes shared by C3 planning and execution.

This module deliberately contains no target, image, semantic class, evaluator,
or return input.  It turns an ordered public-cell route into an ordered set of
body/camera headings which can be hash-bound into a CandidateSet and realized
by the physical controller.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any, Iterable, Mapping, Sequence


SCHEMA = "md_qd_swarm_t32_camera_semantic_viewpoint_route_v3"
SEMANTIC_MODE = "public_route_arrival_heading_with_camera_dwell_v1"
DEFAULT_DWELL_CAMERA_FRAMES = 3
SEMANTIC_CAMERA_MOUNT_OFFSET_M = (0.12, 0.0, 0.04)


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), sort_keys=True)


def _hash(value: Any, *, length: int = 16) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()[: int(length)]


def viewpoint_coverage_key(pose: ViewPose, *, include_camera_yaw: bool = True) -> str:
    """Stable target-free key for one calibrated camera view pose."""

    payload = {
            "schema": SCHEMA,
            "public_cell": int(pose.public_cell),
            "xyz_m": [round(float(value), 6) for value in pose.xyz_m],
            "camera_xyz_m": [round(float(value), 6) for value in pose.camera_xyz_m],
            "yaw_deg": round(_wrap_degrees(pose.yaw_deg), 6),
    }
    if include_camera_yaw:
        payload["camera_yaw_deg"] = round(_wrap_degrees(pose.camera_yaw_deg), 6)
    return _hash(payload)


def _xyz(value: Sequence[float], *, name: str) -> tuple[float, float, float]:
    if len(value) < 3:
        raise ValueError(f"{name} must contain three coordinates")
    result = tuple(float(item) for item in value[:3])
    if not all(math.isfinite(item) for item in result):
        raise ValueError(f"{name} contains a non-finite coordinate")
    return result


def _wrap_degrees(value: float) -> float:
    return ((float(value) + 180.0) % 360.0) - 180.0


def heading_deg(*, origin_xyz: Sequence[float], destination_xyz: Sequence[float], fallback_deg: float = 0.0) -> float:
    """World +X-forward heading from a public route segment, in degrees."""

    origin = _xyz(origin_xyz, name="origin_xyz")
    destination = _xyz(destination_xyz, name="destination_xyz")
    dx, dy = destination[0] - origin[0], destination[1] - origin[1]
    if math.hypot(dx, dy) <= 1.0e-6:
        return _wrap_degrees(fallback_deg)
    return _wrap_degrees(math.degrees(math.atan2(dy, dx)))


def camera_xyz_from_body_view_pose(
    *,
    body_xyz_m: Sequence[float],
    yaw_deg: float,
    camera_mount_offset_body_m: Sequence[float] = SEMANTIC_CAMERA_MOUNT_OFFSET_M,
) -> tuple[float, float, float]:
    """Actual forward TiledCamera position for a bound public body pose."""

    body = _xyz(body_xyz_m, name="body_xyz_m")
    yaw = math.radians(_wrap_degrees(yaw_deg))
    offset_x, offset_y, offset_z = _xyz(
        camera_mount_offset_body_m, name="camera_mount_offset_body_m"
    )
    return (
        body[0] + math.cos(yaw) * offset_x - math.sin(yaw) * offset_y,
        body[1] + math.sin(yaw) * offset_x + math.cos(yaw) * offset_y,
        body[2] + offset_z,
    )


@dataclass(frozen=True)
class ViewPose:
    """A target-free camera observation pose attached to one public route cell."""

    route_index: int
    public_cell: int
    xyz_m: tuple[float, float, float]
    camera_xyz_m: tuple[float, float, float]
    yaw_deg: float
    dwell_camera_frames: int
    transition_heading_deg: float
    camera_yaw_deg: float
    heading_source: str = "public_route_arrival_segment_v1"

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["xyz_m"] = [round(float(value), 6) for value in self.xyz_m]
        result["camera_xyz_m"] = [round(float(value), 6) for value in self.camera_xyz_m]
        result["yaw_deg"] = round(_wrap_degrees(self.yaw_deg), 6)
        result["camera_yaw_deg"] = round(_wrap_degrees(self.camera_yaw_deg), 6)
        result["transition_heading_deg"] = round(_wrap_degrees(self.transition_heading_deg), 6)
        return result


def build_view_poses(
    *,
    route_cells: Iterable[int],
    public_cell_xyz: Sequence[Sequence[float]],
    start_xyz: Sequence[float] | None,
    dwell_camera_frames: int = DEFAULT_DWELL_CAMERA_FRAMES,
    initial_yaw_deg: float = 0.0,
    camera_mount_offset_body_m: Sequence[float] = SEMANTIC_CAMERA_MOUNT_OFFSET_M,
    camera_optical_yaw_offset_deg: float = 0.0,
) -> list[ViewPose]:
    """Derive public arrival headings for a frozen ordered route.

    The first heading is from the public start pose to the first route cell;
    later headings are from the preceding route cell.  This is deterministic,
    requires no target data, and makes a repeated cell retain the prior heading.
    """

    dwell = int(dwell_camera_frames)
    if dwell < 1:
        raise ValueError("dwell_camera_frames must be at least one")
    cells = [int(value) for value in route_cells]
    if any(value < 0 or value >= len(public_cell_xyz) for value in cells):
        raise ValueError("route contains an invalid public cell")
    previous = _xyz(start_xyz, name="start_xyz") if start_xyz is not None else None
    yaw = _wrap_degrees(initial_yaw_deg)
    poses: list[ViewPose] = []
    for index, cell in enumerate(cells):
        point = _xyz(public_cell_xyz[cell], name=f"public_cell_xyz[{cell}]")
        arrival_heading = yaw
        if previous is not None:
            arrival_heading = heading_deg(origin_xyz=previous, destination_xyz=point, fallback_deg=yaw)
        transition_heading = arrival_heading
        if index + 1 < len(cells):
            next_point = _xyz(public_cell_xyz[cells[index + 1]], name=f"public_cell_xyz[{cells[index + 1]}]")
            transition_heading = heading_deg(
                origin_xyz=point,
                destination_xyz=next_point,
                fallback_deg=arrival_heading,
            )
        poses.append(
            ViewPose(
                route_index=int(index),
                public_cell=int(cell),
                xyz_m=point,
                camera_xyz_m=camera_xyz_from_body_view_pose(
                    body_xyz_m=point,
                    yaw_deg=arrival_heading,
                    camera_mount_offset_body_m=camera_mount_offset_body_m,
                ),
                yaw_deg=arrival_heading,
                dwell_camera_frames=dwell,
                transition_heading_deg=transition_heading,
                camera_yaw_deg=_wrap_degrees(
                    arrival_heading + float(camera_optical_yaw_offset_deg)
                ),
            )
        )
        yaw = arrival_heading
        previous = point
    return poses


def viewpoint_route_payload(
    poses: Sequence[ViewPose], *, include_camera_optical_yaw: bool = True
) -> dict[str, Any]:
    rows = [pose.to_dict() for pose in poses]
    if not include_camera_optical_yaw:
        for row in rows:
            row.pop("camera_yaw_deg", None)
    heading_payload = [
        {
            "route_index": row["route_index"],
            "public_cell": row["public_cell"],
            "yaw_deg": row["yaw_deg"],
            "dwell_camera_frames": row["dwell_camera_frames"],
            "transition_heading_deg": row["transition_heading_deg"],
        }
        for row in rows
    ]
    if include_camera_optical_yaw:
        for row, heading in zip(rows, heading_payload):
            heading["camera_yaw_deg"] = row["camera_yaw_deg"]
    payload = {
        "route_semantic_mode": SEMANTIC_MODE,
        "proposal_view_poses": rows,
        "proposal_viewpoint_coverage_keys": [
            viewpoint_coverage_key(pose, include_camera_yaw=include_camera_optical_yaw)
            for pose in poses
        ],
        "proposal_route_headings_deg": [row["yaw_deg"] for row in rows],
        "proposal_route_heading_hash": _hash(heading_payload),
        "proposal_yaw_schedule_hash": _hash(
            {"schema": SCHEMA, "semantic_mode": SEMANTIC_MODE, "schedule": heading_payload}
        ),
        "proposal_viewpoint_route_hash": _hash(
            {"schema": SCHEMA, "semantic_mode": SEMANTIC_MODE, "poses": rows}
        ),
        "proposal_viewpoint_dwell_camera_frames": int(
            min((pose.dwell_camera_frames for pose in poses), default=0)
        ),
        "viewpoint_coverage_id": _hash(
            {"schema": SCHEMA, "semantic_mode": SEMANTIC_MODE, "poses": heading_payload}
        ),
    }
    if include_camera_optical_yaw:
        payload["proposal_camera_optical_yaws_deg"] = [row["camera_yaw_deg"] for row in rows]
    return payload


def active_view_pose_for_route_suffix(
    contract: Mapping[str, Any],
    *,
    active_route_cells: Sequence[int],
) -> dict[str, Any]:
    """Return the exact bound pose for an active route suffix.

    The physical scheduler consumes a route one cell at a time.  Matching the
    full active suffix, rather than merely the current endpoint, prevents a
    repeated public cell or a replanned route from borrowing a yaw belonging
    to another occurrence in the CandidateSet-bound route.
    """

    validated = validate_viewpoint_route_contract(contract, required=True)
    if not bool(validated.get("valid", False)):
        return {"valid": False, "reason": str(validated.get("reason", "invalid_viewpoint_contract"))}
    route = [int(value) for value in list(contract.get("proposal_route_cells") or [])]
    active = [int(value) for value in list(active_route_cells or [])]
    if not active:
        return {"valid": False, "reason": "empty_active_route_suffix"}
    poses = list(contract.get("proposal_view_poses") or [])
    for index in range(len(route)):
        if route[index:] == active:
            pose = dict(poses[index])
            return {
                "valid": True,
                "reason": "bound_view_pose_matches_active_route_suffix",
                "route_index": int(index),
                "yaw_deg": float(pose["yaw_deg"]),
                "camera_yaw_deg": float(pose.get("camera_yaw_deg", pose["yaw_deg"])),
                "dwell_camera_frames": int(pose["dwell_camera_frames"]),
                "view_pose": pose,
                "proposal_viewpoint_route_hash": str(
                    contract.get("proposal_viewpoint_route_hash") or ""
                ),
                "proposal_yaw_schedule_hash": str(contract.get("proposal_yaw_schedule_hash") or ""),
            }
    return {"valid": False, "reason": "active_route_not_a_bound_viewpoint_suffix"}


def validate_viewpoint_route_contract(
    contract: Mapping[str, Any],
    *,
    expected_route_cells: Sequence[int] | None = None,
    required: bool = True,
) -> dict[str, Any]:
    """Fail closed when route cells and camera view poses diverge."""

    if not required and not contract.get("route_semantic_mode"):
        return {"valid": True, "reason": "legacy_viewpoint_contract_not_required"}
    route_cells = [int(value) for value in list(contract.get("proposal_route_cells") or [])]
    if expected_route_cells is not None:
        route_cells = [int(value) for value in expected_route_cells]
    raw_poses = list(contract.get("proposal_view_poses") or [])
    headings = list(contract.get("proposal_route_headings_deg") or [])
    if str(contract.get("route_semantic_mode") or "") != SEMANTIC_MODE:
        return {"valid": False, "reason": "missing_or_wrong_route_semantic_mode"}
    if not route_cells or len(raw_poses) != len(route_cells) or len(headings) != len(route_cells):
        return {"valid": False, "reason": "route_pose_length_mismatch"}
    try:
        poses = [
            ViewPose(
                route_index=int(row["route_index"]),
                public_cell=int(row["public_cell"]),
                xyz_m=_xyz(row["xyz_m"], name="proposal_view_pose.xyz_m"),
                camera_xyz_m=_xyz(
                    row["camera_xyz_m"], name="proposal_view_pose.camera_xyz_m"
                ),
                yaw_deg=float(row["yaw_deg"]),
                dwell_camera_frames=int(row["dwell_camera_frames"]),
                transition_heading_deg=float(row["transition_heading_deg"]),
                camera_yaw_deg=float(row.get("camera_yaw_deg", row["yaw_deg"])),
                heading_source=str(row.get("heading_source") or ""),
            )
            for row in raw_poses
        ]
    except (KeyError, TypeError, ValueError) as exc:
        return {"valid": False, "reason": f"invalid_view_pose:{exc}"}
    if any(pose.route_index != index or pose.public_cell != route_cells[index] for index, pose in enumerate(poses)):
        return {"valid": False, "reason": "view_pose_route_order_mismatch"}
    if any(pose.dwell_camera_frames < 1 for pose in poses):
        return {"valid": False, "reason": "invalid_view_pose_dwell"}
    # The next route pose is the physical controller's next yaw command.  Bind
    # it to this pose's declared transition heading so a route cannot score one
    # camera sweep but execute a different turn between viewpoints.
    for current, following in zip(poses, poses[1:]):
        transition_error = _wrap_degrees(
            float(following.yaw_deg) - float(current.transition_heading_deg)
        )
        if abs(float(transition_error)) > 1.0e-5:
            return {"valid": False, "reason": "transition_heading_next_pose_yaw_mismatch"}
    has_camera_optical_yaw = all("camera_yaw_deg" in row for row in raw_poses)
    payload = viewpoint_route_payload(poses, include_camera_optical_yaw=has_camera_optical_yaw)
    if [float(value) for value in headings] != [float(value) for value in payload["proposal_route_headings_deg"]]:
        return {"valid": False, "reason": "route_heading_values_mismatch"}
    for key in (
        "proposal_route_heading_hash",
        "proposal_yaw_schedule_hash",
        "proposal_viewpoint_route_hash",
        "viewpoint_coverage_id",
    ):
        if str(contract.get(key) or "") != str(payload[key]):
            return {"valid": False, "reason": f"{key}_mismatch"}
    if list(contract.get("proposal_viewpoint_coverage_keys") or []) != list(
        payload["proposal_viewpoint_coverage_keys"]
    ):
        return {"valid": False, "reason": "proposal_viewpoint_coverage_keys_mismatch"}
    return {
        "valid": True,
        "reason": "bound_public_camera_viewpoint_route",
        "route_semantic_mode": SEMANTIC_MODE,
        "proposal_route_heading_hash": payload["proposal_route_heading_hash"],
        "proposal_yaw_schedule_hash": payload["proposal_yaw_schedule_hash"],
        "proposal_viewpoint_route_hash": payload["proposal_viewpoint_route_hash"],
        "viewpoint_coverage_id": payload["viewpoint_coverage_id"],
        "view_pose_count": len(poses),
    }
