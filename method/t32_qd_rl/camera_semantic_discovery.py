"""Evaluator-side camera-semantic target discovery contract for City-Lite.

This module deliberately separates a target's evaluator-only world position
from the public observation emitted after perception.  The evaluator may use a
hidden position to place a non-colliding visual target and to associate its
camera pixels with a target id; the policy receives only a quantized camera
measurement after consecutive semantic-camera observations succeed.

IsaacLab camera poses use its ``world`` convention: forward ``+X``, up ``+Z``
and therefore image-right ``-Y``.  The projection code below consumes the
actual ``TiledCamera.data.pos_w``, ``quat_w_world`` and
``intrinsic_matrices`` values; it does not infer a fictitious yaw from a route.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Iterable


SCHEMA = "md_qd_swarm_t32_camera_semantic_discovery_v2"
VISIBILITY_MODEL = "isaaclab_tiled_camera_semantic_depth_continuity_v2"
CONFIRMATION_VIEWPOSE_SCHEMA = "md_qd_swarm_t32_public_confirmation_viewpose_v1"


class CameraSemanticError(ValueError):
    """Raised when a camera semantic-contract input is malformed."""


def semantic_metadata_diagnostics(info: Any) -> dict[str, Any]:
    """Return non-geometric diagnostics for a camera semantic-info payload.

    IsaacLab's regular ``Camera`` stores a list of per-camera dictionaries,
    while its batched ``TiledCamera`` stores a dictionary keyed by data type
    (normally ``semantic_segmentation``).  This compact summary makes a
    renderer/ABI mismatch auditable without logging labels, target positions,
    or image content.
    """

    summary: dict[str, Any] = {"metadata_type": type(info).__name__}
    if isinstance(info, dict):
        summary["top_level_keys"] = sorted(str(key) for key in info)
        semantic = info.get("semantic_segmentation")
        if isinstance(semantic, dict):
            summary["semantic_segmentation_keys"] = sorted(str(key) for key in semantic)
            for key in ("idToLabels", "id_to_labels", "idToSemanticLabels"):
                value = semantic.get(key)
                if isinstance(value, dict):
                    summary["semantic_id_mapping_key"] = key
                    summary["semantic_id_mapping_count"] = len(value)
                    # Class names diagnose renderer/schema ABI mismatches
                    # without exposing coordinates, counts, pixels or target
                    # identity associations.
                    summary["semantic_label_payloads"] = sorted(
                        json.dumps(labels, sort_keys=True)
                        for labels in value.values()
                    )
                    break
    elif isinstance(info, (list, tuple)):
        summary["sequence_length"] = len(info)
        summary["first_entry_type"] = type(info[0]).__name__ if info else None
        if info and isinstance(info[0], dict):
            summary["first_entry_keys"] = sorted(str(key) for key in info[0])
    return summary


def semantic_class_ids_from_metadata(*, info: Any, semantic_class: str) -> set[int]:
    """Extract renderer class ids from Camera or TiledCamera metadata.

    The function is deliberately fail-closed.  It accepts the documented
    IsaacLab TiledCamera form, ``info[\"semantic_segmentation\"]``, as well as
    the regular-Camera per-sensor list used by older callers.  It never infers
    a label from hidden target geometry or from a pixel's projected location.
    """

    semantic_class = str(semantic_class).strip().lower()
    if not semantic_class:
        raise CameraSemanticError("semantic class must be non-empty")
    candidates: list[dict[str, Any]] = []

    def add_candidate(value: Any) -> None:
        if not isinstance(value, dict):
            return
        candidates.append(value)
        nested = value.get("semantic_segmentation")
        if isinstance(nested, dict):
            candidates.append(nested)
        nested = value.get("semanticSegmentation")
        if isinstance(nested, dict):
            candidates.append(nested)

    if isinstance(info, dict):
        add_candidate(info)
    elif isinstance(info, (list, tuple)):
        for entry in info:
            add_candidate(entry)

    ids: set[int] = set()
    for candidate in candidates:
        for mapping_key in ("idToLabels", "id_to_labels", "idToSemanticLabels"):
            mapping = candidate.get(mapping_key)
            if not isinstance(mapping, dict):
                continue
            for raw_id, labels in mapping.items():
                if semantic_class not in json.dumps(labels, sort_keys=True).lower():
                    continue
                try:
                    ids.add(int(raw_id))
                except (TypeError, ValueError):
                    continue
    if not ids:
        raise CameraSemanticError(
            f"semantic renderer did not expose an id mapping for class {semantic_class!r}; "
            f"diagnostics={json.dumps(semantic_metadata_diagnostics(info), sort_keys=True)}"
        )
    return ids


def _finite(value: float, *, name: str) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise CameraSemanticError(f"{name} must be finite")
    return value


def _triple(value: Iterable[float], *, name: str) -> tuple[float, float, float]:
    row = tuple(_finite(item, name=name) for item in value)
    if len(row) != 3:
        raise CameraSemanticError(f"{name} must contain exactly three values")
    return row  # type: ignore[return-value]


def _quat(value: Iterable[float], *, name: str) -> tuple[float, float, float, float]:
    row = tuple(_finite(item, name=name) for item in value)
    if len(row) != 4:
        raise CameraSemanticError(f"{name} must contain exactly four values in wxyz order")
    norm = math.sqrt(sum(item * item for item in row))
    if norm <= 1.0e-8:
        raise CameraSemanticError(f"{name} must be non-zero")
    return tuple(item / norm for item in row)  # type: ignore[return-value]


@dataclass(frozen=True)
class CameraIntrinsics:
    """Actual camera calibration extracted from an IsaacLab TiledCamera."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def __post_init__(self) -> None:
        if int(self.width) <= 0 or int(self.height) <= 0:
            raise CameraSemanticError("camera width and height must be positive")
        if _finite(self.fx, name="fx") <= 0.0 or _finite(self.fy, name="fy") <= 0.0:
            raise CameraSemanticError("camera focal lengths must be positive")
        _finite(self.cx, name="cx")
        _finite(self.cy, name="cy")

    @classmethod
    def from_matrix(cls, *, width: int, height: int, matrix: Iterable[Iterable[float]]) -> "CameraIntrinsics":
        rows = [list(row) for row in matrix]
        if len(rows) != 3 or any(len(row) != 3 for row in rows):
            raise CameraSemanticError("camera intrinsic matrix must be 3x3")
        return cls(
            width=int(width),
            height=int(height),
            fx=float(rows[0][0]),
            fy=float(rows[1][1]),
            cx=float(rows[0][2]),
            cy=float(rows[1][2]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": int(self.width), "height": int(self.height),
            "fx": float(self.fx), "fy": float(self.fy), "cx": float(self.cx), "cy": float(self.cy),
        }


@dataclass(frozen=True)
class CameraPose:
    """A real IsaacLab camera pose in its documented ``world`` convention."""

    xyz_w: tuple[float, float, float]
    quat_w_world: tuple[float, float, float, float]

    @classmethod
    def from_values(cls, *, xyz_w: Iterable[float], quat_w_world: Iterable[float]) -> "CameraPose":
        return cls(xyz_w=_triple(xyz_w, name="camera xyz"), quat_w_world=_quat(quat_w_world, name="camera quaternion"))


def camera_forward_yaw_deg(camera: CameraPose) -> float:
    """Return the actual TiledCamera optical-axis yaw in world coordinates.

    IsaacLab's world camera convention is +X forward.  This helper consumes
    the renderer-reported quaternion instead of assuming body yaw equals
    camera yaw, which matters whenever the camera mount is changed.
    """

    forward_w = _rotate_camera_to_world((1.0, 0.0, 0.0), camera.quat_w_world)
    if math.hypot(float(forward_w[0]), float(forward_w[1])) <= 1.0e-8:
        raise CameraSemanticError("camera optical axis has no horizontal yaw component")
    return ((math.degrees(math.atan2(float(forward_w[1]), float(forward_w[0]))) + 180.0) % 360.0) - 180.0


@dataclass(frozen=True)
class Projection:
    """A hidden target projected into a real camera frame, evaluator-only."""

    visible_frustum: bool
    reason: str
    depth_m: float | None
    range_m: float | None
    pixel_u: float | None
    pixel_v: float | None
    bearing_deg: float | None
    elevation_deg: float | None

    def to_audit(self) -> dict[str, Any]:
        return {
            "visible_frustum": bool(self.visible_frustum),
            "reason": str(self.reason),
            "depth_m": None if self.depth_m is None else float(self.depth_m),
            "range_m": None if self.range_m is None else float(self.range_m),
            "pixel_u": None if self.pixel_u is None else float(self.pixel_u),
            "pixel_v": None if self.pixel_v is None else float(self.pixel_v),
            "bearing_deg": None if self.bearing_deg is None else float(self.bearing_deg),
            "elevation_deg": None if self.elevation_deg is None else float(self.elevation_deg),
        }


def _rotate_world_to_camera(vector_w: tuple[float, float, float], quat_w_world: tuple[float, float, float, float]) -> tuple[float, float, float]:
    """Rotate world vector into IsaacLab's documented world-camera axes.

    ``quat_w_world`` maps a camera-world vector to world.  Its conjugate maps
    world into the camera's ``+X forward, +Z up, -Y image-right`` frame.
    """

    w, x, y, z = quat_w_world
    # q* (0,v) q_conjugate: camera -> world.  Use q_conjugate on the left to
    # obtain world -> camera without bringing torch/Isaac dependencies into
    # this deterministic unit-testable evaluator component.
    qw, qx, qy, qz = w, -x, -y, -z
    vx, vy, vz = vector_w
    rw = -qx * vx - qy * vy - qz * vz
    rx = qw * vx + qy * vz - qz * vy
    ry = qw * vy + qz * vx - qx * vz
    rz = qw * vz + qx * vy - qy * vx
    # multiply by original q
    return (
        rw * x + rx * w + ry * z - rz * y,
        rw * y - rx * z + ry * w + rz * x,
        rw * z + rx * y - ry * x + rz * w,
    )


def _rotate_camera_to_world(vector_c: tuple[float, float, float], quat_w_world: tuple[float, float, float, float]) -> tuple[float, float, float]:
    """Rotate a world-camera vector into the world frame."""

    w, x, y, z = quat_w_world
    vx, vy, vz = vector_c
    rw = -x * vx - y * vy - z * vz
    rx = w * vx + y * vz - z * vy
    ry = w * vy + z * vx - x * vz
    rz = w * vz + x * vy - y * vx
    return (
        rw * (-x) + rx * w + ry * (-z) - rz * (-y),
        rw * (-y) - rx * (-z) + ry * w + rz * (-x),
        rw * (-z) + rx * (-y) - ry * (-x) + rz * w,
    )


def project_hidden_target(
    *,
    camera: CameraPose,
    intrinsics: CameraIntrinsics,
    target_xyz_w: Iterable[float],
    max_depth_m: float,
) -> Projection:
    """Project an evaluator-only target into the actual camera image plane.

    The function returns no target coordinate.  It is intentionally a
    visibility prerequisite only; rendered semantic pixels and depth still
    have to agree before a perception frame can count.
    """

    target = _triple(target_xyz_w, name="target xyz")
    max_depth_m = _finite(max_depth_m, name="max camera depth")
    if max_depth_m <= 0.0:
        raise CameraSemanticError("max camera depth must be positive")
    vector_w = tuple(target[index] - camera.xyz_w[index] for index in range(3))
    range_m = math.sqrt(sum(value * value for value in vector_w))
    forward, camera_y, up = _rotate_world_to_camera(vector_w, camera.quat_w_world)
    # IsaacLab world camera: +X forward, +Z up.  The image-right component is
    # -Y by the right-hand convention, not a synthetic yaw convention.
    right = -camera_y
    if forward <= 1.0e-6:
        return Projection(False, "behind_camera", None, float(range_m), None, None, None, None)
    if forward > max_depth_m:
        return Projection(False, "beyond_camera_depth", float(forward), float(range_m), None, None, None, None)
    u = float(intrinsics.cx + intrinsics.fx * (right / forward))
    v = float(intrinsics.cy - intrinsics.fy * (up / forward))
    bearing = math.degrees(math.atan2(right, forward))
    elevation = math.degrees(math.atan2(up, math.hypot(forward, right)))
    if not (0.0 <= u < float(intrinsics.width) and 0.0 <= v < float(intrinsics.height)):
        return Projection(False, "outside_image", float(forward), float(range_m), u, v, bearing, elevation)
    return Projection(True, "projected", float(forward), float(range_m), u, v, bearing, elevation)


@dataclass(frozen=True)
class SemanticFrameEvidence:
    """Per-camera-frame evidence, without a hidden target position."""

    semantic_pixel_count: int
    depth_m: float | None
    expected_depth_m: float | None
    depth_tolerance_m: float
    line_of_sight_clear: bool

    def visible(self, *, minimum_semantic_pixels: int) -> tuple[bool, str]:
        if int(self.semantic_pixel_count) < int(minimum_semantic_pixels):
            return False, "insufficient_semantic_pixels"
        if not bool(self.line_of_sight_clear):
            return False, "line_of_sight_blocked"
        if self.depth_m is None or self.expected_depth_m is None:
            return False, "missing_depth"
        if not math.isfinite(float(self.depth_m)) or not math.isfinite(float(self.expected_depth_m)):
            return False, "nonfinite_depth"
        if abs(float(self.depth_m) - float(self.expected_depth_m)) > float(self.depth_tolerance_m):
            return False, "depth_mismatch"
        return True, "semantic_frame_visible"


class ConsecutiveObservationLedger:
    """Require same-agent consecutive semantic frames before discovery."""

    def __init__(self, *, required_frames: int) -> None:
        self.required_frames = int(required_frames)
        if self.required_frames <= 0:
            raise CameraSemanticError("required continuous semantic frames must be positive")
        self._counts: dict[tuple[int, int], int] = {}
        # This is deliberately a camera-frame index, not a policy-update
        # index.  A policy update spans many simulation/render frames; using
        # it here would let three observations separated by hundreds of
        # camera images masquerade as a continuous visual detection.
        self._last_camera_frame: dict[tuple[int, int], int] = {}
        self._discovered: set[int] = set()

    def observe(
        self,
        *,
        agent_id: int,
        target_index: int,
        policy_update_index: int,
        frame_visible: bool,
        camera_frame_index: int | None = None,
    ) -> dict[str, Any]:
        agent_id, target_index, policy_update_index = int(agent_id), int(target_index), int(policy_update_index)
        if agent_id < 0 or target_index < 0 or policy_update_index < 0:
            raise CameraSemanticError("agent, target and policy update indices must be non-negative")
        if camera_frame_index is None:
            # Retains a compact deterministic API for the CPU fixture while
            # making all live callers supply their physical render-frame id.
            camera_frame_index = policy_update_index
        camera_frame_index = int(camera_frame_index)
        if camera_frame_index < 0:
            raise CameraSemanticError("camera frame index must be non-negative")
        key = (agent_id, target_index)
        previous = self._last_camera_frame.get(key)
        if not frame_visible:
            self._counts[key] = 0
        elif previous is not None and camera_frame_index != previous + 1:
            self._counts[key] = 1
        else:
            self._counts[key] = self._counts.get(key, 0) + 1
        self._last_camera_frame[key] = camera_frame_index
        newly_discovered = frame_visible and target_index not in self._discovered and self._counts[key] >= self.required_frames
        if newly_discovered:
            self._discovered.add(target_index)
        return {
            "schema": SCHEMA,
            "agent_id": agent_id,
            "target_index": target_index,
            "policy_update_index": policy_update_index,
            "camera_frame_index": camera_frame_index,
            "frame_visible": bool(frame_visible),
            "consecutive_frames": int(self._counts[key]),
            "required_consecutive_frames": int(self.required_frames),
            "newly_discovered": bool(newly_discovered),
            "target_already_discovered": target_index in self._discovered and not newly_discovered,
        }


def quantized_public_measurement(*, projection: Projection, range_bin_m: float, angle_bin_deg: float) -> dict[str, Any]:
    """Emit the only target-related payload permitted after camera discovery."""

    if not projection.visible_frustum or projection.range_m is None or projection.bearing_deg is None or projection.elevation_deg is None:
        raise CameraSemanticError("cannot emit a public measurement for a non-visible camera projection")
    range_bin_m = _finite(range_bin_m, name="range bin")
    angle_bin_deg = _finite(angle_bin_deg, name="angle bin")
    if range_bin_m <= 0.0 or angle_bin_deg <= 0.0:
        raise CameraSemanticError("measurement bins must be positive")

    def quantize(value: float, step: float) -> float:
        return round(float(value) / step) * step

    payload = {
        "schema": SCHEMA,
        "measurement_type": "quantized_camera_bearing_elevation_range",
        "range_m": quantize(float(projection.range_m), range_bin_m),
        "bearing_deg": quantize(float(projection.bearing_deg), angle_bin_deg),
        "elevation_deg": quantize(float(projection.elevation_deg), angle_bin_deg),
        "hidden_geometry_present": False,
    }
    if any(token in key.lower() for key in payload for token in ("xyz", "coordinate")):
        raise CameraSemanticError("public camera measurement leaked a coordinate field name")
    return payload


def executor_waypoint_from_public_measurement(
    *,
    camera: CameraPose,
    measurement: dict[str, Any],
) -> tuple[float, float, float]:
    """Recover an internal navigation waypoint from a public camera reading.

    This is deliberately not part of the broadcast payload or result log.  It
    reconstructs an approximate world waypoint from the observer's public pose
    plus quantized range/bearing/elevation, exactly as a receiver could do.
    """

    if set(measurement) != {"schema", "measurement_type", "range_m", "bearing_deg", "elevation_deg", "hidden_geometry_present"}:
        raise CameraSemanticError("unsupported public camera measurement fields")
    if measurement.get("schema") != SCHEMA or measurement.get("measurement_type") != "quantized_camera_bearing_elevation_range":
        raise CameraSemanticError("unsupported public camera measurement contract")
    if measurement.get("hidden_geometry_present") is not False:
        raise CameraSemanticError("public camera measurement unexpectedly carries hidden geometry")
    distance = _finite(float(measurement["range_m"]), name="measurement range")
    bearing = math.radians(_finite(float(measurement["bearing_deg"]), name="measurement bearing"))
    elevation = math.radians(_finite(float(measurement["elevation_deg"]), name="measurement elevation"))
    if distance <= 0.0:
        raise CameraSemanticError("measurement range must be positive")
    forward = distance * math.cos(elevation) * math.cos(bearing)
    right = distance * math.cos(elevation) * math.sin(bearing)
    up = distance * math.sin(elevation)
    world_delta = _rotate_camera_to_world((forward, -right, up), camera.quat_w_world)
    return tuple(camera.xyz_w[index] + world_delta[index] for index in range(3))


@dataclass(frozen=True)
class PublicConfirmationViewPose:
    """A confirmation dwell derived solely from an already-public camera reading.

    ``approach_xyz_w`` is a transient executor setpoint reconstructed from the
    quantized reading; it is never broadcast or written into public evidence.
    The hashes bind the confirmer, source reading, reconstructed pose and yaw
    without exporting a target coordinate.  A caller must still verify the
    real TiledCamera pose after every newly rendered frame.
    """

    target_index: int
    agent_id: int
    approach_xyz_w: tuple[float, float, float]
    expected_yaw_deg: float
    dwell_camera_frames: int
    source_measurement_sha256: str
    confirmation_pose_sha256: str
    yaw_schedule_sha256: str

    def __post_init__(self) -> None:
        if int(self.target_index) < 0 or int(self.agent_id) < 0:
            raise CameraSemanticError("confirmation target and agent ids must be non-negative")
        _triple(self.approach_xyz_w, name="confirmation approach waypoint")
        yaw = _finite(self.expected_yaw_deg, name="confirmation yaw")
        if not -360.0 <= yaw <= 360.0:
            raise CameraSemanticError("confirmation yaw must be a degree angle")
        if int(self.dwell_camera_frames) <= 0:
            raise CameraSemanticError("confirmation dwell camera frames must be positive")
        if len(str(self.source_measurement_sha256)) != 64:
            raise CameraSemanticError("confirmation source measurement hash is invalid")
        if len(str(self.confirmation_pose_sha256)) != 64:
            raise CameraSemanticError("confirmation pose hash is invalid")
        if len(str(self.yaw_schedule_sha256)) != 64:
            raise CameraSemanticError("confirmation yaw schedule hash is invalid")

    @property
    def pose_key(self) -> str:
        return f"confirm:{self.confirmation_pose_sha256}"

    def audit_payload(self) -> dict[str, Any]:
        """Emit binding evidence without a reconstructed or hidden coordinate."""

        return {
            "schema": CONFIRMATION_VIEWPOSE_SCHEMA,
            "target_index": int(self.target_index),
            "agent_id": int(self.agent_id),
            "source_measurement_sha256": str(self.source_measurement_sha256),
            "confirmation_pose_sha256": str(self.confirmation_pose_sha256),
            "yaw_schedule_sha256": str(self.yaw_schedule_sha256),
            "expected_yaw_deg": float(self.expected_yaw_deg),
            "dwell_camera_frames": int(self.dwell_camera_frames),
            "target_coordinates_emitted": False,
        }


def public_confirmation_view_pose(
    *,
    target_index: int,
    agent_id: int,
    discovery_camera: CameraPose,
    public_measurement: dict[str, Any],
    confirmer_xyz_w: Iterable[float],
    hover_above_estimate_m: float,
    dwell_camera_frames: int,
) -> PublicConfirmationViewPose:
    """Bind a new confirmation viewpoint using only a public discovery reading.

    This intentionally reconstructs the navigation waypoint from the same
    quantized range/bearing/elevation message that the policy receives.  It
    does not accept a hidden target position, evaluator result, or old camera
    frame.  The final yaw faces that public reconstructed waypoint from the
    confirmer's current public position.
    """

    target_index = int(target_index)
    agent_id = int(agent_id)
    confirmer = _triple(confirmer_xyz_w, name="confirmer xyz")
    hover_above_estimate_m = _finite(hover_above_estimate_m, name="confirmation hover offset")
    dwell_camera_frames = int(dwell_camera_frames)
    if dwell_camera_frames <= 0:
        raise CameraSemanticError("confirmation dwell camera frames must be positive")
    estimate = executor_waypoint_from_public_measurement(
        camera=discovery_camera,
        measurement=dict(public_measurement),
    )
    approach = (float(estimate[0]), float(estimate[1]), float(estimate[2] + hover_above_estimate_m))
    delta_x = float(estimate[0] - confirmer[0])
    delta_y = float(estimate[1] - confirmer[1])
    if math.hypot(delta_x, delta_y) <= 1.0e-6:
        raise CameraSemanticError("confirmation heading is undefined at the public estimate")
    yaw_deg = math.degrees(math.atan2(delta_y, delta_x))
    source_measurement_sha256 = hashlib.sha256(
        json.dumps(
            {
                "schema": CONFIRMATION_VIEWPOSE_SCHEMA,
                "camera_pose_w": list(discovery_camera.xyz_w),
                "camera_quat_w_world": list(discovery_camera.quat_w_world),
                "public_measurement": dict(public_measurement),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    pose_payload = {
        "schema": CONFIRMATION_VIEWPOSE_SCHEMA,
        "target_index": target_index,
        "agent_id": agent_id,
        "source_measurement_sha256": source_measurement_sha256,
        "approach_xyz_w": list(approach),
        "expected_yaw_deg": yaw_deg,
        "dwell_camera_frames": dwell_camera_frames,
    }
    confirmation_pose_sha256 = hashlib.sha256(
        json.dumps(pose_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    yaw_schedule_sha256 = hashlib.sha256(
        json.dumps(
            {
                "confirmation_pose_sha256": confirmation_pose_sha256,
                "expected_yaw_deg": yaw_deg,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return PublicConfirmationViewPose(
        target_index=target_index,
        agent_id=agent_id,
        approach_xyz_w=approach,
        expected_yaw_deg=yaw_deg,
        dwell_camera_frames=dwell_camera_frames,
        source_measurement_sha256=source_measurement_sha256,
        confirmation_pose_sha256=confirmation_pose_sha256,
        yaw_schedule_sha256=yaw_schedule_sha256,
    )
