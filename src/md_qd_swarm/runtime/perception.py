"""Evaluator-side N4/N5 evidence from measured native camera frames."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from ..contracts import Vec3


@dataclass(frozen=True, slots=True)
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def __post_init__(self) -> None:
        if (
            not isinstance(self.width, int)
            or isinstance(self.width, bool)
            or self.width < 1
            or not isinstance(self.height, int)
            or isinstance(self.height, bool)
            or self.height < 1
        ):
            raise ValueError("camera width and height must be positive integers")
        for name in ("fx", "fy", "cx", "cy"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"camera {name} must be finite")
            object.__setattr__(self, name, value)
        if self.fx <= 0.0 or self.fy <= 0.0:
            raise ValueError("camera focal lengths must be positive")


@dataclass(frozen=True, slots=True)
class TargetProjection:
    target_id: str
    pixel_u: float
    pixel_v: float
    optical_depth_m: float
    euclidean_range_m: float


@dataclass(frozen=True, slots=True)
class FrameDetections:
    timestamp_ns: int
    inside_frustum_ids: frozenset[str]
    semantic_depth_ids: frozenset[str]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.timestamp_ns, int)
            or isinstance(self.timestamp_ns, bool)
            or self.timestamp_ns < 0
        ):
            raise ValueError("frame timestamp must be a non-negative integer")
        object.__setattr__(self, "inside_frustum_ids", frozenset(self.inside_frustum_ids))
        object.__setattr__(self, "semantic_depth_ids", frozenset(self.semantic_depth_ids))
        if not self.semantic_depth_ids.issubset(self.inside_frustum_ids):
            raise ValueError("semantic/depth detections must be inside the camera frustum")


@dataclass(frozen=True, slots=True)
class ConfirmationSnapshot:
    timestamp_ns: int
    inside_frustum_ids: frozenset[str]
    semantic_depth_ids: frozenset[str]
    confirmed_ids: frozenset[str]


def _world_to_camera_world_axes(
    point: Vec3, camera_position: Vec3, camera_quaternion_wxyz: Sequence[float]
) -> tuple[float, float, float]:
    if len(camera_quaternion_wxyz) != 4:
        raise ValueError("camera quaternion must contain w, x, y, z")
    quaternion = tuple(float(value) for value in camera_quaternion_wxyz)
    if not all(math.isfinite(value) for value in quaternion):
        raise ValueError("camera quaternion must be finite")
    norm = math.sqrt(sum(value * value for value in quaternion))
    if norm <= 1.0e-9:
        raise ValueError("camera quaternion must be non-degenerate")
    w, x, y, z = (value / norm for value in quaternion)
    dx = point.x - camera_position.x
    dy = point.y - camera_position.y
    dz = point.z - camera_position.z

    # R maps camera-local world-convention axes (+X forward, +Y left, +Z up)
    # into world axes. Multiplication by R^T gives the inverse transform.
    local_x = (1.0 - 2.0 * (y * y + z * z)) * dx + 2.0 * (
        x * y + w * z
    ) * dy + 2.0 * (x * z - w * y) * dz
    local_y = 2.0 * (x * y - w * z) * dx + (1.0 - 2.0 * (x * x + z * z)) * dy + 2.0 * (
        y * z + w * x
    ) * dz
    local_z = 2.0 * (x * z + w * y) * dx + 2.0 * (
        y * z - w * x
    ) * dy + (1.0 - 2.0 * (x * x + y * y)) * dz
    return local_x, local_y, local_z


def project_target(
    target_id: str,
    point: Vec3,
    camera_position: Vec3,
    camera_quaternion_wxyz: Sequence[float],
    intrinsics: CameraIntrinsics,
    recognition_range_m: float,
) -> TargetProjection | None:
    """Project one point using IsaacLab's archived world camera convention."""

    recognition_range_m = float(recognition_range_m)
    if not math.isfinite(recognition_range_m) or recognition_range_m <= 0.0:
        raise ValueError("recognition range must be finite and positive")
    local_x, local_y, local_z = _world_to_camera_world_axes(
        point, camera_position, camera_quaternion_wxyz
    )
    euclidean_range = camera_position.distance(point)
    if local_x <= 0.0 or euclidean_range > recognition_range_m:
        return None

    # IsaacLab world camera axes map to ROS optical axes as
    # X_ros=-Y_world_camera, Y_ros=-Z_world_camera, Z_ros=X_world_camera.
    pixel_u = intrinsics.cx - intrinsics.fx * local_y / local_x
    pixel_v = intrinsics.cy - intrinsics.fy * local_z / local_x
    if not (0.0 <= pixel_u < intrinsics.width and 0.0 <= pixel_v < intrinsics.height):
        return None
    return TargetProjection(target_id, pixel_u, pixel_v, local_x, euclidean_range)


def _validate_image_shape(
    image: Sequence[Sequence[object]], intrinsics: CameraIntrinsics, name: str
) -> None:
    if len(image) != intrinsics.height or any(
        len(row) != intrinsics.width for row in image
    ):
        raise ValueError(
            f"{name} image must have shape [{intrinsics.height}, {intrinsics.width}]"
        )


def evaluate_camera_frame(
    *,
    timestamp_ns: int,
    target_positions: Mapping[str, Vec3],
    camera_position: Vec3,
    camera_quaternion_wxyz: Sequence[float],
    intrinsics: CameraIntrinsics,
    recognition_range_m: float,
    depth_image_m: Sequence[Sequence[float]],
    semantic_image: Sequence[Sequence[int]],
    search_target_semantic_ids: frozenset[int],
    depth_tolerance_m: float = 0.75,
    pixel_radius: int = 2,
) -> FrameDetections:
    """Compute N4 frustum entry and one-frame semantic/depth target evidence."""

    _validate_image_shape(depth_image_m, intrinsics, "depth")
    _validate_image_shape(semantic_image, intrinsics, "semantic")
    depth_tolerance_m = float(depth_tolerance_m)
    if not math.isfinite(depth_tolerance_m) or depth_tolerance_m < 0.0:
        raise ValueError("depth tolerance must be finite and non-negative")
    if not isinstance(pixel_radius, int) or isinstance(pixel_radius, bool) or pixel_radius < 0:
        raise ValueError("pixel_radius must be a non-negative integer")
    semantic_ids = frozenset(int(value) for value in search_target_semantic_ids)
    if not semantic_ids:
        raise ValueError("search-target semantic ID set must not be empty")

    inside: set[str] = set()
    detected: set[str] = set()
    for target_id, point in target_positions.items():
        if not target_id:
            raise ValueError("target IDs must be non-empty")
        projection = project_target(
            target_id,
            point,
            camera_position,
            camera_quaternion_wxyz,
            intrinsics,
            recognition_range_m,
        )
        if projection is None:
            continue
        inside.add(target_id)
        centre_col = round(projection.pixel_u)
        centre_row = round(projection.pixel_v)
        row_start = max(0, centre_row - pixel_radius)
        row_stop = min(intrinsics.height, centre_row + pixel_radius + 1)
        col_start = max(0, centre_col - pixel_radius)
        col_stop = min(intrinsics.width, centre_col + pixel_radius + 1)
        matched = False
        for row in range(row_start, row_stop):
            for col in range(col_start, col_stop):
                depth = float(depth_image_m[row][col])
                if (
                    int(semantic_image[row][col]) in semantic_ids
                    and math.isfinite(depth)
                    and abs(depth - projection.optical_depth_m) <= depth_tolerance_m
                ):
                    matched = True
                    break
            if matched:
                break
        if matched:
            detected.add(target_id)
    return FrameDetections(timestamp_ns, frozenset(inside), frozenset(detected))


def merge_synchronized_frames(frames: Sequence[FrameDetections]) -> FrameDetections:
    """Union all agent cameras from one synchronized sensor timestamp."""

    if not frames:
        raise ValueError("at least one camera frame is required")
    timestamp_ns = frames[0].timestamp_ns
    if any(frame.timestamp_ns != timestamp_ns for frame in frames):
        raise ValueError("fleet camera frames must share one synchronized timestamp")
    return FrameDetections(
        timestamp_ns,
        frozenset().union(*(frame.inside_frustum_ids for frame in frames)),
        frozenset().union(*(frame.semantic_depth_ids for frame in frames)),
    )


@dataclass(slots=True)
class ConfirmationTracker:
    required_consecutive_frames: int
    _last_timestamp_ns: int | None = field(default=None, init=False)
    _streaks: dict[str, int] = field(default_factory=dict, init=False)
    _inside: set[str] = field(default_factory=set, init=False)
    _detected: set[str] = field(default_factory=set, init=False)
    _confirmed: set[str] = field(default_factory=set, init=False)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.required_consecutive_frames, int)
            or isinstance(self.required_consecutive_frames, bool)
            or self.required_consecutive_frames < 1
        ):
            raise ValueError("required_consecutive_frames must be a positive integer")

    def observe(self, frame: FrameDetections) -> ConfirmationSnapshot:
        if self._last_timestamp_ns is not None and frame.timestamp_ns <= self._last_timestamp_ns:
            raise ValueError("camera evidence timestamps must be strictly increasing")
        self._last_timestamp_ns = frame.timestamp_ns
        self._inside.update(frame.inside_frustum_ids)
        self._detected.update(frame.semantic_depth_ids)
        for target_id in set(self._streaks) | set(frame.semantic_depth_ids):
            if target_id in frame.semantic_depth_ids:
                self._streaks[target_id] = self._streaks.get(target_id, 0) + 1
                if self._streaks[target_id] >= self.required_consecutive_frames:
                    self._confirmed.add(target_id)
            else:
                self._streaks[target_id] = 0
        return ConfirmationSnapshot(
            frame.timestamp_ns,
            frozenset(self._inside),
            frozenset(self._detected),
            frozenset(self._confirmed),
        )
