"""Evaluator-side N4/N5 evidence from measured native camera frames."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from ..contracts import Vec3, VisibilityProfile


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
    rgb_contrast_by_target: tuple[tuple[str, float], ...] = ()
    visibility_profile: VisibilityProfile = "clear"
    rgb_frame_sha256: str | None = None
    action_token_sha256: str | None = None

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
        contrasts = tuple(
            (str(target_id), float(value))
            for target_id, value in self.rgb_contrast_by_target
        )
        if (
            len({target_id for target_id, _ in contrasts}) != len(contrasts)
            or any(
                not target_id
                or not math.isfinite(value)
                or not 0.0 <= value <= 1.0
                for target_id, value in contrasts
            )
        ):
            raise ValueError("RGB contrast evidence must contain unique target IDs in [0, 1]")
        object.__setattr__(self, "rgb_contrast_by_target", tuple(sorted(contrasts)))
        contrast_ids = {target_id for target_id, _ in contrasts}
        if not contrast_ids.issubset(self.inside_frustum_ids):
            raise ValueError("RGB contrast evidence must be inside the camera frustum")
        if self.visibility_profile not in ("clear", "haze", "smoke"):
            raise ValueError("unsupported visibility profile")
        if self.rgb_frame_sha256 is not None and (
            len(self.rgb_frame_sha256) != 64
            or any(character not in "0123456789abcdef" for character in self.rgb_frame_sha256)
        ):
            raise ValueError("RGB frame hash must be a lowercase SHA-256 digest")
        if self.visibility_profile != "clear" and self.rgb_frame_sha256 is None:
            raise ValueError("haze/smoke detections require an RGB frame hash")
        if self.visibility_profile != "clear" and not self.semantic_depth_ids.issubset(
            contrast_ids
        ):
            raise ValueError("haze/smoke detections require per-target RGB contrast evidence")
        if self.action_token_sha256 is not None and (
            len(self.action_token_sha256) != 64
            or any(character not in "0123456789abcdef" for character in self.action_token_sha256)
        ):
            raise ValueError("action token hash must be a lowercase SHA-256 digest")


@dataclass(frozen=True, slots=True)
class ConfirmationSnapshot:
    timestamp_ns: int
    inside_frustum_ids: frozenset[str]
    semantic_depth_ids: frozenset[str]
    confirmed_ids: frozenset[str]
    visibility_profile: VisibilityProfile = "clear"
    perception_frame_count: int = 0
    rgb_frame_count: int = 0
    perception_evidence_sha256: str = ""
    action_token_sha256: str = ""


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


def _rgb_image_sha256(image: Sequence[Sequence[Sequence[int]]]) -> str:
    height = len(image)
    width = len(image[0]) if image else 0
    payload = bytearray(f"{width}x{height}:rgb8:".encode("ascii"))
    for row in image:
        for pixel in row:
            if len(pixel) != 3 or any(
                isinstance(channel, bool)
                or not isinstance(channel, int)
                or not 0 <= channel <= 255
                for channel in pixel
            ):
                raise ValueError("RGB pixels must contain three integer channels in [0, 255]")
            payload.extend(pixel)
    return hashlib.sha256(payload).hexdigest()


def _luminance(pixel: Sequence[int]) -> float:
    return (0.2126 * pixel[0] + 0.7152 * pixel[1] + 0.0722 * pixel[2]) / 255.0


def local_target_rgb_contrast(
    rgb_image: Sequence[Sequence[Sequence[int]]],
    semantic_image: Sequence[Sequence[int]],
    target_pixels: Sequence[tuple[int, int]],
    all_target_semantic_ids: frozenset[int],
    *,
    centre_row: int,
    centre_col: int,
    pixel_radius: int,
) -> float:
    target_luminance = [_luminance(rgb_image[row][col]) for row, col in target_pixels]
    ring_radius = max(pixel_radius + 2, 3)
    background_luminance: list[float] = []
    for row in range(
        max(0, centre_row - ring_radius),
        min(len(rgb_image), centre_row + ring_radius + 1),
    ):
        for col in range(
            max(0, centre_col - ring_radius),
            min(len(rgb_image[0]), centre_col + ring_radius + 1),
        ):
            if abs(row - centre_row) <= pixel_radius and abs(col - centre_col) <= pixel_radius:
                continue
            if int(semantic_image[row][col]) in all_target_semantic_ids:
                continue
            background_luminance.append(_luminance(rgb_image[row][col]))
    if not target_luminance or not background_luminance:
        return 0.0
    return min(
        1.0,
        abs(
            sum(target_luminance) / len(target_luminance)
            - sum(background_luminance) / len(background_luminance)
        ),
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
    target_semantic_ids: Mapping[str, frozenset[int]] | None = None,
    rgb_image: Sequence[Sequence[Sequence[int]]] | None = None,
    visibility_profile: VisibilityProfile = "clear",
    minimum_rgb_contrast: float = 0.05,
    depth_tolerance_m: float = 0.75,
    pixel_radius: int = 2,
) -> FrameDetections:
    """Compute N4 frustum entry and one-frame semantic/depth target evidence."""

    _validate_image_shape(depth_image_m, intrinsics, "depth")
    _validate_image_shape(semantic_image, intrinsics, "semantic")
    if rgb_image is not None:
        _validate_image_shape(rgb_image, intrinsics, "RGB")
    if visibility_profile not in ("clear", "haze", "smoke"):
        raise ValueError("unsupported visibility profile")
    if visibility_profile != "clear" and rgb_image is None:
        raise ValueError("haze/smoke perception requires an attenuated RGB frame")
    minimum_rgb_contrast = float(minimum_rgb_contrast)
    if not math.isfinite(minimum_rgb_contrast) or not 0.0 < minimum_rgb_contrast <= 1.0:
        raise ValueError("minimum RGB contrast must be finite and in (0, 1]")
    depth_tolerance_m = float(depth_tolerance_m)
    if not math.isfinite(depth_tolerance_m) or depth_tolerance_m < 0.0:
        raise ValueError("depth tolerance must be finite and non-negative")
    if not isinstance(pixel_radius, int) or isinstance(pixel_radius, bool) or pixel_radius < 0:
        raise ValueError("pixel_radius must be a non-negative integer")
    semantic_ids = frozenset(int(value) for value in search_target_semantic_ids)
    if not semantic_ids and target_semantic_ids is None:
        raise ValueError("search-target semantic ID set must not be empty")
    instance_semantic_ids: dict[str, frozenset[int]] | None = None
    if target_semantic_ids is not None:
        if not set(target_semantic_ids).issubset(target_positions):
            raise ValueError("instance semantic mapping contains an unknown evaluated target")
        instance_semantic_ids = {
            str(target_id): frozenset(int(value) for value in values)
            for target_id, values in target_semantic_ids.items()
        }
        seen_instance_ids: set[int] = set()
        for target_id, values in instance_semantic_ids.items():
            if not values:
                raise ValueError(f"target {target_id} lacks instance-specific semantic IDs")
            if not values.issubset(semantic_ids):
                raise ValueError("instance semantic IDs must be a subset of search-target IDs")
            if seen_instance_ids.intersection(values):
                raise ValueError("instance semantic ID sets must be disjoint")
            seen_instance_ids.update(values)
    elif len(target_positions) > 1:
        raise ValueError("multiple targets require instance-specific semantic IDs")

    inside: set[str] = set()
    detected: set[str] = set()
    contrasts: dict[str, float] = {}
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
        matched_pixels: list[tuple[int, int]] = []
        target_ids = (
            semantic_ids
            if instance_semantic_ids is None
            else instance_semantic_ids.get(target_id, frozenset())
        )
        if not target_ids:
            # Renderer metadata is frame-local: an occluded or out-of-frame target
            # normally has no instance label in this frame. It remains in N4 when
            # geometrically projected, but cannot enter N5 through a class-level ID.
            continue
        for row in range(row_start, row_stop):
            for col in range(col_start, col_stop):
                depth = float(depth_image_m[row][col])
                if (
                    int(semantic_image[row][col]) in target_ids
                    and math.isfinite(depth)
                    and abs(depth - projection.optical_depth_m) <= depth_tolerance_m
                ):
                    matched = True
                    matched_pixels.append((row, col))
        contrast = None
        if matched and rgb_image is not None:
            contrast = local_target_rgb_contrast(
                rgb_image,
                semantic_image,
                matched_pixels,
                semantic_ids,
                centre_row=centre_row,
                centre_col=centre_col,
                pixel_radius=pixel_radius,
            )
            contrasts[target_id] = contrast
        if matched and (contrast is None or contrast >= minimum_rgb_contrast):
            detected.add(target_id)
    return FrameDetections(
        timestamp_ns,
        frozenset(inside),
        frozenset(detected),
        tuple(contrasts.items()),
        visibility_profile,
        None if rgb_image is None else _rgb_image_sha256(rgb_image),
    )


def merge_synchronized_frames(frames: Sequence[FrameDetections]) -> FrameDetections:
    """Union all agent cameras from one synchronized sensor timestamp."""

    if not frames:
        raise ValueError("at least one camera frame is required")
    timestamp_ns = frames[0].timestamp_ns
    if any(frame.timestamp_ns != timestamp_ns for frame in frames):
        raise ValueError("fleet camera frames must share one synchronized timestamp")
    profiles = {frame.visibility_profile for frame in frames}
    if len(profiles) != 1:
        raise ValueError("fleet camera frames must use one visibility profile")
    action_tokens = {frame.action_token_sha256 for frame in frames}
    if len(action_tokens) != 1:
        raise ValueError("fleet camera frames must use one action token binding")
    contrasts: dict[str, float] = {}
    for frame in frames:
        for target_id, value in frame.rgb_contrast_by_target:
            contrasts[target_id] = max(value, contrasts.get(target_id, 0.0))
    frame_hashes = sorted(
        frame.rgb_frame_sha256 for frame in frames if frame.rgb_frame_sha256 is not None
    )
    merged_hash = (
        hashlib.sha256("".join(frame_hashes).encode("ascii")).hexdigest()
        if frame_hashes
        else None
    )
    return FrameDetections(
        timestamp_ns,
        frozenset().union(*(frame.inside_frustum_ids for frame in frames)),
        frozenset().union(*(frame.semantic_depth_ids for frame in frames)),
        tuple(contrasts.items()),
        frames[0].visibility_profile,
        merged_hash,
        frames[0].action_token_sha256,
    )


@dataclass(slots=True)
class ConfirmationTracker:
    required_consecutive_frames: int
    _last_timestamp_ns: int | None = field(default=None, init=False)
    _streaks: dict[str, int] = field(default_factory=dict, init=False)
    _inside: set[str] = field(default_factory=set, init=False)
    _detected: set[str] = field(default_factory=set, init=False)
    _confirmed: set[str] = field(default_factory=set, init=False)
    _visibility_profile: VisibilityProfile | None = field(default=None, init=False)
    _action_token_sha256: str | None = field(default=None, init=False)
    _action_token_initialized: bool = field(default=False, init=False)
    _frame_evidence: list[dict[str, object]] = field(default_factory=list, init=False)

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
        if self._visibility_profile is None:
            self._visibility_profile = frame.visibility_profile
        elif frame.visibility_profile != self._visibility_profile:
            raise ValueError("one confirmation track cannot mix visibility profiles")
        if not self._action_token_initialized:
            self._action_token_sha256 = frame.action_token_sha256
            self._action_token_initialized = True
        elif frame.action_token_sha256 != self._action_token_sha256:
            raise ValueError("one confirmation track cannot mix action tokens")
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
        self._frame_evidence.append(
            {
                "timestamp_ns": frame.timestamp_ns,
                "visibility_profile": frame.visibility_profile,
                "rgb_frame_sha256": frame.rgb_frame_sha256,
                "action_token_sha256": frame.action_token_sha256,
                "rgb_contrast_by_target": list(frame.rgb_contrast_by_target),
                "inside_frustum_ids": sorted(frame.inside_frustum_ids),
                "semantic_depth_ids": sorted(frame.semantic_depth_ids),
            }
        )
        evidence_payload = json.dumps(
            self._frame_evidence,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return ConfirmationSnapshot(
            frame.timestamp_ns,
            frozenset(self._inside),
            frozenset(self._detected),
            frozenset(self._confirmed),
            frame.visibility_profile,
            len(self._frame_evidence),
            sum(row["rgb_frame_sha256"] is not None for row in self._frame_evidence),
            hashlib.sha256(evidence_payload).hexdigest(),
            self._action_token_sha256 or "",
        )
