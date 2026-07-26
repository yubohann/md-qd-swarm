"""Run a bounded project-owned City-Lite N1 diagnostic sweep.

The sweep imports no external benchmark or run dataset and remains non-admitted.
It consumes one frozen evaluator-private N0 manifest, samples a public flight-volume lattice at
three resolutions, uses PhysX scene-query raycasts as the coarse visibility
test, and checks a bounded set of those witnesses with a real Isaac camera.
The output records the sampling contract and remains ``formal=false`` until a
full public ViewPose universe and an independently validated N1 receipt exist.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_SCHEMA = "md-qd-swarm.native-n1-diagnostic-sweep.v3"
# Resolution grids must be nested.  Otherwise adjacent N1 membership changes
# combine actual refinement with lattice-origin aliasing and cannot support a
# convergence claim.
_RESOLUTION_STEPS = {"coarse": 16.0, "medium": 8.0, "fine": 4.0}
_VERTICAL_INTERVALS = {"coarse": 2, "medium": 4, "fine": 8}
_RAY_TOLERANCE_M = 0.15
_POSE_TOLERANCE_M = 0.05
_FORWARD_ALIGNMENT_MIN = 0.999
_FOV_TOLERANCE_DEG = 0.5
_TARGET_RADIUS_M = 0.20


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="native-n1-sweep")
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument(
        "--scene-contract",
        type=Path,
        default=Path("examples/citylite_native_adapter_v1.json"),
    )
    parser.add_argument("--manifest", type=Path, required=False)
    parser.add_argument(
        "--target-batch-start",
        type=int,
        default=0,
        help="private manifest target index at which this native render batch starts",
    )
    parser.add_argument(
        "--target-batch-size",
        type=int,
        default=None,
        help="number of manifest targets in this render batch; default is all targets",
    )
    # Kept only so old preflight invocations fail with their actionable camera
    # error before the frozen-manifest requirement is checked. They are never
    # used to run a sweep.
    parser.add_argument("--scenario-hash", help=argparse.SUPPRESS)
    parser.add_argument("--target-count", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("debug/native_runs/n1/n1_sweep.json"),
    )
    parser.add_argument("--camera-pitch-deg", type=float, default=15.0)
    parser.add_argument(
        "--yaw-step-deg",
        type=float,
        default=45.0,
        help="public ViewPose yaw spacing; must divide 360 degrees",
    )
    parser.add_argument(
        "--position-steps-m",
        type=float,
        nargs=3,
        metavar=("COARSE", "MEDIUM", "FINE"),
        default=tuple(_RESOLUTION_STEPS.values()),
        help=(
            "coarse/medium/fine 3-D lattice steps; values must be positive, "
            "strictly decrease, and each coarser step must be an integer multiple "
            "of the next"
        ),
    )
    parser.add_argument(
        "--vertical-intervals",
        type=int,
        nargs=3,
        metavar=("COARSE", "MEDIUM", "FINE"),
        default=tuple(_VERTICAL_INTERVALS.values()),
        help=(
            "coarse/medium/fine vertical interval counts; values must strictly "
            "increase and each finer count must be an integer multiple of the previous"
        ),
    )
    parser.add_argument("--horizontal-fov-deg", type=float, default=60.0)
    parser.add_argument(
        "--vertical-fov-deg",
        type=float,
        default=45.0,
        help="vertical FOV; defaults to the aspect-consistent value for width/height",
    )
    parser.add_argument("--recognition-range-m", type=float, default=10.0)
    parser.add_argument(
        "--minimum-rgb-contrast",
        type=float,
        choices=(0.02, 0.05, 0.10),
        default=0.05,
        help="visual-profile pilot threshold; used only by the A-B-A camera probe",
    )
    parser.add_argument(
        "--visibility-stability-frames",
        type=int,
        choices=(4, 8, 16),
        default=8,
        help="same-pose frames recorded after a valid A-B-A visual probe",
    )
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--height", type=int, default=69)
    parser.add_argument(
        "--max-render-checks",
        type=int,
        default=256,
        help="bounded camera renders per resolution; diagnostic only",
    )
    parser.add_argument(
        "--diagnostic-aabb-proxies",
        action="store_true",
        help=(
            "opt into legacy AABB collision proxies for a diagnostic-only run; "
            "the default uses the native City-Lite colliders"
        ),
    )
    parser.add_argument(
        "--pose-differential-probe-only",
        action="store_true",
        help=(
            "render one target with an A-B-A look direction sequence and stop; "
            "used to distinguish current USD imagery from a stale Fabric pose"
        ),
    )
    parser.add_argument("--headless", action="store_true", default=True)
    return parser


def _finite(value: Any, label: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise RuntimeError(f"{label} must be finite")
    return number


def _bounded_witness_sample(
    candidates: Sequence[Mapping[str, Any]], limit: int
) -> list[Mapping[str, Any]]:
    """Select a deterministic, endpoint-inclusive sample of witnesses.

    A prefix-only sample can systematically miss valid poses when candidate
    ordering follows lattice axes.  Evenly spanning the complete candidate
    list keeps bounded diagnostics representative while preserving exact
    replay for a fixed manifest and source revision.
    """
    if limit <= 0:
        raise RuntimeError("witness sample limit must be positive")
    if len(candidates) <= limit:
        return list(candidates)
    if limit == 1:
        return [candidates[0]]
    last = len(candidates) - 1
    indices = [round(index * last / (limit - 1)) for index in range(limit)]
    return [candidates[index] for index in indices]


def _target_batch(
    targets: Sequence[Any], start: int, size: int | None
) -> tuple[list[Any], dict[str, int]]:
    """Select a reproducible manifest slice without changing scenario identity."""
    if start < 0:
        raise RuntimeError("target-batch-start must be non-negative")
    if size is not None and size <= 0:
        raise RuntimeError("target-batch-size must be positive")
    total = len(targets)
    if start >= total:
        raise RuntimeError("target-batch-start must be smaller than target count")
    end = total if size is None else min(total, start + size)
    return list(targets[start:end]), {"start": start, "end": end, "total": total}


def _vec3(value: Sequence[float], label: str) -> tuple[float, float, float]:
    if len(value) != 3:
        raise RuntimeError(f"{label} must have three components")
    result = tuple(_finite(component, f"{label}[{index}]") for index, component in enumerate(value))
    return result  # type: ignore[return-value]


def _box_distance(point: Sequence[float], box: Any) -> float:
    distance_squared = 0.0
    for axis in range(3):
        coordinate = float(point[axis])
        lower = float(box.minimum[axis])
        upper = float(box.maximum[axis])
        if coordinate < lower:
            distance_squared += (lower - coordinate) ** 2
        elif coordinate > upper:
            distance_squared += (coordinate - upper) ** 2
    return math.sqrt(distance_squared)


def _resolution_steps(values: Sequence[float]) -> dict[str, float]:
    if len(values) != len(_RESOLUTION_STEPS):
        raise RuntimeError("position-steps-m must contain coarse, medium, and fine values")
    resolved = tuple(
        _finite(value, f"position-steps-m[{index}]") for index, value in enumerate(values)
    )
    if not resolved[0] > resolved[1] > resolved[2] > 0.0:
        raise RuntimeError("position-steps-m must be positive and strictly decrease")
    for coarser, finer in zip(resolved[:-1], resolved[1:], strict=True):
        ratio = coarser / finer
        if abs(ratio - round(ratio)) > 1.0e-9:
            raise RuntimeError(
                "position-steps-m must define nested grids: each coarser step "
                "must be an integer multiple of the next"
            )
    return dict(zip(_RESOLUTION_STEPS, resolved, strict=True))


def _resolution_vertical_intervals(values: Sequence[int]) -> dict[str, int]:
    if len(values) != len(_VERTICAL_INTERVALS):
        raise RuntimeError("vertical-intervals must contain coarse, medium, and fine values")
    resolved = tuple(values)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in resolved):
        raise RuntimeError("vertical-intervals must be positive integers")
    if not 0 < resolved[0] < resolved[1] < resolved[2]:
        raise RuntimeError("vertical-intervals must be positive and strictly increase")
    adjacent_counts = zip(resolved[:-1], resolved[1:], strict=True)
    if any(finer % coarser != 0 for coarser, finer in adjacent_counts):
        raise RuntimeError(
            "vertical-intervals must define nested levels: each finer count must "
            "be an integer multiple of the previous"
        )
    return dict(zip(_VERTICAL_INTERVALS, resolved, strict=True))


def _axis_values(minimum: float, maximum: float, spacing: float) -> tuple[float, ...]:
    if maximum < minimum:
        raise RuntimeError("ViewPose bounds are inverted")
    if spacing <= 0.0 or not math.isfinite(spacing):
        raise RuntimeError("ViewPose spacing must be finite and positive")
    extent = maximum - minimum
    if extent <= 1.0e-12:
        return (float(minimum),)
    count = int(math.floor(extent / spacing))
    values = [float(minimum + index * spacing) for index in range(count + 1)]
    if maximum - values[-1] > 1.0e-9:
        values.append(float(maximum))
    else:
        values[-1] = float(maximum)
    return tuple(values)


def _axis_values_by_intervals(
    minimum: float, maximum: float, interval_count: int
) -> tuple[float, ...]:
    if maximum < minimum:
        raise RuntimeError("ViewPose bounds are inverted")
    if (
        isinstance(interval_count, bool)
        or not isinstance(interval_count, int)
        or interval_count < 1
    ):
        raise RuntimeError("vertical interval count must be a positive integer")
    extent = maximum - minimum
    if extent <= 1.0e-12:
        return (float(minimum),)
    return tuple(
        float(minimum + extent * index / interval_count)
        for index in range(interval_count + 1)
    )


def _lattice(
    bounds: Any, spacing: float, *, vertical_intervals: int | None = None
) -> list[tuple[float, float, float]]:
    minimum = bounds.minimum
    maximum = bounds.maximum
    horizontal_axes = tuple(
        _axis_values(float(minimum[axis]), float(maximum[axis]), spacing) for axis in range(2)
    )
    vertical_axis = (
        _axis_values(float(minimum[2]), float(maximum[2]), spacing)
        if vertical_intervals is None
        else _axis_values_by_intervals(
            float(minimum[2]), float(maximum[2]), vertical_intervals
        )
    )
    return [
        (x, y, z)
        for x in horizontal_axes[0]
        for y in horizontal_axes[1]
        for z in vertical_axis
    ]


def _viewpose_universe_sha256(
    positions: Sequence[tuple[float, float, float]],
    yaw_values: Sequence[float],
    pitch_down_deg: float,
) -> str:
    """Hash the target-independent public ViewPose approximation."""

    digest = hashlib.sha256()
    digest.update(b"md-qd-swarm.public-viewpose-lattice.v1\n")
    for position in positions:
        for yaw_deg in yaw_values:
            row = [*position, float(yaw_deg), float(pitch_down_deg)]
            digest.update((json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode())
    return digest.hexdigest()


def _normalised_direction(
    origin: Sequence[float], target: Sequence[float]
) -> tuple[tuple[float, float, float], float]:
    delta = tuple(float(target[axis]) - float(origin[axis]) for axis in range(3))
    distance = math.sqrt(sum(component * component for component in delta))
    if not math.isfinite(distance) or distance <= 1.0e-6:
        raise RuntimeError("ViewPose and target must be distinct")
    return tuple(component / distance for component in delta), distance  # type: ignore[return-value]


def _ray_clear(
    query: Any, origin: Sequence[float], target: Sequence[float], max_range: float
) -> tuple[bool, dict[str, Any]]:
    direction, distance = _normalised_direction(origin, target)
    if distance > max_range:
        return False, {"reason": "range", "distance_m": distance}
    result = query.raycast_closest(
        tuple(origin), tuple(direction), float(distance + _RAY_TOLERANCE_M)
    )
    if not isinstance(result, Mapping):
        raise RuntimeError("PhysX raycast_closest returned a non-object result")
    hit = bool(result.get("hit", False))
    hit_distance = result.get("distance")
    if hit_distance is None:
        hit_distance_value = None
    else:
        hit_distance_value = _finite(hit_distance, "raycast distance")
    clear = (
        not hit or hit_distance_value is None or hit_distance_value >= distance - _RAY_TOLERANCE_M
    )
    return clear, {
        "hit": hit,
        "hit_distance_m": hit_distance_value,
        "target_distance_m": distance,
        "clear": clear,
    }


def _elevation_in_pitch_fov(
    origin: Sequence[float], target: Sequence[float], pitch_down_deg: float, vertical_fov_deg: float
) -> bool:
    dx = float(target[0]) - float(origin[0])
    dy = float(target[1]) - float(origin[1])
    dz = float(target[2]) - float(origin[2])
    horizontal = math.hypot(dx, dy)
    elevation_deg = math.degrees(math.atan2(dz, horizontal))
    return abs(elevation_deg + pitch_down_deg) <= vertical_fov_deg * 0.5


def _azimuth_in_yaw_fov(
    origin: Sequence[float],
    target: Sequence[float],
    yaw_deg: float,
    horizontal_fov_deg: float,
) -> bool:
    """Check a target against a fixed, target-independent camera yaw."""

    dx = float(target[0]) - float(origin[0])
    dy = float(target[1]) - float(origin[1])
    if math.hypot(dx, dy) <= 1.0e-9:
        return True
    target_yaw = math.degrees(math.atan2(dy, dx))
    yaw_error = abs((target_yaw - yaw_deg + 180.0) % 360.0 - 180.0)
    return yaw_error <= horizontal_fov_deg * 0.5


def _camera_forward_from_yaw_pitch(
    yaw_deg: float, pitch_down_deg: float
) -> tuple[float, float, float]:
    """Return USD/OpenGL camera -Z forward for public yaw/pitch angles."""

    yaw = math.radians(float(yaw_deg))
    pitch_down = math.radians(float(pitch_down_deg))
    horizontal = math.cos(pitch_down)
    return (
        horizontal * math.cos(yaw),
        horizontal * math.sin(yaw),
        -math.sin(pitch_down),
    )


def _yaw_values(step_deg: float) -> tuple[float, ...]:
    step = _finite(step_deg, "yaw-step-deg")
    if step <= 0.0 or step > 360.0:
        raise RuntimeError("yaw-step-deg must be in (0, 360]")
    count = 360.0 / step
    if abs(count - round(count)) > 1.0e-9:
        raise RuntimeError("yaw-step-deg must divide 360 degrees")
    return tuple(index * step for index in range(int(round(count))))


def _world_to_camera(
    stage: Any, prim_path: str, point: Sequence[float], pxr: Any
) -> tuple[float, float, float]:
    matrix = pxr.UsdGeom.XformCache(pxr.Usd.TimeCode.Default()).GetLocalToWorldTransform(
        stage.GetPrimAtPath(prim_path)
    )
    camera_point = matrix.GetInverse().Transform(pxr.Gf.Vec3d(*point))
    return tuple(float(camera_point[axis]) for axis in range(3))  # type: ignore[return-value]


def _image_2d(value: Any, np: Any) -> Any:
    array = value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
    array = np.asarray(array)
    while array.ndim > 2 and array.shape[0] == 1:
        array = array[0]
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim != 2:
        raise RuntimeError(f"camera output is not a singleton image: shape={array.shape}")
    return array


def _image_rgb(value: Any, np: Any) -> Any:
    array = value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
    array = np.asarray(array)
    while array.ndim > 3 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 3 or array.shape[-1] < 3:
        raise RuntimeError(
            f"camera RGB output is not a singleton RGB image: shape={array.shape}"
        )
    array = array[..., :3]
    if not np.issubdtype(array.dtype, np.integer) or np.any(array < 0) or np.any(array > 255):
        raise RuntimeError("camera RGB output must contain integer channels in [0, 255]")
    return array


def _semantic_target_ids(metadata: Any, target_id: str | None = None) -> tuple[int, ...]:
    """Extract renderer IDs for one evaluator-private target or the whole class.

    Every spawned target has both ``class=search_target`` and a unique
    ``target_id`` semantic tag.  A per-target N1 check must match both tags;
    accepting any search-target pixel can credit a neighbouring object.
    ``target_id=None`` is retained only for class-wide stage diagnostics.
    """

    if target_id is not None and (not isinstance(target_id, str) or not target_id):
        raise RuntimeError("semantic target_id must be a non-empty string")

    found: set[int] = set()

    def visit(value: Any) -> None:
        if isinstance(value, Mapping):
            id_to_labels = value.get("idToLabels")
            if isinstance(id_to_labels, Mapping):
                for raw_id, labels in id_to_labels.items():
                    if not isinstance(labels, Mapping):
                        continue
                    class_label = str(labels.get("class", "")).casefold()
                    if class_label != "search_target":
                        continue
                    if target_id is not None and labels.get("target_id") != target_id:
                        continue
                    try:
                        found.add(int(raw_id))
                    except (TypeError, ValueError):
                        raise RuntimeError(
                            f"semantic target label has a non-integer id: {raw_id!r}"
                        ) from None
            for child in value.values():
                visit(child)
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            for child in value:
                visit(child)

    visit(metadata)
    return tuple(sorted(found))


def _observed_semantic_id(rendered: Mapping[str, Any]) -> int | None:
    """Return the actual accepted pixel ID, never a metadata-only mapping."""

    if not rendered.get("semantic_ok"):
        return None
    raw_value = rendered.get("semantic_value")
    if raw_value is None or isinstance(raw_value, bool):
        return None
    try:
        numeric_value = float(raw_value)
    except (TypeError, ValueError):
        raise RuntimeError("observed semantic value is not numeric") from None
    if not math.isfinite(numeric_value) or numeric_value < 0.0:
        raise RuntimeError("observed semantic value is not a finite non-negative ID")
    integer_value = int(numeric_value)
    if numeric_value != integer_value:
        raise RuntimeError("observed semantic value is not an integer ID")
    return integer_value


def _intrinsics(camera: Any, np: Any) -> tuple[float, float, float, float]:
    raw = camera.data.intrinsic_matrices
    matrix = raw.detach().cpu().numpy() if hasattr(raw, "detach") else np.asarray(raw)
    matrix = np.asarray(matrix)
    while matrix.ndim > 2 and matrix.shape[0] == 1:
        matrix = matrix[0]
    if matrix.shape != (3, 3):
        raise RuntimeError(f"camera intrinsics have unexpected shape {matrix.shape}")
    values = tuple(float(matrix[row, column]) for row, column in ((0, 0), (1, 1), (0, 2), (1, 2)))
    if not all(math.isfinite(value) and value > 0.0 for value in values[:2]) or not all(
        math.isfinite(value) for value in values[2:]
    ):
        raise RuntimeError("camera intrinsics are not finite")
    return values


def _aperture_for_fov(focal_length: float, fov_deg: float) -> float:
    focal = _finite(focal_length, "focal-length")
    fov = _finite(fov_deg, "fov-deg")
    if focal <= 0.0 or not 0.0 < fov < 180.0:
        raise RuntimeError("focal length and FOV must be finite and in range")
    return 2.0 * focal * math.tan(math.radians(fov) * 0.5)


def _fov_from_intrinsics(fx: float, fy: float, width: int, height: int) -> tuple[float, float]:
    if fx <= 0.0 or fy <= 0.0 or width <= 0 or height <= 0:
        raise RuntimeError("camera intrinsics and image size must be positive")
    return (
        math.degrees(2.0 * math.atan(float(width) / (2.0 * fx))),
        math.degrees(2.0 * math.atan(float(height) / (2.0 * fy))),
    )


def _vertical_fov_for_aspect(horizontal_fov_deg: float, width: int, height: int) -> float:
    horizontal = _finite(horizontal_fov_deg, "horizontal-fov-deg")
    if not 0.0 < horizontal < 180.0 or width <= 0 or height <= 0:
        raise RuntimeError("FOV and image dimensions must be positive and in range")
    return math.degrees(
        2.0 * math.atan((float(height) / float(width)) * math.tan(math.radians(horizontal) * 0.5))
    )


def _resolve_fov_pair(
    horizontal_fov_deg: float,
    vertical_fov_deg: float | None,
    width: int,
    height: int,
) -> tuple[float, float]:
    """Resolve a physically consistent pinhole FOV pair for the image aspect.

    Isaac's pinhole camera derives the vertical aperture from the horizontal
    aperture and render aspect ratio.  Accepting an independently specified,
    incompatible vertical FOV would make the public geometry test one FOV and
    the rendered camera use another, so explicit mismatches fail closed.
    """

    horizontal = _finite(horizontal_fov_deg, "horizontal-fov-deg")
    if width < 1 or height < 1:
        raise RuntimeError("camera image dimensions must be positive")
    if not 1.0 < horizontal < 179.0:
        raise RuntimeError("horizontal-fov-deg must be in (1, 179)")
    aspect_vertical = _vertical_fov_for_aspect(horizontal, width, height)
    if vertical_fov_deg is None:
        return horizontal, aspect_vertical
    vertical = _finite(vertical_fov_deg, "vertical-fov-deg")
    if not 1.0 < vertical < 179.0:
        raise RuntimeError("vertical-fov-deg must be in (1, 179)")
    if abs(vertical - aspect_vertical) > _FOV_TOLERANCE_DEG:
        raise RuntimeError(
            "vertical-fov-deg is inconsistent with image aspect ratio: "
            f"requested={vertical:.3f}, expected={aspect_vertical:.3f} "
            f"for horizontal={horizontal:.3f} and size={width}x{height}"
        )
    return horizontal, vertical


def _render_check(
    *,
    stage: Any,
    camera: Any,
    sim: Any,
    target: Any,
    pose: tuple[float, float, float],
    target_position: tuple[float, float, float],
    view_target_position: tuple[float, float, float],
    camera_path: str,
    author_look_at: Any,
    usd_pose_closure: Any,
    camera_semantic_metadata: Any,
    expected_horizontal_fov_deg: float,
    expected_vertical_fov_deg: float,
    width: int,
    height: int,
    pxr: Any,
    np: Any,
) -> dict[str, Any]:
    author_look_at(stage, camera_path, eye=pose, target=view_target_position)
    sim.render()
    camera.update(0.0)
    # Direct USD authoring is the render-facing source of truth.  IsaacLab's
    # Fabric XformPrimView can retain the previous pose after a USD write; it
    # must be recorded as a diagnostic, not used to reject a valid render.
    usd_closure = usd_pose_closure(
        stage,
        camera_path,
        expected_eye=pose,
        expected_target=view_target_position,
    )
    usd_pose_error = _finite(usd_closure.get("position_error_m"), "USD camera pose error")
    usd_forward_alignment = _finite(
        usd_closure.get("forward_alignment_cosine"), "USD camera forward alignment"
    )
    if usd_pose_error > _POSE_TOLERANCE_M:
        raise RuntimeError(f"USD camera pose closure failed: {usd_pose_error:.6f} m")
    if usd_forward_alignment < _FORWARD_ALIGNMENT_MIN:
        raise RuntimeError(f"USD camera forward closure failed: cosine={usd_forward_alignment:.9f}")
    camera_position = camera.data.pos_w
    observed = (
        camera_position.detach().cpu().numpy()
        if hasattr(camera_position, "detach")
        else np.asarray(camera_position)
    )
    observed = np.asarray(observed).reshape(-1, 3)
    if observed.shape[0] != 1:
        raise RuntimeError("N1 camera pose ABI is not singleton")
    fabric_pose_error = float(np.linalg.norm(observed[0] - np.asarray(pose, dtype=np.float64)))
    if not math.isfinite(fabric_pose_error):
        raise RuntimeError("Fabric camera pose error is not finite")
    fx, fy, cx, cy = _intrinsics(camera, np)
    measured_horizontal_fov, measured_vertical_fov = _fov_from_intrinsics(fx, fy, width, height)
    if (
        abs(measured_horizontal_fov - expected_horizontal_fov_deg) > _FOV_TOLERANCE_DEG
        or abs(measured_vertical_fov - expected_vertical_fov_deg) > _FOV_TOLERANCE_DEG
    ):
        raise RuntimeError(
            "camera FOV calibration mismatch: "
            f"measured=({measured_horizontal_fov:.3f},{measured_vertical_fov:.3f}) "
            f"expected=({expected_horizontal_fov_deg:.3f},{expected_vertical_fov_deg:.3f})"
        )
    camera_point = _world_to_camera(stage, camera_path, target_position, pxr)
    forward_depth = -camera_point[2]
    if forward_depth <= 0.0:
        return {
            "visible": False,
            "reason": "target_behind_camera",
            "usd_pose_error_m": usd_pose_error,
            "usd_forward_alignment_cosine": usd_forward_alignment,
            "fabric_pose_error_m": fabric_pose_error,
            "fabric_pose_stale": fabric_pose_error > _POSE_TOLERANCE_M,
            "measured_horizontal_fov_deg": measured_horizontal_fov,
            "measured_vertical_fov_deg": measured_vertical_fov,
        }
    u = int(round(fx * camera_point[0] / forward_depth + cx))
    v = int(round(cy - fy * camera_point[1] / forward_depth))
    depth = _image_2d(camera.data.output["distance_to_image_plane"], np)
    semantic = _image_2d(camera.data.output["semantic_segmentation"], np)
    semantic_metadata = camera_semantic_metadata(camera)
    target_id = getattr(target, "target_id", None)
    if not isinstance(target_id, str) or not target_id:
        raise RuntimeError("render check target lacks a unique target_id")
    target_semantic_ids = _semantic_target_ids(semantic_metadata, target_id)
    if not (0 <= u < depth.shape[1] and 0 <= v < depth.shape[0]):
        return {
            "visible": False,
            "reason": "target_outside_image",
            "usd_pose_error_m": usd_pose_error,
            "usd_forward_alignment_cosine": usd_forward_alignment,
            "fabric_pose_error_m": fabric_pose_error,
            "fabric_pose_stale": fabric_pose_error > _POSE_TOLERANCE_M,
            "semantic_target_ids": list(target_semantic_ids),
            "semantic_target_id": target_id,
            "semantic_mapping_available": bool(target_semantic_ids),
            "measured_horizontal_fov_deg": measured_horizontal_fov,
            "measured_vertical_fov_deg": measured_vertical_fov,
        }
    depth_value = float(depth[v, u])
    semantic_value = int(semantic[v, u])
    depth_ok = math.isfinite(depth_value) and abs(depth_value - forward_depth) <= max(
        0.5, _TARGET_RADIUS_M * 2.5
    )
    semantic_ok = semantic_value in target_semantic_ids
    return {
        "visible": bool(depth_ok and semantic_ok),
        "depth_ok": depth_ok,
        "semantic_ok": semantic_ok,
        "depth_m": depth_value,
        "target_forward_depth_m": forward_depth,
        "semantic_value": semantic_value,
        "semantic_target_ids": list(target_semantic_ids),
        "semantic_target_id": target_id,
        "semantic_mapping_available": bool(target_semantic_ids),
        "pixel_uv": [u, v],
        "usd_pose_error_m": usd_pose_error,
        "usd_forward_alignment_cosine": usd_forward_alignment,
        "fabric_pose_error_m": fabric_pose_error,
        "fabric_pose_stale": fabric_pose_error > _POSE_TOLERANCE_M,
        "intrinsics": [fx, fy, cx, cy],
        "measured_horizontal_fov_deg": measured_horizontal_fov,
        "measured_vertical_fov_deg": measured_vertical_fov,
    }


def _write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _target_manifest(targets: Sequence[Any]) -> dict[str, list[dict[str, Any]]]:
    """Preserve private target identity through native semantic authoring."""

    rows = [
        {
            "target_id": target.target_id,
            "position_w_m": list(target.position),
            "radius_m": _TARGET_RADIUS_M,
        }
        for target in targets
    ]
    if len({row["target_id"] for row in rows}) != len(rows):
        raise RuntimeError("native N1 targets must have unique target IDs")
    return {"targets": rows}


def _array_digest(value: Any, np: Any) -> str:
    array = value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
    array = np.ascontiguousarray(np.asarray(array))
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _evaluate_pose_differential_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    labels = tuple(str(row.get("pose_label", "")) for row in rows)
    pixels = tuple(int(row.get("target_instance_pixel_count", 0)) for row in rows)
    usd_ok = all(
        float(row.get("usd_pose_error_m", float("inf"))) <= _POSE_TOLERANCE_M
        and float(row.get("usd_forward_alignment_cosine", -1.0)) >= _FORWARD_ALIGNMENT_MIN
        for row in rows
    )
    semantic_switch = labels == ("A1", "B", "A2") and (
        pixels[0] > 0 and pixels[1] == 0 and pixels[2] > 0
    )
    semantic_hash_switch = (
        len(rows) == 3
        and rows[0].get("semantic_sha256") != rows[1].get("semantic_sha256")
        and rows[1].get("semantic_sha256") != rows[2].get("semantic_sha256")
    )
    return {
        "usd_pose_sequence_closed": usd_ok,
        "target_instance_pixel_sequence": list(pixels),
        "semantic_switch_matches_current_usd_pose": semantic_switch,
        "semantic_frame_hash_changes_at_both_transitions": semantic_hash_switch,
        "image_follows_current_usd_pose": bool(usd_ok and semantic_switch),
    }


def _visibility_stability_summary(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if not rows:
        raise RuntimeError("visibility stability summary requires at least one frame")
    profiles: dict[str, Any] = {}
    thresholds = (0.02, 0.05, 0.10)
    for profile_id in ("clear", "haze", "smoke"):
        contrasts = [
            float(row["visibility_profiles"][profile_id]["target_local_rgb_contrast"])
            for row in rows
        ]
        threshold_results: dict[str, Any] = {}
        for threshold in thresholds:
            passes = [contrast >= threshold for contrast in contrasts]
            windows = [
                all(passes[index : index + 3])
                for index in range(max(0, len(passes) - 2))
            ]
            threshold_results[f"{threshold:.2f}"] = {
                "passing_frame_count": sum(passes),
                "passing_frame_fraction": sum(passes) / len(passes),
                "three_frame_window_count": len(windows),
                "passing_three_frame_window_count": sum(windows),
                "passing_three_frame_window_fraction": (
                    sum(windows) / len(windows) if windows else None
                ),
            }
        profiles[profile_id] = {
            "contrast_minimum": min(contrasts),
            "contrast_mean": sum(contrasts) / len(contrasts),
            "contrast_maximum": max(contrasts),
            "threshold_results": threshold_results,
        }
    monotonic_count = sum(
        float(row["visibility_profiles"]["smoke"]["target_local_rgb_contrast"])
        < float(row["visibility_profiles"]["haze"]["target_local_rgb_contrast"])
        < float(row["visibility_profiles"]["clear"]["target_local_rgb_contrast"])
        for row in rows
    )
    return {
        "frame_count": len(rows),
        "positive_instance_frame_count": sum(
            int(row["target_instance_pixel_count"]) > 0 for row in rows
        ),
        "monotonic_profile_frame_count": monotonic_count,
        "profiles": profiles,
    }


def _pose_frame(
    *,
    stage: Any,
    camera: Any,
    sim: Any,
    camera_path: str,
    eye: tuple[float, float, float],
    look_at: tuple[float, float, float],
    pose_label: str,
    target_id: str,
    author_look_at: Any,
    usd_pose_closure: Any,
    camera_semantic_metadata: Any,
    minimum_rgb_contrast: float,
    np: Any,
) -> dict[str, Any]:
    author_look_at(stage, camera_path, eye=eye, target=look_at)
    sim.render()
    camera.update(0.0)
    closure = usd_pose_closure(
        stage,
        camera_path,
        expected_eye=eye,
        expected_target=look_at,
    )
    usd_pose_error = _finite(closure.get("position_error_m"), "USD camera pose error")
    usd_alignment = _finite(
        closure.get("forward_alignment_cosine"), "USD camera forward alignment"
    )
    fabric_position = camera.data.pos_w
    observed = (
        fabric_position.detach().cpu().numpy()
        if hasattr(fabric_position, "detach")
        else np.asarray(fabric_position)
    )
    observed = np.asarray(observed).reshape(-1, 3)
    if observed.shape[0] != 1:
        raise RuntimeError("pose probe camera ABI is not singleton")
    fabric_pose_error = float(np.linalg.norm(observed[0] - np.asarray(eye, dtype=np.float64)))
    metadata = camera_semantic_metadata(camera)
    target_semantic_ids = _semantic_target_ids(metadata, target_id)
    semantic = _image_2d(camera.data.output["semantic_segmentation"], np)
    target_pixels = int(np.isin(semantic, target_semantic_ids).sum())
    rgb = _image_rgb(camera.data.output["rgb"], np)
    depth = _image_2d(camera.data.output["distance_to_image_plane"], np)
    all_target_semantic_ids = frozenset(_semantic_target_ids(metadata))
    target_coordinates = np.argwhere(np.isin(semantic, target_semantic_ids))
    if target_coordinates.size:
        centre_row = int(round(float(target_coordinates[:, 0].mean())))
        centre_col = int(round(float(target_coordinates[:, 1].mean())))
        matched_pixels = [
            (int(row), int(col))
            for row, col in target_coordinates
            if abs(int(row) - centre_row) <= 2 and abs(int(col) - centre_col) <= 2
        ]
    else:
        centre_row = semantic.shape[0] // 2
        centre_col = semantic.shape[1] // 2
        matched_pixels = []
    from md_qd_swarm.runtime.atmosphere import apply_visibility_profile
    from md_qd_swarm.runtime.perception import local_target_rgb_contrast

    profile_evidence: dict[str, Any] = {}
    for profile_id in ("clear", "haze", "smoke"):
        atmospheric = apply_visibility_profile(
            rgb.tolist(),
            depth.tolist(),
            profile_id,
        )
        contrast = local_target_rgb_contrast(
            atmospheric.rgb_image,
            semantic.tolist(),
            matched_pixels,
            all_target_semantic_ids,
            centre_row=centre_row,
            centre_col=centre_col,
            pixel_radius=2,
        )
        profile_evidence[profile_id] = {
            **atmospheric.metadata(),
            "target_local_rgb_contrast": contrast,
            "passes_minimum_rgb_contrast": (
                bool(matched_pixels) and contrast >= minimum_rgb_contrast
            ),
            "rgb8": atmospheric.rgb_image if pose_label == "A1" else None,
        }
    return {
        "pose_label": pose_label,
        "eye_w_m": list(eye),
        "look_at_w_m": list(look_at),
        "usd_pose_error_m": usd_pose_error,
        "usd_forward_alignment_cosine": usd_alignment,
        "fabric_pose_error_m": fabric_pose_error,
        "fabric_pose_stale": fabric_pose_error > _POSE_TOLERANCE_M,
        "target_semantic_ids": list(target_semantic_ids),
        "target_instance_pixel_count": target_pixels,
        "minimum_rgb_contrast": minimum_rgb_contrast,
        "visibility_profiles": profile_evidence,
        "rgb_sha256": _array_digest(camera.data.output["rgb"], np),
        "depth_sha256": _array_digest(camera.data.output["distance_to_image_plane"], np),
        "semantic_sha256": _array_digest(
            camera.data.output["semantic_segmentation"], np
        ),
    }


def _run_pose_differential_probe(
    *,
    scan: Any,
    targets: Sequence[Any],
    query: Any,
    max_range: float,
    stage: Any,
    camera: Any,
    sim: Any,
    camera_path: str,
    author_look_at: Any,
    usd_pose_closure: Any,
    camera_semantic_metadata: Any,
    minimum_rgb_contrast: float,
    visibility_stability_frames: int,
    np: Any,
) -> dict[str, Any]:
    positions = [
        position
        for position in _lattice(scan.bounds, 2.0)
        if not any(_box_distance(position, box) < 0.75 for box in scan.protected_boxes)
    ]
    best_candidate_by_target: dict[
        str, tuple[float, Any, tuple[float, float, float]]
    ] = {}
    preferred_distance = min(5.0, max_range * 0.6)
    for target in targets:
        for position in positions:
            _direction, distance = _normalised_direction(position, target.position)
            if not 1.5 <= distance <= max_range:
                continue
            clear, _ray = _ray_clear(query, position, target.position, max_range)
            if clear:
                candidate = (abs(distance - preferred_distance), target, position)
                incumbent = best_candidate_by_target.get(target.target_id)
                if incumbent is None or candidate[0] < incumbent[0]:
                    best_candidate_by_target[target.target_id] = candidate
    candidates = sorted(
        best_candidate_by_target.values(),
        key=lambda item: (item[0], item[1].target_id),
    )
    if not candidates:
        raise RuntimeError("pose differential probe found no clear target/pose pair")
    rejected_candidates: list[dict[str, Any]] = []
    for _score, target, eye in candidates:
        direction, distance = _normalised_direction(eye, target.position)
        look_toward = tuple(float(value) for value in target.position)
        look_away = tuple(eye[axis] - direction[axis] for axis in range(3))

        # Warm up A once so the recorded A-B-A sequence tests pose changes,
        # not first-frame camera initialization.
        _pose_frame(
            stage=stage,
            camera=camera,
            sim=sim,
            camera_path=camera_path,
            eye=eye,
            look_at=look_toward,
            pose_label="warmup-A",
            target_id=target.target_id,
            author_look_at=author_look_at,
            usd_pose_closure=usd_pose_closure,
            camera_semantic_metadata=camera_semantic_metadata,
            minimum_rgb_contrast=minimum_rgb_contrast,
            np=np,
        )
        rows = []
        for label, look_at in (
            ("A1", look_toward),
            ("B", look_away),
            ("A2", look_toward),
        ):
            rows.append(
                _pose_frame(
                    stage=stage,
                    camera=camera,
                    sim=sim,
                    camera_path=camera_path,
                    eye=eye,
                    look_at=look_at,
                    pose_label=label,
                    target_id=target.target_id,
                    author_look_at=author_look_at,
                    usd_pose_closure=usd_pose_closure,
                    camera_semantic_metadata=camera_semantic_metadata,
                    minimum_rgb_contrast=minimum_rgb_contrast,
                    np=np,
                )
            )
        evaluation = _evaluate_pose_differential_rows(rows)
        if evaluation["image_follows_current_usd_pose"]:
            stability_rows = [
                _pose_frame(
                    stage=stage,
                    camera=camera,
                    sim=sim,
                    camera_path=camera_path,
                    eye=eye,
                    look_at=look_toward,
                    pose_label=f"stability-{index:02d}",
                    target_id=target.target_id,
                    author_look_at=author_look_at,
                    usd_pose_closure=usd_pose_closure,
                    camera_semantic_metadata=camera_semantic_metadata,
                    minimum_rgb_contrast=minimum_rgb_contrast,
                    np=np,
                )
                for index in range(visibility_stability_frames)
            ]
            return {
                "target_id": target.target_id,
                "target_position_w_m": list(target.position),
                "distance_m": distance,
                "candidate_attempt_count": len(rejected_candidates) + 1,
                "rejected_candidates": rejected_candidates,
                "observations": rows,
                "evaluation": evaluation,
                "visibility_stability_observations": stability_rows,
                "visibility_stability_summary": _visibility_stability_summary(
                    stability_rows
                ),
            }
        rejected_candidates.append(
            {
                "target_id": target.target_id,
                "eye_w_m": list(eye),
                "target_instance_pixel_counts": [
                    row["target_instance_pixel_count"] for row in rows
                ],
                "evaluation": evaluation,
            }
        )
    raise RuntimeError(
        "pose differential probe found ray-clear candidates but none passed "
        f"rendered A-B-A closure across {len(rejected_candidates)} targets"
    )


def _scan(args: argparse.Namespace) -> dict[str, Any]:
    from md_qd_swarm.citylite_adapter import (
        activate_local_isaaclab_source,
        author_camera_usd_look_at,
        camera_semantic_metadata,
        camera_usd_pose_closure_for_view,
        committed_source_state,
        compose_project_citylite_stage,
        extract_project_structural_aabbs,
        resolve_artifact_path,
        resolve_project_citylite_authority,
        spawn_collision_proxies,
        spawn_search_targets,
        validate_project_native_scan_binding,
    )

    args.output = resolve_artifact_path(args.output)
    horizontal_fov, vertical_fov = _resolve_fov_pair(
        args.horizontal_fov_deg,
        args.vertical_fov_deg,
        args.width,
        args.height,
    )
    resolution_steps = _resolution_steps(args.position_steps_m)
    vertical_intervals = _resolution_vertical_intervals(args.vertical_intervals)
    source_state = committed_source_state(Path(__file__))
    authority = resolve_project_citylite_authority(args.scene_contract)
    activate_local_isaaclab_source()
    from isaaclab.app import AppLauncher

    launcher = AppLauncher({"headless": bool(args.headless), "enable_cameras": True})
    app = launcher.app
    try:
        import isaaclab.sim as sim_utils
        import numpy as np
        import omni.usd
        from isaaclab.sensors import Camera, CameraCfg
        from omni.physx import get_physx_scene_query_interface
        from pxr import Gf, Usd, UsdGeom

        from md_qd_swarm.native_evidence import NativeGeometryScan, load_json, parse_native_manifest

        if args.max_render_checks <= 0:
            raise RuntimeError("max-render-checks must be positive")
        if args.width < 32 or args.height < 24:
            raise RuntimeError("camera resolution is too small")
        pitch_down = _finite(args.camera_pitch_deg, "camera-pitch-deg")
        max_range = _finite(args.recognition_range_m, "recognition-range-m")
        yaw_values = _yaw_values(args.yaw_step_deg)
        if not 0.0 <= pitch_down < 90.0 or max_range <= 0.0:
            raise RuntimeError("invalid camera geometry arguments")

        scan_payload = load_json(args.geometry)
        validate_project_native_scan_binding(scan_payload, authority)
        scan = NativeGeometryScan.from_payload(scan_payload)
        if args.manifest is None:
            raise RuntimeError(
                "native N1 requires one frozen private manifest; it never regenerates N0"
            )
        manifest_payload = load_json(args.manifest)
        all_targets = parse_native_manifest(scan, manifest_payload)
        targets, target_batch = _target_batch(
            all_targets, args.target_batch_start, args.target_batch_size
        )
        scenario_hash = manifest_payload["scenario_hash"]
        generation = manifest_payload.get("generation", {})
        seed = generation.get("seed", manifest_payload.get("seed"))
        print("native-n1-sweep: scan-loaded", flush=True)
        omni.usd.get_context().new_stage()
        stage, static_evidence = compose_project_citylite_stage(authority)
        print("native-n1-sweep: city-composed", flush=True)
        structural_aabbs = extract_project_structural_aabbs(stage, authority)
        proxy_paths = []
        if args.diagnostic_aabb_proxies:
            proxy_paths = spawn_collision_proxies(stage, structural_aabbs)
        manifest = _target_manifest(targets)
        sim_cfg = sim_utils.SimulationCfg(
            dt=1.0 / 60.0,
            device="cuda:0",
            enable_scene_query_support=True,
        )
        sim = sim_utils.SimulationContext(sim_cfg)
        print("native-n1-sweep: simulation-created", flush=True)
        target_paths = spawn_search_targets(sim_utils, manifest["targets"])
        camera_path = "/World/N1Camera"
        focal_length = 24.0
        camera_cfg = CameraCfg(
            prim_path=camera_path,
            offset=CameraCfg.OffsetCfg(
                pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention="world"
            ),
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=focal_length,
                horizontal_aperture=_aperture_for_fov(focal_length, horizontal_fov),
                vertical_aperture=_aperture_for_fov(focal_length, vertical_fov),
                clipping_range=(0.1, max(20.0, max_range + 2.0)),
            ),
            width=args.width,
            height=args.height,
            data_types=(
                ["rgb", "distance_to_image_plane", "semantic_segmentation"]
                if args.pose_differential_probe_only
                else ["distance_to_image_plane", "semantic_segmentation"]
            ),
            colorize_semantic_segmentation=False,
            depth_clipping_behavior="max",
            update_latest_camera_pose=True,
        )
        camera = Camera(camera_cfg)
        print("native-n1-sweep: camera-created", flush=True)
        sim.reset()
        print("native-n1-sweep: simulation-reset", flush=True)
        query = get_physx_scene_query_interface()
        if args.pose_differential_probe_only:
            probe = _run_pose_differential_probe(
                scan=scan,
                targets=targets,
                query=query,
                max_range=max_range,
                stage=stage,
                camera=camera,
                sim=sim,
                camera_path=camera_path,
                author_look_at=author_camera_usd_look_at,
                usd_pose_closure=camera_usd_pose_closure_for_view,
                camera_semantic_metadata=camera_semantic_metadata,
                minimum_rgb_contrast=args.minimum_rgb_contrast,
                visibility_stability_frames=args.visibility_stability_frames,
                np=np,
            )
            payload = {
                "schema": "md-qd-swarm.native-camera-pose-differential-probe.v1",
                **source_state,
                "formal": False,
                "benchmark_admission": "not-admitted",
                "scene_id": scan.scene_id,
                "scan_sha256": scan.scan_sha256,
                "scenario_hash": scenario_hash,
                "target_count": len(all_targets),
                "target_batch": target_batch,
                "seed": seed,
                "camera": {
                    "horizontal_fov_deg": horizontal_fov,
                    "vertical_fov_deg": vertical_fov,
                    "recognition_range_m": max_range,
                    "minimum_rgb_contrast": args.minimum_rgb_contrast,
                    "visibility_stability_frames": args.visibility_stability_frames,
                    "width": args.width,
                    "height": args.height,
                },
                "probe": probe,
                "static_scene_evidence": static_evidence,
                "collision_proxy_paths": list(proxy_paths),
                "target_prim_paths": list(target_paths),
            }
            _write(args.output, payload)
            print(f"native-n1-sweep: artifact-written={args.output}", flush=True)
            return payload
        rows: list[dict[str, Any]] = []
        observed_semantic_target_ids: set[int] = set()
        measured_fov: tuple[float, float] | None = None
        resolution_position_counts: dict[str, int] = {}
        resolution_viewpose_counts: dict[str, int] = {}
        resolution_viewpose_sha256: dict[str, str] = {}
        for resolution_id, spacing in resolution_steps.items():
            print(f"native-n1-sweep: resolution={resolution_id}", flush=True)
            positions = [
                position
                for position in _lattice(
                    scan.bounds,
                    spacing,
                    vertical_intervals=vertical_intervals[resolution_id],
                )
                if not any(_box_distance(position, box) < 0.75 for box in scan.protected_boxes)
            ]
            resolution_position_counts[resolution_id] = len(positions)
            resolution_viewpose_counts[resolution_id] = len(positions) * len(yaw_values)
            resolution_viewpose_sha256[resolution_id] = _viewpose_universe_sha256(
                positions, yaw_values, pitch_down
            )
            by_target: dict[str, list[dict[str, Any]]] = {
                target.target_id: [] for target in targets
            }
            for position_index, position in enumerate(positions):
                for target in targets:
                    target_position = target.position
                    direction, distance = _normalised_direction(position, target_position)
                    if distance > max_range or not _elevation_in_pitch_fov(
                        position, target_position, pitch_down, vertical_fov
                    ):
                        continue
                    for yaw_index, yaw_deg in enumerate(yaw_values):
                        if not _azimuth_in_yaw_fov(
                            position, target_position, yaw_deg, horizontal_fov
                        ):
                            continue
                        view_forward = _camera_forward_from_yaw_pitch(yaw_deg, pitch_down)
                        view_target = tuple(
                            position[axis] + view_forward[axis] for axis in range(3)
                        )
                        clear, ray = _ray_clear(query, position, target_position, max_range)
                        if not clear:
                            continue
                        by_target[target.target_id].append(
                            {
                                # This is a public ViewPose identity. Target IDs and
                                # target indices must not influence it.
                                "witness_id": (
                                    f"{resolution_id}-p{position_index:05d}-y{yaw_index:03d}"
                                ),
                                "position_w_m": list(position),
                                "target_distance_m": distance,
                                "raycast": ray,
                                "direction_w": list(direction),
                                "view_forward_w": list(view_forward),
                                "view_target_w_m": list(view_target),
                                "view_yaw_deg": yaw_deg,
                                "view_pitch_down_deg": pitch_down,
                            }
                        )
            for _target_index, target in enumerate(targets):
                candidates = by_target[target.target_id]
                checked = _bounded_witness_sample(candidates, args.max_render_checks)
                depth_witnesses: list[dict[str, Any]] = []
                for candidate in checked:
                    rendered = _render_check(
                        stage=stage,
                        camera=camera,
                        sim=sim,
                        target=target,
                        pose=tuple(candidate["position_w_m"]),
                        target_position=target.position,
                        view_target_position=tuple(candidate["view_target_w_m"]),
                        camera_path=camera_path,
                        author_look_at=author_camera_usd_look_at,
                        usd_pose_closure=camera_usd_pose_closure_for_view,
                        camera_semantic_metadata=camera_semantic_metadata,
                        expected_horizontal_fov_deg=horizontal_fov,
                        expected_vertical_fov_deg=vertical_fov,
                        width=args.width,
                        height=args.height,
                        pxr=type("PXR", (), {"Gf": Gf, "Usd": Usd, "UsdGeom": UsdGeom}),
                        np=np,
                    )
                    candidate["rendered_depth"] = rendered
                    rendered_fov = (
                        float(rendered["measured_horizontal_fov_deg"]),
                        float(rendered["measured_vertical_fov_deg"]),
                    )
                    if measured_fov is None:
                        measured_fov = rendered_fov
                    elif any(
                        abs(rendered_fov[index] - measured_fov[index]) > _FOV_TOLERANCE_DEG
                        for index in range(2)
                    ):
                        raise RuntimeError("camera FOV changed between rendered witnesses")
                    # Only a semantic pixel that passed the target predicate is
                    # an observation.  Metadata mappings describe possible IDs,
                    # but do not prove that a target pixel was rendered.
                    observed_semantic_id = _observed_semantic_id(rendered)
                    if observed_semantic_id is not None:
                        observed_semantic_target_ids.add(observed_semantic_id)
                    if rendered.get("visible"):
                        depth_witnesses.append(candidate)
                checked_ids = {candidate["witness_id"] for candidate in checked}
                render_unchecked_ids = [
                    candidate["witness_id"]
                    for candidate in candidates
                    if candidate["witness_id"] not in checked_ids
                ]
                render_rejected_ids = [
                    candidate["witness_id"]
                    for candidate in checked
                    if not candidate.get("rendered_depth", {}).get("visible", False)
                ]
                rows.append(
                    {
                        "resolution_id": resolution_id,
                        "target_id": target.target_id,
                        "raycast_candidate_count": len(candidates),
                        "render_checked_count": len(checked),
                        "render_complete": len(checked) == len(candidates),
                        "render_unchecked_witness_ids": render_unchecked_ids,
                        "render_rejected_witness_ids": render_rejected_ids,
                        "raycast_witness_ids": [
                            candidate["witness_id"] for candidate in candidates
                        ],
                        "rendered_depth_witness_ids": [
                            candidate["witness_id"] for candidate in depth_witnesses
                        ],
                        "witnesses": checked,
                    }
                )
        payload = {
            "schema": _SCHEMA,
            **source_state,
            "formal": False,
            "benchmark_admission": "not-admitted",
            "geometry_evidence_kind": "native-mesh-voxel-raycast-v1",
            "scene_id": scan.scene_id,
            "scan_sha256": scan.scan_sha256,
            "scenario_hash": scenario_hash,
            "target_count": len(all_targets),
            "seed": seed,
            "camera": {
                "pitch_down_deg": pitch_down,
                "yaw_step_deg": args.yaw_step_deg,
                "horizontal_fov_deg": horizontal_fov,
                "vertical_fov_deg": vertical_fov,
                "measured_horizontal_fov_deg": (
                    measured_fov[0] if measured_fov is not None else None
                ),
                "measured_vertical_fov_deg": (
                    measured_fov[1] if measured_fov is not None else None
                ),
                "recognition_range_m": max_range,
                "width": args.width,
                "height": args.height,
                "semantic_metadata": camera_semantic_metadata(camera),
                "semantic_target_ids": list(_semantic_target_ids(camera_semantic_metadata(camera))),
                "semantic_target_ids_observed": sorted(observed_semantic_target_ids),
            },
            "sampling": {
                "kind": "native-flight-volume-lattice-v2",
                "resolution_spacing_m": resolution_steps,
                "vertical_interval_counts": vertical_intervals,
                "yaw_values_deg": list(yaw_values),
                "pitch_mode": "fixed-episode-camera-mount",
                "protected_clearance_m": 0.75,
                "bounds_endpoint_inclusive": True,
                "resolution_position_counts": resolution_position_counts,
                "resolution_viewpose_counts": resolution_viewpose_counts,
                "resolution_viewpose_sha256": resolution_viewpose_sha256,
                "render_budget_per_target_resolution": args.max_render_checks,
                "target_batch": target_batch,
            },
            "stage_evidence": {
                "active_static_prim_count": static_evidence["active_static_prim_count"],
                "adapter_contract_sha256": authority.contract_sha256,
                "proxy_count": len(proxy_paths),
                "target_prim_count": len(target_paths),
                "formal_admission": False,
            },
            "resolutions": rows,
            "claim_boundary": {
                "native_geometry_scan": True,
                "native_collider_raycast": not args.diagnostic_aabb_proxies,
                "diagnostic_aabb_proxy_raycast": args.diagnostic_aabb_proxies,
                "rendered_depth_semantic_checked": True,
                "full_public_viewpose_universe": False,
                "target_independent_orientation": True,
                "formal_n1": False,
                "n2_n5": False,
            },
        }
        _write(args.output, payload)
        print(f"native-n1-sweep: artifact-written={args.output}", flush=True)
        return payload
    except Exception as exc:
        failure = {
            "schema": _SCHEMA,
            "status": "failed",
            "formal": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        try:
            _write(args.output, failure)
            print(f"native-n1-sweep: failure-written={args.output}", flush=True)
        except Exception as write_error:
            print(f"native-n1-sweep: failure-write-error={write_error}", flush=True)
        raise
    finally:
        # IsaacLab's SimulationContext must release callbacks/Fabric before
        # Kit closes.  Leaving the context alive can keep a headless Python
        # process running after the artifact has been written.
        try:
            simulation = locals().get("sim")
            if simulation is not None:
                print("native-n1-sweep: cleanup-callbacks", flush=True)
                simulation.clear_all_callbacks()
                print("native-n1-sweep: cleanup-instance", flush=True)
                simulation.clear_instance()
                print("native-n1-sweep: cleanup-instance-done", flush=True)
        except Exception as cleanup_error:
            print(f"native-n1-sweep: cleanup-error={cleanup_error}", flush=True)
        finally:
            print("native-n1-sweep: cleanup-app-close", flush=True)
            # Replicator may report a still-running workflow after the last
            # bounded render. Waiting for it here can deadlock headless Kit;
            # the diagnostic has already synchronously consumed its frames.
            app.close(wait_for_replicator=False)
            print("native-n1-sweep: cleanup-app-close-done", flush=True)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        # Reject aspect-inconsistent camera geometry before starting Isaac Kit.
        _resolve_fov_pair(
            args.horizontal_fov_deg,
            args.vertical_fov_deg,
            args.width,
            args.height,
        )
        _resolution_steps(args.position_steps_m)
        _resolution_vertical_intervals(args.vertical_intervals)
        payload = _scan(args)
        if args.pose_differential_probe_only:
            probe = payload.get("probe")
            evaluation = probe.get("evaluation") if isinstance(probe, Mapping) else None
            if not isinstance(evaluation, Mapping):
                raise RuntimeError("pose differential probe lacks evaluation")
            summary = {
                "status": "pose-differential-probed",
                "formal": False,
                "image_follows_current_usd_pose": bool(
                    evaluation.get("image_follows_current_usd_pose", False)
                ),
            }
        else:
            summary = {
                "status": "scanned",
                "formal": False,
                "rows": len(payload["resolutions"]),
            }
        print(json.dumps(summary))
        return 0
    except Exception as exc:
        failure = {
            "schema": _SCHEMA,
            "status": "failed",
            "formal": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        try:
            _write(args.output, failure)
        except Exception as write_error:
            print(json.dumps({"status": "failure-artifact-error", "error": str(write_error)}))
        print(json.dumps({"status": "failed", "error": str(exc)}))
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
