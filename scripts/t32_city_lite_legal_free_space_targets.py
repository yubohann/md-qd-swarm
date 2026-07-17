"""Deterministic evaluator-only City-Lite opportunity-pressure target sampler.

This module deliberately has no SimulationApp/Kit dependency.  It composes the
current final City-Lite USD through the no-app OpenUSD bootstrap, samples only
from its collision/structural free space, and returns evaluator-only target
coordinates plus a coordinate-free audit.  V4 historical artifacts used an
initial planned default tube.  V5 samples against a source-bound, target-free,
actual U0..U500 default root-pose trace, because a replanning default is not
faithfully represented by its first straight-line assignment.  Each retained
target must still have both a collision-clear confirmation witness and a
non-default public sensor witness.  This makes discovery, approach,
confirmation, and rejoin behaviour observable instead of awarding the fixed
default for merely passing nearby.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

import derive_t32_rivermark_city_lite as city_lite
import supervise_t32_target_free_reference as supervision


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl.camera_semantic_discovery import (  # noqa: E402
    SCHEMA as CAMERA_SEMANTIC_DISCOVERY_SCHEMA,
    CameraIntrinsics,
    CameraPose,
    camera_forward_yaw_deg,
    project_hidden_target,
)
from method.t32_qd_rl.camera_viewpoint_route import (  # noqa: E402
    SCHEMA as CAMERA_VIEWPOINT_ROUTE_SCHEMA,
    camera_xyz_from_body_view_pose,
    validate_viewpoint_route_contract,
)
from method.t32_qd_rl.camera_viewpoint_plan import (  # noqa: E402
    ROLE_FIXED_DEFAULT,
    ROLE_OFF_DEFAULT_SURVEY,
    validate_fleet_viewpoint_plan,
)
from method.t32_qd_rl.camera_viewpoint_coverage import (  # noqa: E402
    PublicCameraViewpointCoverageContract,
)

RUNNER = ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"
TARGET_VISIBILITY_SOURCE = ROOT / "scripts" / "run_s4_s5_e8_city_hidden_target_discovery_smoke.py"
# Keep V4 readable for immutable historical evidence.  New V5 bundles must
# explicitly request the actual-default-trace path below and are never silently
# downgraded to the old planned-line approximation.
VERSION = "city_lite_opportunity_visibility_pressure_v4"
# V6 changes only the target-condition allocator.  It retains the V5
# evaluator-only, actual-default-trace exclusion but no longer falsely treats
# an empty legal bin as a reason to abandon an otherwise valid target
# condition.
ACTUAL_TRACE_VERSION = "city_lite_opportunity_visibility_pressure_v6"
ACTUAL_TRACE_SCHEMA = "md_qd_swarm_t32_city_lite_target_free_default_reference_trace_v1"
ACTUAL_CAMERA_TRACE_SCHEMA = "md_qd_swarm_t32_target_free_actual_tiled_camera_trace_v1"
TARGET_COUNT = 32
MIN_3D_SEPARATION_M = 3.0
# ``G0D`` is an explicitly named, action-agnostic stress-task geometry.  It
# keeps the historical G0/G1 generators byte-for-byte compatible while using
# the full *target* confirmation-safe altitude range (not the much narrower
# vertical-standoff range) and a quota-constrained farthest-point selector.
# The value is chosen before any G0D outcome exists; the CPU acceptance smoke
# below is its only admissibility test.
SPARSE_3D_STRESS_PROFILE = "G0D"
SPARSE_3D_STRESS_MIN_3D_SEPARATION_M = 9.0
SPARSE_3D_STRESS_POOL_RESERVE_PER_BIN = 24
# A bin is screened until it has its desired occupancy plus this fixed reserve,
# or until the legacy 6000-attempt limit is exhausted.  The reserve makes
# quota redistribution possible without using hidden outcomes or adapting an
# observed opportunity result.
FEASIBILITY_POOL_ATTEMPTS_PER_BIN = 6000
FEASIBILITY_POOL_RESERVE_PER_BIN = 8
_OBSTACLE_CACHE: dict[str, tuple[list[dict[str, Any]], dict[str, Any]]] = {}


class TargetGeometryError(ValueError):
    """Raised when the source-bound free-space contract cannot be satisfied."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise TargetGeometryError(f"missing source-bound target sampler input: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _parser_defaults() -> dict[str, Any]:
    """Extract live safety defaults from the current argparse source, no Kit import."""

    required = {
        "--public-path-clearance-m",
        "--local-safety-clearance-m",
        "--route-graph-clearance-m",
        "--obstacle-clearance-m",
        "--trajectory-segment-clearance-m",
        "--target-confirmation-standoff-xy-m",
        "--target-confirmation-standoff-z-m",
        "--target-confirmation-radius-m",
        "--target-confirmation-z-radius-m",
        "--detection-range-m",
        "--vertical-fov-min-deg",
        "--vertical-fov-max-deg",
    }
    source = RUNNER.read_text(encoding="utf-8-sig")
    tree = ast.parse(source, filename=str(RUNNER))
    values: dict[str, Any] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Attribute) or node.func.attr != "add_argument":
            continue
        flags = {
            value.value
            for value in node.args
            if isinstance(value, ast.Constant) and isinstance(value.value, str) and value.value.startswith("--")
        }
        matched = flags.intersection(required)
        if not matched:
            continue
        default_node = next((item.value for item in node.keywords if item.arg == "default"), None)
        if default_node is None:
            continue
        try:
            default = ast.literal_eval(default_node)
        except (TypeError, ValueError) as exc:
            raise TargetGeometryError(f"current runner default for {sorted(matched)} is not literal") from exc
        for flag in matched:
            values[flag] = float(default)
    missing = sorted(required.difference(values))
    if missing:
        raise TargetGeometryError(f"current runner parser lacks target-safety defaults: {missing}")
    route_clearance = max(
        values["--public-path-clearance-m"],
        values["--local-safety-clearance-m"],
        values["--route-graph-clearance-m"],
        values["--obstacle-clearance-m"],
        values["--trajectory-segment-clearance-m"],
    )
    return {
        "runner_parser": _binding(RUNNER),
        "defaults_m": {flag.removeprefix("--").removesuffix("-m"): value for flag, value in sorted(values.items())},
        "route_clearance_m": route_clearance,
        "target_inflation_xy_m": route_clearance + values["--target-confirmation-standoff-xy-m"],
        "target_inflation_z_m": route_clearance + values["--target-confirmation-standoff-z-m"],
        "confirmation_radius_m": values["--target-confirmation-radius-m"],
        "confirmation_z_radius_m": values["--target-confirmation-z-radius-m"],
        "detection_range_m": values["--detection-range-m"],
        "vertical_fov_min_deg": values["--vertical-fov-min-deg"],
        "vertical_fov_max_deg": values["--vertical-fov-max-deg"],
    }


def _is_ground_like(path: str) -> bool:
    lowered = path.lower()
    return any(token in lowered for token in (
        "ground", "terrain", "road", "street", "asphalt", "sidewalk", "crosswalk", "lane", "curb", "foundation", "landscape", "grass",
    ))


def _is_helper(path: str) -> bool:
    lowered = path.lower()
    return (
        path.startswith("/World/Mission")
        or path.startswith("/World/Drones")
        or path.startswith("/World/Lights")
        or path.startswith("/Render")
        or any(token in lowered for token in ("targetmarker", "target_marker", "debug", "lamppost", "lamp_post", "cylinderlight", "rectlight", "disklight", "telephone_wire"))
    )


def _is_structural(path: str) -> bool:
    lowered = path.lower()
    return path.startswith("/World/CityTaskObstacles") or any(
        token in lowered for token in ("building", "facade", "wall", "tower", "roof", "structure", "block", "garage", "shed")
    )


def _collision_enabled(prim: Any) -> bool:
    try:
        if "PhysicsCollisionAPI" in {str(schema) for schema in prim.GetAppliedSchemas()}:
            return True
    except Exception:
        pass
    attr = prim.GetAttribute("physics:collisionEnabled")
    if attr and attr.HasAuthoredValueOpinion():
        try:
            return bool(attr.Get())
        except Exception:
            return True
    return False


def _intersects_volume(box: dict[str, Any], volume: tuple[float, float, float, float, float, float]) -> bool:
    xmin, xmax, ymin, ymax, zmin, zmax = volume
    mn, mx = box["min"], box["max"]
    return not (
        float(mx[0]) < xmin or float(mn[0]) > xmax or float(mx[1]) < ymin or float(mn[1]) > ymax
        or float(mx[2]) < zmin or float(mn[2]) > zmax
    )


def _obstacle_boxes(*, final_usd: Path, geometry: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return conservative collision + structural visual AABBs at flight height."""

    cache_key = _canonical({"final_usd": _binding(final_usd), "formal_scoring_volume_m": geometry["formal_scoring_volume_m"], "flight_envelope_m": geometry["flight_envelope_m"]})
    cached = _OBSTACLE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    Usd, Sdf, _, bootstrap = city_lite._bootstrap_pxr()
    UsdGeom = importlib.import_module("pxr.UsdGeom")
    stage = Usd.Stage.Open(str(final_usd), Usd.Stage.LoadNone)
    if stage is None:
        raise TargetGeometryError(f"final City-Lite USD cannot compose: {final_usd}")
    flight_min, flight_max = (float(value) for value in geometry["flight_envelope_m"])
    volume_raw = [float(value) for value in geometry["formal_scoring_volume_m"]]
    if len(volume_raw) != 6:
        raise TargetGeometryError("formal scoring volume must be XYZ min/max")
    volume = (volume_raw[0], volume_raw[1], volume_raw[2], volume_raw[3], flight_min - 2.0, flight_max + 2.0)
    purposes = [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy]
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), purposes, useExtentsHint=True)
    all_prims = [prim for prim in stage.Traverse() if prim.IsActive()]
    collision_paths = {str(prim.GetPath()) for prim in all_prims if _collision_enabled(prim)}
    collision_ancestors: set[str] = set()
    for path in collision_paths:
        parent = Sdf.Path(path).GetParentPath()
        while parent and parent != Sdf.Path.absoluteRootPath:
            text = str(parent)
            if text in collision_paths:
                collision_ancestors.add(text)
            parent = parent.GetParentPath()
    boxes: list[dict[str, Any]] = []
    collision_count = structural_count = 0
    for prim in all_prims:
        if not prim.IsA(UsdGeom.Boundable):
            continue
        path = str(prim.GetPath())
        collision = path in collision_paths and path not in collision_ancestors
        structural = _is_structural(path)
        if not (collision or structural) or _is_ground_like(path) or _is_helper(path):
            continue
        try:
            aligned = cache.ComputeWorldBound(prim).ComputeAlignedBox()
            if aligned.IsEmpty():
                continue
            mn, mx = aligned.GetMin(), aligned.GetMax()
            box = {"path": path, "min": [float(mn[0]), float(mn[1]), float(mn[2])], "max": [float(mx[0]), float(mx[1]), float(mx[2])]}
            if not _intersects_volume(box, volume):
                continue
            if collision:
                collision_count += 1
            if structural:
                structural_count += 1
            boxes.append(box)
        except Exception as exc:
            raise TargetGeometryError(f"cannot compute source-bound obstacle box for {path}: {exc!r}") from exc
    unique = { _canonical({"min": row["min"], "max": row["max"]}): row for row in boxes }
    boxes = [unique[key] for key in sorted(unique)]
    if not boxes:
        raise TargetGeometryError("City-Lite free-space sampler found no collision/structural obstacle geometry")
    result = boxes, {
        "final_usd": _binding(final_usd),
        "no_app_usd_bootstrap": bootstrap,
        "collision_or_structural_box_count": len(boxes),
        "collision_leaf_box_count": collision_count,
        "structural_visual_box_count": structural_count,
        "obstacle_box_geometry_sha256": _canonical([{"min": row["min"], "max": row["max"]} for row in boxes]),
    }
    _OBSTACLE_CACHE[cache_key] = result
    return result


def _inside_inflated(point: tuple[float, float, float], box: dict[str, Any], *, xy: float, z: float) -> bool:
    mn, mx = box["min"], box["max"]
    return (
        float(mn[0]) - xy <= point[0] <= float(mx[0]) + xy
        and float(mn[1]) - xy <= point[1] <= float(mx[1]) + xy
        and float(mn[2]) - z <= point[2] <= float(mx[2]) + z
    )


def _segment_hits_inflated(start: tuple[float, float, float], end: tuple[float, float, float], box: dict[str, Any], *, xy: float, z: float) -> bool:
    """Slab test against an XY/Z-asymmetrically inflated AABB."""

    mn = (float(box["min"][0]) - xy, float(box["min"][1]) - xy, float(box["min"][2]) - z)
    mx = (float(box["max"][0]) + xy, float(box["max"][1]) + xy, float(box["max"][2]) + z)
    low, high = 0.0, 1.0
    for axis in range(3):
        delta = end[axis] - start[axis]
        if abs(delta) < 1.0e-12:
            if not mn[axis] <= start[axis] <= mx[axis]:
                return False
            continue
        left = (mn[axis] - start[axis]) / delta
        right = (mx[axis] - start[axis]) / delta
        low, high = max(low, min(left, right)), min(high, max(left, right))
        if low > high:
            return False
    return True


def _clear(point: tuple[float, float, float], boxes: list[dict[str, Any]], *, xy: float, z: float) -> bool:
    return not any(_inside_inflated(point, box, xy=xy, z=z) for box in boxes)


def _confirmation_witness(
    point: tuple[float, float, float],
    *,
    boxes: list[dict[str, Any]],
    geometry: dict[str, Any],
    clearance_xy: float,
    clearance_z: float,
    standoff_xy: float,
    standoff_z: float,
    confirmation_radius_m: float,
    confirmation_z_radius_m: float,
    allow_static_target_outside_command_envelope: bool,
) -> tuple[float, float, float] | None:
    xmin, xmax, ymin, ymax, _, _ = (float(value) for value in geometry["formal_scoring_volume_m"])
    zmin, zmax = (float(value) for value in geometry["flight_command_envelope_m"])
    if allow_static_target_outside_command_envelope:
        witness_z = min(zmax, max(zmin, point[2]))
        offsets = (
            (standoff_xy, 0.0, witness_z - point[2]),
            (-standoff_xy, 0.0, witness_z - point[2]),
            (0.0, standoff_xy, witness_z - point[2]),
            (0.0, -standoff_xy, witness_z - point[2]),
        )
    else:
        offsets = (
            (standoff_xy, 0.0, 0.0),
            (-standoff_xy, 0.0, 0.0),
            (0.0, standoff_xy, 0.0),
            (0.0, -standoff_xy, 0.0),
            (0.0, 0.0, standoff_z),
            (0.0, 0.0, -standoff_z),
        )
    for dx, dy, dz in offsets:
        witness = (point[0] + dx, point[1] + dy, point[2] + dz)
        if not (xmin <= witness[0] <= xmax and ymin <= witness[1] <= ymax and zmin <= witness[2] <= zmax):
            continue
        if math.hypot(dx, dy) > float(confirmation_radius_m) or abs(dz) > float(confirmation_z_radius_m):
            continue
        if not _clear(witness, boxes, xy=clearance_xy, z=clearance_z):
            continue
        if any(_segment_hits_inflated(point, witness, box, xy=clearance_xy, z=clearance_z) for box in boxes):
            continue
        return witness
    return None


def _distance3(left: tuple[float, float, float], right: tuple[float, float, float]) -> float:
    return math.sqrt(sum((left[axis] - right[axis]) ** 2 for axis in range(3)))


def _point_segment_distance(point: tuple[float, float, float], left: tuple[float, float, float], right: tuple[float, float, float]) -> float:
    delta = tuple(right[index] - left[index] for index in range(3))
    squared = sum(value * value for value in delta)
    if squared <= 1.0e-12:
        return _distance3(point, left)
    scale = max(0.0, min(1.0, sum((point[index] - left[index]) * delta[index] for index in range(3)) / squared))
    nearest = tuple(left[index] + scale * delta[index] for index in range(3))
    return _distance3(point, nearest)


def _route_distance(point: tuple[float, float, float], route: list[list[float]]) -> float:
    return min(_point_segment_distance(point, tuple(route[index]), tuple(route[index + 1])) for index in range(len(route) - 1))


def _sensor_visible_from_pose(
    sensor_xyz: tuple[float, float, float],
    target_xyz: tuple[float, float, float],
    *,
    boxes: list[dict[str, Any]],
    detection_range_m: float,
    vertical_fov_min_deg: float,
    vertical_fov_max_deg: float,
    line_of_sight_clearance_m: float,
) -> bool:
    """Evaluator-only range/FOV/LoS target visibility model.

    The live runner currently uses this geometric sensor proxy for target
    discovery.  It is deliberately distinct from LiDAR obstacle mapping: no
    target coordinate is available to the policy until this proxy fires.
    """

    if _distance3(sensor_xyz, target_xyz) > float(detection_range_m):
        return False
    dx = float(target_xyz[0] - sensor_xyz[0])
    dy = float(target_xyz[1] - sensor_xyz[1])
    dz = float(target_xyz[2] - sensor_xyz[2])
    horizontal = math.hypot(dx, dy)
    vertical_deg = math.degrees(math.atan2(dz, max(1.0e-6, horizontal)))
    if not float(vertical_fov_min_deg) <= vertical_deg <= float(vertical_fov_max_deg):
        return False
    return not any(
        _segment_hits_inflated(
            sensor_xyz,
            target_xyz,
            box,
            xy=float(line_of_sight_clearance_m),
            z=float(line_of_sight_clearance_m),
        )
        for box in boxes
    )


def _camera_frustum_visible_from_pose(
    camera: CameraPose,
    intrinsics: CameraIntrinsics,
    target_xyz: tuple[float, float, float],
    *,
    boxes: list[dict[str, Any]],
    maximum_depth_m: float,
    line_of_sight_clearance_m: float,
) -> bool:
    """Evaluate the v2 geometric precondition for one real camera pose.

    This is intentionally called a *frustum* witness, not semantic detection:
    CPU target generation has no renderer and therefore cannot manufacture a
    semantic-pixel claim.  The live U10/U50 evaluator subsequently requires
    rendered class pixels, matching depth and continuous camera frames.  It
    does, however, use the actual TiledCamera pose/quaternion/intrinsics and
    City-Lite occluders, never the retired 360-degree range proxy.
    """

    projection = project_hidden_target(
        camera=camera,
        intrinsics=intrinsics,
        target_xyz_w=target_xyz,
        max_depth_m=float(maximum_depth_m),
    )
    if not projection.visible_frustum:
        return False
    return not any(
        _segment_hits_inflated(
            camera.xyz_w,
            target_xyz,
            box,
            xy=float(line_of_sight_clearance_m),
            z=float(line_of_sight_clearance_m),
        )
        for box in boxes
    )


def _yaw_camera_pose(
    *,
    body_xyz_w: tuple[float, float, float],
    yaw_deg: float,
    mount_offset_m: tuple[float, float, float] = (0.12, 0.0, 0.04),
) -> CameraPose:
    """Create a public route-heading camera pose for a static witness grid.

    The candidate heading comes only from a predeclared finite heading lattice;
    it is never steered toward a hidden target.  The mounting offset exactly
    matches the TiledCamera configuration in ``s4_s5_city_rescue_sensor_mounts``.
    """

    yaw = math.radians(float(yaw_deg))
    half = yaw * 0.5
    quaternion = (math.cos(half), 0.0, 0.0, math.sin(half))
    ox, oy, oz = mount_offset_m
    position = (
        float(body_xyz_w[0]) + math.cos(yaw) * ox - math.sin(yaw) * oy,
        float(body_xyz_w[1]) + math.sin(yaw) * ox + math.cos(yaw) * oy,
        float(body_xyz_w[2]) + oz,
    )
    return CameraPose.from_values(xyz_w=position, quat_w_world=quaternion)


PUBLIC_CAMERA_WITNESS_HEADINGS_DEG = tuple(float(index * 45) for index in range(8))


CAMERA_VIEWPOINT_ROUTE_PLAN_SCHEMA = "md_qd_swarm_t32_camera_semantic_viewpoint_route_plan_v1"


def _contains_forbidden_viewpoint_token(value: Any) -> bool:
    if isinstance(value, dict):
        return any(
            any(
                token in str(key).lower()
                for token in (
                    "target_coordinate",
                    "target_xyz",
                    "evaluator_outcome",
                    "confirmed_result",
                    "realized_return",
                )
            )
            or _contains_forbidden_viewpoint_token(item)
            for key, item in value.items()
        )
    if isinstance(value, list):
        return any(_contains_forbidden_viewpoint_token(item) for item in value)
    return False


def _load_pre_registered_viewpoint_camera_routes(
    *,
    plan_path: Path,
) -> tuple[list[list[CameraPose]], dict[str, Any]]:
    """Load an all-public off-default survey route before target sampling.

    The plan is fixed before the evaluator samples targets.  Each entry must
    be a valid v3 ViewPose sequence; the loader rejects target/outcome tokens
    so the sampler cannot quietly choose a view direction from a manifest it
    is about to create.
    """

    plan_path = plan_path.resolve()
    if not plan_path.is_file():
        raise TargetGeometryError(f"missing pre-registered viewpoint route plan: {plan_path}")
    try:
        raw = json.loads(plan_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TargetGeometryError("pre-registered viewpoint route plan is unreadable") from exc
    if not isinstance(raw, dict) or str(raw.get("schema") or "") != CAMERA_VIEWPOINT_ROUTE_PLAN_SCHEMA:
        raise TargetGeometryError("wrong pre-registered viewpoint route plan schema")
    routes_raw = list(raw.get("viewpoint_routes") or [])
    if len(routes_raw) != 8 or _contains_forbidden_viewpoint_token(routes_raw):
        raise TargetGeometryError("viewpoint route plan must contain eight public-only target-free routes")
    canonical_rows: list[dict[str, Any]] = []
    camera_routes: list[list[CameraPose]] = []
    seen_agents: set[int] = set()
    for row in routes_raw:
        if not isinstance(row, dict):
            raise TargetGeometryError("viewpoint route entry is malformed")
        agent_id = int(row.get("agent_id", -1))
        contract = dict(row.get("public_route_contract") or {})
        if agent_id in seen_agents or not 0 <= agent_id < 8:
            raise TargetGeometryError("viewpoint route plan agent ids must be unique 0..7")
        seen_agents.add(agent_id)
        if str(contract.get("camera_viewpoint_route_schema") or "") != CAMERA_VIEWPOINT_ROUTE_SCHEMA:
            raise TargetGeometryError("viewpoint route plan lacks v3 camera route schema")
        validated = validate_viewpoint_route_contract(contract, required=True)
        if not bool(validated.get("valid", False)):
            raise TargetGeometryError(f"invalid pre-registered viewpoint route: {validated.get('reason')}")
        camera_routes.append(
            [
                _yaw_camera_pose(
                    body_xyz_w=tuple(float(value) for value in pose["xyz_m"][:3]),
                    yaw_deg=float(pose["yaw_deg"]),
                )
                for pose in list(contract.get("proposal_view_poses") or [])
            ]
        )
        canonical_rows.append(
            {
                "agent_id": agent_id,
                "proposal_viewpoint_route_hash": str(contract.get("proposal_viewpoint_route_hash") or ""),
                "proposal_yaw_schedule_hash": str(contract.get("proposal_yaw_schedule_hash") or ""),
                "viewpoint_coverage_id": str(contract.get("viewpoint_coverage_id") or ""),
            }
        )
    if seen_agents != set(range(8)) or any(not route for route in camera_routes):
        raise TargetGeometryError("viewpoint route plan contains an empty or missing agent route")
    digest = hashlib.sha256(
        json.dumps(canonical_rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if str(raw.get("viewpoint_routes_sha256") or "") != digest:
        raise TargetGeometryError("viewpoint route plan hash mismatch")
    return camera_routes, {
        "schema": CAMERA_VIEWPOINT_ROUTE_PLAN_SCHEMA,
        "path": str(plan_path),
        "sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        "viewpoint_routes_sha256": digest,
        "agent_count": 8,
        "target_coordinates_or_outcomes_consumed": False,
    }


def _load_unified_camera_viewpoint_route_plan(
    *,
    plan_path: Path,
) -> tuple[
    list[list[list[float]]],
    list[list[CameraPose]],
    list[list[CameraPose]],
    list[CameraIntrinsics],
    float,
    dict[str, Any],
]:
    """Load the v3 default/survey plan before sampling hidden targets.

    The old G0D path coupled a target-free *executed* default trace with an
    independently authored opportunity witness.  That still left two route
    semantic objects.  The new plan contains both roles as the same strict
    ViewPose contracts, and carries the exact calibration-derived intrinsics
    used to screen them.  This loader does not read target data or outcomes.
    """

    plan_path = plan_path.resolve()
    raw, binding = _bound_json(plan_path, label="unified camera viewpoint route plan")
    try:
        normalized = validate_fleet_viewpoint_plan(raw)
        coverage = PublicCameraViewpointCoverageContract.from_mapping(
            dict(normalized.get("camera_viewpoint_coverage_contract") or {})
        )
    except (ValueError, TypeError, KeyError) as exc:
        raise TargetGeometryError("unified camera viewpoint route plan is invalid") from exc

    def materialize(role: str) -> tuple[list[list[list[float]]], list[list[CameraPose]]]:
        root_routes: list[list[list[float]]] = []
        camera_routes: list[list[CameraPose]] = []
        for expected_agent, row in enumerate(list(dict(normalized["roles"])[role])):
            if int(row.get("agent_id", -1)) != expected_agent:
                raise TargetGeometryError("unified camera viewpoint plan agent ordering drifted")
            contract = dict(row.get("public_route_contract") or {})
            poses = list(contract.get("proposal_view_poses") or [])
            if not poses:
                raise TargetGeometryError("unified camera viewpoint plan contains an empty route")
            root_route: list[list[float]] = []
            camera_route: list[CameraPose] = []
            for pose in poses:
                try:
                    root_xyz = [float(value) for value in list(pose["xyz_m"])[:3]]
                    camera_xyz = [float(value) for value in list(pose["camera_xyz_m"])[:3]]
                    yaw = float(pose.get("camera_yaw_deg", pose["yaw_deg"]))
                except (KeyError, TypeError, ValueError) as exc:
                    raise TargetGeometryError("unified camera viewpoint plan has a malformed ViewPose") from exc
                if len(root_xyz) != 3 or len(camera_xyz) != 3:
                    raise TargetGeometryError("unified camera viewpoint plan ViewPose has wrong coordinate length")
                root_route.append(root_xyz)
                half = math.radians(yaw) * 0.5
                camera_route.append(
                    CameraPose.from_values(
                        xyz_w=camera_xyz,
                        quat_w_world=(math.cos(half), 0.0, 0.0, math.sin(half)),
                    )
                )
            root_routes.append(root_route)
            camera_routes.append(camera_route)
        if len(root_routes) != 8 or len(camera_routes) != 8:
            raise TargetGeometryError("unified camera viewpoint plan must have eight role routes")
        return root_routes, camera_routes

    def sweep(
        *,
        root_routes: list[list[list[float]]],
        camera_routes: list[list[CameraPose]],
    ) -> list[list[CameraPose]]:
        """Sample the same public camera path the controller will traverse.

        Each transition holds the next bound ViewPose optical heading while it
        approaches that pose.  This matches the runner's per-pose yaw command
        and deliberately excludes targets visible on a default transit, not
        merely targets visible after reaching an endpoint.
        """

        starts = list(normalized["agent_start_xyz"])
        sampled: list[list[CameraPose]] = []
        spacing_m = 0.5
        for agent_id, (route, cameras) in enumerate(zip(root_routes, camera_routes)):
            if not route or not cameras:
                raise TargetGeometryError("unified camera viewpoint route has no sweep source")
            first_yaw = float(camera_forward_yaw_deg(cameras[0]))
            initial_body_yaw = first_yaw - float(coverage.camera_optical_yaw_offset_deg)
            initial_camera_xyz = camera_xyz_from_body_view_pose(
                body_xyz_m=starts[agent_id],
                yaw_deg=initial_body_yaw,
                camera_mount_offset_body_m=coverage.camera_mount_offset_body_m,
            )
            previous = CameraPose.from_values(
                xyz_w=initial_camera_xyz,
                quat_w_world=cameras[0].quat_w_world,
            )
            agent_samples: list[CameraPose] = []
            for destination in cameras:
                distance = _distance3(previous.xyz_w, destination.xyz_w)
                steps = max(1, int(math.ceil(distance / spacing_m)))
                for step in range(steps + 1):
                    fraction = float(step) / float(steps)
                    xyz = tuple(
                        previous.xyz_w[axis]
                        + fraction * (destination.xyz_w[axis] - previous.xyz_w[axis])
                        for axis in range(3)
                    )
                    agent_samples.append(
                        CameraPose.from_values(
                            xyz_w=xyz,
                            quat_w_world=destination.quat_w_world,
                        )
                    )
                previous = destination
            sampled.append(agent_samples)
        return sampled

    default_root_routes, default_camera_routes = materialize(ROLE_FIXED_DEFAULT)
    _, survey_camera_routes = materialize(ROLE_OFF_DEFAULT_SURVEY)
    default_camera_sweeps = sweep(
        root_routes=default_root_routes, camera_routes=default_camera_routes
    )
    intrinsics = [coverage.intrinsics for _ in range(8)]
    audit = {
        "path": str(plan_path),
        "sha256": str(binding["sha256"]),
        "fleet_viewpoint_plan_sha256": str(normalized["fleet_viewpoint_plan_sha256"]),
        "role_hashes": dict(normalized["role_hashes"]),
        "camera_viewpoint_coverage_contract_hash": coverage.contract_hash,
        "camera_viewpoint_coverage_calibration_sha256": str(coverage.calibration_sha256),
        "agent_start_xyz_sha256": str(raw.get("agent_start_xyz_sha256") or ""),
        "camera_viewpoint_sweep_sampling_spacing_m": 0.5,
        "camera_viewpoint_default_sweep_pose_count_by_agent": [
            int(len(route)) for route in default_camera_sweeps
        ],
        "agent_count": 8,
        "target_coordinates_or_outcomes_consumed": False,
    }
    return (
        default_root_routes,
        default_camera_sweeps,
        survey_camera_routes,
        intrinsics,
        float(coverage.maximum_depth_m),
        audit,
    )


def _nondefault_bound_viewpoint_camera_witness_count(
    point: tuple[float, float, float],
    *,
    camera_routes: list[list[CameraPose]],
    intrinsics: CameraIntrinsics,
    maximum_depth_m: float,
    boxes: list[dict[str, Any]],
    line_of_sight_clearance_m: float,
    max_count: int | None = None,
) -> int:
    """Count target visibility from actual pre-registered v3 view poses only."""

    count = 0
    for route in camera_routes:
        for camera in route:
            if _camera_frustum_visible_from_pose(
                camera,
                intrinsics,
                point,
                boxes=boxes,
                maximum_depth_m=float(maximum_depth_m),
                line_of_sight_clearance_m=float(line_of_sight_clearance_m),
            ):
                count += 1
                if max_count is not None and count >= int(max_count):
                    return count
    return count


def _nondefault_public_camera_frustum_witness_count(
    point: tuple[float, float, float],
    *,
    public_sensor_poses: list[tuple[float, float, float]],
    reference_routes: list[list[list[float]]],
    intrinsics: CameraIntrinsics,
    maximum_depth_m: float,
    boxes: list[dict[str, Any]],
    line_of_sight_clearance_m: float,
    max_count: int | None = None,
) -> int:
    """Count static, non-default public camera witnesses for G0D.

    A witness is a public grid position and one of eight fixed route headings.
    Because neither position nor heading is fitted after observing returns, it
    proves only that a non-default public view is geometrically available.  It
    does not expose a target or turn the CPU sampler into a visual detector.
    """

    reference_pose_keys = {
        tuple(int(round(float(value) * 1000.0)) for value in pose[:3])
        for route in reference_routes
        for pose in route
    }
    count = 0
    for body_pose in public_sensor_poses:
        body_key = tuple(int(round(float(value) * 1000.0)) for value in body_pose)
        if body_key in reference_pose_keys:
            continue
        for heading_deg in PUBLIC_CAMERA_WITNESS_HEADINGS_DEG:
            if _camera_frustum_visible_from_pose(
                _yaw_camera_pose(body_xyz_w=body_pose, yaw_deg=heading_deg),
                intrinsics,
                point,
                boxes=boxes,
                maximum_depth_m=float(maximum_depth_m),
                line_of_sight_clearance_m=float(line_of_sight_clearance_m),
            ):
                count += 1
                if max_count is not None and count >= int(max_count):
                    return count
    return count


def _actual_camera_trace_frustum_exposure_count(
    point: tuple[float, float, float],
    *,
    camera_routes: list[list[CameraPose]],
    intrinsics_by_agent: list[CameraIntrinsics],
    maximum_depth_m: float,
    boxes: list[dict[str, Any]],
    line_of_sight_clearance_m: float,
) -> int:
    """Count actual default camera-frustum exposures at recorded frame poses."""

    if len(camera_routes) != 8 or len(intrinsics_by_agent) != 8:
        raise TargetGeometryError("camera trace must contain eight pose and intrinsic streams")
    return sum(
        1
        for agent_id, route in enumerate(camera_routes)
        for camera in route
        if _camera_frustum_visible_from_pose(
            camera,
            intrinsics_by_agent[agent_id],
            point,
            boxes=boxes,
            maximum_depth_m=float(maximum_depth_m),
            line_of_sight_clearance_m=float(line_of_sight_clearance_m),
        )
    )


def _route_direct_detection_count(
    point: tuple[float, float, float],
    *,
    route: list[list[float]],
    boxes: list[dict[str, Any]],
    detection_range_m: float,
    vertical_fov_min_deg: float,
    vertical_fov_max_deg: float,
    line_of_sight_clearance_m: float,
) -> int:
    """Count directly-visible target poses along a source-bound route chain.

    Sampling density is derived from the physical clearance envelope rather
    than a target-outcome calibration.  A target is rejected if any route pose
    could directly detect it at the runner's source-bound range.
    """

    if len(route) < 2:
        raise TargetGeometryError("reference route needs at least two points")
    spacing_m = max(0.25, min(1.0, float(line_of_sight_clearance_m)))
    direct_count = 0
    for left_raw, right_raw in zip(route[:-1], route[1:]):
        left = tuple(float(value) for value in left_raw[:3])
        right = tuple(float(value) for value in right_raw[:3])
        segment_length = _distance3(left, right)
        samples = max(1, int(math.ceil(segment_length / spacing_m)))
        for step in range(samples + 1):
            fraction = float(step) / float(samples)
            route_pose = tuple(left[axis] + fraction * (right[axis] - left[axis]) for axis in range(3))
            if _sensor_visible_from_pose(
                route_pose,
                point,
                boxes=boxes,
                detection_range_m=float(detection_range_m),
                vertical_fov_min_deg=float(vertical_fov_min_deg),
                vertical_fov_max_deg=float(vertical_fov_max_deg),
                line_of_sight_clearance_m=float(line_of_sight_clearance_m),
            ):
                direct_count += 1
    return direct_count


def _actual_trace_direct_detection_count(
    point: tuple[float, float, float],
    *,
    route: list[list[float]],
    boxes: list[dict[str, Any]],
    detection_range_m: float,
    vertical_fov_min_deg: float,
    vertical_fov_max_deg: float,
    line_of_sight_clearance_m: float,
) -> int:
    """Count exposures at exactly the evaluator's recorded root poses.

    The live target audit evaluates once per policy update.  Interpolating
    between a target-free reference's roots would invent sensor poses and can
    silently turn a real 3-D target-condition change into an unexplained
    extra exclusion.  V5 therefore applies the same discrete pose semantics
    that the evaluator uses for its actual default-tube audit.
    """

    if not route:
        raise TargetGeometryError("actual default reference route is empty")
    return sum(
        1
        for raw_pose in route
        if _sensor_visible_from_pose(
            tuple(float(value) for value in raw_pose[:3]),
            point,
            boxes=boxes,
            detection_range_m=float(detection_range_m),
            vertical_fov_min_deg=float(vertical_fov_min_deg),
            vertical_fov_max_deg=float(vertical_fov_max_deg),
            line_of_sight_clearance_m=float(line_of_sight_clearance_m),
        )
    )


def _route_has_direct_detection(
    point: tuple[float, float, float],
    *,
    route: list[list[float]],
    boxes: list[dict[str, Any]],
    detection_range_m: float,
    vertical_fov_min_deg: float,
    vertical_fov_max_deg: float,
    line_of_sight_clearance_m: float,
    actual_trace_mode: bool,
) -> bool:
    """Return whether a route exposes ``point`` using exact evaluator poses.

    This is deliberately a boolean, early-exit counterpart of the count
    helpers above.  Candidate-pool feasibility needs only exclusion, whereas
    the final audit still computes exact per-target exposure counts.  It has
    identical pose semantics and therefore cannot relax the V5/V6 exclusion.
    """

    if not route:
        raise TargetGeometryError("reference route is empty")
    if actual_trace_mode:
        poses = (tuple(float(value) for value in pose[:3]) for pose in route)
    else:
        if len(route) < 2:
            raise TargetGeometryError("reference route needs at least two points")
        spacing_m = max(0.25, min(1.0, float(line_of_sight_clearance_m)))
        expanded: list[tuple[float, float, float]] = []
        for left_raw, right_raw in zip(route[:-1], route[1:]):
            left = tuple(float(value) for value in left_raw[:3])
            right = tuple(float(value) for value in right_raw[:3])
            samples = max(1, int(math.ceil(_distance3(left, right) / spacing_m)))
            expanded.extend(
                tuple(left[axis] + (float(step) / float(samples)) * (right[axis] - left[axis]) for axis in range(3))
                for step in range(samples + 1)
            )
        poses = iter(expanded)
    return any(
        _sensor_visible_from_pose(
            pose,
            point,
            boxes=boxes,
            detection_range_m=float(detection_range_m),
            vertical_fov_min_deg=float(vertical_fov_min_deg),
            vertical_fov_max_deg=float(vertical_fov_max_deg),
            line_of_sight_clearance_m=float(line_of_sight_clearance_m),
        )
        for pose in poses
    )


def _read_json_object(path: Path, *, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TargetGeometryError(f"cannot read {label}: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise TargetGeometryError(f"{label} must be a JSON object: {path}")
    return value


def _bound_json(path: Path, *, label: str) -> tuple[dict[str, Any], dict[str, Any]]:
    path = path.resolve()
    if not path.is_file():
        raise TargetGeometryError(f"{label} is missing: {path}")
    return _read_json_object(path, label=label), _binding(path)


def _same_binding(binding: dict[str, Any], path: Path) -> bool:
    try:
        return dict(binding) == _binding(path)
    except (OSError, TargetGeometryError, TypeError, ValueError):
        return False


def _actual_default_reference_routes(
    *,
    reference_result_path: Path,
    reference_base_seed: int,
    final_usd: Path,
    geometry: dict[str, Any],
    expected_policy_updates: int = 500,
    require_camera_semantic_trace: bool = False,
) -> tuple[
    list[list[list[float]]],
    dict[str, Any],
    list[list[CameraPose]] | None,
    list[CameraIntrinsics] | None,
    float | None,
]:
    """Validate and materialise a target-free default pose trace.

    This routine intentionally consumes only the target-free run's public
    inputs and root-pose trace.  It never accepts a target-bearing result,
    evaluator outcome, candidate return, or hidden coordinate.  Any source,
    seed, scene, trace-length, target-event, or route-hash drift is rejected
    before random target sampling begins.
    """

    if int(expected_policy_updates) < 10 or int(expected_policy_updates) > 500 or int(expected_policy_updates) % 10:
        raise TargetGeometryError("target-free reference horizon must be U10-aligned within U10...U500")
    result, result_binding = _bound_json(reference_result_path, label="target-free default reference result")
    status_path = reference_result_path.resolve().parent / "live_run_status.json"
    try:
        status = _read_json_object(status_path, label="target-free default reference completion status")
    except TargetGeometryError:
        raise
    completed_checks = supervision.completed_reference_checks(
        gate=result,
        status=status,
        expected_seed=int(reference_base_seed),
        expected_policy_updates=int(expected_policy_updates),
        runner_path=RUNNER,
    )
    if not all(completed_checks.values()):
        raise TargetGeometryError("target-free default reference parent completion contract is incomplete")
    trace = result.get("target_free_default_reference_trace")
    if trace is None and result.get("schema") == ACTUAL_TRACE_SCHEMA:
        trace = result
    if not isinstance(trace, dict):
        raise TargetGeometryError("target-free reference result lacks a trace payload")
    expected_updates = int(expected_policy_updates)
    if (
        trace.get("schema") != ACTUAL_TRACE_SCHEMA
        or trace.get("mode") != "target_free_actual_robot_root_pose_trace"
        or trace.get("target_free_reference") is not True
        or int(trace.get("base_seed", -1)) != int(reference_base_seed)
        or str(trace.get("layout_id") or "") != city_lite.SCENE_ID
        or int(trace.get("agent_count", -1)) != 8
        or int(trace.get("policy_update_count", -1)) != expected_updates
        or int(trace.get("hidden_target_count", -1)) != 0
        or int(trace.get("discovery_event_count", -1)) != 0
        or int(trace.get("target_state_event_count", -1)) != 0
        or trace.get("target_coordinates_emitted") is not False
        or trace.get("trace_complete") is not True
        or dict(trace.get("runner") or {}) != _binding(RUNNER)
    ):
        raise TargetGeometryError("target-free default reference trace contract is incomplete or stale")

    public_binding = dict(trace.get("public_manifest") or {})
    hidden_binding = dict(trace.get("hidden_manifest") or {})
    public_path = Path(str(public_binding.get("path") or "")).resolve()
    hidden_path = Path(str(hidden_binding.get("path") or "")).resolve()
    if not _same_binding(public_binding, public_path) or not _same_binding(hidden_binding, hidden_path):
        raise TargetGeometryError("target-free reference manifest binding drifted")
    public = _read_json_object(public_path, label="target-free public manifest")
    hidden = _read_json_object(hidden_path, label="target-free hidden manifest")
    if (
        public.get("target_free_default_reference") is not True
        or int(public.get("target_count", -1)) != 0
        or list(public.get("target_ids") or [])
        or public.get("target_coordinates_available_to_policy") is not False
        or int(public.get("base_seed", -1)) != int(reference_base_seed)
        or str(public.get("layout_id") or "") != city_lite.SCENE_ID
        or Path(str(public.get("usd_path") or "")).resolve() != final_usd.resolve()
        or str(public.get("layout_hash") or "") != _sha(final_usd)
        or hidden.get("target_free_default_reference") is not True
        or hidden.get("policy_loadable") is not False
        or int(hidden.get("base_seed", -1)) != int(reference_base_seed)
        or list(hidden.get("targets") or [])
    ):
        raise TargetGeometryError("target-free reference manifest contains targets or mismatched public state")

    routes_raw = trace.get("root_pose_routes")
    if not isinstance(routes_raw, list) or len(routes_raw) != 8:
        raise TargetGeometryError("target-free default reference must contain eight root-pose routes")
    routes: list[list[list[float]]] = []
    for expected_agent, row_raw in enumerate(routes_raw):
        row = dict(row_raw) if isinstance(row_raw, dict) else {}
        indices = list(row.get("policy_update_indices") or [])
        poses_raw = list(row.get("root_xyz_m") or [])
        if int(row.get("agent_id", -1)) != expected_agent or indices != list(range(expected_updates)):
            raise TargetGeometryError("target-free default reference route indices are incomplete or reordered")
        route: list[list[float]] = []
        for pose_raw in poses_raw:
            if not isinstance(pose_raw, list) or len(pose_raw) != 3:
                raise TargetGeometryError("target-free default reference pose schema is invalid")
            pose = [float(value) for value in pose_raw]
            if not all(math.isfinite(value) for value in pose):
                raise TargetGeometryError("target-free default reference contains a non-finite pose")
            route.append(pose)
        if len(route) != expected_updates:
            raise TargetGeometryError("target-free default reference route length is invalid")
        routes.append(route)
    payload = {"policy_update_count": expected_updates, "agent_count": 8, "root_pose_routes": routes_raw}
    if str(trace.get("root_pose_route_sha256") or "") != _canonical(payload):
        raise TargetGeometryError("target-free default reference root-pose hash drifted")

    route_starts = [route[0] for route in routes]
    expected_starts = [[float(value) for value in row[:3]] for row in list(geometry.get("drone_starts") or [])]
    if len(expected_starts) != 8 or any(_distance3(tuple(route_starts[index]), tuple(expected_starts[index])) > 8.0 for index in range(8)):
        # The first record is after one control update, so it is intentionally
        # not required to equal the spawn exactly.  A generous finite bound
        # catches a wrong-scene/seed trace without encoding an outcome-tuned
        # trajectory similarity threshold.
        raise TargetGeometryError("target-free default reference starts do not match the public fleet")
    camera_routes: list[list[CameraPose]] | None = None
    camera_intrinsics: list[CameraIntrinsics] | None = None
    camera_maximum_depth_m: float | None = None
    camera_trace_contract: dict[str, Any] | None = None
    if require_camera_semantic_trace:
        camera_trace = dict(trace.get("semantic_camera_trace") or {})
        raw_routes = list(camera_trace.get("camera_pose_routes") or [])
        raw_intrinsics = list(camera_trace.get("intrinsic_matrices") or [])
        image_shape = list(camera_trace.get("image_shape_px") or [])
        if (
            camera_trace.get("schema") != ACTUAL_CAMERA_TRACE_SCHEMA
            or camera_trace.get("camera_semantic_contract") != CAMERA_SEMANTIC_DISCOVERY_SCHEMA
            or camera_trace.get("visibility_model")
            != "isaaclab_tiled_camera_semantic_depth_continuity_v2"
            or camera_trace.get("camera_pose_source")
            != "isaaclab_tiled_camera_data_pos_w_quat_w_world"
            or camera_trace.get("intrinsics_source")
            != "isaaclab_tiled_camera_data_intrinsic_matrices"
            or camera_trace.get("target_coordinates_or_outcomes_consumed") is not False
            or camera_trace.get("trace_complete") is not True
            or int(camera_trace.get("policy_update_count", -1)) != expected_updates
            or int(camera_trace.get("agent_count", -1)) != 8
            or len(image_shape) != 2
            or int(image_shape[0]) <= 0
            or int(image_shape[1]) <= 0
            or len(raw_intrinsics) != 8
            or len(raw_routes) != 8
        ):
            raise TargetGeometryError("target-free reference lacks the required complete camera-semantic trace")
        camera_maximum_depth_m = float(camera_trace.get("maximum_depth_m", 0.0))
        if not math.isfinite(camera_maximum_depth_m) or camera_maximum_depth_m <= 0.0:
            raise TargetGeometryError("target-free camera trace has no valid maximum depth")
        try:
            camera_intrinsics = [
                CameraIntrinsics.from_matrix(
                    width=int(image_shape[1]),
                    height=int(image_shape[0]),
                    matrix=matrix,
                )
                for matrix in raw_intrinsics
            ]
        except (TypeError, ValueError) as exc:
            raise TargetGeometryError("target-free camera trace has malformed intrinsic matrices") from exc
        camera_routes = []
        for expected_agent, raw_route in enumerate(raw_routes):
            row = dict(raw_route) if isinstance(raw_route, dict) else {}
            indices = list(row.get("policy_update_indices") or [])
            positions = list(row.get("camera_pos_w_m") or [])
            quaternions = list(row.get("camera_quat_w_world") or [])
            if (
                int(row.get("agent_id", -1)) != expected_agent
                or indices != list(range(expected_updates))
                or len(positions) != expected_updates
                or len(quaternions) != expected_updates
            ):
                raise TargetGeometryError("target-free camera trace route indices are incomplete or reordered")
            parsed_route: list[CameraPose] = []
            for position, quaternion in zip(positions, quaternions):
                try:
                    parsed_route.append(
                        CameraPose.from_values(
                            xyz_w=position,
                            quat_w_world=quaternion,
                        )
                    )
                except (TypeError, ValueError) as exc:
                    raise TargetGeometryError("target-free camera trace contains an invalid camera pose") from exc
            camera_routes.append(parsed_route)
        camera_payload = {
            "policy_update_count": expected_updates,
            "agent_count": 8,
            "image_shape_px": [int(value) for value in image_shape],
            "intrinsic_matrices": raw_intrinsics,
            "camera_pose_routes": raw_routes,
        }
        if str(camera_trace.get("camera_trace_sha256") or "") != _canonical(camera_payload):
            raise TargetGeometryError("target-free camera trace hash drifted")
        camera_trace_contract = {
            "schema": ACTUAL_CAMERA_TRACE_SCHEMA,
            "camera_semantic_contract": CAMERA_SEMANTIC_DISCOVERY_SCHEMA,
            "visibility_model": str(camera_trace["visibility_model"]),
            "camera_trace_sha256": str(camera_trace["camera_trace_sha256"]),
            "maximum_depth_m": float(camera_maximum_depth_m),
            "image_shape_px": [int(value) for value in image_shape],
            "intrinsic_matrix_count": len(camera_intrinsics),
            "camera_route_count": len(camera_routes),
            "target_coordinates_or_outcomes_consumed": False,
        }

    return routes, {
        "schema": ACTUAL_TRACE_SCHEMA,
        "mode": "target_free_actual_robot_root_pose_trace",
        "reference_result": result_binding,
        "reference_trace_sha256": _canonical(trace),
        "root_pose_route_sha256": str(trace["root_pose_route_sha256"]),
        "policy_update_count": expected_updates,
        "agent_count": 8,
        "reference_base_seed": int(reference_base_seed),
        "target_coordinates_or_outcomes_consumed": False,
        "camera_semantic_trace": camera_trace_contract,
    }, camera_routes, camera_intrinsics, camera_maximum_depth_m


def _runner_literal_defaults(flags: set[str]) -> dict[str, Any]:
    """Read only literal defaults from the current live parser without Kit."""

    source = RUNNER.read_text(encoding="utf-8-sig")
    tree = ast.parse(source, filename=str(RUNNER))
    values: dict[str, Any] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Attribute) or node.func.attr != "add_argument":
            continue
        node_flags = {
            value.value
            for value in node.args
            if isinstance(value, ast.Constant) and isinstance(value.value, str) and value.value.startswith("--")
        }
        matched = node_flags.intersection(flags)
        if not matched:
            continue
        default_node = next((item.value for item in node.keywords if item.arg == "default"), None)
        if default_node is None:
            continue
        try:
            default = ast.literal_eval(default_node)
        except (TypeError, ValueError) as exc:
            raise TargetGeometryError(f"current runner default for {sorted(matched)} is not literal") from exc
        for flag in matched:
            values[flag] = default
    missing = sorted(flags.difference(values))
    if missing:
        raise TargetGeometryError(f"current runner parser lacks fixed-default schedule defaults: {missing}")
    return values


def _canonical_public_sensor_poses(
    *,
    geometry: dict[str, Any],
    boxes: list[dict[str, Any]],
    safety: dict[str, Any],
) -> tuple[list[tuple[float, float, float]], dict[str, Any]]:
    """Materialise the current neutral fixed-default schedule without Isaac.

    This intentionally mirrors the no-target default's canonical public grid:
    no staggered auxiliary cells, no descriptor initial-route override, and a
    initial public assignments bound before any target discovery.  It is a
    *planned* pre-discovery tube, not a claim about later dynamic physics; the
    runner audits the latter and fails a default label closed on divergence.
    """

    defaults = _runner_literal_defaults(
        {
            "--xy-step-m",
            "--z-values-m",
            "--coverage-schedule-mode",
            "--coverage-scan-window-cells",
            "--coverage-segment-anchor",
            "--coverage-segment-direction",
            "--coverage-seed-phase-cells",
            "--coverage-seed-phase-cap-cells",
        }
    )
    if str(defaults["--coverage-schedule-mode"]) != "segmented_scan":
        raise TargetGeometryError("fixed-default sensor tube requires the segmented public schedule")
    xy_step_m = float(defaults["--xy-step-m"])
    z_values = [float(value) for value in list(defaults["--z-values-m"])]
    if xy_step_m <= 0.0 or not z_values:
        raise TargetGeometryError("fixed-default public sensor grid defaults are invalid")
    xmin, xmax, ymin, ymax, zmin, zmax = (float(value) for value in geometry["formal_scoring_volume_m"])
    poses: list[tuple[float, float, float]] = []
    seen: set[tuple[int, int, int]] = set()
    x = xmin + 6.0
    while x <= xmax - 6.0 + 1.0e-6:
        y = ymin + 6.0
        while y <= ymax - 6.0 + 1.0e-6:
            for z in z_values:
                # The runner loops z, then y, then x.  Record the positions
                # here then sort below to exactly reproduce that canonical
                # index order without importing its AppLauncher-bearing module.
                point = (round(float(x), 9), round(float(y), 9), round(float(z), 9))
                if zmin <= point[2] <= zmax and _clear(
                    point,
                    boxes,
                    xy=float(safety["route_clearance_m"]),
                    z=float(safety["route_clearance_m"]),
                ):
                    key = tuple(int(round(value * 1000.0)) for value in point)
                    if key not in seen:
                        seen.add(key)
                        poses.append(point)
            y += xy_step_m
        x += xy_step_m
    poses.sort(key=lambda point: (point[2], point[1], point[0]))
    # The runner's FrontierCell indices follow z/y/x row-major order.  The
    # simplified sampler has no auxiliary/staggered cells by contract.
    if not poses:
        raise TargetGeometryError("fixed-default public sensor grid has no legal poses")
    scan_window = min(len(poses), max(8, int(defaults["--coverage-scan-window-cells"])))
    agent_count = len(list(geometry["drone_starts"]))
    if agent_count != 8:
        raise TargetGeometryError("fixed-default sensor tube requires exactly eight public starts")
    segment_len = max(1, math.ceil(float(scan_window) / float(agent_count)))
    starts = [tuple(float(value) for value in row[:3]) for row in list(geometry["drone_starts"])]
    routes: list[list[list[float]]] = []
    for agent_id, start in enumerate(starts):
        segment_start = min(scan_window - 1, agent_id * segment_len)
        segment_end = min(scan_window, segment_start + segment_len)
        direction = "forward"
        if str(defaults["--coverage-segment-direction"]) == "backward" or (
            str(defaults["--coverage-segment-direction"]) == "split_high_backward" and agent_id >= agent_count // 2
        ):
            direction = "backward"
        anchor = str(defaults["--coverage-segment-anchor"])
        if anchor == "directional":
            anchor = "end" if direction == "backward" else "start"
        if anchor == "center":
            offset = max(0, (segment_end - segment_start - 1) // 2)
        elif anchor == "end":
            offset = max(0, segment_end - segment_start - 1)
        else:
            offset = 0
        requested_phase = min(
            max(0, int(defaults["--coverage-seed-phase-cells"])),
            max(0, int(defaults["--coverage-seed-phase-cap-cells"])),
        )
        if requested_phase:
            if direction == "backward":
                offset = max(0, offset - requested_phase)
            else:
                offset = min(max(0, segment_end - segment_start - 1), offset + requested_phase)
        initial_index = min(scan_window - 1, segment_start + offset)
        routes.append([[float(value) for value in start], [float(value) for value in poses[initial_index]]])
    contract = {
        "schema": "md_qd_swarm_t32_fixed_default_planned_sensor_tube_v1",
        "mode": "planned_neutral_public_initial_assignments_before_discovery",
        "runner_parser": _binding(RUNNER),
        "xy_step_m": xy_step_m,
        "z_values_m": z_values,
        "coverage_schedule_mode": str(defaults["--coverage-schedule-mode"]),
        "coverage_scan_window_cells": int(scan_window),
        "coverage_segment_anchor": str(defaults["--coverage-segment-anchor"]),
        "coverage_segment_direction": str(defaults["--coverage-segment-direction"]),
        "coverage_seed_phase_cells": int(defaults["--coverage-seed-phase-cells"]),
        "coverage_seed_phase_cap_cells": int(defaults["--coverage-seed-phase-cap-cells"]),
        "public_frontier_staggered_cells": False,
        "public_frontier_serpentine_order": False,
        "agent_count": agent_count,
        "route_count": len(routes),
        "route_cell_count": int(sum(max(0, len(route) - 1) for route in routes)),
        "route_horizon": "one_initial_assignment_per_agent_before_target_discovery",
        "all_public_pose_count": len(poses),
        "planned_route_hash": _canonical(routes),
        "planned_route_uses_hidden_targets": False,
    }
    return poses, {"contract": contract, "routes": routes}


def _alternative_public_visibility_witness_count(
    point: tuple[float, float, float],
    *,
    public_sensor_poses: list[tuple[float, float, float]],
    reference_routes: list[list[list[float]]],
    boxes: list[dict[str, Any]],
    safety: dict[str, Any],
) -> int:
    reference_pose_keys = {
        tuple(int(round(float(value) * 1000.0)) for value in pose[:3])
        for route in reference_routes
        for pose in route
    }
    return sum(
        1
        for pose in public_sensor_poses
        if tuple(int(round(float(value) * 1000.0)) for value in pose) not in reference_pose_keys
        and _sensor_visible_from_pose(
            pose,
            point,
            boxes=boxes,
            detection_range_m=float(safety["detection_range_m"]),
            vertical_fov_min_deg=float(safety["vertical_fov_min_deg"]),
            vertical_fov_max_deg=float(safety["vertical_fov_max_deg"]),
            line_of_sight_clearance_m=float(safety["route_clearance_m"]),
        )
    )


def _quota(profile: str) -> list[list[int]]:
    # Rows are southwest, southeast, northwest, northeast public XY sectors;
    # columns are the four fixed legal height bands.  G1's sparse northeast
    # tail and altered layer totals realize F3/F1 without consulting any route.
    if profile == "G0":
        return [[2, 2, 2, 2] for _ in range(4)]
    if profile == "G1":
        return [[2, 3, 3, 2], [1, 3, 4, 2], [2, 2, 2, 2], [1, 1, 1, 1]]
    if profile == SPARSE_3D_STRESS_PROFILE:
        # Four XY sectors x four explicitly separated altitude layers.  Each
        # action in a paired replay receives this exact same 32-target
        # evaluator manifest; target geometry is not conditioned on action.
        return [[2, 2, 2, 2] for _ in range(4)]
    raise TargetGeometryError(f"unknown pre-registered target geometry profile: {profile}")


def _profile_sampling_contract(profile: str) -> dict[str, Any]:
    """Return source-declared geometry-only sampling parameters.

    Historical profiles retain their original selector and 3-D clearance.
    ``G0D`` is intentionally separate so old manifests and historical claims
    cannot silently inherit a stress-task distribution.
    """

    if profile in {"G0", "G1"}:
        return {
            "minimum_3d_separation_m": MIN_3D_SEPARATION_M,
            "pool_reserve_per_bin": FEASIBILITY_POOL_RESERVE_PER_BIN,
            "selection_mode": "legacy_first_feasible_joint_separation_v1",
            "height_mode": "legacy_contiguous_vertical_standoff_safe_bands",
        }
    if profile == SPARSE_3D_STRESS_PROFILE:
        return {
            "minimum_3d_separation_m": SPARSE_3D_STRESS_MIN_3D_SEPARATION_M,
            "pool_reserve_per_bin": SPARSE_3D_STRESS_POOL_RESERVE_PER_BIN,
            "selection_mode": "quota_constrained_public_farthest_point_maximin_v1",
            "height_mode": "four_disjoint_target_confirmation_safe_layers",
        }
    raise TargetGeometryError(f"unknown target geometry profile: {profile}")


def _height_bands(
    *,
    profile: str,
    command_floor: float,
    command_ceiling: float,
    route_clearance_m: float,
    vertical_standoff_m: float,
    confirmation_z_radius_m: float,
) -> tuple[list[tuple[float, float]], dict[str, Any]]:
    """Derive predeclared legal target-height bands from the live contract.

    A target is stationary; the vehicle must be within the command envelope.
    The legacy profiles conservatively shrink target Z by both collision
    clearance and vertical confirmation standoff.  For G0D that double use is
    unnecessary: every retained target separately proves a legal confirmation
    witness, usually at horizontal standoff.  G0D therefore uses the complete
    target-clear range and reserves fixed gaps between four layers.
    """

    if command_floor >= command_ceiling:
        raise TargetGeometryError("flight command envelope has no target-height range")
    if profile in {"G0", "G1"}:
        inner_floor = command_floor + vertical_standoff_m + route_clearance_m
        inner_ceiling = command_ceiling - vertical_standoff_m - route_clearance_m
        if inner_floor >= inner_ceiling:
            raise TargetGeometryError("flight command envelope cannot contain a standoff-safe target height")
        edges = [inner_floor + (inner_ceiling - inner_floor) * index / 4.0 for index in range(5)]
        return (
            [(edges[index], edges[index + 1]) for index in range(4)],
            {
                "target_altitude_safe_bounds_m": [inner_floor, inner_ceiling],
                "height_layer_gap_m": 0.0,
                "height_layer_count": 4,
                "height_layer_construction": "legacy_contiguous_equal_width_bands",
            },
        )
    if profile == SPARSE_3D_STRESS_PROFILE:
        # A static target need not itself lie in the aircraft envelope.  It
        # needs one collision-clear aircraft confirmation pose, checked below
        # with the runner's exact XY/Z confirmation radii.
        target_floor = command_floor - confirmation_z_radius_m
        target_ceiling = command_ceiling + confirmation_z_radius_m
        span = target_ceiling - target_floor
        if span <= 0.0:
            raise TargetGeometryError("flight command envelope cannot contain clearance-safe stress target heights")
        # Four 16%-span layers separated by three 12%-span gaps.  Their
        # centres span 7.14 m; every individual target is still
        # checked against the physical confirmation witness below.
        fractions = ((0.00, 0.16), (0.28, 0.44), (0.56, 0.72), (0.84, 1.00))
        bands = [(target_floor + span * lo, target_floor + span * hi) for lo, hi in fractions]
        gaps = [bands[index + 1][0] - bands[index][1] for index in range(len(bands) - 1)]
        return (
            bands,
            {
                "target_altitude_safe_bounds_m": [target_floor, target_ceiling],
                "height_layer_gap_m": min(gaps),
                "height_layer_count": len(bands),
                "height_layer_construction": "four_disjoint_equal_width_layers_with_fixed_public_gaps",
            },
        )
    raise TargetGeometryError(f"unknown target geometry profile: {profile}")


def _allocator_tiebreak(profile: str, sector_index: int, band_index: int) -> str:
    """Stable, geometry-only tie-break for symmetric quota choices."""

    return hashlib.sha256(
        f"city_lite_target_quota_allocator_v1:{profile}:{sector_index}:{band_index}".encode("utf-8")
    ).hexdigest()


def _feasibility_aware_quota(
    *,
    profile: str,
    desired: list[list[int]],
    capacities: list[list[int]],
) -> tuple[list[list[int]], dict[str, Any]]:
    """Allocate 32 targets without silently dropping an infeasible legal bin.

    ``capacities`` are lower bounds from a deterministic public-geometry and
    target-free-default-trace screen.  The allocator first retains each
    desired cell quota that is demonstrably available, then fills any deficit
    by minimizing sector and height marginal deviation from the predeclared
    profile.  It never reads a target-bearing outcome, candidate score, or
    opportunity result.
    """

    if len(desired) != 4 or any(len(row) != 4 for row in desired):
        raise TargetGeometryError("target quota must have four XY sectors and four height bands")
    if len(capacities) != 4 or any(len(row) != 4 for row in capacities):
        raise TargetGeometryError("target feasibility capacity must have four XY sectors and four height bands")
    if any(value < 0 for row in capacities for value in row):
        raise TargetGeometryError("target feasibility capacity cannot be negative")
    desired_total = sum(sum(row) for row in desired)
    if desired_total != TARGET_COUNT:
        raise TargetGeometryError("predeclared target quota does not total 32")
    if sum(sum(row) for row in capacities) < TARGET_COUNT:
        raise TargetGeometryError(
            "target feasibility screen has fewer than 32 public legal candidates: "
            f"capacities={capacities}"
        )

    allocated = [[min(int(desired[sector][band]), int(capacities[sector][band])) for band in range(4)] for sector in range(4)]
    desired_sector = [sum(row) for row in desired]
    desired_band = [sum(desired[sector][band] for sector in range(4)) for band in range(4)]

    def imbalance(matrix: list[list[int]]) -> tuple[int, int]:
        sector_total = [sum(row) for row in matrix]
        band_total = [sum(matrix[sector][band] for sector in range(4)) for band in range(4)]
        marginal_l1 = sum(abs(sector_total[index] - desired_sector[index]) for index in range(4))
        marginal_l1 += sum(abs(band_total[index] - desired_band[index]) for index in range(4))
        cell_overflow = sum(
            max(0, matrix[sector][band] - desired[sector][band])
            for sector in range(4) for band in range(4)
        )
        return marginal_l1, cell_overflow

    while sum(sum(row) for row in allocated) < TARGET_COUNT:
        options: list[tuple[tuple[int, int, str], int, int]] = []
        for sector in range(4):
            for band in range(4):
                if allocated[sector][band] >= capacities[sector][band]:
                    continue
                trial = [list(row) for row in allocated]
                trial[sector][band] += 1
                options.append(((*imbalance(trial), _allocator_tiebreak(profile, sector, band)), sector, band))
        if not options:
            raise TargetGeometryError(
                "target feasibility allocator exhausted public candidate capacity before 32 targets: "
                f"allocated={allocated}, capacities={capacities}"
            )
        _, sector_index, band_index = min(options)
        allocated[sector_index][band_index] += 1

    sector_diversity = [sum(row) for row in allocated]
    height_diversity = [sum(allocated[sector][band] for sector in range(4)) for band in range(4)]
    if any(value <= 0 for value in sector_diversity) or any(value <= 0 for value in height_diversity):
        raise TargetGeometryError(
            "target feasibility allocator cannot preserve four-sector/four-height diversity: "
            f"allocated={allocated}, capacities={capacities}"
        )
    redistribution = [
        {
            "sector_index": sector,
            "height_band_index": band,
            "desired_quota": int(desired[sector][band]),
            "feasible_candidate_capacity_lower_bound": int(capacities[sector][band]),
            "allocated_quota": int(allocated[sector][band]),
        }
        for sector in range(4) for band in range(4)
        if allocated[sector][band] != desired[sector][band]
    ]
    return allocated, {
        "allocator": "public_feasibility_aware_quota_allocator_v1",
        "desired_xy_sector_by_height_band_quota": desired,
        "feasible_candidate_capacity_lower_bound": capacities,
        "realized_xy_sector_by_height_band_quota": allocated,
        "redistribution": redistribution,
        "sector_quota": sector_diversity,
        "height_band_quota": height_diversity,
        "four_sector_diversity_preserved": True,
        "four_height_band_diversity_preserved": True,
    }


def _sample_bin_pool(
    *,
    seed: int,
    profile: str,
    sector_index: int,
    band_index: int,
    desired_count: int,
    sector_bounds: tuple[float, float, float, float],
    height_bounds: tuple[float, float],
    boxes: list[dict[str, Any]],
    geometry: dict[str, Any],
    safety: dict[str, Any],
    actual_trace_mode: bool,
    reference_routes: list[list[list[float]]],
    public_sensor_poses: list[tuple[float, float, float]],
    camera_reference_routes: list[list[CameraPose]] | None,
    camera_intrinsics_by_agent: list[CameraIntrinsics] | None,
    camera_maximum_depth_m: float | None,
    opportunity_camera_viewpoint_routes: list[list[CameraPose]] | None,
    minimum_3d_separation_m: float,
    pool_reserve_per_bin: int,
) -> tuple[list[tuple[tuple[float, float, float], tuple[float, float, float]]], dict[str, Any]]:
    """Build a deterministic public feasibility pool for one spatial bin."""

    sxmin, sxmax, symin, symax = sector_bounds
    zmin, zmax = height_bounds
    if not sxmin < sxmax or not symin < symax or not zmin < zmax:
        raise TargetGeometryError("target feasibility bin has invalid spatial bounds")
    salt = {
        "G0": 0x19C3E7,
        "G1": 0x5A17D33,
        SPARSE_3D_STRESS_PROFILE: 0x77C5A91,
    }.get(profile)
    if salt is None:
        raise TargetGeometryError(f"unknown target geometry profile: {profile}")
    local_seed = int(seed) ^ salt ^ ((sector_index + 1) * 0x45D9F3B) ^ ((band_index + 1) * 0x119DE1F3)
    rng = random.Random(local_seed)
    clearance_xy, clearance_z = float(safety["target_inflation_xy_m"]), float(safety["target_inflation_z_m"])
    standoff_xy = float(safety["defaults_m"]["target-confirmation-standoff-xy"])
    standoff_z = float(safety["defaults_m"]["target-confirmation-standoff-z"])
    reserve_target = int(desired_count) + int(pool_reserve_per_bin)
    reasons = {
        "obstacle_clearance": 0,
        (
            "actual_default_camera_frustum_exposure"
            if profile == SPARSE_3D_STRESS_PROFILE
            else "actual_default_direct_detection" if actual_trace_mode else "planned_default_direct_detection"
        ): 0,
        "confirmation_witness": 0,
        (
            "alternative_public_camera_frustum_witness"
            if profile == SPARSE_3D_STRESS_PROFILE
            else "alternative_public_sensor_witness"
        ): 0,
        "pool_minimum_3d_separation": 0,
    }
    candidates: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    attempts_used = 0
    for attempt in range(FEASIBILITY_POOL_ATTEMPTS_PER_BIN):
        attempts_used = attempt + 1
        point = (
            rng.uniform(sxmin + 0.25, sxmax - 0.25),
            rng.uniform(symin + 0.25, symax - 0.25),
            rng.uniform(zmin + 0.05, zmax - 0.05),
        )
        if not _clear(point, boxes, xy=clearance_xy, z=clearance_z):
            reasons["obstacle_clearance"] += 1
            continue
        if profile == SPARSE_3D_STRESS_PROFILE:
            if (
                camera_reference_routes is None
                or camera_intrinsics_by_agent is None
                or camera_maximum_depth_m is None
                or opportunity_camera_viewpoint_routes is None
            ):
                raise TargetGeometryError(
                    "G0D requires actual default camera evidence and a pre-registered v3 opportunity viewpoint route"
                )
            if _actual_camera_trace_frustum_exposure_count(
                point,
                camera_routes=camera_reference_routes,
                intrinsics_by_agent=camera_intrinsics_by_agent,
                maximum_depth_m=float(camera_maximum_depth_m),
                boxes=boxes,
                line_of_sight_clearance_m=float(safety["route_clearance_m"]),
            ):
                reasons["actual_default_camera_frustum_exposure"] += 1
                continue
        elif any(
            _route_has_direct_detection(
                point,
                route=route,
                boxes=boxes,
                detection_range_m=float(safety["detection_range_m"]),
                vertical_fov_min_deg=float(safety["vertical_fov_min_deg"]),
                vertical_fov_max_deg=float(safety["vertical_fov_max_deg"]),
                line_of_sight_clearance_m=float(safety["route_clearance_m"]),
                actual_trace_mode=actual_trace_mode,
            )
            for route in reference_routes
        ):
            reasons["actual_default_direct_detection" if actual_trace_mode else "planned_default_direct_detection"] += 1
            continue
        witness = _confirmation_witness(
            point,
            boxes=boxes,
            geometry=geometry,
            clearance_xy=float(safety["route_clearance_m"]),
            clearance_z=float(safety["route_clearance_m"]),
        standoff_xy=standoff_xy,
        standoff_z=standoff_z,
        confirmation_radius_m=float(safety["confirmation_radius_m"]),
        confirmation_z_radius_m=float(safety["confirmation_z_radius_m"]),
        allow_static_target_outside_command_envelope=(profile == SPARSE_3D_STRESS_PROFILE),
    )
        if witness is None:
            reasons["confirmation_witness"] += 1
            continue
        if profile == SPARSE_3D_STRESS_PROFILE:
            assert camera_intrinsics_by_agent is not None and camera_maximum_depth_m is not None
            if not _nondefault_bound_viewpoint_camera_witness_count(
                point,
                camera_routes=opportunity_camera_viewpoint_routes,
                intrinsics=camera_intrinsics_by_agent[0],
                maximum_depth_m=float(camera_maximum_depth_m),
                boxes=boxes,
                line_of_sight_clearance_m=float(safety["route_clearance_m"]),
                max_count=1,
            ):
                reasons["alternative_public_camera_frustum_witness"] += 1
                continue
        elif not _alternative_public_visibility_witness_count(
            point,
            public_sensor_poses=public_sensor_poses,
            reference_routes=reference_routes,
            boxes=boxes,
            safety=safety,
        ):
            reasons["alternative_public_sensor_witness"] += 1
            continue
        if any(_distance3(point, existing[0]) < float(minimum_3d_separation_m) for existing in candidates):
            reasons["pool_minimum_3d_separation"] += 1
            continue
        candidates.append((point, witness))
        if len(candidates) >= reserve_target:
            break
    accepted = len(candidates)
    return candidates, {
        "sector_index": int(sector_index),
        "height_band_index": int(band_index),
        "attempt_limit": FEASIBILITY_POOL_ATTEMPTS_PER_BIN,
        "attempts_used": attempts_used,
        "desired_quota": int(desired_count),
        "reserve_candidate_count": int(pool_reserve_per_bin),
        "pool_minimum_3d_separation_m": float(minimum_3d_separation_m),
        "feasible_candidate_capacity_lower_bound": accepted,
        "capacity_is_lower_bound": accepted >= reserve_target,
        "rejections": reasons,
    }


def _profile_contract(profile: str, *, actual_default_trace: bool = False) -> dict[str, Any]:
    quota = _quota(profile)
    sampling = _profile_sampling_contract(profile)
    suffix = "actual_default_trace_v6" if actual_default_trace else "fixed_default_tube_v4"
    visibility_mode = (
        "feasibility_aware_legal_free_space_with_target_free_actual_default_trace_exclusion"
        if actual_default_trace
        else "balanced_legal_free_space_with_fixed_default_tube_exclusion"
    )
    far_mode = (
        "feasibility_aware_public_xy_with_off_actual_default_trace_visibility"
        if actual_default_trace
        else "balanced_public_xy_with_off_fixed_default_tube_visibility"
    )
    if profile == "G0":
        return {
            "profile_id": f"g0_balanced_off_{suffix}",
            "target_geometry_contract": f"city_lite_g0_opportunity_visibility_pressure_{'v6' if actual_default_trace else 'v4'}",
            "f1_altitude_layer_decoupling": {"height_band_quota": [sum(row[index] for row in quota) for index in range(4)], "mode": visibility_mode},
            "f3_far_sector_sparse_tail": {"sector_quota": [sum(row) for row in quota], "mode": far_mode},
        }
    if profile == "G1":
        return {
        "profile_id": f"g1_f1_f3_off_{suffix}",
        "target_geometry_contract": f"city_lite_g1_opportunity_visibility_pressure_{'v6' if actual_default_trace else 'v4'}",
        "f1_altitude_layer_decoupling": {"height_band_quota": [sum(row[index] for row in quota) for index in range(4)], "mode": visibility_mode.replace("feasibility_aware_", "feasibility_aware_layer_rebalance_").replace("balanced_", "layer_rebalance_")},
        "f3_far_sector_sparse_tail": {"sector_quota": [sum(row) for row in quota], "mode": far_mode.replace("feasibility_aware_public_xy", "feasibility_aware_northeast_sparse_tail").replace("balanced_public_xy", "northeast_sparse_tail")},
        }
    if profile == SPARSE_3D_STRESS_PROFILE:
        camera_suffix = "actual_tiled_camera_trace_v1" if actual_default_trace else "camera_trace_required"
        return {
            "profile_id": f"g0d_sparse_3d_camera_semantic_{camera_suffix}",
            "target_geometry_contract": f"city_lite_g0d_sparse_3d_camera_semantic_stress_{camera_suffix}",
            "observation_contract": CAMERA_SEMANTIC_DISCOVERY_SCHEMA,
            "default_exclusion_contract": "actual_tiled_camera_pose_quaternion_intrinsics_frustum_los_zero_exposure",
            "nondefault_witness_contract": "pre_registered_camera_semantic_viewpoint_route_v3_frustum_los_witness",
            "paired_control": "same_32_target_hidden_manifest_for_all_actions_of_one_seed",
            "stress_task_only": True,
            "f1_altitude_layer_decoupling": {
                "height_band_quota": [sum(row[index] for row in quota) for index in range(4)],
                "mode": "four_disjoint_target_confirmation_safe_altitude_layers",
            },
            "f3_xy_dispersion": {
                "sector_quota": [sum(row) for row in quota],
                "mode": "quota_constrained_public_farthest_point_selection",
            },
            "minimum_3d_separation_m": sampling["minimum_3d_separation_m"],
            "selection_mode": sampling["selection_mode"],
        }
    raise TargetGeometryError(f"unknown target geometry profile: {profile}")


def audit_is_current(
    audit: dict[str, Any],
    *,
    final_usd: Path,
    profile: str,
    actual_default_reference_result: Path | None = None,
    opportunity_viewpoint_route_plan: Path | None = None,
    camera_viewpoint_route_plan: Path | None = None,
) -> bool:
    """Fail closed when an evaluator target audit is stale or source-unbound."""

    try:
        source = dict(audit.get("target_sampler_source") or {})
        geometry_source = dict(audit.get("geometry_source") or {})
        actual_trace = actual_default_reference_result is not None
        unified_camera_plan = camera_viewpoint_route_plan is not None
        if actual_trace and unified_camera_plan:
            return False
        expected_version = ACTUAL_TRACE_VERSION if actual_trace else VERSION
        profile_contract = _profile_contract(profile, actual_default_trace=actual_trace)
        camera_stress = profile == SPARSE_3D_STRESS_PROFILE
        if camera_stress and not (opportunity_viewpoint_route_plan is not None or unified_camera_plan):
            return False
        expected_predicate_source = (
            _binding(ROOT / "method" / "t32_qd_rl" / "camera_semantic_discovery.py")
            if camera_stress else _binding(TARGET_VISIBILITY_SOURCE)
        )
        base_checks = (
            audit.get("target_generation")
            in (
                {expected_version, f"{expected_version}_u150_semantic_smoke"}
                if not unified_camera_plan
                else {"camera_semantic_viewpoint_route_v3_unified_public_plan"}
            )
            and source == _binding(Path(__file__))
            and dict(geometry_source.get("final_usd") or {}) == _binding(final_usd)
            and dict(audit.get("profile") or {}) == profile_contract
            and dict(audit.get("safety_contract") or {}) == _parser_defaults()
            and dict(audit.get("target_visibility_predicate_source") or {}) == expected_predicate_source
            and (
                audit.get("all_targets_have_nondefault_public_camera_frustum_witness") is True
                if camera_stress else audit.get("all_targets_have_nondefault_public_sensor_visibility_witness") is True
            )
            and audit.get("target_detection_model") == (
                "camera_semantic_discovery_v2_actual_camera_frustum_los_preflight"
                if camera_stress else "evaluator_range_vertical_fov_line_of_sight_proxy_v1"
            )
            and audit.get("target_detection_model_is_raw_lidar_semantic_classifier") is False
            and audit.get("geometry_audit_source_bound") is True
        )
        if not base_checks:
            return False
        if unified_camera_plan:
            plan_path = Path(camera_viewpoint_route_plan).resolve()
            return (
                dict(audit.get("unified_camera_viewpoint_route_plan") or {}).get("path")
                == str(plan_path)
                and dict(audit.get("unified_camera_viewpoint_route_plan") or {}).get("sha256")
                == _binding(plan_path)["sha256"]
                and audit.get("camera_viewpoint_default_frustum_exclusion_passed") is True
                and int(audit.get("camera_viewpoint_default_frustum_exposure_count", -1)) == 0
                and audit.get("camera_viewpoint_default_route_noncollapse_passed") is True
                and dict(audit.get("public_feasibility_quota_allocator") or {}).get("allocator")
                == "public_feasibility_aware_quota_allocator_v1"
                and audit.get("feasibility_aware_quota_passed") is True
                and audit.get("four_sector_diversity_preserved") is True
                and audit.get("four_height_band_diversity_preserved") is True
            )
        if actual_trace:
            reference_path = Path(actual_default_reference_result).resolve()
            return (
                dict(audit.get("actual_default_reference_trace") or {}).get("reference_result")
                == _binding(reference_path)
                and (
                    audit.get("actual_default_camera_frustum_exclusion_passed") is True
                    and int(audit.get("actual_default_camera_frustum_exposure_count", -1)) == 0
                    if camera_stress else audit.get("actual_default_trace_direct_detection_exclusion_passed") is True
                    and int(audit.get("actual_default_trace_direct_detection_count", -1)) == 0
                )
                and audit.get("actual_default_trace_used_for_sampling") is True
                and dict(audit.get("public_feasibility_quota_allocator") or {}).get("allocator")
                == "public_feasibility_aware_quota_allocator_v1"
                and audit.get("feasibility_aware_quota_passed") is True
                and audit.get("four_sector_diversity_preserved") is True
                and audit.get("four_height_band_diversity_preserved") is True
                and (
                    dict(audit.get("pre_registered_opportunity_viewpoint_route") or {}).get("path")
                    == str(Path(opportunity_viewpoint_route_plan).resolve())
                    if camera_stress
                    else True
                )
            )
        return (
            dict(dict(audit.get("planned_default_sensor_tube") or {}).get("runner_parser") or {})
            == _binding(RUNNER)
            and audit.get("planned_default_tube_direct_detection_exclusion_passed") is True
        )
    except (OSError, TargetGeometryError, TypeError, ValueError):
        return False


def generate(
    *,
    seed: int,
    final_usd: Path,
    geometry: dict[str, Any],
    profile: str,
    actual_default_reference_result: Path | None = None,
    reference_base_seed: int | None = None,
    actual_default_reference_policy_updates: int | None = None,
    opportunity_viewpoint_route_plan: Path | None = None,
    camera_viewpoint_route_plan: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate 32 deterministic, stratified and independently witnessable targets.

    ``actual_default_reference_result`` activates the V5 contract.  It is
    intentionally an explicit file binding rather than a Boolean: omitting it
    retains V4 only for historical artifact inspection, while every newly
    constructed V5 target condition must prove the complete target-free
    default trajectory it excludes.
    """

    final_usd = final_usd.resolve()
    if not final_usd.is_file():
        raise TargetGeometryError(f"final City-Lite USD is missing: {final_usd}")
    safety = _parser_defaults()
    boxes, obstacle_audit = _obstacle_boxes(final_usd=final_usd, geometry=geometry)
    actual_trace_mode = actual_default_reference_result is not None
    unified_camera_plan_mode = camera_viewpoint_route_plan is not None
    if profile == SPARSE_3D_STRESS_PROFILE and actual_trace_mode and unified_camera_plan_mode:
        raise TargetGeometryError(
            "G0D v3 accepts one unified public default/survey ViewPose plan, not a mixed old trace and plan"
        )
    if actual_default_reference_policy_updates is not None and not actual_trace_mode:
        raise TargetGeometryError("a prefix trace horizon requires an actual target-free reference")
    actual_trace_updates = int(actual_default_reference_policy_updates or 500)
    if actual_trace_updates < 10 or actual_trace_updates > 500 or actual_trace_updates % 10:
        raise TargetGeometryError("actual target-free trace horizon must be U10-aligned within U10...U500")
    prefix_semantic_smoke = actual_trace_mode and actual_trace_updates < 500
    profile_contract = _profile_contract(profile, actual_default_trace=actual_trace_mode)
    sampling_contract = _profile_sampling_contract(profile)
    desired_quota = _quota(profile)
    if sum(sum(row) for row in desired_quota) != TARGET_COUNT:
        raise TargetGeometryError("pre-registered sector/height quota does not total 32")
    xmin, xmax, ymin, ymax, _, _ = (float(value) for value in geometry["formal_scoring_volume_m"])
    command_floor, command_ceiling = (float(value) for value in geometry["flight_command_envelope_m"])
    xsplit, ysplit = (xmin + xmax) * 0.5, (ymin + ymax) * 0.5
    sectors = ((xmin, xsplit, ymin, ysplit), (xsplit, xmax, ymin, ysplit), (xmin, xsplit, ysplit, ymax), (xsplit, xmax, ysplit, ymax))
    height_bands, height_contract = _height_bands(
        profile=profile,
        command_floor=command_floor,
        command_ceiling=command_ceiling,
        route_clearance_m=float(safety["route_clearance_m"]),
        vertical_standoff_m=float(safety["defaults_m"]["target-confirmation-standoff-z"]),
        confirmation_z_radius_m=float(safety["confirmation_z_radius_m"]),
    )
    if len(height_bands) != 4:
        raise TargetGeometryError("current target geometry requires exactly four altitude bands")
    rng = random.Random(int(seed) ^ {"G0": 0x19C3E7, "G1": 0x36A1B5, SPARSE_3D_STRESS_PROFILE: 0x77C5A91}[profile])
    chosen: list[tuple[tuple[float, float, float], int, int, tuple[float, float, float]]] = []
    clearance_xy, clearance_z = float(safety["target_inflation_xy_m"]), float(safety["target_inflation_z_m"])
    standoff_xy = float(safety["defaults_m"]["target-confirmation-standoff-xy"])
    standoff_z = float(safety["defaults_m"]["target-confirmation-standoff-z"])
    public_sensor_poses, planned_default = _canonical_public_sensor_poses(
        geometry=geometry,
        boxes=boxes,
        safety=safety,
    )
    planned_routes = list(planned_default["routes"])
    if len(planned_routes) != 8 or any(len(route) < 2 for route in planned_routes):
        raise TargetGeometryError("fixed-default planned sensor tube is incomplete")
    actual_reference_contract: dict[str, Any] | None = None
    camera_reference_routes: list[list[CameraPose]] | None = None
    camera_intrinsics_by_agent: list[CameraIntrinsics] | None = None
    camera_maximum_depth_m: float | None = None
    opportunity_camera_viewpoint_routes: list[list[CameraPose]] | None = None
    opportunity_viewpoint_route_contract: dict[str, Any] | None = None
    if unified_camera_plan_mode:
        if profile != SPARSE_3D_STRESS_PROFILE:
            raise TargetGeometryError("unified camera viewpoint plans are defined only for the G0D camera-semantic stress profile")
        (
            reference_routes,
            camera_reference_routes,
            opportunity_camera_viewpoint_routes,
            camera_intrinsics_by_agent,
            camera_maximum_depth_m,
            opportunity_viewpoint_route_contract,
        ) = _load_unified_camera_viewpoint_route_plan(
            plan_path=Path(camera_viewpoint_route_plan)
        )
        actual_reference_contract = None
    elif actual_trace_mode:
        (
            reference_routes,
            actual_reference_contract,
            camera_reference_routes,
            camera_intrinsics_by_agent,
            camera_maximum_depth_m,
        ) = _actual_default_reference_routes(
            reference_result_path=Path(actual_default_reference_result),
            reference_base_seed=int(seed if reference_base_seed is None else reference_base_seed),
            final_usd=final_usd,
            geometry=geometry,
            expected_policy_updates=actual_trace_updates,
            require_camera_semantic_trace=(profile == SPARSE_3D_STRESS_PROFILE),
        )
        if profile == SPARSE_3D_STRESS_PROFILE:
            if opportunity_viewpoint_route_plan is None:
                raise TargetGeometryError(
                    "G0D v3 requires an explicit pre-registered opportunity_viewpoint_route_plan"
                )
            (
                opportunity_camera_viewpoint_routes,
                opportunity_viewpoint_route_contract,
            ) = _load_pre_registered_viewpoint_camera_routes(
                plan_path=Path(opportunity_viewpoint_route_plan)
            )
    else:
        if profile == SPARSE_3D_STRESS_PROFILE:
            raise TargetGeometryError("G0D requires a fresh unified camera_semantic_viewpoint_route_v3 plan")
        reference_routes = planned_routes
    pool_grid: list[list[list[tuple[tuple[float, float, float], tuple[float, float, float]]]]] = [[[] for _ in range(4)] for _ in range(4)]
    feasibility_ledger: list[list[dict[str, Any]]] = [[{} for _ in range(4)] for _ in range(4)]
    for sector_index in range(4):
        for band_index in range(4):
            pool, ledger = _sample_bin_pool(
                seed=seed,
                profile=profile,
                sector_index=sector_index,
                band_index=band_index,
                desired_count=int(desired_quota[sector_index][band_index]),
                sector_bounds=sectors[sector_index],
                height_bounds=height_bands[band_index],
                boxes=boxes,
                geometry=geometry,
                safety=safety,
                actual_trace_mode=actual_trace_mode,
                reference_routes=reference_routes,
                public_sensor_poses=public_sensor_poses,
                camera_reference_routes=camera_reference_routes,
                camera_intrinsics_by_agent=camera_intrinsics_by_agent,
                camera_maximum_depth_m=camera_maximum_depth_m,
                opportunity_camera_viewpoint_routes=opportunity_camera_viewpoint_routes,
                # A rich G0D pool is deliberately not pre-thinned at the
                # final 9 m threshold.  The global maximin selector below
                # proves that final separation while retaining enough legal
                # points to search the actual City-Lite geometry.
                minimum_3d_separation_m=(
                    MIN_3D_SEPARATION_M
                    if profile == SPARSE_3D_STRESS_PROFILE
                    else float(sampling_contract["minimum_3d_separation_m"])
                ),
                pool_reserve_per_bin=int(sampling_contract["pool_reserve_per_bin"]),
            )
            pool_grid[sector_index][band_index] = pool
            feasibility_ledger[sector_index][band_index] = ledger
    capacities = [[len(pool_grid[sector][band]) for band in range(4)] for sector in range(4)]
    preliminary_quota, quota_allocator = _feasibility_aware_quota(
        profile=profile,
        desired=desired_quota,
        capacities=capacities,
    )
    # Pick all 32 points from one public candidate pool.  Per-bin capacities
    # alone cannot prove cross-bin 3-D clearance, so each choice is made under
    # the complete already-selected set.  The lexicographic objective remains
    # the predeclared sector/height marginal balance, with a geometry-only
    # stable tie-break; no target-bearing outcome is available here.
    quota = [[0 for _ in range(4)] for _ in range(4)]
    separation_rejections = 0
    used_candidate_indices: set[tuple[int, int, int]] = set()
    desired_sector = [sum(row) for row in desired_quota]
    desired_band = [sum(desired_quota[sector][band] for sector in range(4)) for band in range(4)]
    for _ in range(TARGET_COUNT):
        options: list[tuple[tuple[int, int, str], int, int]] = []
        for sector_index in range(4):
            for band_index in range(4):
                capacity_limit = (
                    int(desired_quota[sector_index][band_index])
                    if profile == SPARSE_3D_STRESS_PROFILE
                    else int(capacities[sector_index][band_index])
                )
                if quota[sector_index][band_index] >= capacity_limit:
                    continue
                trial = [list(row) for row in quota]
                trial[sector_index][band_index] += 1
                sector_total = [sum(row) for row in trial]
                band_total = [sum(trial[sector][band] for sector in range(4)) for band in range(4)]
                marginal_l1 = sum(abs(sector_total[index] - desired_sector[index]) for index in range(4))
                marginal_l1 += sum(abs(band_total[index] - desired_band[index]) for index in range(4))
                cell_overflow = sum(
                    max(0, trial[sector][band] - desired_quota[sector][band])
                    for sector in range(4) for band in range(4)
                )
                options.append(((marginal_l1, cell_overflow, _allocator_tiebreak(profile, sector_index, band_index)), sector_index, band_index))
        selected: tuple[tuple[float, float, float], int, int, tuple[float, float, float]] | None = None
        if profile == SPARSE_3D_STRESS_PROFILE:
            # Global deterministic farthest-point selection: unlike the
            # historical first-feasible path, choose the currently legal
            # target with the largest nearest-neighbour 3-D distance while
            # respecting the predeclared two-per-sector/layer quota.
            candidates: list[tuple[float, str, tuple[float, float, float], int, int, int, tuple[float, float, float]]] = []
            for _, sector_index, band_index in sorted(options):
                for candidate_index, (point, witness) in enumerate(pool_grid[sector_index][band_index]):
                    key = (sector_index, band_index, candidate_index)
                    if key in used_candidate_indices:
                        continue
                    nearest = min((_distance3(point, prior[0]) for prior in chosen), default=float("inf"))
                    if chosen and nearest < float(sampling_contract["minimum_3d_separation_m"]):
                        separation_rejections += 1
                        continue
                    tie = _canonical({"point": [round(value, 9) for value in point], "sector": sector_index, "band": band_index})
                    candidates.append((nearest, tie, point, sector_index, band_index, candidate_index, witness))
            if candidates:
                _, _, point, sector_index, band_index, candidate_index, witness = max(
                    candidates,
                    key=lambda row: (row[0], row[1]),
                )
                selected = (point, sector_index, band_index, witness)
                used_candidate_indices.add((sector_index, band_index, candidate_index))
        else:
            for _, sector_index, band_index in sorted(options):
                for candidate_index, (point, witness) in enumerate(pool_grid[sector_index][band_index]):
                    key = (sector_index, band_index, candidate_index)
                    if key in used_candidate_indices:
                        continue
                    if any(_distance3(point, prior[0]) < MIN_3D_SEPARATION_M for prior in chosen):
                        separation_rejections += 1
                        continue
                    selected = (point, sector_index, band_index, witness)
                    used_candidate_indices.add(key)
                    break
                if selected is not None:
                    break
        if selected is None:
            raise TargetGeometryError(
                "public feasibility pool has no remaining joint minimum-3-D-separation candidate: "
                f"quota={quota}, capacities={capacities}"
            )
        chosen.append(selected)
        quota[selected[1]][selected[2]] += 1
    sector_quota = [sum(row) for row in quota]
    height_band_quota = [sum(quota[sector][band] for sector in range(4)) for band in range(4)]
    if any(value <= 0 for value in sector_quota) or any(value <= 0 for value in height_band_quota):
        raise TargetGeometryError(f"joint public feasibility selection lost stratification: quota={quota}")
    quota_allocator.update(
        {
            "capacity_lexicographic_preallocation": preliminary_quota,
            "realized_xy_sector_by_height_band_quota": quota,
            "redistribution": [
                {
                    "sector_index": sector,
                    "height_band_index": band,
                    "desired_quota": int(desired_quota[sector][band]),
                    "feasible_candidate_capacity_lower_bound": int(capacities[sector][band]),
                    "allocated_quota": int(quota[sector][band]),
                }
                for sector in range(4) for band in range(4)
                if quota[sector][band] != desired_quota[sector][band]
            ],
            "sector_quota": sector_quota,
            "height_band_quota": height_band_quota,
            "four_sector_diversity_preserved": True,
            "four_height_band_diversity_preserved": True,
            "selection_mode": "joint_public_candidate_pool_minimum_3d_separation_v1",
        }
    )
    direct_detection_rejections = sum(
        int(dict(ledger.get("rejections") or {}).get(
            (
                "actual_default_camera_frustum_exposure"
                if profile == SPARSE_3D_STRESS_PROFILE
                else "actual_default_direct_detection" if actual_trace_mode else "planned_default_direct_detection"
            ),
            0,
        ))
        for row in feasibility_ledger for ledger in row
    )
    missing_alternative_sensor_witness_rejections = sum(
        int(dict(ledger.get("rejections") or {}).get(
            (
                "alternative_public_camera_frustum_witness"
                if profile == SPARSE_3D_STRESS_PROFILE
                else "alternative_public_sensor_witness"
            ),
            0,
        ))
        for row in feasibility_ledger for ledger in row
    )
    targets = [
        {"target_id": f"target_{index:02d}", "xyz_m": [round(value, 6) for value in point]}
        for index, (point, _, _, _) in enumerate(chosen)
    ]
    route_distances = [
        min(_route_distance(point, route) for route in reference_routes)
        for point, _, _, _ in chosen
    ]
    if profile == SPARSE_3D_STRESS_PROFILE:
        if (
            camera_reference_routes is None
            or camera_intrinsics_by_agent is None
            or camera_maximum_depth_m is None
            or opportunity_camera_viewpoint_routes is None
        ):
            raise TargetGeometryError("G0D final audit lost its default trace or bound v3 viewpoint route")
        direct_detection_counts = [
            _actual_camera_trace_frustum_exposure_count(
                point,
                camera_routes=camera_reference_routes,
                intrinsics_by_agent=camera_intrinsics_by_agent,
                maximum_depth_m=float(camera_maximum_depth_m),
                boxes=boxes,
                line_of_sight_clearance_m=float(safety["route_clearance_m"]),
            )
            for point, _, _, _ in chosen
        ]
        alternative_visibility_witness_counts = [
            _nondefault_bound_viewpoint_camera_witness_count(
                point,
                camera_routes=opportunity_camera_viewpoint_routes,
                intrinsics=camera_intrinsics_by_agent[0],
                maximum_depth_m=float(camera_maximum_depth_m),
                boxes=boxes,
                line_of_sight_clearance_m=float(safety["route_clearance_m"]),
            )
            for point, _, _, _ in chosen
        ]
    else:
        direct_detection_counts = [
            sum(
                (
                    _actual_trace_direct_detection_count(
                        point,
                        route=route,
                        boxes=boxes,
                        detection_range_m=float(safety["detection_range_m"]),
                        vertical_fov_min_deg=float(safety["vertical_fov_min_deg"]),
                        vertical_fov_max_deg=float(safety["vertical_fov_max_deg"]),
                        line_of_sight_clearance_m=float(safety["route_clearance_m"]),
                    )
                    if actual_trace_mode
                    else _route_direct_detection_count(
                        point,
                        route=route,
                        boxes=boxes,
                        detection_range_m=float(safety["detection_range_m"]),
                        vertical_fov_min_deg=float(safety["vertical_fov_min_deg"]),
                        vertical_fov_max_deg=float(safety["vertical_fov_max_deg"]),
                        line_of_sight_clearance_m=float(safety["route_clearance_m"]),
                    )
                )
                for route in reference_routes
            )
            for point, _, _, _ in chosen
        ]
        alternative_visibility_witness_counts = [
            _alternative_public_visibility_witness_count(
                point,
                public_sensor_poses=public_sensor_poses,
                reference_routes=reference_routes,
                boxes=boxes,
                safety=safety,
            )
            for point, _, _, _ in chosen
        ]
    pairwise = [_distance3(chosen[left][0], chosen[right][0]) for left in range(len(chosen)) for right in range(left + 1, len(chosen))]
    realized = [[0, 0, 0, 0] for _ in range(4)]
    for _, sector, band, _ in chosen:
        realized[sector][band] += 1
    audit = {
        "schema": (
            "md_qd_swarm_t32_city_lite_target_geometry_audit_v6"
            if unified_camera_plan_mode
            else "md_qd_swarm_t32_city_lite_target_geometry_audit_v5"
            if actual_trace_mode
            else "md_qd_swarm_t32_city_lite_target_geometry_audit_v3"
        ),
        "target_generation": (
            "camera_semantic_viewpoint_route_v3_unified_public_plan"
            if unified_camera_plan_mode
            else f"{ACTUAL_TRACE_VERSION}_u{actual_trace_updates}_semantic_smoke"
            if prefix_semantic_smoke
            else ACTUAL_TRACE_VERSION if actual_trace_mode else VERSION
        ),
        "target_sampler_source": _binding(Path(__file__)),
        "profile": profile_contract,
        "seed": int(seed),
        "geometry_source": obstacle_audit,
        "safety_contract": safety,
        "inflated_obstacle_clearance": {"xy_m": clearance_xy, "z_m": clearance_z},
        # Retain the historical key for readers, but make its semantics
        # explicit below: V6 has a predeclared desired quota and a public
        # feasibility-aware realized allocation.
        "fixed_xy_sector_by_height_band_quota": desired_quota,
        "desired_xy_sector_by_height_band_quota": desired_quota,
        "public_feasibility_quota_allocator": quota_allocator,
        "public_feasibility_pool_by_sector_by_height_band": feasibility_ledger,
        "realized_xy_sector_by_height_band_quota": realized,
        "height_band_bounds_m": [[low, high] for low, high in height_bands],
        "height_band_contract": height_contract,
        "minimum_3d_separation_m": float(sampling_contract["minimum_3d_separation_m"]),
        "minimum_realized_3d_separation_m": min(pairwise) if pairwise else 0.0,
        "all_targets_clear_of_inflated_obstacles": True,
        "all_targets_have_approach_witness": len(chosen) == TARGET_COUNT,
        "all_targets_have_visibility_witness": len(chosen) == TARGET_COUNT,
        "minimum_3d_separation_passed": bool(pairwise) and min(pairwise) >= float(sampling_contract["minimum_3d_separation_m"]),
        "stratified_quota_passed": realized == quota,
        "feasibility_aware_quota_passed": (
            realized == quota
            and sum(sum(row) for row in realized) == TARGET_COUNT
            and quota_allocator["four_sector_diversity_preserved"] is True
            and quota_allocator["four_height_band_diversity_preserved"] is True
        ),
        "four_sector_diversity_preserved": quota_allocator["four_sector_diversity_preserved"],
        "four_height_band_diversity_preserved": quota_allocator["four_height_band_diversity_preserved"],
        "minimum_selection_separation_rejections": int(separation_rejections),
        "nondefault_public_sensor_visibility_witness_count_by_target": (
            alternative_visibility_witness_counts
            if profile != SPARSE_3D_STRESS_PROFILE else []
        ),
        "nondefault_public_camera_frustum_witness_count_by_target": (
            alternative_visibility_witness_counts
            if profile == SPARSE_3D_STRESS_PROFILE else []
        ),
        "all_targets_have_nondefault_public_sensor_visibility_witness": (
            all(count > 0 for count in alternative_visibility_witness_counts)
            if profile != SPARSE_3D_STRESS_PROFILE else False
        ),
        "all_targets_have_nondefault_public_camera_frustum_witness": (
            all(count > 0 for count in alternative_visibility_witness_counts)
        ) if profile == SPARSE_3D_STRESS_PROFILE else False,
        "nondefault_public_sensor_visibility_witness_rejections": int(
            missing_alternative_sensor_witness_rejections
            if profile != SPARSE_3D_STRESS_PROFILE else 0
        ),
        "nondefault_public_camera_frustum_witness_rejections": int(
            missing_alternative_sensor_witness_rejections
            if profile == SPARSE_3D_STRESS_PROFILE else 0
        ),
        "target_detection_model": (
            "camera_semantic_discovery_v2_actual_camera_frustum_los_preflight"
            if profile == SPARSE_3D_STRESS_PROFILE
            else "evaluator_range_vertical_fov_line_of_sight_proxy_v1"
        ),
        "target_detection_model_is_raw_lidar_semantic_classifier": False,
        "target_visibility_predicate_source": (
            _binding(ROOT / "method" / "t32_qd_rl" / "camera_semantic_discovery.py")
            if profile == SPARSE_3D_STRESS_PROFILE else _binding(TARGET_VISIBILITY_SOURCE)
        ),
        "geometry_audit_source_bound": True,
        "target_coordinate_order_sha256": _canonical(targets),
    }
    if unified_camera_plan_mode:
        audit.update(
            {
                "unified_camera_viewpoint_route_plan": dict(opportunity_viewpoint_route_contract or {}),
                "camera_viewpoint_default_route_noncollapse_passed": sum(
                    distance <= 1.0e-6 for distance in route_distances
                ) == 0,
                "camera_viewpoint_default_route_min_distance_m": min(route_distances),
                "camera_viewpoint_default_route_median_distance_m": sorted(route_distances)[
                    len(route_distances) // 2
                ],
                "camera_viewpoint_default_frustum_exclusion": True,
                "camera_viewpoint_default_maximum_depth_m": float(camera_maximum_depth_m or 0.0),
                "camera_viewpoint_default_frustum_exposure_count_by_target": direct_detection_counts,
                "camera_viewpoint_default_frustum_exposure_count": int(sum(direct_detection_counts)),
                "camera_viewpoint_default_frustum_exclusion_passed": all(
                    count == 0 for count in direct_detection_counts
                ),
                "target_selection_rule": (
                    "legal_free_space_camera_semantic_viewpoint_route_v3_"
                    "public_default_exclusion_and_public_off_default_survey_witness"
                ),
            }
        )
    elif actual_trace_mode:
        actual_common = {
            "actual_default_reference_trace": dict(actual_reference_contract or {}),
            "actual_default_trace_min_distance_m": min(route_distances),
            "actual_default_trace_median_distance_m": sorted(route_distances)[len(route_distances) // 2],
            "actual_default_trace_noncollapse_passed": sum(
                distance <= 1.0e-6 for distance in route_distances
            ) == 0,
            "actual_default_trace_used_for_sampling": True,
            "actual_default_trace_semantic_smoke_prefix_updates": (
                int(actual_trace_updates) if prefix_semantic_smoke else None
            ),
        }
        if profile == SPARSE_3D_STRESS_PROFILE:
            audit.update(
                {
                    **actual_common,
                    "actual_default_camera_frustum_trace_exclusion": True,
                    "actual_default_camera_trace_maximum_depth_m": float(camera_maximum_depth_m or 0.0),
                    "actual_default_camera_frustum_exposure_count_by_target": direct_detection_counts,
                    "actual_default_camera_frustum_exposure_count": int(sum(direct_detection_counts)),
                    "actual_default_camera_frustum_exclusion_passed": all(
                        count == 0 for count in direct_detection_counts
                    ),
                    "actual_default_camera_frustum_exposure_rejections": int(direct_detection_rejections),
                    "pre_registered_opportunity_viewpoint_route": dict(
                        opportunity_viewpoint_route_contract or {}
                    ),
                    "target_selection_rule": "legal_free_space_off_target_free_actual_tiled_camera_trace_with_pre_registered_camera_semantic_viewpoint_route_v3_witness_and_confirmation_witness_v1",
                }
            )
        else:
            audit.update(
                {
                    **actual_common,
                    "actual_default_trace_detection_range_m": float(safety["detection_range_m"]),
                    "actual_default_trace_direct_detection_count_by_target": direct_detection_counts,
                    "actual_default_trace_direct_detection_count": int(sum(direct_detection_counts)),
                    "actual_default_trace_direct_detection_exclusion_passed": all(
                        count == 0 for count in direct_detection_counts
                    ),
                    "actual_default_trace_direct_detection_rejections": int(direct_detection_rejections),
                    "target_selection_rule": "legal_free_space_off_target_free_actual_default_root_pose_trace_with_nondefault_sensor_and_confirmation_witness_and_public_feasibility_aware_quota_v1",
                }
            )
    else:
        audit.update(
            {
                "planned_default_sensor_tube": dict(planned_default["contract"]),
                "planned_default_tube_min_distance_m": min(route_distances),
                "planned_default_tube_median_distance_m": sorted(route_distances)[len(route_distances) // 2],
                "planned_default_tube_detection_range_m": float(safety["detection_range_m"]),
                "planned_default_tube_direct_detection_count_by_target": direct_detection_counts,
                "planned_default_tube_direct_detection_count": int(sum(direct_detection_counts)),
                "planned_default_tube_direct_detection_exclusion_passed": all(count == 0 for count in direct_detection_counts),
                "planned_default_tube_direct_detection_rejections": int(direct_detection_rejections),
                "planned_default_tube_noncollapse_passed": (
                    sum(distance <= 1.0e-6 for distance in route_distances) == 0
                ),
                "planned_default_tube_used_for_sampling": True,
                "target_selection_rule": "legal_free_space_off_fixed_default_planned_sensor_tube_with_nondefault_sensor_and_confirmation_witness",
            }
        )
    required_passes = (
        "all_targets_clear_of_inflated_obstacles",
        "all_targets_have_approach_witness",
        "all_targets_have_visibility_witness",
        "minimum_3d_separation_passed",
        "stratified_quota_passed",
        (
            "camera_viewpoint_default_route_noncollapse_passed"
            if unified_camera_plan_mode
            else "actual_default_trace_noncollapse_passed"
            if actual_trace_mode
            else "planned_default_tube_noncollapse_passed"
        ),
        (
            "camera_viewpoint_default_frustum_exclusion_passed"
            if unified_camera_plan_mode
            else "actual_default_camera_frustum_exclusion_passed"
            if profile == SPARSE_3D_STRESS_PROFILE
            else "actual_default_trace_direct_detection_exclusion_passed"
            if actual_trace_mode
            else "planned_default_tube_direct_detection_exclusion_passed"
        ),
        (
            "all_targets_have_nondefault_public_camera_frustum_witness"
            if profile == SPARSE_3D_STRESS_PROFILE
            else "all_targets_have_nondefault_public_sensor_visibility_witness"
        ),
    )
    failed_passes = [key for key in required_passes if audit.get(key) is not True]
    if failed_passes:
        raise TargetGeometryError(f"legal free-space target audit did not pass: {failed_passes}")
    return targets, audit
