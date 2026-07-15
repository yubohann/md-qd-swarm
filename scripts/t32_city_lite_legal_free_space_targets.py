"""Deterministic evaluator-only City-Lite legal-free-space target sampler.

This module deliberately has no SimulationApp/Kit dependency.  It composes the
current final City-Lite USD through the no-app OpenUSD bootstrap, samples only
from its collision/structural free space, and returns evaluator-only target
coordinates plus a coordinate-free audit.  The reference route is consulted
only after sampling to detect a degenerate all-on-route layout; it is never an
input to target selection or ranking.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
import math
from pathlib import Path
import random
from typing import Any

import derive_t32_rivermark_city_lite as city_lite


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"
VERSION = "city_lite_legal_free_space_stratified_v2"
TARGET_COUNT = 32
MIN_3D_SEPARATION_M = 3.0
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


def _confirmation_witness(point: tuple[float, float, float], *, boxes: list[dict[str, Any]], geometry: dict[str, Any], clearance_xy: float, clearance_z: float, standoff_xy: float, standoff_z: float) -> tuple[float, float, float] | None:
    xmin, xmax, ymin, ymax, _, _ = (float(value) for value in geometry["formal_scoring_volume_m"])
    zmin, zmax = (float(value) for value in geometry["flight_command_envelope_m"])
    offsets = ((standoff_xy, 0.0, 0.0), (-standoff_xy, 0.0, 0.0), (0.0, standoff_xy, 0.0), (0.0, -standoff_xy, 0.0), (0.0, 0.0, standoff_z), (0.0, 0.0, -standoff_z))
    for dx, dy, dz in offsets:
        witness = (point[0] + dx, point[1] + dy, point[2] + dz)
        if not (xmin <= witness[0] <= xmax and ymin <= witness[1] <= ymax and zmin <= witness[2] <= zmax):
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


def _quota(profile: str) -> list[list[int]]:
    # Rows are southwest, southeast, northwest, northeast public XY sectors;
    # columns are the four fixed legal height bands.  G1's sparse northeast
    # tail and altered layer totals realize F3/F1 without consulting any route.
    if profile == "G0":
        return [[2, 2, 2, 2] for _ in range(4)]
    if profile == "G1":
        return [[2, 3, 3, 2], [1, 3, 4, 2], [2, 2, 2, 2], [1, 1, 1, 1]]
    raise TargetGeometryError(f"unknown pre-registered target geometry profile: {profile}")


def _profile_contract(profile: str) -> dict[str, Any]:
    quota = _quota(profile)
    if profile == "G0":
        return {
            "profile_id": "g0_neutral_balanced_legal_free_space_v2",
            "target_geometry_contract": "city_lite_g0_legal_free_space_stratified_v2",
            "f1_altitude_layer_decoupling": {"height_band_quota": [sum(row[index] for row in quota) for index in range(4)], "mode": "balanced_fixed_legal_free_space"},
            "f3_far_sector_sparse_tail": {"sector_quota": [sum(row) for row in quota], "mode": "neutral_balanced_public_xy"},
        }
    return {
        "profile_id": "g1_f1_f3_legal_free_space_v2",
        "target_geometry_contract": "city_lite_g1_legal_free_space_stratified_v2",
        "f1_altitude_layer_decoupling": {"height_band_quota": [sum(row[index] for row in quota) for index in range(4)], "mode": "pre_registered_legal_free_space_layer_rebalance"},
        "f3_far_sector_sparse_tail": {"sector_quota": [sum(row) for row in quota], "mode": "pre_registered_northeast_far_sector_sparse_tail_from_public_start_frame"},
    }


def audit_is_current(audit: dict[str, Any], *, final_usd: Path, profile: str) -> bool:
    """Fail closed when an evaluator target audit is stale or source-unbound."""

    try:
        source = dict(audit.get("target_sampler_source") or {})
        geometry_source = dict(audit.get("geometry_source") or {})
        return (
            audit.get("target_generation") == VERSION
            and source == _binding(Path(__file__))
            and dict(geometry_source.get("final_usd") or {}) == _binding(final_usd)
            and dict(audit.get("profile") or {}) == _profile_contract(profile)
            and dict(audit.get("safety_contract") or {}) == _parser_defaults()
            and audit.get("geometry_audit_source_bound") is True
        )
    except (OSError, TargetGeometryError, TypeError, ValueError):
        return False


def generate(*, seed: int, final_usd: Path, geometry: dict[str, Any], profile: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate 32 deterministic, stratified and independently witnessable targets."""

    final_usd = final_usd.resolve()
    if not final_usd.is_file():
        raise TargetGeometryError(f"final City-Lite USD is missing: {final_usd}")
    safety = _parser_defaults()
    boxes, obstacle_audit = _obstacle_boxes(final_usd=final_usd, geometry=geometry)
    profile_contract = _profile_contract(profile)
    quota = _quota(profile)
    if sum(sum(row) for row in quota) != TARGET_COUNT:
        raise TargetGeometryError("pre-registered sector/height quota does not total 32")
    xmin, xmax, ymin, ymax, _, _ = (float(value) for value in geometry["formal_scoring_volume_m"])
    command_floor, command_ceiling = (float(value) for value in geometry["flight_command_envelope_m"])
    z_margin = float(safety["defaults_m"]["target-confirmation-standoff-z"]) + float(safety["route_clearance_m"])
    inner_floor, inner_ceiling = command_floor + z_margin, command_ceiling - z_margin
    if inner_floor >= inner_ceiling:
        raise TargetGeometryError("flight command envelope cannot contain a standoff-safe target height")
    xsplit, ysplit = (xmin + xmax) * 0.5, (ymin + ymax) * 0.5
    sectors = ((xmin, xsplit, ymin, ysplit), (xsplit, xmax, ymin, ysplit), (xmin, xsplit, ysplit, ymax), (xsplit, xmax, ysplit, ymax))
    height_edges = [inner_floor + (inner_ceiling - inner_floor) * index / 4.0 for index in range(5)]
    rng = random.Random(int(seed) ^ (0x36A1B5 if profile == "G1" else 0x19C3E7))
    chosen: list[tuple[tuple[float, float, float], int, int, tuple[float, float, float]]] = []
    clearance_xy, clearance_z = float(safety["target_inflation_xy_m"]), float(safety["target_inflation_z_m"])
    standoff_xy = float(safety["defaults_m"]["target-confirmation-standoff-xy"])
    standoff_z = float(safety["defaults_m"]["target-confirmation-standoff-z"])
    for sector_index, row in enumerate(quota):
        sxmin, sxmax, symin, symax = sectors[sector_index]
        for band_index, count in enumerate(row):
            for _ in range(count):
                selected: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
                for _attempt in range(6000):
                    point = (
                        rng.uniform(sxmin + 0.25, sxmax - 0.25),
                        rng.uniform(symin + 0.25, symax - 0.25),
                        rng.uniform(height_edges[band_index] + 0.05, height_edges[band_index + 1] - 0.05),
                    )
                    if not _clear(point, boxes, xy=clearance_xy, z=clearance_z):
                        continue
                    if any(_distance3(point, prior[0]) < MIN_3D_SEPARATION_M for prior in chosen):
                        continue
                    witness = _confirmation_witness(
                        point, boxes=boxes, geometry=geometry, clearance_xy=float(safety["route_clearance_m"]),
                        clearance_z=float(safety["route_clearance_m"]), standoff_xy=standoff_xy, standoff_z=standoff_z,
                    )
                    if witness is not None:
                        selected = point, witness
                        break
                if selected is None:
                    raise TargetGeometryError(f"no legal free-space target found for fixed sector={sector_index}, height_band={band_index}")
                chosen.append((selected[0], sector_index, band_index, selected[1]))
    targets = [
        {"target_id": f"target_{index:02d}", "xyz_m": [round(value, 6) for value in point]}
        for index, (point, _, _, _) in enumerate(chosen)
    ]
    route = list(geometry["reference_route_points"])
    route_distances = [_route_distance(point, route) for point, _, _, _ in chosen]
    pairwise = [_distance3(chosen[left][0], chosen[right][0]) for left in range(len(chosen)) for right in range(left + 1, len(chosen))]
    realized = [[0, 0, 0, 0] for _ in range(4)]
    for _, sector, band, _ in chosen:
        realized[sector][band] += 1
    audit = {
        "schema": "md_qd_swarm_t32_city_lite_target_geometry_audit_v2",
        "target_generation": VERSION,
        "target_sampler_source": _binding(Path(__file__)),
        "profile": profile_contract,
        "seed": int(seed),
        "geometry_source": obstacle_audit,
        "safety_contract": safety,
        "inflated_obstacle_clearance": {"xy_m": clearance_xy, "z_m": clearance_z},
        "fixed_xy_sector_by_height_band_quota": quota,
        "realized_xy_sector_by_height_band_quota": realized,
        "height_band_bounds_m": [[height_edges[index], height_edges[index + 1]] for index in range(4)],
        "minimum_3d_separation_m": MIN_3D_SEPARATION_M,
        "minimum_realized_3d_separation_m": min(pairwise) if pairwise else 0.0,
        "all_targets_clear_of_inflated_obstacles": True,
        "all_targets_have_approach_witness": len(chosen) == TARGET_COUNT,
        "all_targets_have_visibility_witness": len(chosen) == TARGET_COUNT,
        "minimum_3d_separation_passed": bool(pairwise) and min(pairwise) >= MIN_3D_SEPARATION_M,
        "stratified_quota_passed": realized == quota,
        "reference_route_min_distance_m": min(route_distances),
        "reference_route_median_distance_m": sorted(route_distances)[len(route_distances) // 2],
        "reference_route_noncollapse_passed": sum(distance <= 1.0e-6 for distance in route_distances) == 0 and sum(distance > 2.0 for distance in route_distances) >= 24,
        "reference_route_used_for_sampling": False,
        "geometry_audit_source_bound": True,
        "target_coordinate_order_sha256": _canonical(targets),
    }
    if not all((
        audit["all_targets_clear_of_inflated_obstacles"], audit["all_targets_have_approach_witness"],
        audit["all_targets_have_visibility_witness"], audit["minimum_3d_separation_passed"],
        audit["stratified_quota_passed"], audit["reference_route_noncollapse_passed"],
    )):
        raise TargetGeometryError("legal free-space target audit did not pass")
    return targets, audit
