"""Active full-city geometry helpers used by the E8g live runner.

The helpers build an invisible AABB aggregate for the IsaacLab RayCaster and
extract conservative live-stage boxes for route safety.  They deliberately do
not claim triangle-mesh collision fidelity.
"""

from __future__ import annotations

from collections import Counter
import math
from typing import Any


FULL_CITY_RAYCAST_MESH_PATH = "/World/E8FullCityRayCasterAggregate/full_city_boundable_bbox_raycast_mesh"


def _box_mesh_vertices_and_faces(
    box_min: list[float], box_max: list[float], *, vertex_offset: int,
) -> tuple[list[tuple[float, float, float]], list[int], list[int]]:
    """Return a closed twelve-triangle mesh for one axis-aligned box.

    This intentionally lives in the active geometry module so the live E8g
    RayCaster aggregate cannot depend on an archived sensor-map smoke.
    """
    if len(box_min) != 3 or len(box_max) != 3:
        raise ValueError("AABB mesh builder requires exactly three min/max coordinates")
    minimum = [float(value) for value in box_min]
    maximum = [float(value) for value in box_max]
    if not all(math.isfinite(value) for value in [*minimum, *maximum]):
        raise ValueError("AABB mesh builder requires finite coordinates")
    if any(minimum[index] > maximum[index] for index in range(3)):
        raise ValueError("AABB mesh builder requires min <= max on every axis")
    xmin, ymin, zmin = minimum
    xmax, ymax, zmax = maximum
    vertices = [
        (xmin, ymin, zmin), (xmax, ymin, zmin), (xmax, ymax, zmin), (xmin, ymax, zmin),
        (xmin, ymin, zmax), (xmax, ymin, zmax), (xmax, ymax, zmax), (xmin, ymax, zmax),
    ]
    faces = (
        (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
        (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7),
    )
    return vertices, [3] * len(faces), [vertex_offset + vertex for face in faces for vertex in face]


def _aabb_overlaps_volume(box_min: list[float], box_max: list[float], volume: list[float], margin: float) -> bool:
    xmin, xmax, ymin, ymax, zmin, zmax = [float(value) for value in volume[:6]]
    return not (
        float(box_max[0]) < xmin - margin
        or float(box_min[0]) > xmax + margin
        or float(box_max[1]) < ymin - margin
        or float(box_min[1]) > ymax + margin
        or float(box_max[2]) < zmin - margin
        or float(box_min[2]) > zmax + margin
    )


def _is_excluded_path(path: str) -> bool:
    return any(token in path for token in (
        "/Mission/Targets", "/Mission/ReferenceRoute", "/Mission/RouteTubes",
        "/Mission/Debug", "/Mission/SearchRegion", "/Mission/Starts",
        "/Materials", "/Render", "/Lights",
    ))


def _is_excluded_motion_path(path: str) -> bool:
    lowered = path.lower()
    return any(token in lowered for token in (
        "/mission/", "/materials", "/render", "/lights", "targetmarker",
        "routebeacon", "startmarker", "/drones/", "cf2x", "camera",
        "rectlight", "cylinderlight", "disklight", "distantlight", "domelight",
        "glass", "window", "door", "frosted", "emissive", "warning_light",
        "lamppost", "lamp_post", "/grass/", "/foliage/", "bush", "tree_",
        "road", "street", "sidewalk", "asphalt", "terrain", "ground",
        "crosswalk", "lane", "curb",
    ))


def _is_structural_motion_box(box: dict[str, Any]) -> bool:
    path = str(box.get("path") or "")
    if _is_excluded_motion_path(path):
        return False
    minimum, maximum = box["min"], box["max"]
    sizes = [float(maximum[index]) - float(minimum[index]) for index in range(3)]
    if not any(token in path.lower() for token in (
        "building", "wall", "facade", "tower", "rubble", "debris", "skybridge",
        "obstacle", "cube", "roof", "column", "pillar", "fence",
    )):
        return False
    extents = sorted(sizes, reverse=True)
    return extents[0] * extents[1] >= 0.25 and extents[0] >= 0.5


def _live_stage_and_cache() -> tuple[Any, Any, Any]:
    import omni.usd
    from pxr import Usd, UsdGeom

    stage = omni.usd.get_context().get_stage()
    if stage is None:
        raise RuntimeError("live USD stage is required for full-city geometry")
    cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
        useExtentsHint=True,
    )
    return stage, cache, UsdGeom


def _box_for_prim(prim: Any, cache: Any) -> tuple[list[float], list[float], list[float]] | None:
    try:
        aligned = cache.ComputeWorldBound(prim).ComputeAlignedBox()
    except Exception:
        return None
    minimum, maximum = aligned.GetMin(), aligned.GetMax()
    box_min = [float(minimum[0]), float(minimum[1]), float(minimum[2])]
    box_max = [float(maximum[0]), float(maximum[1]), float(maximum[2])]
    return box_min, box_max, [box_max[index] - box_min[index] for index in range(3)]


def _valid_box(
    box_min: list[float], box_max: list[float], extents: list[float], volume: list[float],
    *, volume_margin_m: float, min_box_extent_m: float, max_box_extent_m: float,
) -> bool:
    return (
        all(math.isfinite(value) for value in [*box_min, *box_max, *extents])
        and max(extents) >= float(min_box_extent_m)
        and max(extents) <= float(max_box_extent_m)
        and min(extents) >= 0.0
        and _aabb_overlaps_volume(box_min, box_max, volume, float(volume_margin_m))
    )


def _city_kind(path: str) -> str | None:
    city_roots = (
        "/World/StaticScene/City/Rivermark",
        "/World/City/Rivermark",
        "/World/StaticScene/RivermarkLayout",
        "/World/RivermarkLayout",
    )
    task_roots = ("/World/StaticScene/CityTaskObstacles", "/World/CityTaskObstacles")
    if any(path == root or path.startswith(root + "/") for root in city_roots):
        return "rivermark_city"
    if any(path == root or path.startswith(root + "/") for root in task_roots):
        return "public_task_obstacle"
    return None


def _load_full_city_motion_boxes_from_stage(
    public_manifest: dict[str, Any], *, volume_margin_m: float,
    min_box_extent_m: float, max_box_extent_m: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract conservative live-stage AABBs for route/LOS guards."""

    stage, cache, usd_geom = _live_stage_and_cache()
    volume = [float(value) for value in public_manifest.get("formal_scoring_volume_m") or []]
    if len(volume) < 6:
        raise ValueError("public manifest lacks formal_scoring_volume_m")
    boxes: list[dict[str, Any]] = []
    skipped: Counter[str] = Counter()
    type_counts: Counter[str] = Counter()
    candidates = 0
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        source = _city_kind(path)
        if source is None:
            continue
        if _is_excluded_motion_path(path):
            skipped["excluded_path"] += 1
            continue
        candidates += 1
        if not prim.IsValid() or not prim.IsActive() or not prim.IsDefined():
            skipped["inactive_or_invalid"] += 1
            continue
        if not prim.IsA(usd_geom.Boundable):
            skipped["not_boundable"] += 1
            continue
        type_counts[str(prim.GetTypeName())] += 1
        values = _box_for_prim(prim, cache)
        if values is None:
            skipped["bbox_error"] += 1
            continue
        box_min, box_max, extents = values
        if not _valid_box(
            box_min, box_max, extents, volume, volume_margin_m=volume_margin_m,
            min_box_extent_m=min_box_extent_m, max_box_extent_m=max_box_extent_m,
        ):
            skipped["bad_or_outside"] += 1
            continue
        boxes.append({
            "path": path, "type_name": str(prim.GetTypeName()), "source": source,
            "min": box_min, "max": box_max, "size": extents,
            "diag_m": float(math.sqrt(sum(value * value for value in extents))),
        })
    return boxes, {
        "motion_box_source": "live_stage_full_city_boundable_aabb_v1",
        "candidate_city_or_task_prim_count": candidates,
        "full_city_motion_box_count": len(boxes),
        "structural_motion_box_count": sum(_is_structural_motion_box(box) for box in boxes),
        "skipped_counts": dict(skipped), "type_counts": dict(type_counts.most_common(32)),
        "volume_margin_m": float(volume_margin_m),
        "min_box_extent_m": float(min_box_extent_m),
        "max_box_extent_m": float(max_box_extent_m),
        "exact_triangle_mesh_collision_claim_allowed": False,
    }


def _create_full_city_raycast_aggregate(
    public_manifest: dict[str, Any], *, max_boxes: int, volume_margin_m: float,
    min_box_extent_m: float, max_box_extent_m: float,
) -> tuple[list[str], dict[str, Any]]:
    """Build the single invisible AABB mesh required by the installed RayCaster."""

    stage, cache, usd_geom = _live_stage_and_cache()
    volume = [float(value) for value in public_manifest.get("formal_scoring_volume_m") or []]
    if len(volume) < 6:
        raise ValueError("public manifest lacks formal_scoring_volume_m")
    vertices: list[Any] = []
    counts: list[int] = []
    indices: list[int] = []
    preview: list[dict[str, Any]] = []
    skipped: Counter[str] = Counter()
    candidates = rivermark = task_obstacles = 0
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        source = _city_kind(path)
        if source is None or _is_excluded_path(path):
            continue
        candidates += 1
        if not prim.IsValid() or not prim.IsActive() or not prim.IsDefined() or not prim.IsA(usd_geom.Boundable):
            skipped["invalid_or_not_boundable"] += 1
            continue
        values = _box_for_prim(prim, cache)
        if values is None:
            skipped["bbox_error"] += 1
            continue
        box_min, box_max, extents = values
        if not _valid_box(
            box_min, box_max, extents, volume, volume_margin_m=volume_margin_m,
            min_box_extent_m=min_box_extent_m, max_box_extent_m=max_box_extent_m,
        ):
            skipped["bad_or_outside"] += 1
            continue
        if len(counts) // 12 >= int(max_boxes):
            skipped["max_boxes_reached"] += 1
            continue
        box_vertices, box_counts, box_indices = _box_mesh_vertices_and_faces(
            box_min, box_max, vertex_offset=len(vertices),
        )
        vertices.extend(box_vertices)
        counts.extend(box_counts)
        indices.extend(box_indices)
        rivermark += int(source == "rivermark_city")
        task_obstacles += int(source == "public_task_obstacle")
        if len(preview) < 80:
            preview.append({
                "path": path, "type_name": str(prim.GetTypeName()), "source": source,
                "box_min": box_min, "box_max": box_max, "extent_m": extents,
            })
    if not vertices:
        raise RuntimeError(f"no full-city boundable boxes available (candidates={candidates}, skipped={dict(skipped)})")
    usd_geom.Xform.Define(stage, "/World/E8FullCityRayCasterAggregate")
    mesh = usd_geom.Mesh.Define(stage, FULL_CITY_RAYCAST_MESH_PATH)
    mesh.CreatePointsAttr(vertices)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateDoubleSidedAttr(True)
    usd_geom.Imageable(mesh.GetPrim()).MakeInvisible()
    selected = [FULL_CITY_RAYCAST_MESH_PATH]
    return selected, {
        "raycaster_single_mesh_limitation": True,
        "raycaster_target_selection_mode": "full_city_boundable_bbox_aggregate_mesh",
        "selected_raycast_mesh_prims": selected,
        "raycast_aggregate_mesh_path": FULL_CITY_RAYCAST_MESH_PATH,
        "aggregate_source_includes_rivermark_city_reference": rivermark > 0,
        "aggregate_source_includes_public_task_obstacles": task_obstacles > 0,
        "candidate_city_or_task_prim_count": candidates,
        "aggregate_source_box_count": len(counts) // 12,
        "aggregate_rivermark_box_count": rivermark,
        "aggregate_task_obstacle_box_count": task_obstacles,
        "aggregate_vertex_count": len(vertices), "aggregate_triangle_count": len(counts),
        "aggregate_preview_source_boxes": preview, "skipped_counts": dict(skipped),
        "volume_margin_m": float(volume_margin_m),
        "min_box_extent_m": float(min_box_extent_m),
        "max_box_extent_m": float(max_box_extent_m),
        "full_city_multi_mesh_raycast_aggregation_required_before_formal_training": False,
        "exact_triangle_mesh_collision_claim_allowed": False,
    }
