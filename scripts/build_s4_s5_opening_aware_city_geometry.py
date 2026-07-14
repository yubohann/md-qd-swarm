"""Build opening-aware 3D geometry artifacts for S4/S5 city search.

This is a public-manifest-only Phase-B tool.  It separates the geometry used for
public routing/LOS from the stricter trajectory collision audit so route
topology is not accidentally deleted by coarse full-city motion AABBs.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PUBLIC_MANIFEST = (
    ROOT
    / "paper_notes"
    / "s4_s5_e10_target_density_manifolds_20260701"
    / "T16_seed2026070108"
    / "target_density_T16_seed2026070108_public_manifest.json"
)
DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / f"opening_aware_city_geometry_{datetime.now():%Y%m%d}"


GEOMETRY_SCHEMA = "md_qd_swarm_s4_s5_opening_aware_city_geometry_v1"
ROUTE_GEOMETRY_SOURCE = "opening_aware_route_graph_costs_v1"
LOS_GEOMETRY_SOURCE = "opening_aware_los_v1"
TRAJECTORY_GEOMETRY_SOURCE = "full_city_motion_boxes_v1"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _bootstrap_pxr(isaacsim_package_root: Path | None = None) -> None:
    """Make pxr importable in plain env_isaaclab Python when IsaacSim is pip-installed."""

    try:
        from pxr import Usd, UsdGeom  # noqa: F401

        return
    except Exception:
        pass

    candidates: list[Path] = []
    if isaacsim_package_root is not None:
        candidates.append(Path(isaacsim_package_root))
    try:
        import isaacsim  # type: ignore

        candidates.append(Path(isaacsim.__file__).resolve().parent)
    except Exception:
        pass

    for isaac_root in candidates:
        usd_libs = sorted((isaac_root / "extscache").glob("omni.usd.libs-*"))
        if not usd_libs:
            continue
        usd_lib = usd_libs[-1]
        dll_dirs = [isaac_root / "kit", usd_lib / "bin"]
        for dll_dir in dll_dirs:
            if dll_dir.is_dir():
                try:
                    os.add_dll_directory(str(dll_dir))
                except (AttributeError, OSError):
                    pass
        path_entries = [str(path) for path in dll_dirs if path.is_dir()]
        if path_entries:
            os.environ["PATH"] = os.pathsep.join(path_entries + [os.environ.get("PATH", "")])
        if str(usd_lib) not in sys.path:
            sys.path.insert(0, str(usd_lib))
        try:
            from pxr import Usd, UsdGeom  # noqa: F401

            return
        except Exception as exc:
            last_exc = exc
            continue
    raise RuntimeError(
        "Cannot import pxr. Run with IsaacSim Python or env_isaaclab plus IsaacSim "
        f"site package. Last error: {last_exc!r}" if "last_exc" in locals() else "Cannot import pxr."
    )


def _box_size(box: dict[str, Any]) -> tuple[float, float, float]:
    mn = box["min"]
    mx = box["max"]
    return (float(mx[0]) - float(mn[0]), float(mx[1]) - float(mn[1]), float(mx[2]) - float(mn[2]))


def _aabb_overlaps_volume(box_min: list[float], box_max: list[float], volume: list[float], margin: float) -> bool:
    xmin, xmax, ymin, ymax, zmin, zmax = [float(value) for value in volume[:6]]
    xmin -= float(margin)
    xmax += float(margin)
    ymin -= float(margin)
    ymax += float(margin)
    zmin -= float(margin)
    zmax += float(margin)
    return not (
        float(box_max[0]) < xmin
        or float(box_min[0]) > xmax
        or float(box_max[1]) < ymin
        or float(box_min[1]) > ymax
        or float(box_max[2]) < zmin
        or float(box_min[2]) > zmax
    )


def _is_ground_like(path: str) -> bool:
    lowered = path.lower()
    tokens = (
        "ground",
        "terrain",
        "road",
        "street",
        "asphalt",
        "sidewalk",
        "crosswalk",
        "lane",
        "curb",
        "foundation",
        "landscape",
        "grass",
    )
    return any(token in lowered for token in tokens)


def _is_debug_or_robot(path: str) -> bool:
    lowered = path.lower()
    tokens = (
        "/drones/",
        "cf2x",
        "targetmarker",
        "target_marker",
        "debug",
        "routebeacon",
        "route_beacon",
        "startmarker",
        "start_marker",
    )
    return any(token in lowered for token in tokens)


def _is_mission_or_helper(path: str) -> bool:
    lowered = str(path).lower()
    return (
        str(path).startswith("/World/Mission")
        or str(path).startswith("/World/Drones")
        or str(path).startswith("/World/Lights")
        or str(path).startswith("/Render")
        or "lamppost" in lowered
        or "lamp_post" in lowered
        or "cylinderlight" in lowered
        or "rectlight" in lowered
        or "disklight" in lowered
        or "telephone_wire" in lowered
    )


def _is_excluded_motion_path(path: str) -> bool:
    lowered = path.lower()
    tokens = (
        "/mission/",
        "/materials",
        "/render",
        "/lights",
        "targetmarker",
        "routebeacon",
        "startmarker",
        "/drones/",
        "cf2x",
        "camera",
        "rectlight",
        "cylinderlight",
        "disklight",
        "distantlight",
        "domelight",
        "glass",
        "window",
        "door",
        "storefront",
        "frosted",
        "emissive",
        "warning_light",
        "lamppost",
        "lamp_post",
        "telephone_wire",
        "/grass/",
        "/foliage/",
        "bush",
        "tree_",
        "road",
        "street",
        "sidewalk",
        "asphalt",
        "terrain",
        "ground",
        "crosswalk",
        "lane",
        "curb",
    )
    return any(token in lowered for token in tokens)


def _load_visual_obstacle_boxes(usd_path: Path, volume: list[float]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"Failed to open USD stage: {usd_path}")
    bbox_cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
        useExtentsHint=True,
    )
    boxes: list[dict[str, Any]] = []
    skipped: Counter[str] = Counter()
    type_counts: Counter[str] = Counter()
    failures: list[str] = []
    boundable_count = 0
    for prim in stage.Traverse():
        if not prim.IsActive() or not prim.IsA(UsdGeom.Boundable):
            continue
        boundable_count += 1
        path = str(prim.GetPath())
        if _is_mission_or_helper(path):
            skipped["mission_or_helper"] += 1
            continue
        if _is_ground_like(path):
            skipped["ground_like"] += 1
            continue
        if _is_debug_or_robot(path):
            skipped["debug_or_robot"] += 1
            continue
        try:
            aligned = bbox_cache.ComputeWorldBound(prim).ComputeAlignedBox()
            if aligned.IsEmpty():
                skipped["empty_bbox"] += 1
                continue
            mn = aligned.GetMin()
            mx = aligned.GetMax()
            box_min = [float(mn[0]), float(mn[1]), float(mn[2])]
            box_max = [float(mx[0]), float(mx[1]), float(mx[2])]
            sx, sy, sz = [box_max[index] - box_min[index] for index in range(3)]
            if sx <= 1.0e-4 or sy <= 1.0e-4 or sz <= 1.0e-4:
                skipped["degenerate"] += 1
                continue
            if not _aabb_overlaps_volume(box_min, box_max, volume, margin=0.0):
                skipped["outside_volume"] += 1
                continue
            type_name = str(prim.GetTypeName())
            type_counts[type_name] += 1
            boxes.append(
                {
                    "path": path,
                    "type_name": type_name,
                    "source": "visual_boundable",
                    "min": box_min,
                    "max": box_max,
                    "size": [sx, sy, sz],
                    "diag_m": float(math.sqrt(sx * sx + sy * sy + sz * sz)),
                }
            )
        except Exception as exc:
            skipped["bbox_error"] += 1
            failures.append(f"{path}: {exc!r}")
    summary = {
        "usd_path": str(usd_path),
        "boundable_prim_count": int(boundable_count),
        "visual_obstacle_box_count": len(boxes),
        "skipped_counts": dict(skipped),
        "type_counts": dict(type_counts),
        "bbox_failure_count": len(failures),
        "bbox_failures_first": failures[:16],
    }
    return boxes, summary


def _load_full_city_motion_boxes(
    usd_path: Path,
    volume: list[float],
    *,
    volume_margin_m: float,
    min_box_extent_m: float,
    max_box_extent_m: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"Failed to open USD stage: {usd_path}")
    bbox_cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
        useExtentsHint=True,
    )
    boxes: list[dict[str, Any]] = []
    skipped: Counter[str] = Counter()
    type_counts: Counter[str] = Counter()
    candidate_count = 0
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        in_rivermark = path.startswith("/World/StaticScene/City/Rivermark") or path.startswith(
            "/World/City/Rivermark"
        )
        in_task_obstacle = path.startswith("/World/StaticScene/CityTaskObstacles") or path.startswith(
            "/World/CityTaskObstacles"
        )
        if not (in_rivermark or in_task_obstacle):
            continue
        if _is_excluded_motion_path(path):
            skipped["excluded_path"] += 1
            continue
        candidate_count += 1
        if not prim.IsValid():
            skipped["invalid_prim"] += 1
            continue
        if not prim.IsActive() or not prim.IsDefined():
            skipped["inactive_or_undefined"] += 1
            continue
        if not prim.IsA(UsdGeom.Boundable):
            skipped["not_boundable"] += 1
            continue
        try:
            aligned = bbox_cache.ComputeWorldBound(prim).ComputeAlignedBox()
            if aligned.IsEmpty():
                skipped["empty_bbox"] += 1
                continue
            mn = aligned.GetMin()
            mx = aligned.GetMax()
            box_min = [float(mn[0]), float(mn[1]), float(mn[2])]
            box_max = [float(mx[0]), float(mx[1]), float(mx[2])]
            extents = [box_max[index] - box_min[index] for index in range(3)]
            if (
                not all(math.isfinite(value) for value in [*box_min, *box_max, *extents])
                or max(extents) < float(min_box_extent_m)
                or max(extents) > float(max_box_extent_m)
                or min(extents) < 0.0
            ):
                skipped["bad_extent"] += 1
                continue
            if not _aabb_overlaps_volume(box_min, box_max, volume, float(volume_margin_m)):
                skipped["outside_volume"] += 1
                continue
            type_name = str(prim.GetTypeName())
            type_counts[type_name] += 1
            boxes.append(
                {
                    "path": path,
                    "type_name": type_name,
                    "source": "rivermark_city" if in_rivermark else "public_task_obstacle",
                    "min": box_min,
                    "max": box_max,
                    "size": extents,
                    "diag_m": float(math.sqrt(sum(float(value) * float(value) for value in extents))),
                }
            )
        except Exception:
            skipped["bbox_error"] += 1
    summary = {
        "usd_path": str(usd_path),
        "candidate_city_or_task_prim_count": int(candidate_count),
        "full_city_box_count": len(boxes),
        "skipped_counts": dict(skipped),
        "type_counts": dict(type_counts),
        "volume_margin_m": float(volume_margin_m),
        "min_box_extent_m": float(min_box_extent_m),
        "max_box_extent_m": float(max_box_extent_m),
    }
    return boxes, summary


def _load_reaudit_geometry_artifact(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    payload = _read_json(path)
    visual_boxes = [dict(box) for box in payload.get("visual_boxes") or []]
    if not visual_boxes:
        visual_boxes = [dict(box) for box in payload.get("blocking_boxes") or []]
    structural_boxes = [dict(box) for box in payload.get("structural_boxes_first") or []]
    for box in visual_boxes:
        box.setdefault("source", "live_reaudit_visual_box")
    for box in structural_boxes:
        box.setdefault("source", "live_reaudit_structural_candidate")
    visual_summary = dict(payload.get("visual_summary") or {})
    visual_summary["source_geometry_artifact"] = str(path)
    visual_summary["source_geometry_artifact_sha256"] = _sha256_file(path)
    visual_summary["source_geometry_artifact_visual_box_count"] = len(visual_boxes)
    visual_summary["source_geometry_artifact_blocking_box_count"] = int(payload.get("blocking_box_count") or 0)
    visual_summary["source_geometry_artifact_opening_candidate_box_count"] = int(
        payload.get("opening_candidate_box_count") or 0
    )
    motion_summary = dict(payload.get("full_city_summary") or {})
    motion_summary["source_geometry_artifact"] = str(path)
    motion_summary["source_geometry_artifact_sha256"] = _sha256_file(path)
    motion_summary["source_geometry_artifact_structural_box_count"] = len(structural_boxes)
    return visual_boxes, structural_boxes, visual_summary, motion_summary


def _classify_box(box: dict[str, Any]) -> tuple[str, str]:
    path = str(box.get("path") or "")
    lowered = path.lower()
    sx, sy, sz = _box_size(box)
    max_extent = max(sx, sy, sz)
    footprint = max(0.0, sx * sy)

    if any(token in lowered for token in ("door", "entry", "entrance", "storefront", "portal")):
        return "door_or_storefront_entry", "opening_token"
    if any(token in lowered for token in ("glass", "window", "frosted", "transparent")):
        return "window_or_glass", "transparent_token"
    if any(token in lowered for token in ("rectlight", "disklight", "cylinderlight", "warning_light", "lamp", "light")):
        return "decorative_nonblocking", "light_token"
    if any(token in lowered for token in ("telephone_wire", "wire", "cable", "signage", "sign_")):
        return "decorative_nonblocking", "decorative_token"
    if any(token in lowered for token in ("/foliage/", "/grass/", "tree_", "bush", "shrub")):
        return "vegetation", "vegetation_token"
    if max_extent < 1.20 and footprint < 1.50 and "citytaskobstacles" not in lowered:
        return "small_prop", "small_extent"
    if "citytaskobstacles" in lowered:
        return "solid_structural", "public_task_obstacle"

    structural_tokens = (
        "building",
        "wall",
        "soundwall",
        "facade",
        "tower",
        "rubble",
        "debris",
        "skybridge",
        "obstacle",
        "cube",
        "roof",
        "column",
        "pillar",
        "fence",
        "barrier",
    )
    if any(token in lowered for token in structural_tokens):
        if footprint >= 0.25 and max_extent >= 0.5:
            return "solid_structural", "structural_token"
    if any(token in lowered for token in ("emissive", "opaque__emissive")):
        return "window_or_glass", "emissive_surface_token"
    return "unknown_conservative", "no_class_token"


def _with_classification(boxes: list[dict[str, Any]], *, source_layer: str) -> list[dict[str, Any]]:
    classified: list[dict[str, Any]] = []
    for box in boxes:
        box_class, reason = _classify_box(box)
        item = dict(box)
        item["geometry_class"] = box_class
        item["classification_reason"] = reason
        item["source_layer"] = source_layer
        classified.append(item)
    return classified


def _dedupe_boxes(boxes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, tuple[float, ...], tuple[float, ...]]] = set()
    result: list[dict[str, Any]] = []
    for box in boxes:
        key = (
            str(box.get("path") or ""),
            tuple(round(float(value), 6) for value in box.get("min", [])),
            tuple(round(float(value), 6) for value in box.get("max", [])),
        )
        if key in seen:
            continue
        seen.add(key)
        result.append(box)
    return result


def _summarize_classes(boxes: list[dict[str, Any]]) -> dict[str, int]:
    return dict(Counter(str(box.get("geometry_class") or "unclassified") for box in boxes))


def build_opening_aware_geometry(args: argparse.Namespace) -> dict[str, Any]:
    public_manifest_path = Path(args.public_manifest).resolve()
    public_manifest = _read_json(public_manifest_path)
    if "targets" in public_manifest or "source_scene_manifest_path" in public_manifest:
        raise ValueError("Public manifest leaks hidden target fields or source manifest path")
    volume = [float(value) for value in public_manifest.get("formal_scoring_volume_m") or []]
    if len(volume) < 6:
        raise ValueError("public manifest lacks formal_scoring_volume_m")
    usd_path = Path(str(public_manifest.get("usd_path") or "")).resolve()
    if not usd_path.is_file():
        raise FileNotFoundError(f"USD path missing: {usd_path}")

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    source_geometry_artifact = Path(args.source_geometry_artifact).resolve() if args.source_geometry_artifact else None
    if source_geometry_artifact is not None:
        if not source_geometry_artifact.is_file():
            raise FileNotFoundError(f"source geometry artifact missing: {source_geometry_artifact}")
        visual_boxes, motion_boxes, visual_summary, motion_summary = _load_reaudit_geometry_artifact(
            source_geometry_artifact
        )
        geometry_extraction_source = "live_pxr_reaudit_artifact"
    else:
        _bootstrap_pxr(Path(args.isaacsim_package_root) if args.isaacsim_package_root else None)
        visual_boxes, visual_summary = _load_visual_obstacle_boxes(usd_path, volume)
        motion_boxes, motion_summary = _load_full_city_motion_boxes(
            usd_path,
            volume,
            volume_margin_m=float(args.volume_margin_m),
            min_box_extent_m=float(args.min_box_extent_m),
            max_box_extent_m=float(args.max_box_extent_m),
        )
        geometry_extraction_source = "offline_usd_stage"
    classified_visual = _with_classification(visual_boxes, source_layer=f"{geometry_extraction_source}:visual")
    classified_motion = _with_classification(motion_boxes, source_layer=f"{geometry_extraction_source}:motion")

    all_classified = _dedupe_boxes([*classified_motion, *classified_visual])
    structural_collision_boxes = [
        box for box in all_classified if str(box.get("geometry_class")) == "solid_structural"
    ]
    opening_boxes = [
        box
        for box in all_classified
        if str(box.get("geometry_class")) in {"door_or_storefront_entry", "window_or_glass"}
    ]
    unknown_boxes = [
        box for box in all_classified if str(box.get("geometry_class")) == "unknown_conservative"
    ]
    decorative_boxes = [
        box
        for box in all_classified
        if str(box.get("geometry_class")) in {"decorative_nonblocking", "small_prop", "vegetation"}
    ]

    opening_hard_path_tokens = [
        str(box.get("path"))
        for box in structural_collision_boxes
        if any(token in str(box.get("path") or "").lower() for token in ("door", "window", "glass", "storefront", "frosted"))
    ]
    large_ambiguous = [
        box
        for box in unknown_boxes
        if float(box.get("diag_m", 0.0)) >= float(args.large_unknown_diag_m)
        or max(_box_size(box)) >= float(args.large_unknown_extent_m)
    ]
    route_soft_cost_boxes = [*opening_boxes, *unknown_boxes]
    los_hard_boxes = list(structural_collision_boxes)

    contract = {
        "schema": GEOMETRY_SCHEMA,
        "built_at_utc": _utc_now_iso(),
        "public_manifest": str(public_manifest_path),
        "public_manifest_sha256": _sha256_file(public_manifest_path),
        "usd_path": str(usd_path),
        "usd_sha256": _sha256_file(usd_path),
        "target_coordinates_used": False,
        "hidden_manifest_used": False,
        "geometry_extraction_source": geometry_extraction_source,
        "source_geometry_artifact": str(source_geometry_artifact) if source_geometry_artifact else None,
        "formal_scoring_volume_m": volume,
        "route_geometry_source": ROUTE_GEOMETRY_SOURCE,
        "line_of_sight_geometry_source": LOS_GEOMETRY_SOURCE,
        "trajectory_collision_geometry_source": TRAJECTORY_GEOMETRY_SOURCE,
        "geometry_contract": {
            "trajectory_collision": {
                "source": TRAJECTORY_GEOMETRY_SOURCE,
                "rule": "live full-city motion boxes remain the final segment collision/OOB/contact gate",
            },
            "line_of_sight": {
                "source": LOS_GEOMETRY_SOURCE,
                "hard_block_classes": ["solid_structural"],
                "opening_classes_not_hard_blocked": ["door_or_storefront_entry", "window_or_glass"],
            },
            "public_route": {
                "source": ROUTE_GEOMETRY_SOURCE,
                "hard_block_classes": ["solid_structural"],
                "soft_cost_classes": ["door_or_storefront_entry", "window_or_glass", "unknown_conservative"],
                "nonblocking_classes": ["decorative_nonblocking", "small_prop", "vegetation"],
            },
        },
        "visual_summary": visual_summary,
        "full_city_motion_summary": motion_summary,
        "class_counts_all": _summarize_classes(all_classified),
        "class_counts_visual": _summarize_classes(classified_visual),
        "class_counts_motion": _summarize_classes(classified_motion),
    }

    structural_payload = {
        "schema": GEOMETRY_SCHEMA,
        "geometry_source": "structural_collision_boxes_v1",
        "trajectory_collision_geometry_source_remains": TRAJECTORY_GEOMETRY_SOURCE,
        "box_count": len(structural_collision_boxes),
        "boxes": structural_collision_boxes,
    }
    los_payload = {
        "schema": GEOMETRY_SCHEMA,
        "geometry_source": LOS_GEOMETRY_SOURCE,
        "hard_block_classes": ["solid_structural"],
        "hard_block_box_count": len(los_hard_boxes),
        "hard_block_boxes": los_hard_boxes,
        "opening_soft_box_count": len(opening_boxes),
        "opening_soft_boxes": opening_boxes,
        "unknown_review_box_count": len(unknown_boxes),
        "unknown_review_boxes_first": unknown_boxes[:64],
    }
    route_payload = {
        "schema": GEOMETRY_SCHEMA,
        "geometry_source": ROUTE_GEOMETRY_SOURCE,
        "target_coordinates_used": False,
        "hard_block_rule": "only solid_structural boxes hard-block public route graph edges",
        "soft_cost_rule": "opening and unknown boxes add edge cost/review pressure; they do not hard-delete routes in v1",
        "hard_block_classes": ["solid_structural"],
        "soft_cost_classes": ["door_or_storefront_entry", "window_or_glass", "unknown_conservative"],
        "hard_block_box_count": len(structural_collision_boxes),
        "soft_cost_box_count": len(route_soft_cost_boxes),
        "hard_block_boxes": structural_collision_boxes,
        "soft_cost_boxes": route_soft_cost_boxes,
        "opening_box_count": len(opening_boxes),
        "unknown_conservative_box_count": len(unknown_boxes),
    }
    cost_field_payload = {
        "schema": GEOMETRY_SCHEMA,
        "geometry_source": "opening_aware_route_cost_field_v1",
        "representation": "3d_public_route_graph_edge_costs_not_dense_2d_costmap",
        "edge_cost_terms": {
            "length_m": "Euclidean 3D edge length",
            "inflation_cost": "decaying near-obstacle cost around hard and soft cost boxes",
            "narrow_passage_cost": "extra cost when min clearance is inside the near-obstacle band",
            "opening_cost": "small review cost for edges near door/window/storefront/glass boxes",
            "unknown_cost": "soft penalty for unknown_conservative geometry",
        },
        "default_weights": {
            "opening_cost_per_nearby_box": float(args.opening_cost_per_nearby_box),
            "unknown_cost_per_nearby_box": float(args.unknown_cost_per_nearby_box),
            "narrow_passage_cost_scale": float(args.narrow_passage_cost_scale),
        },
    }
    ambiguous_payload = {
        "schema": GEOMETRY_SCHEMA,
        "unknown_conservative_box_count": len(unknown_boxes),
        "large_unknown_box_count": len(large_ambiguous),
        "unknown_conservative_boxes": unknown_boxes,
        "large_unknown_boxes": large_ambiguous,
        "opening_boxes_first": opening_boxes[:64],
        "decorative_nonblocking_box_count": len(decorative_boxes),
        "decorative_nonblocking_boxes_first": decorative_boxes[:64],
        "opening_paths_misclassified_as_hard_structural": opening_hard_path_tokens,
    }
    gate_checks = {
        "public_manifest_loaded": public_manifest_path.is_file(),
        "public_manifest_has_no_targets": "targets" not in public_manifest,
        "hidden_manifest_not_used": True,
        "usd_loaded": usd_path.is_file(),
        "visual_boxes_available": len(visual_boxes) > 0,
        "full_city_motion_boxes_available": len(motion_boxes) > 0,
        "geometry_extraction_source_valid": geometry_extraction_source
        in {"offline_usd_stage", "live_pxr_reaudit_artifact"},
        "structural_hard_boxes_available": len(structural_collision_boxes) > 0,
        "opening_boxes_not_hard_blocked": not opening_hard_path_tokens,
        "route_soft_cost_boxes_available": len(route_soft_cost_boxes) > 0,
        "all_boxes_classified": all("geometry_class" in box for box in all_classified),
    }
    gate_status = "pass" if all(gate_checks.values()) else "fail"
    gate_payload = {
        "schema": GEOMETRY_SCHEMA,
        "gate_status": gate_status,
        "gate_checks": gate_checks,
        "ready_for_static_public_frontier_audit": gate_status == "pass",
        "unknown_conservative_box_count": len(unknown_boxes),
        "large_unknown_box_count": len(large_ambiguous),
        "opening_paths_misclassified_as_hard_structural": opening_hard_path_tokens,
        "output_dir": str(output_dir),
        "geometry_extraction_source": geometry_extraction_source,
        "source_geometry_artifact": str(source_geometry_artifact) if source_geometry_artifact else None,
        "artifacts": {
            "geometry_contract": str(output_dir / "geometry_contract.json"),
            "structural_collision_boxes": str(output_dir / "structural_collision_boxes.json"),
            "opening_aware_los_boxes": str(output_dir / "opening_aware_los_boxes.json"),
            "opening_aware_route_graph_costs": str(output_dir / "opening_aware_route_graph_costs.json"),
            "opening_aware_route_cost_field": str(output_dir / "opening_aware_route_cost_field.json"),
            "ambiguous_prim_report": str(output_dir / "ambiguous_prim_report.json"),
        },
        "target_coordinates_used": False,
    }

    _write_json(output_dir / "geometry_contract.json", contract)
    _write_json(output_dir / "structural_collision_boxes.json", structural_payload)
    _write_json(output_dir / "opening_aware_los_boxes.json", los_payload)
    _write_json(output_dir / "opening_aware_route_graph_costs.json", route_payload)
    _write_json(output_dir / "opening_aware_route_cost_field.json", cost_field_payload)
    _write_json(output_dir / "ambiguous_prim_report.json", ambiguous_payload)
    _write_json(output_dir / "gate_decision.json", gate_payload)
    return gate_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-manifest", type=Path, default=DEFAULT_PUBLIC_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--isaacsim-package-root", type=Path, default=None)
    parser.add_argument(
        "--source-geometry-artifact",
        type=Path,
        default=None,
        help=(
            "Optional visual_box_collision_reaudit.json produced inside IsaacSim. "
            "Use this when plain offline USD composition cannot load referenced city assets."
        ),
    )
    parser.add_argument("--volume-margin-m", type=float, default=12.0)
    parser.add_argument("--min-box-extent-m", type=float, default=0.05)
    parser.add_argument("--max-box-extent-m", type=float, default=80.0)
    parser.add_argument("--large-unknown-diag-m", type=float, default=8.0)
    parser.add_argument("--large-unknown-extent-m", type=float, default=6.0)
    parser.add_argument("--opening-cost-per-nearby-box", type=float, default=0.15)
    parser.add_argument("--unknown-cost-per-nearby-box", type=float, default=0.40)
    parser.add_argument("--narrow-passage-cost-scale", type=float, default=0.75)
    return parser.parse_args()


def main() -> None:
    report = build_opening_aware_geometry(parse_args())
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
