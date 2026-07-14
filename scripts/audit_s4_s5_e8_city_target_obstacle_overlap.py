"""Audit hidden city targets against USD collision geometry.

This is a pre-E8 task-layout audit.  It does not prove contact dynamics or
sensor visibility.  It checks that evaluator-only hidden target coordinates are
not placed inside obstacle collision geometry, using USD collision prim bounding
boxes as a conservative first pass.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = (
    ROOT
    / "isaaclab_high_fidelity_scenes"
    / "hi_fi_search_rescue_rivermark_city"
    / "hi_fi_search_rescue_rivermark_city_manifest.json"
)
DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / "s4_s5_e8_city_target_obstacle_overlap_audit_20260628"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _resolve_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return ROOT / path


def _point3(value: Any) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        raise ValueError(f"Expected xyz point, got {value!r}")
    return (float(value[0]), float(value[1]), float(value[2]))


def _path_depth(path: str) -> int:
    return len([part for part in str(path).split("/") if part])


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


def _box_size(box: dict[str, Any]) -> tuple[float, float, float]:
    mn = box["min"]
    mx = box["max"]
    return (float(mx[0]) - float(mn[0]), float(mx[1]) - float(mn[1]), float(mx[2]) - float(mn[2]))


def _horizontal_distance_to_box(point: tuple[float, float, float], box: dict[str, Any]) -> float:
    x, y, _ = point
    mn = box["min"]
    mx = box["max"]
    dx = max(float(mn[0]) - x, 0.0, x - float(mx[0]))
    dy = max(float(mn[1]) - y, 0.0, y - float(mx[1]))
    return math.sqrt(dx * dx + dy * dy)


def _vertical_interval_overlaps(
    point: tuple[float, float, float], box: dict[str, Any], *, target_height_m: float
) -> bool:
    z = point[2]
    half = target_height_m * 0.5
    zmin = z - half
    zmax = z + half
    bmin = float(box["min"][2])
    bmax = float(box["max"][2])
    return zmin <= bmax and zmax >= bmin


def _target_overlaps_box(
    point: tuple[float, float, float],
    box: dict[str, Any],
    *,
    target_radius_m: float,
    target_height_m: float,
) -> bool:
    if not _vertical_interval_overlaps(point, box, target_height_m=target_height_m):
        return False
    return _horizontal_distance_to_box(point, box) <= target_radius_m


def _point_inside_box_xy(point: tuple[float, float, float], box: dict[str, Any]) -> bool:
    x, y, _ = point
    mn = box["min"]
    mx = box["max"]
    return float(mn[0]) <= x <= float(mx[0]) and float(mn[1]) <= y <= float(mx[1])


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


def _is_rivermark_drivable_surface(path: str) -> bool:
    lowered = str(path).lower()
    return "/world/city/rivermark/" in lowered and "/drivable_surfaces/" in lowered


def _collision_enabled(prim: Any) -> bool:
    try:
        schemas = [str(schema) for schema in prim.GetAppliedSchemas()]
    except Exception:
        schemas = []
    if any(schema == "PhysicsCollisionAPI" for schema in schemas):
        return True
    attr = prim.GetAttribute("physics:collisionEnabled")
    if attr and attr.HasAuthoredValueOpinion():
        try:
            return bool(attr.Get())
        except Exception:
            return True
    return False


def _load_collision_boxes(usd_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from pxr import Sdf, Usd, UsdGeom

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"Failed to open USD stage: {usd_path}")

    purposes = [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy]
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), purposes, useExtentsHint=True)

    collision_prims = [prim for prim in stage.Traverse() if prim.IsActive() and _collision_enabled(prim)]
    collision_paths = {str(prim.GetPath()) for prim in collision_prims}
    with_collision_descendant: set[str] = set()
    for path in list(collision_paths):
        parent = Sdf.Path(path).GetParentPath()
        while parent and parent != Sdf.Path.absoluteRootPath:
            parent_text = str(parent)
            if parent_text in collision_paths:
                with_collision_descendant.add(parent_text)
            parent = parent.GetParentPath()

    boxes: list[dict[str, Any]] = []
    failures: list[str] = []
    for prim in collision_prims:
        path = str(prim.GetPath())
        try:
            world_bound = bbox_cache.ComputeWorldBound(prim)
            aligned = world_bound.ComputeAlignedBox()
            if aligned.IsEmpty():
                continue
            mn = aligned.GetMin()
            mx = aligned.GetMax()
            box = {
                "path": path,
                "min": [float(mn[0]), float(mn[1]), float(mn[2])],
                "max": [float(mx[0]), float(mx[1]), float(mx[2])],
                "is_leaf_collision_prim": path not in with_collision_descendant,
                "is_ground_like": _is_ground_like(path),
                "is_debug_or_robot": _is_debug_or_robot(path),
                "path_depth": _path_depth(path),
            }
            sx, sy, sz = _box_size(box)
            box["size"] = [sx, sy, sz]
            box["diag_m"] = float(math.sqrt(sx * sx + sy * sy + sz * sz))
            boxes.append(box)
        except Exception as exc:
            failures.append(f"{path}: {exc!r}")

    summary = {
        "usd_path": str(usd_path),
        "collision_prim_count": len(collision_prims),
        "collision_box_count": len(boxes),
        "bbox_failure_count": len(failures),
        "bbox_failures_first": failures[:16],
    }
    return boxes, summary


def _load_visual_obstacle_boxes(
    usd_path: Path, formal_volume_m: list[float] | tuple[float, ...] | None
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"Failed to open USD stage: {usd_path}")

    if formal_volume_m and len(formal_volume_m) >= 6:
        xmin, xmax, ymin, ymax, zmin, zmax = [float(value) for value in formal_volume_m[:6]]
    else:
        xmin, xmax, ymin, ymax, zmin, zmax = (-float("inf"), float("inf"), -float("inf"), float("inf"), -float("inf"), float("inf"))

    purposes = [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy]
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), purposes, useExtentsHint=True)

    boxes: list[dict[str, Any]] = []
    failures: list[str] = []
    boundable_count = 0
    for prim in stage.Traverse():
        if not prim.IsActive() or not prim.IsA(UsdGeom.Boundable):
            continue
        boundable_count += 1
        path = str(prim.GetPath())
        if _is_mission_or_helper(path) or _is_ground_like(path) or _is_debug_or_robot(path):
            continue
        try:
            world_bound = bbox_cache.ComputeWorldBound(prim)
            aligned = world_bound.ComputeAlignedBox()
            if aligned.IsEmpty():
                continue
            mn = aligned.GetMin()
            mx = aligned.GetMax()
            box = {
                "path": path,
                "min": [float(mn[0]), float(mn[1]), float(mn[2])],
                "max": [float(mx[0]), float(mx[1]), float(mx[2])],
            }
            sx, sy, sz = _box_size(box)
            if sx <= 1.0e-4 or sy <= 1.0e-4 or sz <= 1.0e-4:
                continue
            if (
                box["max"][0] < xmin
                or box["min"][0] > xmax
                or box["max"][1] < ymin
                or box["min"][1] > ymax
                or box["max"][2] < zmin
                or box["min"][2] > zmax
            ):
                continue
            box["size"] = [sx, sy, sz]
            box["diag_m"] = float(math.sqrt(sx * sx + sy * sy + sz * sz))
            boxes.append(box)
        except Exception as exc:
            failures.append(f"{path}: {exc!r}")

    summary = {
        "usd_path": str(usd_path),
        "boundable_prim_count": boundable_count,
        "visual_obstacle_box_count": len(boxes),
        "bbox_failure_count": len(failures),
        "bbox_failures_first": failures[:16],
    }
    return boxes, summary


def audit_targets(
    *,
    manifest_path: Path,
    output_dir: Path,
    target_radius_m: float,
    target_height_m: float,
    min_recommended_clearance_m: float,
) -> dict[str, Any]:
    manifest = _read_json(manifest_path)
    mission = manifest.get("mission_semantics") if isinstance(manifest.get("mission_semantics"), dict) else {}
    targets = [_point3(item) for item in mission.get("targets") or []]
    target_offsets_raw = mission.get("target_offsets_above_ground_m")
    target_offsets = [float(value) for value in target_offsets_raw] if isinstance(target_offsets_raw, list) else []
    usd_path = Path(str(manifest.get("usd_path") or ""))
    if not usd_path.is_file():
        raise FileNotFoundError(f"USD path missing: {usd_path}")

    boxes, stage_summary = _load_collision_boxes(usd_path)
    visual_obstacle_boxes, visual_stage_summary = _load_visual_obstacle_boxes(
        usd_path, mission.get("formal_scoring_volume_m")
    )
    ground_boxes = [
        box
        for box in boxes
        if bool(box.get("is_leaf_collision_prim"))
        and _is_rivermark_drivable_surface(str(box.get("path") or ""))
        and not bool(box.get("is_debug_or_robot"))
    ]
    obstacle_boxes = [
        box
        for box in boxes
        if bool(box.get("is_leaf_collision_prim"))
        and not _is_mission_or_helper(str(box.get("path") or ""))
        and not bool(box.get("is_ground_like"))
        and not bool(box.get("is_debug_or_robot"))
    ]

    target_reports: list[dict[str, Any]] = []
    for index, target in enumerate(targets):
        overlaps = [
            box
            for box in obstacle_boxes
            if _target_overlaps_box(target, box, target_radius_m=target_radius_m, target_height_m=target_height_m)
        ]
        distances = [
            {
                "path": box["path"],
                "horizontal_clearance_m": max(0.0, _horizontal_distance_to_box(target, box) - target_radius_m),
                "box_min": box["min"],
                "box_max": box["max"],
                "box_size": box["size"],
            }
            for box in obstacle_boxes
            if _vertical_interval_overlaps(target, box, target_height_m=target_height_m)
        ]
        distances.sort(key=lambda item: float(item["horizontal_clearance_m"]))
        min_clearance = float(distances[0]["horizontal_clearance_m"]) if distances else None
        visual_overlaps = [
            box
            for box in visual_obstacle_boxes
            if _target_overlaps_box(target, box, target_radius_m=target_radius_m, target_height_m=target_height_m)
        ]
        visual_distances = [
            {
                "path": box["path"],
                "horizontal_clearance_m": max(0.0, _horizontal_distance_to_box(target, box) - target_radius_m),
                "box_min": box["min"],
                "box_max": box["max"],
                "box_size": box["size"],
            }
            for box in visual_obstacle_boxes
            if _vertical_interval_overlaps(target, box, target_height_m=target_height_m)
        ]
        visual_distances.sort(key=lambda item: float(item["horizontal_clearance_m"]))
        ground_cover = [box for box in ground_boxes if _point_inside_box_xy(target, box)]
        top_surface_ground_cover = [
            box for box in ground_cover if "/top_surfaces/" in str(box.get("path") or "").lower()
        ]
        ground_reference_boxes = top_surface_ground_cover or ground_cover
        ground_top = max([float(box["max"][2]) for box in ground_reference_boxes], default=None)
        target_ground_offset = None if ground_top is None else float(target[2] - ground_top)
        expected_target_ground_offset = target_offsets[index] if index < len(target_offsets) else None
        if expected_target_ground_offset is None:
            ground_alignment_pass = bool(
                target_ground_offset is not None and 0.30 <= target_ground_offset <= 2.00
            )
            ground_alignment_rule = "legacy_low_target_offset_range_0p30_to_2p00m"
        else:
            ground_alignment_pass = bool(
                target_ground_offset is not None
                and abs(float(target_ground_offset) - float(expected_target_ground_offset)) <= 0.05
            )
            ground_alignment_rule = "manifest_target_offsets_above_ground_m_tolerance_0p05m"
        target_reports.append(
            {
                "target_index": index,
                "target_xyz": list(target),
                "target_radius_m": float(target_radius_m),
                "target_height_m": float(target_height_m),
                "ground_cover_box_count": len(ground_cover),
                "estimated_ground_top_z_m": ground_top,
                "target_ground_offset_m": target_ground_offset,
                "expected_target_ground_offset_m": expected_target_ground_offset,
                "ground_alignment_rule": ground_alignment_rule,
                "ground_alignment_pass": ground_alignment_pass,
                "obstacle_overlap_count": len(overlaps),
                "overlap_paths": [box["path"] for box in overlaps[:32]],
                "visual_obstacle_overlap_count": len(visual_overlaps),
                "visual_obstacle_overlap_paths": [box["path"] for box in visual_overlaps[:32]],
                "min_horizontal_clearance_to_leaf_obstacle_bbox_m": min_clearance,
                "nearest_obstacle_bboxes": distances[:12],
                "nearest_visual_obstacle_bboxes": visual_distances[:12],
                "no_obstacle_overlap": len(overlaps) == 0,
                "no_visual_obstacle_overlap": len(visual_overlaps) == 0,
                "recommended_clearance_pass": bool(min_clearance is None or min_clearance >= min_recommended_clearance_m),
            }
        )

    overlap_failures = [row for row in target_reports if not row["no_obstacle_overlap"]]
    visual_overlap_failures = [row for row in target_reports if not row["no_visual_obstacle_overlap"]]
    ground_alignment_failures = [row for row in target_reports if not row["ground_alignment_pass"]]
    recommended_warnings = [row for row in target_reports if not row["recommended_clearance_pass"]]
    gate_status = "pass" if not overlap_failures and not visual_overlap_failures and not ground_alignment_failures else "fail"
    payload = {
        "schema": "md_qd_swarm_s4_s5_e8_city_target_obstacle_overlap_audit_v1",
        "change_id": "s4_s5_e8_city_target_obstacle_overlap_audit_20260628",
        "manifest_path": str(manifest_path),
        "scene_key": str(manifest.get("scene_key") or "city"),
        "target_count": len(targets),
        "target_radius_m": float(target_radius_m),
        "target_height_m": float(target_height_m),
        "manifest_target_offsets_above_ground_m": target_offsets,
        "min_recommended_clearance_m": float(min_recommended_clearance_m),
        "gate_status": gate_status,
        "target_overlap_free": not overlap_failures and not visual_overlap_failures,
        "target_layout_valid": gate_status == "pass",
        "recommended_clearance_all_pass": not recommended_warnings,
        "obstacle_overlap_failure_count": len(overlap_failures),
        "visual_obstacle_overlap_failure_count": len(visual_overlap_failures),
        "ground_alignment_failure_count": len(ground_alignment_failures),
        "recommended_clearance_warning_count": len(recommended_warnings),
        "stage_summary": stage_summary,
        "visual_stage_summary": visual_stage_summary,
        "filtered_obstacle_box_count": len(obstacle_boxes),
        "filtered_ground_box_count": len(ground_boxes),
        "filtered_visual_obstacle_box_count": len(visual_obstacle_boxes),
        "collision_obstacle_geometry_available": len(obstacle_boxes) > 0,
        "target_reports": target_reports,
        "claim_boundary": [
            "This is a conservative USD collision-bbox plus visible-geometry-bbox target placement audit.",
            "It confirms targets are not inside available obstacle bounding boxes under the chosen radius/height.",
            "It also checks that target centers are above local drivable-surface ground instead of below the city terrain.",
            "It does not prove contact dynamics, line-of-sight visibility, or online-map reachability.",
            "If collision_obstacle_geometry_available=false, obstacle evidence comes from visual geometry boxes, not PhysX collision obstacles.",
        ],
    }
    _write_json(output_dir / "target_obstacle_overlap_report.json", payload)
    _write_json(output_dir / "gate_decision.json", payload)
    return payload


def audit_manifest_index(
    *,
    manifest_index_path: Path,
    output_dir: Path,
    target_radius_m: float,
    target_height_m: float,
    min_recommended_clearance_m: float,
) -> dict[str, Any]:
    manifest_index_path = _resolve_path(manifest_index_path)
    index = _read_json(manifest_index_path)
    rows = index.get("manifests") or []
    if not isinstance(rows, list):
        raise ValueError(f"manifest_index manifests must be a list: {manifest_index_path}")

    layout_reports: list[dict[str, Any]] = []
    hard_failures: list[str] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        layout_id = str(row.get("layout_id") or Path(str(row.get("audit_scene_manifest") or "")).parent.name)
        audit_scene_manifest = str(row.get("audit_scene_manifest") or "")
        if not audit_scene_manifest:
            hard_failures.append(f"{layout_id}:missing_audit_scene_manifest")
            continue
        layout_output_dir = output_dir / layout_id
        try:
            layout_payload = audit_targets(
                manifest_path=_resolve_path(audit_scene_manifest),
                output_dir=layout_output_dir,
                target_radius_m=float(target_radius_m),
                target_height_m=float(target_height_m),
                min_recommended_clearance_m=float(min_recommended_clearance_m),
            )
        except Exception as exc:
            hard_failures.append(f"{layout_id}:{type(exc).__name__}:{exc}")
            continue
        layout_reports.append(layout_payload)
        if str(layout_payload.get("gate_status")) != "pass":
            hard_failures.append(
                f"{layout_id}:gate={layout_payload.get('gate_status')}:"
                f"obstacle={layout_payload.get('obstacle_overlap_failure_count')}:"
                f"visual={layout_payload.get('visual_obstacle_overlap_failure_count')}:"
                f"ground={layout_payload.get('ground_alignment_failure_count')}"
            )

    layout_count_by_target_count: dict[str, int] = {}
    for report in layout_reports:
        count = str(int(report.get("target_count") or 0))
        layout_count_by_target_count[count] = layout_count_by_target_count.get(count, 0) + 1

    payload = {
        "schema": "md_qd_swarm_s4_s5_e8_city_target_obstacle_overlap_manifest_index_audit_v1",
        "change_id": "s4_s5_e8_city_target_obstacle_overlap_manifest_index_audit_20260707",
        "manifest_index": str(manifest_index_path),
        "gate_status": "pass" if layout_reports and not hard_failures else "fail",
        "hard_failures": hard_failures,
        "layout_count": int(len(layout_reports)),
        "layout_count_by_target_count": layout_count_by_target_count,
        "target_radius_m": float(target_radius_m),
        "target_height_m": float(target_height_m),
        "min_recommended_clearance_m": float(min_recommended_clearance_m),
        "obstacle_overlap_failure_count": int(
            sum(int(report.get("obstacle_overlap_failure_count") or 0) for report in layout_reports)
        ),
        "visual_obstacle_overlap_failure_count": int(
            sum(int(report.get("visual_obstacle_overlap_failure_count") or 0) for report in layout_reports)
        ),
        "ground_alignment_failure_count": int(
            sum(int(report.get("ground_alignment_failure_count") or 0) for report in layout_reports)
        ),
        "recommended_clearance_warning_count": int(
            sum(int(report.get("recommended_clearance_warning_count") or 0) for report in layout_reports)
        ),
        "recommended_clearance_all_pass": all(
            bool(report.get("recommended_clearance_all_pass")) for report in layout_reports
        ),
        "target_overlap_free": all(bool(report.get("target_overlap_free")) for report in layout_reports),
        "target_layout_valid": all(bool(report.get("target_layout_valid")) for report in layout_reports),
        "layouts": [
            {
                "manifest_path": report.get("manifest_path"),
                "target_count": report.get("target_count"),
                "gate_status": report.get("gate_status"),
                "obstacle_overlap_failure_count": report.get("obstacle_overlap_failure_count"),
                "visual_obstacle_overlap_failure_count": report.get("visual_obstacle_overlap_failure_count"),
                "ground_alignment_failure_count": report.get("ground_alignment_failure_count"),
                "recommended_clearance_warning_count": report.get("recommended_clearance_warning_count"),
                "child_output_dir": str(output_dir / str(Path(str(report.get("manifest_path") or "")).parent.name)),
            }
            for report in layout_reports
        ],
        "claim_boundary": [
            "This is a manifest-index aggregate over per-layout target obstacle overlap audits.",
            "Pass means every selected audit_scene_manifest passed the single-layout overlap audit.",
            "It still does not prove live trajectory collision safety; continuous trajectory audit remains required for live rows.",
        ],
    }
    _write_json(output_dir / "target_obstacle_overlap_report.json", payload)
    _write_json(output_dir / "gate_decision.json", payload)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument(
        "--manifest-index",
        default="",
        help="Optional target-density manifest_index.json. If set, audit every audit_scene_manifest row and write a root summary.",
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--target-radius-m", type=float, default=0.40)
    parser.add_argument("--target-height-m", type=float, default=1.60)
    parser.add_argument("--min-recommended-clearance-m", type=float, default=0.25)
    parser.add_argument(
        "--no-simulation-app",
        action="store_true",
        help="Skip SimulationApp startup. Only use when pxr is already importable.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = None
    if not bool(args.no_simulation_app):
        from isaacsim import SimulationApp

        app = SimulationApp({"headless": True})
    try:
        if str(args.manifest_index).strip():
            payload = audit_manifest_index(
                manifest_index_path=Path(str(args.manifest_index)),
                output_dir=Path(str(args.output_dir)),
                target_radius_m=float(args.target_radius_m),
                target_height_m=float(args.target_height_m),
                min_recommended_clearance_m=float(args.min_recommended_clearance_m),
            )
        else:
            payload = audit_targets(
                manifest_path=Path(str(args.manifest)),
                output_dir=Path(str(args.output_dir)),
                target_radius_m=float(args.target_radius_m),
                target_height_m=float(args.target_height_m),
                min_recommended_clearance_m=float(args.min_recommended_clearance_m),
            )
        print(json.dumps({"gate_status": payload["gate_status"], "target_overlap_free": payload["target_overlap_free"]}, indent=2))
    finally:
        if app is not None:
            try:
                app.close(skip_cleanup=True)
            except TypeError:
                app.close()


if __name__ == "__main__":
    main()
