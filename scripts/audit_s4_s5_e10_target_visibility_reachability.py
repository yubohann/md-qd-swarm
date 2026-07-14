"""Audit T4/T8/T16 target visibility and public-cell reachability.

This is a pre-training static gate. It does not prove live cf2x arrival or
contact-free execution. It verifies safe starts, target-obstacle separation,
at least one legal reachable sensor/confirmation viewpoint per target, and
nontrivial initial visibility.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from audit_s4_s5_e8_city_3d_task_difficulty import _is_blocking_box  # noqa: E402
from audit_s4_s5_e8_city_target_obstacle_overlap import _load_visual_obstacle_boxes  # noqa: E402
from run_s4_s5_e8_city_frontier_baseline import (  # noqa: E402
    _distance,
    _line_is_publicly_safe,
    _make_public_frontier_cells,
    _public_frontier_staggered_xy_offsets,
)
from run_s4_s5_e8_city_hidden_target_discovery_smoke import _visible_from_pose  # noqa: E402

DEFAULT_INDEX = ROOT / "paper_notes" / "s4_s5_e10_target_density_manifolds_20260701" / "manifest_index.json"
DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / "s4_s5_e10_target_visibility_reachability_20260701"


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _resolve(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return ROOT / path


def _load_opening_aware_audit_geometry(geometry_dir: Path) -> dict[str, Any]:
    geometry_dir = _resolve(geometry_dir)
    route_path = geometry_dir / "opening_aware_route_graph_costs.json"
    los_path = geometry_dir / "opening_aware_los_boxes.json"
    gate_path = geometry_dir / "gate_decision.json"
    contract_path = geometry_dir / "geometry_contract.json"
    for path in (route_path, los_path, gate_path, contract_path):
        if not path.is_file():
            raise FileNotFoundError(f"Opening-aware geometry artifact missing: {path}")
    route_payload = _read_json(route_path)
    los_payload = _read_json(los_path)
    gate_payload = _read_json(gate_path)
    contract_payload = _read_json(contract_path)
    if str(gate_payload.get("gate_status")) != "pass":
        raise ValueError(f"Opening-aware geometry gate is not pass: {gate_path}")
    return {
        "geometry_dir": str(geometry_dir),
        "route_payload": route_payload,
        "los_payload": los_payload,
        "gate_payload": gate_payload,
        "contract_payload": contract_payload,
        "route_blocking_boxes": list(route_payload.get("hard_block_boxes") or []),
        "route_soft_cost_boxes": list(route_payload.get("soft_cost_boxes") or []),
        "los_blocking_boxes": list(los_payload.get("hard_block_boxes") or []),
    }


def _point3_list(items: Any, *, name: str) -> list[tuple[float, float, float]]:
    if not isinstance(items, list):
        raise ValueError(f"{name} must be a list")
    out: list[tuple[float, float, float]] = []
    for index, item in enumerate(items):
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            raise ValueError(f"{name}[{index}] is not xyz: {item!r}")
        out.append((float(item[0]), float(item[1]), float(item[2])))
    return out


def _build_graph(*, cells: list[Any], blocking_boxes: list[dict[str, Any]], clearance_m: float, max_edge_dist_m: float, max_edge_z_delta_m: float) -> dict[int, list[tuple[int, float]]]:
    graph: dict[int, list[tuple[int, float]]] = {index: [] for index in range(len(cells))}
    points = [tuple(float(value) for value in cell.xyz[:3]) for cell in cells]
    for i, start in enumerate(points):
        for j in range(i + 1, len(points)):
            end = points[j]
            if abs(float(start[2]) - float(end[2])) > float(max_edge_z_delta_m):
                continue
            dist = _distance(start, end)
            if dist > float(max_edge_dist_m):
                continue
            if not _line_is_publicly_safe(start, end, blocking_boxes, clearance_m=float(clearance_m)):
                continue
            graph[i].append((j, float(dist)))
            graph[j].append((i, float(dist)))
    return graph


def _reachable_cells(*, starts: list[tuple[float, float, float]], cells: list[Any], graph: dict[int, list[tuple[int, float]]], blocking_boxes: list[dict[str, Any]], clearance_m: float, nearest_start_limit: int) -> dict[int, float]:
    heap: list[tuple[float, int]] = []
    dist_by_cell: dict[int, float] = {}
    ranked_by_start: list[list[tuple[int, float]]] = []
    for start in starts:
        ranked = sorted(
            ((index, _distance(start, tuple(float(value) for value in cell.xyz[:3]))) for index, cell in enumerate(cells)),
            key=lambda item: item[1],
        )
        start_entries: list[tuple[int, float]] = []
        for index, dist in ranked:
            cell_xyz = tuple(float(value) for value in cells[index].xyz[:3])
            if _line_is_publicly_safe(start, cell_xyz, blocking_boxes, clearance_m=float(clearance_m)):
                start_entries.append((int(index), float(dist)))
                if len(start_entries) >= max(1, int(nearest_start_limit)):
                    break
        ranked_by_start.append(start_entries)
        for index, dist in start_entries:
            if index not in dist_by_cell or dist < dist_by_cell[index]:
                dist_by_cell[index] = float(dist)
                heapq.heappush(heap, (float(dist), int(index)))
    while heap:
        cost, index = heapq.heappop(heap)
        if cost > dist_by_cell.get(index, float("inf")):
            continue
        for nxt, edge_cost in graph.get(index, []):
            new_cost = cost + float(edge_cost)
            if new_cost < dist_by_cell.get(int(nxt), float("inf")):
                dist_by_cell[int(nxt)] = float(new_cost)
                heapq.heappush(heap, (float(new_cost), int(nxt)))
    return dist_by_cell


def _inside_volume(point: tuple[float, float, float], volume: list[float], *, margin_m: float = 0.0) -> bool:
    if len(volume) < 6:
        return False
    x, y, z = [float(value) for value in point[:3]]
    xmin, xmax, ymin, ymax, zmin, zmax = [float(value) for value in volume[:6]]
    margin = max(0.0, float(margin_m))
    return (
        xmin + margin <= x <= xmax - margin
        and ymin + margin <= y <= ymax - margin
        and zmin + margin <= z <= zmax - margin
    )


def _point_inside_box(point: tuple[float, float, float], box: dict[str, Any], *, clearance_m: float) -> bool:
    x, y, z = [float(value) for value in point[:3]]
    mn = [float(value) - float(clearance_m) for value in box.get("min", [0.0, 0.0, 0.0])[:3]]
    mx = [float(value) + float(clearance_m) for value in box.get("max", [0.0, 0.0, 0.0])[:3]]
    return mn[0] <= x <= mx[0] and mn[1] <= y <= mx[1] and mn[2] <= z <= mx[2]


def _point_clear_of_boxes(point: tuple[float, float, float], blocking_boxes: list[dict[str, Any]], *, clearance_m: float) -> bool:
    return not any(_point_inside_box(point, box, clearance_m=float(clearance_m)) for box in blocking_boxes)


def _safe_point(
    point: tuple[float, float, float],
    *,
    volume: list[float],
    blocking_boxes: list[dict[str, Any]],
    clearance_m: float,
) -> bool:
    return _inside_volume(point, volume) and _point_clear_of_boxes(
        point, blocking_boxes, clearance_m=float(clearance_m)
    )


def _line_blocking_count(
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    blocking_boxes: list[dict[str, Any]],
    *,
    clearance_m: float,
) -> int:
    return sum(
        1
        for box in blocking_boxes
        if not _line_is_publicly_safe(start, end, [box], clearance_m=float(clearance_m))
    )


def _start_safety_report(
    *,
    starts: list[tuple[float, float, float]],
    volume: list[float],
    blocking_boxes: list[dict[str, Any]],
    clearance_m: float,
) -> dict[str, Any]:
    reports: list[dict[str, Any]] = []
    for index, start in enumerate(starts):
        inside = _inside_volume(start, volume)
        clear = _point_clear_of_boxes(start, blocking_boxes, clearance_m=float(clearance_m))
        reports.append(
            {
                "start_index": int(index),
                "start_xyz": [float(value) for value in start],
                "inside_formal_volume": bool(inside),
                "clear_of_blocking_obstacles": bool(clear),
                "start_safe": bool(inside and clear),
            }
        )
    return {
        "start_count": int(len(starts)),
        "all_starts_inside_formal_volume": all(row["inside_formal_volume"] for row in reports),
        "all_starts_clear_of_blocking_obstacles": all(row["clear_of_blocking_obstacles"] for row in reports),
        "all_starts_safe": bool(reports) and all(row["start_safe"] for row in reports),
        "reports": reports,
    }


def _viewpoint_candidates(
    target: tuple[float, float, float],
    *,
    volume: list[float],
    radii_m: list[float],
    z_offsets_m: list[float],
    azimuth_count: int,
) -> list[tuple[float, float, float]]:
    import math

    candidates: list[tuple[float, float, float]] = []
    count = max(4, int(azimuth_count))
    for radius in radii_m:
        r = float(radius)
        if r <= 0.0:
            continue
        for z_offset in z_offsets_m:
            z = float(target[2]) + float(z_offset)
            for i in range(count):
                theta = 2.0 * math.pi * float(i) / float(count)
                candidate = (
                    float(target[0]) + r * math.cos(theta),
                    float(target[1]) + r * math.sin(theta),
                    z,
                )
                if _inside_volume(candidate, volume):
                    candidates.append(candidate)
    return candidates


def _find_reachable_target_viewpoint(
    *,
    target: tuple[float, float, float],
    starts: list[tuple[float, float, float]],
    cells: list[Any],
    reachable: dict[int, float],
    blocking_boxes: list[dict[str, Any]],
    los_blocking_boxes: list[dict[str, Any]],
    volume: list[float],
    detection_range_m: float,
    vertical_fov_min_deg: float,
    vertical_fov_max_deg: float,
    los_clearance_m: float,
    path_clearance_m: float,
    viewpoint_clearance_m: float,
    viewpoint_radii_m: list[float],
    viewpoint_z_offsets_m: list[float],
    viewpoint_azimuth_count: int,
    viewpoint_attach_max_dist_m: float,
) -> dict[str, Any]:
    """Return one legal reachable viewpoint without requiring initial visibility."""
    best_public_cell: dict[str, Any] | None = None
    for cell_pos, cell in enumerate(cells):
        if int(cell_pos) not in reachable:
            continue
        cell_xyz = tuple(float(value) for value in cell.xyz[:3])
        visible, evidence = _visible_from_pose(
            cell_xyz,
            target,
            los_blocking_boxes,
            detection_range_m=float(detection_range_m),
            vertical_fov_min_deg=float(vertical_fov_min_deg),
            vertical_fov_max_deg=float(vertical_fov_max_deg),
            los_clearance_m=float(los_clearance_m),
        )
        if not visible:
            continue
        record = {
            "viewpoint_source": "reachable_public_frontier_cell",
            "public_cell_list_position": int(cell_pos),
            "public_cell_index": int(cell.index),
            "viewpoint_xyz": [float(value) for value in cell_xyz],
            "distance_to_target_m": float(_distance(cell_xyz, target)),
            "reachable_path_cost_m": float(reachable[int(cell_pos)]),
            "visibility_evidence": evidence,
        }
        if best_public_cell is None or record["reachable_path_cost_m"] < best_public_cell["reachable_path_cost_m"]:
            best_public_cell = record
    if best_public_cell is not None:
        return {"found": True, "best_viewpoint": best_public_cell}

    best_sampled: dict[str, Any] | None = None
    for viewpoint in _viewpoint_candidates(
        target,
        volume=volume,
        radii_m=viewpoint_radii_m,
        z_offsets_m=viewpoint_z_offsets_m,
        azimuth_count=int(viewpoint_azimuth_count),
    ):
        if not _safe_point(
            viewpoint,
            volume=volume,
            blocking_boxes=blocking_boxes,
            clearance_m=float(viewpoint_clearance_m),
        ):
            continue
        visible, evidence = _visible_from_pose(
            viewpoint,
            target,
            los_blocking_boxes,
            detection_range_m=float(detection_range_m),
            vertical_fov_min_deg=float(vertical_fov_min_deg),
            vertical_fov_max_deg=float(vertical_fov_max_deg),
            los_clearance_m=float(los_clearance_m),
        )
        if not visible:
            continue
        attach_records: list[dict[str, Any]] = []
        for start_index, start in enumerate(starts):
            direct_dist = _distance(start, viewpoint)
            if direct_dist <= float(viewpoint_attach_max_dist_m) and _line_is_publicly_safe(
                start, viewpoint, blocking_boxes, clearance_m=float(path_clearance_m)
            ):
                attach_records.append(
                    {
                        "attach_source": "direct_start",
                        "start_index": int(start_index),
                        "attach_distance_m": float(direct_dist),
                        "path_cost_m": float(direct_dist),
                    }
                )
        for cell_pos, path_cost in reachable.items():
            cell = cells[int(cell_pos)]
            cell_xyz = tuple(float(value) for value in cell.xyz[:3])
            attach_dist = _distance(cell_xyz, viewpoint)
            if attach_dist > float(viewpoint_attach_max_dist_m):
                continue
            if not _line_is_publicly_safe(cell_xyz, viewpoint, blocking_boxes, clearance_m=float(path_clearance_m)):
                continue
            attach_records.append(
                {
                    "attach_source": "reachable_public_graph_cell",
                    "public_cell_list_position": int(cell_pos),
                    "public_cell_index": int(cell.index),
                    "attach_distance_m": float(attach_dist),
                    "path_cost_m": float(path_cost) + float(attach_dist),
                }
            )
        if not attach_records:
            continue
        attach_records.sort(key=lambda item: float(item["path_cost_m"]))
        record = {
            "viewpoint_source": "sampled_legal_confirmation_viewpoint",
            "viewpoint_xyz": [float(value) for value in viewpoint],
            "distance_to_target_m": float(_distance(viewpoint, target)),
            "visibility_evidence": evidence,
            "best_attach": attach_records[0],
            "reachable_path_cost_m": float(attach_records[0]["path_cost_m"]),
        }
        if best_sampled is None or record["reachable_path_cost_m"] < best_sampled["reachable_path_cost_m"]:
            best_sampled = record
    return {"found": best_sampled is not None, "best_viewpoint": best_sampled}


def _layout_rows_from_args(args: argparse.Namespace) -> list[dict[str, Any]]:
    if str(args.public_manifest) and str(args.hidden_manifest):
        return [
            {
                "layout_id": "single_layout",
                "public_manifest": str(args.public_manifest),
                "hidden_manifest": str(args.hidden_manifest),
            }
        ]
    index = _read_json(_resolve(args.manifest_index))
    rows = index.get("manifests") or []
    if not isinstance(rows, list):
        raise ValueError("manifest_index manifests must be a list")
    return [row for row in rows if isinstance(row, dict)]


def audit_layout(row: dict[str, Any], args: argparse.Namespace, visual_cache: dict[str, dict[str, Any]]) -> dict[str, Any]:
    public_path = _resolve(str(row.get("public_manifest")))
    hidden_path = _resolve(str(row.get("hidden_manifest")))
    public = _read_json(public_path)
    hidden = _read_json(hidden_path)
    if "targets" in public or "source_scene_manifest_path" in public:
        raise ValueError(f"Public manifest leaks hidden target fields: {public_path}")
    starts = _point3_list(public.get("drone_starts"), name="drone_starts")
    targets = _point3_list(hidden.get("targets"), name="targets")
    volume = [float(value) for value in public.get("formal_scoring_volume_m") or []]
    if len(volume) < 6:
        raise ValueError(f"public manifest lacks formal_scoring_volume_m: {public_path}")
    usd_path = _resolve(str(public.get("usd_path") or ""))
    cache_key = str(usd_path.resolve()) + json.dumps(volume[:6]) + str(args.geometry_source) + str(args.opening_aware_geometry_dir)
    if cache_key not in visual_cache:
        if str(args.geometry_source) == "opening_aware":
            opening_geometry = _load_opening_aware_audit_geometry(Path(str(args.opening_aware_geometry_dir)))
            visual_cache[cache_key] = {
                "route_blocking_boxes": opening_geometry["route_blocking_boxes"],
                "route_soft_cost_boxes": opening_geometry["route_soft_cost_boxes"],
                "los_blocking_boxes": opening_geometry["los_blocking_boxes"],
                "visual_summary": {
                    "geometry_source": "opening_aware",
                    "opening_aware_geometry_dir": opening_geometry["geometry_dir"],
                    "opening_aware_gate_status": (opening_geometry["gate_payload"] or {}).get("gate_status"),
                    "route_geometry_source": (opening_geometry["route_payload"] or {}).get("geometry_source"),
                    "los_geometry_source": (opening_geometry["los_payload"] or {}).get("geometry_source"),
                    "route_hard_block_box_count": len(opening_geometry["route_blocking_boxes"]),
                    "route_soft_cost_box_count": len(opening_geometry["route_soft_cost_boxes"]),
                    "los_hard_block_box_count": len(opening_geometry["los_blocking_boxes"]),
                },
            }
        else:
            visual_boxes, visual_summary = _load_visual_obstacle_boxes(usd_path, volume)
            blocking_boxes = [box for box in visual_boxes if _is_blocking_box(box, min_height_m=1.5, min_footprint_area_m2=4.0)]
            visual_cache[cache_key] = {
                "route_blocking_boxes": blocking_boxes,
                "route_soft_cost_boxes": [],
                "los_blocking_boxes": blocking_boxes,
                "visual_summary": visual_summary,
            }
    cached_geometry = visual_cache[cache_key]
    blocking_boxes = list(cached_geometry["route_blocking_boxes"])
    los_blocking_boxes = list(cached_geometry["los_blocking_boxes"])
    visual_summary = dict(cached_geometry["visual_summary"])
    cells = _make_public_frontier_cells(
        public,
        blocking_boxes,
        xy_step_m=float(args.xy_step_m),
        z_values_m=[float(value) for value in args.z_values_m],
        obstacle_clearance_m=float(args.obstacle_clearance_m),
        xy_offsets_m=_public_frontier_staggered_xy_offsets(
            xy_step_m=float(args.xy_step_m),
            enabled=bool(args.enable_public_frontier_staggered_cells),
            fraction=float(args.public_frontier_staggered_fraction),
        ),
    )
    graph = _build_graph(
        cells=cells,
        blocking_boxes=blocking_boxes,
        clearance_m=float(args.path_clearance_m),
        max_edge_dist_m=float(args.route_graph_max_edge_dist_m),
        max_edge_z_delta_m=float(args.route_graph_max_edge_z_delta_m),
    )
    reachable = _reachable_cells(
        starts=starts,
        cells=cells,
        graph=graph,
        blocking_boxes=blocking_boxes,
        clearance_m=float(args.path_clearance_m),
        nearest_start_limit=int(args.route_nearest_start_limit),
    )
    start_safety = _start_safety_report(
        starts=starts,
        volume=volume,
        blocking_boxes=blocking_boxes,
        clearance_m=float(args.start_clearance_m),
    )
    start_visible_target_indices: set[int] = set()
    blocked_start_target_pairs = 0
    target_reports: list[dict[str, Any]] = []
    for target_index, target in enumerate(targets):
        visible_cells: list[dict[str, Any]] = []
        reachable_visible_cells: list[dict[str, Any]] = []
        target_inside_blocking_obstacle = any(
            _point_inside_box(target, box, clearance_m=float(args.target_clearance_m))
            for box in blocking_boxes
        )
        initial_visible_from_start_count = 0
        for start in starts:
            if _line_blocking_count(start, target, blocking_boxes, clearance_m=float(args.path_clearance_m)) > 0:
                blocked_start_target_pairs += 1
            start_visible, _ = _visible_from_pose(
                start,
                target,
                los_blocking_boxes,
                detection_range_m=float(args.detection_range_m),
                vertical_fov_min_deg=float(args.vertical_fov_min_deg),
                vertical_fov_max_deg=float(args.vertical_fov_max_deg),
                los_clearance_m=float(args.los_clearance_m),
            )
            if start_visible:
                initial_visible_from_start_count += 1
                start_visible_target_indices.add(int(target_index))
        for cell_pos, cell in enumerate(cells):
            visible, evidence = _visible_from_pose(
                tuple(float(value) for value in cell.xyz[:3]),
                target,
                los_blocking_boxes,
                detection_range_m=float(args.detection_range_m),
                vertical_fov_min_deg=float(args.vertical_fov_min_deg),
                vertical_fov_max_deg=float(args.vertical_fov_max_deg),
                los_clearance_m=float(args.los_clearance_m),
            )
            if not visible:
                continue
            record = {
                "public_cell_list_position": int(cell_pos),
                "public_cell_index": int(cell.index),
                "public_cell_xyz": [float(value) for value in cell.xyz],
                "distance_to_target_m": float(_distance(tuple(float(value) for value in cell.xyz[:3]), target)),
                "visibility_evidence": evidence,
                "reachable_path_cost_m": reachable.get(int(cell_pos)),
            }
            visible_cells.append(record)
            if int(cell_pos) in reachable:
                reachable_visible_cells.append(record)
        reachable_visible_cells.sort(key=lambda item: float(item.get("reachable_path_cost_m") or 1.0e9))
        legal_viewpoint = _find_reachable_target_viewpoint(
            target=target,
            starts=starts,
            cells=cells,
            reachable=reachable,
            blocking_boxes=blocking_boxes,
            los_blocking_boxes=los_blocking_boxes,
            volume=volume,
            detection_range_m=float(args.detection_range_m),
            vertical_fov_min_deg=float(args.vertical_fov_min_deg),
            vertical_fov_max_deg=float(args.vertical_fov_max_deg),
            los_clearance_m=float(args.los_clearance_m),
            path_clearance_m=float(args.path_clearance_m),
            viewpoint_clearance_m=float(args.viewpoint_clearance_m),
            viewpoint_radii_m=[float(value) for value in args.viewpoint_radii_m],
            viewpoint_z_offsets_m=[float(value) for value in args.viewpoint_z_offsets_m],
            viewpoint_azimuth_count=int(args.viewpoint_azimuth_count),
            viewpoint_attach_max_dist_m=float(args.viewpoint_attach_max_dist_m),
        )
        target_reports.append(
            {
                "target_index": int(target_index),
                "target_xyz": [float(value) for value in target],
                "target_inside_formal_volume": _inside_volume(target, volume),
                "target_inside_blocking_obstacle": bool(target_inside_blocking_obstacle),
                "target_not_inside_blocking_obstacle": not bool(target_inside_blocking_obstacle),
                "initial_visible_from_start_count": int(initial_visible_from_start_count),
                "visible_cell_count": int(len(visible_cells)),
                "reachable_visible_cell_count": int(len(reachable_visible_cells)),
                "target_visible_from_public_frontier": bool(visible_cells),
                "target_reachable_via_public_frontier_graph": len(reachable_visible_cells) >= int(args.min_reachable_visible_cells),
                "best_reachable_visible_cell": reachable_visible_cells[0] if reachable_visible_cells else None,
                "target_has_reachable_legal_viewpoint": bool(legal_viewpoint.get("found")),
                "best_reachable_legal_viewpoint": legal_viewpoint.get("best_viewpoint"),
            }
        )
    all_visible = all(row["target_visible_from_public_frontier"] for row in target_reports)
    all_reachable = all(row["target_reachable_via_public_frontier_graph"] for row in target_reports)
    all_targets_safe = all(
        bool(row["target_inside_formal_volume"]) and bool(row["target_not_inside_blocking_obstacle"])
        for row in target_reports
    )
    all_targets_discoverable = all(row["target_has_reachable_legal_viewpoint"] for row in target_reports)
    zero_reachable_visible_public_frontier_target_indices = [
        int(row["target_index"])
        for row in target_reports
        if int(row["reachable_visible_cell_count"]) < int(args.min_reachable_visible_cells)
    ]
    public_frontier_executor_contract_pass = len(zero_reachable_visible_public_frontier_target_indices) == 0
    start_target_pair_count = max(1, len(starts) * len(targets))
    blocked_start_target_fraction = float(blocked_start_target_pairs) / float(start_target_pair_count)
    initial_start_visible_target_count = len(start_visible_target_indices)
    max_initial_visible_targets = int(math.floor(float(len(targets)) * float(args.max_initial_start_visible_fraction)))
    initial_visibility_not_trivial = initial_start_visible_target_count <= max_initial_visible_targets
    start_target_blockage_nontrivial = blocked_start_target_fraction >= float(args.min_blocked_start_target_fraction)
    difficulty_pass = bool(initial_visibility_not_trivial and start_target_blockage_nontrivial)
    return {
        "layout_id": str(row.get("layout_id") or public_path.parent.name),
        "public_manifest": str(public_path),
        "hidden_manifest": str(hidden_path),
        "target_count": int(len(targets)),
        "agent_count": int(len(starts)),
        "public_manifest_has_no_targets": "targets" not in public,
        "hidden_manifest_policy_forbidden": not bool(hidden.get("policy_may_load_this_file")) and not bool(hidden.get("planner_may_load_this_file")),
        "start_safety": start_safety,
        "all_starts_safe": bool(start_safety.get("all_starts_safe")),
        "public_frontier_cell_count": int(len(cells)),
        "public_frontier_staggered_cells_enabled": bool(args.enable_public_frontier_staggered_cells),
        "public_frontier_staggered_fraction": float(args.public_frontier_staggered_fraction),
        "reachable_public_cell_count": int(len(reachable)),
        "blocking_visual_box_count": int(len(blocking_boxes)),
        "public_route_blocking_box_count": int(len(blocking_boxes)),
        "line_of_sight_blocking_box_count": int(len(los_blocking_boxes)),
        "public_route_soft_cost_box_count": int(len(cached_geometry.get("route_soft_cost_boxes") or [])),
        "geometry_source": str(args.geometry_source),
        "visual_stage_summary": visual_summary,
        "all_targets_visible_from_public_frontier": bool(all_visible),
        "all_targets_reachable_via_public_frontier_graph": bool(all_reachable),
        "public_frontier_executor_contract_pass": bool(public_frontier_executor_contract_pass),
        "zero_reachable_visible_public_frontier_target_count": int(
            len(zero_reachable_visible_public_frontier_target_indices)
        ),
        "zero_reachable_visible_public_frontier_target_indices": zero_reachable_visible_public_frontier_target_indices,
        "all_targets_safe": bool(all_targets_safe),
        "all_targets_have_reachable_legal_viewpoint": bool(all_targets_discoverable),
        "initial_start_visible_target_count": int(initial_start_visible_target_count),
        "max_initial_start_visible_targets_allowed": int(max_initial_visible_targets),
        "initial_visibility_not_trivial": bool(initial_visibility_not_trivial),
        "blocked_start_target_pair_count": int(blocked_start_target_pairs),
        "blocked_start_target_pair_fraction": float(blocked_start_target_fraction),
        "start_target_blockage_nontrivial": bool(start_target_blockage_nontrivial),
        "difficulty_pass": bool(difficulty_pass),
        "layout_pass": bool(
            start_safety.get("all_starts_safe")
            and all_targets_safe
            and all_targets_discoverable
            and (
                public_frontier_executor_contract_pass
                or bool(args.allow_sampled_legal_viewpoint_only_targets)
            )
            and difficulty_pass
            and len(cells) > 0
        ),
        "target_reports": target_reports,
    }


def audit(args: argparse.Namespace) -> dict[str, Any]:
    rows = _layout_rows_from_args(args)
    visual_cache: dict[str, dict[str, Any]] = {}
    layout_reports = [audit_layout(row, args, visual_cache) for row in rows]
    hard_failures = [
        (
            f"{row['layout_id']}:"
            f"starts_safe={row['all_starts_safe']}:"
            f"targets_safe={row['all_targets_safe']}:"
            f"discoverable={row['all_targets_have_reachable_legal_viewpoint']}:"
            f"public_frontier_contract={row['public_frontier_executor_contract_pass']}:"
            f"zero_public_targets={row['zero_reachable_visible_public_frontier_target_indices']}:"
            f"difficulty={row['difficulty_pass']}"
        )
        for row in layout_reports
        if not bool(row.get("layout_pass"))
    ]
    public_frontier_contract_failures = [
        (
            f"{row['layout_id']}:"
            f"zero_public_targets={row['zero_reachable_visible_public_frontier_target_indices']}"
        )
        for row in layout_reports
        if not bool(row.get("public_frontier_executor_contract_pass"))
    ]
    return {
        "schema": "md_qd_swarm_s4_s5_e10_target_safety_discoverability_audit_v2",
        "change_id": "s4_s5_e10_target_visibility_reachability_20260701",
        "gate_status": "pass" if not hard_failures and layout_reports else "fail",
        "hard_failures": hard_failures,
        "public_frontier_contract_failures": public_frontier_contract_failures,
        "public_frontier_contract_failure_count": int(len(public_frontier_contract_failures)),
        "public_frontier_executor_contract_required": not bool(
            args.allow_sampled_legal_viewpoint_only_targets
        ),
        "layout_count": int(len(layout_reports)),
        "layout_count_by_target_count": {
            str(count): sum(1 for row in layout_reports if int(row.get("target_count", -1)) == count)
            for count in sorted({4, 8, 16, *[int(row.get("target_count", -1)) for row in layout_reports]})
            if count > 0
        },
        "parameters": {
            "xy_step_m": float(args.xy_step_m),
            "z_values_m": [float(value) for value in args.z_values_m],
            "obstacle_clearance_m": float(args.obstacle_clearance_m),
            "public_frontier_staggered_cells_enabled": bool(args.enable_public_frontier_staggered_cells),
            "public_frontier_staggered_fraction": float(args.public_frontier_staggered_fraction),
            "path_clearance_m": float(args.path_clearance_m),
            "detection_range_m": float(args.detection_range_m),
            "vertical_fov_min_deg": float(args.vertical_fov_min_deg),
            "vertical_fov_max_deg": float(args.vertical_fov_max_deg),
            "los_clearance_m": float(args.los_clearance_m),
            "route_graph_max_edge_dist_m": float(args.route_graph_max_edge_dist_m),
            "route_graph_max_edge_z_delta_m": float(args.route_graph_max_edge_z_delta_m),
            "route_nearest_start_limit": int(args.route_nearest_start_limit),
            "min_reachable_visible_cells": int(args.min_reachable_visible_cells),
            "start_clearance_m": float(args.start_clearance_m),
            "target_clearance_m": float(args.target_clearance_m),
            "viewpoint_clearance_m": float(args.viewpoint_clearance_m),
            "viewpoint_radii_m": [float(value) for value in args.viewpoint_radii_m],
            "viewpoint_z_offsets_m": [float(value) for value in args.viewpoint_z_offsets_m],
            "viewpoint_azimuth_count": int(args.viewpoint_azimuth_count),
            "viewpoint_attach_max_dist_m": float(args.viewpoint_attach_max_dist_m),
            "allow_sampled_legal_viewpoint_only_targets": bool(
                args.allow_sampled_legal_viewpoint_only_targets
            ),
            "geometry_source": str(args.geometry_source),
            "opening_aware_geometry_dir": str(args.opening_aware_geometry_dir),
            "max_initial_start_visible_fraction": float(args.max_initial_start_visible_fraction),
            "min_blocked_start_target_fraction": float(args.min_blocked_start_target_fraction),
        },
        "layouts": layout_reports,
        "claim_boundary": [
            "This is a static start-safety, target-safety, discoverability, and nontriviality proxy, not a live policy success proof.",
            "Default passing status requires each target to be visible from at least one reachable public-frontier graph cell.",
            "Sampled legal viewpoints are diagnostic unless the executor explicitly supports planning to those off-lattice viewpoints.",
            "Complete initial visibility is treated as an easy-task warning.",
            "Passing this audit is required before T8/T16 smoke or training, but live trajectory, ContactSensor, OOB, and all-target gates are still required.",
            "Hidden coordinates are loaded only by this evaluator/audit script, not by actor/planner/training observations.",
        ],
    }


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-index", default=str(DEFAULT_INDEX))
    parser.add_argument("--public-manifest", default="")
    parser.add_argument("--hidden-manifest", default="")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--xy-step-m", type=float, default=10.0)
    parser.add_argument("--z-values-m", nargs="*", type=float, default=[9.0, 11.0, 13.0, 15.0])
    parser.add_argument("--obstacle-clearance-m", type=float, default=0.5)
    parser.add_argument(
        "--enable-public-frontier-staggered-cells",
        action="store_true",
        help=(
            "Add target-free half-step public observation cells to reduce coarse-grid "
            "visibility blind spots. This changes executor-searchable public cells, "
            "not evaluator target coordinates."
        ),
    )
    parser.add_argument("--public-frontier-staggered-fraction", type=float, default=0.5)
    parser.add_argument("--path-clearance-m", type=float, default=0.5)
    parser.add_argument("--detection-range-m", type=float, default=8.0)
    parser.add_argument("--vertical-fov-min-deg", type=float, default=-35.0)
    parser.add_argument("--vertical-fov-max-deg", type=float, default=35.0)
    parser.add_argument("--los-clearance-m", type=float, default=0.20)
    parser.add_argument("--route-graph-max-edge-dist-m", type=float, default=15.0)
    parser.add_argument("--route-graph-max-edge-z-delta-m", type=float, default=4.5)
    parser.add_argument("--route-nearest-start-limit", type=int, default=12)
    parser.add_argument("--geometry-source", choices=["legacy_visual", "opening_aware"], default="legacy_visual")
    parser.add_argument("--opening-aware-geometry-dir", default="")
    parser.add_argument("--min-reachable-visible-cells", type=int, default=1)
    parser.add_argument("--start-clearance-m", type=float, default=0.75)
    parser.add_argument("--target-clearance-m", type=float, default=0.25)
    parser.add_argument("--viewpoint-clearance-m", type=float, default=0.50)
    parser.add_argument("--viewpoint-radii-m", nargs="*", type=float, default=[2.5, 4.0, 6.0, 7.5])
    parser.add_argument("--viewpoint-z-offsets-m", nargs="*", type=float, default=[-2.0, -1.0, 0.0, 1.0, 2.0])
    parser.add_argument("--viewpoint-azimuth-count", type=int, default=24)
    parser.add_argument("--viewpoint-attach-max-dist-m", type=float, default=16.0)
    parser.add_argument(
        "--allow-sampled-legal-viewpoint-only-targets",
        action="store_true",
        help=(
            "Let layout_pass accept targets that only have sampled off-lattice "
            "legal viewpoints. Use only when the executor can intentionally plan "
            "to those viewpoints."
        ),
    )
    parser.add_argument("--max-initial-start-visible-fraction", type=float, default=0.25)
    parser.add_argument("--min-blocked-start-target-fraction", type=float, default=0.25)
    parser.add_argument("--no-simulation-app", action="store_true")
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    app = None
    if not bool(args.no_simulation_app):
        from isaacsim import SimulationApp

        app = SimulationApp({"headless": True})
    try:
        output_dir = Path(args.output_dir)
        if not output_dir.is_absolute():
            output_dir = ROOT / output_dir
        try:
            payload = audit(args)
        except Exception as exc:
            payload = {
                "schema": "md_qd_swarm_s4_s5_e10_target_safety_discoverability_audit_v2",
                "change_id": "s4_s5_e10_target_visibility_reachability_20260701",
                "gate_status": "fail_audit_runtime_error",
                "hard_failures": [f"{type(exc).__name__}: {exc}"],
                "layout_count": 0,
                "claim_boundary": [
                    "This audit did not complete; do not treat missing visibility/reachability evidence as a pass.",
                    "A prior passing audit can be used only if its manifests and scripts are verified to match the current run.",
                ],
            }
            _write_json(output_dir / "gate_decision.json", payload)
            _write_json(output_dir / "target_visibility_reachability_report.json", payload)
            print(
                json.dumps(
                    {
                        "gate_status": payload["gate_status"],
                        "hard_failures": payload["hard_failures"][:8],
                        "layout_count": payload["layout_count"],
                    },
                    indent=2,
                )
            )
            raise SystemExit(1)
        _write_json(output_dir / "gate_decision.json", payload)
        _write_json(output_dir / "target_visibility_reachability_report.json", payload)
        print(json.dumps({"gate_status": payload["gate_status"], "hard_failures": payload["hard_failures"][:8], "layout_count": payload["layout_count"]}, indent=2))
    finally:
        if app is not None:
            try:
                app.close(skip_cleanup=True)
            except TypeError:
                app.close()


if __name__ == "__main__":
    main()
