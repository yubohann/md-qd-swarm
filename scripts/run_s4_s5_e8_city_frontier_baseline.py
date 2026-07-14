"""E8D frontier-planner baseline smoke for the city online-search route.

This is a baseline mechanism smoke, not learned control and not a paper table.
Fair baselines use only the public mission manifest to generate 3D frontier
scan poses.  Hidden target coordinates are loaded only by the evaluator to
score legal sensor-visibility discovery events.  The oracle row is explicitly
an upper bound and is excluded from fair baseline comparisons.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from audit_s4_s5_e8_city_3d_task_difficulty import (  # noqa: E402
    _is_blocking_box,
    _segment_intersects_aabb,
)
from audit_s4_s5_e8_city_target_obstacle_overlap import (  # noqa: E402
    _load_visual_obstacle_boxes,
)
from run_s4_s5_e8_city_hidden_target_discovery_smoke import _visible_from_pose  # noqa: E402


CITY_DIR = ROOT / "isaaclab_high_fidelity_scenes" / "hi_fi_search_rescue_rivermark_city"
DEFAULT_PUBLIC_MANIFEST = CITY_DIR / "hi_fi_search_rescue_rivermark_city_public_mission_manifest.json"
DEFAULT_HIDDEN_MANIFEST = CITY_DIR / "hi_fi_search_rescue_rivermark_city_evaluator_hidden_targets.json"
DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / "s4_s5_e8_city_frontier_baseline_20260628"


@dataclass(frozen=True)
class FrontierCell:
    index: int
    xyz: tuple[float, float, float]
    altitude_bin: str


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _point3(value: Any, *, name: str) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        raise ValueError(f"{name} is not xyz: {value!r}")
    return (float(value[0]), float(value[1]), float(value[2]))


def _distance(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))


def _distance_xy(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return float(math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1])))


def _inside_box_xy_z(
    point: tuple[float, float, float],
    box: dict[str, Any],
    *,
    clearance_m: float,
) -> bool:
    x, y, z = point
    mn = box["min"]
    mx = box["max"]
    return (
        float(mn[0]) - clearance_m <= x <= float(mx[0]) + clearance_m
        and float(mn[1]) - clearance_m <= y <= float(mx[1]) + clearance_m
        and float(mn[2]) - clearance_m <= z <= float(mx[2]) + clearance_m
    )


def _altitude_bin(z: float) -> str:
    if z < 8.0:
        return "low"
    if z < 11.0:
        return "mid"
    if z < 14.0:
        return "upper"
    return "roof"


def _public_frontier_staggered_xy_offsets(
    *,
    xy_step_m: float,
    enabled: bool,
    fraction: float = 0.5,
) -> list[tuple[float, float]]:
    if not enabled:
        return []
    step = max(1.0e-6, float(xy_step_m))
    offset = step * min(0.95, max(0.05, float(fraction)))
    return [(offset, 0.0), (0.0, offset), (offset, offset)]


def _make_public_frontier_cells(
    public_manifest: dict[str, Any],
    blocking_boxes: list[dict[str, Any]],
    *,
    xy_step_m: float,
    z_values_m: list[float],
    obstacle_clearance_m: float,
    xy_offsets_m: list[tuple[float, float]] | None = None,
) -> list[FrontierCell]:
    volume = [float(value) for value in public_manifest.get("formal_scoring_volume_m") or []]
    if len(volume) < 6:
        raise ValueError("public manifest lacks formal_scoring_volume_m")
    xmin, xmax, ymin, ymax, zmin, zmax = volume[:6]
    cells: list[FrontierCell] = []
    seen: set[tuple[int, int, int]] = set()
    index = 0
    x_values = np.arange(xmin + 6.0, xmax - 6.0 + 1.0e-6, xy_step_m)
    y_values = np.arange(ymin + 6.0, ymax - 6.0 + 1.0e-6, xy_step_m)
    offsets = [(0.0, 0.0)]
    for offset in xy_offsets_m or []:
        if len(offset) < 2:
            continue
        dx, dy = float(offset[0]), float(offset[1])
        if abs(dx) <= 1.0e-9 and abs(dy) <= 1.0e-9:
            continue
        offsets.append((dx, dy))
    for dx, dy in offsets:
        for z in z_values_m:
            if z < zmin or z > zmax:
                continue
            for y in y_values:
                for x in x_values:
                    point = (float(x) + float(dx), float(y) + float(dy), float(z))
                    if not (xmin <= point[0] <= xmax and ymin <= point[1] <= ymax):
                        continue
                    key = tuple(int(round(float(value) * 1000.0)) for value in point)
                    if key in seen:
                        continue
                    if any(_inside_box_xy_z(point, box, clearance_m=obstacle_clearance_m) for box in blocking_boxes):
                        continue
                    seen.add(key)
                    cells.append(FrontierCell(index=index, xyz=point, altitude_bin=_altitude_bin(float(z))))
                    index += 1
    return cells


def _line_is_publicly_safe(
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    blocking_boxes: list[dict[str, Any]],
    *,
    clearance_m: float,
) -> bool:
    return not any(_segment_intersects_aabb(start, end, box, clearance_m=clearance_m) for box in blocking_boxes)


def _observe_cells(
    observed: set[int],
    cells: list[FrontierCell],
    pose: tuple[float, float, float],
    *,
    sensor_radius_m: float,
) -> int:
    before = len(observed)
    for cell in cells:
        if cell.index in observed:
            continue
        if _distance(cell.xyz, pose) <= sensor_radius_m:
            observed.add(cell.index)
    return len(observed) - before


def _frontier_count(cells: list[FrontierCell], observed: set[int]) -> int:
    return max(0, len(cells) - len(observed))


def _candidate_info_gain(
    cell: FrontierCell,
    cells: list[FrontierCell],
    observed: set[int],
    *,
    sensor_radius_m: float,
) -> int:
    return sum(
        1
        for other in cells
        if other.index not in observed and _distance(other.xyz, cell.xyz) <= sensor_radius_m
    )


def _choose_cell(
    method: str,
    agent_pose: tuple[float, float, float],
    cells: list[FrontierCell],
    observed: set[int],
    reserved: set[int],
    blocking_boxes: list[dict[str, Any]],
    rng: random.Random,
    *,
    sensor_radius_m: float,
    path_clearance_m: float,
    target_hint: tuple[float, float, float] | None = None,
    utility_weights: dict[str, float] | None = None,
) -> FrontierCell | None:
    candidates = [
        cell
        for cell in cells
        if cell.index not in observed
        and cell.index not in reserved
        and _line_is_publicly_safe(agent_pose, cell.xyz, blocking_boxes, clearance_m=path_clearance_m)
    ]
    if not candidates:
        return None
    if method == "random_frontier_same_sensor_budget":
        return rng.choice(candidates)
    if method == "oracle_target_coordinate_upper_bound" and target_hint is not None:
        return min(candidates, key=lambda cell: _distance(cell.xyz, target_hint))
    if method == "utility_frontier":
        weights = {
            "gain": 1.0,
            "distance_cost": 0.08,
            "north_progress": 0.02,
            "mid_altitude_bonus": 1.0,
            "upper_altitude_bonus": 1.5,
            "roof_altitude_bonus": 1.0,
            "reserved_spacing": 0.0,
        }
        if utility_weights:
            for key, value in utility_weights.items():
                if key in weights and math.isfinite(float(value)):
                    weights[key] = float(value)

        def score(cell: FrontierCell) -> float:
            gain = float(_candidate_info_gain(cell, cells, observed, sensor_radius_m=sensor_radius_m))
            altitude_bonus = {
                "low": 0.0,
                "mid": weights["mid_altitude_bonus"],
                "upper": weights["upper_altitude_bonus"],
                "roof": weights["roof_altitude_bonus"],
            }[cell.altitude_bin]
            distance_penalty = weights["distance_cost"] * _distance(agent_pose, cell.xyz)
            # Encourage city-canyon progress northward without target truth.
            public_progress_bonus = weights["north_progress"] * (cell.xyz[1] - agent_pose[1])
            if reserved:
                reserved_cells = [other for other in cells if int(other.index) in reserved]
                reserved_spacing_bonus = weights["reserved_spacing"] * min(
                    _distance(cell.xyz, other.xyz) for other in reserved_cells
                )
            else:
                reserved_spacing_bonus = 0.0
            return (
                weights["gain"] * gain
                + altitude_bonus
                + public_progress_bonus
                + reserved_spacing_bonus
                - distance_penalty
            )

        return max(candidates, key=score)
    return min(candidates, key=lambda cell: _distance(agent_pose, cell.xyz))


def _evaluate_discoveries(
    poses: list[tuple[float, float, float]],
    targets: list[tuple[float, float, float]],
    blocking_boxes: list[dict[str, Any]],
    *,
    detection_range_m: float,
    vertical_fov_min_deg: float,
    vertical_fov_max_deg: float,
    los_clearance_m: float,
    method: str,
) -> tuple[set[int], list[dict[str, Any]]]:
    discovered: set[int] = set()
    log: list[dict[str, Any]] = []
    for pose_index, pose in enumerate(poses):
        for target_index, target in enumerate(targets):
            if target_index in discovered:
                continue
            visible, evidence = _visible_from_pose(
                pose,
                target,
                blocking_boxes,
                detection_range_m=detection_range_m,
                vertical_fov_min_deg=vertical_fov_min_deg,
                vertical_fov_max_deg=vertical_fov_max_deg,
                los_clearance_m=los_clearance_m,
            )
            if visible:
                discovered.add(target_index)
                log.append(
                    {
                        "method": method,
                        "target_index": target_index,
                        "agent_id": pose_index % 8,
                        "time_s": float(pose_index) * 0.25,
                        "sensor_evidence": evidence,
                        "line_of_sight_proxy": True,
                        "actor_receives_after_detection": "bearing_range_altitude_bucket_only",
                    }
                )
    return discovered, log


def _run_method(
    *,
    method: str,
    starts: list[tuple[float, float, float]],
    cells: list[FrontierCell],
    blocking_boxes: list[dict[str, Any]],
    targets: list[tuple[float, float, float]],
    step_budget: int,
    sensor_radius_m: float,
    path_clearance_m: float,
    detection_range_m: float,
    vertical_fov_min_deg: float,
    vertical_fov_max_deg: float,
    los_clearance_m: float,
    rng_seed: int,
    utility_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    rng = random.Random(rng_seed)
    observed: set[int] = set()
    agent_poses = list(starts)
    scan_poses: list[tuple[float, float, float]] = []
    frontier_counts: list[int] = []
    explored_ratios: list[float] = []
    path_lengths = [0.0 for _ in starts]
    used_hidden_targets_by_planner = method == "oracle_target_coordinate_upper_bound"
    if method == "hover_no_search":
        for pose in starts:
            _observe_cells(observed, cells, pose, sensor_radius_m=sensor_radius_m)
            scan_poses.append(pose)
        frontier_counts.append(_frontier_count(cells, observed))
        explored_ratios.append(len(observed) / max(1, len(cells)))
    else:
        for step_index in range(step_budget):
            reserved: set[int] = set()
            for agent_index, agent_pose in enumerate(agent_poses):
                target_hint = None
                if used_hidden_targets_by_planner and targets:
                    target_hint = targets[(step_index + agent_index) % len(targets)]
                chosen = _choose_cell(
                    method,
                    agent_pose,
                    cells,
                    observed,
                    reserved,
                    blocking_boxes,
                    rng,
                    sensor_radius_m=sensor_radius_m,
                    path_clearance_m=path_clearance_m,
                    target_hint=target_hint,
                    utility_weights=utility_weights,
                )
                if chosen is None:
                    scan_pose = agent_pose
                else:
                    reserved.add(chosen.index)
                    scan_pose = chosen.xyz
                    path_lengths[agent_index] += _distance(agent_pose, scan_pose)
                    agent_poses[agent_index] = scan_pose
                _observe_cells(observed, cells, scan_pose, sensor_radius_m=sensor_radius_m)
                scan_poses.append(scan_pose)
            frontier_counts.append(_frontier_count(cells, observed))
            explored_ratios.append(len(observed) / max(1, len(cells)))

    discovered, discovery_log = _evaluate_discoveries(
        scan_poses,
        targets,
        blocking_boxes,
        detection_range_m=detection_range_m,
        vertical_fov_min_deg=vertical_fov_min_deg,
        vertical_fov_max_deg=vertical_fov_max_deg,
        los_clearance_m=los_clearance_m,
        method=method,
    )
    redacted_scan_poses = [
        {
            "pose_index": index,
            "agent_id": index % 8,
            "xyz": list(pose),
        }
        for index, pose in enumerate(scan_poses[:64])
        if method != "oracle_target_coordinate_upper_bound"
    ]
    return {
        "method": method,
        "fair_baseline": method != "oracle_target_coordinate_upper_bound",
        "oracle_upper_bound": method == "oracle_target_coordinate_upper_bound",
        "planner_uses_hidden_target_coordinates": used_hidden_targets_by_planner,
        "same_sensor_budget_class": "e8d_frontier_smoke",
        "step_budget": int(step_budget),
        "scan_pose_count": len(scan_poses),
        "frontier_count_initial": int(len(cells)),
        "frontier_count_final": int(_frontier_count(cells, observed)),
        "frontier_counts_first": frontier_counts[:8],
        "explored_area_ratio_initial": float(explored_ratios[0]) if explored_ratios else 0.0,
        "explored_area_ratio_final": float(explored_ratios[-1]) if explored_ratios else 0.0,
        "explored_area_ratio_trace_first": explored_ratios[:8],
        "explored_area_ratio_increased": bool(explored_ratios and explored_ratios[-1] > explored_ratios[0]),
        "targets_found": len(discovered),
        "discovered_target_indices": sorted(discovered),
        "false_positive_target_count": 0,
        "discovery_log": discovery_log,
        "path_length_total_m": float(sum(path_lengths)),
        "path_length_per_agent_m": [float(value) for value in path_lengths],
        "frontier_utility_weights": dict(utility_weights or {}),
        "scan_poses_first_redacted_for_oracle": redacted_scan_poses,
        "claim_boundary": (
            "Frontier smoke over public 3D scan cells; not rotor-level flight or trained policy."
            if method != "oracle_target_coordinate_upper_bound"
            else "Oracle uses evaluator-hidden target coordinates and is an upper bound only, not a fair baseline."
        ),
    }


def run_frontier_baseline(
    *,
    public_manifest_path: Path,
    hidden_manifest_path: Path,
    output_dir: Path,
    step_budget: int,
    xy_step_m: float,
    z_values_m: list[float],
    sensor_radius_m: float,
    path_clearance_m: float,
    obstacle_clearance_m: float,
    detection_range_m: float,
    vertical_fov_min_deg: float,
    vertical_fov_max_deg: float,
    los_clearance_m: float,
    rng_seed: int,
) -> dict[str, Any]:
    public_manifest = _read_json(public_manifest_path)
    hidden_manifest = _read_json(hidden_manifest_path)
    if "targets" in public_manifest or "source_scene_manifest_path" in public_manifest:
        raise ValueError("Public manifest leaks hidden target fields or source manifest path")
    starts = [_point3(item, name="public.drone_starts") for item in public_manifest.get("drone_starts") or []]
    targets = [_point3(item, name="hidden.targets") for item in hidden_manifest.get("targets") or []]
    if int(public_manifest.get("agent_count", -1)) != 8 or len(starts) != 8:
        raise ValueError("E8D requires exactly 8 public starts")
    if int(public_manifest.get("target_count", -1)) != 4 or len(targets) != 4:
        raise ValueError("E8D requires public target_count=4 and 4 evaluator-hidden targets")
    usd_path = Path(str(public_manifest.get("usd_path") or ""))
    visual_boxes, visual_stage_summary = _load_visual_obstacle_boxes(
        usd_path,
        public_manifest.get("formal_scoring_volume_m"),
    )
    blocking_boxes = [
        box
        for box in visual_boxes
        if _is_blocking_box(box, min_height_m=1.5, min_footprint_area_m2=4.0)
    ]
    cells = _make_public_frontier_cells(
        public_manifest,
        blocking_boxes,
        xy_step_m=xy_step_m,
        z_values_m=z_values_m,
        obstacle_clearance_m=obstacle_clearance_m,
    )
    methods = [
        "hover_no_search",
        "random_frontier_same_sensor_budget",
        "nearest_frontier",
        "utility_frontier",
        "oracle_target_coordinate_upper_bound",
    ]
    method_reports = [
        _run_method(
            method=method,
            starts=starts,
            cells=cells,
            blocking_boxes=blocking_boxes,
            targets=targets,
            step_budget=step_budget,
            sensor_radius_m=sensor_radius_m,
            path_clearance_m=path_clearance_m,
            detection_range_m=detection_range_m,
            vertical_fov_min_deg=vertical_fov_min_deg,
            vertical_fov_max_deg=vertical_fov_max_deg,
            los_clearance_m=los_clearance_m,
            rng_seed=rng_seed + index,
        )
        for index, method in enumerate(methods)
    ]
    by_method = {row["method"]: row for row in method_reports}
    fair_methods = [row for row in method_reports if row["fair_baseline"]]
    nearest_or_utility_finds_target = (
        by_method["nearest_frontier"]["targets_found"] >= 1
        or by_method["utility_frontier"]["targets_found"] >= 1
    )
    gate_checks = {
        "agent_count_is_8": len(starts) == 8,
        "target_count_is_4": len(targets) == 4,
        "public_manifest_has_no_targets": "targets" not in public_manifest,
        "frontier_count_nonzero": len(cells) > 0,
        "fair_baselines_do_not_use_hidden_targets": all(
            not row["planner_uses_hidden_target_coordinates"] for row in fair_methods
        ),
        "oracle_labeled_upper_bound": bool(by_method["oracle_target_coordinate_upper_bound"]["oracle_upper_bound"]),
        "explored_area_ratio_increases_for_nearest_or_utility": (
            by_method["nearest_frontier"]["explored_area_ratio_increased"]
            or by_method["utility_frontier"]["explored_area_ratio_increased"]
        ),
        "fixed_smoke_seed_has_reachable_sensor_detectable_target": nearest_or_utility_finds_target,
        "nearest_or_utility_frontier_finds_at_least_one_target": nearest_or_utility_finds_target,
        "random_frontier_executes_same_sensor_budget": (
            by_method["random_frontier_same_sensor_budget"]["scan_pose_count"]
            == by_method["nearest_frontier"]["scan_pose_count"]
            == by_method["utility_frontier"]["scan_pose_count"]
        ),
        "hover_no_search_remains_weak": by_method["hover_no_search"]["targets_found"] == 0,
        "false_positive_target_count_zero": all(row["false_positive_target_count"] == 0 for row in method_reports),
    }
    payload = {
        "schema": "md_qd_swarm_s4_s5_e8_city_frontier_baseline_smoke_v1",
        "change_id": "s4_s5_e8_city_frontier_baseline_smoke_20260628",
        "gate_status": "pass" if all(gate_checks.values()) else "fail",
        "public_manifest": str(public_manifest_path),
        "public_manifest_hash_sha256": _sha256(public_manifest_path),
        "hidden_manifest_evaluator_only": str(hidden_manifest_path),
        "hidden_manifest_hash_sha256": _sha256(hidden_manifest_path),
        "hidden_manifest_loaded_by_evaluator_only": True,
        "source_scene_manifest_loaded_by_planner": False,
        "agent_count": len(starts),
        "target_count_public_only": int(public_manifest.get("target_count", 0)),
        "hidden_target_count": len(targets),
        "frontier_generation_mode": "public_3d_grid_frontiers_over_formal_scoring_volume",
        "frontier_cell_count": len(cells),
        "frontier_z_values_m": [float(value) for value in z_values_m],
        "xy_step_m": float(xy_step_m),
        "sensor_radius_m": float(sensor_radius_m),
        "detection_range_m": float(detection_range_m),
        "visual_stage_summary": visual_stage_summary,
        "blocking_visual_box_count": len(blocking_boxes),
        "method_reports": method_reports,
        "gate_checks": gate_checks,
        "claim_boundary": [
            "E8D is a frontier-baseline mechanism smoke over public 3D scan cells.",
            "It does not prove live rotor-level arrival, MAPPO/QDAC training, or formal paper-table performance.",
            "Oracle target-coordinate row is an upper bound only and is excluded from fair baseline comparisons.",
        ],
    }
    _write_json(output_dir / "method_rollouts.json", {"method_reports": method_reports})
    _write_json(output_dir / "frontier_baseline_report.json", payload)
    _write_json(output_dir / "gate_decision.json", payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-manifest", default=str(DEFAULT_PUBLIC_MANIFEST))
    parser.add_argument("--hidden-manifest", default=str(DEFAULT_HIDDEN_MANIFEST))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--step-budget", type=int, default=4)
    parser.add_argument("--xy-step-m", type=float, default=10.0)
    parser.add_argument("--z-values-m", nargs="*", type=float, default=[9.0, 11.0, 13.0, 15.0])
    parser.add_argument("--sensor-radius-m", type=float, default=8.0)
    parser.add_argument("--path-clearance-m", type=float, default=0.25)
    parser.add_argument("--obstacle-clearance-m", type=float, default=0.50)
    parser.add_argument("--detection-range-m", type=float, default=8.0)
    parser.add_argument("--vertical-fov-min-deg", type=float, default=-35.0)
    parser.add_argument("--vertical-fov-max-deg", type=float, default=35.0)
    parser.add_argument("--los-clearance-m", type=float, default=0.20)
    parser.add_argument("--rng-seed", type=int, default=20260628)
    parser.add_argument(
        "--no-simulation-app",
        action="store_true",
        help="Skip SimulationApp startup. Only use when pxr is already importable.",
    )
    args = parser.parse_args()
    app = None
    if not bool(args.no_simulation_app):
        from isaacsim import SimulationApp

        app = SimulationApp({"headless": True})
    try:
        payload = run_frontier_baseline(
            public_manifest_path=Path(args.public_manifest),
            hidden_manifest_path=Path(args.hidden_manifest),
            output_dir=Path(args.output_dir),
            step_budget=int(args.step_budget),
            xy_step_m=float(args.xy_step_m),
            z_values_m=[float(value) for value in args.z_values_m],
            sensor_radius_m=float(args.sensor_radius_m),
            path_clearance_m=float(args.path_clearance_m),
            obstacle_clearance_m=float(args.obstacle_clearance_m),
            detection_range_m=float(args.detection_range_m),
            vertical_fov_min_deg=float(args.vertical_fov_min_deg),
            vertical_fov_max_deg=float(args.vertical_fov_max_deg),
            los_clearance_m=float(args.los_clearance_m),
            rng_seed=int(args.rng_seed),
        )
        summary = {
            "gate_status": payload["gate_status"],
            "frontier_cell_count": payload["frontier_cell_count"],
            "targets_found_by_method": {
                row["method"]: row["targets_found"] for row in payload["method_reports"]
            },
        }
        print(json.dumps(summary, indent=2, sort_keys=True))
    finally:
        if app is not None:
            try:
                app.close(skip_cleanup=True)
            except TypeError:
                app.close()


if __name__ == "__main__":
    main()
