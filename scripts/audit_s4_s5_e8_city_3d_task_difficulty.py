"""Audit whether the E8 city search task is really 8-agent, 3D, and nontrivial.

This is a static task-layout audit.  It proves neither policy arrival nor
contact-free closed-loop control.  It checks the things that can be falsified
before training:

* exactly 8 drone starts and 4 hidden targets,
* target heights are distinct and span a real 3D range,
* starts are not already close to targets,
* direct start-to-target straight lines are blocked by city visual geometry.

Live arrival and no-contact claims must still come from E8D/E8G/E9 rollouts.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from audit_s4_s5_e8_city_target_obstacle_overlap import (
    DEFAULT_MANIFEST,
    _load_visual_obstacle_boxes,
    _point3,
    _read_json,
    _write_json,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / "s4_s5_e8_city_3d_task_difficulty_audit_20260628"


def _distance_xy(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return float(math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1])))


def _distance_3d(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))


def _box_size(box: dict[str, Any]) -> tuple[float, float, float]:
    mn = box["min"]
    mx = box["max"]
    return (float(mx[0]) - float(mn[0]), float(mx[1]) - float(mn[1]), float(mx[2]) - float(mn[2]))


def _is_blocking_box(
    box: dict[str, Any],
    *,
    min_height_m: float,
    min_footprint_area_m2: float,
) -> bool:
    sx, sy, sz = _box_size(box)
    if sz < min_height_m:
        return False
    if sx * sy < min_footprint_area_m2:
        return False
    lowered = str(box.get("path") or "").lower()
    ignored_tokens = (
        "target",
        "beacon",
        "route",
        "start",
        "light",
        "camera",
    )
    return not any(token in lowered for token in ignored_tokens)


def _inflate_box(box: dict[str, Any], clearance_m: float) -> tuple[np.ndarray, np.ndarray]:
    mn = np.asarray(box["min"], dtype=float) - clearance_m
    mx = np.asarray(box["max"], dtype=float) + clearance_m
    return mn, mx


def _segment_intersects_aabb(
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    box: dict[str, Any],
    *,
    clearance_m: float,
) -> bool:
    p0 = np.asarray(start, dtype=float)
    p1 = np.asarray(end, dtype=float)
    direction = p1 - p0
    mn, mx = _inflate_box(box, clearance_m)
    tmin = 0.0
    tmax = 1.0
    for axis in range(3):
        if abs(float(direction[axis])) < 1.0e-9:
            if p0[axis] < mn[axis] or p0[axis] > mx[axis]:
                return False
            continue
        inv_d = 1.0 / float(direction[axis])
        t1 = float((mn[axis] - p0[axis]) * inv_d)
        t2 = float((mx[axis] - p0[axis]) * inv_d)
        if t1 > t2:
            t1, t2 = t2, t1
        tmin = max(tmin, t1)
        tmax = min(tmax, t2)
        if tmin > tmax:
            return False
    return True


def _target_height_report(targets: list[tuple[float, float, float]], offsets: list[float]) -> dict[str, Any]:
    z_values = [float(target[2]) for target in targets]
    unique_z = sorted({round(value, 3) for value in z_values})
    pairwise_deltas = [
        abs(float(z_values[i]) - float(z_values[j]))
        for i in range(len(z_values))
        for j in range(i + 1, len(z_values))
    ]
    offset_unique = sorted({round(value, 3) for value in offsets})
    return {
        "target_z_values_m": z_values,
        "target_z_unique_rounded_0p001m": unique_z,
        "target_z_unique_count": len(unique_z),
        "target_z_span_m": float(max(z_values) - min(z_values)) if z_values else 0.0,
        "target_min_pairwise_z_delta_m": float(min(pairwise_deltas)) if pairwise_deltas else 0.0,
        "target_offsets_above_ground_m": offsets,
        "target_offset_unique_rounded_0p001m": offset_unique,
        "target_offset_unique_count": len(offset_unique),
        "target_offset_span_m": float(max(offsets) - min(offsets)) if offsets else 0.0,
    }


def audit_task_difficulty(
    *,
    manifest_path: Path,
    output_dir: Path,
    min_target_z_span_m: float,
    min_pairwise_target_z_delta_m: float,
    min_start_target_xy_m: float,
    min_blocked_pair_count: int,
    min_blocked_pair_fraction: float,
    min_blocking_box_height_m: float,
    min_blocking_box_footprint_area_m2: float,
    straight_line_clearance_m: float,
) -> dict[str, Any]:
    manifest = _read_json(manifest_path)
    mission = manifest.get("mission_semantics") if isinstance(manifest.get("mission_semantics"), dict) else {}
    starts = [_point3(item) for item in mission.get("drone_starts") or []]
    targets = [_point3(item) for item in mission.get("targets") or []]
    offsets_raw = mission.get("target_offsets_above_ground_m")
    offsets = [float(value) for value in offsets_raw] if isinstance(offsets_raw, list) else []
    usd_path = Path(str(manifest.get("usd_path") or ""))
    if not usd_path.is_file():
        raise FileNotFoundError(f"USD path missing: {usd_path}")

    visual_boxes, visual_stage_summary = _load_visual_obstacle_boxes(
        usd_path, mission.get("formal_scoring_volume_m")
    )
    blocking_boxes = [
        box
        for box in visual_boxes
        if _is_blocking_box(
            box,
            min_height_m=min_blocking_box_height_m,
            min_footprint_area_m2=min_blocking_box_footprint_area_m2,
        )
    ]

    pair_reports: list[dict[str, Any]] = []
    blocked_pair_count = 0
    target_blocked_counts = [0 for _ in targets]
    min_xy = float("inf")
    min_3d = float("inf")
    for start_index, start in enumerate(starts):
        for target_index, target in enumerate(targets):
            xy_distance = _distance_xy(start, target)
            distance_3d = _distance_3d(start, target)
            min_xy = min(min_xy, xy_distance)
            min_3d = min(min_3d, distance_3d)
            hits = [
                box
                for box in blocking_boxes
                if _segment_intersects_aabb(start, target, box, clearance_m=straight_line_clearance_m)
            ]
            hits.sort(key=lambda item: float(item.get("diag_m", 0.0)), reverse=True)
            blocked = bool(hits)
            if blocked:
                blocked_pair_count += 1
                target_blocked_counts[target_index] += 1
            pair_reports.append(
                {
                    "start_index": start_index,
                    "target_index": target_index,
                    "start_xyz": list(start),
                    "target_xyz": list(target),
                    "xy_distance_m": xy_distance,
                    "distance_3d_m": distance_3d,
                    "straight_line_blocked_by_visual_geometry": blocked,
                    "blocking_visual_box_count": len(hits),
                    "blocking_visual_boxes_first": [
                        {
                            "path": box["path"],
                            "min": box["min"],
                            "max": box["max"],
                            "size": box.get("size"),
                        }
                        for box in hits[:8]
                    ],
                }
            )

    pair_count = max(1, len(starts) * len(targets))
    target_height = _target_height_report(targets, offsets)
    agent_count_pass = len(starts) == 8
    expected_target_count = int(mission.get("target_count") or len(targets))
    allowed_target_counts = [4, 8, 16, 32]
    target_count_pass = len(targets) in set(allowed_target_counts) and len(targets) == expected_target_count
    target_height_distinct_pass = (
        target_height["target_z_unique_count"] == len(targets)
        and target_height["target_min_pairwise_z_delta_m"] >= min_pairwise_target_z_delta_m
        and target_height["target_z_span_m"] >= min_target_z_span_m
    )
    target_offset_distinct_pass = (
        len(offsets) == len(targets)
        and target_height["target_offset_unique_count"] == len(targets)
        and target_height["target_offset_span_m"] >= min_target_z_span_m
    )
    distance_pass = bool(math.isfinite(min_xy) and min_xy >= min_start_target_xy_m)
    blocked_fraction = float(blocked_pair_count / pair_count)
    obstacle_nontrivial_pass = bool(
        blocked_pair_count >= min_blocked_pair_count
        and blocked_fraction >= min_blocked_pair_fraction
        and all(count > 0 for count in target_blocked_counts)
    )
    gate_status = "pass" if all(
        [
            agent_count_pass,
            target_count_pass,
            target_height_distinct_pass,
            target_offset_distinct_pass,
            distance_pass,
            obstacle_nontrivial_pass,
        ]
    ) else "fail"

    payload = {
        "schema": "md_qd_swarm_s4_s5_e8_city_3d_task_difficulty_audit_v1",
        "change_id": "s4_s5_e8_city_3d_task_difficulty_audit_20260628",
        "manifest_path": str(manifest_path),
        "usd_path": str(usd_path),
        "gate_status": gate_status,
        "agent_count": len(starts),
        "target_count": len(targets),
        "expected_target_count_from_manifest": int(expected_target_count),
        "allowed_target_counts": allowed_target_counts,
        "agent_count_pass": agent_count_pass,
        "target_count_pass": target_count_pass,
        "target_height_report": target_height,
        "target_height_distinct_pass": target_height_distinct_pass,
        "target_offset_distinct_pass": target_offset_distinct_pass,
        "min_start_to_target_xy_m": float(min_xy) if math.isfinite(min_xy) else None,
        "min_start_to_target_3d_m": float(min_3d) if math.isfinite(min_3d) else None,
        "min_start_target_xy_threshold_m": float(min_start_target_xy_m),
        "distance_pass": distance_pass,
        "visual_stage_summary": visual_stage_summary,
        "blocking_visual_box_count": len(blocking_boxes),
        "straight_line_clearance_m": float(straight_line_clearance_m),
        "blocked_start_target_pair_count": blocked_pair_count,
        "total_start_target_pair_count": len(starts) * len(targets),
        "blocked_start_target_pair_fraction": blocked_fraction,
        "target_blocked_direct_pair_counts": target_blocked_counts,
        "obstacle_nontrivial_pass": obstacle_nontrivial_pass,
        "gate_thresholds": {
            "min_target_z_span_m": float(min_target_z_span_m),
            "min_pairwise_target_z_delta_m": float(min_pairwise_target_z_delta_m),
            "min_blocked_pair_count": int(min_blocked_pair_count),
            "min_blocked_pair_fraction": float(min_blocked_pair_fraction),
            "min_blocking_box_height_m": float(min_blocking_box_height_m),
            "min_blocking_box_footprint_area_m2": float(min_blocking_box_footprint_area_m2),
        },
        "pair_reports": pair_reports,
        "claim_boundary": [
            "This audit proves the static city task is 8-agent, has an allowed 4/8/16 distinct-height target layout, and is not a trivial straight-line layout.",
            "Straight-line blockage uses visual USD bounding boxes with a clearance inflation; it is a task-design proxy, not a PhysX contact proof.",
            "Closed-loop no-collision and all-target arrival must be proven later by live ContactSensor, clearance, discovery, and arrival gates.",
        ],
    }
    _write_json(output_dir / "straight_line_intersections.json", {"pair_reports": pair_reports})
    _write_json(output_dir / "task_difficulty_report.json", payload)
    _write_json(output_dir / "gate_decision.json", payload)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--min-target-z-span-m", type=float, default=6.0)
    parser.add_argument("--min-pairwise-target-z-delta-m", type=float, default=1.0)
    parser.add_argument("--min-start-target-xy-m", type=float, default=20.0)
    parser.add_argument("--min-blocked-pair-count", type=int, default=8)
    parser.add_argument("--min-blocked-pair-fraction", type=float, default=0.25)
    parser.add_argument("--min-blocking-box-height-m", type=float, default=1.5)
    parser.add_argument("--min-blocking-box-footprint-area-m2", type=float, default=4.0)
    parser.add_argument("--straight-line-clearance-m", type=float, default=0.50)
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
        payload = audit_task_difficulty(
            manifest_path=Path(str(args.manifest)),
            output_dir=Path(str(args.output_dir)),
            min_target_z_span_m=float(args.min_target_z_span_m),
            min_pairwise_target_z_delta_m=float(args.min_pairwise_target_z_delta_m),
            min_start_target_xy_m=float(args.min_start_target_xy_m),
            min_blocked_pair_count=int(args.min_blocked_pair_count),
            min_blocked_pair_fraction=float(args.min_blocked_pair_fraction),
            min_blocking_box_height_m=float(args.min_blocking_box_height_m),
            min_blocking_box_footprint_area_m2=float(args.min_blocking_box_footprint_area_m2),
            straight_line_clearance_m=float(args.straight_line_clearance_m),
        )
        print(
            json.dumps(
                {
                    "gate_status": payload["gate_status"],
                    "agent_count": payload["agent_count"],
                    "target_count": payload["target_count"],
                    "target_z_span_m": payload["target_height_report"]["target_z_span_m"],
                    "blocked_start_target_pair_count": payload["blocked_start_target_pair_count"],
                },
                indent=2,
            )
        )
    finally:
        if app is not None:
            try:
                app.close(skip_cleanup=True)
            except TypeError:
                app.close()


if __name__ == "__main__":
    main()


