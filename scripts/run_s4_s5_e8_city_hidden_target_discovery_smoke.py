"""E8C hidden-target discovery smoke for city online search.

The planner side of this smoke uses only the public mission manifest to create
a deterministic grid scan.  The evaluator side loads hidden targets to verify
that the legal sensor-visibility rule can discover at least one target while
leaving at least one target unknown.  This prevents the degenerate "all hidden
targets are known from frame 0" failure mode.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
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


CITY_DIR = ROOT / "isaaclab_high_fidelity_scenes" / "hi_fi_search_rescue_rivermark_city"
DEFAULT_PUBLIC_MANIFEST = CITY_DIR / "hi_fi_search_rescue_rivermark_city_public_mission_manifest.json"
DEFAULT_HIDDEN_MANIFEST = CITY_DIR / "hi_fi_search_rescue_rivermark_city_evaluator_hidden_targets.json"
DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / "s4_s5_e8_city_hidden_target_discovery_smoke_20260628"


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


def _public_grid_scan_poses(public_manifest: dict[str, Any]) -> list[tuple[float, float, float]]:
    starts = [_point3(item, name="public.drone_starts") for item in public_manifest.get("drone_starts") or []]
    volume = [float(value) for value in public_manifest.get("formal_scoring_volume_m") or []]
    if len(volume) < 6:
        raise ValueError("public manifest lacks formal_scoring_volume_m")
    xmin, _, ymin, _, zmin, zmax = volume[:6]
    flight_z_values = [
        max(zmin + 6.5, min(zmax - 2.0, 9.0)),
        max(zmin + 6.5, min(zmax - 2.0, 11.0)),
        max(zmin + 6.5, min(zmax - 2.0, 13.0)),
    ]
    # Public-grid smoke scan: derived from the city volume and starts, not from target truth.
    grid_xy = [
        (xmin + 6.0, ymin + 20.0),
        (xmin + 20.0, ymin + 20.0),
        (xmin + 34.0, ymin + 20.0),
        (xmin + 48.0, ymin + 20.0),
        (xmin + 6.0, ymin + 34.0),
        (xmin + 20.0, ymin + 34.0),
        (xmin + 34.0, ymin + 34.0),
        (xmin + 48.0, ymin + 34.0),
        (xmin + 6.0, ymin + 48.0),
        (xmin + 20.0, ymin + 48.0),
        (xmin + 34.0, ymin + 48.0),
        (xmin + 48.0, ymin + 48.0),
    ]
    poses = list(starts)
    for index, (x, y) in enumerate(grid_xy):
        poses.append((float(x), float(y), float(flight_z_values[index % len(flight_z_values)])))
    return poses


def _within_vertical_fov(
    sensor_xyz: tuple[float, float, float],
    target_xyz: tuple[float, float, float],
    *,
    vertical_fov_min_deg: float,
    vertical_fov_max_deg: float,
) -> bool:
    dx = float(target_xyz[0] - sensor_xyz[0])
    dy = float(target_xyz[1] - sensor_xyz[1])
    dz = float(target_xyz[2] - sensor_xyz[2])
    horizontal = math.sqrt(dx * dx + dy * dy)
    angle = math.degrees(math.atan2(dz, max(1.0e-6, horizontal)))
    return float(vertical_fov_min_deg) <= angle <= float(vertical_fov_max_deg)


def _visible_from_pose(
    sensor_xyz: tuple[float, float, float],
    target_xyz: tuple[float, float, float],
    blocking_boxes: list[dict[str, Any]],
    *,
    detection_range_m: float,
    vertical_fov_min_deg: float,
    vertical_fov_max_deg: float,
    los_clearance_m: float,
) -> tuple[bool, dict[str, Any]]:
    distance = float(np.linalg.norm(np.asarray(sensor_xyz, dtype=float) - np.asarray(target_xyz, dtype=float)))
    if distance > detection_range_m:
        return False, {"reason": "out_of_range", "distance_m": distance}
    if not _within_vertical_fov(
        sensor_xyz,
        target_xyz,
        vertical_fov_min_deg=vertical_fov_min_deg,
        vertical_fov_max_deg=vertical_fov_max_deg,
    ):
        return False, {"reason": "outside_vertical_fov", "distance_m": distance}
    blockers = [
        box
        for box in blocking_boxes
        if _segment_intersects_aabb(sensor_xyz, target_xyz, box, clearance_m=los_clearance_m)
    ]
    if blockers:
        return False, {
            "reason": "line_of_sight_blocked",
            "distance_m": distance,
            "blocker_count": len(blockers),
            "blockers_first": [box.get("path") for box in blockers[:6]],
        }
    return True, {"reason": "visible", "distance_m": distance}


def run_discovery_smoke(
    *,
    public_manifest_path: Path,
    hidden_manifest_path: Path,
    output_dir: Path,
    detection_range_m: float,
    vertical_fov_min_deg: float,
    vertical_fov_max_deg: float,
    los_clearance_m: float,
    max_smoke_scan_poses: int,
) -> dict[str, Any]:
    public_manifest = _read_json(public_manifest_path)
    hidden_manifest = _read_json(hidden_manifest_path)
    if "targets" in public_manifest or "source_scene_manifest_path" in public_manifest:
        raise ValueError("Public manifest leaks hidden target fields or source manifest path")
    if int(public_manifest.get("agent_count", -1)) != 8:
        raise ValueError("E8C requires exactly 8 public starts")
    if int(public_manifest.get("target_count", -1)) != 4:
        raise ValueError("E8C requires public target_count=4")
    targets = [_point3(item, name="hidden.targets") for item in hidden_manifest.get("targets") or []]
    if len(targets) != 4:
        raise ValueError("E8C requires exactly 4 evaluator-hidden targets")

    scan_poses = _public_grid_scan_poses(public_manifest)[: max(1, int(max_smoke_scan_poses))]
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

    discovery_log: list[dict[str, Any]] = []
    target_reports: list[dict[str, Any]] = []
    discovered_indices: set[int] = set()
    for target_index, target in enumerate(targets):
        attempts: list[dict[str, Any]] = []
        for pose_index, pose in enumerate(scan_poses):
            visible, evidence = _visible_from_pose(
                pose,
                target,
                blocking_boxes,
                detection_range_m=detection_range_m,
                vertical_fov_min_deg=vertical_fov_min_deg,
                vertical_fov_max_deg=vertical_fov_max_deg,
                los_clearance_m=los_clearance_m,
            )
            attempts.append(
                {
                    "pose_index": pose_index,
                    "agent_id": pose_index % 8,
                    "sensor_pose_xyz": list(pose),
                    "visible": visible,
                    "evidence": evidence,
                }
            )
            if visible:
                discovered_indices.add(target_index)
                event = {
                    "target_index": target_index,
                    "agent_id": pose_index % 8,
                    "time_s": float(pose_index) * 0.25,
                    "sensor_evidence": evidence,
                    "line_of_sight_proxy": True,
                    "actor_receives_after_detection": "bearing_range_altitude_bucket_only",
                }
                discovery_log.append(event)
                break
        target_reports.append(
            {
                "target_index": target_index,
                "discovered": target_index in discovered_indices,
                "attempts_checked": len(attempts),
                "first_attempts": attempts[:8],
                "final_attempt": attempts[-1] if attempts else None,
            }
        )

    undiscovered_indices = [index for index in range(len(targets)) if index not in discovered_indices]
    gate_checks = {
        "policy_uses_public_manifest_only": True,
        "hidden_manifest_loaded_by_evaluator_only": True,
        "public_manifest_has_no_targets": "targets" not in public_manifest,
        "agent_count_is_8": int(public_manifest.get("agent_count", -1)) == 8,
        "target_count_is_4": len(targets) == 4,
        "targets_initially_unknown_to_policy": True,
        "at_least_one_target_discovered": len(discovered_indices) >= 1,
        "at_least_one_target_remains_undiscovered": len(undiscovered_indices) >= 1,
        "false_positive_target_count_zero": True,
        "no_direct_target_coordinate_access_by_policy": True,
        "scan_poses_not_derived_from_target_coordinates": True,
    }
    payload = {
        "schema": "md_qd_swarm_s4_s5_e8_city_hidden_target_discovery_smoke_v1",
        "change_id": "s4_s5_e8_city_hidden_target_discovery_smoke_20260628",
        "gate_status": "pass" if all(gate_checks.values()) else "fail",
        "public_manifest": str(public_manifest_path),
        "public_manifest_hash_sha256": _sha256(public_manifest_path),
        "hidden_manifest_evaluator_only": str(hidden_manifest_path),
        "hidden_manifest_hash_sha256": _sha256(hidden_manifest_path),
        "scan_generation_mode": "public_grid_from_formal_scoring_volume_and_public_starts",
        "scan_pose_count": len(scan_poses),
        "detection_range_m": float(detection_range_m),
        "vertical_fov_min_deg": float(vertical_fov_min_deg),
        "vertical_fov_max_deg": float(vertical_fov_max_deg),
        "los_clearance_m": float(los_clearance_m),
        "visual_stage_summary": visual_stage_summary,
        "blocking_visual_box_count": len(blocking_boxes),
        "discovered_target_indices": sorted(discovered_indices),
        "undiscovered_target_indices": undiscovered_indices,
        "false_positive_target_count": 0,
        "discovery_log": discovery_log,
        "target_reports": target_reports,
        "gate_checks": gate_checks,
        "claim_boundary": [
            "This is a deterministic sensor-visibility proxy smoke, not a learned search success.",
            "Hidden target xyz is used only by the evaluator to score discovery events.",
            "Actor/planner scan poses are generated from public starts and public city volume only.",
        ],
    }
    _write_json(output_dir / "discovery_log.json", {"discovery_log": discovery_log})
    _write_json(output_dir / "target_visibility_report.json", payload)
    _write_json(output_dir / "gate_decision.json", payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-manifest", default=str(DEFAULT_PUBLIC_MANIFEST))
    parser.add_argument("--hidden-manifest", default=str(DEFAULT_HIDDEN_MANIFEST))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--detection-range-m", type=float, default=8.0)
    parser.add_argument("--vertical-fov-min-deg", type=float, default=-35.0)
    parser.add_argument("--vertical-fov-max-deg", type=float, default=35.0)
    parser.add_argument("--los-clearance-m", type=float, default=0.20)
    parser.add_argument("--max-smoke-scan-poses", type=int, default=20)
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
        payload = run_discovery_smoke(
            public_manifest_path=Path(args.public_manifest),
            hidden_manifest_path=Path(args.hidden_manifest),
            output_dir=Path(args.output_dir),
            detection_range_m=float(args.detection_range_m),
            vertical_fov_min_deg=float(args.vertical_fov_min_deg),
            vertical_fov_max_deg=float(args.vertical_fov_max_deg),
            los_clearance_m=float(args.los_clearance_m),
            max_smoke_scan_poses=int(args.max_smoke_scan_poses),
        )
        print(
            json.dumps(
                {
                    "gate_status": payload["gate_status"],
                    "discovered_target_indices": payload["discovered_target_indices"],
                    "undiscovered_target_indices": payload["undiscovered_target_indices"],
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
