"""Audit target-detection opportunity in an existing Rivermark trajectory.

This audit is deliberately simulator-free.  It measures whether any recorded
drone pose entered the range and vertical-FOV portion of the live evaluator's
detection contract.  Line-of-sight is not re-evaluated: if no pose reaches the
range/FOV gate, obstacle geometry cannot explain the missing discovery event.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _xyz(value: Any, *, field: str) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        raise ValueError(f"{field} is not an xyz row: {value!r}")
    xyz = (float(value[0]), float(value[1]), float(value[2]))
    if not all(math.isfinite(item) for item in xyz):
        raise ValueError(f"{field} contains a non-finite value: {value!r}")
    return xyz


def _target_xyz(item: Any, *, index: int) -> tuple[float, float, float]:
    if isinstance(item, dict):
        for key in ("xyz_m", "xyz", "position_m", "position"):
            if key in item:
                return _xyz(item[key], field=f"targets[{index}].{key}")
    return _xyz(item, field=f"targets[{index}]")


def _bounds(rows: list[tuple[float, float, float]]) -> dict[str, list[float]]:
    return {
        "min_xyz": [min(row[axis] for row in rows) for axis in range(3)],
        "max_xyz": [max(row[axis] for row in rows) for axis in range(3)],
    }


def _binding(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "sha256": _sha256(path), "bytes": path.stat().st_size}


def audit(
    *,
    telemetry_path: Path,
    hidden_manifest_path: Path,
    output_path: Path,
    detection_range_m: float,
    vertical_fov_min_deg: float,
    vertical_fov_max_deg: float,
    max_records: int | None,
) -> dict[str, Any]:
    telemetry = _read_json(telemetry_path)
    hidden_manifest = _read_json(hidden_manifest_path)
    all_records = telemetry.get("records") if isinstance(telemetry, dict) else None
    if not isinstance(all_records, list) or not all_records:
        raise ValueError("telemetry.records must be a non-empty list")
    if max_records is not None and max_records <= 0:
        raise ValueError("max_records must be positive when provided")
    records = all_records if max_records is None else all_records[:max_records]
    target_items = hidden_manifest.get("targets") if isinstance(hidden_manifest, dict) else None
    if not isinstance(target_items, list) or not target_items:
        raise ValueError("hidden manifest targets must be a non-empty list")

    targets = [_target_xyz(item, index=index) for index, item in enumerate(target_items)]
    target_ids = [
        str(item.get("target_id") or index) if isinstance(item, dict) else str(index)
        for index, item in enumerate(target_items)
    ]
    all_poses: list[tuple[float, float, float]] = []
    per_target: list[dict[str, Any]] = []
    for target_index, target in enumerate(targets):
        minimum: dict[str, Any] | None = None
        range_sample_count = 0
        range_fov_sample_count = 0
        for record_position, record in enumerate(records):
            poses_raw = record.get("root_pos_w") if isinstance(record, dict) else None
            if not isinstance(poses_raw, list) or not poses_raw:
                raise ValueError(f"records[{record_position}].root_pos_w must be non-empty")
            poses = [
                _xyz(value, field=f"records[{record_position}].root_pos_w[{agent_id}]")
                for agent_id, value in enumerate(poses_raw)
            ]
            if target_index == 0:
                all_poses.extend(poses)
            for agent_id, pose in enumerate(poses):
                dx = target[0] - pose[0]
                dy = target[1] - pose[1]
                dz = target[2] - pose[2]
                xy_distance = math.hypot(dx, dy)
                distance = math.sqrt(dx * dx + dy * dy + dz * dz)
                vertical_angle = math.degrees(math.atan2(dz, max(1.0e-6, xy_distance)))
                in_range = distance <= detection_range_m
                in_fov = vertical_fov_min_deg <= vertical_angle <= vertical_fov_max_deg
                range_sample_count += int(in_range)
                range_fov_sample_count += int(in_range and in_fov)
                sample = {
                    "agent_id": agent_id,
                    "distance_3d_m": distance,
                    "distance_xy_m": xy_distance,
                    "policy_update_index": int(record.get("policy_update_index", record_position)),
                    "pose_xyz_m": list(pose),
                    "record_position": record_position,
                    "time_s": float(record.get("time_s", 0.0)),
                    "vertical_angle_deg": vertical_angle,
                }
                if minimum is None or distance < float(minimum["distance_3d_m"]):
                    minimum = sample
        assert minimum is not None
        per_target.append(
            {
                "target_id": target_ids[target_index],
                "target_index": target_index,
                "target_xyz_m": list(target),
                "minimum_approach": minimum,
                "pose_samples_within_detection_range": range_sample_count,
                "pose_samples_within_range_and_vertical_fov": range_fov_sample_count,
            }
        )

    last_update = int(records[-1].get("policy_update_index", len(records) - 1))
    last_time_s = float(records[-1].get("time_s", 0.0))

    def _inside_horizon(event: Any) -> bool:
        if not isinstance(event, dict):
            return False
        if event.get("policy_update_index") is not None:
            return int(event["policy_update_index"]) <= last_update
        if event.get("time_s") is not None:
            return float(event["time_s"]) <= last_time_s + 1.0e-9
        return max_records is None

    actual_discovery_events = [
        event for event in (telemetry.get("discovery_events") or []) if _inside_horizon(event)
    ]
    actual_target_state_events = [
        event for event in (telemetry.get("target_state_events") or []) if _inside_horizon(event)
    ]
    geometric_candidate_targets = [
        row["target_index"]
        for row in per_target
        if int(row["pose_samples_within_range_and_vertical_fov"]) > 0
    ]
    closest = min(per_target, key=lambda row: float(row["minimum_approach"]["distance_3d_m"]))
    no_range_fov_opportunity = not geometric_candidate_targets
    checks = {
        "all_coordinates_finite": True,
        "actual_discovery_event_count_matches_records": all(
            not (record.get("discovered_target_indices_so_far") or []) for record in records
        )
        == (len(actual_discovery_events) == 0),
        "hidden_target_count_matches_manifest": len(targets) == int(hidden_manifest.get("target_count", len(targets))),
        "telemetry_has_expected_agent_count": all(len(record.get("root_pos_w") or []) == 8 for record in records),
        "telemetry_has_monotonic_updates": [
            int(record.get("policy_update_index", index)) for index, record in enumerate(records)
        ]
        == sorted(int(record.get("policy_update_index", index)) for index, record in enumerate(records)),
    }
    if not all(checks.values()):
        gate_status = "fail_runtime_opportunity_audit_input_contract"
    elif no_range_fov_opportunity and not actual_discovery_events:
        gate_status = "pass_confirm_no_detection_opportunity_within_recorded_horizon"
    elif geometric_candidate_targets and not actual_discovery_events:
        gate_status = "fail_suspected_detection_or_los_contract_mismatch"
    elif actual_discovery_events:
        gate_status = "pass_recorded_target_discovery_present"
    else:
        gate_status = "fail_unclassified_runtime_opportunity_state"

    payload = {
        "schema": "md_qd_swarm_t32_rivermark_city_runtime_opportunity_audit_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "telemetry": _binding(telemetry_path),
            "hidden_manifest": _binding(hidden_manifest_path),
        },
        "detection_contract": {
            "detection_range_m": detection_range_m,
            "vertical_fov_min_deg": vertical_fov_min_deg,
            "vertical_fov_max_deg": vertical_fov_max_deg,
            "line_of_sight_replayed": False,
            "line_of_sight_scope": (
                "LOS is immaterial when range_and_vertical_fov_candidate_target_count is zero; "
                "otherwise this audit cannot distinguish LOS rejection from evaluator regression."
            ),
        },
        "available_record_count": len(all_records),
        "record_count": len(records),
        "max_records_requested": max_records,
        "agent_count": len(records[0].get("root_pos_w") or []),
        "first_update": int(records[0].get("policy_update_index", 0)),
        "last_update": last_update,
        "first_time_s": float(records[0].get("time_s", 0.0)),
        "last_time_s": last_time_s,
        "trajectory_bounds_m": _bounds(all_poses),
        "target_bounds_m": _bounds(targets),
        "target_count": len(targets),
        "per_target": per_target,
        "closest_target_approach": closest,
        "range_and_vertical_fov_candidate_target_indices": geometric_candidate_targets,
        "range_and_vertical_fov_candidate_target_count": len(geometric_candidate_targets),
        "actual_discovery_event_count": len(actual_discovery_events),
        "actual_target_state_event_count": len(actual_target_state_events),
        "checks": checks,
        "gate_status": gate_status,
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": (
            "CPU post-hoc geometry audit only. It can establish absence of a range/FOV opportunity "
            "inside the recorded horizon, but is not RL, QD, return, or new rollout evidence."
        ),
    }
    _write_json(output_path, payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--telemetry", type=Path, required=True)
    parser.add_argument("--hidden-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--detection-range-m", type=float, default=8.0)
    parser.add_argument("--vertical-fov-min-deg", type=float, default=-35.0)
    parser.add_argument("--vertical-fov-max-deg", type=float, default=35.0)
    parser.add_argument("--max-records", type=int)
    args = parser.parse_args()
    payload = audit(
        telemetry_path=args.telemetry.resolve(),
        hidden_manifest_path=args.hidden_manifest.resolve(),
        output_path=args.output.resolve(),
        detection_range_m=float(args.detection_range_m),
        vertical_fov_min_deg=float(args.vertical_fov_min_deg),
        vertical_fov_max_deg=float(args.vertical_fov_max_deg),
        max_records=args.max_records,
    )
    print(json.dumps({
        "gate_status": payload["gate_status"],
        "closest_distance_3d_m": payload["closest_target_approach"]["minimum_approach"]["distance_3d_m"],
        "range_fov_candidate_target_count": payload["range_and_vertical_fov_candidate_target_count"],
        "output": str(args.output.resolve()),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
