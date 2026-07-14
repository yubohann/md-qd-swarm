"""Split the E8 city scene manifest into policy-public and evaluator-hidden files.

The scene builder manifest is useful for constructing/auditing the USD, but it
contains hidden target coordinates and reference route helpers.  Formal training
must not consume that file directly.  This script writes:

* a public mission manifest with starts, bounds, sensor contract, and
  target_count only;
* an evaluator-only manifest with hidden target coordinates and target metadata.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
CITY_DIR = ROOT / "isaaclab_high_fidelity_scenes" / "hi_fi_search_rescue_rivermark_city"
DEFAULT_SOURCE_MANIFEST = CITY_DIR / "hi_fi_search_rescue_rivermark_city_manifest.json"
DEFAULT_PUBLIC_MANIFEST = CITY_DIR / "hi_fi_search_rescue_rivermark_city_public_mission_manifest.json"
DEFAULT_HIDDEN_MANIFEST = CITY_DIR / "hi_fi_search_rescue_rivermark_city_evaluator_hidden_targets.json"
DEFAULT_REPORT_DIR = ROOT / "paper_notes" / "s4_s5_e8_city_manifest_split_20260628"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _canonical_bytes(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _sha256_payload(payload: Any) -> str:
    return hashlib.sha256(_canonical_bytes(payload)).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _point3_list(values: Any, *, name: str) -> list[list[float]]:
    if not isinstance(values, list):
        raise ValueError(f"{name} must be a list")
    points: list[list[float]] = []
    for index, item in enumerate(values):
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            raise ValueError(f"{name}[{index}] is not xyz: {item!r}")
        points.append([float(item[0]), float(item[1]), float(item[2])])
    return points


def _float_list(values: Any, *, name: str) -> list[float]:
    if not isinstance(values, list):
        raise ValueError(f"{name} must be a list")
    return [float(value) for value in values]


def _sensor_config() -> dict[str, Any]:
    config = {
        "raycaster_lidar": {
            "enabled": True,
            "channels": 16,
            "horizontal_resolution_deg": 10.0,
            "horizontal_fov_deg": 360.0,
            "vertical_fov_min_deg": -20.0,
            "vertical_fov_max_deg": 20.0,
            "max_distance_m": 35.0,
            "target_mesh_prim": "/World/StaticScene",
        },
        "imu": {"enabled": True, "mount": "/World/Env_.*/Robot/body"},
        "contact_sensor": {"enabled": True, "prim": "/World/Env_.*/Robot/.*"},
        "rgbd_tiled_camera": {
            "enabled_for_e8_smoke": False,
            "optional_evidence_only": True,
            "width": 160,
            "height": 120,
            "max_distance_m": 45.0,
        },
    }
    config["sensor_config_hash_sha256"] = _sha256_payload(config)
    return config


def split_manifests(
    *,
    source_manifest_path: Path,
    public_manifest_path: Path,
    hidden_manifest_path: Path,
    report_dir: Path,
) -> dict[str, Any]:
    source = _read_json(source_manifest_path)
    mission = source.get("mission_semantics")
    if not isinstance(mission, dict):
        raise ValueError("source manifest has no mission_semantics object")

    starts = _point3_list(mission.get("drone_starts"), name="mission_semantics.drone_starts")
    targets = _point3_list(mission.get("targets"), name="mission_semantics.targets")
    ground_zs = _float_list(mission.get("target_ground_zs"), name="mission_semantics.target_ground_zs")
    offsets = _float_list(
        mission.get("target_offsets_above_ground_m"),
        name="mission_semantics.target_offsets_above_ground_m",
    )
    if len(starts) != 8:
        raise ValueError(f"E8 city formal task requires 8 starts, found {len(starts)}")
    if len(targets) != 4:
        raise ValueError(f"E8 city formal task requires 4 targets, found {len(targets)}")
    if len(ground_zs) != len(targets) or len(offsets) != len(targets):
        raise ValueError("target ground/offset metadata must match target count")

    source_hash = _sha256_file(source_manifest_path)
    sensor_config = _sensor_config()
    public_payload: dict[str, Any] = {
        "schema": "md_qd_swarm_s4_s5_e8_city_public_mission_manifest_v1",
        "change_id": "s4_s5_e8_city_online_mapping_descriptor_conditioned_qd_rl_20260628",
        "scene_key": source.get("scene_key"),
        "title": source.get("title"),
        "description": source.get("description"),
        "usd_path": source.get("usd_path"),
        "source_scene_manifest_hash_sha256": source_hash,
        "manifest_role": "policy_planner_training_public_input",
        "policy_may_load_this_file": True,
        "policy_must_not_load_source_scene_manifest": True,
        "evaluator_hidden_manifest_required": True,
        "agent_count": len(starts),
        "target_count": len(targets),
        "target_coordinates_available_to_policy": False,
        "drone_starts": starts,
        "formal_scoring_volume_m": mission.get("formal_scoring_volume_m"),
        "region": mission.get("region"),
        "city_usd": mission.get("city_usd"),
        "task_type": mission.get("task_type"),
        "task_obstacle_prims": [
            str(path)
            for path in mission.get("task_obstacle_prims", [])
            if "warning_light" not in str(path).lower()
        ],
        "task_obstacle_role": mission.get("task_obstacle_role"),
        "debug_markers_visible_to_policy_sensors": bool(mission.get("debug_markers_visible_to_policy_sensors")) is True,
        "formal_training_hidden_debug_prim_count": len(mission.get("formal_training_hidden_debug_prims") or []),
        "sensor_config": sensor_config,
        "allowed_policy_inputs": [
            "local RayCaster/LiDAR ranges",
            "IMU/odometry estimator state",
            "ContactSensor hard-fail status",
            "online local 3D occupancy crop",
            "neighbor relative state/message features",
            "desc_prime/gene token",
            "remaining episode fraction",
        ],
        "forbidden_policy_inputs": [
            "hidden target coordinates",
            "reference route or waypoint list",
            "full USD-derived occupancy map",
            "raw simulator root state as privileged global truth",
            "evaluator_hidden_target_manifest",
        ],
        "claim_boundary": (
            "This public manifest is the only mission manifest allowed for actor, planner, "
            "frontier selector, warmstart label builder, and RL training code."
        ),
    }
    public_payload["mission_manifest_hash_sha256"] = _sha256_payload(public_payload)

    hidden_payload: dict[str, Any] = {
        "schema": "md_qd_swarm_s4_s5_e8_city_evaluator_hidden_targets_v1",
        "change_id": "s4_s5_e8_city_online_mapping_descriptor_conditioned_qd_rl_20260628",
        "scene_key": source.get("scene_key"),
        "source_scene_manifest_path": str(source_manifest_path),
        "source_scene_manifest_hash_sha256": source_hash,
        "public_manifest_path": str(public_manifest_path),
        "public_manifest_hash_sha256": public_payload["mission_manifest_hash_sha256"],
        "manifest_role": "evaluator_only_hidden_target_truth",
        "policy_may_load_this_file": False,
        "planner_may_load_this_file": False,
        "warmstart_label_builder_may_load_this_file": False,
        "evaluator_may_load_this_file": True,
        "target_count": len(targets),
        "targets": targets,
        "target_ground_zs": ground_zs,
        "target_offsets_above_ground_m": offsets,
        "target_radius_m": 1.25,
        "target_confirm_policy": "brief_event_gated_hover_until_confirmation_then_release",
        "target_confirm_fixed_wall_time_s": None,
        "target_classes": [
            "low_street_level",
            "mid_block_balcony",
            "upper_facade",
            "rooftop_or_skybridge",
        ],
        "detection_contract": {
            "target_unknown_until_sensor_detection": True,
            "detection_range_m": 8.0,
            "requires_line_of_sight_proxy": True,
            "target_coordinates_enter_actor_observation_after_detection": False,
            "after_detection_actor_gets_local_bearing_range_altitude_bucket_only": True,
        },
        "claim_boundary": (
            "This file is restricted to scoring, discovery-event generation, and leakage audits. "
            "A formal training row fails if actor/planner observations contain any hidden target xyz."
        ),
    }
    hidden_payload["hidden_manifest_hash_sha256"] = _sha256_payload(hidden_payload)

    _write_json(public_manifest_path, public_payload)
    _write_json(hidden_manifest_path, hidden_payload)

    report = {
        "schema": "md_qd_swarm_s4_s5_e8_city_manifest_split_report_v1",
        "change_id": "s4_s5_e8_city_manifest_split_20260628",
        "source_scene_manifest": str(source_manifest_path),
        "source_scene_manifest_hash_sha256": source_hash,
        "public_manifest": str(public_manifest_path),
        "public_manifest_hash_sha256": public_payload["mission_manifest_hash_sha256"],
        "hidden_manifest": str(hidden_manifest_path),
        "hidden_manifest_hash_sha256": hidden_payload["hidden_manifest_hash_sha256"],
        "agent_count": len(starts),
        "target_count": len(targets),
        "target_z_values_m": [float(target[2]) for target in targets],
        "target_offsets_above_ground_m": offsets,
        "policy_may_load_public_manifest": True,
        "policy_may_load_hidden_manifest": False,
        "policy_may_load_source_scene_manifest": False,
    }
    _write_json(report_dir / "manifest_split_report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", default=str(DEFAULT_SOURCE_MANIFEST))
    parser.add_argument("--public-manifest", default=str(DEFAULT_PUBLIC_MANIFEST))
    parser.add_argument("--hidden-manifest", default=str(DEFAULT_HIDDEN_MANIFEST))
    parser.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    args = parser.parse_args()

    report = split_manifests(
        source_manifest_path=Path(args.source_manifest).resolve(),
        public_manifest_path=Path(args.public_manifest).resolve(),
        hidden_manifest_path=Path(args.hidden_manifest).resolve(),
        report_dir=Path(args.report_dir).resolve(),
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
