"""MissionSpec to IsaacLab scene payload builder.

The payload is intentionally plain JSON so it can be inspected, versioned, and
fed into a future IsaacLab app launcher without changing the MD-QD-Swarm outer
loop. It is also useful for CI checks on machines where the simulator cannot be
opened.
"""

from __future__ import annotations

import hashlib
from random import Random

from envs.mission_spec import MissionSpec


def _seed(mission: MissionSpec) -> int:
    digest = hashlib.sha1(mission.mission_id.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def _sample_xy(rng: Random, mission: MissionSpec, *, low_x: float, high_x: float) -> list[float]:
    return [
        rng.uniform(low_x * mission.map_size[0], high_x * mission.map_size[0]),
        rng.uniform(0.12 * mission.map_size[1], 0.88 * mission.map_size[1]),
    ]


def initial_uav_poses(mission: MissionSpec) -> list[dict[str, object]]:
    spacing = min(2.2, max(1.0, mission.map_size[1] / max(8.0, mission.agent_count)))
    center_y = 0.5 * mission.map_size[1]
    start_x = 0.08 * mission.map_size[0]
    poses = []
    for idx in range(mission.agent_count):
        offset = (idx - (mission.agent_count - 1) / 2.0) * spacing
        poses.append(
            {
                "name": f"uav_{idx:02d}",
                "position_m": [round(start_x, 3), round(center_y + offset, 3), 1.6 + 0.08 * (idx % 3)],
                "yaw_rad": 0.0,
            }
        )
    return poses


def obstacle_payloads(mission: MissionSpec) -> list[dict[str, object]]:
    rng = Random(_seed(mission) + 17)
    count = max(1, int(round(2 + mission.obstacle_density * 12)))
    obstacles = []
    for idx in range(count):
        x, y = _sample_xy(rng, mission, low_x=0.22, high_x=0.84)
        radius = max(0.55, min(mission.map_size[0], mission.map_size[1]) * rng.uniform(0.025, 0.055))
        height = rng.uniform(2.2, max(3.0, mission.map_size[2] * 0.82))
        obstacles.append(
            {
                "name": f"obs_{idx:02d}",
                "shape": "cylinder",
                "position_m": [round(x, 3), round(y, 3), round(height / 2.0, 3)],
                "radius_m": round(radius, 3),
                "height_m": round(height, 3),
            }
        )
    return obstacles


def target_payloads(mission: MissionSpec) -> list[dict[str, object]]:
    rng = Random(_seed(mission) + 31)
    if mission.task_type == "formation_passage":
        gate_count = int(mission.raw.get("formation_spec", {}).get("gate_count", 4))
        return [
            {
                "name": f"gate_{idx:02d}",
                "type": "formation_gate",
                "center_m": [
                    round((0.28 + 0.58 * idx / max(1, gate_count - 1)) * mission.map_size[0], 3),
                    round(0.5 * mission.map_size[1], 3),
                    round(2.2 + 0.18 * (idx % 2), 3),
                ],
                "width_m": round(max(3.5, mission.map_size[1] * 0.38), 3),
            }
            for idx in range(gate_count)
        ]
    count = max(2, int(round(3 + mission.target_density * 10)))
    targets = []
    for idx in range(count):
        x, y = _sample_xy(rng, mission, low_x=0.30, high_x=0.92)
        targets.append(
            {
                "name": f"victim_{idx:02d}",
                "type": "sar_target",
                "position_m": [round(x, 3), round(y, 3), 0.05],
                "priority": 1 + idx % 3,
            }
        )
    return targets


def no_fly_payloads(mission: MissionSpec) -> list[dict[str, object]]:
    rng = Random(_seed(mission) + 47)
    count = max(1, int(round(mission.obstacle_density * 4)))
    zones = []
    for idx in range(count):
        x, y = _sample_xy(rng, mission, low_x=0.30, high_x=0.76)
        zones.append(
            {
                "name": f"nofly_{idx:02d}",
                "shape": "cylinder",
                "center_m": [round(x, 3), round(y, 3), round(mission.map_size[2] / 2.0, 3)],
                "radius_m": round(max(1.4, min(mission.map_size[:2]) * 0.055), 3),
                "height_m": round(mission.map_size[2], 3),
            }
        )
    return zones


def build_scene_payload(mission: MissionSpec) -> dict[str, object]:
    """Return an intermediate scene payload for IsaacLab integration."""

    return {
        "schema": "md_qd_swarm_isaaclab_scene_payload_v1",
        "mission": mission.to_dict(),
        "action_semantics": "[vx, vy, dz, yaw_rate]",
        "control_rate_hz": 10,
        "world": {
            "units": "meters",
            "size_m": list(mission.map_size),
            "gravity": [0.0, 0.0, -9.81],
            "ground": True,
        },
        "assets": {
            "uav_model": "generic_quadrotor_high_level_velocity",
            "low_level_tracker": "IsaacLab velocity/yaw-rate tracker",
        },
        "uavs": initial_uav_poses(mission),
        "obstacles": obstacle_payloads(mission),
        "targets": target_payloads(mission),
        "no_fly_zones": no_fly_payloads(mission),
        "sensing": mission.raw.get("sensing_spec", {"type": "range", "range_m": 12.0}),
        "communication": mission.raw.get("communication_spec", {"top_k": mission.communication_top_k}),
        "metrics": [
            "task_success",
            "victim_found_rate",
            "first_detection_time",
            "coverage_rate",
            "formation_error",
            "communication_load",
            "collision_or_constraint_violation",
            "path_smoothness",
        ],
        "status": "offline_scene_payload_ready_for_isaaclab_spawn",
    }
