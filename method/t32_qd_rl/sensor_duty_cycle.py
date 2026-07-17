"""Public, target-free sensor duty-cycle contract for camera-viewpoint routes.

The contract deliberately separates low-cost local safety sensing from the
expensive semantic render path.  A semantic render is scheduled only after a
route-bound public ViewPose has been reached with its bound heading; neither
hidden targets nor evaluator outcomes can request a render.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Iterable


SCHEMA = "md_qd_swarm_t32_public_sensor_duty_cycle_v1"


class SensorDutyCycleError(ValueError):
    """Raised for an incomplete or contradictory public sensor schedule."""


@dataclass(frozen=True)
class PublicViewPoseDwell:
    """A public, hash-bound request for semantic camera frames."""

    agent_id: int
    pose_key: str
    route_hash: str
    yaw_schedule_hash: str
    arrived: bool
    heading_bound: bool
    dwell_camera_frames: int

    def __post_init__(self) -> None:
        if int(self.agent_id) < 0:
            raise SensorDutyCycleError("agent id must be non-negative")
        if not str(self.pose_key).strip():
            raise SensorDutyCycleError("view pose key is required")
        if not str(self.route_hash).strip():
            raise SensorDutyCycleError("view pose route hash is required")
        if not str(self.yaw_schedule_hash).strip():
            raise SensorDutyCycleError("view pose yaw schedule hash is required")
        if int(self.dwell_camera_frames) <= 0:
            raise SensorDutyCycleError("view pose dwell camera frames must be positive")


@dataclass(frozen=True)
class SensorStepDecision:
    """Target-free per-simulation-step scheduling decision."""

    simulation_step_index: int
    update_local_lidar: bool
    render_semantic_camera: bool
    semantic_camera_agent_ids: tuple[int, ...]


def local_lidar_safety_ring(
    *,
    sensor_positions_w: Iterable[Iterable[float]],
    ray_hits_w: Iterable[Iterable[Iterable[float]]],
    clearance_m: float,
    max_distance_m: float,
) -> dict[str, object]:
    """Reduce one local LiDAR update to transient safety-only observations.

    It deliberately retains no ray cloud or map.  A hit inside the fixed
    public clearance ring requests a hover; a hit inside twice that ring asks
    the trajectory protector to slow.  The output is limited to nearest range,
    local danger direction and an action, so it cannot serve as target
    semantics or online mapping state.
    """

    clearance_m = float(clearance_m)
    max_distance_m = float(max_distance_m)
    if not math.isfinite(clearance_m) or clearance_m <= 0.0:
        raise SensorDutyCycleError("local LiDAR clearance must be positive and finite")
    if not math.isfinite(max_distance_m) or max_distance_m <= clearance_m:
        raise SensorDutyCycleError("local LiDAR max distance must exceed clearance")
    positions = [tuple(float(value) for value in row) for row in sensor_positions_w]
    hits_by_agent = [list(rows) for rows in ray_hits_w]
    if len(positions) != len(hits_by_agent) or any(len(row) != 3 for row in positions):
        raise SensorDutyCycleError("local LiDAR positions and ray batches must align")
    agents: list[dict[str, object]] = []
    for agent_id, (position, hits) in enumerate(zip(positions, hits_by_agent)):
        nearest_distance: float | None = None
        nearest_direction: tuple[float, float, float] | None = None
        for hit in hits:
            point = tuple(float(value) for value in hit)
            if len(point) != 3 or not all(math.isfinite(value) for value in point):
                continue
            delta = tuple(point[index] - position[index] for index in range(3))
            distance = math.sqrt(sum(value * value for value in delta))
            if distance <= 1.0e-6 or distance >= max_distance_m:
                continue
            if nearest_distance is None or distance < nearest_distance:
                nearest_distance = distance
                nearest_direction = tuple(value / distance for value in delta)
        if nearest_distance is None:
            action = "none"
        elif nearest_distance <= clearance_m:
            action = "hover"
        elif nearest_distance <= 2.0 * clearance_m:
            action = "slow"
        else:
            action = "none"
        agents.append(
            {
                "agent_id": int(agent_id),
                "nearest_obstacle_distance_m": (
                    None if nearest_distance is None else round(float(nearest_distance), 6)
                ),
                "danger_direction_w": (
                    None
                    if nearest_direction is None
                    else [round(float(value), 6) for value in nearest_direction]
                ),
                "protective_action": action,
            }
        )
    return {
        "local_lidar_only": True,
        "online_mapping": False,
        "point_cloud_retained": False,
        "agent_safety": agents,
        "hover_agent_ids": [
            int(row["agent_id"]) for row in agents if row["protective_action"] == "hover"
        ],
        "slow_agent_ids": [
            int(row["agent_id"]) for row in agents if row["protective_action"] == "slow"
        ],
    }


@dataclass
class PublicSensorDutyCycle:
    """Schedule local safety rays and exact viewpoint dwell camera frames.

    The class carries no map, point cloud, target coordinate, semantic pixel,
    or evaluator outcome.  It is intentionally small enough for a CPU smoke
    before any Isaac process is launched.
    """

    lidar_update_interval_sim_steps: int
    _camera_frames_by_pose: dict[tuple[int, str], int] = field(default_factory=dict)
    _last_pose_by_agent: dict[int, str] = field(default_factory=dict)
    _last_step_index: int = -1
    lidar_update_count: int = 0
    semantic_render_batch_count: int = 0
    semantic_observer_frame_count: int = 0

    def __post_init__(self) -> None:
        self.lidar_update_interval_sim_steps = int(self.lidar_update_interval_sim_steps)
        if self.lidar_update_interval_sim_steps <= 0:
            raise SensorDutyCycleError("lidar update interval must be positive")

    def decide(
        self,
        *,
        simulation_step_index: int,
        moving_agent_ids: Iterable[int],
        view_pose_dwells: Iterable[PublicViewPoseDwell],
    ) -> SensorStepDecision:
        """Return the only permitted sensor work for one physical step."""

        simulation_step_index = int(simulation_step_index)
        if simulation_step_index <= self._last_step_index:
            raise SensorDutyCycleError("simulation step indices must be strictly increasing")
        self._last_step_index = simulation_step_index
        moving = {int(agent_id) for agent_id in moving_agent_ids}
        if any(agent_id < 0 for agent_id in moving):
            raise SensorDutyCycleError("moving agent ids must be non-negative")
        update_lidar = bool(moving) and simulation_step_index % self.lidar_update_interval_sim_steps == 0
        if update_lidar:
            self.lidar_update_count += 1

        requested_agents: list[int] = []
        seen_agents: set[int] = set()
        for dwell in view_pose_dwells:
            if dwell.agent_id in seen_agents:
                raise SensorDutyCycleError("one agent cannot request two semantic view poses in one step")
            seen_agents.add(dwell.agent_id)
            prior_pose = self._last_pose_by_agent.get(int(dwell.agent_id))
            if prior_pose != dwell.pose_key:
                self._last_pose_by_agent[int(dwell.agent_id)] = dwell.pose_key
            if not dwell.arrived:
                continue
            if not dwell.heading_bound:
                raise SensorDutyCycleError("arrived view pose lacks a bound heading")
            key = (int(dwell.agent_id), str(dwell.pose_key))
            if self._camera_frames_by_pose.get(key, 0) < int(dwell.dwell_camera_frames):
                requested_agents.append(int(dwell.agent_id))
        return SensorStepDecision(
            simulation_step_index=simulation_step_index,
            update_local_lidar=update_lidar,
            render_semantic_camera=bool(requested_agents),
            semantic_camera_agent_ids=tuple(sorted(requested_agents)),
        )

    def record_semantic_render(
        self,
        *,
        decision: SensorStepDecision,
        view_pose_dwells: Iterable[PublicViewPoseDwell],
    ) -> None:
        """Record exactly one rendered frame for every requested observer."""

        by_agent = {int(value.agent_id): value for value in view_pose_dwells}
        if not decision.render_semantic_camera:
            if decision.semantic_camera_agent_ids:
                raise SensorDutyCycleError("non-render decision carries semantic observer ids")
            return
        if not decision.semantic_camera_agent_ids:
            raise SensorDutyCycleError("semantic render has no public observer")
        self.semantic_render_batch_count += 1
        for agent_id in decision.semantic_camera_agent_ids:
            dwell = by_agent.get(int(agent_id))
            if dwell is None or not dwell.arrived or not dwell.heading_bound:
                raise SensorDutyCycleError("semantic render observer no longer has a valid public view pose")
            key = (int(agent_id), str(dwell.pose_key))
            previous = self._camera_frames_by_pose.get(key, 0)
            if previous >= int(dwell.dwell_camera_frames):
                raise SensorDutyCycleError("semantic render exceeds bound dwell frame count")
            self._camera_frames_by_pose[key] = previous + 1
            self.semantic_observer_frame_count += 1

    def frames_for(self, *, agent_id: int, pose_key: str) -> int:
        return int(self._camera_frames_by_pose.get((int(agent_id), str(pose_key)), 0))

    def telemetry(self) -> dict[str, object]:
        """Return resource evidence without map state or evaluator payloads."""

        return {
            "schema": SCHEMA,
            "local_lidar_only": True,
            "online_mapping": False,
            "point_cloud_retained": False,
            "semantic_render_batch_count": int(self.semantic_render_batch_count),
            "semantic_observer_frame_count": int(self.semantic_observer_frame_count),
            "local_lidar_update_count": int(self.lidar_update_count),
            "camera_frames_by_public_view_pose": {
                f"{agent_id}:{pose_key}": int(count)
                for (agent_id, pose_key), count in sorted(self._camera_frames_by_pose.items())
            },
        }
