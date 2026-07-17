"""CPU smoke for the public local-safety and viewpoint-camera duty cycle."""

from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl.sensor_duty_cycle import (  # noqa: E402
    local_lidar_safety_ring,
    PublicSensorDutyCycle,
    PublicViewPoseDwell,
    SensorDutyCycleError,
)


def _dwell(*, arrived: bool, heading_bound: bool = True) -> PublicViewPoseDwell:
    return PublicViewPoseDwell(
        agent_id=2,
        pose_key="public-route:4",
        route_hash="route-hash",
        yaw_schedule_hash="yaw-hash",
        arrived=arrived,
        heading_bound=heading_bound,
        dwell_camera_frames=3,
    )


def main() -> int:
    cycle = PublicSensorDutyCycle(lidar_update_interval_sim_steps=2)
    transit = cycle.decide(simulation_step_index=0, moving_agent_ids=[0, 1], view_pose_dwells=[_dwell(arrived=False)])
    cycle.record_semantic_render(decision=transit, view_pose_dwells=[_dwell(arrived=False)])
    dwell_decisions = []
    for step in range(1, 5):
        decision = cycle.decide(simulation_step_index=step, moving_agent_ids=[], view_pose_dwells=[_dwell(arrived=True)])
        dwell_decisions.append(decision)
        cycle.record_semantic_render(decision=decision, view_pose_dwells=[_dwell(arrived=True)])
    missing_binding_rejected = False
    try:
        PublicViewPoseDwell(
            agent_id=0,
            pose_key="pose",
            route_hash="",
            yaw_schedule_hash="yaw",
            arrived=True,
            heading_bound=True,
            dwell_camera_frames=3,
        )
    except SensorDutyCycleError:
        missing_binding_rejected = True
    heading_rejected = False
    try:
        cycle.decide(simulation_step_index=5, moving_agent_ids=[], view_pose_dwells=[_dwell(arrived=True, heading_bound=False)])
    except SensorDutyCycleError:
        heading_rejected = True
    telemetry = cycle.telemetry()
    local_safety = local_lidar_safety_ring(
        sensor_positions_w=[(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)],
        ray_hits_w=[
            [(0.8, 0.0, 0.0), (float("nan"), 0.0, 0.0)],
            [(2.4, 0.0, 0.0), (35.0, 0.0, 0.0)],
        ],
        clearance_m=1.0,
        max_distance_m=35.0,
    )
    checks = {
        "transit_has_zero_semantic_render": not transit.render_semantic_camera,
        "moving_transit_keeps_local_lidar": transit.update_local_lidar,
        "arrived_view_pose_requests_exactly_three_frames": [item.render_semantic_camera for item in dwell_decisions] == [True, True, True, False],
        "bound_dwell_records_exactly_three_frames": cycle.frames_for(agent_id=2, pose_key="public-route:4") == 3,
        "missing_route_binding_rejected": missing_binding_rejected,
        "arrived_unbound_heading_rejected": heading_rejected,
        "no_online_map_or_point_cloud_state": telemetry["online_mapping"] is False and telemetry["point_cloud_retained"] is False,
        "local_lidar_emits_only_nearest_range_direction_and_protective_action": (
            local_safety["hover_agent_ids"] == [0]
            and local_safety["slow_agent_ids"] == []
            and local_safety["online_mapping"] is False
            and local_safety["point_cloud_retained"] is False
            and len(local_safety["agent_safety"]) == 2
        ),
        "resource_counters_match_schedule": telemetry["semantic_render_batch_count"] == 3 and telemetry["semantic_observer_frame_count"] == 3 and telemetry["local_lidar_update_count"] == 1,
    }
    payload = {"schema": "md_qd_swarm_t32_public_sensor_duty_cycle_cpu_smoke_v1", "checks": checks, "telemetry": telemetry, "result": "pass" if all(checks.values()) else "fail"}
    print(json.dumps(payload, sort_keys=True))
    return 0 if payload["result"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
