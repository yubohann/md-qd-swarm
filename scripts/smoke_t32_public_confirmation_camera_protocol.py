"""CPU smoke for fresh public camera confirmation poses.

No Isaac process, marker, target manifest, or city scene is opened here.  The
test proves only the scheduler and public-measurement contract which must hold
before a live short-horizon experiment is permitted.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl.camera_semantic_discovery import (  # noqa: E402
    CameraPose,
    CameraSemanticError,
    ConsecutiveObservationLedger,
    SCHEMA as CAMERA_SCHEMA,
    public_confirmation_view_pose,
)
from method.t32_qd_rl.sensor_duty_cycle import (  # noqa: E402
    PublicSensorDutyCycle,
    PublicViewPoseDwell,
    SensorDutyCycleError,
)


def _measurement() -> dict[str, object]:
    return {
        "schema": CAMERA_SCHEMA,
        "measurement_type": "quantized_camera_bearing_elevation_range",
        "range_m": 6.0,
        "bearing_deg": 0.0,
        "elevation_deg": 0.0,
        "hidden_geometry_present": False,
    }


def _dwell(*, arrived: bool, heading_bound: bool = True) -> PublicViewPoseDwell:
    return PublicViewPoseDwell(
        agent_id=1,
        pose_key="confirm:public-pose-hash",
        route_hash="public-confirmation-route-hash",
        yaw_schedule_hash="public-confirmation-yaw-hash",
        arrived=arrived,
        heading_bound=heading_bound,
        dwell_camera_frames=3,
    )


def main() -> int:
    camera = CameraPose.from_values(xyz_w=(0.0, 0.0, 4.0), quat_w_world=(1.0, 0.0, 0.0, 0.0))
    view_pose = public_confirmation_view_pose(
        target_index=7,
        agent_id=1,
        discovery_camera=camera,
        public_measurement=_measurement(),
        confirmer_xyz_w=(0.0, 2.0, 4.8),
        hover_above_estimate_m=0.8,
        dwell_camera_frames=3,
    )
    audit_payload = view_pose.audit_payload()
    assert audit_payload["target_coordinates_emitted"] is False
    assert "approach_xyz_w" not in audit_payload
    assert "hidden" not in json.dumps(audit_payload, sort_keys=True).lower()

    malformed_rejected = False
    try:
        public_confirmation_view_pose(
            target_index=7,
            agent_id=1,
            discovery_camera=camera,
            public_measurement={"not": "a public camera measurement"},
            confirmer_xyz_w=(0.0, 2.0, 4.8),
            hover_above_estimate_m=0.8,
            dwell_camera_frames=3,
        )
    except CameraSemanticError:
        malformed_rejected = True
    assert malformed_rejected

    # No discovery / no confirmation request means zero camera renders.
    no_discovery = PublicSensorDutyCycle(lidar_update_interval_sim_steps=4)
    no_discovery_step = no_discovery.decide(
        simulation_step_index=0, moving_agent_ids=(1,), view_pose_dwells=()
    )
    assert not no_discovery_step.render_semantic_camera

    # A confirmer in transit must not render the target camera.
    transit = PublicSensorDutyCycle(lidar_update_interval_sim_steps=4)
    transit_step = transit.decide(
        simulation_step_index=0, moving_agent_ids=(1,), view_pose_dwells=(_dwell(arrived=False),)
    )
    assert not transit_step.render_semantic_camera

    # Missing route/yaw bindings reject rather than silently scheduling a frame.
    missing_route_rejected = False
    try:
        PublicViewPoseDwell(
            agent_id=1,
            pose_key="confirm:missing-route",
            route_hash="",
            yaw_schedule_hash="valid-yaw-hash",
            arrived=True,
            heading_bound=True,
            dwell_camera_frames=3,
        )
    except SensorDutyCycleError:
        missing_route_rejected = True
    assert missing_route_rejected
    missing_heading = PublicSensorDutyCycle(lidar_update_interval_sim_steps=4)
    missing_heading_rejected = False
    try:
        missing_heading.decide(
            simulation_step_index=0,
            moving_agent_ids=(1,),
            view_pose_dwells=(_dwell(arrived=True, heading_bound=False),),
        )
    except SensorDutyCycleError:
        missing_heading_rejected = True
    assert missing_heading_rejected

    # Arrival gets exactly three fresh frames, no fourth frame.  A separate
    # ledger verifies same-agent semantic continuity before confirmation.
    duty = PublicSensorDutyCycle(lidar_update_interval_sim_steps=2)
    ledger = ConsecutiveObservationLedger(required_frames=3)
    continuity = []
    for step_index in range(3):
        decision = duty.decide(
            simulation_step_index=step_index,
            moving_agent_ids=(1,),
            view_pose_dwells=(_dwell(arrived=True),),
        )
        assert decision.render_semantic_camera
        assert decision.semantic_camera_agent_ids == (1,)
        duty.record_semantic_render(decision=decision, view_pose_dwells=(_dwell(arrived=True),))
        continuity.append(
            ledger.observe(
                agent_id=1,
                target_index=7,
                policy_update_index=11,
                camera_frame_index=step_index,
                frame_visible=True,
            )
        )
    assert not continuity[0]["newly_discovered"]
    assert not continuity[1]["newly_discovered"]
    assert continuity[2]["newly_discovered"]
    fourth = duty.decide(
        simulation_step_index=3,
        moving_agent_ids=(1,),
        view_pose_dwells=(_dwell(arrived=True),),
    )
    assert not fourth.render_semantic_camera
    telemetry = duty.telemetry()
    assert telemetry["semantic_observer_frame_count"] == 3
    assert telemetry["online_mapping"] is False
    assert telemetry["point_cloud_retained"] is False

    result = {
        "schema": "md_qd_swarm_t32_public_confirmation_camera_protocol_smoke_v1",
        "pass": True,
        "no_discovery_camera_renders": 0,
        "transit_camera_renders": 0,
        "fresh_confirmation_camera_frames": 3,
        "fourth_frame_rendered": False,
        "malformed_measurement_rejected": malformed_rejected,
        "missing_route_rejected": missing_route_rejected,
        "missing_heading_rejected": missing_heading_rejected,
        "public_payload_has_hidden_coordinates": False,
        "confirmation_requires_same_agent_three_frames": True,
    }
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
