"""CPU smoke for the C3 camera-semantic viewpoint-route contract."""

from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl.camera_viewpoint_route import (  # noqa: E402
    SCHEMA,
    ViewPose,
    active_view_pose_for_route_suffix,
    build_view_poses,
    viewpoint_route_payload,
    validate_viewpoint_route_contract,
)
from method.t32_qd_rl.public_route_regret import build_public_route_contract  # noqa: E402


def main() -> int:
    xyz = [(0.0, 0.0, 9.0), (10.0, 0.0, 9.0), (10.0, 10.0, 11.0)]
    poses = build_view_poses(
        route_cells=[0, 1, 2],
        public_cell_xyz=xyz,
        start_xyz=(-10.0, 0.0, 9.0),
    )
    payload = {
        "proposal_route_cells": [0, 1, 2],
        **viewpoint_route_payload(poses),
    }
    valid = validate_viewpoint_route_contract(payload, expected_route_cells=[0, 1, 2])
    assert valid["valid"], valid
    assert payload["proposal_route_headings_deg"] == [0.0, 0.0, 90.0]
    assert payload["proposal_viewpoint_dwell_camera_frames"] == 3
    assert payload["proposal_yaw_schedule_hash"]
    active = active_view_pose_for_route_suffix(payload, active_route_cells=[1, 2])
    assert active["valid"], active
    assert active["route_index"] == 1
    assert active["yaw_deg"] == 0.0
    assert not active_view_pose_for_route_suffix(payload, active_route_cells=[2, 1])["valid"]

    reordered = dict(payload)
    reordered["proposal_view_poses"] = list(reversed(payload["proposal_view_poses"]))
    assert not validate_viewpoint_route_contract(reordered)["valid"]
    bad_hash = dict(payload)
    bad_hash["proposal_route_heading_hash"] = "0" * 16
    assert not validate_viewpoint_route_contract(bad_hash)["valid"]
    bad_yaw_schedule = dict(payload)
    bad_yaw_schedule["proposal_yaw_schedule_hash"] = "0" * 16
    assert not validate_viewpoint_route_contract(bad_yaw_schedule)["valid"]
    bad_transition = json.loads(json.dumps(payload))
    bad_transition["proposal_view_poses"][0]["transition_heading_deg"] += 15.0
    # Recompute only the serialised hashes is intentionally not enough: route
    # semantics require the declared transition and following yaw to agree.
    bad_poses = [ViewPose(**row) for row in bad_transition["proposal_view_poses"]]
    bad_transition.update(viewpoint_route_payload(bad_poses))
    assert not validate_viewpoint_route_contract(bad_transition)["valid"]
    assert "target" not in json.dumps(payload, sort_keys=True).lower()

    graph = {0: [(1, 10.0, 10.0)], 1: [(0, 10.0, 10.0), (2, 10.0, 10.0)], 2: [(1, 10.0, 10.0)]}
    contract = build_public_route_contract(
        agent_id=0,
        candidate_route_cells=[0, 1, 2],
        candidate_route_report={"route_found": True, "route_length_m": 20.0, "route_cost_m": 20.0},
        current_route_chains=[[0, 1, 2]],
        starts=[[-10.0, 0.0, 9.0]],
        public_cell_xyz=xyz,
        public_route_graph=graph,
        observed_cell_positions=set(),
        sensor_radius_m=8.0,
        max_distance_per_policy_update_m=4.0,
        decision_update_index=24,
    )
    route_gate = validate_viewpoint_route_contract(contract, expected_route_cells=[0, 1, 2])
    assert route_gate["valid"], route_gate
    assert contract["camera_viewpoint_route_schema"] == SCHEMA
    assert contract["public_only"] is True
    assert contract["evaluator_hidden_state_used"] is False
    print(json.dumps({"result": "pass", "viewpoint_route": route_gate}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
