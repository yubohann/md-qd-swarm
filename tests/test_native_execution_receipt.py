from __future__ import annotations

import copy
from dataclasses import replace

import pytest

from md_qd_swarm.native_execution_receipt import (
    assess_native_action_receipt,
    descriptor_cell,
    extract_applied_waypoint_positions,
    realized_communication_evidence,
    realized_path_coverage_evidence,
)
from md_qd_swarm.runtime.receipts import ActionToken


def _token() -> ActionToken:
    return ActionToken(
        "action",
        "a" * 64,
        "b" * 64,
        "c" * 64,
        "d" * 64,
        10.0,
        (0.2, 0.3, 0.4),
        (("p0", "r0"), ("p1", "r1")),
        ((0.0, 0.0), (180.0, 180.0)),
        ("region-0", "region-1"),
        (("r0",), ("r1",)),
    )


def _arrivals():
    return [
        [
            {"pose_id": "p0", "applied_position_w_m": [1.0, 0.0, 1.0]},
            {"pose_id": "r0", "applied_position_w_m": [0.0, 0.0, 1.0]},
        ],
        [
            {"pose_id": "p1", "applied_position_w_m": [1.0, 1.0, 1.0]},
            {"pose_id": "r1", "applied_position_w_m": [0.0, 1.0, 1.0]},
        ],
    ]


def test_applied_waypoints_must_exactly_reproduce_token_routes() -> None:
    assert extract_applied_waypoint_positions(_token(), _arrivals())[0][-1] == (
        0.0,
        0.0,
        1.0,
    )
    changed = copy.deepcopy(_arrivals())
    changed[0][0]["pose_id"] = "foreign"
    with pytest.raises(ValueError, match="do not reproduce"):
        extract_applied_waypoint_positions(_token(), changed)


def test_realized_coverage_reports_union_and_cross_agent_duplication() -> None:
    evidence = realized_path_coverage_evidence(
        (
            ((0.1, 0.1, 0.1), (1.1, 0.1, 1.1)),
            ((0.1, 0.1, 0.1), (2.1, 0.1, 1.1)),
        ),
        bounds_min_w_m=(0.0, 0.0, 0.0),
        bounds_max_w_m=(3.0, 2.0, 2.0),
        voxel_size_m=1.0,
        reference_free_cells=((0, 0, 0), (1, 0, 1), (2, 0, 1)),
    )

    assert evidence["spatial_coverage_fraction"] == 1.0
    assert evidence["vertical_coverage_fraction"] == 1.0
    assert evidence["duplicate_coverage_fraction"] == pytest.approx(0.25)
    assert len(evidence["coverage_evidence_sha256"]) == 64


def test_realized_communication_uses_measured_positions_and_seeded_loss() -> None:
    evidence = realized_communication_evidence(
        _token(),
        waypoint_arrivals=_arrivals(),
        final_agent_positions_w_m=((0.0, 0.0, 1.0), (0.0, 1.0, 1.0)),
        communication_window_agent_positions_w_m=(
            ((0.0, 0.0, 1.0), (0.0, 0.0, 1.0)),
            ((0.0, 1.0, 1.0), (0.0, 1.0, 1.0)),
        ),
        communication_window_start_step=11,
        communication_window_duration_s=0.3,
        bandwidth_kbps=512.0,
        latency_ms=250.0,
        packet_loss_rate=0.0,
        communication_range_m=2.0,
        communication_seed=7,
    )

    assert evidence["commanded_events"] == evidence["successful_events"] == 2
    assert evidence["attempted_deliveries"] == evidence["successful_deliveries"] == 2
    assert evidence["realized_packet_loss_rate"] == 0.0
    assert evidence["connectivity_edges"] == [("agent-0", "agent-1")]
    assert evidence["communication_window_start_step"] == 11
    assert evidence["communication_window_end_step"] == 12
    assert len(evidence["communication_evidence_sha256"]) == 64


def test_communication_allows_post_arrival_drift_when_window_is_physically_valid() -> None:
    evidence = realized_communication_evidence(
        _token(),
        waypoint_arrivals=_arrivals(),
        final_agent_positions_w_m=((0.6, 0.0, 1.0), (0.6, 1.0, 1.0)),
        communication_window_agent_positions_w_m=(
            ((0.51, 0.0, 1.0), (0.6, 0.0, 1.0)),
            ((0.51, 1.0, 1.0), (0.6, 1.0, 1.0)),
        ),
        communication_window_start_step=11,
        communication_window_duration_s=0.3,
        bandwidth_kbps=512.0,
        latency_ms=250.0,
        packet_loss_rate=0.0,
        communication_range_m=2.0,
        communication_seed=7,
    )

    assert evidence["successful_events"] == 2
    assert evidence["trace"][0]["recipients"][0]["maximum_transfer_distance_m"] == 1.0
    assert evidence["maximum_rendezvous_to_window_start_drift_m"] == 0.51


def test_communication_event_must_name_the_planned_route_endpoint() -> None:
    token = replace(
        _token(),
        agent_communication_pose_ids=(("p0",), ("p1",)),
    )
    with pytest.raises(ValueError, match="not the final rendezvous pose"):
        realized_communication_evidence(
            token,
            waypoint_arrivals=_arrivals(),
            final_agent_positions_w_m=((1.0, 0.0, 1.0), (1.0, 1.0, 1.0)),
            communication_window_agent_positions_w_m=(
                ((1.0, 0.0, 1.0),),
                ((1.0, 1.0, 1.0),),
            ),
            communication_window_start_step=11,
            communication_window_duration_s=0.3,
            bandwidth_kbps=512.0,
            latency_ms=250.0,
            packet_loss_rate=0.0,
            communication_range_m=2.0,
            communication_seed=7,
        )


def test_communication_can_audit_total_loss_and_out_of_range() -> None:
    evidence = realized_communication_evidence(
        _token(),
        waypoint_arrivals=_arrivals(),
        final_agent_positions_w_m=((0.0, 0.0, 1.0), (0.0, 1.0, 1.0)),
        communication_window_agent_positions_w_m=(
            ((0.0, 0.0, 1.0),),
            ((0.0, 1.0, 1.0),),
        ),
        communication_window_start_step=11,
        communication_window_duration_s=2.0,
        bandwidth_kbps=64.0,
        latency_ms=1000.0,
        packet_loss_rate=1.0,
        communication_range_m=2.0,
        communication_seed=7,
    )
    assert evidence["successful_events"] == 0
    assert evidence["realized_packet_loss_rate"] == 1.0
    assert evidence["connectivity_edges"] == []


def test_communication_rejects_a_mid_window_range_break_even_if_final_is_close() -> None:
    evidence = realized_communication_evidence(
        _token(),
        waypoint_arrivals=_arrivals(),
        final_agent_positions_w_m=((0.0, 0.0, 1.0), (0.0, 1.0, 1.0)),
        communication_window_agent_positions_w_m=(
            ((0.0, 0.0, 1.0), (0.0, 0.0, 1.0)),
            ((0.0, 1.0, 1.0), (0.0, 3.0, 1.0)),
        ),
        communication_window_start_step=11,
        communication_window_duration_s=0.3,
        bandwidth_kbps=512.0,
        latency_ms=250.0,
        packet_loss_rate=0.0,
        communication_range_m=2.0,
        communication_seed=7,
    )

    assert evidence["attempted_deliveries"] == 0
    assert evidence["successful_deliveries"] == 0
    assert evidence["trace"][0]["recipients"][0]["reason"] == (
        "out_of_range_during_transfer"
    )


def test_redundant_broadcasts_require_a_longer_measured_transfer_window() -> None:
    token = replace(
        _token(),
        agent_communication_pose_ids=(("r0", "r0"), ("r1", "r1")),
    )
    arguments = {
        "waypoint_arrivals": _arrivals(),
        "final_agent_positions_w_m": ((0.0, 0.0, 1.0), (0.0, 1.0, 1.0)),
        "communication_window_agent_positions_w_m": (
            ((0.0, 0.0, 1.0), (0.0, 0.0, 1.0)),
            ((0.0, 1.0, 1.0), (0.0, 1.0, 1.0)),
        ),
        "communication_window_start_step": 11,
        "bandwidth_kbps": 512.0,
        "latency_ms": 250.0,
        "packet_loss_rate": 0.0,
        "communication_range_m": 2.0,
        "communication_seed": 7,
    }
    with pytest.raises(ValueError, match="shorter than the packet schedule"):
        realized_communication_evidence(
            token,
            communication_window_duration_s=0.3,
            **arguments,
        )

    evidence = realized_communication_evidence(
        token,
        communication_window_duration_s=0.6,
        **arguments,
    )
    assert evidence["commanded_events"] == 4
    assert evidence["transmitted_bytes"] == 4 * evidence["packet_bytes"]
    assert evidence["required_communication_window_duration_s"] > 0.5


def test_receipt_evidence_validity_cannot_be_misreported_as_task_success() -> None:
    assessment = assess_native_action_receipt(
        receipt_blockers=(),
        n0_count=32,
        n4_count=5,
        n5_count=3,
        formal_n2_available=False,
        formal_n2_count=None,
        action_token_sha256="a" * 64,
        receipt_sha256="b" * 64,
    )

    assert assessment["receipt_evidence_valid"] is True
    assert assessment["task_success"] is False
    assert assessment["performance_claim_admitted"] is False
    assert assessment["n5_over_n0"] == 3 / 32
    assert assessment["formal_n2_available"] is False
    assert "admitted" not in assessment


def test_descriptor_cell_matches_archive_binning() -> None:
    assert descriptor_cell((0.0, 0.5, 1.0), bins=8) == (0, 4, 7)
