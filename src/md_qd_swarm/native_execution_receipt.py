"""Pure evaluator utilities for native packet, coverage, and waypoint evidence."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

from .runtime.local_belief import ONLINE_COORDINATION_PACKET_BYTES
from .runtime.receipts import ActionToken

Point3 = tuple[float, float, float]
Cell = tuple[int, int, int]


def _sha256(value: object) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _point(value: object, label: str) -> Point3:
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{label} must contain three coordinates")
    try:
        coordinates = tuple(value)  # type: ignore[arg-type]
    except TypeError as error:
        raise ValueError(f"{label} must contain three coordinates") from error
    if len(coordinates) != 3:
        raise ValueError(f"{label} must contain three coordinates")
    point = tuple(float(item) for item in coordinates)
    if any(not math.isfinite(item) for item in point):
        raise ValueError(f"{label} must be finite")
    return point  # type: ignore[return-value]


def extract_applied_waypoint_positions(
    token: ActionToken,
    waypoint_arrivals: Sequence[Sequence[Mapping[str, Any]]],
) -> tuple[tuple[Point3, ...], ...]:
    """Recover actual arrival poses and reject missing/reordered token waypoints."""

    if len(waypoint_arrivals) != len(token.agent_route_pose_ids):
        raise ValueError("native waypoint arrival fleet does not match the ActionToken")
    result: list[tuple[Point3, ...]] = []
    for agent_index, (expected_route, observed_rows) in enumerate(
        zip(token.agent_route_pose_ids, waypoint_arrivals, strict=True)
    ):
        observed_ids = tuple(str(row.get("pose_id", "")) for row in observed_rows)
        if observed_ids != expected_route:
            raise ValueError(
                f"native waypoint arrivals do not reproduce token route {agent_index}"
            )
        result.append(
            tuple(
                _point(row.get("applied_position_w_m"), "native waypoint arrival")
                for row in observed_rows
            )
        )
    return tuple(result)


def realized_path_coverage_evidence(
    applied_agent_positions: Sequence[Sequence[Sequence[float]]],
    *,
    bounds_min_w_m: Sequence[float],
    bounds_max_w_m: Sequence[float],
    voxel_size_m: float,
    reference_free_cells: Sequence[Sequence[int]],
) -> dict[str, Any]:
    """Measure union coverage and cross-agent duplication on the public voxel grid."""

    lower = _point(bounds_min_w_m, "coverage lower bound")
    upper = _point(bounds_max_w_m, "coverage upper bound")
    voxel = float(voxel_size_m)
    if not math.isfinite(voxel) or voxel <= 0.0:
        raise ValueError("coverage voxel size must be finite and positive")
    shape = tuple(math.ceil((high - low) / voxel) for low, high in zip(lower, upper, strict=True))
    if any(value < 1 for value in shape):
        raise ValueError("coverage bounds must have positive extent")

    def cell(position: Sequence[float]) -> Cell:
        point = _point(position, "applied coverage pose")
        if any(
            coordinate < low or coordinate > high
            for coordinate, low, high in zip(point, lower, upper, strict=True)
        ):
            raise ValueError("applied coverage pose lies outside public bounds")
        return tuple(
            min(shape[index] - 1, math.floor((point[index] - lower[index]) / voxel))
            for index in range(3)
        )  # type: ignore[return-value]

    per_agent = tuple(
        frozenset(cell(position) for position in route)
        for route in applied_agent_positions
    )
    if not per_agent or any(not route for route in per_agent):
        raise ValueError("coverage evidence requires one non-empty route per agent")
    reference = frozenset(tuple(int(value) for value in row) for row in reference_free_cells)
    if not reference or any(len(row) != 3 for row in reference):
        raise ValueError("coverage evidence requires non-empty public free cells")
    if any(
        value < 0 or value >= shape[index]
        for row in reference
        for index, value in enumerate(row)
    ):
        raise ValueError("public free cell lies outside coverage bounds")

    union = frozenset().union(*per_agent)
    reference_xy = {(row[0], row[1]) for row in reference}
    visited_xy = {(row[0], row[1]) for row in union}
    reference_z = {row[2] for row in reference}
    visited_z = {row[2] for row in union}
    individual_total = sum(len(route) for route in per_agent)
    duplicate = (individual_total - len(union)) / individual_total
    payload = {
        "bounds_min_w_m": lower,
        "bounds_max_w_m": upper,
        "voxel_size_m": voxel,
        "reference_free_cells": sorted(reference),
        "visited_cells_by_agent": [sorted(route) for route in per_agent],
        "visited_union_cells": sorted(union),
        "spatial_coverage_fraction": len(visited_xy & reference_xy) / len(reference_xy),
        "vertical_coverage_fraction": len(visited_z & reference_z) / len(reference_z),
        "duplicate_coverage_fraction": duplicate,
    }
    return {**payload, "coverage_evidence_sha256": _sha256(payload)}


def realized_communication_evidence(
    token: ActionToken,
    *,
    waypoint_arrivals: Sequence[Sequence[Mapping[str, Any]]],
    final_agent_positions_w_m: Sequence[Sequence[float]],
    communication_window_agent_positions_w_m: Sequence[
        Sequence[Sequence[float]]
    ],
    communication_window_start_step: int,
    communication_window_duration_s: float,
    bandwidth_kbps: float,
    latency_ms: float,
    packet_loss_rate: float,
    communication_range_m: float,
    communication_seed: int,
) -> dict[str, Any]:
    """Execute broadcasts only when the measured transfer window stays in range."""

    arrivals = extract_applied_waypoint_positions(token, waypoint_arrivals)
    final_positions = tuple(
        _point(row, "final communication position") for row in final_agent_positions_w_m
    )
    if len(final_positions) != len(token.agent_route_pose_ids):
        raise ValueError("communication positions do not match the ActionToken fleet")
    if (
        not isinstance(communication_window_start_step, int)
        or isinstance(communication_window_start_step, bool)
        or communication_window_start_step < 0
    ):
        raise ValueError("communication window start step must be a non-negative integer")
    window_duration_s = float(communication_window_duration_s)
    if not math.isfinite(window_duration_s) or window_duration_s <= 0.0:
        raise ValueError("communication window duration must be finite and positive")
    if len(communication_window_agent_positions_w_m) != len(
        token.agent_route_pose_ids
    ):
        raise ValueError("communication window does not match the ActionToken fleet")
    communication_window = tuple(
        tuple(_point(position, "communication window position") for position in row)
        for row in communication_window_agent_positions_w_m
    )
    sample_counts = {len(row) for row in communication_window}
    if len(sample_counts) != 1 or not sample_counts or next(iter(sample_counts)) < 1:
        raise ValueError(
            "communication window requires equal non-empty samples for every agent"
        )
    window_sample_count = next(iter(sample_counts))
    bandwidth = float(bandwidth_kbps)
    latency = float(latency_ms)
    loss = float(packet_loss_rate)
    radio_range = float(communication_range_m)
    if (
        not math.isfinite(bandwidth)
        or bandwidth <= 0.0
        or not math.isfinite(latency)
        or latency < 0.0
        or not math.isfinite(loss)
        or not 0.0 <= loss <= 1.0
        or not math.isfinite(radio_range)
        or radio_range <= 0.0
    ):
        raise ValueError("communication receipt parameters are invalid")
    if not isinstance(communication_seed, int) or isinstance(communication_seed, bool):
        raise ValueError("communication seed must be an integer")
    maximum_sender_events = max(
        (len(events) for events in token.agent_communication_pose_ids),
        default=0,
    )
    required_window_s = maximum_sender_events * (
        latency / 1000.0
        + ONLINE_COORDINATION_PACKET_BYTES * 8.0 / (bandwidth * 1000.0)
    )
    if window_duration_s + 1.0e-9 < required_window_s:
        raise ValueError("communication transfer window is shorter than the packet schedule")

    trace: list[dict[str, Any]] = []
    successful_events = 0
    attempted_deliveries = 0
    successful_deliveries = 0
    edges: set[tuple[str, str]] = set()
    commanded_events = 0
    rendezvous_window_start_drifts: list[float] = []
    for sender, event_pose_ids in enumerate(token.agent_communication_pose_ids):
        route_ids = token.agent_route_pose_ids[sender]
        arrival_by_id = dict(zip(route_ids, arrivals[sender], strict=True))
        for event_index, pose_id in enumerate(event_pose_ids):
            commanded_events += 1
            if pose_id != route_ids[-1]:
                raise ValueError("communication event is not the final rendezvous pose")
            if pose_id not in arrival_by_id:
                raise ValueError("communication event was not physically reached")
            window_start_drift = math.dist(
                arrival_by_id[pose_id], communication_window[sender][0]
            )
            rendezvous_window_start_drifts.append(window_start_drift)
            recipients: list[dict[str, Any]] = []
            event_succeeded = False
            for receiver, receiver_position in enumerate(final_positions):
                if receiver == sender:
                    continue
                distances = tuple(
                    math.dist(sender_position, receiver_position_at_step)
                    for sender_position, receiver_position_at_step in zip(
                        communication_window[sender],
                        communication_window[receiver],
                        strict=True,
                    )
                )
                maximum_distance = max(distances)
                final_distance = math.dist(final_positions[sender], receiver_position)
                if maximum_distance > radio_range:
                    recipients.append(
                        {
                            "receiver_agent_index": receiver,
                            "final_distance_m": final_distance,
                            "maximum_transfer_distance_m": maximum_distance,
                            "minimum_range_margin_m": radio_range - maximum_distance,
                            "attempted": False,
                            "delivered": False,
                            "reason": "out_of_range_during_transfer",
                        }
                    )
                    continue
                attempted_deliveries += 1
                draw_digest = hashlib.sha256(
                    f"{communication_seed}:{sender}:{receiver}:{event_index}".encode("ascii")
                ).hexdigest()
                draw = int(draw_digest[:16], 16) / float(16**16)
                delivered = draw >= loss
                if delivered:
                    successful_deliveries += 1
                    event_succeeded = True
                    edge = tuple(sorted((f"agent-{sender}", f"agent-{receiver}")))
                    edges.add(edge)  # type: ignore[arg-type]
                recipients.append(
                    {
                        "receiver_agent_index": receiver,
                        "final_distance_m": final_distance,
                        "maximum_transfer_distance_m": maximum_distance,
                        "minimum_range_margin_m": radio_range - maximum_distance,
                        "attempted": True,
                        "delivered": delivered,
                        "loss_draw_sha256": draw_digest,
                    }
                )
            if event_succeeded:
                successful_events += 1
            trace.append(
                {
                    "sender_agent_index": sender,
                    "event_index": event_index,
                    "pose_id": pose_id,
                    "packet_bytes": ONLINE_COORDINATION_PACKET_BYTES,
                    "rendezvous_to_window_start_drift_m": window_start_drift,
                    "recipients": recipients,
                    "event_succeeded": event_succeeded,
                }
            )
    realized_loss = (
        1.0 - successful_deliveries / attempted_deliveries
        if attempted_deliveries
        else 1.0
    )
    transfer_latency_ms = latency + (
        ONLINE_COORDINATION_PACKET_BYTES * 8.0 / (bandwidth * 1000.0) * 1000.0
    )
    payload = {
        "action_token_sha256": token.digest(),
        "communication_window_start_step": communication_window_start_step,
        "communication_window_end_step": (
            communication_window_start_step + window_sample_count - 1
        ),
        "communication_window_sample_count": window_sample_count,
        "communication_window_duration_s": window_duration_s,
        "required_communication_window_duration_s": required_window_s,
        "communication_window_positions_sha256": _sha256(communication_window),
        "packet_bytes": ONLINE_COORDINATION_PACKET_BYTES,
        "commanded_events": commanded_events,
        "successful_events": successful_events,
        "attempted_deliveries": attempted_deliveries,
        "successful_deliveries": successful_deliveries,
        "transmitted_bytes": commanded_events * ONLINE_COORDINATION_PACKET_BYTES,
        "realized_packet_loss_rate": realized_loss,
        "transfer_latency_ms": transfer_latency_ms,
        "maximum_rendezvous_to_window_start_drift_m": max(
            rendezvous_window_start_drifts, default=0.0
        ),
        "connectivity_edges": sorted(edges),
        "trace": trace,
    }
    return {**payload, "communication_evidence_sha256": _sha256(payload)}


def assess_native_action_receipt(
    *,
    receipt_blockers: Sequence[str],
    n0_count: int,
    n4_count: int,
    n5_count: int,
    formal_n2_available: bool,
    formal_n2_count: int | None,
    action_token_sha256: str,
    receipt_sha256: str,
) -> dict[str, Any]:
    """Separate evidence validity from task and publication-level success claims."""

    counts = (n0_count, n4_count, n5_count)
    if any(
        not isinstance(value, int) or isinstance(value, bool) or value < 0
        for value in counts
    ):
        raise ValueError("native receipt counts must be non-negative integers")
    if n4_count > n0_count or n5_count > n4_count:
        raise ValueError("native receipt counts violate N5 <= N4 <= N0")
    if not isinstance(formal_n2_available, bool):
        raise ValueError("formal N2 availability must be boolean")
    if formal_n2_available:
        if (
            not isinstance(formal_n2_count, int)
            or isinstance(formal_n2_count, bool)
            or not n5_count <= formal_n2_count <= n0_count
        ):
            raise ValueError("formal N2 count must satisfy N5 <= N2 <= N0")
    elif formal_n2_count is not None:
        raise ValueError("a formal N2 count cannot be reported without formal N2")
    if any(not isinstance(value, str) or not value for value in receipt_blockers):
        raise ValueError("native receipt blockers must be non-empty strings")
    for digest in (action_token_sha256, receipt_sha256):
        if len(digest) != 64 or any(
            character not in "0123456789abcdef" for character in digest
        ):
            raise ValueError("native receipt assessment requires SHA-256 identities")

    evidence_valid = not receipt_blockers
    return {
        "formal": False,
        "receipt_evidence_valid": evidence_valid,
        "receipt_evidence_blockers": list(receipt_blockers),
        # One short-horizon diagnostic action is not a complete search episode.
        "task_success": False,
        "task_success_reason": "single_action_diagnostic_is_not_a_complete_task",
        "performance_claim_admitted": False,
        "performance_claim_blockers": [
            "single-action diagnostic cannot establish task success",
            *([] if formal_n2_available else ["formal N2 is unavailable"]),
        ],
        "n0_count": n0_count,
        "n4_count": n4_count,
        "n5_count": n5_count,
        "n5_over_n0": n5_count / n0_count if n0_count else 0.0,
        "formal_n2_available": formal_n2_available,
        "formal_n2_count": formal_n2_count,
        "n5_over_n2": (
            n5_count / formal_n2_count
            if formal_n2_count not in (None, 0)
            else None
        ),
        "action_token_sha256": action_token_sha256,
        "receipt_sha256": receipt_sha256,
    }


def descriptor_cell(
    descriptor: Sequence[float], *, bins: int
) -> tuple[int, int, int]:
    if not isinstance(bins, int) or isinstance(bins, bool) or bins < 2:
        raise ValueError("descriptor bins must be an integer of at least two")
    values = tuple(float(value) for value in descriptor)
    if len(values) != 3 or any(not math.isfinite(value) for value in values):
        raise ValueError("descriptor cell requires three finite values")
    return tuple(
        min(bins - 1, int(max(0.0, min(0.999999, value)) * bins))
        for value in values
    )  # type: ignore[return-value]
