"""Public audit for queued single-drone target confirmation.

A live swarm can discover several targets in one physics update while all eight
aircraft already have a confirmation reservation.  The public protocol is to
broadcast the post-detection quantized estimate, keep every unreserved aircraft
on search, and queue the target until a confirmer is released.  An empty
initial reservation is therefore a queue state, not a two-confirmer failure.
"""

from __future__ import annotations

from typing import Any


SCHEMA = "md_qd_swarm_t32_queued_target_confirmation_protocol_v1"


def _agent_ids(value: object, *, agent_count: int) -> list[int] | None:
    if not isinstance(value, list):
        return None
    try:
        ids = [int(item) for item in value]
    except (TypeError, ValueError):
        return None
    if len(ids) != len(set(ids)) or any(agent_id < 0 or agent_id >= agent_count for agent_id in ids):
        return None
    return ids


def audit_queued_confirmation_protocol(
    events: list[dict[str, Any]], *, agent_count: int, confirmation_agents: int
) -> dict[str, Any]:
    """Audit reservations and broadcasts without reading target coordinates.

    Initial detection may reserve zero or exactly ``confirmation_agents`` drones.
    A zero reservation is legal only as an explicit queued target and any later
    reassignment must reserve exactly the configured number.  Confirmations
    release exactly the drones reserved for that target.
    """

    if int(agent_count) <= 0 or int(confirmation_agents) <= 0 or int(confirmation_agents) > int(agent_count):
        return {
            "schema": SCHEMA,
            "one_confirmer_per_target_assignment": False,
            "broadcast_keeps_non_confirming_drones_searching": False,
            "protocol_events_valid": False,
            "error": "invalid agent or confirmation count",
        }

    initial = [dict(event) for event in events if event.get("event") == "target_detected_assign_confirmers"]
    deferred = [dict(event) for event in events if event.get("event") == "target_reassign_missing_confirmer"]
    releases = [dict(event) for event in events if event.get("event") == "target_confirmed_release_agents"]
    broadcasts = [dict(event) for event in events if event.get("event") == "team_broadcast_target_found"]
    initial_by_target: dict[int, list[int]] = {}
    assignment_events_valid = True
    queued_target_indices: list[int] = []
    for event in initial:
        try:
            target = int(event["target_index"])
        except (KeyError, TypeError, ValueError):
            assignment_events_valid = False
            continue
        ids = _agent_ids(event.get("assigned_confirm_agent_ids"), agent_count=int(agent_count))
        if target in initial_by_target or ids is None or len(ids) not in {0, int(confirmation_agents)}:
            assignment_events_valid = False
            continue
        initial_by_target[target] = ids
        if not ids:
            queued_target_indices.append(target)

    broadcast_valid = True
    broadcast_targets: set[int] = set()
    for event in broadcasts:
        try:
            target = int(event["target_index"])
        except (KeyError, TypeError, ValueError):
            broadcast_valid = False
            continue
        assigned = _agent_ids(event.get("assigned_confirm_agent_ids"), agent_count=int(agent_count))
        continuing = _agent_ids(event.get("continuing_non_confirm_agent_ids"), agent_count=int(agent_count))
        expected = [agent_id for agent_id in range(int(agent_count)) if assigned is None or agent_id not in assigned]
        if (
            target in broadcast_targets
            or target not in initial_by_target
            or assigned is None
            or continuing is None
            or assigned != initial_by_target[target]
            or continuing != expected
            or bool(event.get("search_agents_continue_other_targets")) is not True
        ):
            broadcast_valid = False
        broadcast_targets.add(target)
    if set(initial_by_target) != broadcast_targets:
        broadcast_valid = False

    # Replay reservations in the runner's recorded order.  Initialising state
    # from all discoveries would incorrectly make a drone discovered at U492
    # look occupied when a queued target was reassigned at U458.
    active_by_target: dict[int, list[int]] = {}
    active_by_agent: dict[int, int] = {}
    release_events_valid = True
    for event in events:
        kind = str(event.get("event") or "")
        if kind not in {
            "target_detected_assign_confirmers",
            "target_reassign_missing_confirmer",
            "target_confirmed_release_agents",
        }:
            continue
        try:
            target = int(event["target_index"])
        except (KeyError, TypeError, ValueError):
            assignment_events_valid = False
            release_events_valid = False
            continue
        if kind == "target_detected_assign_confirmers":
            ids = _agent_ids(event.get("assigned_confirm_agent_ids"), agent_count=int(agent_count))
            if (
                target in active_by_target
                or ids is None
                or len(ids) not in {0, int(confirmation_agents)}
                or any(agent_id in active_by_agent for agent_id in ids)
            ):
                assignment_events_valid = False
                continue
            active_by_target[target] = ids
            for agent_id in ids:
                active_by_agent[agent_id] = target
        elif kind == "target_reassign_missing_confirmer":
            ids = _agent_ids(event.get("assigned_confirm_agent_ids"), agent_count=int(agent_count))
            if (
                target not in active_by_target
                or active_by_target[target]
                or ids is None
                or len(ids) != int(confirmation_agents)
                or any(agent_id in active_by_agent for agent_id in ids)
            ):
                assignment_events_valid = False
                continue
            active_by_target[target] = ids
            for agent_id in ids:
                active_by_agent[agent_id] = target
        else:
            ids = _agent_ids(event.get("released_agent_ids"), agent_count=int(agent_count))
            expected = active_by_target.get(target)
            if ids is None or expected is None or ids != expected or len(ids) != int(confirmation_agents):
                release_events_valid = False
                continue
            for agent_id in ids:
                active_by_agent.pop(agent_id, None)
            active_by_target.pop(target, None)
    protocol_events_valid = assignment_events_valid and release_events_valid
    return {
        "schema": SCHEMA,
        "one_confirmer_per_target_assignment": bool(protocol_events_valid),
        "broadcast_keeps_non_confirming_drones_searching": bool(broadcast_valid),
        "protocol_events_valid": bool(protocol_events_valid and broadcast_valid),
        "initial_assignment_event_count": len(initial),
        "deferred_assignment_event_count": len(deferred),
        "confirmation_release_event_count": len(releases),
        "queued_initial_assignment_count": len(queued_target_indices),
        "queued_target_indices": sorted(queued_target_indices),
        "unconfirmed_active_target_indices": sorted(active_by_target),
        "target_coordinates_or_outcomes_consumed": False,
    }
