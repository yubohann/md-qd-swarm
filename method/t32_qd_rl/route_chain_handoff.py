"""Pure route-chain evidence used by the C3 physical handoff bridge."""

from __future__ import annotations

from typing import Any, Iterable


def validate_ordered_route_chain_handoff(
    route_cells: Iterable[int] | None,
    applied_cell: int | None,
) -> dict[str, Any]:
    """Return whether the physical command remains on the frozen route chain.

    A route can legitimately advance from its initially selected waypoint before
    the next policy record is written.  Exact equality to the original head is
    therefore unsound; a command is valid only when it names a member of the
    frozen ordered chain, with its concrete progress index recorded.
    """

    chain = tuple(int(value) for value in (route_cells or ()))
    if not chain:
        return {
            "valid": False,
            "reason": "missing_frozen_route_chain",
            "route_cells": [],
            "applied_cell": None if applied_cell is None else int(applied_cell),
            "execution_index": None,
        }
    if applied_cell is None:
        return {
            "valid": False,
            "reason": "missing_applied_public_cell",
            "route_cells": list(chain),
            "applied_cell": None,
            "execution_index": None,
        }
    applied = int(applied_cell)
    try:
        execution_index = chain.index(applied)
    except ValueError:
        return {
            "valid": False,
            "reason": "applied_cell_not_in_frozen_route_chain",
            "route_cells": list(chain),
            "applied_cell": applied,
            "execution_index": None,
        }
    return {
        "valid": True,
        "reason": "ordered_route_chain_member",
        "route_cells": list(chain),
        "applied_cell": applied,
        "execution_index": int(execution_index),
    }


def validate_physical_route_response(
    *,
    handoff_applied: bool,
    trajectory_guard_intervened: bool,
    distance_before_m: float | None,
    distance_after_m: float | None,
) -> dict[str, Any]:
    """Validate the safety-sensitive part of a forced route response."""

    if not bool(handoff_applied):
        return {"valid": False, "reason": "route_handoff_not_applied", "distance_reduction_m": None}
    if bool(trajectory_guard_intervened):
        return {"valid": False, "reason": "trajectory_guard_intervened", "distance_reduction_m": None}
    if distance_before_m is None or distance_after_m is None:
        return {"valid": False, "reason": "missing_response_distance", "distance_reduction_m": None}
    reduction = float(distance_before_m) - float(distance_after_m)
    if float(distance_before_m) <= 1.0e-2 or reduction >= 1.0e-3:
        return {"valid": True, "reason": "safe_distance_response", "distance_reduction_m": reduction}
    return {"valid": False, "reason": "no_positive_distance_response", "distance_reduction_m": reduction}
