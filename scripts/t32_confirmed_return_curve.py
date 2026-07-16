"""Evaluator-owned confirmed-return curves for City-Lite C3--C6 runs.

The sole input is the evaluator's target-confirmation event stream.  The
module deliberately consumes only an event name, target identity, and policy
update; it neither reads nor serializes target coordinates, target density, a
candidate score, or an action outcome.  A target contributes once at its
earliest confirmation update.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any


SCHEMA = "md_qd_swarm_t32_confirmed_return_curve_v1"
CONFIRMATION_EVENT = "target_confirmed_release_agents"
CURVE_INTERVAL_UPDATES = 10
CURVE_HORIZON_UPDATES = 500


class ConfirmedReturnCurveError(ValueError):
    """Raised when evaluator confirmation evidence is malformed."""


def _earliest_confirmation_updates(events: Iterable[dict[str, Any]]) -> dict[int, int]:
    """Return one earliest confirmation update per evaluator target identity."""

    earliest: dict[int, int] = {}
    for event in events:
        if not isinstance(event, dict) or str(event.get("event", "")) != CONFIRMATION_EVENT:
            continue
        try:
            target_index = int(event["target_index"])
            update_index = int(event["policy_update_index"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfirmedReturnCurveError(
                "confirmation event lacks integer target_index/policy_update_index"
            ) from exc
        if target_index < 0 or update_index < 0:
            raise ConfirmedReturnCurveError("confirmation event has negative target/update identity")
        prior = earliest.get(target_index)
        if prior is None or update_index < prior:
            earliest[target_index] = update_index
    return earliest


def _confirmed_at(confirmed_updates: list[int], horizon_update: int) -> float:
    return float(sum(1 for update in confirmed_updates if int(update) <= int(horizon_update)))


def _area_under_confirmed_count(confirmed_updates: list[int], horizon_update: int) -> float:
    """Integrate the nondecreasing unique-confirmation count through ``horizon``."""

    if int(horizon_update) <= 0:
        raise ConfirmedReturnCurveError("AUC horizon must be positive")
    area = 0.0
    previous_update = 0
    confirmed = 0
    for update_index in confirmed_updates:
        if int(update_index) > int(horizon_update):
            break
        if int(update_index) > previous_update:
            area += float(confirmed) * float(int(update_index) - previous_update)
            previous_update = int(update_index)
        confirmed += 1
    if int(horizon_update) > previous_update:
        area += float(confirmed) * float(int(horizon_update) - previous_update)
    return float(area)


def build_confirmed_return_curve(
    *,
    target_state_events: Iterable[dict[str, Any]],
    completed_policy_updates: int,
    curve_horizon_updates: int = CURVE_HORIZON_UPDATES,
    curve_interval_updates: int = CURVE_INTERVAL_UPDATES,
    auc_horizons: Iterable[int] = (220, 500),
    time_to_k_values: Iterable[int] = (16, 24, 26),
) -> dict[str, Any]:
    """Build a coordinate-free U10...U500 return curve from confirmation events.

    A fixed set of U10...U500 keys makes curves easy to align for plotting.
    For a prefix run, however, values beyond ``completed_policy_updates`` are
    *unobserved*, not zero.  Those entries are emitted as ``None`` (JSON
    ``null``), along with a completion marker, so a partial run cannot silently
    become a valid C3--C6 label or a fabricated terminal-zero curve.
    """

    if int(completed_policy_updates) < 0:
        raise ConfirmedReturnCurveError("completed_policy_updates must be nonnegative")
    if int(curve_horizon_updates) <= 0 or int(curve_interval_updates) <= 0:
        raise ConfirmedReturnCurveError("curve horizon and interval must be positive")
    if int(curve_horizon_updates) % int(curve_interval_updates) != 0:
        raise ConfirmedReturnCurveError("curve horizon must be divisible by curve interval")

    earliest = _earliest_confirmation_updates(target_state_events)
    # Callers also use this evaluator-owned function to reconstruct an early
    # horizon from a complete event stream.  Filter rather than reject later
    # events: they are unobserved at this horizon and must not affect its curve,
    # AUC, time-to-k, or unique-confirmation count.
    confirmed_updates = sorted(
        int(update)
        for update in earliest.values()
        if int(update) <= int(completed_policy_updates)
    )
    horizons = list(range(int(curve_interval_updates), int(curve_horizon_updates) + 1, int(curve_interval_updates)))
    curve_by_update: dict[str, float | None] = {
        f"U{update}": (
            _confirmed_at(confirmed_updates, update)
            if int(update) <= int(completed_policy_updates)
            else None
        )
        for update in horizons
    }
    auc_by_horizon: dict[str, float | None] = {}
    for horizon in sorted({int(value) for value in auc_horizons}):
        if horizon <= 0 or horizon > int(curve_horizon_updates):
            raise ConfirmedReturnCurveError("AUC horizon must lie within the curve horizon")
        auc_by_horizon[f"U{horizon}"] = (
            _area_under_confirmed_count(confirmed_updates, horizon)
            if horizon <= int(completed_policy_updates)
            else None
        )

    time_to_k_updates: dict[str, int | None] = {}
    for raw_k in time_to_k_values:
        k = int(raw_k)
        if k <= 0:
            raise ConfirmedReturnCurveError("time-to-k threshold must be positive")
        time_to_k_updates[str(k)] = int(confirmed_updates[k - 1]) if len(confirmed_updates) >= k else None

    return {
        "schema": SCHEMA,
        "event_source": CONFIRMATION_EVENT,
        "event_fields_consumed": ["event", "target_index", "policy_update_index"],
        "hidden_coordinates_consumed": False,
        "unique_confirmation_rule": "earliest_confirmation_per_target_index",
        "curve_interval_updates": int(curve_interval_updates),
        "curve_horizon_updates": int(curve_horizon_updates),
        "completed_policy_updates": int(completed_policy_updates),
        "complete_through_curve_horizon": bool(int(completed_policy_updates) >= int(curve_horizon_updates)),
        "unobserved_horizon_encoding": "null",
        "confirmed_return_curve": curve_by_update,
        "confirmed_return_curve_points": [
            {
                "policy_update": int(update),
                "confirmed": curve_by_update[f"U{update}"],
                "observed": bool(int(update) <= int(completed_policy_updates)),
            }
            for update in horizons
        ],
        "confirmed_by_budget": dict(curve_by_update),
        "confirmed_auc_by_horizon": auc_by_horizon,
        "time_to_k_updates": time_to_k_updates,
        "unique_confirmed_target_count": int(len(confirmed_updates)),
    }
