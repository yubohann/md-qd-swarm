"""Shared, fail-closed execution-lineage semantics for T32 actor-off rows.

The initial route choice is made before the first policy update and is
therefore represented by the deliberate sentinel ``initial_route_start@-1``.
Runtime and post-confirm decisions must have a non-negative update index.
Keeping this rule in one module prevents orchestration-only false failures.
"""
from __future__ import annotations

from typing import Any


INITIAL_ROUTE_START = "initial_route_start"
REQUIRED_CONTEXTS = frozenset({INITIAL_ROUTE_START, "runtime_retask", "post_confirm"})
REQUIRED_LINEAGE_FIELDS = (
    "candidate_set_hash",
    "selected_action_id",
    "route_hash",
    "executed_route_hash",
)


def optional_int(value: Any, default: int = -1) -> int:
    """Convert an index without collapsing the valid zero value to missing."""
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def valid_decision_update_index(context: Any, value: Any) -> bool:
    """Validate the documented initial-route sentinel and live decision indices."""
    index = optional_int(value)
    if str(context or "") == INITIAL_ROUTE_START:
        return index == -1
    return index >= 0


def normalize_trace_item(report: dict[str, Any]) -> dict[str, Any]:
    """Extract one raw E8g decision report into the canonical lineage trace."""
    step = report.get("decision_trace_step") or {}
    if not isinstance(step, dict):
        step = {}
    selected_action_id = step.get("selected_action_id") or report.get("actor_selected_action_id")
    return {
        "context": str(report.get("t32_candidate_action_decision_context", report.get("decision_context", "")) or ""),
        "decision_update_index": optional_int(
            report.get("t32_candidate_action_decision_policy_update_index", report.get("decision_update_index"))
        ),
        "public_state_hash": report.get("public_state_hash"),
        "candidate_set_hash": step.get("candidate_set_hash") or report.get("candidate_set_hash"),
        "selected_action_id": selected_action_id,
        "route_hash": step.get("route_hash"),
        "executed_route_hash": step.get("executed_route_hash"),
        "executed_route_hash_source": report.get("executed_route_hash_source"),
        "route_execution_ok": bool(report.get("route_execution_ok")),
        "physical_control_handoff_applied": bool(report.get("physical_control_handoff_applied")),
        "physical_control_route_head_matches_command": bool(report.get("physical_control_route_head_matches_command")),
        "physical_control_response_observed": bool(report.get("physical_control_response_observed")),
        "physical_control_trajectory_guard_intervened": bool(report.get("physical_control_trajectory_guard_intervened")),
        "heuristic_direct_override_count": optional_int(report.get("heuristic_direct_override_count"), 0),
    }


def replay_binding_complete(trace: list[dict[str, Any]]) -> bool:
    """Require a public-state/candidate binding for every recorded decision."""
    return bool(trace) and all(
        bool(item.get("context"))
        and valid_decision_update_index(item.get("context"), item.get("decision_update_index"))
        and bool(item.get("public_state_hash"))
        and bool(item.get("candidate_set_hash"))
        for item in trace
    )


def physical_lineage_complete(item: dict[str, Any]) -> bool:
    """Check the executed route/control handoff without inspecting outcome quality."""
    return bool(
        all(item.get(key) for key in REQUIRED_LINEAGE_FIELDS)
        and item.get("route_execution_ok")
        and item.get("physical_control_handoff_applied")
        and item.get("physical_control_route_head_matches_command")
        and item.get("physical_control_response_observed")
        and not item.get("physical_control_trajectory_guard_intervened")
        and item.get("executed_route_hash_source") == "per_decision_control_response_v1"
        and optional_int(item.get("heuristic_direct_override_count"), 0) == 0
    )


def trace_lineage_complete(trace: list[dict[str, Any]]) -> bool:
    """Combine replay binding, physical execution, and required contexts."""
    contexts = {str(item.get("context", "")) for item in trace if item.get("context")}
    return replay_binding_complete(trace) and REQUIRED_CONTEXTS.issubset(contexts) and all(
        physical_lineage_complete(item) for item in trace
    )
