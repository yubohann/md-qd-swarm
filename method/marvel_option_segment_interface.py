"""Option-segment descriptor interface contract for MARVEL OPQ.

This module contains only frozen constants and validation helpers.  It does not
train a policy or run MARVEL.  The intent is to make the scoped G0 reopening
explicit before any P/Q-style option or sequence interface work.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence


FROZEN_DESCRIPTOR_AXES: tuple[str, ...] = (
    "communication_density",
    "final_overlap_ratio",
    "revisit_overlap_ratio",
)


@dataclass(frozen=True)
class OptionSegment:
    feature_name: str
    sign: int


@dataclass(frozen=True)
class OptionSegmentSchedule:
    name: str
    segments: tuple[OptionSegment, ...]


OPTION_SEGMENT_STEPS = 4


OPTION_SEGMENT_SCHEDULES: tuple[OptionSegmentSchedule, ...] = (
    OptionSegmentSchedule(
        "comm_then_frontier",
        (OptionSegment("comm_density_delta", 1), OptionSegment("frontier_count_near", 1)),
    ),
    OptionSegmentSchedule(
        "spread_then_frontier",
        (OptionSegment("agent_spread_delta", 1), OptionSegment("frontier_count_near", 1)),
    ),
    OptionSegmentSchedule(
        "frontier_then_spread",
        (OptionSegment("frontier_count_near", 1), OptionSegment("agent_spread_delta", 1)),
    ),
    OptionSegmentSchedule(
        "low_overlap_then_frontier",
        (OptionSegment("overlap_current_sensing", -1), OptionSegment("frontier_count_near", 1)),
    ),
    OptionSegmentSchedule(
        "low_known_then_frontier",
        (OptionSegment("known_cell_overlap_proxy", -1), OptionSegment("frontier_count_near", 1)),
    ),
    OptionSegmentSchedule(
        "centroid_out_then_frontier",
        (OptionSegment("centroid_distance_delta", 1), OptionSegment("frontier_distance_neg", 1)),
    ),
    OptionSegmentSchedule(
        "regroup_then_frontier",
        (OptionSegment("min_neighbor_distance_delta", -1), OptionSegment("frontier_count_near", 1)),
    ),
    OptionSegmentSchedule(
        "disperse_then_step",
        (OptionSegment("min_neighbor_distance_delta", 1), OptionSegment("candidate_step_length_abs", 1)),
    ),
)


def schedule_names() -> tuple[str, ...]:
    return tuple(schedule.name for schedule in OPTION_SEGMENT_SCHEDULES)


def validate_g0_confirmation(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the scoped option-segment G0 artifact.

    A valid artifact authorizes only interface-gate preparation.  It never
    authorizes training, weak gates, or paper claims.
    """

    axes = tuple(str(axis) for axis in payload.get("frozen_axes", []))
    missing_axes = [axis for axis in FROZEN_DESCRIPTOR_AXES if axis not in axes]
    extra_axes = [axis for axis in axes if axis not in FROZEN_DESCRIPTOR_AXES]
    split_status = list(payload.get("split_status", []))
    axis_status = list(payload.get("axis_status", []))
    split_pass = all(
        bool(row.get("g0_bank_controllability_pass")) and bool(row.get("frozen_subset_pass"))
        for row in split_status
    )
    axis_pass = all(bool(row.get("accepted")) for row in axis_status)
    g0_pass = bool(payload.get("g0_option_segment_descriptor_pass"))
    interface_allowed = bool(payload.get("opq_lite_interface_gate_allowed"))
    training_allowed = bool(payload.get("opq_lite_training_allowed"))
    weak_gate_allowed = bool(payload.get("weak_gate_allowed"))
    errors: list[str] = []
    if missing_axes:
        errors.append("missing_frozen_axes:" + ",".join(missing_axes))
    if extra_axes:
        errors.append("unexpected_frozen_axes:" + ",".join(extra_axes))
    if not split_pass:
        errors.append("split_status_not_all_passed")
    if not axis_pass:
        errors.append("axis_status_not_all_passed")
    if not g0_pass:
        errors.append("g0_option_segment_descriptor_pass_false")
    if not interface_allowed:
        errors.append("interface_gate_not_allowed")
    if training_allowed:
        errors.append("training_must_remain_forbidden")
    if weak_gate_allowed:
        errors.append("weak_gate_must_remain_forbidden")
    return {
        "valid": not errors,
        "errors": errors,
        "frozen_axes": list(FROZEN_DESCRIPTOR_AXES),
        "schedule_names": list(schedule_names()),
        "option_segment_steps": OPTION_SEGMENT_STEPS,
        "interface_gate_allowed": bool(interface_allowed and not errors),
        "training_allowed": False,
        "weak_gate_allowed": False,
    }


def clamp_descriptor_target(
    target: Mapping[str, float], feasible_envelope: Mapping[str, Mapping[str, float]]
) -> dict[str, float]:
    """Clamp a descriptor target into the confirmed feasible envelope."""

    out: dict[str, float] = {}
    for axis in FROZEN_DESCRIPTOR_AXES:
        envelope = feasible_envelope.get(axis, {})
        lower = float(envelope.get("min", 0.0))
        upper = float(envelope.get("max", 1.0))
        value = float(target.get(axis, envelope.get("neutral_median", (lower + upper) * 0.5)))
        out[axis] = min(max(value, lower), upper)
    return out


def schedule_for_target_delta(delta: Mapping[str, float]) -> str:
    """Deterministic diagnostic-only schedule selector for interface smoke tests."""

    if all(abs(float(delta.get(axis, 0.0))) <= 1.0e-9 for axis in FROZEN_DESCRIPTOR_AXES):
        return "official"
    if float(delta.get("communication_density", 0.0)) > 0.0:
        return "centroid_out_then_frontier"
    if float(delta.get("final_overlap_ratio", 0.0)) < 0.0:
        return "low_overlap_then_frontier"
    if float(delta.get("revisit_overlap_ratio", 0.0)) < 0.0:
        return "frontier_then_spread"
    return "centroid_out_then_frontier"
