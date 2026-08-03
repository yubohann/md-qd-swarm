from __future__ import annotations

import pytest

from aerocity_method.adapters.hm3d_baselines import (
    ConservativeTransitTimingModel,
    GuardedPath,
    PublicAgentPose,
    PublicFrontier,
    PublicSearchState,
)
from aerocity_method.contracts.models import PublicMethodContext
from aerocity_method.evaluation.hm3d_qd_plan_admission import (
    compile_receipt_grounded_qd_plan,
)


def _state() -> PublicSearchState:
    context = PublicMethodContext(
        context_id="qd-rich-context",
        episode_id="qd-rich-episode",
        decision_id="qd-rich-decision",
        agent_features=(("uav0", (0.0, 0.0, 1.0)), ("uav1", (1.0, 0.0, 1.0))),
        public_features=(("receipt_count", 24),),
        budget=(("planner_calls_remaining", 1.0),),
    )
    return PublicSearchState(
        context=context,
        agents=(
            PublicAgentPose("uav0", (0.0, 0.0, 1.0), 1.0, 1),
            PublicAgentPose("uav1", (1.0, 0.0, 1.0), 1.0, 1),
        ),
        frontiers=tuple(
            PublicFrontier(
                frontier_id=f"frontier{index}",
                position_m=point,
                information_gain=5.0,
                traversal_risk=0.1,
                source_observation_ids=(f"range-receipt-{index}",),
            )
            for index, point in enumerate(
                (
                    (0.5, 0.2, 1.0),
                    (1.5, 0.2, 1.0),
                    (10.0, 0.2, 1.0),
                    (0.5, 0.4, 6.0),
                    (1.5, 0.4, 6.0),
                    (10.0, 0.4, 6.0),
                )
            )
        ),
        decision_start_s=0.0,
        decision_duration_s=30.0,
        transit_timing_model=ConservativeTransitTimingModel("qd-rich-timing", 2.0, 0.0),
        observe_dwell_s=0.5,
    )


def _safe_guard(_agent_id: str, path: tuple[tuple[float, float, float], ...]) -> GuardedPath:
    return GuardedPath(True, path)


def test_qd_plan_requires_rich_legal_candidates_after_safety_admission() -> None:
    admission = compile_receipt_grounded_qd_plan(
        _state(),
        _safe_guard,
        scene_id="scene-rich",
        source_frontier_emission_sha256="a" * 64,
        plan_id="qd-rich-plan",
    )

    free = tuple(candidate for candidate in admission.plan.candidates if not candidate.fixed_altitude_control)
    fixed = tuple(candidate for candidate in admission.plan.candidates if candidate.fixed_altitude_control)
    assert len(free) >= 6
    assert len(fixed) == 1
    assert admission.intent_audit.status == "QD_CANDIDATE_INTENT_ADMITTED"
    assert len({candidate.candidate_id for candidate in free}) == len(free)
    for route in fixed[0].routes:
        assert {point[2] for point in route.route_m} == {route.route_m[0][2]}
    payload = admission.to_dict()
    assert payload["schema_version"] == "hm3d-public-exploration-plan-v1"
    assert payload["qd_plan_admission_schema_version"] == "hm3d-receipt-grounded-qd-plan-admission-v1"
    assert "target" not in repr(payload).casefold()
    assert "private_geometry" not in repr(payload).casefold()


def test_qd_plan_fails_closed_when_evaluator_filtering_leaves_too_few_modes() -> None:
    def reject_high_frontiers(
        _agent_id: str, path: tuple[tuple[float, float, float], ...]
    ) -> GuardedPath:
        legal = path[-1][2] < 2.0
        return GuardedPath(legal, path, reason="evaluator_rejected" if not legal else "")

    with pytest.raises(ValueError, match="headroom|intent richness"):
        compile_receipt_grounded_qd_plan(
            _state(),
            reject_high_frontiers,
            scene_id="scene-rich",
            source_frontier_emission_sha256="b" * 64,
            plan_id="qd-rejected-plan",
        )


def test_qd_plan_rejects_joint_routes_that_cross_inside_the_fleet_margin() -> None:
    with pytest.raises(ValueError, match="rejected every public candidate"):
        compile_receipt_grounded_qd_plan(
            _state(),
            _safe_guard,
            scene_id="scene-rich",
            source_frontier_emission_sha256="c" * 64,
            plan_id="qd-joint-rejected-plan",
            joint_guard=lambda _manifest: "synchronized_fleet_separation_rejected",
        )
