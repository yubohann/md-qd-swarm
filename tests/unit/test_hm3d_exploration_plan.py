from __future__ import annotations

from copy import deepcopy

import pytest

from aerocity_method.evaluation.hm3d_exploration_plan import (
    PublicExplorationExecutionPlan,
    PublicRoutePlan,
    PublicTeamCandidatePlan,
    select_public_candidate,
)
from scripts.compile_hm3d_p07_public_plan import (
    compile_public_plan,
    rebind_bootstrap_public_plan,
)


def _route(agent_id: str, end: tuple[float, float, float], gain: float) -> PublicRoutePlan:
    starts = {"uav0": (0.0, 0.0, 1.0), "uav1": (3.0, 0.0, 1.0)}
    return PublicRoutePlan(agent_id, (starts[agent_id], end), gain, 2.0)


def _plan() -> PublicExplorationExecutionPlan:
    return PublicExplorationExecutionPlan(
        "public-plan", "00626-XiJhRLvpKpX", "p07-dev-0", 15.0,
        (
            PublicTeamCandidatePlan(
                "free-height",
                (_route("uav0", (1.0, 0.0, 2.0), 3.0), _route("uav1", (4.0, 0.0, 1.0), 2.0)),
            ),
            PublicTeamCandidatePlan(
                "fixed-height",
                (_route("uav0", (1.0, 0.0, 1.0), 2.0), _route("uav1", (4.0, 0.0, 1.0), 2.0)),
                fixed_altitude_control=True,
            ),
        ),
    )


def test_execution_plan_preserves_public_common_initial_state() -> None:
    plan = _plan()
    restored = PublicExplorationExecutionPlan.from_dict(plan.to_dict())
    assert restored.digest == plan.digest
    assert restored.agent_ids == ("uav0", "uav1")
    assert restored.initial_positions_m == ((0.0, 0.0, 1.0), (3.0, 0.0, 1.0))
    assert "target" not in repr(plan.to_dict()).casefold()
    assert "private" not in repr(plan.to_dict()).casefold()


def test_all_selectors_are_bounded_to_the_same_public_candidates() -> None:
    plan = _plan()
    for strategy in ("random_public_candidate", "auction_cost_utility", "fixed_altitude"):
        selected, selection = select_public_candidate(plan, strategy)
        assert selected in plan.candidates
        assert selection["selected_candidate_sha256"] == selected.digest
        assert "target" not in repr(selection).casefold()


def test_fixed_altitude_counterfactual_cannot_win_a_normal_exploration_selection() -> None:
    plan = PublicExplorationExecutionPlan(
        "counterfactual-isolation",
        "00626-XiJhRLvpKX",
        "p07-counterfactual-isolation",
        15.0,
        (
            PublicTeamCandidatePlan(
                "free-height",
                (
                    _route("uav0", (6.0, 0.0, 3.0), 3.0),
                    _route("uav1", (9.0, 0.0, 2.0), 3.0),
                ),
            ),
            # This deliberately has an implausibly attractive public ratio.
            # It must remain available only to the fixed-height branch.
            PublicTeamCandidatePlan(
                "fixed-height-control",
                (
                    _route("uav0", (0.1, 0.0, 1.0), 100.0),
                    _route("uav1", (3.1, 0.0, 1.0), 100.0),
                ),
                fixed_altitude_control=True,
            ),
        ),
    )

    for strategy in ("random_public_candidate", "auction_cost_utility"):
        selected, _ = select_public_candidate(plan, strategy)
        assert selected.candidate_id == "free-height"
    selected, _ = select_public_candidate(plan, "fixed_altitude")
    assert selected.candidate_id == "fixed-height-control"


def test_execution_plan_rejects_candidates_with_different_start_poses() -> None:
    payload = deepcopy(_plan().to_dict())
    candidates = payload["candidates"]
    assert isinstance(candidates, list)
    routes = candidates[1]["routes"]
    assert isinstance(routes, list)
    original = routes[0]["route_m"]
    routes[0]["route_m"] = ((99.0, original[0][1], original[0][2]), *original[1:])
    with pytest.raises(ValueError, match="initial poses"):
        PublicExplorationExecutionPlan.from_dict(payload)


def test_execution_plan_requires_a_fixed_altitude_counterfactual() -> None:
    payload = deepcopy(_plan().to_dict())
    candidates = payload["candidates"]
    assert isinstance(candidates, list)
    for candidate in candidates:
        candidate["fixed_altitude_control"] = False
    with pytest.raises(ValueError, match="fixed-altitude"):
        PublicExplorationExecutionPlan.from_dict(payload)


def test_public_plan_can_bind_two_agents_to_safe_suffixes_of_one_public_trace() -> None:
    source = {
        "synthetic": False,
        "formal_result": False,
        "engineering_debug": {
            "execution": {
                "agents": [
                    {
                        "agent_id": "uav0",
                        "command_path_m": [
                            [0.0, 0.0, 1.0],
                            [1.0, 0.0, 1.0],
                            [2.0, 0.0, 1.0],
                        ],
                    },
                    {
                        "agent_id": "uav1",
                        "command_path_m": [
                            [9.0, 0.0, 1.0],
                            [10.0, 0.0, 1.0],
                        ],
                    },
                ]
            }
        },
    }
    plan = compile_public_plan(
        source,
        scene_id="00821-eF36g7L6Z9M",
        episode_id="p07-suffix-test",
        plan_id="public-suffix-test",
        decision_duration_s=15.0,
        prefix_points=2,
        route_source_agent_ids=("uav0", "uav0"),
        route_start_indices=(0, 1),
        output_agent_ids=("uav0", "uav1"),
    )
    assert plan.initial_positions_m == ((0.0, 0.0, 1.0), (1.0, 0.0, 1.0))
    assert all(len(candidate.routes) == 2 for candidate in plan.candidates)


def test_receipt_bootstrap_rebinding_changes_only_ledger_identity() -> None:
    source = _plan()
    rebound = rebind_bootstrap_public_plan(
        source.to_dict(),
        scene_id=source.scene_id,
        episode_id="receipt-bootstrap-episode",
        plan_id="receipt-bootstrap-plan",
    )

    assert rebound.scene_id == source.scene_id
    assert rebound.episode_id == "receipt-bootstrap-episode"
    assert rebound.plan_id == "receipt-bootstrap-plan"
    assert rebound.decision_duration_s == source.decision_duration_s
    assert rebound.candidates == source.candidates
    assert rebound.digest != source.digest


def test_receipt_bootstrap_rebinding_rejects_reusing_the_old_identity() -> None:
    source = _plan()
    with pytest.raises(ValueError, match="must be new"):
        rebind_bootstrap_public_plan(
            source.to_dict(),
            scene_id=source.scene_id,
            episode_id=source.episode_id,
            plan_id="receipt-bootstrap-plan",
        )
