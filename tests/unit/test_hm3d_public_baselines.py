from __future__ import annotations

from dataclasses import replace
from math import dist, sqrt

import pytest

from aerocity_method.adapters.hm3d_baselines import (
    ConservativeTransitTimingModel,
    GuardedPath,
    PublicAgentPose,
    PublicFrontier,
    PublicSearchState,
    _public_distinct_assignments,
    build_public_candidate_pool,
    candidate_intent_from_public_paths,
    fixed_altitude_frontiers,
    identity_path_guard,
    public_candidate_pool_hash,
    select_public_baseline,
)
from aerocity_method.contracts.models import PublicMethodContext


def _state(*, frontiers: tuple[PublicFrontier, ...] | None = None) -> PublicSearchState:
    context = PublicMethodContext(
        context_id="context0",
        episode_id="episode0",
        decision_id="decision0",
        agent_features=(("uav0", (0.0, 0.0)), ("uav1", (1.0, 0.0))),
        public_features=(("map_coverage", 0.2),),
        budget=(("time_remaining_s", 20.0),),
    )
    return PublicSearchState(
        context=context,
        agents=(
            PublicAgentPose("uav0", (0.0, 0.0, 1.0), 0.9, 1),
            PublicAgentPose("uav1", (3.0, 0.0, 2.0), 0.7, 1),
        ),
        frontiers=frontiers
        or (
            PublicFrontier("frontier0", (1.0, 1.0, 1.0), 0.8, 0.1),
            PublicFrontier("frontier1", (4.0, 1.0, 3.0), 0.9, 0.2),
            PublicFrontier("frontier2", (2.0, -2.0, 2.0), 0.4, 0.1),
        ),
        decision_start_s=0.0,
        decision_duration_s=10.0,
        transit_timing_model=ConservativeTransitTimingModel("unit-test", 2.0, 0.0),
        observe_dwell_s=0.5,
    )


def _guard(agent_id: str, path_m: tuple[tuple[float, float, float], ...]) -> GuardedPath:
    if path_m[-1][0] == 4.0 and agent_id == "uav0":
        return GuardedPath(False, path_m, reason="blocked")
    if path_m[-1][0] == 2.0:
        return GuardedPath(True, (path_m[0], (1.5, -1.5, 2.0)), rewritten=True)
    return GuardedPath(True, path_m)


def test_all_weak_baselines_receive_exactly_the_same_public_candidate_pool():
    pool = build_public_candidate_pool(_state(), _guard, candidate_limit=3)
    pool_hash = public_candidate_pool_hash(pool)
    selected_hashes = set()
    for strategy in ("random", "frontier_3d", "greedy", "auction", "strong_planner"):
        selected, selection = select_public_baseline(strategy, pool, random_key=17)
        assert selected.manifest_hash == selection.selected_manifest_hash
        assert selected.manifest_hash in {manifest.manifest_hash for manifest in pool}
        assert public_candidate_pool_hash(pool) == pool_hash
        selected_hashes.add(selected.manifest_hash)
    assert selected_hashes


def test_frontier_and_auction_record_their_public_source_models() -> None:
    pool = build_public_candidate_pool(_state(), _guard, candidate_limit=3)

    _, frontier_selection = select_public_baseline("frontier_3d", pool, state=_state())
    _, auction_selection = select_public_baseline("auction", pool, state=_state())

    assert frontier_selection.scoring_model == "fuel_inspired_cluster_gain_per_makespan"
    assert auction_selection.scoring_model == "racer_inspired_public_assignment"


def test_candidate_intent_has_the_same_public_behavior_semantics_as_realised_qd():
    intent = candidate_intent_from_public_paths(
        (
            ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            ((0.0, 0.0, 0.0), (3.0, 0.0, 0.0)),
        )
    )

    assert intent == pytest.approx((0.25, sqrt(10.0) / (sqrt(10.0) + 1.0), 1.0 / 3.0))


def test_candidate_intent_cannot_be_faked_by_public_information_gain():
    state = _state()
    gain_only_changed = _state(
        frontiers=tuple(
            replace(frontier, information_gain=frontier.information_gain * 100.0)
            for frontier in state.frontiers
        )
    )

    original = build_public_candidate_pool(state, _guard, candidate_limit=3)
    changed = build_public_candidate_pool(gain_only_changed, _guard, candidate_limit=3)

    assert [row.planned_descriptor for row in original] == [
        row.planned_descriptor for row in changed
    ]


def test_guard_rewrite_is_recorded_and_illegal_proposals_do_not_consume_action_headroom():
    pool = build_public_candidate_pool(_state(), _guard, candidate_limit=3)
    assert any(
        fragment.guard_rewritten
        for manifest in pool
        for fragment in manifest.fragments
        if fragment.type_signature.fragment_type == "transit"
    )
    assert all(manifest.feasible for manifest in pool)
    selected, _ = select_public_baseline("frontier_3d", pool)
    assert selected.feasible is True


def test_candidate_pool_trims_a_guarded_route_that_exceeds_its_decision_window() -> None:
    state = _state(
        frontiers=(
            PublicFrontier("far-east", (6.0, 0.0, 1.0), 1.0, 0.1),
            PublicFrontier("far-west", (-6.0, 0.0, 2.0), 1.0, 0.1),
            PublicFrontier("far-north", (0.0, 6.0, 1.5), 1.0, 0.1),
        )
    )
    state = replace(
        state,
        decision_duration_s=2.0,
        observe_dwell_s=0.5,
        transit_timing_model=ConservativeTransitTimingModel("trim-test", 1.0, 0.2),
    )

    pool = build_public_candidate_pool(state, identity_path_guard, candidate_limit=3)

    for manifest in pool:
        for fragment in manifest.fragments:
            if fragment.type_signature.fragment_type != "transit":
                continue
            length_m = sum(
                dist(start, end)
                for start, end in zip(fragment.path[:-1], fragment.path[1:], strict=True)
            )
            assert length_m == pytest.approx(1.3)
            assert dict(fragment.type_signature.public_features)["budget_trimmed"] is True


def test_joint_admission_rejection_is_applied_before_the_common_action_pool():
    pool = build_public_candidate_pool(
        _state(),
        _guard,
        candidate_limit=3,
        joint_guard=lambda manifest: (
            "synchronized_fleet_separation"
            if manifest.candidate_id == "hm3d-public-candidate-0"
            else None
        ),
    )
    assert len(pool) == 3
    assert all(row.feasible for row in pool)
    assert all(row.candidate_id != "hm3d-public-candidate-0" for row in pool)
    selected, _ = select_public_baseline("random", pool, random_key=1)
    assert selected.feasible is True


def test_candidate_pool_rejects_single_legal_row_when_a_selector_comparison_needs_headroom():
    with pytest.raises(
        ValueError,
        match=r"lacks strategy headroom: feasible=1, required=2; reasons=",
    ):
        build_public_candidate_pool(
            _state(),
            _guard,
            candidate_limit=3,
            joint_guard=lambda manifest: (
                "synchronized_fleet_separation"
                if manifest.candidate_id != "hm3d-public-candidate-0"
                else None
            ),
            minimum_feasible_candidates=2,
        )


def test_public_emitter_balances_early_two_agent_cluster_pairings() -> None:
    """The shared prefix must not pin one agent to frontier zero.

    The public frontier order models two local range-receipt clusters.  A
    lexicographic permutation prefix would pin the first agent to index zero;
    this public schedule instead covers a pair from each half of the index
    range before it emits less-dispersed alternatives.
    """

    assignments = _public_distinct_assignments(2, 10, 8)[:8]
    assert assignments == (
        (0, 5),
        (1, 6),
        (2, 7),
        (3, 8),
        (4, 9),
        (5, 0),
        (6, 1),
        (7, 2),
    )
    assert len({assignment[0] for assignment in assignments}) == 8
    assert len({assignment[1] for assignment in assignments}) == 8


def test_candidate_pool_rejects_an_impossible_headroom_requirement():
    with pytest.raises(ValueError, match="cannot exceed"):
        build_public_candidate_pool(
            _state(),
            _guard,
            candidate_limit=2,
            minimum_feasible_candidates=3,
        )


def test_qd_emitter_refuses_the_old_nearly_cyclic_frontier_pool() -> None:
    """QD must not be enabled merely because a pool has several route IDs."""

    with pytest.raises(ValueError, match="QD intent richness admission"):
        build_public_candidate_pool(
            _state(),
            _guard,
            candidate_limit=6,
            minimum_feasible_candidates=2,
            require_qd_intent_richness=True,
        )


def test_qd_emitter_admits_public_modes_with_height_spacing_and_load_choices() -> None:
    context = PublicMethodContext(
        context_id="rich-context",
        episode_id="rich-episode",
        decision_id="rich-decision",
        agent_features=(("uav0", (0.0, 0.0)), ("uav1", (1.0, 0.0))),
        public_features=(("map_coverage", 0.2),),
        budget=(("time_remaining_s", 30.0),),
    )
    state = PublicSearchState(
        context=context,
        agents=(
            PublicAgentPose("uav0", (0.0, 0.0, 1.0), 1.0, 1),
            PublicAgentPose("uav1", (1.0, 0.0, 1.0), 1.0, 1),
        ),
        # The locations deliberately include nearby/far and low/high public
        # frontier views.  They model what the range-receipt emitter must
        # supply; no target or evaluator geometry is present.
        frontiers=tuple(
            PublicFrontier(
                f"frontier{index}",
                position,
                5.0,
                0.1,
                (f"range-observation-{index}",),
            )
            for index, position in enumerate(
                (
                    (0.5, 0.0, 1.0),
                    (1.5, 0.0, 1.0),
                    (10.0, 0.0, 1.0),
                    (0.0, 0.0, 6.0),
                    (1.0, 0.0, 6.0),
                    (10.0, 0.0, 6.0),
                )
            )
        ),
        decision_start_s=0.0,
        decision_duration_s=30.0,
        transit_timing_model=ConservativeTransitTimingModel("rich-test", 2.0, 0.0),
        observe_dwell_s=0.5,
    )

    pool = build_public_candidate_pool(
        state,
        identity_path_guard,
        candidate_limit=8,
        minimum_feasible_candidates=6,
        require_qd_intent_richness=True,
    )

    assert len(pool) == 8
    assert all(manifest.feasible for manifest in pool)
    assert len({manifest.planned_descriptor for manifest in pool}) >= 6


def test_public_candidates_contain_no_evaluator_truth_or_future_observation_id():
    pool = build_public_candidate_pool(_state(), _guard, candidate_limit=3)
    serialized = repr([manifest.to_dict() for manifest in pool]).casefold()
    assert "target" not in serialized
    assert "private" not in serialized
    assert all(
        fragment.source_observation_id is None
        for manifest in pool
        for fragment in manifest.fragments
    )


def test_fixed_altitude_control_projects_every_frontier_and_keeps_guard_authority():
    state = _state()
    fixed = fixed_altitude_frontiers(state.frontiers, altitude_m=1.25)
    assert {frontier.position_m[2] for frontier in fixed} == {1.25}
    fixed_state = _state(frontiers=fixed)
    pool = build_public_candidate_pool(fixed_state, _guard, candidate_limit=3)
    assert pool


def test_fixed_altitude_control_does_not_claim_an_off_ray_projection_is_a_ray_prefix():
    ray_frontier = PublicFrontier(
        "ray-frontier",
        (1.0, 0.0, 1.0),
        1.0,
        0.1,
        ("range-uav0-x",),
        proposal_kind="ray_prefix",
        source_ray_origin_m=(0.0, 0.0, 1.0),
        source_ray_endpoint_m=(2.0, 0.0, 1.0),
    )

    fixed = fixed_altitude_frontiers((ray_frontier,), altitude_m=2.0)

    assert fixed[0].proposal_kind == "fixed_altitude_projection"
    assert fixed[0].source_observation_ids == ray_frontier.source_observation_ids
    assert fixed[0].source_ray_origin_m is None
    assert fixed[0].source_ray_endpoint_m is None


def test_every_public_agent_requires_a_matching_context_agent():
    state = _state()
    with pytest.raises(ValueError, match="match PublicMethodContext"):
        PublicSearchState(
            context=state.context,
            agents=(PublicAgentPose("other", (0.0, 0.0, 1.0), 1.0, 0),),
            frontiers=state.frontiers,
            decision_start_s=0.0,
            decision_duration_s=1.0,
            transit_timing_model=ConservativeTransitTimingModel("unit-test", 1.0, 0.0),
            observe_dwell_s=0.1,
        )
