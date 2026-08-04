from __future__ import annotations

import time

import pytest

from aerocity_method.adapters.hm3d_baselines import (
    ConservativeTransitTimingModel,
    GuardedPath,
    PublicAgentPose,
    PublicFrontier,
    PublicSearchState,
    build_public_candidate_pool,
    fixed_altitude_frontiers,
    public_candidate_pool_hash,
    receipt_calibrated_path_length_budget_m,
    select_public_baseline,
)
from aerocity_method.contracts.models import PublicMethodContext
from aerocity_method.runtime.hm3d_realised_qd import audit_public_candidate_intent_richness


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
    for strategy in ("random", "frontier_3d", "auction"):
        selected, selection = select_public_baseline(strategy, pool, random_key=17)
        assert selected.manifest_hash == selection.selected_manifest_hash
        assert selected.manifest_hash in {manifest.manifest_hash for manifest in pool}
        assert public_candidate_pool_hash(pool) == pool_hash
        selected_hashes.add(selected.manifest_hash)
    assert selected_hashes


def test_legal_candidate_observes_until_the_common_decision_window_ends():
    state = _state()
    manifest = build_public_candidate_pool(state, _guard, candidate_limit=1)[0]
    observations = [
        fragment
        for fragment in manifest.fragments
        if fragment.type_signature.fragment_type == "observation"
    ]
    assert observations
    assert all(
        fragment.planned_end == pytest.approx(state.decision_start_s + state.decision_duration_s)
        for fragment in observations
    )


@pytest.mark.parametrize(
    ("decision_count", "expected_budget_m"),
    ((5, 0.7814423076923083), (8, 0.4179807692307696), (10, 0.2968269230769233)),
)
def test_receipt_calibrated_frontier_step_shrinks_with_decision_density(
    decision_count: int, expected_budget_m: float
) -> None:
    timing = ConservativeTransitTimingModel("real-cf2x-envelope", 0.12115384615384625, 0.55)

    budget_m = receipt_calibrated_path_length_budget_m(
        decision_duration_s=40.0 / decision_count,
        observe_dwell_s=1.0,
        transit_timing_model=timing,
    )

    assert budget_m == pytest.approx(expected_budget_m)
    predicted_s = timing.estimate_seconds(((0.0, 0.0, 0.0), (budget_m, 0.0, 0.0)))
    assert predicted_s + 1.0 == pytest.approx(40.0 / decision_count)


def test_guard_rewrite_is_recorded_and_illegal_assignments_are_not_selected():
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


@pytest.mark.parametrize("strategy", ("frontier_3d", "auction"))
def test_ranked_team_baselines_do_not_price_parallel_flight_as_sequential_time(
    strategy: str,
) -> None:
    pool = build_public_candidate_pool(_state(), _guard, candidate_limit=8)

    def explorer_count(manifest) -> int:
        return sum(
            dict(fragment.type_signature.public_features)["assignment_role"] == "explore"
            for fragment in manifest.fragments
            if fragment.type_signature.fragment_type == "transit"
        )

    selected, _ = select_public_baseline(strategy, pool)

    assert explorer_count(selected) == max(explorer_count(manifest) for manifest in pool)


def test_frontier_score_uses_shared_decision_window_for_concurrent_team_gain() -> None:
    """A high-gain multi-explorer row must beat a short low-gain hold row."""

    pool = build_public_candidate_pool(_state(), _guard, candidate_limit=8)

    def explorer_count(manifest) -> int:
        return sum(
            dict(fragment.type_signature.public_features)["assignment_role"] == "explore"
            for fragment in manifest.fragments
            if fragment.type_signature.fragment_type == "transit"
        )

    selected, selection = select_public_baseline("frontier_3d", pool)
    selected_score = dict(selection.scores)[selected.candidate_id]
    max_score = max(score for _, score in selection.scores)

    assert selected_score == pytest.approx(max_score)
    assert explorer_count(selected) == max(explorer_count(manifest) for manifest in pool)


def test_joint_admission_rejection_stays_in_the_common_candidate_denominator():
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
    with pytest.raises(ValueError, match="lacks strategy headroom"):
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


def test_candidate_pool_rejects_an_impossible_headroom_requirement():
    with pytest.raises(ValueError, match="cannot exceed"):
        build_public_candidate_pool(
            _state(),
            _guard,
            candidate_limit=2,
            minimum_feasible_candidates=3,
        )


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


def test_delivered_frontier_provenance_does_not_lock_task_assignment():
    state = _state(
        frontiers=(
            PublicFrontier("uav0-r0", (1.0, 0.0, 1.0), 1.0, 0.1, "uav0"),
            PublicFrontier("uav0-r1", (1.0, 1.0, 1.0), 0.9, 0.1, "uav0"),
            PublicFrontier("uav1-r0", (4.0, 0.0, 2.0), 1.0, 0.1, "uav1"),
            PublicFrontier("uav1-r1", (4.0, 1.0, 2.0), 0.9, 0.1, "uav1"),
        )
    )
    pool = build_public_candidate_pool(state, _guard, candidate_limit=8)
    transits = tuple(
        (manifest, fragment)
        for manifest in pool
        for fragment in manifest.fragments
        if fragment.type_signature.fragment_type == "transit"
    )

    # The source field records who observed a public frontier; it is not a
    # permanent ownership constraint.  Cross-agent proposals remain in the
    # common denominator so every selector can allocate the same tasks.
    assert any(
        (fragment.agent_id == "uav1" and fragment.path[-1][0] == 1.0)
        or (fragment.agent_id == "uav0" and fragment.path[-1][0] == 4.0)
        for _, fragment in transits
    )

    # Cross-agent proposals pass through the same runtime guard before the
    # team pool is formed.  The blocked uav0 -> x=4 edge cannot leak into an
    # executable assignment, while legal cross-agent assignments remain.
    assert not any(
        fragment.agent_id == "uav0" and fragment.path[-1][0] == 4.0
        for _, fragment in transits
    )


def test_feasibility_first_matching_recovers_legal_edges_outside_old_prefix() -> None:
    state = _state(
        frontiers=(
            PublicFrontier("frontier0", (1.0, 0.0, 1.0), 1.0, 0.1),
            PublicFrontier("frontier1", (2.0, 0.0, 1.0), 1.0, 0.1),
            PublicFrontier("frontier2", (3.0, 0.0, 1.0), 1.0, 0.1),
            PublicFrontier("frontier3", (4.0, 0.0, 1.0), 1.0, 0.1),
        )
    )

    def sparse_guard(agent_id, path_m):
        endpoint_x = path_m[-1][0]
        if path_m[0] == path_m[-1]:
            return GuardedPath(True, path_m, reason="stationary_hold")
        legal = (agent_id, endpoint_x) in {("uav0", 4.0), ("uav1", 3.0)}
        return GuardedPath(legal, path_m, reason="" if legal else "blocked")

    pool = build_public_candidate_pool(
        state,
        sparse_guard,
        candidate_limit=3,
        minimum_feasible_candidates=2,
    )

    assert len(pool) == 3
    assert all(row.feasible for row in pool)
    assert any(
        sum(
            dict(fragment.type_signature.public_features)["assignment_role"] == "explore"
            for fragment in row.fragments
            if fragment.type_signature.fragment_type == "transit"
        )
        == 2
        for row in pool
    )


def test_owned_frontier_emitter_offers_six_distinct_public_qd_intent_modes() -> None:
    state = _state(
        frontiers=(
            PublicFrontier("uav0-up", (1.0, 0.0, 3.0), 1.0, 0.1, "uav0"),
            PublicFrontier("uav0-down", (1.0, 1.0, 0.2), 0.9, 0.1, "uav0"),
            PublicFrontier("uav0-level", (3.0, 0.0, 1.0), 0.8, 0.1, "uav0"),
            PublicFrontier("uav0-far", (5.0, -1.0, 1.0), 0.7, 0.1, "uav0"),
            PublicFrontier("uav1-up", (4.0, 0.0, 4.0), 1.0, 0.1, "uav1"),
            PublicFrontier("uav1-down", (4.0, 1.0, 0.4), 0.9, 0.1, "uav1"),
            PublicFrontier("uav1-level", (6.0, 0.0, 2.0), 0.8, 0.1, "uav1"),
            PublicFrontier("uav1-far", (8.0, -1.0, 2.0), 0.7, 0.1, "uav1"),
        )
    )
    pool = build_public_candidate_pool(state, _guard, candidate_limit=8)

    audit = audit_public_candidate_intent_richness(pool)

    assert audit.status == "QD_CANDIDATE_INTENT_ADMITTED"
    assert audit.feasible_candidate_count >= 6
    assert audit.joint_effective_cells >= 6


def test_four_agent_assignment_search_is_bounded_with_many_legal_frontiers() -> None:
    context = PublicMethodContext(
        context_id="bounded-search",
        episode_id="bounded-search-episode",
        decision_id="bounded-search-decision",
        agent_features=tuple((f"uav{index}", (0.0, 0.0)) for index in range(4)),
        public_features=(("map_coverage", 0.1),),
        budget=(("time_remaining_s", 100.0),),
    )
    state = PublicSearchState(
        context=context,
        agents=tuple(
            PublicAgentPose(f"uav{index}", (float(index), 0.0, 1.0), 1.0, 1)
            for index in range(4)
        ),
        frontiers=tuple(
            PublicFrontier(
                f"frontier{index}",
                (float(index % 8), float(index // 8), 0.5 + 0.1 * (index % 6)),
                1.0 - 0.005 * index,
                0.05,
            )
            for index in range(64)
        ),
        decision_start_s=0.0,
        decision_duration_s=100.0,
        transit_timing_model=ConservativeTransitTimingModel("bounded-search", 10.0, 0.0),
        observe_dwell_s=0.5,
    )

    started = time.perf_counter()
    pool = build_public_candidate_pool(
        state,
        lambda _agent, path: GuardedPath(True, path),
        candidate_limit=8,
        minimum_feasible_candidates=8,
    )
    elapsed_s = time.perf_counter() - started

    assert len(pool) == 8
    assert all(candidate.feasible for candidate in pool)
    assert elapsed_s < 2.0
