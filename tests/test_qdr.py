from dataclasses import fields, replace

import pytest

from md_qd_swarm.contracts import EpisodeSpec, MethodSpec, ScenarioSpec
from md_qd_swarm.method.qdr import ContextualOnlineQDRL, PublicContext, RouteCandidate
from md_qd_swarm.runtime.receipts import (
    LIFECYCLE,
    ReceiptBuilder,
    authorize_action,
    project_outcome,
)

DETECTOR_EVIDENCE = "d" * 64


def make_specs(
    *, target_count: int = 16, factor_arm: str = "Q1R1"
) -> tuple[ScenarioSpec, EpisodeSpec, MethodSpec]:
    scenario = ScenarioSpec(
        "scene",
        "layout",
        "overlay",
        "c" * 64,
        10,
        target_count,
        "mixed",
        "medium",
        "balanced-3d",
        4,
        4.0,
        0.5,
    )
    episode = EpisodeSpec.from_scenario(
        scenario,
        fleet_size=2,
        agent_start_pose_ids=("start-0", "start-1"),
        recognition_range_m=6.0,
        camera_pitch_deg=0.0,
        time_budget_s=120.0,
        communication="full",
    )
    method = MethodSpec(episode.public_hash, "contextual-online-qd-rl", factor_arm)
    return scenario, episode, method


def candidate(candidate_id: str = "candidate") -> RouteCandidate:
    return RouteCandidate(
        candidate_id=candidate_id,
        expected_cost_s=20.0,
        descriptor=(0.2, 0.3, 0.4),
        agent_route_pose_ids=(("p0",), ("p1",)),
        agent_route_headings_deg=((0.0,), (180.0,)),
        agent_region_subtask_ids=("region-0", "region-1"),
        agent_communication_pose_ids=(("p0",), ("p1",)),
    )


def complete_receipt(
    selector: ContextualOnlineQDRL,
    episode: EpisodeSpec,
    method: MethodSpec,
    context: PublicContext,
):
    proposal = selector.select(context, (candidate(),))
    token = authorize_action(episode, method, proposal)
    builder = ReceiptBuilder(token, test_only_allow_direct_ids=True)
    for stage in LIFECYCLE:
        builder.advance(stage)
    receipt = builder.observe({"t0", "t1"}, {"t0"}, 4.0).build()
    return proposal, project_outcome(
        proposal,
        token,
        receipt,
        admissible_inside_ids=frozenset({"t0", "t1"}),
        detector_track_count=2,
        detector_confirmed_track_count=1,
        detector_new_confirmed_track_count=1,
        detector_evidence_sha256=DETECTOR_EVIDENCE,
    )


def project_fixture_outcome(
    proposal,
    token,
    receipt,
    *,
    admissible_inside_ids: frozenset[str],
    detector_track_count: int = 1,
    detector_confirmed_track_count: int = 1,
):
    """Supply an independent anonymous detector result for evaluator fixtures."""

    return project_outcome(
        proposal,
        token,
        receipt,
        admissible_inside_ids=admissible_inside_ids,
        detector_track_count=detector_track_count,
        detector_confirmed_track_count=detector_confirmed_track_count,
        detector_new_confirmed_track_count=detector_confirmed_track_count,
        detector_evidence_sha256=DETECTOR_EVIDENCE,
    )


def test_qdr_updates_realized_archive_from_bound_physical_receipt() -> None:
    scenario, episode, method_spec = make_specs(target_count=16)
    method = ContextualOnlineQDRL(scenario.public_spec, episode.public_spec, method_spec)
    context = PublicContext.from_episode(episode.public_spec, 100.0, 0.4, 0.8)
    proposal, outcome = complete_receipt(method, episode, method_spec, context)
    assert proposal.action_budget_s == candidate().expected_cost_s
    assert not any(field.name.endswith("_ids") for field in fields(outcome))
    assert outcome.detector_track_count == 2
    assert outcome.detector_confirmed_track_count == 1
    realized = method.update_from_outcome(proposal, outcome)
    assert realized.spatial_coverage_fraction == 0.0
    assert realized.vertical_coverage_fraction == 0.0
    assert len(method.archive) == 1


def test_public_context_rejects_forged_static_fields() -> None:
    scenario, episode, method_spec = make_specs()
    method = ContextualOnlineQDRL(scenario.public_spec, episode.public_spec, method_spec)
    context = PublicContext.from_episode(episode.public_spec, 100.0, 0.4, 0.8)
    forged = replace(context, fleet_size=8)
    with pytest.raises(ValueError, match="fleet_size"):
        method.select(forged, (candidate(),))
    forged_sensor = replace(context, camera_pitch_deg=30.0)
    with pytest.raises(ValueError, match="camera_pitch_deg"):
        method.select(forged_sensor, (candidate(),))


def test_rl_values_are_conditioned_on_context() -> None:
    scenario, episode, method_spec = make_specs(factor_arm="Q0R1")
    method = ContextualOnlineQDRL(scenario.public_spec, episode.public_spec, method_spec)
    first = PublicContext.from_episode(episode.public_spec, 100.0, 0.2, 0.8)
    proposal, outcome = complete_receipt(method, episode, method_spec, first)
    method.update_from_outcome(proposal, outcome)
    second = PublicContext.from_episode(episode.public_spec, 80.0, 0.9, 0.8)
    proposal, outcome = complete_receipt(method, episode, method_spec, second)
    method.update_from_outcome(proposal, outcome)
    assert len(method.value_estimates) == 2


def test_private_target_manifest_cannot_change_public_learning_update() -> None:
    small_scenario, small_episode, method_spec = make_specs(
        target_count=16, factor_arm="Q0R1"
    )
    large_scenario = replace(small_scenario, target_count=32, seed=99)
    large_episode = EpisodeSpec.from_scenario(
        large_scenario,
        fleet_size=2,
        agent_start_pose_ids=("start-0", "start-1"),
        recognition_range_m=6.0,
        camera_pitch_deg=0.0,
        time_budget_s=120.0,
        communication="full",
    )
    assert small_scenario.public_hash == large_scenario.public_hash
    assert small_episode.public_hash == large_episode.public_hash

    states = []
    for scenario, episode, private_ids in (
        (small_scenario, small_episode, {"private-small"}),
        (large_scenario, large_episode, {f"private-large-{index}" for index in range(12)}),
    ):
        selector = ContextualOnlineQDRL(
            scenario.public_spec, episode.public_spec, method_spec
        )
        context = PublicContext.from_episode(episode.public_spec, 100.0, 0.4, 0.8)
        proposal = selector.select(context, (candidate(),))
        token = authorize_action(episode, method_spec, proposal)
        builder = ReceiptBuilder(token, test_only_allow_direct_ids=True)
        for stage in LIFECYCLE:
            builder.advance(stage)
        receipt = builder.observe(private_ids, private_ids, 4.0).build()
        outcome = project_fixture_outcome(
            proposal,
            token,
            receipt,
            admissible_inside_ids=frozenset(private_ids),
            detector_track_count=2,
            detector_confirmed_track_count=1,
        )
        selector.update_from_outcome(proposal, outcome)
        states.append(selector.state_dict())

    assert states[0] == states[1]


def test_candidate_learning_identity_binds_geometry_not_reusable_id() -> None:
    first = candidate("reused-label")
    renamed = replace(first, candidate_id="another-label")
    changed = replace(
        first,
        agent_route_pose_ids=(("different-0",), ("different-1",)),
        agent_communication_pose_ids=(("different-0",), ("different-1",)),
    )
    assert renamed.digest() == first.digest()
    assert changed.digest() != first.digest()

    scenario, episode, method_spec = make_specs(factor_arm="Q0R1")
    method = ContextualOnlineQDRL(scenario.public_spec, episode.public_spec, method_spec)
    context = PublicContext.from_episode(episode.public_spec, 100.0, 0.4, 0.8)
    for item in (first, changed):
        proposal = method.select(context, (item,))
        token = authorize_action(episode, method_spec, proposal)
        builder = ReceiptBuilder(token, test_only_allow_direct_ids=True)
        for stage in LIFECYCLE:
            builder.advance(stage)
        receipt = builder.observe({"t0"}, {"t0"}, 4.0).build()
        outcome = project_fixture_outcome(
            proposal,
            token,
            receipt,
            admissible_inside_ids=frozenset({"t0"}),
        )
        method.update_from_outcome(proposal, outcome)
    assert len(method.value_estimates) == 2


def test_archive_separates_representation_versions_until_reevaluated() -> None:
    scenario, episode, method_spec = make_specs(factor_arm="Q1R0")
    method = ContextualOnlineQDRL(scenario.public_spec, episode.public_spec, method_spec)
    context = PublicContext.from_episode(episode.public_spec, 100.0, 0.4, 0.8)
    for version in ("route-candidate-v1", "route-candidate-v2"):
        item = replace(candidate(), representation_version=version)
        proposal = method.select(context, (item,))
        token = authorize_action(episode, method_spec, proposal)
        builder = ReceiptBuilder(token, test_only_allow_direct_ids=True)
        for stage in LIFECYCLE:
            builder.advance(stage)
        receipt = builder.observe({"t0"}, {"t0"}, 4.0).build()
        outcome = project_fixture_outcome(
            proposal,
            token,
            receipt,
            admissible_inside_ids=frozenset({"t0"}),
        )
        method.update_from_outcome(proposal, outcome)
    assert len(method.archive) == 2
    assert {entry.representation_version for entry in method.archive.values()} == {
        "route-candidate-v1",
        "route-candidate-v2",
    }


def test_factor_arms_disable_their_respective_state_updates() -> None:
    scenario, episode, _default_method = make_specs()
    expected = {
        "Q1R1": (True, True),
        "Q1R0": (True, False),
        "Q0R1": (False, True),
        "Q0R0": (False, False),
    }
    for arm, (has_archive, has_value) in expected.items():
        method_spec = MethodSpec(episode.public_hash, "contextual-online-qd-rl", arm)
        arm_context = PublicContext.from_episode(episode.public_spec, 100.0, 0.4, 0.8)
        method = ContextualOnlineQDRL(
            scenario.public_spec, episode.public_spec, method_spec
        )
        proposal, outcome = complete_receipt(method, episode, method_spec, arm_context)
        method.update_from_outcome(proposal, outcome)
        assert bool(method.archive) is has_archive
        assert bool(method.value_estimates) is has_value


def test_rl_validation_can_fail_closed_without_changing_factor_arm() -> None:
    scenario, episode, method_spec = make_specs(factor_arm="Q1R1")
    method = ContextualOnlineQDRL(scenario.public_spec, episode.public_spec, method_spec)
    assert method.rl_enabled is True
    assert method.rl_admitted is False
    assert method.rl_admission_reason == "not-yet-validated"
    method.set_rl_admission(True, reason="validation:rl_improves_qd_arm")
    assert method.rl_admitted is True
    method.set_rl_admission(False, reason="validation:rl_hurts_qd_arm")
    assert method.rl_enabled is True
    assert method.rl_admitted is False
    assert method.rl_admission_reason == "validation:rl_hurts_qd_arm"
    state = method.state_dict()
    assert state["factor_arm"] == "Q1R1"
    assert state["rl_admitted"] is False
    reloaded = ContextualOnlineQDRL(scenario.public_spec, episode.public_spec, method_spec)
    reloaded.load_state_dict(state)
    assert reloaded.rl_admitted is False


def test_method_rejects_private_specs() -> None:
    scenario, episode, method_spec = make_specs()
    with pytest.raises(TypeError, match="public spec projections"):
        ContextualOnlineQDRL(scenario, episode, method_spec)


def test_nearby_contexts_share_learning_cell_and_receipts_cannot_replay() -> None:
    scenario, episode, method_spec = make_specs(factor_arm="Q0R1")
    method = ContextualOnlineQDRL(scenario.public_spec, episode.public_spec, method_spec)
    first = PublicContext.from_episode(episode.public_spec, 100.0, 0.20, 0.8)
    proposal, outcome = complete_receipt(method, episode, method_spec, first)
    method.update_from_outcome(proposal, outcome)
    with pytest.raises(ValueError, match="already updated"):
        method.update_from_outcome(proposal, outcome)
    nearby = PublicContext.from_episode(episode.public_spec, 99.0, 0.21, 0.8)
    proposal, outcome = complete_receipt(method, episode, method_spec, nearby)
    method.update_from_outcome(proposal, outcome)
    assert len(method.value_estimates) == 1


def test_outcome_projection_rejects_receipt_outside_admitted_n3() -> None:
    scenario, episode, method_spec = make_specs()
    selector = ContextualOnlineQDRL(
        scenario.public_spec, episode.public_spec, method_spec
    )
    context = PublicContext.from_episode(episode.public_spec, 100.0, 0.4, 0.8)
    proposal = selector.select(context, (candidate(),))
    token = authorize_action(episode, method_spec, proposal)
    builder = ReceiptBuilder(token, test_only_allow_direct_ids=True)
    for stage in LIFECYCLE:
        builder.advance(stage)
    receipt = builder.observe({"outside-n3"}, set(), 4.0).build()
    with pytest.raises(ValueError, match="admitted N3"):
        project_fixture_outcome(
            proposal,
            token,
            receipt,
            admissible_inside_ids=frozenset({"different-target"}),
        )


def test_candidate_requires_one_nonempty_heading_chain_per_agent() -> None:
    with pytest.raises(ValueError, match="heading chain"):
        RouteCandidate("missing", 20.0, (0.2, 0.3, 0.4), (("p0",),), ())
    with pytest.raises(ValueError, match="non-empty route"):
        RouteCandidate("empty", 20.0, (0.2, 0.3, 0.4), ((),), ((),))
    with pytest.raises(ValueError, match="one heading"):
        RouteCandidate(
            "bad-heading", 20.0, (0.2, 0.3, 0.4), (("p0", "p1"),), ((0.0,),)
        )


def test_outcome_projection_rejects_execution_over_action_budget() -> None:
    scenario, episode, method_spec = make_specs()
    selector = ContextualOnlineQDRL(
        scenario.public_spec, episode.public_spec, method_spec
    )
    context = PublicContext.from_episode(episode.public_spec, 1.0, 0.4, 0.8)
    short = replace(candidate(), expected_cost_s=1.0)
    proposal = selector.select(context, (short,))
    token = authorize_action(episode, method_spec, proposal)
    builder = ReceiptBuilder(token, test_only_allow_direct_ids=True)
    for stage in LIFECYCLE:
        builder.advance(stage)
    receipt = builder.observe(set(), set(), 2.0).build()
    with pytest.raises(ValueError, match="authorized action budget"):
        project_fixture_outcome(
            proposal,
            token,
            receipt,
            admissible_inside_ids=frozenset(),
        )


def test_constrained_outcome_penalties_are_recorded_and_reduce_learning_value() -> None:
    scenario, episode, method_spec = make_specs(factor_arm="Q0R1")
    selector = ContextualOnlineQDRL(scenario.public_spec, episode.public_spec, method_spec)
    context = PublicContext.from_episode(episode.public_spec, 100.0, 0.4, 0.8)
    proposal = selector.select(context, (candidate(),))
    token = authorize_action(episode, method_spec, proposal)
    builder = ReceiptBuilder(token, test_only_allow_direct_ids=True)
    for stage in LIFECYCLE:
        builder.advance(stage)
    receipt = builder.observe(
        {"t0"},
        {"t0"},
        4.0,
        energy_j=episode.energy_budget_j,
        collision_count=1,
        guard_intervention_count=2,
        false_positive_count=3,
        duplicate_coverage_fraction=0.5,
        timed_out=True,
        return_failed=True,
    ).build()
    outcome = project_fixture_outcome(
        proposal,
        token,
        receipt,
        admissible_inside_ids=frozenset({"t0"}),
        detector_track_count=4,
        detector_confirmed_track_count=0,
    )
    selector.update_from_outcome(proposal, outcome)
    assert outcome.collision_count == 1
    assert not hasattr(outcome, "false_positive_count")
    assert outcome.timed_out is True
    assert next(iter(selector.value_estimates.values())) < 0.0


def test_checkpoint_reload_changes_selection_for_unseen_route_geometry(tmp_path) -> None:
    scenario, episode, method_spec = make_specs(factor_arm="Q0R1")
    selector = ContextualOnlineQDRL(scenario.public_spec, episode.public_spec, method_spec)
    context = PublicContext.from_episode(episode.public_spec, 100.0, 0.4, 0.8)
    training_candidate = replace(
        candidate("training"),
        descriptor=(1.0, 0.0, 0.0),
    )
    proposal = selector.select(context, (training_candidate,))
    token = authorize_action(episode, method_spec, proposal)
    builder = ReceiptBuilder(token, test_only_allow_direct_ids=True)
    for stage in LIFECYCLE:
        builder.advance(stage)
    target_ids = {f"t{index}" for index in range(scenario.target_count)}
    receipt = builder.observe(target_ids, target_ids, 4.0).build()
    outcome = project_fixture_outcome(
        proposal,
        token,
        receipt,
        admissible_inside_ids=frozenset(target_ids),
        detector_track_count=4,
        detector_confirmed_track_count=4,
    )
    selector.update_from_outcome(proposal, outcome)
    selector.set_rl_admission(True, reason="held-out-validation-pass")

    checkpoint = tmp_path / "selector.json"
    state_hash = selector.save_state(checkpoint)
    assert len(state_hash) == 64

    reloaded = ContextualOnlineQDRL(scenario.public_spec, episode.public_spec, method_spec)
    reloaded.load_state(checkpoint)
    favorable = replace(
        candidate("a-favorable"),
        descriptor=(1.0, 0.0, 0.0),
        agent_route_pose_ids=(("new-p0",), ("new-p1",)),
        agent_communication_pose_ids=(("new-p0",), ("new-p1",)),
    )
    unfavorable = replace(
        candidate("z-unfavorable"),
        descriptor=(0.0, 0.0, 0.0),
        agent_route_pose_ids=(("other-p0",), ("other-p1",)),
        agent_communication_pose_ids=(("other-p0",), ("other-p1",)),
    )
    selected = reloaded.select(context, (unfavorable, favorable))
    assert selected.agent_route_pose_ids == favorable.agent_route_pose_ids


def test_checkpoint_rejects_tampering_and_incompatible_arm(tmp_path) -> None:
    scenario, episode, method_spec = make_specs(factor_arm="Q1R0")
    selector = ContextualOnlineQDRL(scenario.public_spec, episode.public_spec, method_spec)
    path = tmp_path / "archive.json"
    selector.save_state(path)
    payload = __import__("json").loads(path.read_text(encoding="utf-8"))
    payload["completed_updates"] = 99
    path.write_text(__import__("json").dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        selector.load_state(path)

    selector.save_state(path)
    other_method = MethodSpec(episode.public_hash, "contextual-online-qd-rl", "Q0R0")
    incompatible = ContextualOnlineQDRL(
        scenario.public_spec, episode.public_spec, other_method
    )
    with pytest.raises(ValueError, match="factor_arm"):
        incompatible.load_state(path)


def test_nonterminal_td_bootstraps_from_the_admitted_next_state() -> None:
    scenario, episode, method_spec = make_specs(factor_arm="Q0R1")
    next_context = PublicContext.from_episode(episode.public_spec, 20.0, 0.9, 0.8)
    next_candidate = replace(candidate("next"), expected_cost_s=10.0, descriptor=(1.0, 0.0, 0.0))

    def trained_selector() -> ContextualOnlineQDRL:
        selector = ContextualOnlineQDRL(
            scenario.public_spec, episode.public_spec, method_spec
        )
        proposal = selector.select(next_context, (next_candidate,))
        token = authorize_action(episode, method_spec, proposal)
        builder = ReceiptBuilder(token, test_only_allow_direct_ids=True)
        for stage in LIFECYCLE:
            builder.advance(stage)
        target_ids = {f"t{index}" for index in range(scenario.target_count)}
        outcome = project_fixture_outcome(
            proposal,
            token,
            builder.observe(target_ids, target_ids, 4.0).build(),
            admissible_inside_ids=frozenset(target_ids),
        )
        selector.update_from_outcome(proposal, outcome)
        return selector

    current_context = PublicContext.from_episode(episode.public_spec, 100.0, 0.1, 0.8)
    current_candidate = replace(candidate("current"), descriptor=(0.0, 1.0, 0.0))

    bootstrapped = trained_selector()
    terminal_control = trained_selector()
    proposals = []
    outcomes = []
    for selector in (bootstrapped, terminal_control):
        proposal = selector.select(current_context, (current_candidate,))
        token = authorize_action(episode, method_spec, proposal)
        builder = ReceiptBuilder(token, test_only_allow_direct_ids=True)
        for stage in LIFECYCLE:
            builder.advance(stage)
        outcome = project_fixture_outcome(
            proposal,
            token,
            builder.observe(set(), set(), 4.0).build(),
            admissible_inside_ids=frozenset(),
        )
        proposals.append(proposal)
        outcomes.append(outcome)

    bootstrapped.update_from_outcome(
        proposals[0],
        outcomes[0],
        next_context=next_context,
        next_candidates=(next_candidate,),
        terminal=False,
    )
    terminal_control.update_from_outcome(proposals[1], outcomes[1])
    current_cell = bootstrapped._context_cell(current_context)
    assert bootstrapped.learned_weights[current_cell] != terminal_control.learned_weights[
        current_cell
    ]
