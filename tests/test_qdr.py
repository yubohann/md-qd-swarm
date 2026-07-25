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
        proposal, token, receipt, admissible_inside_ids=frozenset({"t0", "t1"})
    )


def test_qdr_updates_realized_archive_from_bound_physical_receipt() -> None:
    scenario, episode, method_spec = make_specs(target_count=16)
    method = ContextualOnlineQDRL(scenario.public_spec, episode.public_spec, method_spec)
    context = PublicContext.from_episode(episode.public_spec, 100.0, 0.4, 0.8)
    proposal, outcome = complete_receipt(method, episode, method_spec, context)
    assert proposal.action_budget_s == candidate().expected_cost_s
    assert not any(field.name.endswith("_ids") for field in fields(outcome))
    assert outcome.inside_frustum_count == 2
    assert outcome.semantic_depth_confirmed_count == 1
    realized = method.update_from_outcome(proposal, outcome)
    assert realized.confirmation_fraction == 1 / 16
    assert realized.frustum_exposure_fraction == 2 / 16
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


def test_candidate_learning_identity_binds_geometry_not_reusable_id() -> None:
    first = candidate("reused-label")
    renamed = replace(first, candidate_id="another-label")
    changed = replace(
        first,
        agent_route_pose_ids=(("different-0",), ("different-1",)),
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
        outcome = project_outcome(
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
        outcome = project_outcome(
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
        project_outcome(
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
        project_outcome(
            proposal,
            token,
            receipt,
            admissible_inside_ids=frozenset(),
        )
