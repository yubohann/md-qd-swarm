from __future__ import annotations

from dataclasses import replace

import pytest

from md_qd_swarm.contracts import EpisodeSpec, MethodSpec, ScenarioSpec
from md_qd_swarm.method.neural_selector import (
    CANDIDATE_FEATURE_DIM,
    CONTEXT_FEATURE_DIM,
    REALIZED_BEHAVIOR_DIM,
    SAFETY_COST_DIM,
    ReceiptGroundedNeuralSelector,
    encode_public_context,
    encode_route_candidate,
)
from md_qd_swarm.method.policy_contract import PublicRouteFeatures, bind_rb_sf_sac_policy_abi
from md_qd_swarm.method.qdr import PublicContext, RouteCandidate
from md_qd_swarm.method.rb_sf_sac import RBSFSACConfig
from md_qd_swarm.runtime.episode_progress import PublicSearchProgress
from md_qd_swarm.runtime.receipts import (
    LIFECYCLE,
    ReceiptBuilder,
    authorize_action,
    project_outcome,
)

DETECTOR_EVIDENCE = "d" * 64


def _specs(
    factor_arm: str = "Q1R1",
    *,
    replay_capacity: int = 4096,
    batch_size: int = 64,
):
    scenario = ScenarioSpec(
        "citylite",
        "layout",
        "overlay",
        "a" * 64,
        7,
        16,
        "dispersed",
        "medium",
        "balanced-3d",
        0,
        0.0,
        0.0,
    )
    episode = EpisodeSpec.from_scenario(
        scenario,
        fleet_size=2,
        agent_start_pose_ids=("start-a", "start-b"),
        recognition_range_m=10.0,
        camera_pitch_deg=15.0,
        time_budget_s=300.0,
        communication="delayed",
    )
    method = MethodSpec(episode.public_hash, "rb-sf-sac", factor_arm)
    if factor_arm.endswith("R1"):
        method = bind_rb_sf_sac_policy_abi(
            method,
            config=_config(),
            replay_capacity=replay_capacity,
            batch_size=batch_size,
        )
    return scenario, episode, method


def _candidate(index: int) -> RouteCandidate:
    return RouteCandidate(
        candidate_id=f"route-{index}",
        expected_cost_s=20.0,
        descriptor=((0.2, 0.2, 0.2), (0.7, 0.8, 0.3), (0.4, 0.4, 0.9))[index],
        agent_route_pose_ids=(
            (f"route-{index}-a0", f"route-{index}-a1"),
            (f"route-{index}-b0", f"route-{index}-b1"),
        ),
        agent_route_headings_deg=((0.0, 45.0), (180.0, 135.0)),
        agent_region_subtask_ids=(f"region-{index}-a", f"region-{index}-b"),
        agent_communication_pose_ids=(
            (f"route-{index}-a1",),
            (f"route-{index}-b1",),
        ),
    )


def _config() -> RBSFSACConfig:
    return RBSFSACConfig(
        context_dim=CONTEXT_FEATURE_DIM,
        candidate_dim=CANDIDATE_FEATURE_DIM,
        behavior_dim=REALIZED_BEHAVIOR_DIM,
        cost_dim=SAFETY_COST_DIM,
        hidden_dim=32,
        gamma=0.97,
        duration_unit_s=30.0,
        tau=0.05,
        learning_rate=3e-3,
        alpha_learning_rate=1e-3,
        initial_alpha=0.15,
        target_entropy_fraction=0.6,
        uncertainty_weight=0.0,
        behavior_preferences=(0.0, 0.0, 0.0, 0.0),
        cost_budgets=(1.0, 1.0, 1.0, 1.0, 1.0),
    )


def _outcome(
    episode,
    method,
    proposal,
    confirmed: int,
    *,
    new_confirmed: int | None = None,
    false_positive_count: int = 0,
):
    token = authorize_action(episode, method, proposal)
    builder = ReceiptBuilder(token, test_only_allow_direct_ids=True)
    for stage in LIFECYCLE:
        builder.advance(stage)
    target_ids = {f"anonymous-{index}" for index in range(confirmed)}
    receipt = builder.observe(
        target_ids,
        target_ids,
        10.0,
        false_positive_count=false_positive_count,
    ).build()
    return project_outcome(
        proposal,
        token,
        receipt,
        admissible_inside_ids=frozenset(target_ids),
        detector_track_count=confirmed,
        detector_confirmed_track_count=confirmed,
        detector_new_confirmed_track_count=(
            confirmed if new_confirmed is None else new_confirmed
        ),
        detector_evidence_sha256=DETECTOR_EVIDENCE,
    )


def test_public_feature_encoding_does_not_memorize_absolute_ids() -> None:
    _scenario, episode, _method = _specs()
    context = PublicContext.from_episode(episode.public_spec, 250.0, 0.6, 0.8)
    context_features = encode_public_context(context, episode.public_spec)
    assert len(context_features) == CONTEXT_FEATURE_DIM
    assert all(isinstance(value, float) for value in context_features)
    first = _candidate(0)
    renamed = replace(
        first,
        candidate_id="renamed",
        agent_route_pose_ids=(("x0", "x1"), ("y0", "y1")),
        agent_communication_pose_ids=(("x1",), ("y1",)),
    )
    assert encode_route_candidate(first, context) == encode_route_candidate(renamed, context)


def test_candidate_encoding_binds_public_geometry_without_encoding_candidate_id() -> None:
    _scenario, episode, _method = _specs()
    context = PublicContext.from_episode(episode.public_spec, 250.0, 0.6, 0.8)
    candidate = _candidate(0)
    features = PublicRouteFeatures(
        candidate_sha256=candidate.digest(),
        geometry_available=True,
        minimum_obstacle_clearance_fraction=0.6,
        minimum_inter_agent_clearance_fraction=0.8,
        communication_graph_connected=True,
        recomputed_cost_fraction=0.2,
        route_coordinate_mean=(0.25, 0.5, 0.75),
        route_coordinate_std=(0.1, 0.2, 0.3),
        route_spatial_histogram=(0.5, 0.5, *(0.0,) * 62),
        route_altitude_histogram=(0.0, 0.5, 0.5, 0.0),
        frontier_information_fraction=0.7,
    )

    encoded = encode_route_candidate(candidate, context, features)
    hold_encoded = encode_route_candidate(
        candidate,
        context,
        replace(features, hold_agent_fraction=0.5),
    )

    assert len(encoded) == CANDIDATE_FEATURE_DIM
    assert encoded[-85:-2] == features.vector()
    assert hold_encoded[4] == encoded[4] * 0.5
    with pytest.raises(ValueError, match="another candidate"):
        encode_route_candidate(_candidate(1), context, features)


def test_neural_selector_rejects_r0_and_unadmitted_deployment() -> None:
    _scenario, episode, r0 = _specs("Q1R0")
    with pytest.raises(ValueError, match="R0"):
        ReceiptGroundedNeuralSelector(episode.public_spec, r0, config=_config())

    _scenario, episode, r1 = _specs("Q1R1")
    selector = ReceiptGroundedNeuralSelector(episode.public_spec, r1, config=_config())
    context = PublicContext.from_episode(episode.public_spec, 250.0, 0.6, 0.8)
    with pytest.raises(ValueError, match="not admitted"):
        selector.propose(context, tuple(_candidate(index) for index in range(3)))


def test_native_style_receipts_change_the_next_applied_route() -> None:
    _scenario, episode, method = _specs(replay_capacity=256, batch_size=8)
    selector = ReceiptGroundedNeuralSelector(
        episode.public_spec,
        method,
        config=_config(),
        seed=19,
        replay_capacity=256,
        batch_size=8,
    )
    context = PublicContext.from_episode(episode.public_spec, 250.0, 0.6, 0.8)
    candidates = tuple(_candidate(index) for index in range(3))
    before = selector.action_probabilities(context, candidates)
    reward_by_route = {"route-0": 0, "route-1": 4, "route-2": 1}
    last_outcome = None
    for _ in range(180):
        proposal = selector.propose(context, candidates, training=True)
        route_id = (
            proposal.action_id.rsplit("-", 2)[-2] + "-" + proposal.action_id.rsplit("-", 1)[-1]
        )
        outcome = _outcome(episode, method, proposal, reward_by_route[route_id])
        last_outcome = outcome
        diagnostics = selector.update_from_outcome(proposal, outcome)
        assert diagnostics["critic_gradient_norm"] >= 0.0

    selector.set_admission(True, reason="toy-native-style-held-out-pass")
    proposal = selector.propose(context, candidates, deterministic=True)
    assert proposal.agent_route_pose_ids == candidates[1].agent_route_pose_ids
    after = selector.action_probabilities(context, candidates)
    assert after[1] > 0.75
    assert after[1] > before[1] + 0.30
    assert last_outcome is not None
    assert selector._replay[-1].receipt_sha256 == last_outcome.receipt_sha256


def test_reward_uses_incremental_confirmation_and_penalizes_false_positives() -> None:
    _scenario, episode, method = _specs()
    selector = ReceiptGroundedNeuralSelector(episode.public_spec, method, config=_config())
    context = PublicContext.from_episode(episode.public_spec, 250.0, 0.6, 0.8)
    candidate = (_candidate(0),)

    repeated_proposal = selector.propose(context, candidate, training=True)
    repeated = _outcome(episode, method, repeated_proposal, 4, new_confirmed=0)
    selector.update_from_outcome(repeated_proposal, repeated)
    new_proposal = selector.propose(context, candidate, training=True)
    newly_confirmed = _outcome(episode, method, new_proposal, 1, new_confirmed=1)
    selector.update_from_outcome(new_proposal, newly_confirmed)
    false_positive_proposal = selector.propose(context, candidate, training=True)
    false_positive = _outcome(
        episode,
        method,
        false_positive_proposal,
        1,
        new_confirmed=1,
        false_positive_count=1,
    )
    assert selector._reward(newly_confirmed) > selector._reward(repeated)
    assert selector._reward(false_positive) < selector._reward(newly_confirmed)


def test_public_context_encodes_cumulative_progress_without_target_ids() -> None:
    _scenario, episode, _method = _specs()
    progress = PublicSearchProgress(
        visited_spatial_histogram=(1.0, 0.0, 1.0, *(0.0,) * 61),
        visited_altitude_histogram=(1.0, 1.0, 0.0, 0.0),
        cumulative_spatial_coverage_fraction=0.25,
        cumulative_vertical_coverage_fraction=0.5,
        cumulative_duplicate_coverage_fraction=0.2,
        anonymous_confirmed_track_count=3,
        active_fleet_fraction=0.5,
        horizon_fraction=0.2,
        elapsed_budget_fraction=0.3,
    )
    context = PublicContext.from_episode(
        episode.public_spec,
        210.0,
        0.4,
        0.8,
        search_progress=progress,
    )
    encoded = encode_public_context(context, episode.public_spec)

    assert len(encoded) == CONTEXT_FEATURE_DIM
    assert encoded[-7:] == pytest.approx((0.25, 0.5, 0.2, 3 / 64, 0.5, 0.2, 0.3))
    assert not hasattr(context, "confirmed_track_ids")


def test_realized_archive_changes_q1_policy_inputs_and_q0_is_isolated() -> None:
    _scenario, episode, q1_method = _specs("Q1R1")
    _scenario, _episode, q0_method = _specs("Q0R1")
    context = PublicContext.from_episode(episode.public_spec, 250.0, 0.6, 0.8)
    candidate = _candidate(0)
    q1 = ReceiptGroundedNeuralSelector(episode.public_spec, q1_method, config=_config())
    q0 = ReceiptGroundedNeuralSelector(episode.public_spec, q0_method, config=_config())

    assert q1.realized_archive_features(candidate) == (1.0, 0.0)
    assert q0.realized_archive_features(candidate) == (0.0, 0.0)
    proposal = q1.propose(context, (candidate,), training=True)
    outcome = _outcome(episode, q1_method, proposal, confirmed=1, new_confirmed=1)
    q1.update_from_outcome(proposal, outcome)

    assert q1.realized_archive_occupancy == 1
    assert q1.realized_archive_features(candidate)[0] < 1.0
    # One receipt can request complementary exploration, but cannot become a
    # high-confidence elite through the old best-quality shortcut.
    assert q1.realized_archive_features(candidate)[1] == 0.0
    feedback = q1.realized_archive_feedback(context)
    assert len(feedback) == 1
    assert feedback[0].mode == "explore-complement"
    assert feedback[0].support_count == 1

    second_proposal = q1.propose(context, (candidate,), training=True)
    second_outcome = _outcome(
        episode, q1_method, second_proposal, confirmed=1, new_confirmed=1
    )
    q1.update_from_outcome(second_proposal, second_outcome)
    trusted_feedback = q1.realized_archive_feedback(context)
    assert trusted_feedback[0].mode == "exploit"
    assert q1.realized_archive_features(candidate, context)[1] > 0.5
    q0_proposal = q0.propose(context, (candidate,), training=True)
    q0_outcome = _outcome(episode, q0_method, q0_proposal, confirmed=1, new_confirmed=1)
    q0.update_from_outcome(q0_proposal, q0_outcome)
    assert q0.realized_archive_occupancy == 0
    assert q0.realized_archive_features(candidate) == (0.0, 0.0)


def test_checkpoint_round_trip_binds_parent_data_replay_and_training_state(tmp_path) -> None:
    _scenario, episode, method = _specs(replay_capacity=32, batch_size=4)
    selector = ReceiptGroundedNeuralSelector(
        episode.public_spec,
        method,
        config=_config(),
        seed=29,
        replay_capacity=32,
        batch_size=4,
    )
    context = PublicContext.from_episode(episode.public_spec, 250.0, 0.6, 0.8)
    candidates = tuple(_candidate(index) for index in range(3))
    for _ in range(6):
        proposal = selector.propose(context, candidates, training=True)
        outcome = _outcome(episode, method, proposal, confirmed=1, new_confirmed=1)
        selector.update_from_outcome(proposal, outcome)

    parent_hash = "c" * 64
    data_hash = "e" * 64
    checkpoint = tmp_path / "selector.pt"
    checkpoint_hash = selector.save_checkpoint(
        checkpoint,
        parent_checkpoint_sha256=parent_hash,
        data_manifest_sha256=data_hash,
    )
    restored = ReceiptGroundedNeuralSelector(
        episode.public_spec,
        method,
        config=_config(),
        seed=999,
        replay_capacity=32,
        batch_size=4,
    )
    restored.load_checkpoint(
        checkpoint,
        expected_checkpoint_sha256=checkpoint_hash,
        expected_parent_checkpoint_sha256=parent_hash,
        expected_data_manifest_sha256=data_hash,
    )
    assert not restored.admitted
    assert restored.core.update_count == selector.core.update_count
    assert len(restored._replay) == len(selector._replay)
    assert restored.core.action_probabilities(
        encode_public_context(context, episode.public_spec),
        tuple(encode_route_candidate(item, context) for item in candidates),
        (True, True, True),
    ) == pytest.approx(
        selector.core.action_probabilities(
            encode_public_context(context, episode.public_spec),
            tuple(encode_route_candidate(item, context) for item in candidates),
            (True, True, True),
        )
    )
    with pytest.raises(ValueError, match="digest"):
        restored.load_checkpoint(
            checkpoint,
            expected_checkpoint_sha256="f" * 64,
            expected_parent_checkpoint_sha256=parent_hash,
            expected_data_manifest_sha256=data_hash,
        )
    with pytest.raises(ValueError, match="parent lineage"):
        restored.load_checkpoint(
            checkpoint,
            expected_checkpoint_sha256=checkpoint_hash,
            expected_parent_checkpoint_sha256="a" * 64,
            expected_data_manifest_sha256=data_hash,
        )
    with pytest.raises(ValueError, match="data manifest"):
        restored.load_checkpoint(
            checkpoint,
            expected_checkpoint_sha256=checkpoint_hash,
            expected_parent_checkpoint_sha256=parent_hash,
            expected_data_manifest_sha256="a" * 64,
        )


def test_checkpoint_loads_across_episode_with_same_policy_abi(tmp_path) -> None:
    scenario, episode, method = _specs(replay_capacity=32, batch_size=4)
    selector = ReceiptGroundedNeuralSelector(
        episode.public_spec,
        method,
        config=_config(),
        replay_capacity=32,
        batch_size=4,
    )
    checkpoint = tmp_path / "cross-episode.pt"
    checkpoint_hash = selector.save_checkpoint(
        checkpoint,
        parent_checkpoint_sha256=None,
        data_manifest_sha256="d" * 64,
    )
    other_episode = EpisodeSpec.from_scenario(
        scenario,
        fleet_size=2,
        agent_start_pose_ids=("start-c", "start-d"),
        recognition_range_m=10.0,
        camera_pitch_deg=15.0,
        time_budget_s=300.0,
        communication="delayed",
    )
    other_method = bind_rb_sf_sac_policy_abi(
        MethodSpec(other_episode.public_hash, "rb-sf-sac", "Q1R1"),
        config=_config(),
        replay_capacity=32,
        batch_size=4,
    )
    assert other_method.method_hash != method.method_hash
    assert other_method.policy_abi_sha256 == method.policy_abi_sha256
    restored = ReceiptGroundedNeuralSelector(
        other_episode.public_spec,
        other_method,
        config=_config(),
        replay_capacity=32,
        batch_size=4,
    )
    restored.load_checkpoint(
        checkpoint,
        expected_checkpoint_sha256=checkpoint_hash,
        expected_parent_checkpoint_sha256=None,
        expected_data_manifest_sha256="d" * 64,
    )
    assert not restored.admitted


def test_selector_rejects_neural_config_not_bound_by_method_identity() -> None:
    _scenario, episode, method = _specs()
    changed = replace(_config(), learning_rate=1e-3)
    with pytest.raises(ValueError, match="policy ABI"):
        ReceiptGroundedNeuralSelector(episode.public_spec, method, config=changed)
