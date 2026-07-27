from __future__ import annotations

from md_qd_swarm.contracts import EpisodeSpec, MethodSpec, ScenarioSpec
from md_qd_swarm.method.neural_selector import ReceiptGroundedNeuralSelector
from md_qd_swarm.method.policy_contract import bind_rb_sf_sac_policy_abi
from md_qd_swarm.method.process_boundary import (
    build_public_method_request,
    build_public_rl_probe,
    build_public_update_request,
)
from md_qd_swarm.method.qdr import PublicContext, RouteCandidate
from md_qd_swarm.method.rl_probe import (
    config_from_public_rl_probe,
    replay_from_public_rl_probe,
    run_public_rl_probe_case,
)
from md_qd_swarm.runtime.receipts import PublicActionOutcome


def _probe():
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
        fleet_size=1,
        agent_start_pose_ids=("start",),
        recognition_range_m=10.0,
        camera_pitch_deg=15.0,
        time_budget_s=300.0,
        communication="delayed",
    )
    method = bind_rb_sf_sac_policy_abi(
        MethodSpec(episode.public_hash, "rb-sf-sac", "Q1R1")
    )
    context = PublicContext.from_episode(episode.public_spec, 250.0, 0.6, 1.0)
    candidates = tuple(
        RouteCandidate(
            candidate_id=f"route-{index}",
            expected_cost_s=20.0 + index,
            descriptor=(0.2 + 0.2 * index, 0.3, 0.4),
            agent_route_pose_ids=((f"p{index}", "start"),),
            agent_route_headings_deg=((45.0, 0.0),),
            agent_region_subtask_ids=(f"region-{index}",),
            agent_communication_pose_ids=(("start",),),
        )
        for index in range(3)
    )
    request = build_public_method_request(
        episode=episode.public_spec,
        method=method,
        context=context,
        candidates=candidates,
        legal_mask=(True, True, True),
        policy_seed=17,
        admission_sha256="b" * 64,
    )
    selector = ReceiptGroundedNeuralSelector(episode.public_spec, method, seed=17)
    proposal = selector.propose(context, candidates, deterministic=True, training=True)
    outcome = PublicActionOutcome(
        episode_public_hash=proposal.episode_public_hash,
        method_hash=proposal.method_hash,
        proposal_digest=proposal.digest(),
        action_token_sha256="a" * 64,
        receipt_sha256="b" * 64,
        detector_track_count=1,
        detector_confirmed_track_count=1,
        detector_new_confirmed_track_count=1,
        detector_evidence_sha256="c" * 64,
        false_positive_penalty=0.0,
        elapsed_s=20.0,
        communication_bytes=100,
        communication_latency_ms=20.0,
        communication_packet_loss_rate=0.0,
        map_staleness_s=0.1,
        realized_spatial_coverage_fraction=0.6,
        realized_vertical_coverage_fraction=0.7,
        realized_descriptor_evidence_hash="d" * 64,
        realized_descriptor_sample_count=20,
        realized_descriptor_source="test-fixture",
        realized_descriptor=(0.6, 0.7, 0.8),
    )
    update = build_public_update_request(
        selection_request=request,
        proposal=proposal,
        outcome=outcome,
        child_checkpoint_filename="child.pt",
        terminal=False,
        next_context=context,
        next_candidates=candidates,
        next_legal_mask=(True, False, True),
    )
    return build_public_rl_probe(update)


def test_public_rl_probe_rebuilds_and_replays_deterministically() -> None:
    probe = _probe()
    config = config_from_public_rl_probe(probe)
    replay = replay_from_public_rl_probe(probe, config)
    assert replay.transition.action_mask == (True, True, True)
    assert replay.evaluation_mask == (True, False, True)
    first = run_public_rl_probe_case(probe, config, seed=17, update_steps=2)
    second = run_public_rl_probe_case(probe, config, seed=17, update_steps=2)
    assert first == second
    assert first["legal_action_count"] == 2
    assert first["policy_total_variation_distance"] >= 0.0
