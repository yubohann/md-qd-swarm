from __future__ import annotations

import hashlib
from dataclasses import fields

import pytest

from md_qd_swarm.contracts import EpisodeSpec, MethodSpec, ScenarioSpec
from md_qd_swarm.method.qdr import PublicContext
from md_qd_swarm.runtime.candidate_admission import admit_candidate_pool
from md_qd_swarm.runtime.probabilistic_frontier import (
    BASELINE_ID,
    FrontierViewpoint,
    PublicFrontierBelief,
    _normalised_position,
    bind_dpgmm_comparator_receipt,
    frontier_decision_proposal,
    generate_dpgmm_frontier_decision,
)
from md_qd_swarm.runtime.receipts import (
    LIFECYCLE,
    ReceiptBuilder,
    authorize_action,
    project_outcome,
)
from md_qd_swarm.scene.catalogue import default_citylite_catalogue


def _episode(fleet_size: int = 1):
    catalogue = default_citylite_catalogue()
    scenario = ScenarioSpec(
        catalogue.scene_id,
        catalogue.layout_hash,
        catalogue.overlay_hash,
        catalogue.content_hash,
        2001,
        32,
        "mixed",
        "medium",
        "balanced-3d",
        4,
        4.0,
        0.5,
    )
    poses = catalogue.legal_viewposes()
    starts = tuple(
        poses[round(index * (len(poses) - 1) / max(1, fleet_size - 1))].pose_id
        for index in range(fleet_size)
    )
    episode = EpisodeSpec.from_scenario(
        scenario,
        fleet_size=fleet_size,
        agent_start_pose_ids=starts,
        recognition_range_m=10.0,
        camera_pitch_deg=15.0,
        time_budget_s=300.0,
        communication="full",
    )
    return catalogue, episode


def _belief(catalogue, *, hot_pose_id: str | None = None) -> PublicFrontierBelief:
    return PublicFrontierBelief(
        hashlib.sha256(b"public-occupancy-belief").hexdigest(),
        3.0,
        tuple(
            FrontierViewpoint(
                pose.pose_id,
                1_000_000.0 if pose.pose_id == hot_pose_id else 1.0,
            )
            for pose in catalogue.legal_viewposes()
        ),
    )


def test_dpgmm_frontier_input_is_target_free_and_uses_true_3d_coordinates() -> None:
    forbidden = {"target_id", "target_count", "target_coordinates", "n2_route", "witness_map"}
    assert forbidden.isdisjoint(field.name for field in fields(FrontierViewpoint))
    assert forbidden.isdisjoint(field.name for field in fields(PublicFrontierBelief))

    catalogue, _episode_spec = _episode()
    low = _normalised_position(catalogue, "site-0-vp-0-0")
    high = _normalised_position(catalogue, "site-0-vp-3-0")
    assert low[:2] == pytest.approx(high[:2])
    assert low[2] != high[2]


def test_dpgmm_frontier_policy_is_deterministic_and_responds_to_information_gain() -> None:
    catalogue, episode = _episode()
    baseline = generate_dpgmm_frontier_decision(
        episode=episode.public_spec,
        catalogue=catalogue,
        belief=_belief(catalogue),
        seed=9,
        candidate_budget=32,
    )
    repeated = generate_dpgmm_frontier_decision(
        episode=episode.public_spec,
        catalogue=catalogue,
        belief=_belief(catalogue),
        seed=9,
        candidate_budget=32,
    )
    assert baseline.digest == repeated.digest
    assert baseline.candidate_report.attempt_count <= baseline.candidate_report.maximum_attempts
    assert len(baseline.candidate_report.candidates) == 32

    promoted_pose = baseline.candidate_report.candidates[0].route_pose_ids[0]
    promoted = generate_dpgmm_frontier_decision(
        episode=episode.public_spec,
        catalogue=catalogue,
        belief=_belief(catalogue, hot_pose_id=promoted_pose),
        seed=9,
        candidate_budget=32,
    )
    assert promoted.priority_evidence_sha256 != baseline.priority_evidence_sha256
    assert promoted_pose in promoted.selected_candidate.route_pose_ids
    assert promoted.selected_candidate.digest() != baseline.selected_candidate.digest()


def test_dpgmm_comparator_uses_common_admission_token_and_receipt_chain() -> None:
    catalogue, episode = _episode()
    decision = generate_dpgmm_frontier_decision(
        episode=episode.public_spec,
        catalogue=catalogue,
        belief=_belief(catalogue),
        seed=17,
        candidate_budget=8,
    )
    method = MethodSpec(
        episode.public_hash,
        BASELINE_ID,
        "Q0R0",
        candidate_budget=8,
        cooperation_requirement="diagnostic-only",
    )
    context = PublicContext.from_episode(
        episode.public_spec,
        episode.time_budget_s,
        belief_entropy=1.0,
        safety_margin=1.0,
    )
    admitted, records = admit_candidate_pool(
        episode=episode,
        method=method,
        context=context,
        candidates=decision.candidate_report.candidates,
        catalogue=catalogue,
    )
    assert decision.selected_candidate in admitted
    assert all(record.action.admitted for record in records)

    proposal = frontier_decision_proposal(
        decision=decision,
        episode=episode,
        method=method,
        context=context,
    )
    token = authorize_action(episode, method, proposal)
    builder = ReceiptBuilder(token, test_only_allow_direct_ids=True)
    for stage in LIFECYCLE:
        builder.advance(stage)
    receipt = builder.observe(
        set(),
        set(),
        elapsed_s=min(proposal.action_budget_s, 30.0),
    ).build()
    outcome = project_outcome(
        proposal,
        token,
        receipt,
        admissible_inside_ids=frozenset(),
        detector_track_count=0,
        detector_confirmed_track_count=0,
        detector_new_confirmed_track_count=0,
        detector_evidence_sha256=hashlib.sha256(b"detector-evidence").hexdigest(),
    )
    comparator_receipt = bind_dpgmm_comparator_receipt(
        decision=decision,
        proposal=proposal,
        outcome=outcome,
    )
    assert comparator_receipt.candidate_budget == method.candidate_budget
    assert comparator_receipt.action_receipt_sha256 == receipt.digest()
    assert comparator_receipt.native_claim_eligible is False
    assert len(comparator_receipt.digest) == 64
