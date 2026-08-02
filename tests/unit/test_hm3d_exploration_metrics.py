from __future__ import annotations

import pytest

from aerocity_method.contracts.exploration import (
    AgentExecutionOutcome,
    AgentExplorationPlan,
    ExplorationExecutionReceipt,
    TeamExplorationCandidate,
)
from aerocity_method.contracts.io import canonical_sha256
from aerocity_method.evaluation.hm3d_exploration import (
    assemble_episode_ledger,
    build_decision_record,
    candidate_set_hash,
)
from aerocity_method.evaluation.hm3d_exploration_metrics import (
    ExplorationMetricSample,
    SceneMacroAggregate,
    score_exploration_episode,
)


def _samples() -> tuple[ExplorationMetricSample, ...]:
    return (
        ExplorationMetricSample(0.0, 0.0, 10.0, 0.0),
        ExplorationMetricSample(5.0, 5.0, 10.0, 5.5, hallucinated_free_volume_m3=0.5),
        ExplorationMetricSample(10.0, 9.0, 10.0, 9.2, hallucinated_free_volume_m3=0.2),
    )


def test_exploration_metrics_score_auc_t90_and_map_correctness():
    report = score_exploration_episode(
        episode_id="episode0",
        samples=_samples(),
        horizon_s=10.0,
        collision_count=1,
        energy_j=12.0,
        delivered_messages=3,
        attempted_messages=4,
    )
    assert report.explored_free_flight_volume_auc_time == pytest.approx(0.475)
    assert report.final_coverage_at_budget == pytest.approx(0.9)
    assert report.success_at_90_coverage is True
    assert report.t90_s == 10.0
    assert report.communication_delivery_ratio == pytest.approx(0.75)
    assert report.report_hash == report.to_dict()["report_hash"]


def test_exploration_metrics_keep_right_censored_t90_in_denominator():
    report = score_exploration_episode(
        episode_id="episode0",
        samples=_samples()[:-1],
        horizon_s=10.0,
    )
    assert report.success_at_90_coverage is False
    assert report.t90_s is None
    assert report.t90_right_censored is True


def test_episode_ledger_binds_selected_candidate_to_receipt():
    belief_hash = canonical_sha256({"belief": 1})
    candidate = TeamExplorationCandidate(
        candidate_id="candidate0",
        context_sha256=canonical_sha256({"context": 1}),
        belief_version_sha256s=(belief_hash,),
        agent_plans=(
            AgentExplorationPlan(
                "uav0",
                "explore",
                ((0.0, 0.0, 1.0), (1.0, 0.0, 1.0)),
                1.0,
                2.0,
                0.1,
                1.0,
                frontier_id="frontier0",
            ),
        ),
        planned_descriptor=(0.0, 1.0),
        feasible=True,
    )
    receipt = ExplorationExecutionReceipt(
        receipt_id="receipt0",
        episode_id="episode0",
        decision_id="decision0",
        candidate_sha256=candidate.digest,
        started_timestamp_s=0.0,
        ended_timestamp_s=1.0,
        agent_outcomes=(
            AgentExecutionOutcome(
                "uav0",
                ((0.0, 0.0, 1.0), (1.0, 0.0, 1.0)),
                1.0,
                1.0,
                0,
                0,
                False,
            ),
        ),
        observation_ids=("obs0",),
        delivered_message_ids=(),
        observed_free_delta=2,
        observed_occupied_delta=0,
        realised_descriptor=(0.0, 1.0),
    )
    record = build_decision_record(
        decision_id="decision0",
        candidate_set=(candidate,),
        selected_candidate=candidate,
        receipt=receipt,
    )
    ledger = assemble_episode_ledger(
        episode_id="episode0",
        scene_id="scene0",
        horizon_s=10.0,
        decisions=(record,),
        samples=_samples(),
        collision_count=0,
        energy_j=1.0,
    )
    assert record.candidate_set_sha256 == candidate_set_hash((candidate,))
    assert ledger.status == "TASK_VALID"
    assert ledger.ledger_hash == ledger.to_dict()["ledger_hash"]


def test_episode_ledger_rejects_receipt_for_unselected_candidate():
    candidate = TeamExplorationCandidate(
        candidate_id="candidate0",
        context_sha256=canonical_sha256({"context": 1}),
        belief_version_sha256s=(canonical_sha256({"belief": 1}),),
        agent_plans=(
            AgentExplorationPlan(
                "uav0",
                "explore",
                ((0.0, 0.0, 1.0), (1.0, 0.0, 1.0)),
                1.0,
                2.0,
                0.1,
                1.0,
                frontier_id="frontier0",
            ),
        ),
        planned_descriptor=(0.0, 1.0),
        feasible=True,
    )
    bad_receipt = ExplorationExecutionReceipt(
        receipt_id="receipt0",
        episode_id="episode0",
        decision_id="decision0",
        candidate_sha256=canonical_sha256({"other": 1}),
        started_timestamp_s=0.0,
        ended_timestamp_s=1.0,
        agent_outcomes=(
            AgentExecutionOutcome(
                "uav0",
                ((0.0, 0.0, 1.0), (1.0, 0.0, 1.0)),
                1.0,
                1.0,
                0,
                0,
                False,
            ),
        ),
        observation_ids=("obs0",),
        delivered_message_ids=(),
        observed_free_delta=2,
        observed_occupied_delta=0,
        realised_descriptor=(0.0, 1.0),
    )
    with pytest.raises(ValueError, match="receipt candidate hash"):
        build_decision_record(
            decision_id="decision0",
            candidate_set=(candidate,),
            selected_candidate=candidate,
            receipt=bad_receipt,
        )


def test_scene_macro_aggregate_reports_worst_decile_and_censor_count():
    reports = (
        score_exploration_episode(episode_id="episode0", samples=_samples(), horizon_s=10.0),
        score_exploration_episode(episode_id="episode1", samples=_samples()[:-1], horizon_s=10.0),
    )
    aggregate = SceneMacroAggregate("method0", reports).to_dict()
    assert aggregate["episode_count"] == 2
    assert aggregate["right_censored_t90_count"] == 1
