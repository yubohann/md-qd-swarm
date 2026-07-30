from __future__ import annotations

from aerocity_method.evaluation.rl_diagnostics import (
    RLDiagnosticEvidence,
    evaluate_rl_diagnostics,
)


def evidence(**changes) -> RLDiagnosticEvidence:
    values = dict(
        trained_returns=(4.0, 5.0, 6.0, 7.0),
        random_actor_returns=(1.0, 2.0, 3.0, 4.0),
        frozen_actor_returns=(2.0, 3.0, 4.0, 5.0),
        actor_off_returns=(1.5, 2.5, 3.5, 4.5),
        shuffled_label_returns=(2.5, 3.5, 4.5, 5.5),
        heldout_rank_correlation=0.6,
        checkpoint_action_match=1.0,
        actor_parameter_delta=0.1,
        critic_parameter_delta=0.2,
    )
    values.update(changes)
    return RLDiagnosticEvidence(**values)


def test_rl_diagnostics_require_all_controls_and_checkpoint_replay():
    assert evaluate_rl_diagnostics(evidence())["status"] == "PASS"


def test_unchanged_actor_is_attribution_unresolved_not_silently_accepted():
    report = evaluate_rl_diagnostics(evidence(actor_parameter_delta=0.0))
    assert report["status"] == "ATTRIBUTION_UNRESOLVED"
    assert "ACTOR_PARAMETERS_UNCHANGED" in report["reasons"]


def test_small_paired_sample_is_validity_not_ready():
    short = (3.0, 4.0)
    report = evaluate_rl_diagnostics(
        evidence(
            trained_returns=short,
            random_actor_returns=(1.0, 2.0),
            frozen_actor_returns=(1.0, 2.0),
            actor_off_returns=(1.0, 2.0),
            shuffled_label_returns=(1.0, 2.0),
        )
    )
    assert report["status"] == "VALIDITY_NOT_READY"
