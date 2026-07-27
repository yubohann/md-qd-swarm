from __future__ import annotations

import pytest

from md_qd_swarm.runtime.receipts import LIFECYCLE, ActionReceipt
from md_qd_swarm.runtime.rolling_horizon import (
    aggregate_episode_receipts,
    decide_rolling_horizon,
)

SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64


def test_prefix_limit_is_explicitly_nonterminal_and_cannot_claim_performance() -> None:
    decision = decide_rolling_horizon(
        time_budget_s=300.0,
        cumulative_elapsed_s=52.3,
        cumulative_confirmed_count=3,
        formal_n2_count=None,
        hard_safety_failed=False,
        legal_next_action_available=True,
        executed_horizon_count=2,
        diagnostic_horizon_limit=2,
    )

    assert not decision.should_continue
    assert not decision.terminal
    assert not decision.task_completed
    assert decision.terminal_reason == "diagnostic_horizon_limit"
    assert decision.remaining_budget_s == pytest.approx(247.7)
    assert not decision.performance_claim_admitted


def test_full_episode_continues_past_two_horizons_when_budget_and_routes_remain() -> None:
    decision = decide_rolling_horizon(
        time_budget_s=300.0,
        cumulative_elapsed_s=52.3,
        cumulative_confirmed_count=3,
        formal_n2_count=None,
        hard_safety_failed=False,
        legal_next_action_available=True,
        executed_horizon_count=2,
    )
    assert decision.should_continue
    assert decision.terminal_reason is None


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    (
        ({"cumulative_elapsed_s": 300.0}, "time_budget_exhausted"),
        ({"hard_safety_failed": True}, "hard_safety_failure"),
        ({"legal_next_action_available": False}, "no_legal_candidate"),
        ({"formal_n2_count": 3}, "formal_n2_reached"),
    ),
)
def test_rolling_horizon_declares_only_auditable_stop_reasons(kwargs, reason) -> None:
    values = {
        "time_budget_s": 300.0,
        "cumulative_elapsed_s": 20.0,
        "cumulative_confirmed_count": 3,
        "formal_n2_count": None,
        "hard_safety_failed": False,
        "legal_next_action_available": True,
        "executed_horizon_count": 1,
    }
    values.update(kwargs)
    decision = decide_rolling_horizon(**values)
    assert not decision.should_continue
    assert decision.terminal
    assert decision.terminal_reason == reason


def test_episode_receipt_binds_all_horizons_and_cumulative_n4_n5() -> None:
    receipts = (
        ActionReceipt(
            SHA_A,
            SHA_B,
            LIFECYCLE,
            inside_frustum_ids=frozenset({"target-a", "target-b"}),
            semantic_depth_confirmed_ids=frozenset({"target-a"}),
            elapsed_s=12.0,
            energy_j=2.0,
        ),
        ActionReceipt(
            SHA_A,
            SHA_C,
            LIFECYCLE,
            inside_frustum_ids=frozenset({"target-a", "target-b", "target-c"}),
            semantic_depth_confirmed_ids=frozenset({"target-a", "target-c"}),
            elapsed_s=15.0,
            energy_j=3.0,
        ),
    )
    decision = decide_rolling_horizon(
        time_budget_s=27.0,
        cumulative_elapsed_s=27.0,
        cumulative_confirmed_count=2,
        formal_n2_count=None,
        hard_safety_failed=False,
        legal_next_action_available=True,
        executed_horizon_count=2,
    )

    aggregate = aggregate_episode_receipts(receipts, decision)

    assert aggregate.action_token_sha256 == (SHA_B, SHA_C)
    assert aggregate.cumulative_inside_frustum_ids == {
        "target-a",
        "target-b",
        "target-c",
    }
    assert aggregate.cumulative_confirmed_ids == {"target-a", "target-c"}
    assert aggregate.cumulative_elapsed_s == 27.0
    assert aggregate.cumulative_energy_j == 5.0
    assert aggregate.terminal_reason == "time_budget_exhausted"
    assert len(aggregate.digest) == 64


def test_episode_receipt_rejects_repeated_action_token() -> None:
    repeated = ActionReceipt(SHA_A, SHA_B, LIFECYCLE)
    decision = decide_rolling_horizon(
        time_budget_s=1.0,
        cumulative_elapsed_s=1.0,
        cumulative_confirmed_count=0,
        formal_n2_count=None,
        hard_safety_failed=False,
        legal_next_action_available=False,
        executed_horizon_count=2,
    )
    with pytest.raises(ValueError, match="repeats"):
        aggregate_episode_receipts((repeated, repeated), decision)
