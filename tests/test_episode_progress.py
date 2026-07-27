from __future__ import annotations

from dataclasses import asdict

import pytest

from md_qd_swarm.runtime.episode_progress import EpisodeProgressLedger


def _coverage(agent_cells):
    return {
        "visited_cells_by_agent": agent_cells,
        "reference_free_cells": [
            [x, y, z] for x in range(4) for y in range(4) for z in range(4)
        ],
    }


def test_episode_progress_counts_only_incremental_anonymous_confirmations() -> None:
    ledger = EpisodeProgressLedger(episode_budget_s=300.0, total_fleet_size=2)

    first = ledger.record_horizon(
        confirmed_track_ids={"a", "b"},
        coverage_evidence=_coverage([[[0, 0, 0]], [[1, 1, 1]]]),
        elapsed_s=20.0,
        active_agent_count=2,
        planned_horizon_count=10,
    )
    second = ledger.record_horizon(
        confirmed_track_ids={"a", "b", "c"},
        coverage_evidence=_coverage([[[0, 0, 0]], [[3, 3, 3]]]),
        elapsed_s=30.0,
        active_agent_count=1,
        planned_horizon_count=10,
    )
    third = ledger.record_horizon(
        confirmed_track_ids={"a", "b", "c"},
        coverage_evidence=_coverage([[[0, 0, 0]], [[3, 3, 3]]]),
        elapsed_s=10.0,
        active_agent_count=1,
        planned_horizon_count=10,
    )

    assert (first.new_confirmed_track_count, second.new_confirmed_track_count) == (2, 1)
    assert third.new_confirmed_track_count == 0
    assert second.duplicate_confirmed_track_count == 2
    assert third.public_progress.anonymous_confirmed_track_count == 3
    assert third.public_progress.active_fleet_fraction == 0.5
    assert third.public_progress.horizon_fraction == 0.3
    assert third.public_progress.elapsed_budget_fraction == 0.2
    assert third.public_progress.cumulative_duplicate_coverage_fraction > 0.0
    assert "confirmed_track_ids" not in asdict(third.public_progress)


def test_episode_progress_rejects_malformed_coverage_and_fleet_state() -> None:
    ledger = EpisodeProgressLedger(episode_budget_s=300.0, total_fleet_size=2)
    with pytest.raises(ValueError, match="active agent"):
        ledger.record_horizon(
            confirmed_track_ids=set(),
            coverage_evidence=_coverage([[[0, 0, 0]]]),
            elapsed_s=1.0,
            active_agent_count=3,
            planned_horizon_count=1,
        )
    with pytest.raises(ValueError, match="coverage evidence"):
        ledger.record_horizon(
            confirmed_track_ids=set(),
            coverage_evidence={},
            elapsed_s=1.0,
            active_agent_count=2,
            planned_horizon_count=1,
        )
