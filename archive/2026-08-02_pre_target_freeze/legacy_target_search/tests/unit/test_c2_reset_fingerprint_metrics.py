# ruff: noqa: E402

from __future__ import annotations

import sys
from pathlib import Path

HELPERS = Path(__file__).resolve().parents[2] / "scripts" / "external_smoke_helpers"
sys.path.insert(0, str(HELPERS))

from c2_reset_fingerprint_metrics import TeamResetLedger


def _fill(ledger: TeamResetLedger, offset: float = 0.0) -> None:
    for agent_id, x in ((1, 5.0), (2, 3.0)):
        ledger.record_odometry(agent_id, (x + offset, 1.0, 1.0, 0.0, 0.0, 0.0))
        ledger.record_sensor_pose(agent_id, (x + offset, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0))


def test_reset_fingerprint_is_ready_and_order_independent():
    first = TeamResetLedger(((5.0, 1.0, 1.0), (3.0, 1.0, 1.0)), 0.2, 0.1)
    second = TeamResetLedger(((5.0, 1.0, 1.0), (3.0, 1.0, 1.0)), 0.2, 0.1)
    _fill(first)
    _fill(second, 0.04)
    assert first.summary()["all_agents_ready"] is True
    assert second.summary()["all_agents_ready"] is True
    assert first.summary()["reset_fingerprint"] == second.summary()["reset_fingerprint"]


def test_reset_fingerprint_stays_not_ready_when_start_is_not_witnessed():
    ledger = TeamResetLedger(((5.0, 1.0, 1.0),), 0.2, 0.1)
    ledger.record_odometry(1, (6.0, 1.0, 1.0, 0.0, 0.0, 0.0))
    ledger.record_sensor_pose(1, (6.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    summary = ledger.summary()
    assert summary["all_agents_ready"] is False
    assert summary["reset_fingerprint"] is None
