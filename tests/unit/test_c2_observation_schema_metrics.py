# ruff: noqa: E402

from __future__ import annotations

import sys
from pathlib import Path

import pytest

HELPERS = Path(__file__).resolve().parents[2] / "scripts" / "external_smoke_helpers"
sys.path.insert(0, str(HELPERS))

from c2_observation_schema_metrics import TeamObservationLedger


def test_observation_ledger_requires_all_public_streams_and_unique_source_ids():
    ledger = TeamObservationLedger(range(1, 3))
    ledger.record_odometry(1)
    ledger.record_sensor_pose(1)
    ledger.record_geometry_cloud(1, "obs-1", 12)
    ledger.record_odometry(2)
    ledger.record_sensor_pose(2)
    ledger.record_geometry_cloud(2, "obs-2", 8)
    summary = ledger.summary()
    assert summary["all_agents_ready"] is True
    assert summary["agents"]["1"]["unique_source_observation_ids"] == 1


def test_empty_cloud_cannot_witness_a_source_observation():
    ledger = TeamObservationLedger(range(1, 2))
    ledger.record_odometry(1)
    ledger.record_sensor_pose(1)
    ledger.record_geometry_cloud(1, "empty", 0)
    assert ledger.summary()["all_agents_ready"] is False


def test_observation_ledger_rejects_bad_agent_and_point_count():
    ledger = TeamObservationLedger(range(1, 2))
    with pytest.raises(ValueError, match="unknown agent_id"):
        ledger.record_odometry(2)
    with pytest.raises(ValueError, match="point_count"):
        ledger.record_geometry_cloud(1, "bad", -1)
