from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


def _module():
    root = Path(__file__).resolve().parents[2]
    path = root / "scripts" / "external_smoke_helpers" / "c2_velocity_evidence.py"
    spec = importlib.util.spec_from_file_location("c2_velocity_evidence", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_component_limit_does_not_reject_legal_diagonal_velocity():
    evidence = _module().VelocityEvidence(2.0)
    for index in range(100):
        evidence.add(2.0, 2.0, 2.0, index * 0.01)
    summary = evidence.summary()
    assert summary["maximum_vector_speed_mps"] == pytest.approx(3.464102)
    assert not summary["emergency_vector_speed"]
    assert not summary["sustained_component_overspeed"]


def test_sustained_component_overspeed_fails_even_below_emergency_norm():
    evidence = _module().VelocityEvidence(2.0)
    for index in range(100):
        evidence.add(3.5, 0.0, 0.0, index * 0.01)
    summary = evidence.summary()
    assert not summary["emergency_vector_speed"]
    assert summary["sustained_component_overspeed"]
    assert summary["hard_component_exceedance_ratio"] == pytest.approx(1.0)


def test_single_impossible_vector_spike_trips_emergency_only():
    evidence = _module().VelocityEvidence(2.0)
    for index in range(99):
        evidence.add(1.0, 1.0, 0.0, index * 0.01)
    evidence.add(6.0, 0.0, 0.0, 1.0)
    summary = evidence.summary()
    assert summary["emergency_vector_speed"]
    assert summary["hard_component_exceedance_ratio"] == pytest.approx(0.01)
    assert not summary["sustained_component_overspeed"]


def test_tracking_evidence_separates_command_from_simulator_overspeed():
    tracking = _module().TrackingEvidence(2.0)
    for index in range(100):
        timestamp = index * 0.01
        tracking.add_command(
            (timestamp, 0.0, 1.0),
            (1.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            timestamp,
        )
        tracking.add_odometry(
            (4.0 * timestamp, 0.0, 1.0),
            (4.0, 0.0, 0.0),
            timestamp,
            timestamp,
        )
    summary = tracking.summary()
    assert not summary["command_velocity"]["sustained_component_overspeed"]
    assert summary["pose_delta_velocity"]["sustained_component_overspeed"]
    assert len(summary["overspeed_events"]) == 100
    assert summary["overspeed_events"][0]["command_position"] == pytest.approx(
        (0.0, 0.0, 1.0)
    )
    assert summary["overspeed_events"][0]["command_acceleration"] == pytest.approx(
        (0.0, 0.0, 0.0)
    )
    assert summary["maximum_velocity_tracking_error_mps"] == pytest.approx(3.0)


def test_tracking_evidence_records_timestamp_anomalies():
    tracking = _module().TrackingEvidence(2.0)
    tracking.add_odometry((0.0, 0.0, 1.0), (0.0, 0.0, 0.0), 1.0, 1.0)
    tracking.add_odometry((1.0, 0.0, 1.0), (1.0, 0.0, 0.0), 1.0, 1.1)
    summary = tracking.summary()
    assert summary["nonpositive_odom_interval_count"] == 1
    assert summary["pose_delta_velocity"]["velocity_sample_count"] == 0


def test_tracking_evidence_preserves_pre_overspeed_and_large_interval_context():
    tracking = _module().TrackingEvidence(
        2.0,
        recent_context_size=3,
        timing_interval_threshold_s=0.02,
    )
    tracking.add_command(
        (1.0, 2.0, 3.0),
        (0.0, 0.0, 0.0),
        (0.1, 0.2, 0.3),
        1.0,
    )
    tracking.add_odometry((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), 1.0, 1.0)
    tracking.add_odometry((0.01, 0.0, 1.0), (1.0, 0.0, 0.0), 1.01, 1.01)
    tracking.add_odometry((0.04, 0.0, 1.0), (1.0, 0.0, 0.0), 1.04, 1.04)
    tracking.add_odometry((0.08, 0.0, 1.0), (4.0, 0.0, 0.0), 1.05, 1.05)

    summary = tracking.summary()
    assert summary["maximum_odom_interval_event"]["odom_interval_s"] == pytest.approx(0.03)
    assert len(summary["timing_events"]) == 1
    assert len(summary["pre_overspeed_context"]) == 3
    assert summary["overspeed_events"][0]["command_position"] == pytest.approx(
        (1.0, 2.0, 3.0)
    )
