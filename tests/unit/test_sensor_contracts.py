from __future__ import annotations

from dataclasses import replace

import pytest

from aerocity_method.runtime.sensors import (
    FORMAL_SENSOR_PILOT_MODES,
    SensorEntitlement,
    SensorFairnessAdmission,
    SensorProfile,
    SensorThroughputRecord,
    audit_sensor_throughput_pilot,
)


def profile(mode: str) -> SensorProfile:
    if mode == "physics_only":
        return SensorProfile("physics", mode, 0.0, (), ())
    if mode == "sparse_range_3d":
        return SensorProfile(
            "range",
            mode,
            10.0,
            ("transit", "observe", "dwell", "map_update"),
            ("range_points", "source_observation_id"),
            range_enabled=True,
        )
    if mode == "low_resolution_depth":
        return SensorProfile(
            "depth-low",
            mode,
            5.0,
            ("transit", "observe", "dwell"),
            ("depth", "source_observation_id"),
            width=96,
            height=96,
            depth_enabled=True,
        )
    if mode == "depth_256":
        return SensorProfile(
            "depth-control",
            mode,
            5.0,
            ("transit", "observe", "dwell"),
            ("depth", "source_observation_id"),
            width=256,
            height=256,
            depth_enabled=True,
        )
    return SensorProfile(
        "rgbd-event",
        mode,
        5.0,
        ("observe", "dwell"),
        ("rgb", "depth", "source_observation_id"),
        width=128,
        height=128,
        rgb_enabled=True,
        depth_enabled=True,
    )


def throughput_row(fleet_size: int, mode: str) -> SensorThroughputRecord:
    sensor = profile(mode)
    observations = (0,) * fleet_size if mode == "physics_only" else (10,) * fleet_size
    return SensorThroughputRecord(
        comparison_id="pilot-1",
        scene_id="scene-a",
        episode_id="episode-a",
        fleet_size=fleet_size,
        profile=sensor,
        physics_dt_s=0.01,
        planned_episodes=2,
        executed_episodes=2,
        failed_episodes=0,
        physics_real_time_factor=1.0,
        environment_steps_per_s=100.0,
        sensor_frames_per_s=0.0 if mode == "physics_only" else 20.0,
        render_time_s=0.0 if mode == "physics_only" else 0.2,
        transfer_time_s=0.0 if mode == "physics_only" else 0.1,
        gpu_memory_mb=100.0,
        cpu_memory_mb=200.0,
        dropped_frames=0,
        observations_per_agent=observations,
        explored_free_flight_volume_auc_time=0.5,
        wall_clock_to_quality_s=2.0,
    )


def test_event_driven_rgbd_is_disabled_during_transit():
    sensor = profile("event_driven_rgbd")
    assert not sensor.due(phase="transit", elapsed_since_frame_s=10.0)
    assert sensor.due(phase="observe", elapsed_since_frame_s=0.2)
    assert not sensor.due(phase="dwell", elapsed_since_frame_s=0.1)


def test_sensor_profile_rejects_private_geometry_and_target_distance():
    with pytest.raises(ValueError, match="private geometry/truth"):
        SensorProfile(
            "leaking",
            "sparse_range_3d",
            10.0,
            ("transit",),
            ("target_distance",),
            range_enabled=True,
        )


def test_sensor_fairness_requires_identical_entitlements():
    sensor = profile("sparse_range_3d")
    SensorFairnessAdmission(
        sensor,
        (
            SensorEntitlement("ours", sensor.entitlement_hash),
            SensorEntitlement("frontier", sensor.entitlement_hash),
        ),
    )
    with pytest.raises(ValueError, match="unequal sensor"):
        SensorFairnessAdmission(
            sensor,
            (
                SensorEntitlement("ours", sensor.entitlement_hash),
                SensorEntitlement("frontier", profile("depth_256").entitlement_hash),
            ),
        )


def test_sensor_pilot_requires_camera_free_formal_modes_for_all_three_fleet_sizes():
    rows = tuple(
        throughput_row(fleet_size, mode)
        for fleet_size in (2, 4, 6)
        for mode in FORMAL_SENSOR_PILOT_MODES
    )
    assert audit_sensor_throughput_pilot(rows)["status"] == "PASS"
    incomplete = audit_sensor_throughput_pilot(rows[:-1])
    assert incomplete["status"] == "RUNTIME_NOT_READY"
    assert incomplete["missing"] == [{"fleet_size": 6, "mode": "sparse_range_3d"}]


def test_sensor_pilot_keeps_failures_in_denominator():
    row = throughput_row(2, "sparse_range_3d")
    with pytest.raises(ValueError, match="denominator"):
        replace(row, planned_episodes=3)
