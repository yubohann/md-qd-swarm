from __future__ import annotations

import pytest

from aerocity_method.adapters.c2_runtime_observation import (
    C2RuntimeObservationRecorder,
    artifact_from_evaluator_private_dict,
)
from aerocity_method.contracts.privacy import walk_public_payload


def _recorder(*, tolerance: float = 0.05) -> C2RuntimeObservationRecorder:
    return C2RuntimeObservationRecorder(
        episode_id="development-episode-000",
        agent_ids=(1, 2),
        max_sync_delta_seconds=tolerance,
    )


def _pose(
    recorder: C2RuntimeObservationRecorder,
    agent_id: int,
    timestamp_seconds: float,
    orientation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
) -> None:
    recorder.record_sensor_pose(
        agent_id=agent_id,
        timestamp_seconds=timestamp_seconds,
        sensor_position=(float(agent_id), 2.0, 3.0),
        sensor_orientation_xyzw=orientation,
    )


def _cloud(
    recorder: C2RuntimeObservationRecorder,
    agent_id: int,
    timestamp_seconds: float,
    sequence: int,
    *,
    points: int = 12,
) -> None:
    secs = int(timestamp_seconds)
    nanosecs = int(round((timestamp_seconds - secs) * 1_000_000_000))
    recorder.record_geometry_cloud(
        agent_id=agent_id,
        timestamp_seconds=timestamp_seconds,
        stamp_seconds=secs,
        stamp_nanoseconds=nanosecs,
        header_sequence=sequence,
        point_count=points,
    )


def test_runtime_recorder_uses_the_temporally_nearest_pose_after_all_callbacks_arrive():
    recorder = _recorder()
    _pose(recorder, 1, 0.0)
    _cloud(recorder, 1, 1.0, 7)
    # This closer pose arrives after the cloud callback.  Arrival order must not decide matching.
    _pose(recorder, 1, 1.01)
    _pose(recorder, 2, 1.0)
    _cloud(recorder, 2, 1.0, 8)
    _cloud(recorder, 1, 1.02, 9)
    _cloud(recorder, 2, 1.02, 10)

    artifact = recorder.finalize()

    assert artifact.status == "PASS"
    agent_one = [row for row in artifact.witnesses if row.agent_id == "c2-uav-1"]
    assert agent_one[0].sensor_position == pytest.approx((1.0, 2.0, 3.0))
    assert agent_one[0].timestamp_seconds == pytest.approx(1.0)
    assert artifact.per_agent_witness_counts == {1: 2, 2: 2}


def test_runtime_recorder_rejects_unsynchronized_or_empty_clouds_without_reusing_a_pose():
    recorder = _recorder(tolerance=0.02)
    _pose(recorder, 1, 0.0)
    _pose(recorder, 2, 0.0)
    _cloud(recorder, 1, 0.1, 1)
    _cloud(recorder, 1, 0.2, 2, points=0)
    _cloud(recorder, 2, 0.0, 3)

    artifact = recorder.finalize()

    assert artifact.status == "FAIL"
    assert dict(artifact.rejection_counts)["POSE_CLOUD_SYNC_EXCEEDED"] == 1
    assert dict(artifact.rejection_counts)["EMPTY_GEOMETRY_CLOUD"] == 1
    assert artifact.per_agent_witness_counts == {1: 0, 2: 1}


def test_runtime_recorder_derives_world_axes_from_normalized_xyzw_quaternion():
    recorder = _recorder()
    # 180 degrees around Z: sensor +X points toward world -X; normalized from a scaled input.
    _pose(recorder, 1, 1.0, orientation=(0.0, 0.0, 3.0, 0.0))
    _pose(recorder, 2, 1.0)
    _cloud(recorder, 1, 1.0, 1)
    _cloud(recorder, 1, 1.01, 2)
    _cloud(recorder, 2, 1.0, 3)
    _cloud(recorder, 2, 1.01, 4)

    artifact = recorder.finalize()
    witness = next(row for row in artifact.witnesses if row.agent_id == "c2-uav-1")

    assert witness.forward_axis == pytest.approx((-1.0, 0.0, 0.0))
    assert witness.up_axis == pytest.approx((0.0, 0.0, 1.0))


def test_runtime_recorder_public_aggregate_hides_poses_and_lineage():
    recorder = _recorder()
    for agent_id in (1, 2):
        _pose(recorder, agent_id, 1.0)
        _cloud(recorder, agent_id, 1.0, agent_id)
        _cloud(recorder, agent_id, 1.01, agent_id + 10)
    artifact = recorder.finalize()

    private = artifact.to_evaluator_private_dict()
    aggregate = artifact.to_evaluator_aggregate()

    assert "witnesses" in private
    assert "witnesses" not in aggregate
    assert "source_observation_id" not in repr(aggregate)
    assert "sensor_position" not in repr(aggregate)
    walk_public_payload(aggregate, canaries=(private["witnesses"][0]["source_observation_id"],))


def test_runtime_private_artifact_loader_rejects_status_or_witness_schema_drift():
    recorder = _recorder()
    for agent_id in (1, 2):
        _pose(recorder, agent_id, 1.0)
        _cloud(recorder, agent_id, 1.0, agent_id)
        _cloud(recorder, agent_id, 1.01, agent_id + 10)
    private = recorder.finalize().to_evaluator_private_dict()
    assert artifact_from_evaluator_private_dict(private).status == "PASS"

    private["status"] = "FAIL"
    with pytest.raises(ValueError, match="status mismatch"):
        artifact_from_evaluator_private_dict(private)
