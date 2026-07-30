from __future__ import annotations

import pytest

from aerocity_method.contracts.privacy import FORBIDDEN_PUBLIC_KEYS, walk_public_payload
from aerocity_method.evaluation.target_search import (
    ObservationWitness,
    PrivateSearchTask,
    PrivateTargetTruth,
    SearchSensorContract,
    compile_opportunities,
)


def _task() -> PrivateSearchTask:
    return PrivateSearchTask(
        task_instance_id="c2_dev_task_001",
        episode_id="episode_001",
        scene_id="cubicle_office",
        world_min=(-10.0, -10.0, -2.0),
        world_max=(10.0, 10.0, 8.0),
        sensor_contract=SearchSensorContract(
            min_range_m=0.5,
            max_range_m=8.0,
            horizontal_fov_degrees=90.0,
            vertical_fov_degrees=60.0,
            min_surface_facing_cosine=0.5,
            dwell_seconds=1.0,
            max_sample_gap_seconds=0.6,
        ),
        targets=(
            PrivateTargetTruth(
                target_id="private_target_001",
                episode_id="episode_001",
                scene_id="cubicle_office",
                position=(3.0, 0.0, 0.0),
                surface_normal=(-1.0, 0.0, 0.0),
                supporting_surface_id="private_surface_001",
                target_kind="inspection_marker",
            ),
        ),
    )


def _witness(identifier: str, time_s: float, *, position: tuple[float, float, float] = (0, 0, 0)):
    return ObservationWitness(
        source_observation_id=identifier,
        episode_id="episode_001",
        agent_id="uav_1",
        timestamp_seconds=time_s,
        sensor_position=position,
        forward_axis=(1.0, 0.0, 0.0),
        up_axis=(0.0, 0.0, 1.0),
    )


def test_private_target_contract_compiles_a_full_legal_dwell_witness():
    task = _task()
    audit = compile_opportunities(
        task,
        (_witness("obs_001", 0.0), _witness("obs_002", 0.5), _witness("obs_003", 1.0)),
        lambda _sensor, _target: True,
    )
    assert audit.status == "PASS"
    assert audit.structurally_legal_targets == 1
    assert audit.observable_targets == 1
    assert len(audit.opportunities) == 1
    assert audit.opportunities[0].dwell_seconds == pytest.approx(1.0)
    assert audit.opportunities[0].source_observation_ids == ("obs_001", "obs_002", "obs_003")


def test_private_target_contract_rejects_los_and_short_dwell():
    task = _task()
    blocked = compile_opportunities(
        task,
        (_witness("obs_001", 0.0), _witness("obs_002", 1.0)),
        lambda _sensor, _target: False,
    )
    assert blocked.status == "NOT_READY"
    assert dict(blocked.rejection_counts)["LOS_BLOCKED"] == 2

    short = compile_opportunities(
        task,
        (_witness("obs_001", 0.0), _witness("obs_002", 0.5)),
        lambda _sensor, _target: True,
    )
    assert short.status == "NOT_READY"
    assert dict(short.rejection_counts)["DWELL_TOO_SHORT"] == 1


def test_private_target_contract_fails_closed_on_source_identity_or_episode_mismatch():
    task = _task()
    duplicate = compile_opportunities(
        task,
        (_witness("obs_001", 0.0), _witness("obs_001", 1.0)),
        lambda _sensor, _target: True,
    )
    assert duplicate.status == "NOT_READY"
    assert duplicate.input_errors == ("DUPLICATE_SOURCE_OBSERVATION_ID",)

    wrong_episode = ObservationWitness(
        source_observation_id="obs_002",
        episode_id="another_episode",
        agent_id="uav_1",
        timestamp_seconds=0.0,
        sensor_position=(0.0, 0.0, 0.0),
        forward_axis=(1.0, 0.0, 0.0),
        up_axis=(0.0, 0.0, 1.0),
    )
    mismatched = compile_opportunities(task, (wrong_episode,), lambda _sensor, _target: True)
    assert mismatched.status == "NOT_READY"
    assert mismatched.input_errors == ("OBSERVATION_EPISODE_MISMATCH",)


def test_method_view_excludes_every_forbidden_target_truth_field():
    view = _task().to_method_view()
    walk_public_payload(view, canaries=("private_target_001", "private_surface_001"))
    assert not set(view).intersection(FORBIDDEN_PUBLIC_KEYS)
    assert "private_target_001" not in repr(view)
    assert "private_surface_001" not in repr(view)


def test_target_and_witness_validation_rejects_bad_geometry():
    with pytest.raises(ValueError, match="outside task world bounds"):
        PrivateSearchTask(
            task_instance_id="bad_task",
            episode_id="episode_001",
            scene_id="cubicle_office",
            world_min=(-1.0, -1.0, -1.0),
            world_max=(1.0, 1.0, 1.0),
            sensor_contract=_task().sensor_contract,
            targets=(_task().targets[0],),
        )
    with pytest.raises(ValueError, match="orthogonal"):
        ObservationWitness(
            source_observation_id="bad_obs",
            episode_id="episode_001",
            agent_id="uav_1",
            timestamp_seconds=0.0,
            sensor_position=(0.0, 0.0, 0.0),
            forward_axis=(1.0, 0.0, 0.0),
            up_axis=(1.0, 0.0, 0.0),
        )
