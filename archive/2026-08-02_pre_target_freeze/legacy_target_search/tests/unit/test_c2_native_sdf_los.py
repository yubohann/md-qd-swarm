from __future__ import annotations

import pytest

from aerocity_method.adapters.c2_native_sdf_los import (
    C2_NATIVE_SDF_GEOMETRY_SOURCE,
    C2NativeSdfLosEvidence,
    C2NativeSdfLosVerdict,
    c2_cloud_source_key,
    compile_native_sdf_opportunities,
    evidence_from_evaluator_private_dict,
)
from aerocity_method.evaluation.target_search import (
    ObservationWitness,
    PrivateSearchTask,
    PrivateTargetTruth,
    SearchSensorContract,
)


def _task() -> PrivateSearchTask:
    return PrivateSearchTask(
        task_instance_id="native-sdf-task",
        episode_id="native-sdf-episode",
        scene_id="native-sdf-scene",
        world_min=(-10.0, -10.0, -10.0),
        world_max=(10.0, 10.0, 10.0),
        sensor_contract=SearchSensorContract(
            min_range_m=0.1,
            max_range_m=8.0,
            horizontal_fov_degrees=120.0,
            vertical_fov_degrees=90.0,
            min_surface_facing_cosine=0.5,
            dwell_seconds=1.0,
            max_sample_gap_seconds=0.6,
        ),
        targets=(
            PrivateTargetTruth(
                target_id="native-target-001",
                episode_id="native-sdf-episode",
                scene_id="native-sdf-scene",
                position=(3.0, 0.0, 0.0),
                surface_normal=(-1.0, 0.0, 0.0),
                supporting_surface_id="surface-001",
                target_kind="surface-marker",
            ),
        ),
    )


def _witnesses() -> tuple[ObservationWitness, ...]:
    return tuple(
        ObservationWitness(
            source_observation_id=f"c2-cloud-a1-12-{nanoseconds}-{sequence}-{ordinal}",
            episode_id="native-sdf-episode",
            agent_id="c2-uav-1",
            timestamp_seconds=timestamp_seconds,
            sensor_position=(0.0, 0.0, 0.0),
            forward_axis=(1.0, 0.0, 0.0),
            up_axis=(0.0, 0.0, 1.0),
        )
        for timestamp_seconds, nanoseconds, sequence, ordinal in (
            (0.0, 0, 4, 1),
            (0.5, 500_000_000, 5, 2),
            (1.0, 0, 6, 3),
        )
    )


def _evidence(task: PrivateSearchTask, witnesses, status: str = "CLEAR"):
    return C2NativeSdfLosEvidence(
        scene_id=task.scene_id,
        evaluator_manifest_hash=task.evaluator_manifest_hash,
        native_geometry_source=C2_NATIVE_SDF_GEOMETRY_SOURCE,
        native_map_resolution_m=0.1,
        query_timestamp_semantics="same_cloud_callback_as_source_observation",
        verdicts=tuple(
            C2NativeSdfLosVerdict(
                target_id=task.targets[0].target_id,
                source_observation_key=c2_cloud_source_key(row.source_observation_id),
                status=status,
            )
            for row in witnesses
        ),
    )


def test_native_sdf_ledger_binds_cloud_header_keys_and_hides_private_rows():
    task = _task()
    witnesses = _witnesses()
    evidence = _evidence(task, witnesses)

    audit = compile_native_sdf_opportunities(task, witnesses, evidence)
    aggregate = evidence.to_evaluator_aggregate()

    assert c2_cloud_source_key(witnesses[0].source_observation_id) == "c2-cloud-a1-12-0-4"
    assert audit.status == "PASS"
    assert len(audit.opportunities) == 1
    assert aggregate["query_count"] == 3
    assert "native-target-001" not in repr(aggregate)
    assert witnesses[0].source_observation_id not in repr(aggregate)


def test_native_sdf_ledger_fails_closed_when_one_observation_has_no_verdict():
    task = _task()
    witnesses = _witnesses()
    evidence = _evidence(task, witnesses[:1])

    audit = compile_native_sdf_opportunities(task, witnesses, evidence)

    assert audit.status == "NOT_READY"
    assert audit.input_errors == ("NATIVE_SDF_EVIDENCE_COVERAGE_INCOMPLETE",)


def test_native_sdf_occupied_verdict_prevents_an_otherwise_legal_confirmation():
    task = _task()
    witnesses = _witnesses()
    evidence = _evidence(task, witnesses, status="OCCUPIED")

    audit = compile_native_sdf_opportunities(task, witnesses, evidence)

    assert audit.status == "NOT_READY"
    assert dict(audit.rejection_counts)["NATIVE_SDF_LOS_OCCUPIED"] == 3


def test_native_sdf_private_loader_rejects_boolean_map_resolution():
    task = _task()
    evidence = _evidence(task, _witnesses())
    payload = {
        "schema_version": evidence.schema_version,
        "benchmark_id": "C2-Explorer-MARSIM",
        "scene_id": evidence.scene_id,
        "evaluator_manifest_hash": evidence.evaluator_manifest_hash,
        "native_geometry_source": evidence.native_geometry_source,
        "native_map_resolution_m": True,
        "query_timestamp_semantics": evidence.query_timestamp_semantics,
        "verdicts": [
            {
                "target_id": row.target_id,
                "source_observation_key": row.source_observation_key,
                "status": row.status,
            }
            for row in evidence.verdicts
        ],
        "input_errors": [],
    }

    with pytest.raises(ValueError, match="native_map_resolution_m must be numeric"):
        evidence_from_evaluator_private_dict(payload)
