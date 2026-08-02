from __future__ import annotations

from aerocity_method.evaluation.target_search import (
    ObservationWitness,
    PrivateSearchTask,
    PrivateTargetTruth,
    SearchSensorContract,
    compile_opportunities,
)


def test_binary_float_dwell_interval_is_not_rejected_as_a_gap():
    contract = SearchSensorContract(
        min_range_m=0.0,
        max_range_m=10.0,
        horizontal_fov_degrees=360.0,
        vertical_fov_degrees=180.0,
        min_surface_facing_cosine=-1.0,
        dwell_seconds=0.4,
        max_sample_gap_seconds=0.4,
    )
    task = PrivateSearchTask(
        task_instance_id="task0",
        episode_id="episode0",
        scene_id="scene0",
        world_min=(-1.0, -1.0, -1.0),
        world_max=(1.0, 1.0, 1.0),
        sensor_contract=contract,
        targets=(
            PrivateTargetTruth(
                target_id="target0",
                episode_id="episode0",
                scene_id="scene0",
                position=(1.0, 0.0, 0.0),
                surface_normal=(-1.0, 0.0, 0.0),
                supporting_surface_id="surface0",
                target_kind="marker",
            ),
        ),
    )
    witnesses = (
        ObservationWitness("source0", "episode0", "agent0", 0.8, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ObservationWitness("source1", "episode0", "agent0", 1.2000000000000002, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    )
    audit = compile_opportunities(task, witnesses, lambda _origin, _target: True)
    assert audit.status == "PASS"
    assert len(audit.opportunities) == 1
