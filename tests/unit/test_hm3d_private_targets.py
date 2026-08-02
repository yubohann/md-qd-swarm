from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from aerocity_method.evaluation.hm3d_private_targets import (
    generate_private_surface_marker_task,
)
from aerocity_method.evaluation.target_search import ObservationWitness, SearchSensorContract


def _sensor() -> SearchSensorContract:
    return SearchSensorContract(
        min_range_m=0.1,
        max_range_m=10.0,
        horizontal_fov_degrees=360.0,
        vertical_fov_degrees=180.0,
        min_surface_facing_cosine=-1.0,
        dwell_seconds=0.4,
        max_sample_gap_seconds=0.4,
    )


def _references() -> tuple[ObservationWitness, ...]:
    return (
        ObservationWitness(
            "reference-0", "episode-private", "evaluator-reference", 0.0,
            (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0),
        ),
        ObservationWitness(
            "reference-1", "episode-private", "evaluator-reference", 0.4,
            (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0),
        ),
    )


def _mesh() -> SimpleNamespace:
    return SimpleNamespace(
        triangles=np.asarray(
            [
                ((2.0, -1.0, 0.0), (2.0, 1.0, 0.0), (2.0, 0.0, 2.0)),
                ((3.0, -1.0, 0.0), (3.0, 1.0, 0.0), (3.0, 0.0, 2.0)),
                ((4.0, -1.0, 0.0), (4.0, 1.0, 0.0), (4.0, 0.0, 2.0)),
            ],
            dtype=np.float64,
        ),
        bounds=np.asarray(((2.0, -1.0, 0.0), (4.0, 1.0, 2.0)), dtype=np.float64),
    )


def test_private_target_generation_admits_only_evaluator_private_truth() -> None:
    generation = generate_private_surface_marker_task(
        scene_id="scene-private",
        episode_id="episode-private",
        task_instance_id="task-private",
        mesh=_mesh(),
        sensor_contract=_sensor(),
        reference_observations=_references(),
        line_of_sight=lambda _origin, _target: True,
        target_count=3,
        surface_candidate_count=48,
        seed=7,
    )

    assert generation.reference_audit.status == "PASS"
    assert generation.reference_audit.observable_targets == 3
    aggregate = generation.to_evaluator_aggregate()
    assert aggregate["target_denominator"] == 3
    rendered = repr(aggregate).casefold()
    assert "target-000" not in rendered
    assert "triangle-" not in rendered
    assert "(2." not in rendered


def test_private_target_generation_is_reproducible_for_a_frozen_recipe() -> None:
    kwargs = {
        "scene_id": "scene-private",
        "episode_id": "episode-private",
        "task_instance_id": "task-private",
        "mesh": _mesh(),
        "sensor_contract": _sensor(),
        "reference_observations": _references(),
        "line_of_sight": lambda _origin, _target: True,
        "target_count": 3,
        "surface_candidate_count": 48,
        "seed": 7,
    }
    first = generate_private_surface_marker_task(**kwargs)
    second = generate_private_surface_marker_task(**kwargs)

    assert first.task.evaluator_manifest_hash == second.task.evaluator_manifest_hash
    assert first.to_evaluator_aggregate() == second.to_evaluator_aggregate()


def test_private_target_generation_fails_closed_when_reference_receipts_have_wrong_episode(
) -> None:
    bad_reference = ObservationWitness(
        "reference-bad", "other-episode", "evaluator-reference", 0.0,
        (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0),
    )
    try:
        generate_private_surface_marker_task(
            scene_id="scene-private",
            episode_id="episode-private",
            task_instance_id="task-private",
            mesh=_mesh(),
            sensor_contract=_sensor(),
            reference_observations=(bad_reference, bad_reference),
            line_of_sight=lambda _origin, _target: True,
            target_count=1,
            surface_candidate_count=4,
            seed=7,
        )
    except ValueError as error:
        assert "episode" in str(error)
    else:
        raise AssertionError("cross-episode evaluator reference must fail closed")
