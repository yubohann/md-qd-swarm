from __future__ import annotations

from aerocity_method.evaluation.hm3d_p07_scoring import score_private_episode
from aerocity_method.evaluation.target_search import (
    ObservationWitness,
    PrivateSearchTask,
    PrivateTargetTruth,
    SearchSensorContract,
)


def _task() -> PrivateSearchTask:
    sensor = SearchSensorContract(
        min_range_m=0.1,
        max_range_m=10.0,
        horizontal_fov_degrees=90.0,
        vertical_fov_degrees=90.0,
        min_surface_facing_cosine=0.0,
        dwell_seconds=1.0,
        max_sample_gap_seconds=1.0,
    )
    targets = (
        PrivateTargetTruth(
            "private-target-a",
            "private-episode",
            "private-scene",
            (4.0, 0.0, 1.0),
            (-1.0, 0.0, 0.0),
            "surface-a",
            "virtual-marker",
        ),
        PrivateTargetTruth(
            "private-target-b",
            "private-episode",
            "private-scene",
            (12.0, 0.0, 1.0),
            (-1.0, 0.0, 0.0),
            "surface-b",
            "virtual-marker",
        ),
    )
    return PrivateSearchTask(
        "private-task",
        "private-episode",
        "private-scene",
        (-1.0, -1.0, 0.0),
        (14.0, 1.0, 2.0),
        sensor,
        targets,
    )


def _witness(source: str, timestamp: float, position: tuple[float, float, float]):
    return ObservationWitness(
        source,
        "private-episode",
        "uav0",
        timestamp,
        position,
        (1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
    )


def test_private_scoring_keeps_an_unfound_admitted_target_in_the_denominator() -> None:
    task = _task()
    score = score_private_episode(
        task,
        (_witness("receipt-0", 0.0, (0.0, 0.0, 1.0)), _witness("receipt-1", 1.0, (0.0, 0.0, 1.0))),
        lambda _source, _target: True,
        horizon_seconds=10.0,
    )
    aggregate = score.to_evaluator_aggregate()
    assert aggregate["target_denominator"] == 2
    assert aggregate["confirmed_target_count"] == 1
    assert aggregate["confirmed_recall_auc_time"] == 0.45
    assert aggregate["first_confirmation_seconds"] == 1.0
    serialized = repr(aggregate).casefold()
    assert "private-target" not in serialized
    assert "surface-a" not in serialized
    assert "receipt-0" not in serialized


def test_private_scoring_rejects_cross_episode_observations() -> None:
    task = _task()
    witness = ObservationWitness(
        "wrong-episode",
        "other-episode",
        "uav0",
        0.0,
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
    )
    try:
        score_private_episode(task, (witness,), lambda _source, _target: True, horizon_seconds=2.0)
    except ValueError as error:
        assert "belong" in str(error)
    else:
        raise AssertionError("cross-episode observation must fail closed")
