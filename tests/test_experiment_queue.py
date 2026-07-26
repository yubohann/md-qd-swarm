import json
from pathlib import Path

import pytest

from md_qd_swarm.experiment_freeze import private_test_seed_commitment
from md_qd_swarm.experiment_queue import build_experiment_queue

ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "examples" / "five_day_experiment_freeze.json"


def _freeze():
    return json.loads(FREEZE.read_text(encoding="utf-8"))


def test_public_queue_is_deterministic_deduplicated_and_contains_train_validation() -> None:
    first = build_experiment_queue(_freeze())
    second = build_experiment_queue(_freeze())
    assert first == second
    assert len({job.job_id for job in first}) == len(first)
    assert {job.split for job in first} == {"train", "validation"}
    assert sum(job.split == "train" for job in first) == 60
    assert sum(job.split == "validation" for job in first) == 294
    assert any(len(job.analysis_blocks) > 1 for job in first)
    stale = _freeze()
    stale["authority"]["catalogue_hash"] = "0" * 64
    stale_queue = build_experiment_queue(stale)
    assert first[0].admission_requirements[0] != stale_queue[0].admission_requirements[0]
    position = {job.job_id: index for index, job in enumerate(first)}
    for job in first:
        expected_count = 3 if dict(job.condition)["visibility_profile"] == "clear" else 4
        assert len(job.admission_requirements) == expected_count
        assert "minimum_obstacle_clearance_m" in dict(job.condition)
        assert "minimum_local_occupancy" in dict(job.condition)
        assert all(position[parent] < position[job.job_id] for parent in job.depends_on_job_ids)
    train_episode_one = [
        job for job in first if job.split == "train" and job.episode_index == 1
    ]
    train_episode_two = [
        job for job in first if job.split == "train" and job.episode_index == 2
    ]
    assert {job.checkpoint_source for job in train_episode_one} == {"fresh"}
    assert {job.checkpoint_source for job in train_episode_two} == {"pair-previous"}
    assert all(len(job.depends_on_job_ids) == 1 for job in train_episode_two)
    for job in train_episode_two:
        predecessor = job.depends_on_job_ids[0]
        assert position[job.job_id] == position[predecessor] + 1
    dispersed = [
        job for job in first if dict(job.condition)["spatial_pattern"] == "dispersed"
    ]
    assert dispersed
    assert all(dict(job.condition)["cluster_count"] == 0 for job in dispersed)
    assert all(dict(job.condition)["cluster_fraction"] == 0.0 for job in dispersed)
    visibility_profiles = {
        dict(job.condition)["visibility_profile"]
        for job in first
        if job.split == "validation" and "single-factor" in job.analysis_blocks
    }
    assert visibility_profiles == {"clear", "haze", "smoke"}
    assert all(
        "gate:native-visual-limited-calibration" in job.admission_requirements
        for job in first
        if dict(job.condition)["visibility_profile"] in {"haze", "smoke"}
    )
    assert all(
        "gate:native-visual-limited-calibration" not in job.admission_requirements
        for job in first
        if dict(job.condition)["visibility_profile"] == "clear"
    )


def test_private_queue_adds_all_test_arms_baselines_and_two_episode_pairs() -> None:
    freeze = _freeze()
    private = {
        "split_role": "test",
        "scenario_seeds": [9001, 9002, 9003, 9004, 9005],
        "commitment_salt": "test-only",
    }
    freeze["splits"]["blind_test_seed_file_sha256"] = private_test_seed_commitment(private)
    jobs = build_experiment_queue(freeze, private_test_seeds=private)
    test = [job for job in jobs if job.split == "test"]
    assert {job.factor_arm for job in test if job.factor_arm} == {
        "Q1R1",
        "Q1R0",
        "Q0R1",
        "Q0R0",
    }
    assert {job.episode_index for job in test} == {1, 2}
    assert any(job.online_update_after_receipt for job in test)
    assert {
        job.method_id for job in test if job.factor_arm is None
    } == set(freeze["baselines"][:-1])
    q0r0 = [job for job in test if job.factor_arm == "Q0R0"]
    assert q0r0
    assert {job.checkpoint_source for job in q0r0} == {"none"}
    assert not any(job.load_checkpoint for job in q0r0)
    assert not any(job.online_update_after_receipt for job in q0r0)
    episode_two = [job for job in test if job.episode_index == 2]
    assert all(len(job.depends_on_job_ids) == 1 for job in episode_two)
    position = {job.job_id: index for index, job in enumerate(jobs)}
    for job in episode_two:
        assert position[job.job_id] == position[job.depends_on_job_ids[0]] + 1


def test_validation_has_blind_test_independent_baseline_and_ablation_screening() -> None:
    freeze = _freeze()
    jobs = build_experiment_queue(freeze)
    screening = [
        job
        for job in jobs
        if job.split == "validation" and "validation-screening" in job.analysis_blocks
    ]
    assert {job.factor_arm for job in screening if job.factor_arm} == {
        "Q1R1",
        "Q1R0",
        "Q0R1",
        "Q0R0",
    }
    assert {job.method_id for job in screening if job.factor_arm is None} == set(
        freeze["baselines"][:-1]
    )
    assert not any(job.online_update_after_receipt for job in screening)


def test_episode_two_without_a_matching_predecessor_fails_closed() -> None:
    import md_qd_swarm.experiment_queue as queue

    job = queue.ExperimentJob(
        "test-orphan",
        ("online-two-episode",),
        "test",
        9001,
        900101,
        (("target_count", 8),),
        "contextual-online-qd-rl",
        "Q1R1",
        2,
        True,
        "pair-previous",
        False,
    )
    with pytest.raises(ValueError, match="no episode-1 predecessor"):
        queue._pair_dependencies((job,))
