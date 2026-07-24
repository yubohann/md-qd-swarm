import inspect

from md_qd_swarm.contracts import TaskSpec
from md_qd_swarm.scene.catalogue import default_citylite_catalogue
from md_qd_swarm.taskgen.generator import generate_targets


def make_task(count: int = 32) -> TaskSpec:
    catalogue = default_citylite_catalogue()
    return TaskSpec(
        catalogue.scene_id,
        catalogue.layout_hash,
        catalogue.overlay_hash,
        2026072401,
        count,
        "mixed",
        "medium",
        "stratified-4",
        8,
        14.0,
        15.0,
        300.0,
        "full",
    )


def test_targets_are_3d_and_have_witnesses() -> None:
    catalogue = default_citylite_catalogue()
    task = make_task()
    manifest = generate_targets(task, catalogue)
    assert len(manifest.targets) == 32
    assert {target.altitude_band for target in manifest.targets} == {0, 1, 2, 3}
    assert all(len(target.witness_pose_ids) >= 2 for target in manifest.targets)
    assert all(target.obstacle_clearance_m >= 0.75 for target in manifest.targets)
    assert len({round(target.position.z, 2) for target in manifest.targets}) > 4
    pose_ids = {pose.pose_id for pose in catalogue.legal_viewposes()}
    for target in manifest.targets:
        assert set(target.witness_pose_ids).issubset(pose_ids)
        witnesses = {
            pose.pose_id
            for pose in catalogue.legal_viewposes()
            if pose.visible_from(target.position, task)
            and catalogue.line_of_sight_clear(pose.position, target.position)
        }
        assert len(witnesses.intersection(target.witness_pose_ids)) >= 2


def test_communication_profile_is_hashed_and_resolved() -> None:
    task = make_task(8)
    assert task.communication_contract["bandwidth_kbps"] == 2048.0
    delayed = TaskSpec(
        task.scene_id,
        task.layout_hash,
        task.overlay_hash,
        task.seed,
        task.target_count,
        task.density,
        task.occlusion,
        task.vertical_profile,
        task.fleet_size,
        task.recognition_range_m,
        task.camera_pitch_deg,
        task.time_budget_s,
        "delayed",
    )
    assert delayed.communication_latency_ms == 250.0
    assert delayed.task_hash != task.task_hash


def test_generation_is_deterministic_and_difficulty_is_task_bound() -> None:
    catalogue = default_citylite_catalogue()
    task = make_task(8)
    first = generate_targets(task, catalogue)
    second = generate_targets(task, catalogue)
    assert first.as_dict() == second.as_dict()
    clustered = TaskSpec(
        task.scene_id,
        task.layout_hash,
        task.overlay_hash,
        task.seed,
        task.target_count,
        "clustered",
        task.occlusion,
        task.vertical_profile,
        task.fleet_size,
        task.recognition_range_m,
        task.camera_pitch_deg,
        task.time_budget_s,
        task.communication,
    )
    assert clustered.task_hash != task.task_hash
    assert generate_targets(clustered, catalogue).as_dict() != first.as_dict()
    assert tuple(inspect.signature(generate_targets).parameters) == ("task", "catalogue")
