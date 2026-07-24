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
    manifest = generate_targets(make_task(), catalogue)
    assert len(manifest.targets) == 32
    assert {target.altitude_band for target in manifest.targets} == {0, 1, 2, 3}
    assert all(len(target.witness_pose_ids) >= 2 for target in manifest.targets)
    assert all(target.obstacle_clearance_m >= 0.75 for target in manifest.targets)
    assert len({round(target.position.z, 2) for target in manifest.targets}) > 4
