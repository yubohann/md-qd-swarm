from md_qd_swarm.contracts import TaskSpec


def test_public_hash_omits_seed() -> None:
    task = TaskSpec(
        "scene",
        "layout",
        "overlay",
        10,
        8,
        "mixed",
        "medium",
        "stratified-4",
        2,
        6.0,
        0.0,
        120.0,
        "full",
    )
    other = TaskSpec(
        "scene",
        "layout",
        "overlay",
        11,
        8,
        "mixed",
        "medium",
        "stratified-4",
        2,
        6.0,
        0.0,
        120.0,
        "full",
    )
    assert task.task_hash != other.task_hash
    assert task.public_hash == other.public_hash
    assert "seed" not in task.canonical_dict(public=True)
