import pytest

from md_qd_swarm.contracts import TaskSpec
from md_qd_swarm.evaluator.funnel import evaluate_funnel
from md_qd_swarm.oracle.contracts import IdealFleetResult
from md_qd_swarm.runtime.receipts import ActionReceipt
from md_qd_swarm.scene.catalogue import default_citylite_catalogue
from md_qd_swarm.taskgen.generator import generate_targets


def test_funnel_is_nested() -> None:
    catalogue = default_citylite_catalogue()
    task = TaskSpec(
        catalogue.scene_id,
        catalogue.layout_hash,
        catalogue.overlay_hash,
        2,
        8,
        "mixed",
        "low",
        "stratified-4",
        8,
        14.0,
        0.0,
        600.0,
        "full",
    )
    manifest = generate_targets(task, catalogue)
    ids = manifest.ids()
    ideal = IdealFleetResult(task.task_hash, ids, frozenset(), 10.0)
    report = evaluate_funnel(task, manifest, ideal, [{"target_ids": ids}])
    assert report.counts["N0"] == report.counts["N1"] == report.counts["N2"] == report.counts["N3"]
    assert report.counts["N5"] == 0
    assert report.loss_sets["N0->N1"] == frozenset()


def test_funnel_rejects_route_pool_union() -> None:
    catalogue = default_citylite_catalogue()
    task = TaskSpec(
        catalogue.scene_id,
        catalogue.layout_hash,
        catalogue.overlay_hash,
        3,
        8,
        "mixed",
        "low",
        "stratified-4",
        8,
        14.0,
        0.0,
        600.0,
        "full",
    )
    manifest = generate_targets(task, catalogue)
    ideal = IdealFleetResult(task.task_hash, manifest.ids(), frozenset(), 10.0)
    with pytest.raises(ValueError, match="one compatible"):
        evaluate_funnel(
            task,
            manifest,
            ideal,
            [{"target_ids": tuple(manifest.ids())[:4]}, {"target_ids": tuple(manifest.ids())[4:]}],
        )


def test_funnel_rejects_receipt_union_from_multiple_actions() -> None:
    catalogue = default_citylite_catalogue()
    task = TaskSpec(
        catalogue.scene_id,
        catalogue.layout_hash,
        catalogue.overlay_hash,
        4,
        8,
        "mixed",
        "low",
        "stratified-4",
        8,
        14.0,
        0.0,
        600.0,
        "full",
    )
    manifest = generate_targets(task, catalogue)
    ideal = IdealFleetResult(task.task_hash, manifest.ids(), frozenset(), 10.0)
    with pytest.raises(ValueError, match="multiple action tokens"):
        evaluate_funnel(
            task,
            manifest,
            ideal,
            [{"target_ids": manifest.ids()}],
            [
                ActionReceipt("token-a", (), frozenset(), frozenset()),
                ActionReceipt("token-b", (), frozenset(), frozenset()),
            ],
        )
