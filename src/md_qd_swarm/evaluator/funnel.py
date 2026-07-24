"""Nested N0-N5 accounting with explicit loss sets."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from ..contracts import TargetManifest, TaskSpec
from ..oracle.contracts import IdealFleetResult
from ..runtime.receipts import ActionReceipt


@dataclass(frozen=True, slots=True)
class FunnelReport:
    task_hash: str
    counts: Mapping[str, int]
    retained: Mapping[str, frozenset[str]]
    loss_sets: Mapping[str, frozenset[str]]
    evaluator_version: str = "n0-n5-1"

    def as_dict(self) -> dict:
        return {
            "task_hash": self.task_hash,
            "evaluator_version": self.evaluator_version,
            "counts": dict(self.counts),
            "retained": {key: sorted(value) for key, value in self.retained.items()},
            "loss_sets": {key: sorted(value) for key, value in self.loss_sets.items()},
        }


def _route_ids(routes: Iterable[object]) -> frozenset[str]:
    route_list = tuple(routes)
    if len(route_list) > 1:
        raise ValueError("N3 requires one compatible multi-agent route chain, not a route union")
    result: set[str] = set()
    for route in route_list:
        if isinstance(route, Mapping):
            result.update(str(item) for item in route.get("target_ids", ()))
        else:
            result.update(str(item) for item in getattr(route, "target_ids", ()))
    return frozenset(result)


def evaluate_funnel(
    task: TaskSpec,
    manifest: TargetManifest,
    ideal: IdealFleetResult,
    candidate_routes: Iterable[object] = (),
    receipts: Iterable[ActionReceipt] = (),
) -> FunnelReport:
    if task.task_hash != manifest.task_hash or task.task_hash != ideal.task_hash:
        raise ValueError("funnel inputs do not share one TaskSpec hash")
    n0 = manifest.ids()
    n1 = frozenset(
        target.target_id for target in manifest.targets if len(target.witness_pose_ids) >= 2
    )
    n2 = ideal.reachable_ids & n1
    n3 = n2 & _route_ids(candidate_routes)
    receipt_list = tuple(receipts)
    token_digests = {receipt.token_digest for receipt in receipt_list}
    if len(token_digests) > 1:
        raise ValueError("N4/N5 cannot union receipts from multiple action tokens")
    n4 = n3 & frozenset(item for receipt in receipt_list for item in receipt.inside_frustum_ids)
    n5 = n4 & frozenset(
        item for receipt in receipt_list for item in receipt.semantic_depth_confirmed_ids
    )
    retained = {"N0": n0, "N1": n1, "N2": n2, "N3": n3, "N4": n4, "N5": n5}
    levels = ("N0", "N1", "N2", "N3", "N4", "N5")
    losses = {
        f"{left}->{right}": retained[left] - retained[right]
        for left, right in zip(levels[:-1], levels[1:], strict=True)
    }
    return FunnelReport(
        task.task_hash, {key: len(value) for key, value in retained.items()}, retained, losses
    )
