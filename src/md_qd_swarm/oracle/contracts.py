"""Upper-bound reachability; never imported by the method package."""

from __future__ import annotations

from dataclasses import dataclass

from ..contracts import TargetManifest, TaskSpec
from ..scene.catalogue import SceneCatalogue


@dataclass(frozen=True, slots=True)
class IdealFleetResult:
    task_hash: str
    reachable_ids: frozenset[str]
    unreachable_ids: frozenset[str]
    route_distance_m: float
    oracle_version: str = "ideal-fleet-1"

    def as_dict(self) -> dict:
        return {
            "task_hash": self.task_hash,
            "reachable_ids": sorted(self.reachable_ids),
            "unreachable_ids": sorted(self.unreachable_ids),
            "route_distance_m": self.route_distance_m,
            "oracle_version": self.oracle_version,
        }


def compute_ideal_fleet(
    task: TaskSpec, manifest: TargetManifest, catalogue: SceneCatalogue
) -> IdealFleetResult:
    if manifest.task_hash != task.task_hash:
        raise ValueError("manifest and TaskSpec are not bound")
    # The oracle can use target truth, but it does not use any candidate route or policy output.
    capacity_m = task.fleet_size * task.time_budget_s * 0.8
    ordered = sorted(
        manifest.targets, key=lambda target: (target.region, target.altitude_band, target.target_id)
    )
    distance = 0.0
    reachable: set[str] = set()
    for target in ordered:
        nearest = min(
            pose.position.distance(target.position) for pose in catalogue.legal_viewposes()
        )
        marginal = nearest + 3.0
        if distance + marginal <= capacity_m:
            reachable.add(target.target_id)
            distance += marginal
    return IdealFleetResult(
        task.task_hash, frozenset(reachable), manifest.ids() - reachable, distance
    )
