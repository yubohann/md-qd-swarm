"""Evaluator-only reachability evidence contracts.

The current CPU routine is deliberately named a capacity proxy. It does not
model coherent routes, dynamics, collision avoidance, communication, return to
base, or an optimality gap and therefore cannot admit a formal N2 claim.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..contracts import EpisodeSpec, ScenarioSpec, TargetManifest
from ..scene.catalogue import SceneCatalogue


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


@dataclass(frozen=True, slots=True)
class FleetReachabilityResult:
    scenario_hash: str
    episode_hash: str
    reachable_ids: frozenset[str]
    unreachable_ids: frozenset[str]
    route_distance_m: float
    evidence_kind: str = "capacity-proxy-v1"
    formal: bool = False
    optimality_gap: float | None = None

    def __post_init__(self) -> None:
        if not _is_sha256(self.scenario_hash) or not _is_sha256(self.episode_hash):
            raise ValueError("reachability identities must be lowercase SHA-256 digests")
        object.__setattr__(self, "reachable_ids", frozenset(self.reachable_ids))
        object.__setattr__(self, "unreachable_ids", frozenset(self.unreachable_ids))
        if self.reachable_ids & self.unreachable_ids:
            raise ValueError("reachable and unreachable target sets must be disjoint")
        if not math.isfinite(self.route_distance_m) or self.route_distance_m < 0.0:
            raise ValueError("route_distance_m must be finite and non-negative")
        if not self.evidence_kind:
            raise ValueError("evidence_kind must be non-empty")
        if self.formal:
            if self.optimality_gap is None or not math.isfinite(self.optimality_gap):
                raise ValueError("formal reachability requires a finite optimality gap")
            if self.optimality_gap < 0.0:
                raise ValueError("optimality_gap must be non-negative")
            if self.evidence_kind.startswith("capacity-proxy"):
                raise ValueError("a capacity proxy cannot claim formal reachability")
        elif self.optimality_gap is not None:
            if not math.isfinite(self.optimality_gap) or self.optimality_gap < 0.0:
                raise ValueError("optimality_gap must be finite and non-negative")

    def as_dict(self) -> dict:
        return {
            "scenario_hash": self.scenario_hash,
            "episode_hash": self.episode_hash,
            "reachable_ids": sorted(self.reachable_ids),
            "unreachable_ids": sorted(self.unreachable_ids),
            "route_distance_m": self.route_distance_m,
            "evidence_kind": self.evidence_kind,
            "formal": self.formal,
            "optimality_gap": self.optimality_gap,
        }


def compute_capacity_proxy(
    scenario: ScenarioSpec,
    episode: EpisodeSpec,
    manifest: TargetManifest,
    catalogue: SceneCatalogue,
) -> FleetReachabilityResult:
    """Return a non-formal diagnostic subset under a crude distance budget."""
    if manifest.scenario_hash != scenario.scenario_hash:
        raise ValueError("manifest and ScenarioSpec are not bound")
    if episode.scenario_hash != scenario.scenario_hash:
        raise ValueError("EpisodeSpec and ScenarioSpec are not bound")
    if episode.scenario_public_hash != scenario.public_hash:
        raise ValueError("EpisodeSpec public scenario binding is inconsistent")
    if scenario.catalogue_hash != catalogue.content_hash:
        raise ValueError("ScenarioSpec catalogue_hash does not match catalogue content")
    poses = {pose.pose_id: pose for pose in catalogue.legal_viewposes()}
    unknown_starts = set(episode.agent_start_pose_ids) - poses.keys()
    if unknown_starts:
        raise ValueError(f"unknown start ViewPose IDs: {sorted(unknown_starts)}")

    capacity_m = episode.fleet_size * episode.time_budget_s * 0.8
    ordered = sorted(
        manifest.targets, key=lambda target: (target.region, target.altitude_band, target.target_id)
    )
    distance = 0.0
    reachable: set[str] = set()
    for target in ordered:
        witnesses = [
            pose
            for pose in poses.values()
            if pose.visible_at_any_heading(target.position, episode.visibility)
            and catalogue.line_of_sight_clear(pose.position, target.position)
        ]
        if not witnesses:
            continue
        nearest_from_start = min(
            poses[start_id].position.distance(witness.position)
            for start_id in episode.agent_start_pose_ids
            for witness in witnesses
        )
        marginal = nearest_from_start + 3.0
        if distance + marginal <= capacity_m:
            reachable.add(target.target_id)
            distance += marginal
    return FleetReachabilityResult(
        scenario.scenario_hash,
        episode.episode_hash,
        frozenset(reachable),
        manifest.ids() - reachable,
        distance,
    )
