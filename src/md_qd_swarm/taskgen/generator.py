"""Generate hidden 3-D targets from a frozen scenario only."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from ..contracts import ScenarioSpec, Target, TargetManifest, Vec3
from ..scene.catalogue import SceneCatalogue, SupportSite


@dataclass(frozen=True, slots=True)
class _Candidate:
    point: Vec3
    site: SupportSite
    band: int
    witness_ids: tuple[str, ...]


def _witnesses(
    point: Vec3, scenario: ScenarioSpec, catalogue: SceneCatalogue
) -> tuple[str, ...]:
    return tuple(
        pose.pose_id
        for pose in catalogue.legal_viewposes()
        if pose.visible_at_any_heading(point, scenario.generation_visibility)
        and catalogue.line_of_sight_clear(pose.position, point)
    )


def _candidate_points(scenario: ScenarioSpec, catalogue: SceneCatalogue) -> list[_Candidate]:
    rng = random.Random(scenario.seed)
    spread = {"dispersed": (3.7, 4.8), "mixed": (3.3, 4.3), "clustered": (3.1, 3.7)}[
        scenario.density
    ]
    result: list[_Candidate] = []
    heights = (2.5, 6.5, 10.5, 14.5)
    for _site_index, site in enumerate(catalogue.support_sites):
        # Occupancy is measured scene input. Do not manufacture a passing floor.
        if site.occupancy < 0.08:
            continue
        for band, z in enumerate(heights):
            for angle_index in range(12):
                angle = 2.0 * math.pi * angle_index / 12.0
                radius = spread[0] + (spread[1] - spread[0]) * rng.random()
                # Bounded jitter keeps the 3-D samples near occupied structures.
                jitter = (rng.random() - 0.5) * 0.35
                point = Vec3(
                    site.center.x + radius * math.cos(angle) + jitter,
                    site.center.y + radius * math.sin(angle) + jitter,
                    z + (rng.random() - 0.5) * 0.45,
                )
                structural_distance = _horizontal_distance(site.center, point)
                clearance = structural_distance - site.radius_m
                # Reject samples that are too close to the support geometry before
                # visibility selection; otherwise a later target assertion can
                # fail after the candidate has already entered the route-independent pool.
                if not (clearance >= 0.75 and 2.0 <= structural_distance <= 8.0):
                    continue
                witnesses = _witnesses(point, scenario, catalogue)
                if len(witnesses) >= 2:
                    result.append(_Candidate(point, site, band, witnesses))
    return result


def _occlusion(scenario: ScenarioSpec, index: int) -> str:
    if scenario.occlusion == "low":
        return "low"
    if scenario.occlusion == "high":
        return "high" if index % 3 else "medium"
    return ("low", "medium", "high")[index % 3]


def _horizontal_distance(left: Vec3, right: Vec3) -> float:
    return ((left.x - right.x) ** 2 + (left.y - right.y) ** 2) ** 0.5


def _validate_scene_identity(scenario: ScenarioSpec, catalogue: SceneCatalogue) -> None:
    for name in ("scene_id", "layout_hash", "overlay_hash"):
        if getattr(scenario, name) != getattr(catalogue, name):
            raise ValueError(f"ScenarioSpec {name} does not match the frozen catalogue")
    if scenario.catalogue_hash != catalogue.content_hash:
        raise ValueError("ScenarioSpec catalogue_hash does not match catalogue content")


def generate_targets(scenario: ScenarioSpec, catalogue: SceneCatalogue) -> TargetManifest:
    """Create targets before any route, policy, or evaluator result exists."""
    _validate_scene_identity(scenario, catalogue)
    candidates = _candidate_points(scenario, catalogue)
    if len(candidates) < scenario.target_count:
        raise ValueError(
            "catalogue does not provide enough legal candidates near occupied structure"
        )

    # Round-robin site/band selection controls difficulty while preserving all height bands.
    selected: list[_Candidate] = []
    by_key: dict[tuple[str, int], list[_Candidate]] = {}
    for candidate in candidates:
        by_key.setdefault((candidate.site.region, candidate.band), []).append(candidate)
    keys = sorted(by_key)
    cursor = 0
    while len(selected) < scenario.target_count:
        key = keys[cursor % len(keys)]
        bucket = by_key[key]
        if bucket:
            selected.append(bucket.pop(0))
        cursor += 1
        if cursor > len(keys) * (scenario.target_count + 2):
            break

    # Enforce genuine 3-D separation. A later candidate can replace an over-close one.
    separated: list[_Candidate] = []
    for candidate in selected:
        if all(candidate.point.distance(previous.point) >= 1.75 for previous in separated):
            separated.append(candidate)
    if len(separated) < scenario.target_count:
        for candidate in candidates:
            if candidate in separated:
                continue
            if all(candidate.point.distance(previous.point) >= 1.75 for previous in separated):
                separated.append(candidate)
            if len(separated) == scenario.target_count:
                break
    if len(separated) < scenario.target_count:
        raise ValueError("target separation constraints leave too few targets")

    targets: list[Target] = []
    for index, candidate in enumerate(separated[: scenario.target_count]):
        structural_distance = _horizontal_distance(candidate.site.center, candidate.point)
        clearance = structural_distance - candidate.site.radius_m
        if not (clearance >= 0.75 and 2.0 <= structural_distance <= 8.0):
            raise AssertionError("generator emitted an illegal structural target")
        targets.append(
            Target(
                target_id=f"{scenario.scenario_hash[:10]}-t{index:03d}",
                position=candidate.point,
                region=candidate.site.region,
                altitude_band=candidate.band,
                occlusion_level=_occlusion(scenario, index),
                obstacle_clearance_m=clearance,
                structural_distance_m=structural_distance,
                local_occupancy=candidate.site.occupancy,
                witness_pose_ids=candidate.witness_ids,
            )
        )
    manifest = TargetManifest(
        scenario.scenario_hash, tuple(targets), scenario.generator_version
    )
    validate_manifest(scenario, catalogue, manifest)
    return manifest


def validate_manifest(
    scenario: ScenarioSpec, catalogue: SceneCatalogue, manifest: TargetManifest
) -> None:
    _validate_scene_identity(scenario, catalogue)
    if manifest.scenario_hash != scenario.scenario_hash or not manifest.private:
        raise ValueError("target manifest is not bound to this private ScenarioSpec")
    if manifest.generator_version != scenario.generator_version:
        raise ValueError("target manifest generator version contradicts ScenarioSpec")
    if len(manifest.targets) != scenario.target_count:
        raise ValueError("target count mismatch")
    bands = {target.altitude_band for target in manifest.targets}
    if bands != {0, 1, 2, 3}:
        raise ValueError("stratified-4 requires all four non-empty altitude bands")
    seen: list[Vec3] = []
    for target in manifest.targets:
        witnesses = {
            pose.pose_id
            for pose in catalogue.legal_viewposes()
            if pose.visible_at_any_heading(target.position, scenario.generation_visibility)
            and catalogue.line_of_sight_clear(pose.position, target.position)
        }
        declared_witnesses = set(target.witness_pose_ids)
        if len(declared_witnesses) < 2 or declared_witnesses != witnesses:
            raise ValueError(
                f"target {target.target_id} does not contain the complete valid witness set"
            )
        if target.local_occupancy < 0.08:
            raise ValueError(f"target {target.target_id} is in open space")
        if target.obstacle_clearance_m < 0.75 or not 2.0 <= target.structural_distance_m <= 8.0:
            raise ValueError(f"target {target.target_id} violates structural clearance")
        if any(target.position.distance(other) < 1.75 for other in seen):
            raise ValueError("targets are too close in 3-D")
        seen.append(target.position)
