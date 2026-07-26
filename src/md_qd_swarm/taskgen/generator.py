"""Generate method-independent, continuously sampled three-dimensional SAR targets."""

from __future__ import annotations

import math
import random
import statistics
from dataclasses import dataclass
from functools import lru_cache

from ..contracts import ScenarioSpec, Target, TargetManifest, Vec3
from ..scene.catalogue import SceneCatalogue, SupportSite
from ..scene.visibility import VisibilityEvidence, measure_generation_exposure

_MIN_CLEARANCE_M = 0.75
_MIN_LOCAL_OCCUPANCY = 0.08
_MIN_NORMALIZED_VERTICAL_SPAN = 0.20
_MIN_NORMALIZED_VERTICAL_STD = 0.05
_OCCUPANCY_EVIDENCE_VERSION = "structural-proximity-v1"


@dataclass(frozen=True, slots=True)
class _Candidate:
    point: Vec3
    site: SupportSite
    altitude_band: int
    clearance_m: float
    structural_distance_m: float
    local_occupancy: float
    visibility: VisibilityEvidence


@dataclass(frozen=True, slots=True)
class _Selection:
    candidate: _Candidate
    spatial_component: str
    cluster_id: str | None


def _sample_height(
    rng: random.Random,
    scenario: ScenarioSpec,
    catalogue: SceneCatalogue,
    support: SupportSite,
) -> tuple[float, int]:
    """Sample a target height inside the selected structure's vertical envelope.

    The old generator sampled z from the whole scene before validating the
    selected support.  That allowed a target to float several metres above a
    low structure and made the nominally 3-D distribution physically
    meaningless.  A target is now constrained to the support's measured
    vertical interval, with the same clearance margin used at scene bounds.
    """
    support_low = support.center.z - support.height_m / 2.0
    support_high = support.center.z + support.height_m / 2.0
    low = max(catalogue.bounds_min.z + _MIN_CLEARANCE_M, support_low + _MIN_CLEARANCE_M)
    high = min(catalogue.bounds_max.z - _MIN_CLEARANCE_M, support_high - _MIN_CLEARANCE_M)
    if high <= low:
        raise ValueError(f"support site {support.site_id} has no usable vertical target interval")
    scene_low = catalogue.bounds_min.z + _MIN_CLEARANCE_M
    scene_high = catalogue.bounds_max.z - _MIN_CLEARANCE_M
    scene_span = scene_high - scene_low
    if scene_span <= 0.0:
        raise ValueError("scene has no vertically usable target volume")
    if scenario.vertical_profile == "low-heavy":
        normalized = rng.betavariate(0.8, 5.0)
    elif scenario.vertical_profile == "balanced-3d":
        normalized = rng.random()
    elif scenario.vertical_profile == "high-access":
        normalized = rng.betavariate(5.0, 0.8)
    else:
        band = rng.randrange(4)
        target_normalized = (band + rng.random()) / 4.0
        # Stratified-4 remains a diagnostic profile, but it must still obey
        # the selected structure's vertical envelope.  Project the requested
        # global band into the legal local interval instead of floating the
        # target outside its support.
        desired_z = scene_low + target_normalized * scene_span
        normalized = min(1.0, max(0.0, (desired_z - low) / max(high - low, 1e-9)))
    z = low + normalized * (high - low)
    global_normalized = (z - scene_low) / scene_span
    altitude_band = min(3, int(min(0.999999, max(0.0, global_normalized)) * 4.0))
    return z, altitude_band


def _actual_altitude_band(point: Vec3, catalogue: SceneCatalogue) -> int:
    low = catalogue.bounds_min.z + _MIN_CLEARANCE_M
    high = catalogue.bounds_max.z - _MIN_CLEARANCE_M
    if not low <= point.z <= high:
        raise ValueError("target z is outside the usable vertical interval")
    normalized = (point.z - low) / (high - low)
    return min(3, int(min(0.999999, normalized) * 4.0))


def _inside_bounds(point: Vec3, catalogue: SceneCatalogue) -> bool:
    return (
        catalogue.bounds_min.x <= point.x <= catalogue.bounds_max.x
        and catalogue.bounds_min.y <= point.y <= catalogue.bounds_max.y
        and catalogue.bounds_min.z <= point.z <= catalogue.bounds_max.z
    )


def _candidate_pool(scenario: ScenarioSpec, catalogue: SceneCatalogue) -> list[_Candidate]:
    rng = random.Random(scenario.seed)
    attempts = max(4096, scenario.target_count * 96)
    result: list[_Candidate] = []
    for _ in range(attempts):
        anchor = rng.choice(catalogue.support_sites)
        angle = rng.random() * 2.0 * math.pi
        clearance_draw = rng.betavariate(1.5, 2.5)
        radial_clearance = _MIN_CLEARANCE_M + clearance_draw * (
            scenario.max_structure_clearance_m - _MIN_CLEARANCE_M
        )
        radius = anchor.radius_m + radial_clearance
        z, altitude_band = _sample_height(rng, scenario, catalogue, anchor)
        point = Vec3(
            anchor.center.x + radius * math.cos(angle),
            anchor.center.y + radius * math.sin(angle),
            z,
        )
        if not _inside_bounds(point, catalogue):
            continue
        site, clearance = catalogue.nearest_support_surface(point)
        if not _MIN_CLEARANCE_M <= clearance <= scenario.max_structure_clearance_m:
            continue
        occupancy = catalogue.local_structural_occupancy(point)
        if occupancy < _MIN_LOCAL_OCCUPANCY:
            continue
        evidence = measure_generation_exposure(point, catalogue)
        if len(evidence.visible_pose_ids) < 2 or evidence.nearest_witness_distance_m is None:
            continue
        result.append(
            _Candidate(
                point,
                site,
                altitude_band,
                clearance,
                site.center.distance(point),
                occupancy,
                evidence,
            )
        )
    if len(result) < scenario.target_count * 3:
        raise ValueError("catalogue does not provide enough legal three-dimensional candidates")
    return result


def _occlusion_pool(candidates: list[_Candidate], level: str) -> list[_Candidate]:
    ordered = sorted(candidates, key=lambda item: item.visibility.difficulty_score)
    one_third = len(ordered) // 3
    if level == "low":
        selected = ordered[:one_third]
    elif level == "medium":
        selected = ordered[one_third : 2 * one_third]
    else:
        selected = ordered[2 * one_third :]
    if not selected:
        raise ValueError(f"no candidates in requested geometric occlusion stratum {level}")
    return selected


def _compatible(
    candidate: _Candidate, selected: tuple[_Selection, ...], separation_m: float
) -> bool:
    return all(
        candidate.point.distance(item.candidate.point) >= separation_m for item in selected
    )


def _select_dispersed(
    pool: list[_Candidate],
    count: int,
    separation_m: float,
    rng: random.Random,
    existing: tuple[_Selection, ...] = (),
    required_band_count: int = 3,
) -> list[_Selection]:
    candidates = list(pool)
    rng.shuffle(candidates)
    selected = list(existing)
    while len(selected) < len(existing) + count:
        viable = [
            candidate
            for candidate in candidates
            if _compatible(candidate, tuple(selected), separation_m)
        ]
        if not viable:
            raise ValueError("dispersed hard-core process cannot satisfy target separation")
        occupied_bands = {item.candidate.altitude_band for item in selected}
        if len(occupied_bands) < required_band_count:
            unseen_band_candidates = [
                candidate
                for candidate in viable
                if candidate.altitude_band not in occupied_bands
            ]
            if unseen_band_candidates:
                viable = unseen_band_candidates
        if not selected:
            chosen = viable[0]
        else:
            chosen = max(
                viable,
                key=lambda candidate: min(
                    candidate.point.distance(item.candidate.point) for item in selected
                ),
            )
        selected.append(_Selection(chosen, "dispersed", None))
        candidates.remove(chosen)
    return selected[len(existing) :]


def _cluster_centres(
    pool: list[_Candidate],
    count: int,
    rng: random.Random,
    required_band_count: int,
    radius_m: float,
) -> tuple[_Candidate, ...]:
    shuffled = list(pool)
    rng.shuffle(shuffled)
    neighbour_count = {
        id(candidate): sum(
            other.point.distance(candidate.point) <= radius_m for other in pool
        )
        for candidate in pool
    }
    centres = [
        max(
            shuffled,
            key=lambda candidate: (neighbour_count[id(candidate)], rng.random()),
        )
    ]
    shuffled.remove(centres[0])
    while len(centres) < count:
        occupied_bands = {centre.altitude_band for centre in centres}
        eligible = shuffled
        if len(occupied_bands) < min(required_band_count, count):
            unseen = [
                candidate
                for candidate in shuffled
                if candidate.altitude_band not in occupied_bands
            ]
            if unseen:
                eligible = unseen
        chosen = max(
            eligible,
            key=lambda candidate: min(
                candidate.point.distance(centre.point) for centre in centres
            )
            + 0.2 * neighbour_count[id(candidate)],
        )
        centres.append(chosen)
        shuffled.remove(chosen)
    return tuple(centres)


def _cluster_schedule(count: int, centre_count: int, rng: random.Random) -> list[int]:
    schedule = list(range(min(count, centre_count)))
    weights = [0.7 + 0.6 * rng.random() for _ in range(centre_count)]
    schedule.extend(rng.choices(range(centre_count), weights=weights, k=count - len(schedule)))
    rng.shuffle(schedule)
    return schedule


def _select_clustered(
    pool: list[_Candidate],
    count: int,
    scenario: ScenarioSpec,
    rng: random.Random,
    existing: tuple[_Selection, ...] = (),
) -> list[_Selection]:
    required_band_count = 4 if scenario.vertical_profile == "stratified-4" else 3
    centres = _cluster_centres(
        pool,
        scenario.cluster_count,
        rng,
        required_band_count,
        scenario.cluster_radius_m,
    )
    buckets: list[list[_Candidate]] = []
    for centre in centres:
        bucket = [
            candidate
            for candidate in pool
            if candidate.point.distance(centre.point) <= scenario.cluster_radius_m
        ]
        rng.shuffle(bucket)
        bucket.sort(key=lambda candidate: candidate.point.distance(centre.point))
        buckets.append(bucket)

    selected = list(existing)
    new_items: list[_Selection] = []
    for centre_index in _cluster_schedule(count, len(centres), rng):
        bucket = buckets[centre_index]
        chosen = next(
            (
                candidate
                for candidate in bucket
                if _compatible(candidate, tuple(selected), scenario.min_target_separation_m)
            ),
            None,
        )
        if chosen is None:
            alternatives = [
                candidate
                for candidates in buckets
                for candidate in candidates
                if _compatible(candidate, tuple(selected), scenario.min_target_separation_m)
            ]
            if not alternatives:
                raise ValueError(
                    "cluster process cannot satisfy count, radius, and separation together"
                )
            chosen = min(
                alternatives,
                key=lambda candidate: min(
                    candidate.point.distance(centre.point) for centre in centres
                ),
            )
            centre_index = min(
                range(len(centres)),
                key=lambda index: chosen.point.distance(centres[index].point),
            )
        item = _Selection(chosen, "clustered", f"cluster-{centre_index}")
        selected.append(item)
        new_items.append(item)
        for bucket in buckets:
            if chosen in bucket:
                bucket.remove(chosen)
    required_cluster_bands = min(required_band_count, count)
    while len({item.candidate.altitude_band for item in new_items}) < required_cluster_bands:
        occupied = {item.candidate.altitude_band for item in new_items}
        missing_bands = set(range(4)) - occupied
        band_counts = {
            band: sum(item.candidate.altitude_band == band for item in new_items)
            for band in occupied
        }
        replaced = False
        for missing_band in sorted(missing_bands):
            for replace_index, old_item in enumerate(new_items):
                if band_counts[old_item.candidate.altitude_band] <= 1:
                    continue
                others = (
                    *existing,
                    *(item for index, item in enumerate(new_items) if index != replace_index),
                )
                alternatives = [
                    (centre_index, candidate)
                    for centre_index, bucket in enumerate(buckets)
                    for candidate in bucket
                    if candidate.altitude_band == missing_band
                    and _compatible(candidate, others, scenario.min_target_separation_m)
                ]
                if not alternatives:
                    continue
                centre_index, chosen = min(
                    alternatives,
                    key=lambda pair: pair[1].point.distance(centres[pair[0]].point),
                )
                new_items[replace_index] = _Selection(
                    chosen, "clustered", f"cluster-{centre_index}"
                )
                replaced = True
                break
            if replaced:
                break
        if not replaced:
            raise ValueError("cluster process cannot maintain three-dimensional coverage")
    return new_items


def _select_targets(
    pool: list[_Candidate], scenario: ScenarioSpec
) -> tuple[_Selection, ...]:
    rng = random.Random(scenario.seed ^ 0x5A17D3)
    required_band_count = 4 if scenario.vertical_profile == "stratified-4" else 3
    if scenario.spatial_pattern == "dispersed":
        return tuple(
            _select_dispersed(
                pool,
                scenario.target_count,
                scenario.min_target_separation_m,
                rng,
                required_band_count=required_band_count,
            )
        )
    clustered_count = round(scenario.target_count * scenario.cluster_fraction)
    clustered = _select_clustered(pool, clustered_count, scenario, rng)
    if scenario.spatial_pattern == "clustered":
        return tuple(clustered)
    dispersed = _select_dispersed(
        pool,
        scenario.target_count - clustered_count,
        scenario.min_target_separation_m,
        rng,
        tuple(clustered),
        required_band_count,
    )
    return tuple((*clustered, *dispersed))


def _validate_scene_identity(scenario: ScenarioSpec, catalogue: SceneCatalogue) -> None:
    for name in ("scene_id", "layout_hash", "overlay_hash"):
        if getattr(scenario, name) != getattr(catalogue, name):
            raise ValueError(f"ScenarioSpec {name} does not match the frozen catalogue")
    if scenario.catalogue_hash != catalogue.content_hash:
        raise ValueError("ScenarioSpec catalogue_hash does not match catalogue content")


@lru_cache(maxsize=128)
def generate_targets(scenario: ScenarioSpec, catalogue: SceneCatalogue) -> TargetManifest:
    """Create N0 before any route, policy, episode sensor, or evaluator result exists."""
    _validate_scene_identity(scenario, catalogue)
    candidates = _occlusion_pool(_candidate_pool(scenario, catalogue), scenario.occlusion)
    selections = _select_targets(candidates, scenario)
    targets = tuple(
        Target(
            target_id=f"{scenario.scenario_hash[:10]}-t{index:03d}",
            position=item.candidate.point,
            region=item.candidate.site.region,
            altitude_band=item.candidate.altitude_band,
            occlusion_level=scenario.occlusion,
            obstacle_clearance_m=item.candidate.clearance_m,
            structural_distance_m=item.candidate.structural_distance_m,
            local_occupancy=item.candidate.local_occupancy,
            structure_type=item.candidate.site.structure_type,
            spatial_component=item.spatial_component,
            cluster_id=item.cluster_id,
            eligible_pose_count=len(item.candidate.visibility.eligible_pose_ids),
            blocked_pose_count=len(item.candidate.visibility.blocked_pose_ids),
            occlusion_ratio=item.candidate.visibility.occlusion_ratio,
            visible_azimuth_span_deg=item.candidate.visibility.visible_azimuth_span_deg,
            nearest_witness_distance_m=float(
                item.candidate.visibility.nearest_witness_distance_m
            ),
            visibility_evidence_kind=item.candidate.visibility.evidence_kind,
            occupancy_evidence_kind=(
                f"{catalogue.geometry_evidence_kind}:{_OCCUPANCY_EVIDENCE_VERSION}"
            ),
            witness_pose_ids=item.candidate.visibility.visible_pose_ids,
        )
        for index, item in enumerate(selections)
    )
    manifest = TargetManifest(scenario.scenario_hash, targets, scenario.generator_version)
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
    actual_bands = tuple(
        _actual_altitude_band(target.position, catalogue) for target in manifest.targets
    )
    for target, actual_band in zip(manifest.targets, actual_bands, strict=True):
        if target.altitude_band != actual_band:
            raise ValueError(
                f"target {target.target_id} altitude_band contradicts its actual z coordinate"
            )
    bands = set(actual_bands)
    required_band_count = 4 if scenario.vertical_profile == "stratified-4" else 3
    if len(bands) < required_band_count:
        raise ValueError("target manifest actual z coordinates are vertically collapsed")
    usable_z_span = (
        catalogue.bounds_max.z - catalogue.bounds_min.z - 2.0 * _MIN_CLEARANCE_M
    )
    z_values = tuple(target.position.z for target in manifest.targets)
    normalized_span = (max(z_values) - min(z_values)) / usable_z_span
    normalized_std = statistics.pstdev(z_values) / usable_z_span
    if normalized_span < _MIN_NORMALIZED_VERTICAL_SPAN:
        raise ValueError("target manifest actual z span is vertically collapsed")
    if normalized_std < _MIN_NORMALIZED_VERTICAL_STD:
        raise ValueError("target manifest actual z variance is vertically collapsed")
    expected_clustered = round(scenario.target_count * scenario.cluster_fraction)
    actual_clustered = sum(
        target.spatial_component == "clustered" for target in manifest.targets
    )
    if actual_clustered != expected_clustered:
        raise ValueError("target spatial components contradict ScenarioSpec")

    seen: list[Vec3] = []
    expected_occupancy_kind = (
        f"{catalogue.geometry_evidence_kind}:{_OCCUPANCY_EVIDENCE_VERSION}"
    )
    for target in manifest.targets:
        if not _inside_bounds(target.position, catalogue):
            raise ValueError(f"target {target.target_id} is outside scene bounds")
        site, clearance = catalogue.nearest_support_surface(target.position)
        occupancy = catalogue.local_structural_occupancy(target.position)
        evidence = measure_generation_exposure(target.position, catalogue)
        if target.structure_type != site.structure_type or target.region != site.region:
            raise ValueError(f"target {target.target_id} has incorrect structural provenance")
        if not math.isclose(target.obstacle_clearance_m, clearance, abs_tol=1e-9):
            raise ValueError(f"target {target.target_id} has incorrect obstacle clearance")
        if not math.isclose(
            target.structural_distance_m,
            site.center.distance(target.position),
            abs_tol=1e-9,
        ):
            raise ValueError(f"target {target.target_id} has incorrect structural distance")
        if not _MIN_CLEARANCE_M <= clearance <= scenario.max_structure_clearance_m:
            raise ValueError(f"target {target.target_id} violates structural clearance")
        if not math.isclose(target.local_occupancy, occupancy, abs_tol=1e-9):
            raise ValueError(f"target {target.target_id} has incorrect local occupancy")
        if occupancy < _MIN_LOCAL_OCCUPANCY:
            raise ValueError(f"target {target.target_id} is too open")
        if tuple(target.witness_pose_ids) != evidence.visible_pose_ids:
            raise ValueError(f"target {target.target_id} has incorrect visibility witnesses")
        if len(target.witness_pose_ids) < 2:
            raise ValueError(f"target {target.target_id} has too few visibility witnesses")
        if (
            target.eligible_pose_count != len(evidence.eligible_pose_ids)
            or target.blocked_pose_count != len(evidence.blocked_pose_ids)
            or not math.isclose(target.occlusion_ratio, evidence.occlusion_ratio, abs_tol=1e-9)
            or not math.isclose(
                target.visible_azimuth_span_deg,
                evidence.visible_azimuth_span_deg,
                abs_tol=1e-9,
            )
            or not math.isclose(
                target.nearest_witness_distance_m,
                float(evidence.nearest_witness_distance_m),
                abs_tol=1e-9,
            )
        ):
            raise ValueError(f"target {target.target_id} has forged occlusion evidence")
        if target.occlusion_level != scenario.occlusion:
            raise ValueError(f"target {target.target_id} has incorrect occlusion stratum")
        expected_visibility_kind = (
            f"{catalogue.geometry_evidence_kind}:generation-exposure-v1"
        )
        if target.visibility_evidence_kind != expected_visibility_kind:
            raise ValueError(f"target {target.target_id} has incorrect visibility source")
        if target.occupancy_evidence_kind != expected_occupancy_kind:
            raise ValueError(f"target {target.target_id} has incorrect occupancy source")
        if any(
            target.position.distance(other) < scenario.min_target_separation_m
            for other in seen
        ):
            raise ValueError("targets are too close in three dimensions")
        seen.append(target.position)
