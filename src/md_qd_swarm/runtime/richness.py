"""Target-free diagnostics for whether a candidate pool can support QD."""

from __future__ import annotations

import math
import statistics
from collections import Counter
from dataclasses import asdict, dataclass

from ..contracts import PublicEpisodeSpec
from ..method.qdr import RouteCandidate
from ..native_evidence import NativeGeometryScan, NativeTarget
from ..route_cooperation import audit_route_cooperation
from ..scene.catalogue import SceneCatalogue


def _normalized_entropy(values: tuple[object, ...]) -> float:
    counts = Counter(values)
    if len(counts) <= 1:
        return 0.0
    total = len(values)
    entropy = -sum((count / total) * math.log(count / total) for count in counts.values())
    return entropy / math.log(len(counts))


@dataclass(frozen=True, slots=True)
class CandidateRichnessAudit:
    candidate_count: int
    unique_route_count: int
    route_family_count: int
    unique_planned_descriptor_count: int
    occupied_descriptor_cell_count: int
    descriptor_cell_entropy: float
    minimum_exclusive_work_fraction: float
    geometry_admitted_count: int
    translated_or_rigid_copy_pair_count: int
    planned_richness_admitted: bool
    formal: bool = False
    formal_blocker: str = "requires native realised descriptor and N4/N5 receipt spread"

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class NativeTargetRichnessAudit:
    target_count: int
    unique_z_count: int
    z_span_m: float
    normalized_z_span: float
    z_standard_deviation_m: float
    occupied_altitude_band_count: int
    altitude_entropy: float
    structure_type_counts: dict[str, int]
    structure_type_entropy: float
    occupied_support_domain_count: int
    support_domain_entropy: float
    clustered_fraction: float
    mean_nearest_neighbour_3d_m: float
    mean_nearest_neighbour_xy_m: float
    mean_geometric_exposure_fraction: float
    three_dimensional_admitted: bool
    structural_richness_admitted: bool
    planned_richness_admitted: bool
    formal: bool = False
    formal_blocker: str = "requires converged native N1 and realised N4/N5 descriptor spread"

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def audit_native_target_richness(
    scan: NativeGeometryScan,
    targets: tuple[NativeTarget, ...],
    *,
    minimum_structure_types: int = 2,
    minimum_support_domains: int = 4,
) -> NativeTargetRichnessAudit:
    """Measure native 3-D and structural variety without exposing target IDs."""

    if len(targets) < 2:
        raise ValueError("native target richness requires at least two targets")
    if minimum_structure_types < 1 or minimum_support_domains < 1:
        raise ValueError("native richness minima must be positive")
    z_values = [target.position[2] for target in targets]
    vertical_span = scan.bounds.maximum[2] - scan.bounds.minimum[2]
    if vertical_span <= 0.0:
        raise ValueError("native scan vertical span must be positive")
    nearest_3d = []
    nearest_xy = []
    for index, target in enumerate(targets):
        others = [item for other_index, item in enumerate(targets) if other_index != index]
        nearest_3d.append(min(math.dist(target.position, other.position) for other in others))
        nearest_xy.append(
            min(math.dist(target.position[:2], other.position[:2]) for other in others)
        )
    type_counts = Counter(target.structure_type for target in targets)
    domain_values = tuple(target.domain_id for target in targets)
    altitude_values = tuple(target.altitude_band for target in targets)
    unique_z_count = len({round(value, 6) for value in z_values})
    normalized_z_span = (max(z_values) - min(z_values)) / vertical_span
    three_dimensional = (
        len(set(altitude_values)) >= 3
        and unique_z_count >= max(3, math.ceil(len(targets) / 2.0))
        and normalized_z_span >= 0.35
    )
    structural = (
        len(type_counts) >= minimum_structure_types
        and len(set(domain_values)) >= minimum_support_domains
        and _normalized_entropy(tuple(type_counts.elements())) >= 0.5
    )
    return NativeTargetRichnessAudit(
        len(targets),
        unique_z_count,
        max(z_values) - min(z_values),
        normalized_z_span,
        statistics.pstdev(z_values),
        len(set(altitude_values)),
        _normalized_entropy(altitude_values),
        dict(sorted(type_counts.items())),
        _normalized_entropy(tuple(type_counts.elements())),
        len(set(domain_values)),
        _normalized_entropy(domain_values),
        sum(target.spatial_component == "clustered" for target in targets) / len(targets),
        statistics.fmean(nearest_3d),
        statistics.fmean(nearest_xy),
        statistics.fmean(target.geometric_exposure_fraction for target in targets),
        three_dimensional,
        structural,
        three_dimensional and structural,
    )


def audit_candidate_richness(
    episode: PublicEpisodeSpec,
    catalogue: SceneCatalogue,
    candidates: tuple[RouteCandidate, ...],
    *,
    descriptor_bins: int = 8,
    minimum_route_families: int = 4,
    minimum_descriptor_cells: int = 4,
) -> CandidateRichnessAudit:
    """Measure planned diversity without targets, witnesses, oracle, or receipts."""
    if not candidates:
        raise ValueError("candidate richness requires a non-empty candidate pool")
    if descriptor_bins < 2:
        raise ValueError("descriptor_bins must be at least two")
    pose_map = {pose.pose_id: pose for pose in catalogue.legal_viewposes()}
    cells: list[tuple[int, int, int]] = []
    families: set[tuple[object, ...]] = set()
    minimum_exclusive = 1.0
    geometry_admitted = 0
    copy_pairs = 0
    for candidate in candidates:
        if len(candidate.agent_route_pose_ids) != episode.fleet_size:
            raise ValueError("candidate does not contain one route per fleet member")
        unknown = set(candidate.route_pose_ids) - pose_map.keys()
        if unknown:
            raise ValueError(f"candidate contains unknown public ViewPoses: {sorted(unknown)}")
        cells.append(
            tuple(
                min(descriptor_bins - 1, int(value * descriptor_bins))
                for value in candidate.descriptor
            )
        )
        per_agent = []
        for route in candidate.agent_route_pose_ids:
            poses = tuple(pose_map[pose_id] for pose_id in route)
            per_agent.append(
                (
                    len(route),
                    len({pose.region for pose in poses}),
                    min(pose.altitude_band for pose in poses),
                    max(pose.altitude_band for pose in poses),
                )
            )
        families.add(tuple(sorted(per_agent)))
        cooperation = audit_route_cooperation(
            episode, catalogue, candidate.agent_route_pose_ids
        )
        if cooperation.geometry_preflight_admitted:
            geometry_admitted += 1
        if cooperation.exclusive_work_fractions:
            minimum_exclusive = min(
                minimum_exclusive, min(cooperation.exclusive_work_fractions)
            )
        copy_pairs += len(cooperation.translated_similar_pairs)
        copy_pairs += len(cooperation.rigid_shape_similar_pairs)

    unique_routes = len({candidate.digest() for candidate in candidates})
    unique_descriptors = len({candidate.descriptor for candidate in candidates})
    occupied_cells = len(set(cells))
    admitted = (
        unique_routes == len(candidates)
        and len(families) >= minimum_route_families
        and occupied_cells >= minimum_descriptor_cells
        and geometry_admitted == len(candidates)
        and copy_pairs == 0
    )
    return CandidateRichnessAudit(
        len(candidates),
        unique_routes,
        len(families),
        unique_descriptors,
        occupied_cells,
        _normalized_entropy(tuple(cells)),
        minimum_exclusive,
        geometry_admitted,
        copy_pairs,
        admitted,
    )
