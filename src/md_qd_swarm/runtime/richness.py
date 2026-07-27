"""Target-free diagnostics for whether a candidate pool can support QD."""

from __future__ import annotations

import math
import statistics
from collections import Counter
from dataclasses import asdict, dataclass

from ..contracts import PublicEpisodeSpec
from ..method.qdr import RouteCandidate
from ..native_evidence import (
    MAX_MAIN_EFFECTIVE_2D_SINGLE_HEIGHT_FRACTION,
    NativeGeometryScan,
    NativeTarget,
)
from ..route_cooperation import audit_route_cooperation
from ..scene.catalogue import SceneCatalogue
from .local_belief import OnlineCandidateBundle
from .receipts import realized_descriptor_evidence_hash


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
class RealizedDescriptorSpreadAudit:
    """Compare planned and evidence-backed descriptor occupancy.

    A planned archive can look diverse while execution maps every candidate to
    one realised cell.  This diagnostic keeps those quantities separate.
    """

    candidate_count: int
    planned_cell_count: int
    realized_cell_count: int
    planned_entropy: float
    realized_entropy: float
    realized_to_planned_cell_ratio: float
    minimum_realized_cell_count: int
    admitted: bool
    formal: bool = False
    formal_blocker: str = "requires native receipts and applied-pose evidence"

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PrefixDescriptorSpreadAudit:
    """Stress planned candidates against partial physical execution.

    This is intentionally a CPU diagnostic.  It uses only public route poses
    and communication events, but it exposes the common failure mode where a
    rich planned pool maps to a few cells once guards, timeout, or early
    termination retain only route prefixes.
    """

    completion_fractions: tuple[float, ...]
    planned_cell_count: int
    realized_cell_counts: dict[str, int]
    realized_to_planned_ratios: dict[str, float]
    minimum_realized_cell_count: int
    admitted: bool
    formal: bool = False
    formal_blocker: str = "requires native applied-pose and packet receipts"

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class OnlineCandidateDiversityAudit:
    """Measure selectable online-route diversity without hidden task truth."""

    candidate_count: int
    legal_candidate_count: int
    legal_candidate_fraction: float
    unique_legal_route_count: int
    occupied_legal_descriptor_cell_count: int
    legal_descriptor_cell_entropy: float
    legal_role_signature_count: int
    legal_communication_signature_count: int
    minimum_pairwise_descriptor_distance: float
    median_pairwise_descriptor_distance: float
    minimum_pairwise_route_jaccard_distance: float
    median_pairwise_route_jaccard_distance: float
    planned_diversity_admitted: bool
    formal: bool = False
    formal_blocker: str = "requires native applied-pose and packet receipt spread"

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
    low_structure_high_span_mismatch_count: int
    effective_2d_single_height_fraction: float | None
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
    effective_2d_single_height_fraction: float | None = None,
    maximum_effective_2d_single_height_fraction: float = (
        MAX_MAIN_EFFECTIVE_2D_SINGLE_HEIGHT_FRACTION
    ),
) -> NativeTargetRichnessAudit:
    """Measure native 3-D and structural variety without exposing target IDs."""

    if len(targets) < 2:
        raise ValueError("native target richness requires at least two targets")
    if minimum_structure_types < 1 or minimum_support_domains < 1:
        raise ValueError("native richness minima must be positive")
    if not 0.0 < maximum_effective_2d_single_height_fraction <= 1.0:
        raise ValueError("effective 2-D threshold must be in (0, 1]")
    if effective_2d_single_height_fraction is not None and not (
        0.0 <= effective_2d_single_height_fraction <= 1.0
    ):
        raise ValueError("effective 2-D visibility fraction must be in [0, 1]")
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
        and (
            effective_2d_single_height_fraction is None
            or effective_2d_single_height_fraction
            < maximum_effective_2d_single_height_fraction
        )
    )
    structural = (
        len(type_counts) >= minimum_structure_types
        and len(set(domain_values)) >= minimum_support_domains
        and _normalized_entropy(tuple(type_counts.elements())) >= 0.5
    )
    mismatch_count = 0
    for target in targets:
        domain = next((item for item in scan.domains if item.domain_id == target.domain_id), None)
        if domain is None:
            raise ValueError(f"target references unknown support domain {target.domain_id}")
        if not domain.geometry.minimum[2] <= target.position[2] <= domain.geometry.maximum[2]:
            mismatch_count += 1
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
        mismatch_count,
        effective_2d_single_height_fraction,
        three_dimensional,
        structural,
        three_dimensional and structural and mismatch_count == 0,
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


def audit_online_candidate_diversity(
    bundle: OnlineCandidateBundle,
    legal_mask: tuple[bool, ...],
    *,
    descriptor_bins: int = 8,
    minimum_legal_candidates: int = 4,
    minimum_descriptor_cells: int = 4,
    minimum_role_signatures: int = 4,
    minimum_communication_signatures: int = 2,
    minimum_median_route_jaccard_distance: float = 0.5,
) -> OnlineCandidateDiversityAudit:
    """Audit diversity in the routes the selector can actually execute.

    Route distance uses public frontier source cells rather than opaque pose
    IDs, and communication signatures encode event placement along each route.
    Thus renamed transit poses or longer paths cannot manufacture diversity.
    """

    if len(legal_mask) != len(bundle.candidates):
        raise ValueError("online diversity legal mask must align with candidates")
    if descriptor_bins < 2:
        raise ValueError("descriptor_bins must be at least two")
    for name, value in (
        ("minimum_legal_candidates", minimum_legal_candidates),
        ("minimum_descriptor_cells", minimum_descriptor_cells),
        ("minimum_role_signatures", minimum_role_signatures),
        ("minimum_communication_signatures", minimum_communication_signatures),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not 0.0 <= minimum_median_route_jaccard_distance <= 1.0:
        raise ValueError("minimum route Jaccard distance must be in [0, 1]")
    legal = tuple(
        candidate
        for candidate, admitted in zip(bundle.candidates, legal_mask, strict=True)
        if admitted
    )
    if not legal:
        raise ValueError("online diversity requires at least one legal candidate")
    pose_by_id = {row.pose_id: row for row in bundle.pose_table}

    def descriptor_cell(candidate: RouteCandidate) -> tuple[int, int, int]:
        return tuple(
            min(descriptor_bins - 1, int(float(value) * descriptor_bins))
            for value in candidate.descriptor
        )  # type: ignore[return-value]

    def frontier_footprint(
        candidate: RouteCandidate,
    ) -> frozenset[tuple[int, tuple[int, int, int]]]:
        return frozenset(
            (agent_index, pose_by_id[pose_id].source_frontier_cell)
            for agent_index, route in enumerate(candidate.agent_route_pose_ids)
            for pose_id in route
            if pose_by_id[pose_id].viewpoint_kind == "frontier"
        )

    def communication_signature(candidate: RouteCandidate) -> tuple[tuple[float, ...], ...]:
        rows: list[tuple[float, ...]] = []
        for route, events in zip(
            candidate.agent_route_pose_ids,
            candidate.agent_communication_pose_ids,
            strict=True,
        ):
            indices = {pose_id: index for index, pose_id in enumerate(route)}
            denominator = max(1, len(route) - 1)
            rows.append(
                tuple(round(indices[event] / denominator, 6) for event in events)
            )
        return tuple(rows)

    cells = tuple(descriptor_cell(candidate) for candidate in legal)
    roles = {
        tuple(value.split(":", 1)[0] for value in candidate.agent_region_subtask_ids)
        for candidate in legal
    }
    communication = {communication_signature(candidate) for candidate in legal}
    descriptor_distances = tuple(
        math.dist(first.descriptor, second.descriptor)
        for index, first in enumerate(legal)
        for second in legal[index + 1 :]
    )
    footprints = tuple(frontier_footprint(candidate) for candidate in legal)
    route_distances = tuple(
        1.0 - len(first & second) / max(1, len(first | second))
        for index, first in enumerate(footprints)
        for second in footprints[index + 1 :]
    )
    minimum_descriptor_distance = min(descriptor_distances, default=0.0)
    median_descriptor_distance = statistics.median(descriptor_distances or (0.0,))
    minimum_route_distance = min(route_distances, default=0.0)
    median_route_distance = statistics.median(route_distances or (0.0,))
    unique_routes = len({candidate.digest() for candidate in legal})
    admitted = (
        len(legal) >= minimum_legal_candidates
        and unique_routes == len(legal)
        and len(set(cells)) >= minimum_descriptor_cells
        and len(roles) >= minimum_role_signatures
        and len(communication) >= minimum_communication_signatures
        and median_route_distance >= minimum_median_route_jaccard_distance
    )
    return OnlineCandidateDiversityAudit(
        len(bundle.candidates),
        len(legal),
        len(legal) / len(bundle.candidates),
        unique_routes,
        len(set(cells)),
        _normalized_entropy(cells),
        len(roles),
        len(communication),
        minimum_descriptor_distance,
        median_descriptor_distance,
        minimum_route_distance,
        median_route_distance,
        admitted,
    )


def audit_realized_descriptor_spread(
    planned_descriptors: tuple[tuple[float, float, float], ...],
    realized_descriptors: tuple[tuple[float, float, float], ...],
    *,
    descriptor_bins: int = 8,
    minimum_realized_cell_count: int = 4,
) -> RealizedDescriptorSpreadAudit:
    """Fail a QD richness claim when execution collapses its descriptors."""
    if not planned_descriptors or len(planned_descriptors) != len(realized_descriptors):
        raise ValueError("planned and realized descriptor samples must be paired")
    if descriptor_bins < 2 or minimum_realized_cell_count < 1:
        raise ValueError("descriptor bins and minimum realized cells must be positive")

    def cell(value: tuple[float, float, float]) -> tuple[int, int, int]:
        if len(value) != 3 or any(
            not math.isfinite(float(item)) or not 0.0 <= float(item) <= 1.0
            for item in value
        ):
            raise ValueError("descriptor values must contain three finite values in [0, 1]")
        return tuple(
            min(descriptor_bins - 1, int(float(item) * descriptor_bins)) for item in value
        )  # type: ignore[return-value]

    planned_cells = tuple(cell(value) for value in planned_descriptors)
    realized_cells = tuple(cell(value) for value in realized_descriptors)
    planned_count = len(set(planned_cells))
    realized_count = len(set(realized_cells))
    ratio = realized_count / max(1, planned_count)
    return RealizedDescriptorSpreadAudit(
        len(planned_descriptors),
        planned_count,
        realized_count,
        _normalized_entropy(planned_cells),
        _normalized_entropy(realized_cells),
        ratio,
        minimum_realized_cell_count,
        realized_count >= minimum_realized_cell_count,
    )


def audit_candidate_prefix_spread(
    catalogue: SceneCatalogue,
    candidates: tuple[RouteCandidate, ...],
    *,
    completion_fractions: tuple[float, ...] = (1.0, 0.75, 0.5, 0.25),
    descriptor_bins: int = 8,
    minimum_realized_cell_count: int = 4,
) -> PrefixDescriptorSpreadAudit:
    """Compute realised descriptor cells after deterministic route truncation.

    The result is a falsification probe, not N3/N4/N5 evidence.  It is useful
    before Isaac execution because a candidate pool that collapses under a
    prefix already cannot support a robust online archive under timeouts or
    guard interventions.
    """

    if not candidates:
        raise ValueError("prefix spread requires a non-empty candidate pool")
    if not completion_fractions or any(
        not math.isfinite(float(value)) or not 0.0 < float(value) <= 1.0
        for value in completion_fractions
    ):
        raise ValueError("completion fractions must be finite values in (0, 1]")
    if descriptor_bins < 2 or minimum_realized_cell_count < 1:
        raise ValueError("descriptor bins and minimum realized cells must be positive")
    pose_map = {pose.pose_id: pose for pose in catalogue.legal_viewposes()}

    def cell(descriptor: tuple[float, float, float]) -> tuple[int, int, int]:
        return tuple(
            min(descriptor_bins - 1, int(max(0.0, min(0.999999, float(value))) * descriptor_bins))
            for value in descriptor
        )  # type: ignore[return-value]

    planned_cells = {cell(candidate.descriptor) for candidate in candidates}
    realized_cell_counts: dict[str, int] = {}
    ratios: dict[str, float] = {}
    for fraction in completion_fractions:
        realized_cells: set[tuple[int, int, int]] = set()
        for candidate in candidates:
            routes = tuple(
                route[: max(1, math.ceil(len(route) * float(fraction)))]
                for route in candidate.agent_route_pose_ids
            )
            positions = tuple(
                tuple(pose_map[pose_id].position.as_tuple() for pose_id in route)
                for route in routes
            )
            commanded_events = sum(len(events) for events in candidate.agent_communication_pose_ids)
            successful_events = sum(
                sum(event in route for event in events)
                for route, events in zip(
                    routes, candidate.agent_communication_pose_ids, strict=True
                )
            )
            descriptor, _ = realized_descriptor_evidence_hash(
                positions,
                bounds_min=catalogue.bounds_min.as_tuple(),
                bounds_max=catalogue.bounds_max.as_tuple(),
                successful_communication_events=successful_events,
                commanded_communication_events=commanded_events,
            )
            realized_cells.add(cell(descriptor))
        key = f"{float(fraction):g}"
        realized_cell_counts[key] = len(realized_cells)
        ratios[key] = len(realized_cells) / max(1, len(planned_cells))
    admitted = all(
        count >= minimum_realized_cell_count for count in realized_cell_counts.values()
    )
    return PrefixDescriptorSpreadAudit(
        tuple(float(value) for value in completion_fractions),
        len(planned_cells),
        realized_cell_counts,
        ratios,
        minimum_realized_cell_count,
        admitted,
    )


def effective_2d_visibility_fraction(
    all_height_visible_target_count: int,
    best_single_height_visible_target_count: int,
) -> float:
    """Return how much N1 a single flight plane explains.

    Values near one are an effective 2-D task even if target coordinates have
    a large nominal z span.  This metric is diagnostic and never changes N0.
    """
    if all_height_visible_target_count <= 0:
        raise ValueError("all-height visible count must be positive")
    if not 0 <= best_single_height_visible_target_count <= all_height_visible_target_count:
        raise ValueError("single-height visible count is inconsistent")
    return best_single_height_visible_target_count / all_height_visible_target_count
