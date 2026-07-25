"""Mechanical distribution and N0-to-N1 diagnostics for frozen target manifests."""

from __future__ import annotations

import math
import statistics
from collections import Counter
from dataclasses import asdict, dataclass

from ..contracts import EpisodeSpec, TargetManifest
from ..scene.catalogue import SceneCatalogue
from ..scene.visibility import measure_visibility


def _normalized_entropy(values: list[str | int]) -> float:
    counts = Counter(values)
    if len(counts) <= 1:
        return 0.0
    total = len(values)
    entropy = -sum(
        (count / total) * math.log(count / total) for count in counts.values()
    )
    return entropy / math.log(len(counts))


@dataclass(frozen=True, slots=True)
class DistributionDiagnostics:
    target_count: int
    mean_nearest_neighbour_3d_m: float
    median_nearest_neighbour_3d_m: float
    close_pair_fraction_5m: float
    z_min_m: float
    z_max_m: float
    z_span_m: float
    z_standard_deviation_m: float
    unique_z_count: int
    occupied_altitude_band_count: int
    altitude_entropy: float
    region_entropy: float
    clustered_fraction: float
    mean_occlusion_ratio: float
    mean_generation_witness_count: float

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class VisibilityAudit:
    n0_count: int
    n1_count: int
    n1_ratio: float
    n0_minus_n1_ids: tuple[str, ...]
    n0_by_altitude_band: dict[int, int]
    visible_by_altitude_band: dict[int, int]
    visible_altitude_band_count: int
    minimum_n1_ratio: float
    minimum_visible_altitude_bands: int
    admitted: bool
    evidence_kind: str
    formal: bool = False
    formal_blocker: str = "requires native raycast/depth and ViewPose convergence evidence"

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class VerticalSpreadDiagnostics:
    """Actual-coordinate 3-D guard; altitude labels are never trusted alone."""

    usable_z_span_m: float
    z_span_m: float
    z_standard_deviation_m: float
    normalized_z_span: float
    normalized_z_standard_deviation: float
    actual_altitude_band_counts: dict[int, int]

    def as_dict(self) -> dict:
        return asdict(self)


def distribution_diagnostics(manifest: TargetManifest) -> DistributionDiagnostics:
    points = tuple(target.position for target in manifest.targets)
    if len(points) < 2:
        raise ValueError("distribution diagnostics require at least two targets")
    nearest = [
        min(point.distance(other) for other in points if other is not point)
        for point in points
    ]
    pair_distances = [
        left.distance(right)
        for index, left in enumerate(points)
        for right in points[index + 1 :]
    ]
    z_values = [point.z for point in points]
    return DistributionDiagnostics(
        len(points),
        statistics.fmean(nearest),
        statistics.median(nearest),
        sum(distance <= 5.0 for distance in pair_distances) / len(pair_distances),
        min(z_values),
        max(z_values),
        max(z_values) - min(z_values),
        statistics.pstdev(z_values),
        len({round(value, 6) for value in z_values}),
        len({target.altitude_band for target in manifest.targets}),
        _normalized_entropy([target.altitude_band for target in manifest.targets]),
        _normalized_entropy([target.region for target in manifest.targets]),
        sum(target.spatial_component == "clustered" for target in manifest.targets)
        / len(manifest.targets),
        statistics.fmean(target.occlusion_ratio for target in manifest.targets),
        statistics.fmean(len(target.witness_pose_ids) for target in manifest.targets),
    )


def vertical_spread_diagnostics(
    manifest: TargetManifest, catalogue: SceneCatalogue
) -> VerticalSpreadDiagnostics:
    if not manifest.targets:
        raise ValueError("vertical spread diagnostics require at least one target")
    low = catalogue.bounds_min.z + 0.75
    high = catalogue.bounds_max.z - 0.75
    usable_span = high - low
    if usable_span <= 0.0:
        raise ValueError("scene has no usable vertical target span")
    z_values = [target.position.z for target in manifest.targets]
    actual_bands = [
        min(3, int(max(0.0, min(0.999999, (z - low) / usable_span)) * 4.0))
        for z in z_values
    ]
    z_span = max(z_values) - min(z_values)
    z_std = statistics.pstdev(z_values)
    counts = Counter(actual_bands)
    return VerticalSpreadDiagnostics(
        usable_span,
        z_span,
        z_std,
        z_span / usable_span,
        z_std / usable_span,
        {band: counts.get(band, 0) for band in range(4)},
    )


def audit_episode_visibility(
    manifest: TargetManifest,
    episode: EpisodeSpec,
    catalogue: SceneCatalogue,
    *,
    minimum_n1_ratio: float = 0.9,
    minimum_visible_altitude_bands: int = 3,
) -> VisibilityAudit:
    if episode.scenario_hash != manifest.scenario_hash:
        raise ValueError("EpisodeSpec is not bound to the target manifest scenario")
    minimum_n1_ratio = float(minimum_n1_ratio)
    if not math.isfinite(minimum_n1_ratio) or not 0.0 <= minimum_n1_ratio <= 1.0:
        raise ValueError("minimum_n1_ratio must be finite and between zero and one")
    if (
        not isinstance(minimum_visible_altitude_bands, int)
        or isinstance(minimum_visible_altitude_bands, bool)
        or not 1 <= minimum_visible_altitude_bands <= 4
    ):
        raise ValueError("minimum_visible_altitude_bands must be an integer from one to four")
    visible_targets = tuple(
        target
        for target in manifest.targets
        if measure_visibility(target.position, catalogue, episode.visibility).visible_pose_ids
    )
    visible_ids = {target.target_id for target in visible_targets}
    n0_by_band = Counter(target.altitude_band for target in manifest.targets)
    by_band = Counter(target.altitude_band for target in visible_targets)
    visible_band_count = len(by_band)
    n1_ratio = len(visible_targets) / len(manifest.targets)
    return VisibilityAudit(
        len(manifest.targets),
        len(visible_targets),
        n1_ratio,
        tuple(sorted(manifest.ids() - visible_ids)),
        {band: n0_by_band.get(band, 0) for band in range(4)},
        {band: by_band.get(band, 0) for band in range(4)},
        visible_band_count,
        minimum_n1_ratio,
        minimum_visible_altitude_bands,
        n1_ratio >= minimum_n1_ratio
        and visible_band_count >= minimum_visible_altitude_bands,
        catalogue.geometry_evidence_kind,
    )
