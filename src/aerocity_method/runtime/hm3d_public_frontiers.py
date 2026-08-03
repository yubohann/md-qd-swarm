"""Receipt-provenanced frontier extraction for target-free HM3D exploration.

The emitter is deliberately limited to the sparse public belief.  It creates
*proposals*, not collision certificates: the evaluator-side CF2X clearance
guard must still reject any route whose vehicle envelope cannot be flown.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

from aerocity_method.adapters.hm3d_baselines import PublicFrontier
from aerocity_method.contracts.io import finite_number, require_identifier
from aerocity_method.runtime.hm3d_belief import (
    FREE,
    UNKNOWN,
    PublicRangeRayReceipt,
    SparseVoxelBelief,
    VoxelKey,
)
from aerocity_method.runtime.hm3d_frontiers import extract_frontier_clusters

_FACE_OFFSETS: tuple[VoxelKey, ...] = (
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
)
_SHORT_RAY_PREFIX_DISTANCES_M: tuple[float, ...] = (0.25, 0.45)
_OCCUPIED_RAY_TERMINAL_STANDOFF_M = 0.75


def _neighbours(key: VoxelKey) -> tuple[VoxelKey, ...]:
    return tuple(
        (key[0] + offset[0], key[1] + offset[1], key[2] + offset[2])
        for offset in _FACE_OFFSETS
    )


def team_belief_from_public_receipts(
    *,
    scene_id: str,
    receipts: Sequence[PublicRangeRayReceipt],
    resolution_m: float,
    origin_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> SparseVoxelBelief:
    """Rebuild a merged team belief from public range receipts only."""

    require_identifier(scene_id, "scene_id")
    resolution = finite_number(resolution_m, "resolution_m")
    if resolution <= 0.0:
        raise ValueError("resolution_m must be positive")
    rows = tuple(receipts)
    if not rows:
        raise ValueError("public frontier emission needs at least one range receipt")
    local: dict[str, SparseVoxelBelief] = {}
    for receipt in rows:
        belief = local.setdefault(
            receipt.agent_id,
            SparseVoxelBelief(
                scene_id,
                receipt.agent_id,
                resolution,
                origin_m=origin_m,
            ),
        )
        belief.integrate_ray(receipt)
    team = SparseVoxelBelief(scene_id, "team", resolution, origin_m=origin_m)
    for belief in local.values():
        team.merge_public(belief)
    return team


@dataclass(frozen=True, slots=True)
class PublicFrontierEmission:
    """Public frontier proposals plus an auditable source summary."""

    frontiers: tuple[PublicFrontier, ...]
    belief_sha256: str
    receipt_count: int
    free_voxel_count: int
    candidate_free_voxel_count: int
    ray_prefix_count: int
    boundary_frontier_count: int
    fuel_cluster_count: int

    def to_dict(self) -> dict[str, object]:
        return {
            "frontiers": [frontier.to_dict() for frontier in self.frontiers],
            "belief_sha256": self.belief_sha256,
            "receipt_count": self.receipt_count,
            "free_voxel_count": self.free_voxel_count,
            "candidate_free_voxel_count": self.candidate_free_voxel_count,
            "ray_prefix_count": self.ray_prefix_count,
            "boundary_frontier_count": self.boundary_frontier_count,
            "fuel_cluster_count": self.fuel_cluster_count,
            "source": "public_sparse_range_receipts_only",
            "frontier_structure": "fuel_inspired_incremental_public_3d_clusters",
            "collision_clearance": "evaluator_guard_required",
        }


def _ray_prefix_frontiers(
    receipts: Sequence[PublicRangeRayReceipt], *, maximum_frontiers: int
) -> tuple[PublicFrontier, ...]:
    """Emit short observation viewpoints on their original measured rays.

    A ray prefix is deliberately not reconstructed from an agent's later
    position.  It is a candidate observation point exactly on the stored
    public receipt geometry.  For hit rays we preserve a fixed public standoff
    from the measured obstacle endpoint; the runtime PhysX guard independently
    certifies the full vehicle envelope.
    """

    if maximum_frontiers < 1:
        return ()
    # One long open ray can produce many high-ranked frames in sequence.  A
    # global length sort would therefore give the fleet only that ray, which
    # defeats FUEL-style frontier diversity before allocation even starts.
    # Bucket by the public sender and measured ray direction, then round-robin
    # these groups before taking additional samples from any one of them.
    candidates_by_direction: dict[
        tuple[str, tuple[int, int, int]], list[tuple[float, str, PublicFrontier]]
    ] = {}
    for receipt in sorted(receipts, key=lambda row: (row.timestamp_s, row.agent_id, row.observation_id)):
        direction = tuple(
            receipt.endpoint_m[index] - receipt.origin_m[index] for index in range(3)
        )
        distance = math.sqrt(sum(value * value for value in direction))
        if distance <= 1.0e-9:
            continue
        unit = tuple(value / distance for value in direction)
        direction_bucket = tuple(int(round(value * 1000.0)) for value in unit)
        maximum_prefix = distance
        if receipt.hit_occupied:
            maximum_prefix -= _OCCUPIED_RAY_TERMINAL_STANDOFF_M
        for prefix_distance in _SHORT_RAY_PREFIX_DISTANCES_M:
            if prefix_distance > maximum_prefix + 1.0e-9:
                continue
            position = tuple(
                receipt.origin_m[index] + prefix_distance * unit[index] for index in range(3)
            )
            remaining_range_m = max(0.0, distance - prefix_distance)
            candidates_by_direction.setdefault(
                (receipt.agent_id, direction_bucket), []
            ).append(
                (
                    -remaining_range_m,
                    receipt.observation_id,
                    PublicFrontier(
                        frontier_id=(
                            f"ray-prefix-{receipt.observation_id}-d{int(prefix_distance * 100):02d}"
                        ),
                        position_m=position,
                        information_gain=max(0.25, min(4.0, remaining_range_m)),
                        traversal_risk=min(1.0, prefix_distance / distance),
                        source_observation_ids=(receipt.observation_id,),
                        proposal_kind="ray_prefix",
                        source_ray_origin_m=receipt.origin_m,
                        source_ray_endpoint_m=receipt.endpoint_m,
                    ),
                )
            )
    for candidates in candidates_by_direction.values():
        candidates.sort(key=lambda row: (row[0], row[1], row[2].frontier_id))
    selected: list[PublicFrontier] = []
    active_groups = sorted(candidates_by_direction)
    while active_groups and len(selected) < maximum_frontiers:
        next_groups: list[tuple[str, tuple[int, int, int]]] = []
        for group in active_groups:
            rows = candidates_by_direction[group]
            selected.append(rows.pop(0)[2])
            if rows:
                next_groups.append(group)
            if len(selected) >= maximum_frontiers:
                break
        active_groups = next_groups
    return tuple(
        replace(frontier, frontier_id=f"ray-prefix-{index:04d}")
        for index, frontier in enumerate(selected)
    )


def emit_public_sparse_range_frontiers(
    belief: SparseVoxelBelief,
    *,
    range_receipts: Sequence[PublicRangeRayReceipt] = (),
    maximum_frontiers: int = 24,
    minimum_supporting_receipts: int = 1,
) -> PublicFrontierEmission:
    """Emit boundary viewpoints supported by actual public range receipts.

    A free voxel becomes a proposal only when it neighbours unknown space.  Its
    information-gain proxy is the number of unknown face neighbours; its risk
    proxy increases when few surrounding face voxels are already observed
    free.  These are method-visible heuristics, not evaluator volume truth.
    """

    if not isinstance(maximum_frontiers, int) or isinstance(maximum_frontiers, bool):
        raise ValueError("maximum_frontiers must be an integer")
    if maximum_frontiers < 1:
        raise ValueError("maximum_frontiers must be positive")
    if (
        not isinstance(minimum_supporting_receipts, int)
        or isinstance(minimum_supporting_receipts, bool)
        or minimum_supporting_receipts < 1
    ):
        raise ValueError("minimum_supporting_receipts must be a positive integer")

    candidates: list[tuple[VoxelKey, int, int, tuple[str, ...]]] = []
    for key in belief.free_keys():
        neighbours = _neighbours(key)
        unknown_count = sum(belief.state(neighbour) == UNKNOWN for neighbour in neighbours)
        if unknown_count == 0:
            continue
        free_count = sum(belief.state(neighbour) == FREE for neighbour in neighbours)
        source_ids = belief.source_observation_ids(key)
        if len(source_ids) < minimum_supporting_receipts:
            continue
        candidates.append((key, unknown_count, free_count, source_ids))

    # Reserve half of the public action authority for short view points on
    # actual rays.  The other half remains FUEL-style free/unknown boundaries.
    # This avoids the old failure mode where every candidate was a distant
    # boundary voxel even though a short, measured free prefix was available.
    ray_prefixes = _ray_prefix_frontiers(
        range_receipts, maximum_frontiers=max(1, maximum_frontiers // 2)
    )
    boundary_limit = max(0, maximum_frontiers - len(ray_prefixes))
    # FUEL maintains a frontier information structure: connected free/unknown
    # boundaries are clustered first, then one or more candidate viewpoints
    # are considered for each cluster.  The external implementation uses its
    # private ESDF and camera model to refine viewpoints.  Here a viewpoint is
    # restricted to an *observed public free voxel* in the cluster; the common
    # PhysX guard remains the only clearance authority.
    clusters = extract_frontier_clusters(belief)
    candidate_by_key = {row[0]: row for row in candidates}
    cluster_rows: list[tuple[int, int, str, VoxelKey, int, int, tuple[str, ...]]] = []
    for cluster in clusters:
        for position in cluster.viewpoint_candidates_m:
            key = belief.world_to_voxel(position)
            row = candidate_by_key.get(key)
            if row is None:
                continue
            _, unknown_count, free_count, source_ids = row
            cluster_rows.append(
                (
                    -cluster.unknown_voxel_count,
                    -unknown_count,
                    cluster.frontier_id,
                    key,
                    unknown_count,
                    free_count,
                    source_ids,
                )
            )
    cluster_rows.sort(key=lambda row: (row[0], row[1], row[2], row[3]))
    # Height-stratified round-robin preserves public vertical opportunities
    # before issuing a second view from an already represented height band.
    by_height: dict[int, list[tuple[int, int, str, VoxelKey, int, int, tuple[str, ...]]]] = {}
    height_by_cluster = {cluster.frontier_id: cluster.relative_height_band for cluster in clusters}
    for row in cluster_rows:
        by_height.setdefault(height_by_cluster[row[2]], []).append(row)
    chosen: list[tuple[int, int, str, VoxelKey, int, int, tuple[str, ...]]] = []
    while by_height and len(chosen) < boundary_limit:
        for height in tuple(sorted(by_height)):
            bucket = by_height[height]
            chosen.append(bucket.pop(0))
            if not bucket:
                del by_height[height]
            if len(chosen) >= boundary_limit:
                break

    boundary_frontiers = tuple(
        PublicFrontier(
            frontier_id=f"fuel-cluster-frontier-{index:04d}",
            position_m=belief.voxel_center(key),
            # ``unknown_count`` is a public voxel-face gain proxy.  It is not
            # evaluator free-space volume and is intentionally used only for
            # candidate selection.
            information_gain=float(unknown_count),
            traversal_risk=1.0 - free_count / len(_FACE_OFFSETS),
            source_observation_ids=source_ids,
            proposal_kind="fuel_cluster_viewpoint",
            cluster_id=cluster_id,
            cluster_relative_height_band=height_by_cluster[cluster_id],
        )
        for index, (_, _, cluster_id, key, unknown_count, free_count, source_ids) in enumerate(chosen)
    )
    frontiers = ray_prefixes + boundary_frontiers
    return PublicFrontierEmission(
        frontiers=frontiers,
        belief_sha256=belief.content_sha256,
        receipt_count=belief.receipt_count,
        free_voxel_count=belief.observed_free_count,
        candidate_free_voxel_count=len(candidates),
        ray_prefix_count=len(ray_prefixes),
        boundary_frontier_count=len(boundary_frontiers),
        fuel_cluster_count=len(clusters),
    )


def all_frontiers_have_public_provenance(frontiers: Iterable[PublicFrontier]) -> bool:
    """Return whether every emitted frontier cites at least one range receipt."""

    return all(frontier.source_observation_ids for frontier in frontiers)


__all__ = [
    "PublicFrontierEmission",
    "all_frontiers_have_public_provenance",
    "emit_public_sparse_range_frontiers",
    "team_belief_from_public_receipts",
]
