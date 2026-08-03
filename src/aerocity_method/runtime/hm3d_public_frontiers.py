"""Receipt-provenanced frontier extraction for target-free HM3D exploration.

The emitter is deliberately limited to the sparse public belief.  It creates
*proposals*, not collision certificates: the evaluator-side CF2X clearance
guard must still reject any route whose vehicle envelope cannot be flown.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from aerocity_method.adapters.hm3d_baselines import PublicFrontier
from aerocity_method.contracts.io import finite_number, require_identifier
from aerocity_method.runtime.hm3d_belief import (
    FREE,
    UNKNOWN,
    PublicRangeRayReceipt,
    SparseVoxelBelief,
    VoxelKey,
)

_FACE_OFFSETS: tuple[VoxelKey, ...] = (
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
)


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

    def to_dict(self) -> dict[str, object]:
        return {
            "frontiers": [frontier.to_dict() for frontier in self.frontiers],
            "belief_sha256": self.belief_sha256,
            "receipt_count": self.receipt_count,
            "free_voxel_count": self.free_voxel_count,
            "candidate_free_voxel_count": self.candidate_free_voxel_count,
            "source": "public_sparse_range_receipts_only",
            "collision_clearance": "evaluator_guard_required",
        }


def emit_public_sparse_range_frontiers(
    belief: SparseVoxelBelief,
    *,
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

    # Keep the highest public frontier scores, but cycle through height strata
    # first so an otherwise flat local scan cannot erase every vertical option.
    candidates.sort(key=lambda row: (-row[1], -row[2], row[0]))
    by_height: dict[int, list[tuple[VoxelKey, int, int, tuple[str, ...]]]] = {}
    for row in candidates:
        by_height.setdefault(row[0][2], []).append(row)
    chosen: list[tuple[VoxelKey, int, int, tuple[str, ...]]] = []
    while by_height and len(chosen) < maximum_frontiers:
        for height in tuple(sorted(by_height)):
            bucket = by_height[height]
            chosen.append(bucket.pop(0))
            if not bucket:
                del by_height[height]
            if len(chosen) >= maximum_frontiers:
                break

    frontiers = tuple(
        PublicFrontier(
            frontier_id=f"public-frontier-{index:04d}",
            position_m=belief.voxel_center(key),
            information_gain=float(unknown_count),
            traversal_risk=1.0 - free_count / len(_FACE_OFFSETS),
            source_observation_ids=source_ids,
        )
        for index, (key, unknown_count, free_count, source_ids) in enumerate(chosen)
    )
    return PublicFrontierEmission(
        frontiers=frontiers,
        belief_sha256=belief.content_sha256,
        receipt_count=belief.receipt_count,
        free_voxel_count=belief.observed_free_count,
        candidate_free_voxel_count=len(candidates),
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
