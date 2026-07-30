"""Evaluator-private development target generation from C2 surface candidates.

This is a target-instance bootstrap, not a C2 runtime adapter.  Coordinates
remain inside the evaluator-side task object and no public serializer is
provided.  Runtime asset, collision and LOS validation are separate gates.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from dataclasses import dataclass
from typing import Any

from aerocity_method.adapters.c2_private_target_candidates import (
    C2PrivateCandidateAudit,
    C2PrivateSurfaceCandidate,
)
from aerocity_method.contracts.io import finite_number, require_identifier
from aerocity_method.evaluation.target_search import (
    PrivateSearchTask,
    PrivateTargetTruth,
    SearchSensorContract,
)

C2_PRIVATE_TARGET_GENERATOR_SCHEMA_VERSION = "c2-private-target-generator-v1"


@dataclass(frozen=True, slots=True)
class C2PrivateTargetGenerationContract:
    target_count: int
    minimum_pairwise_spacing_m: float
    schema_version: str = C2_PRIVATE_TARGET_GENERATOR_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != C2_PRIVATE_TARGET_GENERATOR_SCHEMA_VERSION:
            raise ValueError("C2 target generator schema version mismatch")
        if not isinstance(self.target_count, int) or isinstance(self.target_count, bool):
            raise ValueError("target_count must be an integer")
        if self.target_count < 1:
            raise ValueError("target_count must be positive")
        spacing = finite_number(self.minimum_pairwise_spacing_m, "minimum_pairwise_spacing_m")
        if spacing < 0.0:
            raise ValueError("minimum_pairwise_spacing_m must be non-negative")
        object.__setattr__(self, "minimum_pairwise_spacing_m", spacing)


def _candidate_key(candidate: C2PrivateSurfaceCandidate) -> str:
    payload = ":".join(
        (*map(str, candidate.surface_cell), *map(str, candidate.outward_normal))
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _distance(left: tuple[float, float, float], right: tuple[float, float, float]) -> float:
    return math.sqrt(sum((left[index] - right[index]) ** 2 for index in range(3)))


def _balanced_candidates(
    candidates: tuple[C2PrivateSurfaceCandidate, ...], contract: C2PrivateTargetGenerationContract
) -> tuple[C2PrivateSurfaceCandidate, ...]:
    by_normal: dict[tuple[int, int, int], list[C2PrivateSurfaceCandidate]] = {}
    for candidate in candidates:
        by_normal.setdefault(candidate.outward_normal, []).append(candidate)
    for rows in by_normal.values():
        rows.sort(key=_candidate_key)
    selected: list[C2PrivateSurfaceCandidate] = []
    normals = sorted(by_normal)
    cursor = {normal: 0 for normal in normals}
    while len(selected) < contract.target_count:
        progress = False
        for normal in normals:
            rows = by_normal[normal]
            while cursor[normal] < len(rows):
                candidate = rows[cursor[normal]]
                cursor[normal] += 1
                if all(
                    _distance(candidate.proposed_position, chosen.proposed_position)
                    >= contract.minimum_pairwise_spacing_m
                    for chosen in selected
                ):
                    selected.append(candidate)
                    progress = True
                    break
            if len(selected) >= contract.target_count:
                break
        if not progress:
            break
    if len(selected) < contract.target_count:
        raise ValueError(
            "C2 candidate pool cannot satisfy target count and minimum spacing"
        )
    return tuple(selected)


def generate_private_search_task(
    audit: C2PrivateCandidateAudit,
    *,
    task_instance_id: str,
    episode_id: str,
    world_min: tuple[float, float, float],
    world_max: tuple[float, float, float],
    sensor_contract: SearchSensorContract,
    generation_contract: C2PrivateTargetGenerationContract,
) -> PrivateSearchTask:
    require_identifier(task_instance_id, "task_instance_id")
    require_identifier(episode_id, "episode_id")
    selected = _balanced_candidates(audit.candidates, generation_contract)
    targets = tuple(
        PrivateTargetTruth(
            target_id=f"{audit.scene_id}-{episode_id}-target-{index:03d}",
            episode_id=episode_id,
            scene_id=audit.scene_id,
            position=candidate.proposed_position,
            surface_normal=candidate.outward_normal,
            supporting_surface_id=_candidate_key(candidate),
            target_kind="surface_marker",
        )
        for index, candidate in enumerate(selected)
    )
    return PrivateSearchTask(
        task_instance_id=task_instance_id,
        episode_id=episode_id,
        scene_id=audit.scene_id,
        world_min=world_min,
        world_max=world_max,
        sensor_contract=sensor_contract,
        targets=targets,
    )


def private_task_aggregate(task: PrivateSearchTask) -> dict[str, Any]:
    """Return an aggregate safe for a development report; never coordinates."""

    normals = Counter(tuple(target.surface_normal) for target in task.targets)
    positions = [target.position for target in task.targets]
    pairwise = [
        _distance(left, right)
        for index, left in enumerate(positions)
        for right in positions[index + 1 :]
    ]
    return {
        "schema_version": C2_PRIVATE_TARGET_GENERATOR_SCHEMA_VERSION,
        "scene_id": task.scene_id,
        "target_count": len(task.targets),
        "normal_counts": {
            ",".join(str(value) for value in normal): count
            for normal, count in sorted(normals.items())
        },
        "minimum_pairwise_spacing_m": min(pairwise) if pairwise else None,
        "evaluator_manifest_hash": task.evaluator_manifest_hash,
        "claim_limit": (
            "Development-only private target instances. No runtime asset, collision, LOS, "
            "opportunity, oracle or method result is established."
        ),
    }
