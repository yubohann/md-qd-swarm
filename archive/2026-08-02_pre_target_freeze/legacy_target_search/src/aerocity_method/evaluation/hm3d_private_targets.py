"""Evaluator-only construction of HM3D virtual surface-marker tasks.

The public search policy must never receive target geometry or opportunity
labels.  This module therefore takes only an opaque triangle mesh, an already
frozen sensor contract, target-independent reference observations, and a
private LOS callback.  It returns a ``PrivateSearchTask`` that callers retain
inside the evaluator process; its callers may publish only aggregate hashes
and counts.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

from aerocity_method.evaluation.target_search import (
    LineOfSightChecker,
    ObservationWitness,
    OpportunityAudit,
    PrivateSearchTask,
    PrivateTargetTruth,
    SearchSensorContract,
    compile_opportunities,
)


@dataclass(frozen=True, slots=True)
class PrivateTargetGeneration:
    """Evaluator-private task plus non-sensitive admission accounting."""

    task: PrivateSearchTask
    reference_audit: OpportunityAudit
    sampled_surface_candidates: int
    contract_legal_candidates: int

    def __post_init__(self) -> None:
        if self.sampled_surface_candidates < 1:
            raise ValueError("sampled_surface_candidates must be positive")
        if self.contract_legal_candidates < len(self.task.targets):
            raise ValueError("legal candidate count cannot be below selected targets")
        if self.reference_audit.status != "PASS":
            raise ValueError("private task must pass its evaluator-only reference admission")
        if self.reference_audit.observable_targets != len(self.task.targets):
            raise ValueError("reference admission must observe every selected target")

    def to_evaluator_aggregate(self) -> dict[str, object]:
        """Return the only target-generation payload allowed outside evaluation."""

        return {
            "evaluator_manifest_hash": self.task.evaluator_manifest_hash,
            "target_family": "virtual-surface-marker-attached-to-HM3D-collision-triangle",
            "target_denominator": len(self.task.targets),
            "sampled_surface_candidates": self.sampled_surface_candidates,
            "contract_legal_candidates": self.contract_legal_candidates,
            "reference_observable_targets": self.reference_audit.observable_targets,
            "reference_opportunities_total": len(self.reference_audit.opportunities),
            "reference_rejection_counts": dict(self.reference_audit.rejection_counts),
            "claim_limit": (
                "Evaluator aggregate only. Target IDs, positions, normals, triangle IDs and "
                "individual opportunity witnesses are not serialized."
            ),
        }


def _triangle_surface_samples(
    mesh: Any, *, count: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ValueError("count must be a positive integer")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    triangles = np.asarray(mesh.triangles, dtype=np.float64)
    if triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or not len(triangles):
        raise ValueError("mesh must expose non-empty triangular faces")
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    doubled_area = np.linalg.norm(cross, axis=1)
    usable = np.flatnonzero(doubled_area > 1.0e-10)
    if not len(usable):
        raise ValueError("mesh has no non-degenerate triangles")
    rng = np.random.default_rng(seed)
    probabilities = doubled_area[usable] / doubled_area[usable].sum()
    selected = rng.choice(usable, size=count, replace=True, p=probabilities)
    u = rng.random(count)
    v = rng.random(count)
    flip = u + v > 1.0
    u[flip] = 1.0 - u[flip]
    v[flip] = 1.0 - v[flip]
    triangles_selected = triangles[selected]
    points = (
        triangles_selected[:, 0]
        + u[:, None] * (triangles_selected[:, 1] - triangles_selected[:, 0])
        + v[:, None] * (triangles_selected[:, 2] - triangles_selected[:, 0])
    )
    normals = cross[selected] / doubled_area[selected, None]
    return points, normals, selected.astype(np.int64)


def _make_task(
    *,
    task_instance_id: str,
    episode_id: str,
    scene_id: str,
    mesh: Any,
    sensor_contract: SearchSensorContract,
    targets: tuple[PrivateTargetTruth, ...],
) -> PrivateSearchTask:
    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    if bounds.shape != (2, 3) or not np.all(np.isfinite(bounds)):
        raise ValueError("mesh must expose finite world bounds")
    return PrivateSearchTask(
        task_instance_id=task_instance_id,
        episode_id=episode_id,
        scene_id=scene_id,
        world_min=tuple(float(value) for value in bounds[0] - 0.01),
        world_max=tuple(float(value) for value in bounds[1] + 0.01),
        sensor_contract=sensor_contract,
        targets=targets,
    )


def _height_balanced(
    candidates: tuple[PrivateTargetTruth, ...],
    *,
    target_count: int,
    episode_id: str,
    scene_id: str,
) -> tuple[PrivateTargetTruth, ...]:
    if len(candidates) < target_count:
        raise ValueError("not enough contract-legal private target candidates")
    buckets = np.array_split(
        np.asarray(sorted(candidates, key=lambda row: row.position[2]), dtype=object), 3
    )
    sources: list[PrivateTargetTruth] = []
    cursor = 0
    while len(sources) < target_count:
        progressed = False
        for bucket in buckets:
            if cursor < len(bucket) and len(sources) < target_count:
                sources.append(bucket[cursor])
                progressed = True
        if not progressed:
            break
        cursor += 1
    if len(sources) != target_count:
        raise RuntimeError("height-balanced private target selection exhausted unexpectedly")
    return tuple(
        PrivateTargetTruth(
            target_id=f"target-{index:03d}",
            episode_id=episode_id,
            scene_id=scene_id,
            position=source.position,
            surface_normal=source.surface_normal,
            supporting_surface_id=source.supporting_surface_id,
            target_kind=source.target_kind,
        )
        for index, source in enumerate(sources)
    )


def generate_private_surface_marker_task(
    *,
    scene_id: str,
    episode_id: str,
    task_instance_id: str,
    mesh: Any,
    sensor_contract: SearchSensorContract,
    reference_observations: Iterable[ObservationWitness],
    line_of_sight: LineOfSightChecker,
    target_count: int,
    surface_candidate_count: int,
    seed: int,
) -> PrivateTargetGeneration:
    """Generate a frozen private task and prove it against a reference route.

    The reference observations must be target-independent and are never fed
    into a policy.  Every selected target is rechecked by the exact opportunity
    compiler used for scoring, so a placement that only passed a looser surface
    prefilter cannot enter an episode denominator.
    """

    if not scene_id or not episode_id or not task_instance_id:
        raise ValueError("scene, episode and task identifiers must be non-empty")
    if not isinstance(target_count, int) or isinstance(target_count, bool) or target_count < 1:
        raise ValueError("target_count must be a positive integer")
    if surface_candidate_count < target_count:
        raise ValueError("surface_candidate_count must cover target_count")
    reference = tuple(reference_observations)
    if len(reference) < 2:
        raise ValueError("private target generation needs at least two reference observations")
    if any(row.episode_id != episode_id for row in reference):
        raise ValueError("reference observations must belong to the private episode")

    points, normals, faces = _triangle_surface_samples(
        mesh, count=surface_candidate_count, seed=seed
    )
    candidate_targets = tuple(
        PrivateTargetTruth(
            target_id=f"candidate-{index:04d}",
            episode_id=episode_id,
            scene_id=scene_id,
            position=tuple(float(value) for value in point),
            surface_normal=tuple(float(value) for value in normal),
            supporting_surface_id=f"triangle-{int(face)}",
            target_kind="virtual-surface-marker",
        )
        for index, (point, normal, face) in enumerate(
            zip(points, normals, faces, strict=True)
        )
    )
    legal: list[PrivateTargetTruth] = []
    for candidate in candidate_targets:
        singleton = _make_task(
            task_instance_id=task_instance_id,
            episode_id=episode_id,
            scene_id=scene_id,
            mesh=mesh,
            sensor_contract=sensor_contract,
            targets=(candidate,),
        )
        if compile_opportunities(singleton, reference, line_of_sight).status == "PASS":
            legal.append(candidate)
    targets = _height_balanced(
        tuple(legal),
        target_count=target_count,
        episode_id=episode_id,
        scene_id=scene_id,
    )
    task = _make_task(
        task_instance_id=task_instance_id,
        episode_id=episode_id,
        scene_id=scene_id,
        mesh=mesh,
        sensor_contract=sensor_contract,
        targets=targets,
    )
    audit = compile_opportunities(task, reference, line_of_sight)
    return PrivateTargetGeneration(
        task=task,
        reference_audit=audit,
        sampled_surface_candidates=surface_candidate_count,
        contract_legal_candidates=len(legal),
    )


__all__ = ["PrivateTargetGeneration", "generate_private_surface_marker_task"]
