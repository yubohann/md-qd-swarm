"""Pure helpers for HM3D evaluator-side admission probes.

The helpers deliberately operate on public observation receipts and opaque
target IDs.  They do not load a scene, expose target coordinates, or decide
an action for a learning method.  The Isaac runtime runner owns collision
queries and private target placement; this module makes its accounting
deterministic and unit-testable.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from aerocity_method.evaluation.target_search import ObservationWitness, OpportunityAudit

Point3 = tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class PublicProbePose:
    """One target-independent, evaluator-recorded sensor pose."""

    pose_id: str
    timestamp_seconds: float
    position: Point3
    agent_id: str = "admission_probe_0"

    def __post_init__(self) -> None:
        if not self.pose_id or not self.agent_id:
            raise ValueError("probe pose and agent identifiers must be non-empty")
        if not math.isfinite(self.timestamp_seconds) or self.timestamp_seconds < 0.0:
            raise ValueError("probe timestamp must be finite and non-negative")
        if len(self.position) != 3 or not all(math.isfinite(value) for value in self.position):
            raise ValueError("probe position must be a finite three-vector")


def farthest_spread_indices(points: np.ndarray, *, count: int, seed: int) -> np.ndarray:
    """Select deterministic, geometry-only spread points without target truth."""

    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3 or len(values) < 1:
        raise ValueError("points must be a non-empty (N, 3) array")
    if not np.all(np.isfinite(values)):
        raise ValueError("points must be finite")
    if not 1 <= count <= len(values):
        raise ValueError("count must be in [1, len(points)]")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    rng = np.random.default_rng(seed)
    first = int(rng.integers(0, len(values)))
    selected = [first]
    nearest_sq = np.sum((values - values[first]) ** 2, axis=1)
    for _ in range(1, count):
        index = int(np.argmax(nearest_sq))
        selected.append(index)
        nearest_sq = np.minimum(nearest_sq, np.sum((values - values[index]) ** 2, axis=1))
    return np.asarray(selected, dtype=np.int64)


def make_dwell_witnesses(
    poses: Sequence[PublicProbePose],
    *,
    episode_id: str,
    dwell_seconds: float,
    forward_axis: Point3 = (1.0, 0.0, 0.0),
    up_axis: Point3 = (0.0, 0.0, 1.0),
) -> tuple[ObservationWitness, ...]:
    """Issue two public receipts per pose so dwell is independently checkable."""

    if not episode_id:
        raise ValueError("episode_id must be non-empty")
    if not math.isfinite(dwell_seconds) or dwell_seconds <= 0.0:
        raise ValueError("dwell_seconds must be finite and positive")
    rows: list[ObservationWitness] = []
    for pose in poses:
        for suffix, timestamp in (("start", pose.timestamp_seconds), ("end", pose.timestamp_seconds + dwell_seconds)):
            rows.append(
                ObservationWitness(
                    source_observation_id=f"{pose.pose_id}-{suffix}",
                    episode_id=episode_id,
                    agent_id=pose.agent_id,
                    timestamp_seconds=timestamp,
                    sensor_position=pose.position,
                    forward_axis=forward_axis,
                    up_axis=up_axis,
                )
            )
    return tuple(rows)


def confirmed_recall_auc_time(
    audit: OpportunityAudit,
    *,
    target_ids: Iterable[str],
    horizon_seconds: float,
) -> float:
    """Compute normalized confirmed-recall AUC from evaluator-only receipts.

    For a target first confirmed at ``t``, its area contribution is
    ``(horizon - t) / horizon``.  Unconfirmed targets contribute zero.
    """

    if not math.isfinite(horizon_seconds) or horizon_seconds <= 0.0:
        raise ValueError("horizon_seconds must be finite and positive")
    targets = tuple(sorted(set(target_ids)))
    if not targets:
        raise ValueError("at least one target ID is required")
    if audit.status not in {"PASS", "NOT_READY"}:
        raise ValueError("unsupported opportunity-audit status")
    earliest: dict[str, float] = {}
    for opportunity in audit.opportunities:
        if opportunity.target_id not in targets:
            continue
        previous = earliest.get(opportunity.target_id)
        if previous is None or opportunity.end_seconds < previous:
            earliest[opportunity.target_id] = opportunity.end_seconds
    area = sum(
        max(0.0, horizon_seconds - min(horizon_seconds, timestamp)) / horizon_seconds
        for timestamp in earliest.values()
    )
    return area / len(targets)


def observable_target_ids(audit: OpportunityAudit) -> frozenset[str]:
    """Return opaque IDs that have at least one legal receipt chain."""

    return frozenset(opportunity.target_id for opportunity in audit.opportunities)


def vertical_opportunity_fraction(
    *,
    free_height_visible_ids: Iterable[str],
    fixed_height_visible_ids: Iterable[str],
) -> float:
    """Fraction of public surface probes lost by the fixed-height control."""

    free_ids = frozenset(free_height_visible_ids)
    fixed_ids = frozenset(fixed_height_visible_ids)
    if not free_ids:
        raise ValueError("free-height probe must observe at least one surface")
    return len(free_ids - fixed_ids) / len(free_ids)


__all__ = [
    "PublicProbePose",
    "confirmed_recall_auc_time",
    "farthest_spread_indices",
    "make_dwell_witnesses",
    "observable_target_ids",
    "vertical_opportunity_fraction",
]
