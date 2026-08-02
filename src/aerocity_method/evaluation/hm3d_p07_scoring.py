"""Evaluator-private episode scoring for the HM3D P07 task-validity matrix.

This module never constructs a method observation or a candidate action.  The
only public representation it emits is an aggregate metric record; target IDs,
positions, normals, opportunity source IDs, and evaluator geometry remain in
process.  This is intentionally separate from target admission: an admitted
episode may legitimately receive a zero score from a weak baseline.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from aerocity_method.contracts.io import canonical_sha256, finite_number
from aerocity_method.evaluation.hm3d_admission import confirmed_recall_auc_time
from aerocity_method.evaluation.target_search import (
    LineOfSightChecker,
    ObservationWitness,
    OpportunityAudit,
    PrivateSearchTask,
    compile_opportunities,
)

P07_SCORING_SCHEMA_VERSION = "hm3d-p07-private-scoring-v1"


@dataclass(frozen=True, slots=True)
class P07PrivateEpisodeScore:
    """One private evaluation result with a non-sensitive aggregate view."""

    task: PrivateSearchTask = field(repr=False)
    opportunity_audit: OpportunityAudit = field(repr=False)
    observation_receipt_hash: str
    horizon_seconds: float
    confirmed_recall_auc_time: float
    first_confirmation_seconds: float | None
    schema_version: str = P07_SCORING_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != P07_SCORING_SCHEMA_VERSION:
            raise ValueError("P07 scoring schema version mismatch")
        horizon = finite_number(self.horizon_seconds, "horizon_seconds")
        auc = finite_number(self.confirmed_recall_auc_time, "confirmed_recall_auc_time")
        if horizon <= 0.0:
            raise ValueError("horizon_seconds must be positive")
        if not 0.0 <= auc <= 1.0:
            raise ValueError("confirmed recall AUC must be in [0, 1]")
        if self.first_confirmation_seconds is not None:
            first = finite_number(self.first_confirmation_seconds, "first_confirmation_seconds")
            if not 0.0 <= first <= horizon:
                raise ValueError("first confirmation must lie within the episode horizon")
            object.__setattr__(self, "first_confirmation_seconds", first)
        if len(self.observation_receipt_hash) != 64:
            raise ValueError("observation_receipt_hash must be a SHA-256 digest")
        object.__setattr__(self, "horizon_seconds", horizon)
        object.__setattr__(self, "confirmed_recall_auc_time", auc)

    @property
    def confirmed_target_count(self) -> int:
        return self.opportunity_audit.observable_targets

    @property
    def target_denominator(self) -> int:
        return self.opportunity_audit.structurally_legal_targets

    def to_evaluator_aggregate(self) -> dict[str, object]:
        """Return the only result permitted outside evaluator-side storage."""

        return {
            "schema_version": self.schema_version,
            "evaluator_manifest_hash": self.task.evaluator_manifest_hash,
            "observation_receipt_hash": self.observation_receipt_hash,
            "horizon_seconds": self.horizon_seconds,
            "target_denominator": self.target_denominator,
            "confirmed_target_count": self.confirmed_target_count,
            "confirmed_recall_auc_time": self.confirmed_recall_auc_time,
            "first_confirmation_seconds": self.first_confirmation_seconds,
            "opportunity_audit_status": self.opportunity_audit.status,
            "opportunity_segments_total": len(self.opportunity_audit.opportunities),
            "rejection_counts": dict(self.opportunity_audit.rejection_counts),
            "claim_limit": (
                "Evaluator aggregate only. Target IDs, target geometry, individual opportunity "
                "witnesses and source observation IDs are not serialized."
            ),
        }


def score_private_episode(
    task: PrivateSearchTask,
    observations: Iterable[ObservationWitness],
    line_of_sight: LineOfSightChecker,
    *,
    horizon_seconds: float,
) -> P07PrivateEpisodeScore:
    """Score real source-bound observation receipts against evaluator truth.

    ``OpportunityAudit.status == 'NOT_READY'`` has a different meaning here
    from target admission: it means this particular policy did not confirm
    every admitted target.  It is still a valid result and stays in the P07
    denominator.  Episode admission must be proved separately using its own
    evaluator-only reference witnesses before this function is called.
    """

    horizon = finite_number(horizon_seconds, "horizon_seconds")
    if horizon <= 0.0:
        raise ValueError("horizon_seconds must be positive")
    witnesses = tuple(observations)
    if any(row.episode_id != task.episode_id for row in witnesses):
        raise ValueError("scoring observations must all belong to the private task episode")
    receipt_payload = [
        {
            "source_observation_id": row.source_observation_id,
            "episode_id": row.episode_id,
            "agent_id": row.agent_id,
            "timestamp_seconds": row.timestamp_seconds,
            "sensor_position": row.sensor_position,
            "forward_axis": row.forward_axis,
            "up_axis": row.up_axis,
        }
        for row in witnesses
    ]
    receipt_hash = canonical_sha256(receipt_payload)
    audit = compile_opportunities(task, witnesses, line_of_sight)
    target_ids = tuple(target.target_id for target in task.targets)
    auc = confirmed_recall_auc_time(audit, target_ids=target_ids, horizon_seconds=horizon)
    first_confirmation = min(
        (opportunity.end_seconds for opportunity in audit.opportunities), default=None
    )
    return P07PrivateEpisodeScore(
        task=task,
        opportunity_audit=audit,
        observation_receipt_hash=receipt_hash,
        horizon_seconds=horizon,
        confirmed_recall_auc_time=auc,
        first_confirmation_seconds=first_confirmation,
    )


__all__ = [
    "P07PrivateEpisodeScore",
    "P07_SCORING_SCHEMA_VERSION",
    "score_private_episode",
]
