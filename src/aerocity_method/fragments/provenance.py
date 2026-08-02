"""Fail-closed provenance decisions for fragment-level supervision."""

from __future__ import annotations

import math
from dataclasses import dataclass

from aerocity_method.contracts.io import (
    canonical_sha256,
    finite_number,
    require_identifier,
    require_sha256,
)
from aerocity_method.contracts.models import (
    ActionToken,
    CandidateFragmentManifest,
    FragmentInstance,
    FragmentReceipt,
    FragmentReplayRecord,
    ProvenanceDecision,
)

_RFG_REUSE_SCOPES = frozenset({"within_scene", "same_structure", "cross_structure_candidate"})


@dataclass(frozen=True, slots=True)
class RFGReuseContext:
    """Public, versioned context required before an RFG retrieval is proposed."""

    domain_id: str
    scene_id: str
    layout_hash: str
    structure_signature_hash: str
    flight_space_hash: str
    controller_version: str
    dynamics_version: str
    sensor_profile_hash: str
    agent_role: str

    def __post_init__(self) -> None:
        for name in (
            "domain_id",
            "scene_id",
            "controller_version",
            "dynamics_version",
            "agent_role",
        ):
            require_identifier(getattr(self, name), name)
        for name in (
            "layout_hash",
            "structure_signature_hash",
            "flight_space_hash",
            "sensor_profile_hash",
        ):
            require_sha256(getattr(self, name), name)

    @property
    def digest(self) -> str:
        return canonical_sha256(
            {
                "domain_id": self.domain_id,
                "scene_id": self.scene_id,
                "layout_hash": self.layout_hash,
                "structure_signature_hash": self.structure_signature_hash,
                "flight_space_hash": self.flight_space_hash,
                "controller_version": self.controller_version,
                "dynamics_version": self.dynamics_version,
                "sensor_profile_hash": self.sensor_profile_hash,
                "agent_role": self.agent_role,
            }
        )


@dataclass(frozen=True, slots=True)
class RFGReuseDecision:
    """A retrieval decision that never transfers reward labels or suffixes."""

    proposal_allowed: bool
    reason_code: str
    residual_replanning_required: bool
    supervision_transfer_allowed: bool
    evidence_hash: str

    def __post_init__(self) -> None:
        require_identifier(self.reason_code, "reason_code")
        require_sha256(self.evidence_hash, "evidence_hash")
        if self.supervision_transfer_allowed:
            raise ValueError("RFG reward labels require a new execution receipt")


def evaluate_rfg_reuse_context(
    source: RFGReuseContext,
    target: RFGReuseContext,
    *,
    scope: str,
    embedding_similarity: float | None = None,
    minimum_similarity: float = 0.0,
) -> RFGReuseDecision:
    """Authorize a fragment proposal, never copied reward or an unexecuted suffix."""

    if scope not in _RFG_REUSE_SCOPES:
        raise ValueError("unsupported RFG reuse scope")
    minimum = finite_number(minimum_similarity, "minimum_similarity")
    if not 0.0 <= minimum <= 1.0:
        raise ValueError("minimum_similarity must be in [0, 1]")
    evidence_hash = canonical_sha256(
        {
            "source": source.digest,
            "target": target.digest,
            "scope": scope,
            "embedding_similarity": embedding_similarity,
            "minimum_similarity": minimum,
        }
    )
    common_fields = (
        "domain_id",
        "controller_version",
        "dynamics_version",
        "sensor_profile_hash",
        "agent_role",
    )
    if any(getattr(source, name) != getattr(target, name) for name in common_fields):
        return RFGReuseDecision(False, "RFG_CONTEXT_MISMATCH", True, False, evidence_hash)
    same_scene = source.scene_id == target.scene_id
    if same_scene:
        if source.layout_hash != target.layout_hash or source.flight_space_hash != target.flight_space_hash:
            return RFGReuseDecision(False, "RFG_SCENE_GEOMETRY_REBOUND", True, False, evidence_hash)
        return RFGReuseDecision(True, "ALLOW_PROPOSAL", False, False, evidence_hash)
    if scope == "within_scene":
        return RFGReuseDecision(False, "RFG_CROSS_SCENE_FORBIDDEN", True, False, evidence_hash)
    if scope == "same_structure":
        allowed = source.structure_signature_hash == target.structure_signature_hash
        return RFGReuseDecision(
            allowed,
            "ALLOW_PROPOSAL" if allowed else "RFG_STRUCTURE_MISMATCH",
            True,
            False,
            evidence_hash,
        )
    if embedding_similarity is None:
        return RFGReuseDecision(False, "RFG_SIMILARITY_EVIDENCE_MISSING", True, False, evidence_hash)
    similarity = finite_number(embedding_similarity, "embedding_similarity")
    if not 0.0 <= similarity <= 1.0:
        raise ValueError("embedding_similarity must be in [0, 1]")
    allowed = similarity >= minimum
    return RFGReuseDecision(
        allowed,
        "ALLOW_PROPOSAL" if allowed else "RFG_SIMILARITY_BELOW_GATE",
        True,
        False,
        evidence_hash,
    )


def execution_signature(fragment: FragmentInstance) -> str:
    """Return the public compatibility key for a realised fragment.

    Episode/decision/agent identifiers are deliberately excluded: they are
    instance provenance, not evidence that another candidate has the same
    execution context.  Absolute timing, pose mode and context bucket remain
    part of the key, so replay cannot silently cross a temporal or sensing
    context shift.  The key contains no target or evaluator-private fields.
    """

    return canonical_sha256(
        {
            "fragment_type_hash": fragment.type_signature.digest,
            "context_bucket": fragment.context_bucket,
            "pose_mode": fragment.pose_mode,
            "planned_start": fragment.planned_start,
            "planned_end": fragment.planned_end,
            "observation_bound": fragment.type_signature.fragment_type == "observation",
        }
    )


def _deny(reason: str, *evidence: object) -> ProvenanceDecision:
    return ProvenanceDecision(False, reason, canonical_sha256(evidence))


def _path_close(
    planned: tuple[tuple[float, float, float], ...],
    applied: tuple[tuple[float, float, float], ...],
    tolerance: float,
) -> bool:
    if len(planned) != len(applied):
        return False
    return all(
        math.dist(planned_point, applied_point) <= tolerance
        for planned_point, applied_point in zip(planned, applied, strict=True)
    )


def evaluate_provenance(
    planned: FragmentInstance,
    receipt: FragmentReceipt,
    token: ActionToken,
    manifest: CandidateFragmentManifest,
    *,
    time_tolerance: float = 1e-6,
    path_tolerance: float = 1e-6,
) -> ProvenanceDecision:
    time_tolerance = finite_number(time_tolerance, "time_tolerance")
    path_tolerance = finite_number(path_tolerance, "path_tolerance")
    if time_tolerance < 0.0 or path_tolerance < 0.0:
        raise ValueError("provenance tolerances must be non-negative")
    if token.manifest_hash != manifest.manifest_hash:
        return _deny("TOKEN_MANIFEST_MISMATCH", token.digest, manifest.manifest_hash)
    if token.context_hash != manifest.context_hash:
        return _deny("TOKEN_CONTEXT_MISMATCH", token.digest, manifest.context_hash)
    expected_fragment_hashes = tuple(fragment.digest for fragment in manifest.fragments)
    if token.planned_fragment_hashes != expected_fragment_hashes:
        return _deny("TOKEN_FRAGMENT_SET_MISMATCH", token.digest, manifest.manifest_hash)
    if receipt.token_hash != token.digest:
        return _deny("RECEIPT_TOKEN_MISMATCH", receipt.digest, token.digest)
    if receipt.manifest_hash != manifest.manifest_hash:
        return _deny("RECEIPT_MANIFEST_MISMATCH", receipt.digest, manifest.manifest_hash)
    if planned.digest not in token.planned_fragment_hashes:
        return _deny("FRAGMENT_NOT_AUTHORIZED", planned.digest, token.digest)
    if receipt.planned_fragment_hash != planned.digest:
        return _deny("PLANNED_FRAGMENT_HASH_MISMATCH", receipt.digest, planned.digest)
    if not receipt.executed:
        return _deny("NOT_EXECUTED", receipt.digest)
    applied = receipt.applied_fragment
    if applied is None:
        return _deny("MISSING_APPLIED_FRAGMENT", receipt.digest)
    if not applied.executed:
        return _deny("APPLIED_FRAGMENT_NOT_MARKED_EXECUTED", applied.digest)
    # A deadline-truncated transit is a real attempted trace.  Give its
    # measured outcome priority over route-shape or timing diagnostics, and
    # exclude it from fragment replay.
    if dict(receipt.outcome_fields).get("transit_timeout", 0.0) > 0.0:
        return _deny("TRANSIT_TIMEOUT", receipt.digest)
    if applied.guard_rewritten or planned.guard_rewritten:
        return _deny("GUARD_REWRITTEN", planned.digest, applied.digest)
    if (
        applied.instance_fragment_id != planned.instance_fragment_id
        or applied.type_signature.digest != planned.type_signature.digest
    ):
        return _deny("FRAGMENT_ID_OR_TYPE_MISMATCH", planned.digest, applied.digest)
    if (
        receipt.episode_id != token.episode_id
        or receipt.decision_id != token.decision_id
        or applied.episode_id != planned.episode_id
        or applied.decision_id != planned.decision_id
        or applied.agent_id != planned.agent_id
        or receipt.agent_id != planned.agent_id
    ):
        return _deny("EXECUTION_IDENTITY_MISMATCH", receipt.digest, planned.digest)
    # Physical and guard failures have more diagnostic value than later timing
    # mismatches.  They remain in the episode denominator but are never replay.
    early_outcomes = dict(receipt.outcome_fields)
    if early_outcomes.get("collision", 0.0) > 0.0:
        return _deny("PHYSICAL_COLLISION", receipt.digest)
    if early_outcomes.get("out_of_bounds", 0.0) > 0.0:
        return _deny("FLIGHT_BOUNDS_VIOLATION", receipt.digest)
    if early_outcomes.get("guard_intervention", 0.0) > 0.0:
        return _deny("GUARD_INTERVENED", receipt.digest)
    if early_outcomes.get("static_clearance_contract_violation", 0.0) > 0.0:
        return _deny("STATIC_CLEARANCE_CONTRACT_VIOLATION", receipt.digest)
    if abs(receipt.actual_start - planned.planned_start) > time_tolerance:
        return _deny("START_TIME_MISMATCH", receipt.digest, planned.digest)
    if abs(receipt.actual_end - planned.planned_end) > time_tolerance:
        return _deny("END_TIME_MISMATCH", receipt.digest, planned.digest)
    if abs(applied.planned_start - receipt.actual_start) > time_tolerance or abs(
        applied.planned_end - receipt.actual_end
    ) > time_tolerance:
        return _deny("APPLIED_TIME_MISMATCH", receipt.digest, applied.digest)
    if not _path_close(planned.path, applied.path, path_tolerance):
        return _deny("APPLIED_PATH_MISMATCH", planned.digest, applied.digest)
    if planned.pose_mode != applied.pose_mode or planned.context_bucket != applied.context_bucket:
        return _deny("POSE_OR_CONTEXT_MISMATCH", planned.digest, applied.digest)

    fragment_type = planned.type_signature.fragment_type
    if fragment_type == "observation":
        if receipt.source_observation_id is None:
            return _deny("MISSING_SOURCE_OBSERVATION_ID", receipt.digest)
        if (
            receipt.source_observation_episode_id != receipt.episode_id
            or receipt.source_observation_agent_id != receipt.agent_id
        ):
            return _deny("SOURCE_OBSERVATION_IDENTITY_MISMATCH", receipt.digest)
        if applied.source_observation_id != receipt.source_observation_id:
            return _deny("SOURCE_OBSERVATION_MISMATCH", receipt.digest, applied.digest)
        if (
            planned.source_observation_id is not None
            and planned.source_observation_id != receipt.source_observation_id
        ):
            return _deny("PLANNED_SOURCE_OBSERVATION_MISMATCH", planned.digest, receipt.digest)
        evidence = (
            receipt.range_ok,
            receipt.fov_ok,
            receipt.los_ok,
            receipt.orientation_ok,
            receipt.dwell_ok,
        )
        if any(value is not True for value in evidence):
            return _deny("OBSERVATION_EVIDENCE_INCOMPLETE", receipt.digest)
    elif receipt.source_observation_id is not None:
        return _deny("UNEXPECTED_SOURCE_OBSERVATION", receipt.digest)

    if fragment_type == "communication":
        if receipt.link_window_ok is not True:
            return _deny("COMMUNICATION_LINK_UNVERIFIED", receipt.digest)
        if (
            applied.sender_id != planned.sender_id
            or applied.receiver_id != planned.receiver_id
            or applied.message_digest != planned.message_digest
        ):
            return _deny("COMMUNICATION_PROVENANCE_MISMATCH", planned.digest, applied.digest)

    if not receipt.outcome_fields:
        return _deny("MISSING_ADDITIVE_OUTCOME", receipt.digest)
    evidence_hash = canonical_sha256(
        {
            "planned": planned.to_dict(),
            "applied": applied.to_dict(),
            "receipt": receipt.to_dict(),
            "token": token.to_dict(),
            "manifest_hash": manifest.manifest_hash,
        }
    )
    return ProvenanceDecision(True, "ALLOW", evidence_hash)


def receipt_to_replay(
    planned: FragmentInstance,
    receipt: FragmentReceipt,
    token: ActionToken,
    manifest: CandidateFragmentManifest,
    *,
    time_tolerance: float = 1e-6,
    path_tolerance: float = 1e-6,
) -> tuple[ProvenanceDecision, FragmentReplayRecord | None]:
    decision = evaluate_provenance(
        planned,
        receipt,
        token,
        manifest,
        time_tolerance=time_tolerance,
        path_tolerance=path_tolerance,
    )
    if not decision.allowed:
        return decision, None
    return (
        decision,
        FragmentReplayRecord(
            instance_fragment_id=planned.instance_fragment_id,
            fragment_type_hash=planned.type_signature.digest,
            receipt_hash=receipt.digest,
            context_hash=manifest.context_hash,
            labels=receipt.outcome_fields,
            costs=receipt.cost_fields,
            execution_signature=execution_signature(planned),
        ),
    )
