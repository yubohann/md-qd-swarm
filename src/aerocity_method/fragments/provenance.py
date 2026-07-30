"""Fail-closed provenance decisions for fragment-level supervision."""

from __future__ import annotations

import math

from aerocity_method.contracts.io import canonical_sha256, finite_number
from aerocity_method.contracts.models import (
    ActionToken,
    CandidateFragmentManifest,
    FragmentInstance,
    FragmentReceipt,
    FragmentReplayRecord,
    ProvenanceDecision,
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
        ),
    )
