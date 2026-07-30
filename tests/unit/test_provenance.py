from __future__ import annotations

from dataclasses import replace

from aerocity_method.contracts.io import canonical_sha256
from aerocity_method.contracts.models import (
    CandidateFragmentManifest,
    FragmentInstance,
    FragmentReceipt,
    FragmentTypeSignature,
)
from aerocity_method.fragments.provenance import evaluate_provenance, receipt_to_replay
from aerocity_method.runtime.tokens import authorize_manifest


def test_transit_receipt_is_allowed(manifests, receipts, token):
    decision = evaluate_provenance(manifests[0].fragments[0], receipts[0], token, manifests[0])
    assert decision.allowed
    assert decision.reason_code == "ALLOW"


def test_observation_requires_complete_evidence(manifests, receipts, token):
    planned = manifests[0].fragments[1]
    assert evaluate_provenance(planned, receipts[1], token, manifests[0]).allowed
    denied = evaluate_provenance(
        planned, replace(receipts[1], los_ok=False), token, manifests[0]
    )
    assert denied.reason_code == "OBSERVATION_EVIDENCE_INCOMPLETE"


def test_missing_source_observation_fails_closed(manifests, receipts, token):
    planned = manifests[0].fragments[1]
    denied = evaluate_provenance(
        planned,
        replace(
            receipts[1],
            source_observation_id=None,
            source_observation_episode_id=None,
            source_observation_agent_id=None,
        ),
        token,
        manifests[0],
    )
    assert denied.reason_code == "MISSING_SOURCE_OBSERVATION_ID"


def test_token_hash_mismatch_is_denied(manifests, receipts, token):
    denied = evaluate_provenance(
        manifests[0].fragments[0],
        replace(receipts[0], token_hash=canonical_sha256({"wrong": 1})),
        token,
        manifests[0],
    )
    assert denied.reason_code == "RECEIPT_TOKEN_MISMATCH"


def test_unexecuted_fragment_has_no_replay(manifests, token):
    planned = manifests[0].fragments[0]
    receipt = FragmentReceipt(
        receipt_id="not-executed",
        token_hash=token.digest,
        manifest_hash=manifests[0].manifest_hash,
        episode_id=planned.episode_id,
        decision_id=planned.decision_id,
        agent_id=planned.agent_id,
        planned_fragment_hash=planned.digest,
        executed=False,
        actual_start=0,
        actual_end=0,
    )
    decision, replay = receipt_to_replay(planned, receipt, token, manifests[0])
    assert decision.reason_code == "NOT_EXECUTED"
    assert replay is None


def test_guard_rewrite_denies_planned_fragment(manifests, receipts, token):
    applied = replace(receipts[0].applied_fragment, guard_rewritten=True)
    denied = evaluate_provenance(
        manifests[0].fragments[0],
        replace(receipts[0], applied_fragment=applied),
        token,
        manifests[0],
    )
    assert denied.reason_code == "GUARD_REWRITTEN"


def test_path_and_time_mismatch_are_denied(manifests, receipts, token):
    applied = replace(receipts[0].applied_fragment, path=((0, 0, 1), (99, 0, 1)))
    assert evaluate_provenance(
        manifests[0].fragments[0],
        replace(receipts[0], applied_fragment=applied),
        token,
        manifests[0],
    ).reason_code == "APPLIED_PATH_MISMATCH"
    assert evaluate_provenance(
        manifests[0].fragments[0], replace(receipts[0], actual_end=1.1), token, manifests[0]
    ).reason_code == "END_TIME_MISMATCH"


def test_agent_identity_mismatch_is_denied(manifests, receipts, token):
    denied = evaluate_provenance(
        manifests[0].fragments[0],
        replace(receipts[0], agent_id="uav-other"),
        token,
        manifests[0],
    )
    assert denied.reason_code == "EXECUTION_IDENTITY_MISMATCH"


def test_unauthorized_fragment_is_denied(context, manifests, receipts):
    token = authorize_manifest(
        context,
        manifests,
        (False, True, False),
        1,
        token_id="token-B",
        issued_at=0,
        duration=2,
    )
    forged = replace(
        receipts[0],
        token_hash=token.digest,
        manifest_hash=manifests[1].manifest_hash,
    )
    denied = evaluate_provenance(manifests[0].fragments[0], forged, token, manifests[1])
    assert denied.reason_code == "FRAGMENT_NOT_AUTHORIZED"


def test_allowed_receipt_creates_replay_record(manifests, receipts, token):
    decision, replay = receipt_to_replay(
        manifests[0].fragments[0], receipts[0], token, manifests[0]
    )
    assert decision.allowed
    assert replay.labels == receipts[0].outcome_fields


def test_communication_requires_measured_link(context):
    signature = FragmentTypeSignature("communication")
    planned = FragmentInstance(
        instance_fragment_id="comm-1",
        type_signature=signature,
        episode_id=context.episode_id,
        decision_id=context.decision_id,
        agent_id="uav-1",
        planned_start=0,
        planned_end=1,
        sender_id="uav-1",
        receiver_id="uav-2",
        message_digest=canonical_sha256({"message": "x"}),
    )
    manifest = CandidateFragmentManifest(
        candidate_id="comm-candidate",
        context_hash=context.digest,
        fragments=(planned,),
        planned_descriptor=(0.5, 0.5),
        feasible=True,
    )
    token = authorize_manifest(
        context, (manifest,), (True,), 0, token_id="comm-token", issued_at=0, duration=1
    )
    applied = replace(planned, executed=True)
    receipt = FragmentReceipt(
        receipt_id="comm-receipt",
        token_hash=token.digest,
        manifest_hash=manifest.manifest_hash,
        episode_id=planned.episode_id,
        decision_id=planned.decision_id,
        agent_id=planned.agent_id,
        planned_fragment_hash=planned.digest,
        executed=True,
        actual_start=0,
        actual_end=1,
        applied_fragment=applied,
        outcome_fields=(("message_delivery", 1.0),),
        link_window_ok=False,
    )
    denied = evaluate_provenance(planned, receipt, token, manifest)
    allowed = evaluate_provenance(
        planned, replace(receipt, link_window_ok=True), token, manifest
    )
    assert denied.reason_code == "COMMUNICATION_LINK_UNVERIFIED"
    assert allowed.allowed
