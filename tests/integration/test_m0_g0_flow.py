from __future__ import annotations

from dataclasses import replace

import pytest

from aerocity_method.archives.qd import ArchiveSpec, DescriptorAxis, QDArchive
from aerocity_method.contracts.io import canonical_sha256, read_json_object, write_json_atomic
from aerocity_method.learning.rb_sf_sac import RBSFSAC, RBSFSACConfig
from aerocity_method.learning.replay import CandidateTransition
from aerocity_method.runtime.pipeline import M0Pipeline
from aerocity_method.runtime.process_boundary import build_public_request, validate_public_request
from aerocity_method.toy import build_toy_report


def _archive() -> QDArchive:
    return QDArchive(
        ArchiveSpec(
            (DescriptorAxis("x", 0.0, 1.0, 2), DescriptorAxis("z", 0.0, 1.0, 2))
        )
    )


def _transition(receipt: int = 1) -> CandidateTransition:
    return CandidateTransition(
        context=(0.0, 1.0),
        candidates=((0.0, 0.0), (1.0, 1.0)),
        legal_mask=(True, True),
        action=1,
        reward=1.0,
        cost=0.1,
        preference=(),
        behavior_features=(),
        next_context=(0.1, 0.9),
        next_candidates=((0.2, 0.1), (0.8, 0.9)),
        next_legal_mask=(True, True),
        next_preference=(),
        done=False,
        duration=2.0,
        receipt_hash=canonical_sha256({"receipt": receipt}),
    )


def test_complete_ask_select_token_receipt_replay_archive_next_ask(
    context, manifests, receipts
):
    pipeline = M0Pipeline(_archive(), seed=5)
    emission = pipeline.ask(manifests, emitter="deterministic", count=1)[0]
    assert emission.manifest.feasible
    selected, token, probabilities = pipeline.select_and_authorize(
        context,
        (manifests[0],),
        token_id="integration-token",
        issued_at=0.0,
        duration=2.0,
    )
    bound_receipts = tuple(replace(receipt, token_hash=token.digest) for receipt in receipts)
    result = pipeline.tell(
        selected,
        token,
        bound_receipts,
        realised_descriptor=(0.2, 0.2),
        quality=1.0,
        cost=0.1,
        feasible=True,
    )
    assert sum(probabilities) == pytest.approx(1.0)
    assert all(decision.allowed for decision in result.provenance_decisions)
    assert len(result.replay_records) == len(selected.fragments)
    assert result.archive_decision.admitted
    assert result.archive_revision_after == result.archive_revision_before + 1
    following = pipeline.ask(manifests, emitter="archive_aware", count=1)[0]
    assert following.manifest.manifest_hash != selected.manifest_hash


def test_public_process_boundary_survives_atomic_json_transport(tmp_path, context, manifests):
    request = build_public_request(context, manifests, (True, False, True))
    path = tmp_path / "request.json"
    write_json_atomic(path, request)
    transported = read_json_object(path)
    validated = validate_public_request(transported)
    assert validated["request_hash"] == request["request_hash"]
    assert tuple(validated["candidate_hashes"]) == tuple(request["candidate_hashes"])


def test_guard_rewrite_cannot_create_replay_or_archive_entry(manifests, receipts, token):
    pipeline = M0Pipeline(_archive())
    rewritten = replace(
        receipts[0], applied_fragment=replace(receipts[0].applied_fragment, guard_rewritten=True)
    )
    result = pipeline.tell(
        manifests[0],
        token,
        (rewritten, receipts[1]),
        realised_descriptor=(0.2, 0.2),
        quality=10.0,
        cost=0.0,
        feasible=True,
    )
    assert result.provenance_decisions[0].reason_code == "GUARD_REWRITTEN"
    assert len(result.replay_records) == 1
    assert result.archive_decision is None
    assert len(pipeline.archive) == 0


def test_checkpoint_restores_next_update_and_action_sequence_exactly():
    config = RBSFSACConfig(context_dim=2, candidate_dim=2, hidden_dim=16)
    source = RBSFSAC(config, seed=23)
    source.update((_transition(),))
    checkpoint = source.state_dict()
    left = RBSFSAC(config, seed=1)
    right = RBSFSAC(config, seed=2)
    left.load_state_dict(checkpoint)
    right.load_state_dict(checkpoint)
    left_diagnostics = left.update((_transition(2),))
    right.load_state_dict(checkpoint)
    right_diagnostics = right.update((_transition(2),))
    assert right_diagnostics == pytest.approx(left_diagnostics, rel=0.0, abs=0.0)
    left.load_state_dict(checkpoint)
    right.load_state_dict(checkpoint)
    left_actions = [
        left.select_action((0, 1), ((0, 0), (1, 1)), (True, True)) for _ in range(8)
    ]
    right_actions = [
        right.select_action((0, 1), ((0, 0), (1, 1)), (True, True)) for _ in range(8)
    ]
    assert left_actions == right_actions


def test_deterministic_toy_runs_full_code_gate_but_not_formal_project_gate():
    report = build_toy_report()
    assert report["toy_gate"]["status"] == "GO_TO_M1"
    assert report["formal_project_gate_status"] == "NOT_EVALUATED"
    assert report["scientific_eligibility"] is False
