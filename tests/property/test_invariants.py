from __future__ import annotations

import itertools
from dataclasses import replace

import pytest

from aerocity_method.archives.qd import ArchiveSpec, DescriptorAxis, Elite, QDArchive
from aerocity_method.contracts.io import canonical_sha256, read_json_object, write_json_atomic
from aerocity_method.fragments.provenance import evaluate_provenance
from aerocity_method.graphs.builder import build_candidate_graph
from aerocity_method.learning.rb_sf_sac import RBSFSAC, RBSFSACConfig
from aerocity_method.learning.replay import FragmentReplayBuffer
from aerocity_method.runtime.pipeline import M0Pipeline


def _archive() -> QDArchive:
    return QDArchive(
        ArchiveSpec(
            (DescriptorAxis("x", 0.0, 1.0, 4), DescriptorAxis("z", 0.0, 1.0, 4))
        )
    )


def _elite(manifest, descriptor, quality, behavior):
    return Elite(
        candidate_id=manifest.candidate_id,
        manifest_hash=manifest.manifest_hash,
        behavior_hash=canonical_sha256({"behavior": behavior}),
        realised_descriptor=descriptor,
        quality=quality,
        cost=0.1,
        feasible=True,
        source="property-test",
    )


def test_graph_hash_is_invariant_for_all_candidate_permutations(manifests):
    expected = build_candidate_graph(manifests).graph_hash
    for order in itertools.permutations(manifests):
        assert build_candidate_graph(order).graph_hash == expected


def test_duplicate_candidate_input_does_not_change_graph_semantics(manifests):
    expected = build_candidate_graph(manifests).graph_hash
    duplicated = build_candidate_graph((*manifests, manifests[0], manifests[1]))
    assert duplicated.graph_hash == expected


def test_mask_property_illegal_actions_are_exact_zero():
    method = RBSFSAC(RBSFSACConfig(context_dim=2, candidate_dim=2, hidden_dim=16), seed=7)
    candidates = ((0.0, 0.0), (1.0, 1.0), (2.0, 2.0), (3.0, 3.0))
    for mask in itertools.product((False, True), repeat=len(candidates)):
        if not any(mask):
            continue
        probabilities = method.action_probabilities((0.0, 1.0), candidates, mask)
        assert sum(probabilities) == pytest.approx(1.0, abs=1e-7)
        assert all(probabilities[index] == 0.0 for index, legal in enumerate(mask) if not legal)


def test_provenance_eligibility_closes_after_path_tolerance(manifests, receipts, token):
    planned = manifests[0].fragments[0]
    base_path = receipts[0].applied_fragment.path
    below = replace(
        receipts[0],
        applied_fragment=replace(
            receipts[0].applied_fragment,
            path=((base_path[0][0] + 5e-7, *base_path[0][1:]), base_path[1]),
        ),
    )
    above = replace(
        receipts[0],
        applied_fragment=replace(
            receipts[0].applied_fragment,
            path=((base_path[0][0] + 2e-6, *base_path[0][1:]), base_path[1]),
        ),
    )
    assert evaluate_provenance(planned, below, token, manifests[0]).allowed
    assert not evaluate_provenance(planned, above, token, manifests[0]).allowed


def test_missing_fragment_never_erases_valid_executed_supervision(manifests, receipts, token):
    first = M0Pipeline(_archive())
    first_result = first.tell(
        manifests[0],
        token,
        receipts[:1],
        realised_descriptor=(0.2, 0.2),
        quality=1.0,
        cost=0.1,
        feasible=True,
    )
    second = M0Pipeline(_archive())
    second_result = second.tell(
        manifests[0],
        token,
        receipts,
        realised_descriptor=(0.2, 0.2),
        quality=1.0,
        cost=0.1,
        feasible=True,
    )
    assert first_result.replay_records == second_result.replay_records[:1]
    assert len(first.replay) == 1
    assert first_result.archive_decision is None


def test_rejected_archive_migration_is_transactional(manifests):
    archive = _archive()
    moving = _elite(manifests[0], (0.1, 0.1), 1.0, "moving")
    incumbent = _elite(manifests[1], (0.9, 0.9), 3.0, "incumbent")
    archive.add_or_update(moving)
    archive.add_or_update(incumbent)
    before = archive.digest
    decision = archive.add_or_update(
        replace(
            moving,
            behavior_hash=canonical_sha256({"behavior": "moved"}),
            realised_descriptor=(0.9, 0.9),
            quality=2.0,
        )
    )
    assert decision.reason == "NOT_BETTER"
    assert archive.digest == before
    assert archive.get((0, 0)).manifest_hash == moving.manifest_hash


def test_archive_and_fragment_replay_json_round_trip(tmp_path, manifests, receipts, token):
    archive = _archive()
    archive.add_or_update(_elite(manifests[0], (0.1, 0.1), 1.0, "a"))
    archive_path = tmp_path / "archive.json"
    write_json_atomic(archive_path, archive.state_dict())
    restored_archive = QDArchive.from_state_dict(read_json_object(archive_path))
    assert restored_archive.digest == archive.digest

    pipeline = M0Pipeline(_archive(), seed=11)
    pipeline.tell(
        manifests[0],
        token,
        receipts,
        realised_descriptor=(0.2, 0.2),
        quality=1.0,
        cost=0.1,
        feasible=True,
    )
    replay_path = tmp_path / "replay.json"
    write_json_atomic(replay_path, pipeline.replay.state_dict())
    restored_replay = FragmentReplayBuffer.from_state_dict(read_json_object(replay_path))
    assert restored_replay.snapshot() == pipeline.replay.snapshot()
    assert restored_replay.sample(1) == pipeline.replay.sample(1)
