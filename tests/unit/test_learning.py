from __future__ import annotations

import pytest

from aerocity_method.contracts.io import canonical_sha256
from aerocity_method.contracts.models import FragmentReplayRecord
from aerocity_method.learning.rb_sf_sac import RBSFSAC, RBSFSACConfig
from aerocity_method.learning.replay import (
    CandidateTransition,
    FragmentReplayBuffer,
    ReplayBuffer,
    pad_candidate_batch,
)

try:
    import torch
except ModuleNotFoundError:  # no silent skip: formal G0 requires the dependency
    pytest.fail("PyTorch dependency is required for the learning test suite", pytrace=False)


def transition(**changes):
    values = dict(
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
        receipt_hash=canonical_sha256({"transition": 1}),
    )
    values.update(changes)
    return CandidateTransition(**values)


def test_transition_rejects_illegal_selected_action():
    with pytest.raises(ValueError):
        transition(legal_mask=(True, False), action=1)


def test_transition_rejects_all_masked_next_state():
    with pytest.raises(ValueError):
        transition(next_legal_mask=(False, False))


def test_transition_rejects_dimension_drift():
    with pytest.raises(ValueError):
        transition(next_context=(1.0,))


def test_pad_candidate_batch_marks_padding_illegal():
    batch = pad_candidate_batch(
        [(1.0,), (2.0,)],
        [((1.0, 2.0),), ((3.0, 4.0), (5.0, 6.0))],
        [(True,), (True, False)],
    )
    assert batch.counts == (1, 2)
    assert batch.legal_masks[0] == (True, False)
    assert batch.candidates[0][1] == (0.0, 0.0)


def test_replay_is_bounded_and_rng_restorable():
    replay = ReplayBuffer[int](2, seed=3)
    replay.add(1)
    replay.add(2)
    state = replay.rng_state()
    first = replay.sample(2)
    replay.restore_rng_state(state)
    assert replay.sample(2) == first
    replay.add(3)
    assert len(replay) == 2
    assert 1 not in replay.snapshot()


def test_fragment_replay_deduplicates_receipt_binding():
    record = FragmentReplayRecord(
        instance_fragment_id="f",
        fragment_type_hash=canonical_sha256({"type": 1}),
        receipt_hash=canonical_sha256({"receipt": 1}),
        context_hash=canonical_sha256({"context": 1}),
        labels=(("coverage", 1.0),),
    )
    replay = FragmentReplayBuffer(4)
    replay.add(record)
    replay.add(record)
    assert len(replay) == 1


def test_fragment_replay_requires_exact_public_context_for_sampling():
    context_hash = canonical_sha256({"context": 1})
    fragment_type_hash = canonical_sha256({"type": 1})
    signature = canonical_sha256({"execution": "nominal"})
    record = FragmentReplayRecord(
        instance_fragment_id="f",
        fragment_type_hash=fragment_type_hash,
        receipt_hash=canonical_sha256({"receipt": 1}),
        context_hash=context_hash,
        labels=(("coverage", 1.0),),
        execution_signature=signature,
    )
    replay = FragmentReplayBuffer(4)
    replay.add(record)
    assert replay.sample_compatible(
        1,
        context_hash=context_hash,
        fragment_type_hash=fragment_type_hash,
        execution_signature=signature,
    ) == (record,)
    assert replay.compatible_snapshot(
        context_hash=canonical_sha256({"context": "shifted"}),
        fragment_type_hash=fragment_type_hash,
        execution_signature=signature,
    ) == ()
    with pytest.raises(ValueError, match="not enough compatible"):
        replay.sample_compatible(
            1,
            context_hash=context_hash,
            fragment_type_hash=fragment_type_hash,
            execution_signature=canonical_sha256({"execution": "shifted"}),
        )


def test_legacy_record_without_signature_is_not_reused():
    record = FragmentReplayRecord(
        instance_fragment_id="legacy",
        fragment_type_hash=canonical_sha256({"type": "legacy"}),
        receipt_hash=canonical_sha256({"receipt": "legacy"}),
        context_hash=canonical_sha256({"context": "legacy"}),
        labels=(("coverage", 1.0),),
    )
    replay = FragmentReplayBuffer(2)
    replay.add(record)
    assert replay.compatible_snapshot(
        context_hash=record.context_hash,
        fragment_type_hash=record.fragment_type_hash,
        execution_signature=canonical_sha256({"execution": "legacy"}),
    ) == ()


def test_config_validation():
    with pytest.raises(ValueError):
        RBSFSACConfig(context_dim=0, candidate_dim=2)
    with pytest.raises(ValueError):
        RBSFSACConfig(context_dim=2, candidate_dim=2, gamma=1.1)


def test_masked_actor_assigns_exact_zero_probability():
    method = RBSFSAC(RBSFSACConfig(context_dim=2, candidate_dim=2, hidden_dim=16), seed=1)
    probabilities = method.action_probabilities(
        (0.0, 1.0), ((0.0, 0.0), (1.0, 1.0)), (True, False)
    )
    assert probabilities == (1.0, 0.0)


def test_candidate_permutation_equivariance():
    method = RBSFSAC(RBSFSACConfig(context_dim=2, candidate_dim=2, hidden_dim=16), seed=2)
    left = method.action_probabilities(
        (0.0, 1.0), ((0.0, 0.0), (1.0, 1.0)), (True, True)
    )
    right = method.action_probabilities(
        (0.0, 1.0), ((1.0, 1.0), (0.0, 0.0)), (True, True)
    )
    assert right == pytest.approx(tuple(reversed(left)), abs=1e-7)


def test_update_returns_finite_task_cost_diagnostics():
    method = RBSFSAC(RBSFSACConfig(context_dim=2, candidate_dim=2, hidden_dim=16), seed=3)
    diagnostics = method.update((transition(), transition(receipt_hash=canonical_sha256({"t": 2}))))
    assert diagnostics["critic_loss"] >= 0.0
    assert diagnostics["cost_loss"] >= 0.0
    assert diagnostics["alpha"] > 0.0


def test_sf_compatibility_head_updates_without_direct_actor_projection():
    config = RBSFSACConfig(context_dim=2, candidate_dim=2, sf_dim=2, hidden_dim=16)
    method = RBSFSAC(config, seed=4)
    row = transition(behavior_features=(0.2, 0.8))
    before = [parameter.detach().clone() for parameter in method.actor.parameters()]
    diagnostics = method.update((row,))
    after = list(method.actor.parameters())
    assert diagnostics["sf_loss"] >= 0.0
    assert any(not torch.equal(left, right) for left, right in zip(before, after, strict=True))


def test_duration_changes_bootstrap_target():
    config = RBSFSACConfig(context_dim=2, candidate_dim=2, hidden_dim=16)
    short = RBSFSAC(config, seed=5)
    long = RBSFSAC(config, seed=5)
    short_target = short.update((transition(duration=0.0),))["task_target_mean"]
    long_target = long.update((transition(duration=4.0),))["task_target_mean"]
    assert short_target != pytest.approx(long_target)


def test_checkpoint_restores_action_rng_and_update_step():
    config = RBSFSACConfig(context_dim=2, candidate_dim=2, hidden_dim=16)
    method = RBSFSAC(config, seed=6)
    method.update((transition(),))
    state = method.state_dict()
    expected = [
        method.select_action((0, 1), ((0, 0), (1, 1)), (True, True)) for _ in range(5)
    ]
    restored = RBSFSAC(config, seed=999)
    restored.load_state_dict(state)
    actual = [
        restored.select_action((0, 1), ((0, 0), (1, 1)), (True, True)) for _ in range(5)
    ]
    assert actual == expected
    assert restored.update_step == method.update_step


def test_checkpoint_rejects_config_mismatch():
    source = RBSFSAC(RBSFSACConfig(context_dim=2, candidate_dim=2, hidden_dim=16))
    target = RBSFSAC(RBSFSACConfig(context_dim=2, candidate_dim=2, hidden_dim=32))
    with pytest.raises(ValueError):
        target.load_state_dict(source.state_dict())
