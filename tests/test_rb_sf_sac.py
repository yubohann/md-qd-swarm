from __future__ import annotations

import random
from dataclasses import replace

import pytest
import torch

from md_qd_swarm.method.rb_sf_sac import RBSFSAC, RBSFSACConfig, RBSFTransition

EVIDENCE_HASH = "a" * 64
CANDIDATES = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
CONTEXT = (0.25, 0.75)


def _config(**changes) -> RBSFSACConfig:
    values = {
        "context_dim": 2,
        "candidate_dim": 3,
        "behavior_dim": 1,
        "cost_dim": 1,
        "hidden_dim": 32,
        "gamma": 0.95,
        "tau": 0.05,
        "learning_rate": 3e-3,
        "alpha_learning_rate": 1e-3,
        "dual_learning_rate": 5e-2,
        "initial_alpha": 0.1,
        "target_entropy_fraction": 0.5,
        "uncertainty_weight": 0.0,
        "behavior_preferences": (0.0,),
        "cost_budgets": (1.0,),
    }
    values.update(changes)
    return RBSFSACConfig(**values)


def _transition(
    action: int,
    *,
    reward: float,
    behavior: float = 0.0,
    cost: float = 0.0,
    mask: tuple[bool, ...] = (True, True, True),
    receipt_hash: str = EVIDENCE_HASH,
) -> RBSFTransition:
    return RBSFTransition(
        context=CONTEXT,
        candidates=CANDIDATES,
        action_mask=mask,
        action_index=action,
        reward=reward,
        realized_behavior=(behavior,),
        costs=(cost,),
        duration_s=1.0,
        next_context=CONTEXT,
        next_candidates=CANDIDATES,
        next_action_mask=mask,
        terminal=True,
        action_token_sha256=EVIDENCE_HASH,
        receipt_sha256=receipt_hash,
        realized_descriptor_sha256=EVIDENCE_HASH,
    )


def _train(agent: RBSFSAC, transitions: tuple[RBSFTransition, ...], steps: int = 200) -> None:
    for _ in range(steps):
        diagnostics = agent.update(transitions)
        assert diagnostics["actor_gradient_norm"] >= 0.0
        assert diagnostics["critic_gradient_norm"] >= 0.0


def test_toy_receipts_change_actor_and_learn_optimal_action_across_three_seeds() -> None:
    transitions = tuple(
        _transition(action, reward=reward)
        for action, reward in enumerate((0.0, 1.0, 0.2))
    )
    for seed in (3, 17, 41):
        agent = RBSFSAC(_config(), seed=seed)
        before = agent.action_probabilities(CONTEXT, CANDIDATES, (True, True, True))
        _train(agent, transitions)
        after = agent.action_probabilities(CONTEXT, CANDIDATES, (True, True, True))
        assert after[1] > 0.80
        assert after[1] > before[1] + 0.30
        assert agent.select_action(
            CONTEXT, CANDIDATES, (True, True, True), deterministic=True
        )[0] == 1


def test_candidate_set_policy_is_permutation_equivariant_and_mask_aware() -> None:
    agent = RBSFSAC(_config(), seed=31)
    mask = (True, False, True)
    original = agent.action_probabilities(CONTEXT, CANDIDATES, mask)
    permutation = (2, 0, 1)
    permuted_candidates = tuple(CANDIDATES[index] for index in permutation)
    permuted_mask = tuple(mask[index] for index in permutation)
    permuted = agent.action_probabilities(CONTEXT, permuted_candidates, permuted_mask)

    assert permuted == pytest.approx(tuple(original[index] for index in permutation))
    assert original[1] == 0.0


def test_realized_behavior_successor_feature_changes_policy_without_task_reward() -> None:
    agent = RBSFSAC(_config(behavior_preferences=(1.0,)), seed=9)
    transitions = tuple(
        _transition(action, reward=0.0, behavior=behavior)
        for action, behavior in enumerate((0.0, 1.0, 0.2))
    )
    _train(agent, transitions)
    probabilities = agent.action_probabilities(CONTEXT, CANDIDATES, (True, True, True))
    assert probabilities[1] > 0.75


def test_cost_critic_and_hard_mask_reject_high_reward_unsafe_action() -> None:
    agent = RBSFSAC(_config(cost_budgets=(0.1,), dual_learning_rate=0.1), seed=11)
    transitions = (
        _transition(0, reward=1.0, cost=0.0),
        _transition(1, reward=1.2, cost=0.0),
        _transition(2, reward=4.0, cost=1.0),
    )
    _train(agent, transitions, steps=300)
    probabilities = agent.action_probabilities(CONTEXT, CANDIDATES, (True, True, True))
    assert probabilities[2] < 0.05
    masked = agent.action_probabilities(CONTEXT, CANDIDATES, (True, True, False))
    assert masked[2] == 0.0
    assert sum(masked) == pytest.approx(1.0)


def test_first_unsafe_receipt_suppresses_the_executed_action_in_the_same_update() -> None:
    config = _config(
        cost_budgets=(0.0,),
        dual_learning_rate=0.5,
        learning_rate=1e-2,
        policy_projection_weight=1.0,
    )
    for seed in (3, 17, 29):
        safe_agent = RBSFSAC(config, seed=seed)
        unsafe_agent = RBSFSAC(config, seed=seed)
        before = safe_agent.action_probabilities(CONTEXT, CANDIDATES, (True, True, True))
        assert unsafe_agent.action_probabilities(
            CONTEXT, CANDIDATES, (True, True, True)
        ) == pytest.approx(before)

        safe_agent.update((_transition(1, reward=1.0, cost=0.0),))
        unsafe_agent.update((_transition(1, reward=1.0, cost=1.0),))

        safe_after = safe_agent.action_probabilities(CONTEXT, CANDIDATES, (True, True, True))
        unsafe_after = unsafe_agent.action_probabilities(
            CONTEXT, CANDIDATES, (True, True, True)
        )
        assert safe_agent.dual.item() == pytest.approx(0.0)
        assert unsafe_agent.dual.item() > 0.0
        assert unsafe_after[1] < safe_after[1]


def test_unsafe_receipt_suppresses_a_similar_route_in_a_regenerated_pool() -> None:
    config = _config(
        cost_budgets=(0.0,),
        dual_learning_rate=0.5,
        learning_rate=1e-2,
        policy_projection_weight=1.0,
    )
    regenerated = ((0.02, 0.0, 0.0), (0.0, 0.98, 0.02), (0.0, 0.0, 1.0))
    for seed in (3, 17, 29):
        safe_agent = RBSFSAC(config, seed=seed)
        unsafe_agent = RBSFSAC(config, seed=seed)
        safe_transition = replace(
            _transition(0, reward=1.0, cost=0.0),
            next_candidates=regenerated,
        )
        unsafe_transition = replace(
            _transition(0, reward=1.0, cost=1.0),
            next_candidates=regenerated,
        )

        safe_agent.update((safe_transition,))
        unsafe_agent.update((unsafe_transition,))
        safe_after = safe_agent.action_probabilities(
            CONTEXT, regenerated, (True, True, True)
        )
        unsafe_after = unsafe_agent.action_probabilities(
            CONTEXT, regenerated, (True, True, True)
        )

        assert unsafe_after[0] < safe_after[0]


def test_single_legal_next_action_has_finite_soft_target_and_update() -> None:
    agent = RBSFSAC(_config(), seed=13)
    transition = _transition(
        0,
        reward=0.5,
        mask=(True, False, False),
    )

    diagnostics = agent.update((transition,))

    assert all(torch.isfinite(torch.tensor(value)) for value in diagnostics.values())
    probabilities = agent.action_probabilities(CONTEXT, CANDIDATES, (True, False, False))
    assert probabilities == pytest.approx((1.0, 0.0, 0.0))


def test_replay_rejects_unbound_receipt_evidence() -> None:
    agent = RBSFSAC(_config(), seed=1)
    with pytest.raises(ValueError, match="receipt_sha256"):
        agent.update((_transition(0, reward=1.0, receipt_hash="missing"),))


def test_training_state_restores_optimizers_dual_alpha_and_sampling_rng() -> None:
    config = _config(cost_budgets=(0.1,), dual_learning_rate=0.1)
    agent = RBSFSAC(config, seed=23)
    transitions = (
        _transition(0, reward=0.0, cost=0.0),
        _transition(1, reward=1.0, cost=0.0),
        _transition(2, reward=2.0, cost=1.0),
    )
    _train(agent, transitions, steps=20)
    state = agent.state_dict()

    restored = RBSFSAC(config, seed=999)
    restored.load_state_dict(state)
    assert restored.update_count == agent.update_count
    assert restored.alpha.item() == pytest.approx(agent.alpha.item())
    assert tuple(restored.dual.tolist()) == pytest.approx(tuple(agent.dual.tolist()))
    assert restored.action_probabilities(CONTEXT, CANDIDATES, (True, True, True)) == pytest.approx(
        agent.action_probabilities(CONTEXT, CANDIDATES, (True, True, True))
    )
    original_actions = [
        agent.select_action(CONTEXT, CANDIDATES, (True, True, True))[0] for _ in range(8)
    ]
    restored_actions = [
        restored.select_action(CONTEXT, CANDIDATES, (True, True, True))[0] for _ in range(8)
    ]
    assert restored_actions == original_actions


def test_constructor_does_not_reset_process_global_random_generators() -> None:
    random.seed(101)
    torch.manual_seed(202)
    python_state = random.getstate()
    torch_state = torch.random.get_rng_state().clone()
    RBSFSAC(_config(), seed=303)
    assert random.getstate() == python_state
    assert torch.equal(torch.random.get_rng_state(), torch_state)


def test_initial_entropy_temperature_must_be_positive() -> None:
    with pytest.raises(ValueError, match="initial_alpha"):
        _config(initial_alpha=0.0)


@pytest.mark.parametrize("scale", [0.0, -0.01])
def test_receipt_reward_projection_scale_must_be_positive(scale: float) -> None:
    with pytest.raises(ValueError, match="receipt_reward_projection_scale"):
        _config(receipt_reward_projection_scale=scale)
