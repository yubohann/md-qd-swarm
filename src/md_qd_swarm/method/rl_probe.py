"""Deterministic replay of public native RB-SF-SAC transitions."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from typing import Any

from ..contracts import PublicEpisodeSpec
from ..runtime.receipts import ActionProposal, PublicActionOutcome
from .neural_selector import (
    encode_public_context,
    encode_route_candidate,
    public_outcome_costs,
    public_outcome_reward,
)
from .policy_contract import PublicRouteFeatures
from .process_boundary import (
    validate_proposal_against_admitted_candidates,
    validate_public_rl_probe,
)
from .qdr import PublicContext, RouteCandidate
from .rb_sf_sac import RBSFSAC, RBSFSACConfig, RBSFTransition


@dataclass(frozen=True, slots=True)
class PublicRLReplay:
    transition: RBSFTransition
    evaluation_context: tuple[float, ...]
    evaluation_candidates: tuple[tuple[float, ...], ...]
    evaluation_mask: tuple[bool, ...]
    source_action_index: int


def config_from_public_rl_probe(payload: Mapping[str, Any]) -> RBSFSACConfig:
    probe = validate_public_rl_probe(payload)
    update_request = probe["update_request"]
    raw_config = dict(update_request["selection_request"]["policy_abi"]["rb_sf_sac_config"])
    raw_config["behavior_preferences"] = tuple(raw_config["behavior_preferences"])
    raw_config["cost_budgets"] = tuple(raw_config["cost_budgets"])
    return RBSFSACConfig(**raw_config)


def replay_from_public_rl_probe(
    payload: Mapping[str, Any],
    config: RBSFSACConfig,
    *,
    reward_override: float | None = None,
    costs_override: tuple[float, ...] | None = None,
) -> PublicRLReplay:
    """Rebuild the exact public transition without evaluator-private target truth."""

    probe = validate_public_rl_probe(payload)
    update_request = probe["update_request"]
    selection = update_request["selection_request"]
    episode = PublicEpisodeSpec(**selection["episode"])
    context = PublicContext(**selection["context"])
    candidates = tuple(RouteCandidate(**row) for row in selection["candidates"])
    public_features = tuple(
        PublicRouteFeatures(**row) for row in selection["candidate_public_features"]
    )
    initial_mask = tuple(bool(value) for value in selection["legal_mask"])
    proposal = ActionProposal(**update_request["proposal"])
    outcome = PublicActionOutcome(**update_request["outcome"])
    action_index = validate_proposal_against_admitted_candidates(selection, proposal)

    context_features = encode_public_context(context, episode)
    candidate_features = tuple(
        encode_route_candidate(item, context, features)
        for item, features in zip(candidates, public_features, strict=True)
    )
    terminal = bool(update_request["terminal"])
    if terminal:
        next_context_features = context_features
        next_candidate_features = candidate_features
        next_mask = initial_mask
    else:
        next_context = PublicContext(**update_request["next_context"])
        next_candidates = tuple(
            RouteCandidate(**row) for row in update_request["next_candidates"]
        )
        next_public_features = tuple(
            PublicRouteFeatures(**row)
            for row in update_request["next_candidate_public_features"]
        )
        next_mask = tuple(bool(value) for value in update_request["next_legal_mask"])
        next_context_features = encode_public_context(next_context, episode)
        next_candidate_features = tuple(
            encode_route_candidate(item, next_context, features)
            for item, features in zip(
                next_candidates, next_public_features, strict=True
            )
        )

    reward = (
        public_outcome_reward(episode, outcome)
        if reward_override is None
        else float(reward_override)
    )
    costs = (
        public_outcome_costs(episode, outcome)
        if costs_override is None
        else tuple(float(value) for value in costs_override)
    )
    transition = RBSFTransition(
        context=context_features,
        candidates=candidate_features,
        action_mask=initial_mask,
        action_index=action_index,
        reward=reward,
        realized_behavior=(
            *outcome.realized_descriptor,
            1.0 - outcome.duplicate_coverage_fraction,
        ),
        costs=costs,
        duration_s=max(outcome.elapsed_s, 1e-6),
        next_context=next_context_features,
        next_candidates=next_candidate_features,
        next_action_mask=next_mask,
        terminal=terminal,
        action_token_sha256=outcome.action_token_sha256,
        receipt_sha256=outcome.receipt_sha256,
        realized_descriptor_sha256=outcome.realized_descriptor_evidence_hash,
    )
    transition.validate(config)
    return PublicRLReplay(
        transition=transition,
        evaluation_context=next_context_features,
        evaluation_candidates=next_candidate_features,
        evaluation_mask=next_mask,
        source_action_index=action_index,
    )


def _argmax_legal(probabilities: tuple[float, ...], mask: tuple[bool, ...]) -> int:
    legal = tuple(index for index, value in enumerate(mask) if value)
    if not legal:
        raise ValueError("policy evaluation requires at least one legal action")
    return max(legal, key=probabilities.__getitem__)


def _nearest_legal_candidate(replay: PublicRLReplay) -> int:
    source = replay.transition.candidates[replay.source_action_index]
    legal = tuple(index for index, value in enumerate(replay.evaluation_mask) if value)
    return min(
        legal,
        key=lambda index: math.sqrt(
            sum(
                (first - second) ** 2
                for first, second in zip(
                    source, replay.evaluation_candidates[index], strict=True
                )
            )
        ),
    )


def run_public_rl_probe_case(
    payload: Mapping[str, Any],
    config: RBSFSACConfig,
    *,
    seed: int,
    update_steps: int,
    outcome_mode: str = "native",
) -> dict[str, Any]:
    """Stress one immutable receipt while reporting behavior, not only loss."""

    if update_steps < 1:
        raise ValueError("update_steps must be positive")
    native = replay_from_public_rl_probe(payload, config)
    if outcome_mode == "native":
        replay = native
    elif outcome_mode == "positive":
        replay = replace(
            native,
            transition=replace(
                native.transition,
                reward=abs(native.transition.reward) + 0.5,
                costs=(0.0,) * config.cost_dim,
            ),
        )
    elif outcome_mode == "negative":
        replay = replace(
            native,
            transition=replace(
                native.transition,
                reward=-abs(native.transition.reward) - 0.5,
                costs=(0.0,) * config.cost_dim,
            ),
        )
    elif outcome_mode == "unsafe":
        replay = replace(
            native,
            transition=replace(
                native.transition,
                reward=abs(native.transition.reward) + 0.5,
                costs=(1.0,) + (0.0,) * (config.cost_dim - 1),
            ),
        )
    else:
        raise ValueError(f"unsupported outcome_mode: {outcome_mode}")

    core = RBSFSAC(config, seed=seed)
    before = core.action_probabilities(
        replay.evaluation_context,
        replay.evaluation_candidates,
        replay.evaluation_mask,
    )
    diagnostics: dict[str, float] = {}
    for _ in range(update_steps):
        diagnostics = core.update((replay.transition,))
    after = core.action_probabilities(
        replay.evaluation_context,
        replay.evaluation_candidates,
        replay.evaluation_mask,
    )
    tv_distance = 0.5 * sum(
        abs(first - second) for first, second in zip(before, after, strict=True)
    )
    nearest_index = _nearest_legal_candidate(replay)
    result = {
        "seed": seed,
        "update_steps": update_steps,
        "outcome_mode": outcome_mode,
        "config": asdict(config),
        "source_action_index": replay.source_action_index,
        "nearest_evaluation_candidate_index": nearest_index,
        "probabilities_before": before,
        "probabilities_after": after,
        "policy_total_variation_distance": tv_distance,
        "selected_index_before": _argmax_legal(before, replay.evaluation_mask),
        "selected_index_after": _argmax_legal(after, replay.evaluation_mask),
        "argmax_changed": _argmax_legal(before, replay.evaluation_mask)
        != _argmax_legal(after, replay.evaluation_mask),
        "nearest_candidate_probability_shift": after[nearest_index] - before[nearest_index],
        "legal_action_count": sum(replay.evaluation_mask),
        "last_update_diagnostics": diagnostics,
    }
    numeric_values = (
        *before,
        *after,
        tv_distance,
        result["nearest_candidate_probability_shift"],
        *diagnostics.values(),
    )
    if any(not math.isfinite(float(value)) for value in numeric_values):
        raise FloatingPointError("public RL probe case produced non-finite evidence")
    return result
