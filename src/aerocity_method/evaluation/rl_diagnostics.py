"""Mechanical checks that the RL actor contributes out-of-sample signal."""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Any

from aerocity_method.contracts.io import finite_number


@dataclass(frozen=True, slots=True)
class RLDiagnosticThresholds:
    minimum_paired_episodes: int = 4
    minimum_return_gain: float = 0.0
    minimum_rank_correlation: float = 0.10
    minimum_parameter_delta: float = 1e-12
    minimum_checkpoint_match: float = 1.0

    def __post_init__(self) -> None:
        if self.minimum_paired_episodes < 2:
            raise ValueError("minimum_paired_episodes must be at least two")
        for name in (
            "minimum_return_gain",
            "minimum_rank_correlation",
            "minimum_parameter_delta",
            "minimum_checkpoint_match",
        ):
            value = finite_number(getattr(self, name), name)
            object.__setattr__(self, name, value)
        if not -1.0 <= self.minimum_rank_correlation <= 1.0:
            raise ValueError("minimum rank correlation must be in [-1, 1]")
        if self.minimum_parameter_delta < 0.0:
            raise ValueError("minimum parameter delta must be non-negative")
        if not 0.0 <= self.minimum_checkpoint_match <= 1.0:
            raise ValueError("minimum checkpoint match must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class RLDiagnosticEvidence:
    trained_returns: tuple[float, ...]
    random_actor_returns: tuple[float, ...]
    frozen_actor_returns: tuple[float, ...]
    actor_off_returns: tuple[float, ...]
    shuffled_label_returns: tuple[float, ...]
    heldout_rank_correlation: float
    checkpoint_action_match: float
    actor_parameter_delta: float
    critic_parameter_delta: float

    def __post_init__(self) -> None:
        groups = (
            self.trained_returns,
            self.random_actor_returns,
            self.frozen_actor_returns,
            self.actor_off_returns,
            self.shuffled_label_returns,
        )
        lengths = {len(group) for group in groups}
        if len(lengths) != 1:
            raise ValueError("RL diagnostic return groups must use paired episodes")
        for group in groups:
            for value in group:
                finite_number(value, "diagnostic return")
        for name in (
            "heldout_rank_correlation",
            "checkpoint_action_match",
            "actor_parameter_delta",
            "critic_parameter_delta",
        ):
            value = finite_number(getattr(self, name), name)
            object.__setattr__(self, name, value)
        if not -1.0 <= self.heldout_rank_correlation <= 1.0:
            raise ValueError("heldout_rank_correlation must be in [-1, 1]")
        if not 0.0 <= self.checkpoint_action_match <= 1.0:
            raise ValueError("checkpoint_action_match must be in [0, 1]")
        if self.actor_parameter_delta < 0.0 or self.critic_parameter_delta < 0.0:
            raise ValueError("parameter deltas must be non-negative")


def _mean_paired_gain(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    return statistics.fmean(a - b for a, b in zip(left, right, strict=True))


def evaluate_rl_diagnostics(
    evidence: RLDiagnosticEvidence,
    thresholds: RLDiagnosticThresholds | None = None,
) -> dict[str, Any]:
    thresholds = thresholds or RLDiagnosticThresholds()
    sample_count = len(evidence.trained_returns)
    gains = {
        "over_random_actor": _mean_paired_gain(
            evidence.trained_returns, evidence.random_actor_returns
        ),
        "over_frozen_actor": _mean_paired_gain(
            evidence.trained_returns, evidence.frozen_actor_returns
        ),
        "over_actor_off": _mean_paired_gain(evidence.trained_returns, evidence.actor_off_returns),
        "over_shuffled_labels": _mean_paired_gain(
            evidence.trained_returns, evidence.shuffled_label_returns
        ),
    }
    reasons: list[str] = []
    if sample_count < thresholds.minimum_paired_episodes:
        reasons.append("PAIRED_EPISODES_INSUFFICIENT")
    if evidence.actor_parameter_delta <= thresholds.minimum_parameter_delta:
        reasons.append("ACTOR_PARAMETERS_UNCHANGED")
    if evidence.critic_parameter_delta <= thresholds.minimum_parameter_delta:
        reasons.append("CRITIC_PARAMETERS_UNCHANGED")
    comparisons = {
        "over_random_actor": "TRAINED_NOT_BETTER_THAN_RANDOM_ACTOR",
        "over_frozen_actor": "TRAINED_NOT_BETTER_THAN_FROZEN_ACTOR",
        "over_actor_off": "TRAINED_NOT_BETTER_THAN_ACTOR_OFF",
        "over_shuffled_labels": "SHUFFLED_LABEL_CONTROL_NOT_WORSE",
    }
    for key, reason in comparisons.items():
        if gains[key] <= thresholds.minimum_return_gain:
            reasons.append(reason)
    if evidence.heldout_rank_correlation < thresholds.minimum_rank_correlation:
        reasons.append("HELDOUT_RANKING_SIGNAL_TOO_LOW")
    if evidence.checkpoint_action_match < thresholds.minimum_checkpoint_match:
        reasons.append("CHECKPOINT_REPLAY_MISMATCH")
    if "PAIRED_EPISODES_INSUFFICIENT" in reasons:
        status = "VALIDITY_NOT_READY"
    else:
        status = "PASS" if not reasons else "ATTRIBUTION_UNRESOLVED"
    return {
        "status": status,
        "reasons": reasons,
        "paired_episodes": sample_count,
        "paired_mean_gains": gains,
        "heldout_rank_correlation": evidence.heldout_rank_correlation,
        "checkpoint_action_match": evidence.checkpoint_action_match,
        "actor_parameter_delta": evidence.actor_parameter_delta,
        "critic_parameter_delta": evidence.critic_parameter_delta,
    }
