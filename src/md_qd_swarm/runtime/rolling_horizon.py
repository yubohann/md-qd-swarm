"""Fail-closed terminal semantics for rolling-horizon search episodes."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field

from .receipts import ActionReceipt


def _canonical_sha256(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class RollingHorizonDecision:
    should_continue: bool
    terminal: bool
    task_completed: bool
    terminal_reason: str | None
    remaining_budget_s: float
    performance_claim_admitted: bool

    @property
    def digest(self) -> str:
        return _canonical_sha256(asdict(self))


@dataclass(frozen=True, slots=True)
class EpisodeExecutionReceipt:
    """Evaluator-private hash chain for a complete rolling episode."""

    episode_hash: str
    action_token_sha256: tuple[str, ...]
    action_receipt_sha256: tuple[str, ...]
    cumulative_inside_frustum_ids: frozenset[str] = field(default_factory=frozenset)
    cumulative_confirmed_ids: frozenset[str] = field(default_factory=frozenset)
    cumulative_elapsed_s: float = 0.0
    cumulative_energy_j: float = 0.0
    collision_count: int = 0
    guard_intervention_count: int = 0
    terminal: bool = False
    task_completed: bool = False
    terminal_reason: str | None = None
    terminal_decision_sha256: str = ""
    performance_claim_admitted: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "action_token_sha256", tuple(self.action_token_sha256))
        object.__setattr__(self, "action_receipt_sha256", tuple(self.action_receipt_sha256))
        object.__setattr__(
            self,
            "cumulative_inside_frustum_ids",
            frozenset(self.cumulative_inside_frustum_ids),
        )
        object.__setattr__(
            self, "cumulative_confirmed_ids", frozenset(self.cumulative_confirmed_ids)
        )
        digests = (
            self.episode_hash,
            self.terminal_decision_sha256,
            *self.action_token_sha256,
            *self.action_receipt_sha256,
        )
        if any(
            len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
            for value in digests
        ):
            raise ValueError("episode receipt requires lowercase SHA-256 identities")
        if not self.action_token_sha256 or len(self.action_token_sha256) != len(
            self.action_receipt_sha256
        ):
            raise ValueError("episode receipt requires aligned non-empty action chains")
        if not self.cumulative_confirmed_ids.issubset(
            self.cumulative_inside_frustum_ids
        ):
            raise ValueError("episode confirmations must be inside cumulative N4")
        for name in ("cumulative_elapsed_s", "cumulative_energy_j"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
            object.__setattr__(self, name, value)
        for name in ("collision_count", "guard_intervention_count"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.task_completed and not self.terminal:
            raise ValueError("a completed episode must be terminal")
        if self.performance_claim_admitted and not self.terminal:
            raise ValueError("a non-terminal prefix cannot admit a performance claim")

    @property
    def digest(self) -> str:
        payload = asdict(self)
        payload["cumulative_inside_frustum_ids"] = sorted(
            self.cumulative_inside_frustum_ids
        )
        payload["cumulative_confirmed_ids"] = sorted(self.cumulative_confirmed_ids)
        return _canonical_sha256(payload)


def aggregate_episode_receipts(
    receipts: tuple[ActionReceipt, ...],
    decision: RollingHorizonDecision,
) -> EpisodeExecutionReceipt:
    """Bind every physical action receipt to the declared episode termination."""

    receipts = tuple(receipts)
    if not receipts:
        raise ValueError("cannot aggregate an empty episode receipt chain")
    episode_hashes = {receipt.episode_hash for receipt in receipts}
    if len(episode_hashes) != 1:
        raise ValueError("episode receipt chain mixes episode identities")
    token_digests = tuple(receipt.token_digest for receipt in receipts)
    if len(set(token_digests)) != len(token_digests):
        raise ValueError("episode receipt chain repeats an action token")
    return EpisodeExecutionReceipt(
        episode_hash=receipts[0].episode_hash,
        action_token_sha256=token_digests,
        action_receipt_sha256=tuple(receipt.digest() for receipt in receipts),
        cumulative_inside_frustum_ids=frozenset().union(
            *(receipt.inside_frustum_ids for receipt in receipts)
        ),
        cumulative_confirmed_ids=frozenset().union(
            *(receipt.semantic_depth_confirmed_ids for receipt in receipts)
        ),
        cumulative_elapsed_s=sum(receipt.elapsed_s for receipt in receipts),
        cumulative_energy_j=sum(receipt.energy_j for receipt in receipts),
        collision_count=sum(receipt.collision_count for receipt in receipts),
        guard_intervention_count=sum(
            receipt.guard_intervention_count for receipt in receipts
        ),
        terminal=decision.terminal,
        task_completed=decision.task_completed,
        terminal_reason=decision.terminal_reason,
        terminal_decision_sha256=decision.digest,
        performance_claim_admitted=decision.performance_claim_admitted,
    )


def decide_rolling_horizon(
    *,
    time_budget_s: float,
    cumulative_elapsed_s: float,
    cumulative_confirmed_count: int,
    formal_n2_count: int | None,
    hard_safety_failed: bool,
    legal_next_action_available: bool,
    executed_horizon_count: int,
    diagnostic_horizon_limit: int | None = None,
) -> RollingHorizonDecision:
    """Decide whether execution continues without turning a prefix into success."""

    budget = float(time_budget_s)
    elapsed = float(cumulative_elapsed_s)
    if not math.isfinite(budget) or budget <= 0.0:
        raise ValueError("time budget must be finite and positive")
    if not math.isfinite(elapsed) or elapsed < 0.0:
        raise ValueError("cumulative elapsed time must be finite and non-negative")
    for name, value in (
        ("cumulative_confirmed_count", cumulative_confirmed_count),
        ("executed_horizon_count", executed_horizon_count),
    ):
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if formal_n2_count is not None and (
        not isinstance(formal_n2_count, int)
        or isinstance(formal_n2_count, bool)
        or formal_n2_count < 0
        or cumulative_confirmed_count > formal_n2_count
    ):
        raise ValueError("formal N2 must be an integer upper bound on confirmations")
    if diagnostic_horizon_limit is not None and (
        not isinstance(diagnostic_horizon_limit, int)
        or isinstance(diagnostic_horizon_limit, bool)
        or diagnostic_horizon_limit < 1
    ):
        raise ValueError("diagnostic horizon limit must be a positive integer or None")
    if not isinstance(hard_safety_failed, bool) or not isinstance(
        legal_next_action_available, bool
    ):
        raise ValueError("rolling-horizon state flags must be boolean")

    remaining = max(0.0, budget - elapsed)
    if hard_safety_failed:
        return RollingHorizonDecision(
            False,
            True,
            False,
            "hard_safety_failure",
            remaining,
            False,
        )
    if formal_n2_count is not None and cumulative_confirmed_count == formal_n2_count:
        return RollingHorizonDecision(
            False,
            True,
            True,
            "formal_n2_reached",
            remaining,
            True,
        )
    if remaining <= 0.0:
        return RollingHorizonDecision(
            False,
            True,
            False,
            "time_budget_exhausted",
            0.0,
            formal_n2_count is not None,
        )
    if not legal_next_action_available:
        return RollingHorizonDecision(
            False,
            True,
            False,
            "no_legal_candidate",
            remaining,
            formal_n2_count is not None,
        )
    if (
        diagnostic_horizon_limit is not None
        and executed_horizon_count >= diagnostic_horizon_limit
    ):
        return RollingHorizonDecision(
            False,
            False,
            False,
            "diagnostic_horizon_limit",
            remaining,
            False,
        )
    return RollingHorizonDecision(True, False, False, None, remaining, False)
