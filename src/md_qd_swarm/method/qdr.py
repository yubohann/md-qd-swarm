"""A CPU-testable contextual online QD+RL core.

The method sees public context and physical observations only. Target truth,
oracle reachability and evaluator loss sets are intentionally absent here.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from ..contracts import TaskSpec
from ..runtime.receipts import ActionReceipt, ActionToken


@dataclass(frozen=True, slots=True)
class PublicContext:
    task_public_hash: str
    fleet_size: int
    recognition_range_m: float
    camera_pitch_deg: float
    communication: str
    remaining_budget_s: float
    belief_entropy: float
    safety_margin: float

    def digest(self) -> str:
        payload = (
            "|".join(str(value) for value in self.__dict__.values())
            if hasattr(self, "__dict__")
            else repr(self)
        )
        return hashlib.sha256(payload.encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class RouteCandidate:
    candidate_id: str
    route_pose_ids: tuple[str, ...]
    expected_cost_s: float
    descriptor: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class RealizedDescriptor:
    coverage_fraction: float
    altitude_entropy: float
    communication_load: float

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.coverage_fraction, self.altitude_entropy, self.communication_load)


@dataclass(frozen=True, slots=True)
class ArchiveEntry:
    token: ActionToken
    realized: RealizedDescriptor
    score: float


class ContextualOnlineQDRL:
    """Select routes, update a descriptor archive, and learn from confirmation AUC."""

    def __init__(self, task: TaskSpec, *, factor_arm: str = "Q1R1", bins: int = 8) -> None:
        if factor_arm not in {"Q1R1", "Q1R0", "Q0R1", "Q0R0"}:
            raise ValueError("factor_arm must be Q1R1, Q1R0, Q0R1 or Q0R0")
        if bins < 2:
            raise ValueError("archive needs at least two bins")
        self.task_public_hash = task.public_hash
        self.factor_arm = factor_arm
        self.bins = bins
        self._archive: dict[tuple[int, int, int], ArchiveEntry] = {}
        self._value: dict[str, float] = {}
        self._step = 0

    @property
    def archive(self) -> dict[tuple[int, int, int], ArchiveEntry]:
        return dict(self._archive)

    def _cell(self, descriptor: tuple[float, float, float]) -> tuple[int, int, int]:
        return tuple(
            max(0, min(self.bins - 1, int(max(0.0, min(0.999999, value)) * self.bins)))
            for value in descriptor
        )  # type: ignore[return-value]

    def select(self, context: PublicContext, candidates: tuple[RouteCandidate, ...]) -> ActionToken:
        if context.task_public_hash != self.task_public_hash:
            raise ValueError("public context belongs to another task")
        feasible = tuple(
            item for item in candidates if item.expected_cost_s <= context.remaining_budget_s
        )
        if not feasible:
            raise ValueError("no route candidate fits the remaining budget")
        ranked = sorted(
            feasible,
            key=lambda item: (
                self._value.get(item.candidate_id, 0.0)
                + (0.1 * len(self._archive) if self.factor_arm in {"Q1R1", "Q0R1"} else 0.0)
                + (sum(item.descriptor) if self.factor_arm in {"Q1R1", "Q1R0"} else 0.0),
                item.candidate_id,
            ),
            reverse=True,
        )
        selected = ranked[0]
        self._step += 1
        return ActionToken(
            action_id=f"{self._step:06d}-{selected.candidate_id}",
            task_hash=self.task_public_hash,
            route_pose_ids=selected.route_pose_ids,
            context_hash=context.digest(),
            descriptor=selected.descriptor,
            factor_arm=self.factor_arm,
        )

    def update_from_receipt(
        self, token: ActionToken, receipt: ActionReceipt, confirmation_auc: float
    ) -> RealizedDescriptor:
        if token.task_hash != self.task_public_hash or receipt.token_digest != token.digest():
            raise ValueError("receipt does not match selected action")
        if not 0.0 <= confirmation_auc <= 1.0:
            raise ValueError("confirmation_auc must be in [0, 1]")
        coverage = min(1.0, confirmation_auc)
        realized = RealizedDescriptor(
            coverage,
            min(1.0, len(receipt.inside_frustum_ids) / 8.0),
            min(1.0, receipt.elapsed_s / 600.0),
        )
        cell = self._cell(realized.as_tuple())
        score = confirmation_auc - 0.05 * realized.communication_load
        incumbent = self._archive.get(cell)
        if incumbent is None or score > incumbent.score:
            self._archive[cell] = ArchiveEntry(token, realized, score)
        self._value[token.action_id.split("-", 1)[-1]] = (
            0.8 * self._value.get(token.action_id.split("-", 1)[-1], 0.0) + 0.2 * score
        )
        return realized
