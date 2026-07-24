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
    communication_bandwidth_kbps: float = 0.0
    communication_latency_ms: float = 0.0
    communication_packet_loss_rate: float = 0.0
    communication_range_m: float = 0.0
    map_staleness_s: float = 0.0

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
    agent_route_pose_ids: tuple[tuple[str, ...], ...] = ()
    agent_route_headings_deg: tuple[tuple[float, ...], ...] = ()

    def __post_init__(self) -> None:
        if self.agent_route_headings_deg and len(self.agent_route_headings_deg) != len(
            self.agent_route_pose_ids
        ):
            raise ValueError("agent route and heading chain counts differ")
        for route, headings in zip(
            self.agent_route_pose_ids, self.agent_route_headings_deg, strict=False
        ):
            if headings and len(headings) != len(route):
                raise ValueError("each waypoint needs one heading command")


@dataclass(frozen=True, slots=True)
class RealizedDescriptor:
    confirmation_auc: float
    frustum_exposure_fraction: float
    communication_load_fraction: float

    def as_tuple(self) -> tuple[float, float, float]:
        return (
            self.confirmation_auc,
            self.frustum_exposure_fraction,
            self.communication_load_fraction,
        )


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
        self._communication_bandwidth_kbps = task.communication_bandwidth_kbps
        self.factor_arm = factor_arm
        self.bins = bins
        self._archive: dict[tuple[int, int, int], ArchiveEntry] = {}
        self._value: dict[str, float] = {}
        self._step = 0

    @property
    def qd_enabled(self) -> bool:
        return self.factor_arm.startswith("Q1")

    @property
    def rl_enabled(self) -> bool:
        return self.factor_arm.endswith("R1")

    @property
    def archive(self) -> dict[tuple[int, int, int], ArchiveEntry]:
        return dict(self._archive)

    @property
    def value_estimates(self) -> dict[str, float]:
        return dict(self._value)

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
        def score(item: RouteCandidate) -> float:
            baseline = -item.expected_cost_s / max(context.remaining_budget_s, 1.0)
            qd_score = 0.0
            if self.qd_enabled:
                cell = self._cell(item.descriptor)
                qd_score = (1.0 if cell not in self._archive else 0.0) + 0.05 * sum(
                    item.descriptor
                )
            rl_score = self._value.get(item.candidate_id, 0.0) if self.rl_enabled else 0.0
            return baseline + qd_score + rl_score

        ranked = sorted(feasible, key=lambda item: (score(item), item.candidate_id), reverse=True)
        selected = ranked[0]
        if not selected.agent_route_pose_ids:
            raise ValueError("multi-agent candidate requires explicit per-agent routes")
        if len(selected.agent_route_pose_ids) != context.fleet_size:
            raise ValueError("multi-agent candidate must contain one route per fleet member")
        self._step += 1
        return ActionToken(
            action_id=f"{self._step:06d}-{selected.candidate_id}",
            task_hash=self.task_public_hash,
            route_pose_ids=selected.route_pose_ids,
            context_hash=context.digest(),
            descriptor=selected.descriptor,
            factor_arm=self.factor_arm,
            agent_route_pose_ids=selected.agent_route_pose_ids,
            agent_route_headings_deg=selected.agent_route_headings_deg,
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
            min(
                1.0,
                receipt.communication_bytes
                / max(
                    1.0,
                    (self._communication_bandwidth_kbps * 1000.0 / 8.0)
                    * max(receipt.elapsed_s, 1.0),
                ),
            ),
        )
        cell = self._cell(realized.as_tuple())
        score = confirmation_auc - 0.05 * realized.communication_load_fraction
        incumbent = self._archive.get(cell)
        if self.qd_enabled and (incumbent is None or score > incumbent.score):
            self._archive[cell] = ArchiveEntry(token, realized, score)
        if self.rl_enabled:
            candidate_id = token.action_id.split("-", 1)[-1]
            self._value[candidate_id] = 0.8 * self._value.get(candidate_id, 0.0) + 0.2 * score
        return realized
