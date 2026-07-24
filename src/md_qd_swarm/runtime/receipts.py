"""Receipt contract for selected -> applied -> observed actions."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass, field

LIFECYCLE = (
    "selected",
    "admitted",
    "commanded",
    "guarded",
    "applied",
    "arrival",
    "dwell",
    "frames",
    "observation",
)


@dataclass(frozen=True, slots=True)
class ActionToken:
    action_id: str
    task_hash: str
    route_pose_ids: tuple[str, ...]
    context_hash: str
    descriptor: tuple[float, float, float]
    factor_arm: str = "Q1R1"

    def digest(self) -> str:
        payload = json.dumps(
            self.__dict__
            if hasattr(self, "__dict__")
            else {
                "action_id": self.action_id,
                "task_hash": self.task_hash,
                "route_pose_ids": self.route_pose_ids,
                "context_hash": self.context_hash,
                "descriptor": self.descriptor,
                "factor_arm": self.factor_arm,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True, slots=True)
class ActionReceipt:
    token_digest: str
    stages: tuple[str, ...]
    inside_frustum_ids: frozenset[str] = field(default_factory=frozenset)
    semantic_depth_confirmed_ids: frozenset[str] = field(default_factory=frozenset)
    elapsed_s: float = 0.0

    def is_complete(self) -> bool:
        return self.stages == LIFECYCLE


class ReceiptBuilder:
    """Build a receipt while rejecting skipped or reordered physical stages."""

    def __init__(self, token: ActionToken) -> None:
        self._token = token
        self._stages: list[str] = []
        self._inside: frozenset[str] = frozenset()
        self._confirmed: frozenset[str] = frozenset()
        self._elapsed_s = 0.0

    def advance(self, stage: str) -> ReceiptBuilder:
        expected = LIFECYCLE[len(self._stages)] if len(self._stages) < len(LIFECYCLE) else None
        if stage != expected:
            raise ValueError(f"expected lifecycle stage {expected!r}, got {stage!r}")
        self._stages.append(stage)
        return self

    def observe(
        self, inside_frustum_ids: Iterable[str], confirmed_ids: Iterable[str], elapsed_s: float
    ) -> ReceiptBuilder:
        if "frames" not in self._stages or "observation" not in self._stages:
            raise ValueError("observations require frames and observation lifecycle stages")
        self._inside = frozenset(inside_frustum_ids)
        self._confirmed = frozenset(confirmed_ids)
        if not self._confirmed.issubset(self._inside):
            raise ValueError("semantic/depth confirmations must be inside the camera frustum")
        self._elapsed_s = float(elapsed_s)
        return self

    def build(self) -> ActionReceipt:
        if tuple(self._stages) != LIFECYCLE:
            raise ValueError("cannot finalize an incomplete action receipt")
        return ActionReceipt(
            self._token.digest(),
            tuple(self._stages),
            self._inside,
            self._confirmed,
            self._elapsed_s,
        )
