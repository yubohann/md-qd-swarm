"""Stable learner interface for future inner RL implementations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LearnerResult:
    checkpoint_path: str | None
    training_curve: list[dict[str, float]]
    metadata: dict[str, Any]


class BaseLearner:
    learner_name = "base"

    def train(self, config: dict[str, Any]) -> LearnerResult:
        raise NotImplementedError

