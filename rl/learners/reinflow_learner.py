"""ReinFlow placeholder for the final inner learner."""

from __future__ import annotations

from typing import Any

from rl.learners.base import BaseLearner, LearnerResult


class ReinFlowLearner(BaseLearner):
    learner_name = "reinflow"

    def train(self, config: dict[str, Any]) -> LearnerResult:
        return LearnerResult(checkpoint_path=None, training_curve=[], metadata={"status": "placeholder", "config": config})

