"""Evidence-swarm multi-fidelity scheduler helpers.

The outer search still evaluates most candidates at the configured initial
fidelity. Promotion, however, needs a paper-auditable score that combines local
quality with descriptor novelty, archive contribution, cost, and any cheap
official-benchmark alignment evidence we have.
"""

from __future__ import annotations

from dataclasses import dataclass, field


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


FIDELITY_ORDER = ("F0_proxy", "F1_short_rollout", "F2_short_finetune", "F3_full_train", "F4_isaaclab")


@dataclass
class EvidenceState:
    candidate_id: str
    fidelity_history: list[str] = field(default_factory=list)
    quality_history: list[float] = field(default_factory=list)
    cost_spent: float = 0.0

    def add(self, fidelity: str, quality: float, cost: float) -> None:
        self.fidelity_history.append(fidelity)
        self.quality_history.append(float(quality))
        self.cost_spent += float(cost)

    @property
    def last_quality(self) -> float:
        return self.quality_history[-1] if self.quality_history else 0.0


class FidelityScheduler:
    def __init__(self, *, initial_fidelity: str = "F0_proxy") -> None:
        if initial_fidelity not in FIDELITY_ORDER:
            raise ValueError(f"Unknown fidelity: {initial_fidelity}")
        self.initial_fidelity = initial_fidelity

    def initial(self) -> str:
        return self.initial_fidelity

    def promotion_score(
        self,
        *,
        quality: float,
        archive_updated: bool,
        descriptor_novelty: float,
        cost: float,
        official_prior: float = 0.0,
        uncertainty: float = 0.0,
        low_high_disagreement: float = 0.0,
    ) -> float:
        """Return an evidence score for expensive promotion.

        `official_prior` is normalized softly because the SAREnv bridge score is
        not a probability. It should help choose candidates for high-fidelity
        replay, not replace real official-driver evaluation.
        """

        normalized_prior = _clamp01(float(official_prior) / 1.5)
        normalized_cost = _clamp01(float(cost))
        return (
            0.28 * _clamp01(quality)
            + 0.18 * float(bool(archive_updated))
            + 0.22 * _clamp01(descriptor_novelty)
            + 0.22 * normalized_prior
            + 0.05 * _clamp01(uncertainty)
            + 0.05 * _clamp01(low_high_disagreement)
            - 0.05 * normalized_cost
        )

    def robust_promotion_score(
        self,
        *,
        quality: float,
        archive_updated: bool,
        descriptor_novelty: float,
        cost: float,
        official_prior: float = 0.0,
        uncertainty: float = 0.0,
        low_high_disagreement: float = 0.0,
    ) -> float:
        """Return a distribution-robust score for official-bridge promotion.

        Patch15 showed that the exploratory evidence score can overfit a narrow
        official bridge. This variant preserves the official prior's ranking
        gradient, then gates it with local quality and budget cost. Descriptor
        novelty remains useful, but it cannot dominate broad official alignment.
        """

        normalized_prior = _clamp01(float(official_prior) / 2.4)
        normalized_quality = _clamp01(quality)
        normalized_cost = _clamp01(float(cost))
        consistency_floor = min(normalized_prior, normalized_quality)
        return (
            0.52 * normalized_prior
            + 0.20 * normalized_quality
            + 0.10 * consistency_floor
            + 0.07 * float(bool(archive_updated))
            + 0.06 * _clamp01(descriptor_novelty)
            + 0.03 * _clamp01(uncertainty)
            + 0.02 * _clamp01(low_high_disagreement)
            - 0.04 * normalized_cost
        )

    def should_promote(
        self,
        *,
        quality: float,
        archive_updated: bool,
        descriptor_novelty: float,
        cost: float,
        official_prior: float = 0.0,
        uncertainty: float = 0.0,
        low_high_disagreement: float = 0.0,
    ) -> bool:
        score = self.promotion_score(
            quality=quality,
            archive_updated=archive_updated,
            descriptor_novelty=descriptor_novelty,
            cost=cost,
            official_prior=official_prior,
            uncertainty=uncertainty,
            low_high_disagreement=low_high_disagreement,
        )
        return score >= 0.42
