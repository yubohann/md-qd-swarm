"""Constrained region operator credit for MD-QD-Swarm.

CROC keeps operator adaptation local to descriptor regions.  The intent is to
use official/high-fidelity evidence where it helps, without letting a global
prior collapse archive exploration.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from random import Random
from typing import Any, Iterable


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _descriptor_tuple(payload: Any) -> tuple[float, float, float, float] | None:
    if payload is None:
        return None
    if isinstance(payload, dict):
        values = payload.get("values")
    else:
        values = payload
    if not isinstance(values, (list, tuple)) or len(values) < 4:
        return None
    return tuple(_clamp01(float(item)) for item in values[:4])  # type: ignore[return-value]


def descriptor_region_key(values: Iterable[float], *, bins: int = 6) -> str:
    coords = [max(0, min(bins - 1, int(_clamp01(float(value)) * bins))) for value in list(values)[:4]]
    while len(coords) < 4:
        coords.append(bins // 2)
    return "_".join(str(item) for item in coords)


def record_region_key(record: dict[str, Any], *, bins: int = 6) -> str:
    descriptor = _descriptor_tuple(record.get("descriptor"))
    if descriptor is None:
        descriptor = _descriptor_tuple(record.get("target_descriptor"))
    if descriptor is None:
        descriptor = (0.5, 0.5, 0.5, 0.5)
    return descriptor_region_key(descriptor, bins=bins)


@dataclass
class RegionOperatorStats:
    region_key: str
    operator_id: str
    uses: int = 0
    mean_credit: float = 0.0
    mean_quality_delta: float = 0.0
    mean_alignment_delta: float = 0.0
    mean_cost: float = 0.0
    archive_updates: int = 0
    stalled_updates: int = 0

    def update(
        self,
        *,
        credit: float,
        quality_delta: float,
        alignment_delta: float,
        cost: float,
        archive_updated: bool,
    ) -> None:
        self.uses += 1
        rate = 1.0 / self.uses
        self.mean_credit = (1.0 - rate) * self.mean_credit + rate * float(credit)
        self.mean_quality_delta = (1.0 - rate) * self.mean_quality_delta + rate * float(quality_delta)
        self.mean_alignment_delta = (1.0 - rate) * self.mean_alignment_delta + rate * float(alignment_delta)
        self.mean_cost = (1.0 - rate) * self.mean_cost + rate * float(cost)
        if archive_updated:
            self.archive_updates += 1
        else:
            self.stalled_updates += 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "region_key": self.region_key,
            "operator_id": self.operator_id,
            "uses": self.uses,
            "mean_credit": self.mean_credit,
            "mean_quality_delta": self.mean_quality_delta,
            "mean_alignment_delta": self.mean_alignment_delta,
            "mean_cost": self.mean_cost,
            "archive_updates": self.archive_updates,
            "stalled_updates": self.stalled_updates,
            "archive_update_rate": self.archive_updates / max(1, self.uses),
        }


class RegionOperatorCredit:
    """Descriptor-region-local adaptive operator selector.

    The selector deliberately mixes local region credit, global operator credit,
    and random exploration. Region credit is ignored until enough local samples
    exist; this diversity guard prevents early official-prior noise from
    steering the whole archive.
    """

    def __init__(
        self,
        *,
        bins: int = 6,
        exploration_rate: float = 0.24,
        region_weight: float = 0.65,
        global_weight: float = 0.35,
        min_region_uses: int = 2,
        staged: bool = False,
        warmup_evaluations: int = 80,
        decay_end_evaluations: int = 128,
        min_region_gate: float = 0.18,
        stagnation_window: int = 32,
        stagnation_update_rate: float = 0.22,
        stagnation_gate: float = 0.58,
        exploration_boost: float = 0.14,
    ) -> None:
        self.bins = int(bins)
        self.exploration_rate = _clamp01(exploration_rate)
        self.region_weight = max(0.0, float(region_weight))
        self.global_weight = max(0.0, float(global_weight))
        self.min_region_uses = max(1, int(min_region_uses))
        self.staged = bool(staged)
        self.warmup_evaluations = max(1, int(warmup_evaluations))
        self.decay_end_evaluations = max(self.warmup_evaluations + 1, int(decay_end_evaluations))
        self.min_region_gate = _clamp01(min_region_gate)
        self.stagnation_window = max(4, int(stagnation_window))
        self.stagnation_update_rate = _clamp01(stagnation_update_rate)
        self.stagnation_gate = _clamp01(stagnation_gate)
        self.exploration_boost = _clamp01(exploration_boost)
        self.stats: dict[tuple[str, str], RegionOperatorStats] = {}
        self.update_log: list[dict[str, Any]] = []
        self.choice_log: list[dict[str, Any]] = []

    def region_key(self, values: Iterable[float]) -> str:
        return descriptor_region_key(values, bins=self.bins)

    def _recent_update_rate(self) -> float:
        if not self.update_log:
            return 1.0
        recent = self.update_log[-self.stagnation_window :]
        return sum(1 for item in recent if item.get("archive_updated")) / max(1, len(recent))

    def region_gate(self, *, evaluation_count: int = 0, archive_cell_count: int = 0) -> float:
        """Return how strongly local region credit should influence choice.

        Plain CROC keeps region credit active for the whole run.  The budget-160
        guard showed that this can over-constrain later generations.  Staged
        CROC treats local credit as a phase-dependent signal: strong during
        cold start, weak during healthy exploration, and re-enabled when recent
        archive updates indicate stagnation.
        """

        if not self.staged:
            return 1.0
        if evaluation_count <= self.warmup_evaluations:
            cold_start_gate = 1.0
        elif evaluation_count >= self.decay_end_evaluations:
            cold_start_gate = self.min_region_gate
        else:
            span = max(1, self.decay_end_evaluations - self.warmup_evaluations)
            progress = (evaluation_count - self.warmup_evaluations) / span
            cold_start_gate = 1.0 - progress * (1.0 - self.min_region_gate)

        update_rate = self._recent_update_rate()
        stagnation = self.stagnation_gate if update_rate < self.stagnation_update_rate else 0.0

        # If the archive is still extremely sparse relative to evaluations,
        # keep a mild region signal even after the cold-start window.
        sparse_ratio = archive_cell_count / max(1, evaluation_count)
        sparse_gate = 0.35 if sparse_ratio < 0.20 else 0.0
        return _clamp01(max(cold_start_gate, stagnation, sparse_gate))

    def choose(
        self,
        operators: list[Any],
        region_key: str,
        rng: Random,
        *,
        evaluation_count: int = 0,
        archive_cell_count: int = 0,
    ) -> Any:
        if not operators:
            raise ValueError("RegionOperatorCredit.choose requires operators")
        gate = self.region_gate(evaluation_count=evaluation_count, archive_cell_count=archive_cell_count)
        exploration_rate = _clamp01(self.exploration_rate + (1.0 - gate) * self.exploration_boost)
        if rng.random() < exploration_rate:
            chosen = rng.choice(operators)
            self._record_choice(chosen, region_key, gate, exploration_rate, evaluation_count, archive_cell_count)
            return chosen
        effective_region_weight = self.region_weight * gate
        effective_global_weight = self.global_weight + self.region_weight * (1.0 - gate)
        weight_norm = max(1e-9, effective_region_weight + effective_global_weight)
        effective_region_weight /= weight_norm
        effective_global_weight /= weight_norm
        scores = []
        for operator in operators:
            op_id = str(operator.operator_id)
            region_stats = self.stats.get((region_key, op_id))
            region_ready = region_stats is not None and region_stats.uses >= self.min_region_uses
            region_credit = region_stats.mean_credit if region_ready else 0.0
            global_credit = float(getattr(operator, "historical_credit", 0.0))
            score = effective_global_weight * global_credit + effective_region_weight * region_credit
            if region_stats is None:
                score += 0.03 * gate
            scores.append(score)
        floor = min(scores)
        weights = [math.exp(max(-4.0, min(4.0, score - floor))) for score in scores]
        total = sum(weights)
        pick = rng.random() * total
        running = 0.0
        for operator, weight in zip(operators, weights):
            running += weight
            if running >= pick:
                self._record_choice(operator, region_key, gate, exploration_rate, evaluation_count, archive_cell_count)
                return operator
        chosen = operators[-1]
        self._record_choice(chosen, region_key, gate, exploration_rate, evaluation_count, archive_cell_count)
        return chosen

    def _record_choice(
        self,
        operator: Any,
        region_key: str,
        gate: float,
        exploration_rate: float,
        evaluation_count: int,
        archive_cell_count: int,
    ) -> None:
        self.choice_log.append(
            {
                "operator_id": str(operator.operator_id),
                "region_key": region_key,
                "region_gate": gate,
                "exploration_rate": exploration_rate,
                "evaluation_count": int(evaluation_count),
                "archive_cell_count": int(archive_cell_count),
                "recent_update_rate": self._recent_update_rate(),
            }
        )
        if len(self.choice_log) > 240:
            del self.choice_log[: len(self.choice_log) - 240]

    def _legacy_choose(self, operators: list[Any], region_key: str, rng: Random) -> Any:
        if rng.random() < self.exploration_rate:
            return rng.choice(operators)
        scores = []
        for operator in operators:
            op_id = str(operator.operator_id)
            region_stats = self.stats.get((region_key, op_id))
            region_ready = region_stats is not None and region_stats.uses >= self.min_region_uses
            region_credit = region_stats.mean_credit if region_ready else 0.0
            global_credit = float(getattr(operator, "historical_credit", 0.0))
            score = self.global_weight * global_credit + self.region_weight * region_credit
            if region_stats is None:
                score += 0.03
            scores.append(score)
        floor = min(scores)
        weights = [math.exp(max(-4.0, min(4.0, score - floor))) for score in scores]
        total = sum(weights)
        pick = rng.random() * total
        running = 0.0
        for operator, weight in zip(operators, weights):
            running += weight
            if running >= pick:
                return operator
        return operators[-1]

    def update_from_records(
        self,
        *,
        child_record: dict[str, Any],
        parent_record: dict[str, Any] | None,
        archive_updated: bool,
    ) -> dict[str, Any] | None:
        operator_id = child_record.get("operator_id")
        if not operator_id:
            return None
        region_key = record_region_key(child_record, bins=self.bins)
        quality = float(child_record.get("quality", 0.0))
        parent_quality = float(parent_record.get("quality", 0.0)) if parent_record else 0.0
        alignment = float(child_record.get("official_alignment_score", 0.0))
        parent_alignment = float(parent_record.get("official_alignment_score", 0.0)) if parent_record else 0.0
        cost = float((child_record.get("metrics") or {}).get("evaluation_cost", 1.0))
        quality_delta = quality - parent_quality
        alignment_delta = alignment - parent_alignment

        # The stalled-update penalty is the diversity guard: a high local score
        # that repeatedly fails to improve or discover a cell is not allowed to
        # dominate a region.  Credit still includes child quality because a
        # child from a strong parent can be useful even when it is not strictly
        # better than its parent.
        positive_quality_delta = max(0.0, quality_delta)
        negative_quality_delta = max(0.0, -quality_delta)
        positive_alignment_delta = max(0.0, alignment_delta)
        negative_alignment_delta = max(0.0, -alignment_delta)
        stalled_penalty = 0.12 if not archive_updated else 0.0
        credit = (
            0.26 * _clamp01(quality)
            + 0.22 * float(bool(archive_updated))
            + 0.20 * positive_quality_delta
            + 0.12 * positive_alignment_delta
            - 0.10 * negative_quality_delta
            - 0.06 * negative_alignment_delta
            - 0.05 * _clamp01(cost)
            - stalled_penalty
        )
        key = (region_key, str(operator_id))
        stats = self.stats.get(key)
        if stats is None:
            stats = RegionOperatorStats(region_key=region_key, operator_id=str(operator_id))
            self.stats[key] = stats
        stats.update(
            credit=credit,
            quality_delta=quality_delta,
            alignment_delta=alignment_delta,
            cost=cost,
            archive_updated=archive_updated,
        )
        update = {
            "region_key": region_key,
            "operator_id": str(operator_id),
            "credit": credit,
            "quality_delta": quality_delta,
            "alignment_delta": alignment_delta,
            "cost": cost,
            "archive_updated": bool(archive_updated),
            "candidate_id": child_record.get("candidate_id"),
            "parent_ids": list(child_record.get("parent_ids") or []),
        }
        self.update_log.append(update)
        return update

    def to_dict(self) -> dict[str, Any]:
        operator_summary: dict[str, dict[str, Any]] = {}
        for stats in self.stats.values():
            summary = operator_summary.setdefault(
                stats.operator_id,
                {
                    "operator_id": stats.operator_id,
                    "uses": 0,
                    "mean_credit_sum": 0.0,
                    "archive_updates": 0,
                    "stalled_updates": 0,
                    "region_count": 0,
                },
            )
            summary["uses"] += stats.uses
            summary["mean_credit_sum"] += stats.mean_credit
            summary["archive_updates"] += stats.archive_updates
            summary["stalled_updates"] += stats.stalled_updates
            summary["region_count"] += 1
        for summary in operator_summary.values():
            summary["mean_region_credit"] = summary["mean_credit_sum"] / max(1, summary["region_count"])
            summary["archive_update_rate"] = summary["archive_updates"] / max(1, summary["uses"])
            del summary["mean_credit_sum"]
        return {
            "schema": "md_qd_swarm_croc_v1",
            "bins": self.bins,
            "exploration_rate": self.exploration_rate,
            "region_weight": self.region_weight,
            "global_weight": self.global_weight,
            "min_region_uses": self.min_region_uses,
            "staged": self.staged,
            "warmup_evaluations": self.warmup_evaluations,
            "decay_end_evaluations": self.decay_end_evaluations,
            "min_region_gate": self.min_region_gate,
            "stagnation_window": self.stagnation_window,
            "stagnation_update_rate": self.stagnation_update_rate,
            "stagnation_gate": self.stagnation_gate,
            "exploration_boost": self.exploration_boost,
            "region_operator_count": len(self.stats),
            "update_count": len(self.update_log),
            "current_region_gate": self.region_gate(
                evaluation_count=len(self.update_log),
                archive_cell_count=sum(1 for item in self.update_log if item.get("archive_updated")),
            ),
            "operator_summary": sorted(operator_summary.values(), key=lambda item: item["operator_id"]),
            "region_operator_stats": [
                stats.to_dict()
                for stats in sorted(self.stats.values(), key=lambda item: (item.region_key, item.operator_id))
            ],
            "recent_updates": self.update_log[-20:],
            "recent_choices": self.choice_log[-20:],
        }
