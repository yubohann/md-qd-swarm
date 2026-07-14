"""Descriptor-calibrated low/high-fidelity alignment model.

The local SAR adapter and the official SAREnv evaluator are different fidelity
functions. This module estimates the descriptor-conditioned gap between them
from previous official-bridge runs and uses that estimate only for promotion
or high-fidelity budget allocation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Iterable

from .io import read_json
from .official_alignment import sarenv_official_prior_score


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _descriptor_values(record: dict[str, Any]) -> tuple[float, ...]:
    descriptor = record.get("descriptor") or record.get("source_descriptor") or {}
    values = descriptor.get("values") if isinstance(descriptor, dict) else None
    if values:
        return tuple(_clamp01(float(item)) for item in values)
    metrics = record.get("metrics") or record.get("source_metrics") or {}
    return (
        _clamp01(metrics.get("formation_compactness", 0.5)),
        _clamp01(metrics.get("search_dispersion", 0.5)),
        _clamp01(metrics.get("communication_load", 0.5)),
        _clamp01(metrics.get("path_aggressiveness", 0.5)),
    )


def _distance(
    a: tuple[float, ...],
    b: tuple[float, ...],
    *,
    weights: tuple[float, ...] | None = None,
) -> float:
    if not a or not b:
        return 1.0
    count = min(len(a), len(b))
    if not weights:
        return math.sqrt(sum((a[idx] - b[idx]) ** 2 for idx in range(count)) / count)
    total_weight = sum(max(1e-9, float(weights[idx])) for idx in range(min(count, len(weights))))
    if total_weight <= 1e-12:
        return math.sqrt(sum((a[idx] - b[idx]) ** 2 for idx in range(count)) / count)
    return math.sqrt(
        sum(max(1e-9, float(weights[idx])) * (a[idx] - b[idx]) ** 2 for idx in range(min(count, len(weights))))
        / total_weight
    )


def _corr(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 3 or len(xs) != len(ys):
        return 0.0
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    x_var = sum((x - x_mean) ** 2 for x in xs)
    y_var = sum((y - y_mean) ** 2 for y in ys)
    if x_var <= 1e-12 or y_var <= 1e-12:
        return 0.0
    cov = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    return cov / math.sqrt(x_var * y_var)


@dataclass(frozen=True)
class FidelityCalibrationObservation:
    descriptor: tuple[float, ...]
    source_quality: float
    official_prior: float
    official_likelihood: float
    selection: str
    seed: int | None
    candidate_id: str


@dataclass(frozen=True)
class CalibratedScore:
    score: float
    expected_official: float
    corrected_local: float
    normalized_prior: float
    mean_gap: float
    uncertainty: float
    ranking_regret: float
    neighbor_count: int
    calibration_count: int
    descriptor_weights: tuple[float, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "expected_official": self.expected_official,
            "corrected_local": self.corrected_local,
            "normalized_prior": self.normalized_prior,
            "mean_gap": self.mean_gap,
            "uncertainty": self.uncertainty,
            "ranking_regret": self.ranking_regret,
            "neighbor_count": self.neighbor_count,
            "calibration_count": self.calibration_count,
            "descriptor_weights": list(self.descriptor_weights),
        }


class DescriptorCalibratedFidelityModel:
    """Small non-parametric fidelity-gap model.

    The model intentionally stays simple and auditable: it finds nearby
    descriptor observations from official-bridge runs, estimates the normalized
    official likelihood and the local-to-official gap, and penalizes candidates
    whose local quality is high in a descriptor region where official outcomes
    are historically weak or uncertain.
    """

    def __init__(
        self,
        observations: Iterable[FidelityCalibrationObservation],
        *,
        official_scale: float | None = None,
        prior_scale: float | None = None,
        bandwidth: float = 0.32,
        neighbors: int = 24,
        descriptor_relevance_weighting: bool = False,
    ) -> None:
        self.observations = list(observations)
        self.bandwidth = max(1e-6, float(bandwidth))
        self.neighbors = max(1, int(neighbors))
        self.official_scale = official_scale or max(
            [obs.official_likelihood for obs in self.observations] + [0.012]
        )
        self.prior_scale = prior_scale or max([obs.official_prior for obs in self.observations] + [1.8])
        self.descriptor_relevance_weighting = bool(descriptor_relevance_weighting)
        self.descriptor_weights = (
            self._estimate_descriptor_weights() if self.descriptor_relevance_weighting else self._unit_descriptor_weights()
        )

    @classmethod
    def from_bridge_files(
        cls,
        paths: Iterable[Path],
        *,
        exclude_seed: int | None = None,
        bandwidth: float = 0.32,
        neighbors: int = 24,
        descriptor_relevance_weighting: bool = False,
    ) -> "DescriptorCalibratedFidelityModel":
        observations: list[FidelityCalibrationObservation] = []
        for path in paths:
            if not path.exists():
                continue
            payload = read_json(path)
            if not payload.get("ok", False):
                continue
            config = payload.get("config") or {}
            seed = int(config["seed"]) if "seed" in config else None
            if exclude_seed is not None and seed == int(exclude_seed):
                continue
            selection = str(config.get("selection", "unknown"))
            for item in payload.get("candidate_summaries") or []:
                values = dict(item.get("values") or {})
                if not values:
                    values = dict((item.get("source_values") or {}))
                prior = float(item.get("official_prior_score", 0.0))
                if prior <= 0.0 and values:
                    prior = sarenv_official_prior_score(values)
                observations.append(
                    FidelityCalibrationObservation(
                        descriptor=_descriptor_values(item),
                        source_quality=float(item.get("source_quality", 0.0)),
                        official_prior=prior,
                        official_likelihood=float(item.get("mean_best_likelihood", 0.0)),
                        selection=selection,
                        seed=seed,
                        candidate_id=str(item.get("candidate_id", "")),
                    )
                )
        return cls(
            observations,
            bandwidth=bandwidth,
            neighbors=neighbors,
            descriptor_relevance_weighting=descriptor_relevance_weighting,
        )

    def _unit_descriptor_weights(self) -> tuple[float, ...]:
        width = max([len(obs.descriptor) for obs in self.observations] + [4])
        return tuple(1.0 for _ in range(width))

    def _estimate_descriptor_weights(self) -> tuple[float, ...]:
        """Estimate which descriptor dimensions explain official-fidelity gaps.

        This is intentionally audit-friendly: each dimension receives credit if
        it correlates with either official likelihood or the local-to-official
        gap. The normalized weights are used only in the neighborhood kernel,
        not as an extra reward term, so the model shrinks noisy descriptors
        without directly hard-coding a preferred behavior style.
        """

        if len(self.observations) < 8:
            return self._unit_descriptor_weights()
        width = max(len(obs.descriptor) for obs in self.observations)
        official = [_clamp01(obs.official_likelihood / max(1e-9, self.official_scale)) for obs in self.observations]
        source = [_clamp01(obs.source_quality) for obs in self.observations]
        gap = [official[idx] - source[idx] for idx in range(len(self.observations))]
        raw: list[float] = []
        for dim in range(width):
            xs = [
                obs.descriptor[dim] if dim < len(obs.descriptor) else 0.5
                for obs in self.observations
            ]
            spread = max(xs) - min(xs)
            relevance = 0.55 * abs(_corr(xs, official)) + 0.45 * abs(_corr(xs, gap))
            raw.append(0.20 + 0.80 * relevance * max(0.15, spread))
        mean_raw = sum(raw) / max(1, len(raw))
        normalized = [max(0.35, min(2.50, item / max(1e-9, mean_raw))) for item in raw]
        mean_normalized = sum(normalized) / max(1, len(normalized))
        return tuple(item / max(1e-9, mean_normalized) for item in normalized)

    def score_record(
        self,
        record: dict[str, Any],
        *,
        descriptor_novelty: float = 0.5,
        cost: float | None = None,
    ) -> CalibratedScore:
        descriptor = _descriptor_values(record)
        quality = _clamp01(float(record.get("quality", 0.0)))
        values = dict(record.get("values") or {})
        official_prior = sarenv_official_prior_score(values)
        normalized_prior = _clamp01(official_prior / max(1e-9, self.prior_scale))
        normalized_cost = _clamp01(
            float(cost if cost is not None else (record.get("metrics") or {}).get("evaluation_cost", 1.0))
        )

        if not self.observations:
            fallback = 0.46 * normalized_prior + 0.34 * quality + 0.10 * _clamp01(descriptor_novelty) - 0.04 * normalized_cost
            return CalibratedScore(
                score=_clamp01(fallback),
                expected_official=normalized_prior,
                corrected_local=quality,
                normalized_prior=normalized_prior,
                mean_gap=0.0,
                uncertainty=1.0,
                ranking_regret=max(0.0, quality - normalized_prior),
                neighbor_count=0,
                calibration_count=0,
                descriptor_weights=self.descriptor_weights,
            )

        ranked = sorted(
            ((obs, _distance(descriptor, obs.descriptor, weights=self.descriptor_weights)) for obs in self.observations),
            key=lambda item: item[1],
        )[: self.neighbors]
        weights = [math.exp(-((dist / self.bandwidth) ** 2)) for _, dist in ranked]
        if sum(weights) <= 1e-12:
            weights = [1.0 for _ in ranked]
        total_weight = sum(weights)
        norm_official = [_clamp01(obs.official_likelihood / max(1e-9, self.official_scale)) for obs, _ in ranked]
        gaps = [official - _clamp01(obs.source_quality) for official, (obs, _) in zip(norm_official, ranked)]
        expected_official = sum(weight * value for weight, value in zip(weights, norm_official)) / total_weight
        mean_gap = sum(weight * gap for weight, gap in zip(weights, gaps)) / total_weight
        variance = sum(weight * (value - expected_official) ** 2 for weight, value in zip(weights, norm_official)) / total_weight
        effective_n = (total_weight * total_weight) / max(1e-9, sum(weight * weight for weight in weights))
        uncertainty = _clamp01(math.sqrt(max(0.0, variance)) + 1.0 / math.sqrt(max(1.0, effective_n)))
        corrected_local = _clamp01(quality + mean_gap)
        ranking_regret = _clamp01(max(0.0, quality - expected_official))
        score = (
            0.34 * expected_official
            + 0.30 * normalized_prior
            + 0.18 * corrected_local
            + 0.08 * quality
            + 0.06 * _clamp01(descriptor_novelty)
            - 0.10 * uncertainty
            - 0.08 * ranking_regret
            - 0.04 * normalized_cost
        )
        return CalibratedScore(
            score=_clamp01(score),
            expected_official=_clamp01(expected_official),
            corrected_local=corrected_local,
            normalized_prior=normalized_prior,
            mean_gap=mean_gap,
            uncertainty=uncertainty,
            ranking_regret=ranking_regret,
            neighbor_count=len(ranked),
            calibration_count=len(self.observations),
            descriptor_weights=self.descriptor_weights,
        )


def default_sarenv_calibration_paths(root: Path) -> list[Path]:
    patterns = [
        "results/public_benchmarks/sarenv_official_candidates_patch15_expanded_*_s*/sarenv_official_candidate_bridge.json",
        "results/public_benchmarks/sarenv_official_candidates_patch16_expanded_robust_evidence_s*/sarenv_official_candidate_bridge.json",
    ]
    return sorted({path for pattern in patterns for path in root.glob(pattern)})


def load_default_sarenv_calibration(
    root: Path,
    *,
    exclude_seed: int | None = None,
    patterns: Iterable[str] | None = None,
    descriptor_relevance_weighting: bool = False,
) -> DescriptorCalibratedFidelityModel:
    if patterns:
        paths = sorted({path for pattern in patterns for path in root.glob(pattern)})
    else:
        paths = default_sarenv_calibration_paths(root)
    return DescriptorCalibratedFidelityModel.from_bridge_files(
        paths,
        exclude_seed=exclude_seed,
        descriptor_relevance_weighting=descriptor_relevance_weighting,
    )
