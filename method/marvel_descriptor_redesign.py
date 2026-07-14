"""Candidate redesigned MARVEL descriptors after OPQ-lite G0 recheck failure.

These descriptors are frozen as a *candidate* set for the next G0-redesign
audit.  They are not paper descriptors until measurability, non-degeneracy,
candidate-feature correlation, and official no-degrade diagnostics pass.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Mapping, Sequence


REDESIGNED_DESCRIPTOR_NAMES = (
    "revisit_overlap_ratio",
    "agent_spread_on_graph",
    "travel_intensity",
    "communication_density",
)
LEGACY_DESCRIPTOR_NAMES = ("compactness", "dispersion", "communication", "aggressiveness")


def _finite_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except Exception:
        return default
    return out if math.isfinite(out) else default


def _clip01(value: Any) -> float:
    return max(0.0, min(1.0, _finite_float(value)))


def _safe_std(values: Sequence[float]) -> float:
    if len(values) <= 1:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))


def _safe_mean(values: Iterable[Any], default: float = 0.0) -> float:
    rows = [_finite_float(value, float("nan")) for value in values]
    rows = [value for value in rows if math.isfinite(value)]
    return float(sum(rows) / len(rows)) if rows else default


def _safe_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 3:
        return 0.0
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    x_var = sum((value - x_mean) ** 2 for value in xs)
    y_var = sum((value - y_mean) ** 2 for value in ys)
    if x_var <= 1.0e-12 or y_var <= 1.0e-12:
        return 0.0
    cov = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    return float(cov / math.sqrt(x_var * y_var))


def _extract_episode_payload(record: Mapping[str, Any]) -> Mapping[str, Any]:
    payload = record.get("descriptor_metric_payload")
    if isinstance(payload, Mapping):
        return payload
    payload = record.get("episode")
    if isinstance(payload, Mapping):
        return payload
    payload = record.get("official_metrics_episode")
    if isinstance(payload, Mapping):
        return payload
    payload = record.get("metrics")
    if isinstance(payload, Mapping):
        return payload
    return record


def redesigned_descriptor_from_episode(record: Mapping[str, Any]) -> tuple[float, float, float, float]:
    payload = _extract_episode_payload(record)
    overlap = _clip01(payload.get("mean_overlap_ratio", payload.get("overlap_ratio_mean", payload.get("final_overlap_ratio", 0.0))))
    spread = _clip01(payload.get("agent_spread_on_graph", payload.get("agent_pairwise_distance_mean", 0.0)))
    if "travel_dist_normalized" in payload:
        travel = _clip01(payload.get("travel_dist_normalized"))
    else:
        travel = _clip01(_finite_float(payload.get("travel_dist", 0.0)) / 520.0)
    communication_density = _clip01(payload.get("communication_graph_density", 0.0))
    return (overlap, spread, travel, communication_density)


def candidate_redesign_features(candidate: Mapping[str, Any]) -> dict[str, float]:
    """Candidate-level proxies for the redesigned descriptor set.

    This is intentionally conservative. It exposes which parts are only proxy
    controllability hypotheses and must be checked by G0-redesign.
    """

    step = _finite_float(candidate.get("candidate_step_length", 0.0))
    centroid_offset = _finite_float(candidate.get("relative_agent_centroid_offset", step))
    connectivity = _finite_float(candidate.get("relative_neighbor_connectivity", 0.0))
    dispersion = _finite_float(candidate.get("predicted_dispersion_delta", 0.0))
    return {
        "predicted_revisit_overlap_delta": -dispersion,
        "predicted_agent_spread_delta": centroid_offset,
        "predicted_travel_intensity_delta": step,
        "predicted_communication_density_delta": connectivity - step,
    }


def _candidate_like_from_wrapper_stats(stats: Mapping[str, Any], prefix: str) -> dict[str, float]:
    return {
        "predicted_dispersion_delta": _finite_float(stats.get(f"{prefix}predicted_dispersion_delta", 0.0)),
        "relative_agent_centroid_offset": _finite_float(stats.get(f"{prefix}relative_agent_centroid_offset", 0.0)),
        "candidate_step_length": _finite_float(stats.get(f"{prefix}candidate_step_length", 0.0)),
        "relative_neighbor_connectivity": _finite_float(stats.get(f"{prefix}relative_neighbor_connectivity", 0.0)),
    }


def candidate_redesign_delta_from_wrapper_stats(stats: Mapping[str, Any]) -> tuple[float, float, float, float]:
    """Return selected-minus-official redesigned candidate feature deltas.

    ``run_marvel_opq_lite_no_degrade_smoke.py`` writes aggregate selected and
    official candidate feature means.  This helper maps those old candidate
    fields into the redesigned descriptor axes, preserving the fact that these
    are only single-step proxy hypotheses.
    """

    if any(str(key).startswith("selected_feature_") for key in stats) and any(str(key).startswith("official_feature_") for key in stats):
        selected = candidate_redesign_features(_candidate_like_from_wrapper_stats(stats, "selected_feature_"))
        official = candidate_redesign_features(_candidate_like_from_wrapper_stats(stats, "official_feature_"))
        return tuple(
            float(selected[name] - official[name])
            for name in (
                "predicted_revisit_overlap_delta",
                "predicted_agent_spread_delta",
                "predicted_travel_intensity_delta",
                "predicted_communication_density_delta",
            )
        )

    selected_minus = candidate_redesign_features(_candidate_like_from_wrapper_stats(stats, "selected_minus_official_"))
    return (
        float(selected_minus["predicted_revisit_overlap_delta"]),
        float(selected_minus["predicted_agent_spread_delta"]),
        float(selected_minus["predicted_travel_intensity_delta"]),
        float(selected_minus["predicted_communication_density_delta"]),
    )


def descriptor_axes_from_grounding_report(report: Mapping[str, Any]) -> list[str]:
    axes = report.get("descriptor_axes")
    if isinstance(axes, Sequence) and not isinstance(axes, (str, bytes)):
        rows = [str(item) for item in axes]
        if rows:
            return rows[:4]
    envelope = report.get("feasible_envelope")
    if isinstance(envelope, Mapping):
        axes = envelope.get("axes")
        if isinstance(axes, Sequence) and not isinstance(axes, (str, bytes)):
            rows = [str(item) for item in axes]
            if rows:
                return rows[:4]
    return list(LEGACY_DESCRIPTOR_NAMES)


def accepted_axes_from_grounding_report(report: Mapping[str, Any]) -> list[str]:
    axes = report.get("accepted_descriptor_dimensions") or report.get("accepted_descriptor_axes")
    if isinstance(axes, Sequence) and not isinstance(axes, (str, bytes)):
        rows = [str(item) for item in axes]
        if rows:
            return rows
    rows: list[str] = []
    for row in report.get("dimensions", []):
        if isinstance(row, Mapping) and bool(row.get("accepted", False)):
            rows.append(str(row.get("name")))
    return rows


def _axis_correlation_signs(report: Mapping[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for row in report.get("dimensions", []):
        if not isinstance(row, Mapping):
            continue
        corr = _finite_float(row.get("candidate_correlation", 0.0))
        out[str(row.get("name"))] = 1.0 if corr >= 0.0 else -1.0
    return out


def _add_axis_feature_weight(weights: list[float], axis: str, value: float) -> None:
    def add(index: int, amount: float) -> None:
        if 0 <= index < len(weights):
            weights[index] += float(amount)

    if axis == "compactness":
        add(0, value)
    elif axis == "dispersion":
        add(1, value)
    elif axis == "communication":
        add(2, value)
    elif axis == "aggressiveness":
        add(3, value)
    elif axis == "revisit_overlap_ratio":
        add(1, -value)
    elif axis == "agent_spread_on_graph":
        add(5, value)
    elif axis == "travel_intensity":
        add(7, value)
    elif axis == "communication_density":
        add(6, value)
        add(7, -value)


def candidate_feature_weights_from_grounding_report(
    report: Mapping[str, Any],
    target_delta: Sequence[float],
    *,
    feature_dim: int = 9,
) -> list[float]:
    axes = descriptor_axes_from_grounding_report(report)
    accepted = set(accepted_axes_from_grounding_report(report))
    signs = _axis_correlation_signs(report)
    weights = [0.0 for _ in range(int(feature_dim))]
    for index, axis in enumerate(axes[: len(target_delta)]):
        if accepted and axis not in accepted:
            continue
        delta = _finite_float(target_delta[index], 0.0)
        if abs(delta) <= 1.0e-12:
            continue
        _add_axis_feature_weight(weights, axis, delta * signs.get(axis, 1.0))
    return weights


@dataclass(frozen=True)
class RedesignDimensionAudit:
    name: str
    mean: float
    std: float
    minimum: float
    maximum: float
    non_degenerate: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def audit_redesigned_descriptor_records(records: Sequence[Mapping[str, Any]], *, min_std: float = 1.0e-3) -> dict[str, Any]:
    descriptors = [redesigned_descriptor_from_episode(record) for record in records]
    dimensions = []
    for index, name in enumerate(REDESIGNED_DESCRIPTOR_NAMES):
        values = [float(row[index]) for row in descriptors]
        if values:
            mean = sum(values) / len(values)
            std = _safe_std(values)
            minimum = min(values)
            maximum = max(values)
        else:
            mean = std = minimum = maximum = 0.0
        dimensions.append(
            RedesignDimensionAudit(
                name=name,
                mean=float(mean),
                std=float(std),
                minimum=float(minimum),
                maximum=float(maximum),
                non_degenerate=bool(std >= float(min_std) and maximum > minimum),
            ).to_dict()
        )
    return {
        "schema": "md_qd_swarm_marvel_descriptor_redesign_audit_v1",
        "descriptor_axes": list(REDESIGNED_DESCRIPTOR_NAMES),
        "record_count": len(records),
        "dimensions": dimensions,
        "nondegenerate_count": sum(1 for row in dimensions if row["non_degenerate"]),
        "candidate_controllability_checked": False,
        "g0_redesign_pass": False,
        "boundary": "Smoke-level measurability/nondegeneracy only; candidate controllability is not yet proven.",
        }


@dataclass(frozen=True)
class RedesignControllabilityAudit:
    name: str
    measurable: bool
    non_degenerate: bool
    candidate_feature_non_degenerate: bool
    candidate_correlation: float
    directional_hit_rate: float
    directional_observed: int
    mean_predicted_delta: float
    mean_realized_delta: float
    accepted: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def audit_redesigned_candidate_controllability(
    pairs: Sequence[Mapping[str, Any]],
    *,
    min_std: float = 1.0e-3,
    min_predicted_std: float = 1.0e-4,
    min_positive_correlation: float = 0.05,
    min_directional_hit_rate: float = 0.50,
) -> dict[str, Any]:
    """Audit whether selected candidate feature deltas predict descriptor deltas.

    Expected pair schema:

    ``predicted_delta``:
      selected-minus-official candidate proxy vector in redesigned descriptor
      order.

    ``realized_delta``:
      realized redesigned descriptor vector minus the paired official rollout.
    """

    dimension_rows: list[RedesignControllabilityAudit] = []
    for index, name in enumerate(REDESIGNED_DESCRIPTOR_NAMES):
        predicted = [_finite_float((row.get("predicted_delta") or [])[index]) for row in pairs if len(row.get("predicted_delta") or []) > index]
        realized = [_finite_float((row.get("realized_delta") or [])[index]) for row in pairs if len(row.get("realized_delta") or []) > index]
        count = min(len(predicted), len(realized))
        predicted = predicted[:count]
        realized = realized[:count]
        measurable = count >= 3
        non_degenerate = _safe_std(realized) >= float(min_std)
        feature_non_degenerate = _safe_std(predicted) >= float(min_predicted_std)
        corr = _safe_corr(predicted, realized) if measurable else 0.0
        observed = 0
        hits = 0
        for pred_value, realized_value in zip(predicted, realized):
            if abs(pred_value) <= 1.0e-9 or abs(realized_value) <= 1.0e-9:
                continue
            observed += 1
            hits += int(pred_value * realized_value > 0.0)
        hit_rate = float(hits / max(1, observed))
        accepted = bool(
            measurable
            and non_degenerate
            and feature_non_degenerate
            and corr >= float(min_positive_correlation)
            and hit_rate >= float(min_directional_hit_rate)
            and observed > 0
        )
        reason = "accepted" if accepted else "failed:"
        if not measurable:
            reason += " not_measurable"
        if not non_degenerate:
            reason += " realized_degenerate"
        if not feature_non_degenerate:
            reason += " candidate_feature_degenerate"
        if corr < float(min_positive_correlation):
            reason += " weak_or_wrong_candidate_correlation"
        if hit_rate < float(min_directional_hit_rate) or observed <= 0:
            reason += " weak_directional_hit_rate"
        dimension_rows.append(
            RedesignControllabilityAudit(
                name=name,
                measurable=measurable,
                non_degenerate=non_degenerate,
                candidate_feature_non_degenerate=feature_non_degenerate,
                candidate_correlation=float(corr),
                directional_hit_rate=hit_rate,
                directional_observed=int(observed),
                mean_predicted_delta=_safe_mean(predicted),
                mean_realized_delta=_safe_mean(realized),
                accepted=accepted,
                reason=reason,
            )
        )

    accepted_count = sum(1 for row in dimension_rows if row.accepted)
    return {
        "schema": "md_qd_swarm_marvel_descriptor_redesign_controllability_v1",
        "descriptor_axes": list(REDESIGNED_DESCRIPTOR_NAMES),
        "pair_count": len(pairs),
        "accepted_count": accepted_count,
        "candidate_controllability_checked": True,
        "g0_redesign_pass": accepted_count >= 3,
        "dimensions": [row.to_dict() for row in dimension_rows],
        "boundary": "Tiny official-smoke candidate-feature controllability audit; not a weak gate, not a training result, and not paper-table evidence.",
    }
