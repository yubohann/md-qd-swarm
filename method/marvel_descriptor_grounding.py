"""Descriptor grounding utilities for MARVEL O/P/Q.

This module is deliberately offline and tensor/dict based.  It defines the
descriptor formulas, candidate grounding features, feasibility envelope, and
audit helpers needed before any O/P/Q training or official scale-up.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


SCHEMA = "md_qd_swarm_marvel_descriptor_grounding_v1"
DESCRIPTOR_NAMES = ("compactness", "dispersion", "communication", "aggressiveness")
DESCRIPTOR_BANK_NAMES = (
    "frontier_cluster_entropy",
    "revisit_overlap_ratio",
    "communication_margin",
    "frontier_advance_rate",
    "heading_diversity",
    "travel_efficiency",
    "safety_correction_rate",
    "agent_spread_on_graph",
    "frontier_coverage_balance",
    "bottleneck_crossing_ratio",
)


def _finite_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except Exception:
        return default
    return out if math.isfinite(out) else default


def _clip01(value: Any) -> float:
    return max(0.0, min(1.0, _finite_float(value)))


def _safe_mean(values: Iterable[Any], default: float = 0.0) -> float:
    rows = [_finite_float(value, float("nan")) for value in values]
    rows = [value for value in rows if math.isfinite(value)]
    return float(sum(rows) / len(rows)) if rows else default


def _safe_std(values: Sequence[float]) -> float:
    if len(values) <= 1:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))


def _safe_corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 3:
        return 0.0
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    x_var = sum((value - x_mean) ** 2 for value in xs)
    y_var = sum((value - y_mean) ** 2 for value in ys)
    if x_var <= 1e-12 or y_var <= 1e-12:
        return 0.0
    cov = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    return float(cov / math.sqrt(x_var * y_var))


def _entropy_from_counts(counts: Mapping[Any, int]) -> float:
    total = sum(int(value) for value in counts.values())
    if total <= 0:
        return 0.0
    entropy = 0.0
    for count in counts.values():
        p = int(count) / total
        if p > 0:
            entropy -= p * math.log(p)
    max_entropy = math.log(max(2, len(counts)))
    return _clip01(entropy / max_entropy)


def _extract_episode_payload(record: Mapping[str, Any]) -> Mapping[str, Any]:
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


def realized_descriptor_from_episode(record: Mapping[str, Any]) -> tuple[float, float, float, float]:
    """Return compactness/dispersion/communication/aggressiveness from telemetry.

    The function accepts already summarized records.  Missing values are kept
    conservative and must be exposed by the audit instead of silently passing G0.
    """

    payload = _extract_episode_payload(record)
    pairwise = payload.get("agent_pairwise_distance_mean", payload.get("mean_agent_distance"))
    compactness = 1.0 - _clip01(_finite_float(pairwise, 1.0))
    if "communication_graph_density" in payload:
        compactness = _safe_mean([compactness, _clip01(payload["communication_graph_density"])])

    frontier_entropy = payload.get("frontier_cluster_entropy", payload.get("coverage_cluster_entropy"))
    dispersion = _clip01(frontier_entropy)
    if frontier_entropy is None:
        spread = payload.get("agent_spread_on_graph", payload.get("coverage_area_ratio"))
        dispersion = _clip01(spread)

    if "communication_margin" in payload:
        communication = _clip01(payload["communication_margin"])
    else:
        connected = payload.get("communication_connected_rate", payload.get("connectivity_rate"))
        disconnect = payload.get("disconnect_step_ratio", payload.get("disconnect_rate", 0.0))
        communication = _clip01(_finite_float(connected, 1.0) * (1.0 - _clip01(disconnect)))

    frontier_advance = payload.get("frontier_advance_rate", payload.get("exploration_gain_per_step"))
    travel = payload.get("travel_dist_normalized", payload.get("travel_dist"))
    heading_change = payload.get("heading_change_rate", 0.0)
    aggressiveness = _safe_mean(
        [
            _clip01(frontier_advance),
            _clip01(_finite_float(travel) / 520.0 if travel is not None else 0.0),
            _clip01(heading_change),
        ]
    )
    return (compactness, dispersion, communication, aggressiveness)


def descriptor_bank_from_episode(record: Mapping[str, Any]) -> dict[str, float]:
    payload = _extract_episode_payload(record)
    explored = _clip01(payload.get("explored_rate", payload.get("coverage_rate", 0.0)))
    travel = max(0.0, _finite_float(payload.get("travel_dist", 0.0)))
    overlap = _clip01(payload.get("overlap_ratio_mean", payload.get("overlap_ratio", 0.0)))
    return {
        "frontier_cluster_entropy": _clip01(payload.get("frontier_cluster_entropy", payload.get("coverage_cluster_entropy", 0.0))),
        "revisit_overlap_ratio": overlap,
        "communication_margin": _clip01(payload.get("communication_margin", payload.get("connectivity_rate", 0.0))),
        "frontier_advance_rate": _clip01(payload.get("frontier_advance_rate", payload.get("exploration_gain_per_step", explored))),
        "heading_diversity": _clip01(payload.get("heading_diversity", payload.get("heading_change_rate", 0.0))),
        "travel_efficiency": _clip01(explored / max(1e-6, travel / 520.0)) if travel > 0 else explored,
        "safety_correction_rate": _clip01(payload.get("safety_correction_rate", payload.get("collision_adjacent_rate", 0.0))),
        "agent_spread_on_graph": _clip01(payload.get("agent_spread_on_graph", payload.get("mean_agent_graph_distance", 0.0))),
        "frontier_coverage_balance": _clip01(payload.get("frontier_coverage_balance", payload.get("coverage_balance", 0.0))),
        "bottleneck_crossing_ratio": _clip01(payload.get("bottleneck_crossing_ratio", payload.get("bottleneck_visit_ratio", 0.0))),
    }


def candidate_descriptor_features(candidate: Mapping[str, Any]) -> dict[str, float | int | str | None]:
    """Compute candidate-level grounding features from MARVEL action semantics.

    Expected inputs are compact action-semantics dictionaries produced by the
    replay schema or official observation contract.  Missing fields are allowed
    but will make the audit fail rather than fabricate controllability.
    """

    rel_xy = candidate.get("neighbor_relative_xy_norm")
    if isinstance(rel_xy, Sequence) and len(rel_xy) >= 2:
        dx = _finite_float(rel_xy[0])
        dy = _finite_float(rel_xy[1])
        step_length = math.sqrt(dx * dx + dy * dy)
        centroid_offset = step_length
    else:
        step_length = _finite_float(candidate.get("candidate_step_length", 0.0))
        centroid_offset = _finite_float(candidate.get("relative_agent_centroid_offset", 0.0))

    heading_count = int(_finite_float(candidate.get("heading_bin_count", candidate.get("candidate_heading_count", 0))))
    heading_change = _finite_float(candidate.get("candidate_heading_change", 0.0))
    if heading_change == 0.0 and heading_count > 0:
        heading_change = min(1.0, heading_count / 8.0)

    connectivity = _finite_float(candidate.get("relative_neighbor_connectivity", candidate.get("communication_margin", 0.0)))
    frontier_cluster_id = candidate.get("frontier_cluster_id")
    if frontier_cluster_id is None:
        frontier_cluster_id = candidate.get("neighbor_node_index")

    predicted_compactness_delta = -centroid_offset
    predicted_dispersion_delta = 1.0 if frontier_cluster_id is not None else 0.0
    predicted_communication_margin_delta = connectivity - step_length
    predicted_aggressiveness_delta = step_length + 0.25 * heading_change
    return {
        "predicted_compactness_delta": float(predicted_compactness_delta),
        "predicted_dispersion_delta": float(predicted_dispersion_delta),
        "predicted_communication_margin_delta": float(predicted_communication_margin_delta),
        "predicted_aggressiveness_delta": float(predicted_aggressiveness_delta),
        "frontier_cluster_id": frontier_cluster_id,
        "relative_agent_centroid_offset": float(centroid_offset),
        "relative_neighbor_connectivity": float(connectivity),
        "candidate_step_length": float(step_length),
        "candidate_heading_change": float(heading_change),
    }


@dataclass(frozen=True)
class DescriptorEnvelope:
    axes: tuple[str, ...]
    minimum: tuple[float, ...]
    maximum: tuple[float, ...]
    median: tuple[float, ...]
    count: int

    def contains(self, values: Sequence[float], margin: float = 0.05) -> bool:
        if len(values) != len(self.axes):
            return False
        for value, lo, hi in zip(values, self.minimum, self.maximum):
            if float(value) < lo - margin or float(value) > hi + margin:
                return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_feasible_envelope(descriptors: Sequence[Sequence[float]], axes: Sequence[str] = DESCRIPTOR_NAMES) -> DescriptorEnvelope:
    if not descriptors:
        return DescriptorEnvelope(tuple(axes), tuple(0.0 for _ in axes), tuple(0.0 for _ in axes), tuple(0.0 for _ in axes), 0)
    cols = list(zip(*[[float(v) for v in row] for row in descriptors]))
    mins = tuple(min(col) for col in cols)
    maxs = tuple(max(col) for col in cols)
    medians = []
    for col in cols:
        ordered = sorted(col)
        medians.append(float(ordered[len(ordered) // 2]))
    return DescriptorEnvelope(tuple(axes), mins, maxs, tuple(medians), len(descriptors))


@dataclass
class DescriptorDimensionAudit:
    name: str
    measurable: bool
    non_degenerate: bool
    weakly_controllable: bool
    dominated_by_safety_failure: bool
    std: float
    candidate_correlation: float
    accepted: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def audit_descriptor_grounding(
    records: Sequence[Mapping[str, Any]],
    *,
    min_std: float = 1e-3,
    min_abs_correlation: float = 0.02,
) -> dict[str, Any]:
    """Build a mechanical G0 descriptor grounding report from existing records."""

    descriptors = [realized_descriptor_from_episode(record) for record in records]
    envelope = build_feasible_envelope(descriptors)
    dimension_rows: list[DescriptorDimensionAudit] = []
    safety_rates = [
        _clip01(_extract_episode_payload(record).get("safety_correction_rate", _extract_episode_payload(record).get("collision_adjacent_rate", 0.0)))
        for record in records
    ]

    per_record_candidate_means: list[dict[str, float]] = []
    for record in records:
        candidates = record.get("candidate_descriptor_features", record.get("candidate_waypoint_heading_features", []))
        rows: list[dict[str, float | int | str | None]] = []
        if isinstance(candidates, Mapping):
            rows.append(candidate_descriptor_features(candidates))
        elif isinstance(candidates, Sequence):
            for candidate in candidates:
                if isinstance(candidate, Mapping):
                    rows.append(candidate_descriptor_features(candidate))
        means: dict[str, float] = {}
        for predicted_name in (
            "predicted_compactness_delta",
            "predicted_dispersion_delta",
            "predicted_communication_margin_delta",
            "predicted_aggressiveness_delta",
        ):
            means[predicted_name] = _safe_mean(
                [_finite_float(row.get(predicted_name, 0.0)) for row in rows],
                default=0.0,
            )
        per_record_candidate_means.append(means)

    predicted_names = (
        "predicted_compactness_delta",
        "predicted_dispersion_delta",
        "predicted_communication_margin_delta",
        "predicted_aggressiveness_delta",
    )
    for idx, name in enumerate(DESCRIPTOR_NAMES):
        values = [row[idx] for row in descriptors]
        std = _safe_std(values)
        measurable = len(values) >= 3
        non_degenerate = std >= min_std
        predicted = [_finite_float(row.get(predicted_names[idx], 0.0)) for row in per_record_candidate_means]
        corr = _safe_corr(predicted, values) if predicted else 0.0
        weakly_controllable = abs(corr) >= min_abs_correlation
        safety_corr = abs(_safe_corr(safety_rates, values)) if safety_rates else 0.0
        dominated = safety_corr > 0.85 and _safe_std(safety_rates) >= min_std
        accepted = measurable and non_degenerate and weakly_controllable and not dominated
        reason = "accepted" if accepted else "failed:"
        if not measurable:
            reason += " not_measurable"
        if not non_degenerate:
            reason += " degenerate"
        if not weakly_controllable:
            reason += " weak_candidate_correlation"
        if dominated:
            reason += " safety_dominated"
        dimension_rows.append(
            DescriptorDimensionAudit(
                name=name,
                measurable=measurable,
                non_degenerate=non_degenerate,
                weakly_controllable=weakly_controllable,
                dominated_by_safety_failure=dominated,
                std=float(std),
                candidate_correlation=float(corr),
                accepted=accepted,
                reason=reason,
            )
        )

    accepted_count = sum(1 for row in dimension_rows if row.accepted)
    return {
        "schema": SCHEMA,
        "record_count": len(records),
        "descriptor_axes": list(DESCRIPTOR_NAMES),
        "accepted_count": accepted_count,
        "g0_pass": accepted_count >= 3 and envelope.count > 0,
        "neutral_desc": list(envelope.median),
        "feasible_envelope": envelope.to_dict(),
        "dimensions": [row.to_dict() for row in dimension_rows],
        "descriptor_bank": list(DESCRIPTOR_BANK_NAMES),
        "failure_action": None
        if accepted_count >= 3
        else "write MARVEL_DESCRIPTOR_REDESIGN_AUDIT.md; rank descriptor bank; select at most 4 replacements; rerun only G0",
    }


def load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        payload = json.loads(line)
        if isinstance(payload, dict):
            rows.append(payload)
    return rows


def write_grounding_report(output_dir: Path, report: Mapping[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "descriptor_distribution_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    envelope = report.get("feasible_envelope", {})
    (output_dir / "descriptor_feasible_envelope.json").write_text(
        json.dumps(envelope, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    lines = ["dimension,candidate_correlation,accepted,reason"]
    for row in report.get("dimensions", []):
        lines.append(
            f"{row.get('name')},{row.get('candidate_correlation')},{row.get('accepted')},{str(row.get('reason')).replace(',', ';')}"
        )
    (output_dir / "candidate_descriptor_correlation.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    md = [
        "# MARVEL Descriptor Grounding Audit",
        "",
        f"schema: `{report.get('schema')}`",
        f"records: `{report.get('record_count')}`",
        f"accepted dimensions: `{report.get('accepted_count')}`",
        f"G0 pass: `{report.get('g0_pass')}`",
        "",
        "## Dimensions",
        "",
    ]
    for row in report.get("dimensions", []):
        md.append(f"- `{row.get('name')}`: accepted=`{row.get('accepted')}`, corr=`{row.get('candidate_correlation')}`, reason=`{row.get('reason')}`")
    md.extend(["", "## Failure Action", "", str(report.get("failure_action") or "none")])
    (output_dir / "descriptor_grounding_audit.md").write_text("\n".join(md) + "\n", encoding="utf-8")
