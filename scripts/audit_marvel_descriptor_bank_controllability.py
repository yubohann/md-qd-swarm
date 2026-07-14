"""Offline MARVEL descriptor-bank candidate controllability audit.

This is the companion to ``audit_marvel_descriptor_bank_independence.py``.
It consumes existing tiny smoke JSON artifacts and asks whether any independent
3-axis descriptor-bank subset is also supported by candidate-feature
controllability.  It does not collect rollouts, train models, or unlock a weak
gate by itself.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence


CANDIDATE_FEATURE_ORDER = (
    "predicted_compactness_delta",
    "predicted_dispersion_delta",
    "predicted_communication_margin_delta",
    "predicted_aggressiveness_delta",
    "frontier_cluster_id",
    "relative_agent_centroid_offset",
    "relative_neighbor_connectivity",
    "candidate_step_length",
    "candidate_heading_change",
)


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke-json",
        nargs="+",
        default=[
            "paper_notes/marvel_opq_20260626_lite_no_degrade_smoke_m3_redesign/marvel_opq_lite_no_degrade_smoke.json",
            "paper_notes/marvel_opq_20260627_axis_intervention_smoke_m3_blend1_combined/marvel_redesigned_axis_intervention_smoke.json",
            "paper_notes/marvel_opq_20260627_o_lite_bounded_scorer_causality_m3_r2/marvel_o_lite_bounded_scorer_causality_smoke.json",
        ],
    )
    parser.add_argument(
        "--independence-json",
        default="paper_notes/marvel_opq_20260627_descriptor_bank_independence_audit/marvel_descriptor_bank_independence_audit.json",
    )
    parser.add_argument("--output-dir", default="paper_notes/marvel_opq_20260627_descriptor_bank_controllability_audit")
    parser.add_argument("--min-realized-std", type=float, default=1.0e-3)
    parser.add_argument("--min-candidate-std", type=float, default=1.0e-4)
    parser.add_argument("--min-abs-correlation", type=float, default=0.30)
    parser.add_argument("--min-hit-rate", type=float, default=0.50)
    parser.add_argument("--min-observed", type=int, default=6)
    parser.add_argument("--relative-rank-threshold", type=float, default=0.05)
    return parser


def _resolve(path: str | Path) -> Path:
    out = Path(path)
    return out if out.is_absolute() else project_root() / out


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "tolist"):
        return _jsonable(value.tolist())
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    try:
        return float(value)
    except Exception:
        return str(value)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except Exception:
        return default
    return number if math.isfinite(number) else default


def _clip01(value: Any) -> float:
    return max(0.0, min(1.0, _safe_float(value)))


def _std(values: Sequence[float]) -> float:
    if len(values) <= 1:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))


def _corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 3:
        return 0.0
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    x_var = sum((value - x_mean) ** 2 for value in xs)
    y_var = sum((value - y_mean) ** 2 for value in ys)
    if x_var <= 1.0e-12 or y_var <= 1.0e-12:
        return 0.0
    return float(sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / math.sqrt(x_var * y_var))


def _hit_rate(xs: Sequence[float], ys: Sequence[float], *, sign: float) -> tuple[float, int]:
    observed = 0
    hits = 0
    for x_value, y_value in zip(xs, ys):
        signed_x = float(sign) * float(x_value)
        if abs(signed_x) <= 1.0e-9 or abs(float(y_value)) <= 1.0e-9:
            continue
        observed += 1
        hits += int(signed_x * float(y_value) > 0.0)
    return float(hits / max(1, observed)), int(observed)


def _payload(row: Mapping[str, Any]) -> Mapping[str, Any]:
    for key in ("descriptor_metric_payload", "episode", "official_metrics_episode", "metrics", "compact_metrics"):
        payload = row.get(key)
        if isinstance(payload, Mapping):
            return payload
    return row


def _axis_values(row: Mapping[str, Any]) -> dict[str, float]:
    payload = _payload(row)
    compact = row.get("compact_metrics")
    if not isinstance(compact, Mapping):
        compact = {}
    explored = _clip01(payload.get("explored_rate", compact.get("explored_rate", 0.0)))
    travel = max(0.0, _safe_float(payload.get("travel_dist", compact.get("travel_dist", 0.0))))
    travel_norm = _clip01(payload.get("travel_dist_normalized", travel / 520.0))
    mean_overlap = _clip01(
        payload.get(
            "mean_overlap_ratio",
            payload.get("overlap_ratio_mean", compact.get("mean_overlap_ratio", compact.get("overlap_ratio_mean", 0.0))),
        )
    )
    final_overlap = _clip01(payload.get("final_overlap_ratio", compact.get("final_overlap_ratio", mean_overlap)))
    spread = _clip01(payload.get("agent_spread_on_graph", payload.get("agent_pairwise_distance_mean", 0.0)))
    comm_density = _clip01(payload.get("communication_graph_density", compact.get("communication_graph_density", 0.0)))
    components = _clip01(_safe_float(payload.get("communication_components", 0.0)) / 6.0)
    return {
        "agent_spread_on_graph": spread,
        "communication_components_norm": components,
        "communication_connected_rate": _clip01(payload.get("communication_connected_rate", 0.0)),
        "communication_density": comm_density,
        "communication_margin": _clip01(payload.get("communication_margin", 0.0)),
        "exploration_gain_per_step": _clip01(payload.get("exploration_gain_per_step", explored)),
        "explored_rate_quality": explored,
        "final_overlap_ratio": final_overlap,
        "frontier_advance_rate": _clip01(payload.get("frontier_advance_rate", 0.0)),
        "frontier_cluster_entropy": _clip01(payload.get("frontier_cluster_entropy", payload.get("coverage_cluster_entropy", 0.0))),
        "heading_change_rate": _clip01(payload.get("heading_change_rate", 0.0)),
        "revisit_overlap_ratio": mean_overlap,
        "safety_correction_rate": _clip01(payload.get("safety_correction_rate", payload.get("collision_adjacent_rate", 0.0))),
        "travel_efficiency": _clip01(explored / max(1.0e-6, travel_norm)),
        "travel_intensity": travel_norm,
    }


def _row_kind(row: Mapping[str, Any]) -> str:
    if "variant" in row:
        variant = str(row.get("variant"))
        return "official" if variant == "official" else variant
    route = str(row.get("route", ""))
    desc_name = str(row.get("desc_name", ""))
    if route == "official" and desc_name == "neutral":
        return "official"
    return f"{route}:{desc_name}" if desc_name else route


def _pair_key(source_index: int, row: Mapping[str, Any]) -> tuple[int, int, int]:
    return (int(source_index), int(row.get("map_index", 0)), int(row.get("repeat", 0)))


def _load_smoke_rows(paths: Sequence[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    for source_index, item in enumerate(paths):
        path = _resolve(item)
        if not path.is_file():
            sources.append({"path": str(path), "ok": False, "episode_count": 0})
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        loaded = []
        for row in payload.get("episodes", []):
            if isinstance(row, dict):
                item_row = dict(row)
                item_row["_source_index"] = source_index
                item_row["_source_path"] = str(path)
                loaded.append(item_row)
        rows.extend(loaded)
        sources.append(
            {
                "path": str(path),
                "ok": bool(payload.get("ok", False) or payload.get("axis_intervention_pass", False)),
                "episode_count": len(loaded),
                "schema": payload.get("schema"),
            }
        )
    return rows, sources


def _candidate_feature_deltas(stats: Mapping[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in stats.items():
        key_str = str(key)
        if key_str.startswith("selected_minus_official_"):
            out[key_str.removeprefix("selected_minus_official_")] = _safe_float(value)
    selected_names = {
        str(key).removeprefix("selected_feature_")
        for key in stats
        if str(key).startswith("selected_feature_")
    }
    official_names = {
        str(key).removeprefix("official_feature_")
        for key in stats
        if str(key).startswith("official_feature_")
    }
    for name in sorted(selected_names & official_names):
        out.setdefault(
            name,
            _safe_float(stats.get(f"selected_feature_{name}")) - _safe_float(stats.get(f"official_feature_{name}")),
        )
    if "axis_score_delta_selected_vs_official" in stats:
        out["axis_score_delta_selected_vs_official"] = _safe_float(stats.get("axis_score_delta_selected_vs_official"))
    return out


def _build_pairs(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    official: dict[tuple[int, int, int], Mapping[str, Any]] = {}
    for row in rows:
        source_index = int(row.get("_source_index", 0))
        if _row_kind(row) == "official":
            official[_pair_key(source_index, row)] = row
    pairs: list[dict[str, Any]] = []
    for row in rows:
        source_index = int(row.get("_source_index", 0))
        kind = _row_kind(row)
        if kind == "official":
            continue
        stats = row.get("wrapper_stats")
        if not isinstance(stats, Mapping):
            continue
        features = _candidate_feature_deltas(stats)
        if not features:
            continue
        base = official.get(_pair_key(source_index, row))
        if base is None:
            continue
        row_axes = _axis_values(row)
        base_axes = _axis_values(base)
        realized_delta = {
            axis: float(row_axes.get(axis, 0.0)) - float(base_axes.get(axis, 0.0))
            for axis in sorted(set(row_axes) | set(base_axes))
        }
        pairs.append(
            {
                "source_index": source_index,
                "source_path": row.get("_source_path"),
                "map_index": row.get("map_index"),
                "repeat": row.get("repeat"),
                "kind": kind,
                "features": features,
                "realized_delta": realized_delta,
                "action_change_rate_vs_official": _safe_float(stats.get("action_change_rate_vs_official", 0.0)),
                "mask_violation_rate": _safe_float(stats.get("mask_violation_rate", 0.0)),
            }
        )
    return pairs


def _audit_axis(axis: str, pairs: Sequence[Mapping[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    realized = [_safe_float((pair.get("realized_delta") or {}).get(axis, 0.0)) for pair in pairs]
    realized_std = _std(realized)
    feature_names = sorted({str(name) for pair in pairs for name in (pair.get("features") or {}).keys()})
    feature_rows = []
    for feature_name in feature_names:
        xs = [_safe_float((pair.get("features") or {}).get(feature_name, 0.0)) for pair in pairs]
        cand_std = _std(xs)
        corr = _corr(xs, realized)
        sign = 1.0 if corr >= 0.0 else -1.0
        hit, observed = _hit_rate(xs, realized, sign=sign)
        eligible = bool(
            len(xs) >= 3
            and cand_std >= float(args.min_candidate_std)
            and observed >= int(args.min_observed)
        )
        feature_rows.append(
            {
                "name": feature_name,
                "candidate_std": cand_std,
                "correlation": corr,
                "abs_correlation": abs(corr),
                "direction_sign": sign,
                "directional_hit_rate": hit,
                "directional_observed": observed,
                "eligible": eligible,
            }
        )
    feature_rows.sort(
        key=lambda row: (
            not bool(row["eligible"]),
            -float(row["abs_correlation"]),
            -float(row["directional_hit_rate"]),
            str(row["name"]),
        )
    )
    best = next((row for row in feature_rows if bool(row.get("eligible"))), feature_rows[0] if feature_rows else None)
    accepted = bool(
        best is not None
        and len(realized) >= 3
        and realized_std >= float(args.min_realized_std)
        and float(best.get("abs_correlation", 0.0)) >= float(args.min_abs_correlation)
        and float(best.get("directional_hit_rate", 0.0)) >= float(args.min_hit_rate)
        and int(best.get("directional_observed", 0)) >= int(args.min_observed)
    )
    reason = "accepted" if accepted else "failed:"
    if len(realized) < 3:
        reason += " not_measurable"
    if realized_std < float(args.min_realized_std):
        reason += " realized_degenerate"
    if best is None:
        reason += " no_candidate_features"
    else:
        if float(best.get("candidate_std", 0.0)) < float(args.min_candidate_std):
            reason += " candidate_feature_degenerate"
        if float(best.get("abs_correlation", 0.0)) < float(args.min_abs_correlation):
            reason += " weak_candidate_correlation"
        if float(best.get("directional_hit_rate", 0.0)) < float(args.min_hit_rate):
            reason += " weak_directional_hit_rate"
        if int(best.get("directional_observed", 0)) < int(args.min_observed):
            reason += " insufficient_directional_observations"
    return {
        "name": axis,
        "pair_count": len(pairs),
        "realized_std": realized_std,
        "realized_minimum": min(realized) if realized else 0.0,
        "realized_maximum": max(realized) if realized else 0.0,
        "accepted": accepted,
        "reason": reason,
        "best_feature": best,
        "top_features": feature_rows[:10],
    }


def _effective_rank(rows: Sequence[Mapping[str, Any]], axes: Sequence[str], threshold: float) -> tuple[int, list[float]]:
    import numpy as np

    if not rows or not axes:
        return 0, []
    matrix = np.asarray(
        [[_safe_float((row.get("realized_delta") or {}).get(axis, 0.0)) for axis in axes] for row in rows],
        dtype=float,
    )
    if matrix.size == 0:
        return 0, []
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    singular = np.linalg.svd(centered, compute_uv=False)
    if singular.size == 0:
        return 0, []
    cutoff = float(threshold) * float(singular[0])
    rank = int(sum(float(value) > max(1.0e-9, cutoff) for value in singular))
    return rank, [float(value) for value in singular]


def _load_independent_subsets(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not path.is_file():
        return [], {"path": str(path), "ok": False}
    payload = json.loads(path.read_text(encoding="utf-8"))
    subsets = []
    for row in payload.get("top_subsets", []):
        if isinstance(row, dict) and bool(row.get("eligible", False)):
            subsets.append(dict(row))
    return subsets, {"path": str(path), "ok": True, "passing_subset_count": payload.get("passing_subset_count", 0)}


def _write_markdown(path: Path, report: Mapping[str, Any]) -> None:
    lines = [
        "# MARVEL Descriptor Bank Controllability Audit",
        "",
        f"G0 bank controllability pass: `{report.get('g0_bank_controllability_pass')}`",
        f"pair count: `{report.get('pair_count')}`",
        f"controllable axes: `{', '.join(report.get('controllable_axes') or [])}`",
        "",
        "| Axis | Best feature | Abs corr | Hit | Observed | Accepted | Reason |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for row in report.get("axis_rows", []):
        best = row.get("best_feature") or {}
        lines.append(
            "| "
            f"`{row.get('name')}` | "
            f"`{best.get('name', '')}` | "
            f"{float(best.get('abs_correlation', 0.0)):.4f} | "
            f"{float(best.get('directional_hit_rate', 0.0)):.4f} | "
            f"{int(best.get('directional_observed', 0))} | "
            f"`{row.get('accepted')}` | "
            f"{row.get('reason')} |"
        )
    lines.extend(["", "## Independent + Controllable Subsets", "", "| Axes | Independent | Rank | Pass |", "|---|---:|---:|---:|"])
    for row in report.get("candidate_subsets", [])[:15]:
        lines.append(
            "| "
            f"`{', '.join(row.get('axes') or [])}` | "
            f"`{row.get('independence_eligible')}` | "
            f"{int(row.get('realized_delta_rank', 0))} | "
            f"`{row.get('controllability_pass')}` |"
        )
    lines.extend(
        [
            "",
            "Decision:",
            "",
            str(report.get("decision")),
            "",
            "Boundary: offline audit over existing tiny smoke telemetry only. No new rollout, no training, no weak gate.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows, sources = _load_smoke_rows(args.smoke_json)
    pairs = _build_pairs(rows)
    independent_subsets, independence_source = _load_independent_subsets(_resolve(args.independence_json))
    axis_names = sorted(
        {
            axis
            for pair in pairs
            for axis in (pair.get("realized_delta") or {}).keys()
            if axis not in {"explored_rate_quality"}
        }
    )
    axis_rows = [_audit_axis(axis, pairs, args) for axis in axis_names]
    axis_rows.sort(
        key=lambda row: (
            not bool(row["accepted"]),
            -float((row.get("best_feature") or {}).get("abs_correlation", 0.0)),
            str(row["name"]),
        )
    )
    axis_by_name = {str(row["name"]): row for row in axis_rows}
    controllable_axes = [name for name, row in axis_by_name.items() if bool(row.get("accepted", False))]

    candidate_subsets = []
    if independent_subsets:
        subset_iter = independent_subsets
    else:
        subset_iter = [{"axes": list(axes), "eligible": True} for axes in itertools.combinations(controllable_axes, 3)]
    for subset in subset_iter:
        axes = [str(axis) for axis in subset.get("axes", [])]
        rank, singular = _effective_rank(pairs, axes, float(args.relative_rank_threshold))
        pass_row = bool(
            len(axes) >= 3
            and bool(subset.get("eligible", False))
            and all(bool(axis_by_name.get(axis, {}).get("accepted", False)) for axis in axes)
            and rank >= 3
        )
        candidate_subsets.append(
            {
                "axes": axes,
                "independence_eligible": bool(subset.get("eligible", False)),
                "independence_max_pairwise_corr": subset.get("max_pairwise_corr"),
                "independence_max_quality_corr": subset.get("max_quality_corr"),
                "realized_delta_rank": rank,
                "realized_delta_singular_values": singular,
                "controllability_pass": pass_row,
                "failed_axes": [axis for axis in axes if not bool(axis_by_name.get(axis, {}).get("accepted", False))],
            }
        )
    candidate_subsets.sort(
        key=lambda row: (
            not bool(row["controllability_pass"]),
            -int(row["realized_delta_rank"]),
            len(row.get("failed_axes") or []),
            str(row.get("axes")),
        )
    )
    passing_subsets = [row for row in candidate_subsets if bool(row.get("controllability_pass"))]
    g0_pass = bool(len(passing_subsets) > 0)
    report = {
        "schema": "md_qd_swarm_marvel_descriptor_bank_controllability_audit_v1",
        "purpose": "post_opq_lite_failure_descriptor_bank_controllability_check",
        "training_started": False,
        "official_rollouts_started_by_this_script": False,
        "source_official_smoke_rollouts": True,
        "weak_gate_started": False,
        "strong_gate_started": False,
        "b80_b120_b160_allowed": False,
        "paper_table_eligible": False,
        "config": vars(args),
        "sources": sources,
        "independence_source": independence_source,
        "record_count": len(rows),
        "pair_count": len(pairs),
        "axis_rows": axis_rows,
        "controllable_axes": controllable_axes,
        "candidate_subsets": candidate_subsets[:50],
        "passing_subset_count": len(passing_subsets),
        "best_passing_subset": passing_subsets[0] if passing_subsets else None,
        "g0_bank_controllability_pass": g0_pass,
        "decision": (
            "At least one independent descriptor-bank subset is also candidate-controllable in existing telemetry. This can justify a new G0-redesign freeze before OPQ-lite diagnostics."
            if g0_pass
            else "No independent 3-axis descriptor-bank subset is candidate-controllable in existing telemetry. Do not resume OPQ-lite training; write a descriptor-bank controllability failure audit or collect a tiny targeted telemetry diagnostic."
        ),
    }
    json_report = _jsonable(report)
    (output_dir / "marvel_descriptor_bank_controllability_audit.json").write_text(
        json.dumps(json_report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_dir / "marvel_descriptor_bank_controllability_audit.md", json_report)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "g0_bank_controllability_pass": g0_pass,
                "controllable_axes": controllable_axes,
                "passing_subset_count": len(passing_subsets),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
