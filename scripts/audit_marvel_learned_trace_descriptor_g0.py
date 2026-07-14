"""G0-only audit for MARVEL learned trace descriptors.

This script consumes existing tiny MARVEL official telemetry and asks whether a
trace/occupancy-style latent descriptor has at least three candidate-controllable
axes.  It does not collect rollouts, train an OPQ policy, or unlock a weak gate.

The projection is intentionally transparent: standardized trace features -> PCA.
If PCA latents are not candidate-controllable here, a larger OPQ model would be
using a descriptor that is still ungrounded in MARVEL waypoint-heading actions.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


DEFAULT_INPUTS = [
    "paper_notes/marvel_opq_20260627_descriptor_bank_targeted_telemetry_m3/marvel_descriptor_bank_targeted_telemetry.json",
    "paper_notes/marvel_opq_20260627_descriptor_bank_targeted_telemetry_m3_blend2/marvel_descriptor_bank_targeted_telemetry.json",
]

QUALITY_DIAGNOSTICS = (
    "explored_rate",
    "success_rate",
    "mask_violation_rate",
    "collision_adjacent_rate",
    "safety_correction_rate",
)

TRACE_HISTORY_KEYS = (
    "overlap_ratio_history",
    "length_history",
)

TRACE_DESCRIPTOR_KEYS = (
    "agent_pairwise_distance_mean",
    "agent_spread_on_graph",
    "communication_components",
    "communication_connected_rate",
    "communication_graph_density",
    "communication_margin",
    "final_overlap_ratio",
    "mean_overlap_ratio",
    "overlap_ratio_mean",
    "travel_dist_normalized",
)

CANDIDATE_DELTA_PREFIX = "selected_minus_official_"


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-json", nargs="+", default=DEFAULT_INPUTS)
    parser.add_argument(
        "--output-dir",
        default="paper_notes/marvel_opq_20260627_learned_trace_descriptor_g0",
    )
    parser.add_argument("--components", type=int, default=4)
    parser.add_argument("--min-axis-std", type=float, default=0.10)
    parser.add_argument("--min-abs-correlation", type=float, default=0.30)
    parser.add_argument("--min-hit-rate", type=float, default=0.55)
    parser.add_argument("--min-observed", type=int, default=8)
    parser.add_argument("--max-quality-leakage", type=float, default=0.50)
    parser.add_argument("--min-sources-for-axis", type=int, default=2)
    parser.add_argument(
        "--include-candidate-in-latent",
        action="store_true",
        help="Include selected-vs-official candidate deltas in the learned descriptor latent. Defaults false to avoid tautological controllability.",
    )
    parser.add_argument(
        "--residualize-quality",
        action="store_true",
        help="Remove linear correlation with available quality/safety diagnostics before fitting the trace latent.",
    )
    parser.add_argument(
        "--allow-tiny-g0-pass",
        action="store_true",
        help="Allow this tiny offline audit to mark g0_trace_latent_v0_pass true. Defaults false by design.",
    )
    return parser


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else project_root() / value


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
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


def _read_json(path: Path) -> Mapping[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(_jsonable(payload), handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _history_stats(values: Sequence[Any]) -> dict[str, float]:
    arr = np.asarray([_safe_float(item) for item in values], dtype=float)
    if arr.size == 0:
        return {
            "first": 0.0,
            "last": 0.0,
            "mean": 0.0,
            "std": 0.0,
            "delta": 0.0,
            "slope": 0.0,
        }
    xs = np.arange(arr.size, dtype=float)
    slope = 0.0
    if arr.size >= 2 and float(np.var(xs)) > 1.0e-12:
        slope = float(np.cov(xs, arr, bias=True)[0, 1] / np.var(xs))
    return {
        "first": float(arr[0]),
        "last": float(arr[-1]),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "delta": float(arr[-1] - arr[0]),
        "slope": slope,
    }


def _flatten_trace_features(episode: Mapping[str, Any]) -> dict[str, float]:
    features: dict[str, float] = {}
    raw_metrics = episode.get("raw_metrics") or {}
    descriptor = episode.get("descriptor_metric_payload") or {}
    compact = episode.get("compact_metrics") or {}
    wrapper = episode.get("wrapper_stats") or {}

    for key in TRACE_HISTORY_KEYS:
        stats = _history_stats(raw_metrics.get(key) or [])
        for stat_name, value in stats.items():
            features[f"{key}_{stat_name}"] = value

    # Exploration is not a descriptor feature.  Its history is kept only through
    # the final quality-leakage audit below.
    for key in TRACE_DESCRIPTOR_KEYS:
        features[f"descriptor_{key}"] = _safe_float(descriptor.get(key))

    features["behavior_action_change_rate_vs_official"] = _safe_float(
        wrapper.get("action_change_rate_vs_official")
    )
    features["behavior_travel_dist"] = _safe_float(compact.get("travel_dist"))

    for key, value in wrapper.items():
        if str(key).startswith(CANDIDATE_DELTA_PREFIX):
            features[f"candidate_delta_{str(key)[len(CANDIDATE_DELTA_PREFIX):]}"] = _safe_float(value)

    return features


def _quality_values(episode: Mapping[str, Any]) -> dict[str, float]:
    descriptor = episode.get("descriptor_metric_payload") or {}
    compact = episode.get("compact_metrics") or {}
    wrapper = episode.get("wrapper_stats") or {}
    return {
        "explored_rate": _safe_float(compact.get("explored_rate")),
        "success_rate": _safe_float(compact.get("success_rate")),
        "mask_violation_rate": _safe_float(wrapper.get("mask_violation_rate")),
        "collision_adjacent_rate": _safe_float(descriptor.get("collision_adjacent_rate")),
        "safety_correction_rate": _safe_float(descriptor.get("safety_correction_rate")),
    }


def _record_id(source_path: Path, episode: Mapping[str, Any]) -> str:
    return "|".join(
        [
            source_path.parent.name,
            str(episode.get("map_index", "")),
            str(episode.get("repeat", "")),
            str(episode.get("seed", "")),
            str(episode.get("variant", "")),
        ]
    )


def _source_id(path: Path) -> str:
    return path.parent.name


def _load_records(paths: Iterable[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in paths:
        payload = _read_json(path)
        episodes = payload.get("episodes") or []
        for episode in episodes:
            if not isinstance(episode, Mapping):
                continue
            trace = _flatten_trace_features(episode)
            if not trace:
                continue
            record = {
                "record_id": _record_id(path, episode),
                "source": _source_id(path),
                "map_index": episode.get("map_index"),
                "repeat": episode.get("repeat"),
                "seed": episode.get("seed"),
                "variant": episode.get("variant"),
                "feature_name": episode.get("feature_name"),
                "sign": _safe_float(episode.get("sign")),
                "is_official": str(episode.get("variant")) == "official",
                "trace": trace,
                "quality": _quality_values(episode),
                "candidate": {
                    key[len("candidate_delta_") :]: value
                    for key, value in trace.items()
                    if key.startswith("candidate_delta_")
                },
            }
            records.append(record)
    return records


def _matrix(
    records: Sequence[Mapping[str, Any]], *, include_candidate_in_latent: bool
) -> tuple[np.ndarray, list[str]]:
    feature_names = sorted(
        {
            key
            for record in records
            for key in record["trace"].keys()
            if include_candidate_in_latent or not key.startswith("candidate_delta_")
        }
    )
    values = []
    for record in records:
        trace = record["trace"]
        values.append([_safe_float(trace.get(name)) for name in feature_names])
    return np.asarray(values, dtype=float), feature_names


def _standardize(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.mean(matrix, axis=0)
    std = np.std(matrix, axis=0)
    std = np.where(std <= 1.0e-12, 1.0, std)
    return (matrix - mean) / std, mean, std


def _quality_matrix(records: Sequence[Mapping[str, Any]]) -> tuple[np.ndarray, list[str]]:
    names = list(QUALITY_DIAGNOSTICS)
    rows = []
    for record in records:
        quality = record.get("quality") or {}
        rows.append([_safe_float(quality.get(name)) for name in names])
    matrix = np.asarray(rows, dtype=float)
    keep = [idx for idx in range(matrix.shape[1]) if float(np.std(matrix[:, idx])) > 1.0e-12]
    if not keep:
        return np.zeros((len(records), 0), dtype=float), []
    kept = matrix[:, keep]
    kept_names = [names[idx] for idx in keep]
    standardized, _, _ = _standardize(kept)
    return standardized, kept_names


def _residualize_against(matrix: np.ndarray, controls: np.ndarray) -> np.ndarray:
    if controls.size == 0 or controls.shape[1] == 0:
        return matrix
    coef, *_ = np.linalg.lstsq(controls, matrix, rcond=None)
    return matrix - controls @ coef


def _pca(matrix: np.ndarray, components: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if matrix.size == 0:
        return np.zeros((0, 0)), np.zeros((0, 0)), np.zeros(0)
    _, singular, vt = np.linalg.svd(matrix, full_matrices=False)
    n_components = min(components, vt.shape[0])
    loadings = vt[:n_components]
    latent = matrix @ loadings.T
    denom = max(1, matrix.shape[0] - 1)
    eigvals = (singular[:n_components] ** 2) / denom
    total = float(np.sum((singular**2) / denom))
    explained = eigvals / total if total > 1.0e-12 else np.zeros_like(eigvals)
    return latent, loadings, explained


def _corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 3:
        return 0.0
    x_arr = np.asarray(xs, dtype=float)
    y_arr = np.asarray(ys, dtype=float)
    if float(np.std(x_arr)) <= 1.0e-12 or float(np.std(y_arr)) <= 1.0e-12:
        return 0.0
    return float(np.corrcoef(x_arr, y_arr)[0, 1])


def _hit_rate(xs: Sequence[float], ys: Sequence[float], *, sign: float) -> tuple[float, int]:
    observed = 0
    hits = 0
    for x_value, y_value in zip(xs, ys):
        signed_x = sign * float(x_value)
        if abs(signed_x) <= 1.0e-9 or abs(float(y_value)) <= 1.0e-9:
            continue
        observed += 1
        hits += int(signed_x * float(y_value) > 0.0)
    return float(hits / max(1, observed)), int(observed)


def _episode_key(record: Mapping[str, Any]) -> tuple[Any, ...]:
    return (record.get("source"), record.get("map_index"), record.get("repeat"), record.get("seed"))


def _candidate_pairs(records: Sequence[Mapping[str, Any]], latent: np.ndarray) -> list[dict[str, Any]]:
    official_by_key: dict[tuple[Any, ...], int] = {}
    for idx, record in enumerate(records):
        if record.get("is_official"):
            official_by_key[_episode_key(record)] = idx

    pairs: list[dict[str, Any]] = []
    for idx, record in enumerate(records):
        if record.get("is_official"):
            continue
        base_idx = official_by_key.get(_episode_key(record))
        if base_idx is None:
            continue
        pairs.append(
            {
                "source": record.get("source"),
                "map_index": record.get("map_index"),
                "variant": record.get("variant"),
                "feature_name": record.get("feature_name"),
                "sign": _safe_float(record.get("sign"), 1.0),
                "candidate": record.get("candidate") or {},
                "latent_delta": latent[idx] - latent[base_idx],
            }
        )
    return pairs


def _axis_controllability(
    pairs: Sequence[Mapping[str, Any]],
    axis_idx: int,
    *,
    min_abs_correlation: float,
    min_hit_rate: float,
    min_observed: int,
    min_sources: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    feature_names = sorted({key for pair in pairs for key in (pair.get("candidate") or {}).keys()})
    rows: list[dict[str, Any]] = []
    for feature_name in feature_names:
        xs = [_safe_float((pair.get("candidate") or {}).get(feature_name)) for pair in pairs]
        ys = [_safe_float(pair.get("latent_delta", [])[axis_idx]) for pair in pairs]
        corr = _corr(xs, ys)
        hit_pos, obs_pos = _hit_rate(xs, ys, sign=1.0)
        hit_neg, obs_neg = _hit_rate(xs, ys, sign=-1.0)
        if hit_neg > hit_pos:
            hit_rate = hit_neg
            observed = obs_neg
            direction = -1.0
        else:
            hit_rate = hit_pos
            observed = obs_pos
            direction = 1.0
        source_signs = []
        for source in sorted({str(pair.get("source")) for pair in pairs}):
            local = [pair for pair in pairs if str(pair.get("source")) == source]
            local_x = [_safe_float((pair.get("candidate") or {}).get(feature_name)) for pair in local]
            local_y = [_safe_float(pair.get("latent_delta", [])[axis_idx]) for pair in local]
            local_corr = _corr(local_x, local_y)
            if abs(local_corr) > 1.0e-9:
                source_signs.append(math.copysign(1.0, local_corr))
        consistent_sources = int(max(source_signs.count(1.0), source_signs.count(-1.0))) if source_signs else 0
        rows.append(
            {
                "axis": f"latent_pc{axis_idx + 1}",
                "feature": feature_name,
                "correlation": corr,
                "abs_correlation": abs(corr),
                "directional_hit_rate": hit_rate,
                "directional_observed": observed,
                "best_direction": direction,
                "consistent_sources": consistent_sources,
            }
        )
    rows.sort(
        key=lambda item: (
            float(item["abs_correlation"]),
            float(item["directional_hit_rate"]),
            int(item["directional_observed"]),
        ),
        reverse=True,
    )
    best = rows[0] if rows else {
        "axis": f"latent_pc{axis_idx + 1}",
        "feature": "",
        "correlation": 0.0,
        "abs_correlation": 0.0,
        "directional_hit_rate": 0.0,
        "directional_observed": 0,
        "best_direction": 1.0,
        "consistent_sources": 0,
    }
    accepted = (
        float(best["abs_correlation"]) >= min_abs_correlation
        and float(best["directional_hit_rate"]) >= min_hit_rate
        and int(best["directional_observed"]) >= min_observed
        and int(best["consistent_sources"]) >= min_sources
    )
    reasons = []
    if float(best["abs_correlation"]) < min_abs_correlation:
        reasons.append("weak_candidate_correlation")
    if float(best["directional_hit_rate"]) < min_hit_rate:
        reasons.append("weak_directional_hit_rate")
    if int(best["directional_observed"]) < min_observed:
        reasons.append("insufficient_directional_observations")
    if int(best["consistent_sources"]) < min_sources:
        reasons.append("source_instability")
    summary = dict(best)
    summary["candidate_controllable"] = bool(accepted)
    summary["candidate_failure_reasons"] = reasons
    return summary, rows


def _quality_leakage(records: Sequence[Mapping[str, Any]], latent: np.ndarray, axis_idx: int) -> dict[str, Any]:
    y = [float(value) for value in latent[:, axis_idx]]
    rows = []
    for name in QUALITY_DIAGNOSTICS:
        x = [_safe_float((record.get("quality") or {}).get(name)) for record in records]
        corr = _corr(x, y)
        rows.append({"diagnostic": name, "correlation": corr, "abs_correlation": abs(corr)})
    rows.sort(key=lambda item: float(item["abs_correlation"]), reverse=True)
    best = rows[0] if rows else {"diagnostic": "", "correlation": 0.0, "abs_correlation": 0.0}
    return {
        "best_quality_diagnostic": best["diagnostic"],
        "best_quality_abs_correlation": best["abs_correlation"],
        "all": rows,
    }


def _axis_distribution(latent: np.ndarray, axis_idx: int) -> dict[str, float]:
    values = latent[:, axis_idx]
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def _top_loadings(loadings: np.ndarray, feature_names: Sequence[str], axis_idx: int, top_k: int = 8) -> list[dict[str, Any]]:
    values = []
    for feature_idx, feature in enumerate(feature_names):
        values.append({"feature": feature, "loading": float(loadings[axis_idx, feature_idx])})
    return sorted(values, key=lambda item: abs(float(item["loading"])), reverse=True)[:top_k]


def _feasible_envelope(records: Sequence[Mapping[str, Any]], latent: np.ndarray) -> dict[str, Any]:
    official_indices = [idx for idx, record in enumerate(records) if record.get("is_official")]
    all_envelope = {}
    official_envelope = {}
    for axis_idx in range(latent.shape[1]):
        axis = f"latent_pc{axis_idx + 1}"
        values = latent[:, axis_idx]
        all_envelope[axis] = {
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "median": float(np.median(values)),
        }
        if official_indices:
            official_values = latent[official_indices, axis_idx]
            official_envelope[axis] = {
                "min": float(np.min(official_values)),
                "max": float(np.max(official_values)),
                "median": float(np.median(official_values)),
            }
    return {
        "all_trace_latent_envelope": all_envelope,
        "neutral_official_trace_latent_envelope": official_envelope,
    }


def _markdown_report(payload: Mapping[str, Any]) -> str:
    lines = [
        "# MARVEL Learned Trace Descriptor G0 Audit",
        "",
        f"Preliminary trace-latent candidate pass: `{payload['preliminary_trace_latent_v0_candidate_pass']}`",
        f"G0 trace latent pass: `{payload['g0_trace_latent_v0_pass']}`",
        f"Controllable latent axes: `{', '.join(payload['controllable_latent_axes']) or 'none'}`",
        f"Accepted axis count: `{payload['accepted_axis_count']}`",
        f"Max quality leakage threshold: `{payload['max_quality_leakage']}`",
        "",
        "## Contract",
        "",
        "```text",
        "training_started = false",
        "weak_gate_started = false",
        "official_rollouts_started_by_this_script = false",
        "paper_table_eligible = false",
        "```",
        "",
        f"Candidate deltas included in latent: `{payload['include_candidate_in_latent']}`",
        f"Quality residualized latent: `{payload['residualize_quality']}`",
        f"Quality controls used: `{', '.join(payload['quality_residualization_controls']) or 'none'}`",
        "",
        "## Axis Summary",
        "",
        "| Axis | Std | Var | Best feature | Abs corr | Hit | Obs | Quality leak | Accepted | Reasons |",
        "|---|---:|---:|---|---:|---:|---:|---:|---|---|",
    ]
    for axis in payload["axis_audits"]:
        lines.append(
            "| {axis} | {std:.4f} | {variance:.4f} | {feature} | {abs_corr:.4f} | {hit:.4f} | {obs} | {quality:.4f} | `{accepted}` | {reasons} |".format(
                axis=axis["axis"],
                std=float(axis["distribution"]["std"]),
                variance=float(axis["explained_variance_ratio"]),
                feature=axis["best_candidate_feature"],
                abs_corr=float(axis["best_candidate_abs_correlation"]),
                hit=float(axis["best_directional_hit_rate"]),
                obs=int(axis["best_directional_observed"]),
                quality=float(axis["best_quality_abs_correlation"]),
                accepted=axis["accepted"],
                reasons="; ".join(axis["failure_reasons"]) or "accepted",
            )
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            payload["decision"],
            "",
            "Forbidden until a repeated, heldout G0 passes:",
            "",
            "```text",
            "no OPQ-lite training",
            "no weak gate",
            "no b48/b80/b120/b160",
            "no paper success claim",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    args = build_argparser().parse_args()
    input_paths = [_resolve(path) for path in args.input_json]
    output_dir = _resolve(args.output_dir)

    records = _load_records(input_paths)
    if len(records) < 6:
        raise SystemExit(f"Not enough records for learned trace audit: {len(records)}")

    matrix, feature_names = _matrix(
        records, include_candidate_in_latent=bool(args.include_candidate_in_latent)
    )
    standardized, mean, std = _standardize(matrix)
    quality_controls, quality_control_names = _quality_matrix(records)
    if args.residualize_quality:
        standardized = _residualize_against(standardized, quality_controls)
    latent, loadings, explained = _pca(standardized, args.components)
    if latent.shape[1] == 0:
        raise SystemExit("No PCA components available.")

    pairs = _candidate_pairs(records, latent)
    candidate_rows: list[dict[str, Any]] = []
    axis_audits: list[dict[str, Any]] = []
    controllable_axes: list[str] = []

    for axis_idx in range(latent.shape[1]):
        axis_name = f"latent_pc{axis_idx + 1}"
        distribution = _axis_distribution(latent, axis_idx)
        candidate_summary, rows = _axis_controllability(
            pairs,
            axis_idx,
            min_abs_correlation=args.min_abs_correlation,
            min_hit_rate=args.min_hit_rate,
            min_observed=args.min_observed,
            min_sources=args.min_sources_for_axis,
        )
        candidate_rows.extend(rows)
        leakage = _quality_leakage(records, latent, axis_idx)
        reasons = list(candidate_summary["candidate_failure_reasons"])
        if float(distribution["std"]) < args.min_axis_std:
            reasons.append("latent_axis_degenerate")
        if float(leakage["best_quality_abs_correlation"]) > args.max_quality_leakage:
            reasons.append("quality_or_safety_dominated")
        accepted = (
            bool(candidate_summary["candidate_controllable"])
            and float(distribution["std"]) >= args.min_axis_std
            and float(leakage["best_quality_abs_correlation"]) <= args.max_quality_leakage
        )
        if accepted:
            controllable_axes.append(axis_name)
        axis_audits.append(
            {
                "axis": axis_name,
                "accepted": bool(accepted),
                "failure_reasons": reasons,
                "distribution": distribution,
                "explained_variance_ratio": float(explained[axis_idx]),
                "top_loadings": _top_loadings(loadings, feature_names, axis_idx),
                "best_candidate_feature": candidate_summary["feature"],
                "best_candidate_abs_correlation": candidate_summary["abs_correlation"],
                "best_directional_hit_rate": candidate_summary["directional_hit_rate"],
                "best_directional_observed": candidate_summary["directional_observed"],
                "consistent_sources": candidate_summary["consistent_sources"],
                "best_quality_diagnostic": leakage["best_quality_diagnostic"],
                "best_quality_abs_correlation": leakage["best_quality_abs_correlation"],
                "quality_leakage_rows": leakage["all"],
            }
        )

    accepted_axis_count = len(controllable_axes)
    preliminary_candidate_pass = accepted_axis_count >= 3
    g0_pass = bool(preliminary_candidate_pass and args.allow_tiny_g0_pass)
    if preliminary_candidate_pass:
        decision = (
            "The learned trace descriptor has at least three candidate-controllable latent axes in existing tiny telemetry, "
            "but this run is not repeated or heldout enough to reopen G0. Treat it as a weak-positive candidate for a "
            "frozen repeated/heldout G0 diagnostic only."
        )
    else:
        decision = (
            "The learned trace descriptor does not currently expose three candidate-controllable axes under this audit "
            "threshold. Keep MARVEL OPQ in descriptor-redesign / failure-boundary mode."
        )

    distribution_report = {
        "schema": "md_qd_swarm_marvel_learned_trace_descriptor_distribution_v0",
        "record_count": len(records),
        "feature_count": len(feature_names),
        "pair_count": len(pairs),
        "feature_names": feature_names,
        "feature_mean": dict(zip(feature_names, mean.tolist())),
        "feature_std": dict(zip(feature_names, std.tolist())),
        "axis_audits": axis_audits,
    }
    envelope = _feasible_envelope(records, latent)
    payload = {
        "schema": "md_qd_swarm_marvel_learned_trace_descriptor_g0_v0",
        "purpose": "offline_g0_trace_descriptor_audit_only",
        "input_json": [str(path) for path in input_paths],
        "training_started": False,
        "weak_gate_started": False,
        "strong_gate_started": False,
        "b80_b120_b160_allowed": False,
        "official_rollouts_started_by_this_script": False,
        "paper_table_eligible": False,
        "record_count": len(records),
        "pair_count": len(pairs),
        "feature_count": len(feature_names),
        "components": int(latent.shape[1]),
        "max_quality_leakage": float(args.max_quality_leakage),
        "include_candidate_in_latent": bool(args.include_candidate_in_latent),
        "residualize_quality": bool(args.residualize_quality),
        "quality_residualization_controls": quality_control_names if args.residualize_quality else [],
        "explained_variance_ratio": explained.tolist(),
        "accepted_axis_count": accepted_axis_count,
        "controllable_latent_axes": controllable_axes,
        "preliminary_trace_latent_v0_candidate_pass": bool(preliminary_candidate_pass),
        "g0_trace_latent_v0_pass": bool(g0_pass),
        "axis_audits": axis_audits,
        "feasible_envelope": envelope,
        "decision": decision,
    }

    _write_json(output_dir / "descriptor_trace_latent_v0_distribution_report.json", distribution_report)
    _write_json(output_dir / "descriptor_trace_latent_v0_feasible_envelope.json", envelope)
    _write_csv(output_dir / "candidate_trace_latent_correlation.csv", candidate_rows)
    _write_json(output_dir / "descriptor_trace_latent_v0_audit.json", payload)
    (output_dir / "descriptor_trace_latent_v0_audit.md").write_text(_markdown_report(payload), encoding="utf-8")
    print(json.dumps(_jsonable(payload), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
