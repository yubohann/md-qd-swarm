"""Map/source-invariant G0 audit for MARVEL trace descriptors.

This is a G0-only descriptor-redesign audit.  Unlike the v0 learned-trace PCA
audits, this script does not learn rotated latent axes.  It selects raw trace
feature families on train telemetry, freezes both the feature axis and its best
candidate-grounding predictor, then evaluates heldout and combined telemetry
without refitting.

No rollout is collected and no OPQ policy is trained here.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_marvel_learned_trace_descriptor_g0 import (
    QUALITY_DIAGNOSTICS,
    _corr,
    _hit_rate,
    _jsonable,
    _load_records,
    _safe_float,
    project_root,
)


DEFAULT_TRAIN_INPUTS = [
    "paper_notes/marvel_opq_20260627_descriptor_bank_targeted_telemetry_m3/marvel_descriptor_bank_targeted_telemetry.json",
    "paper_notes/marvel_opq_20260627_descriptor_bank_targeted_telemetry_m3_blend2/marvel_descriptor_bank_targeted_telemetry.json",
]

DEFAULT_HELDOUT_INPUTS = [
    "paper_notes/marvel_opq_20260627_descriptor_bank_targeted_telemetry_heldout_m3_blend1/marvel_descriptor_bank_targeted_telemetry.json",
    "paper_notes/marvel_opq_20260627_descriptor_bank_targeted_telemetry_heldout_m3_blend2/marvel_descriptor_bank_targeted_telemetry.json",
]

FORBIDDEN_TRACE_PREFIXES = ("candidate_delta_",)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-json", nargs="+", default=DEFAULT_TRAIN_INPUTS)
    parser.add_argument("--heldout-json", nargs="+", default=DEFAULT_HELDOUT_INPUTS)
    parser.add_argument(
        "--output-dir",
        default="paper_notes/marvel_opq_20260627_trace_descriptor_v1_invariant_g0",
    )
    parser.add_argument("--min-axis-std", type=float, default=0.05)
    parser.add_argument("--min-delta-std", type=float, default=0.02)
    parser.add_argument("--min-abs-correlation", type=float, default=0.30)
    parser.add_argument("--min-hit-rate", type=float, default=0.55)
    parser.add_argument("--min-observed", type=int, default=8)
    parser.add_argument("--min-sources-for-axis", type=int, default=2)
    parser.add_argument("--max-quality-leakage", type=float, default=0.50)
    parser.add_argument("--max-axis-pair-correlation", type=float, default=0.85)
    parser.add_argument(
        "--allow-tiny-g0-pass",
        action="store_true",
        help="Allow this tiny offline audit to mark G0 true. Defaults false by design.",
    )
    return parser


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else project_root() / value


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


def _episode_key(record: Mapping[str, Any]) -> tuple[Any, ...]:
    return (record.get("source"), record.get("map_index"), record.get("repeat"), record.get("seed"))


def _trace_feature_names(records: Sequence[Mapping[str, Any]]) -> list[str]:
    names = sorted({key for record in records for key in (record.get("trace") or {}).keys()})
    return [name for name in names if not name.startswith(FORBIDDEN_TRACE_PREFIXES)]


def _candidate_feature_names(pairs: Sequence[Mapping[str, Any]]) -> list[str]:
    return sorted({key for pair in pairs for key in (pair.get("candidate") or {}).keys()})


def _candidate_pairs(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    official_by_key: dict[tuple[Any, ...], Mapping[str, Any]] = {}
    for record in records:
        if record.get("is_official"):
            official_by_key[_episode_key(record)] = record

    pairs: list[dict[str, Any]] = []
    for record in records:
        if record.get("is_official"):
            continue
        base = official_by_key.get(_episode_key(record))
        if base is None:
            continue
        trace = record.get("trace") or {}
        base_trace = base.get("trace") or {}
        quality = record.get("quality") or {}
        base_quality = base.get("quality") or {}
        trace_delta = {
            key: _safe_float(trace.get(key)) - _safe_float(base_trace.get(key))
            for key in set(trace.keys()) | set(base_trace.keys())
            if not str(key).startswith(FORBIDDEN_TRACE_PREFIXES)
        }
        quality_delta = {
            key: _safe_float(quality.get(key)) - _safe_float(base_quality.get(key))
            for key in set(quality.keys()) | set(base_quality.keys())
        }
        pairs.append(
            {
                "source": record.get("source"),
                "map_index": record.get("map_index"),
                "variant": record.get("variant"),
                "feature_name": record.get("feature_name"),
                "sign": _safe_float(record.get("sign"), 1.0),
                "candidate": record.get("candidate") or {},
                "trace_delta": trace_delta,
                "quality_delta": quality_delta,
            }
        )
    return pairs


def _quality_leakage(records: Sequence[Mapping[str, Any]], feature_name: str) -> dict[str, Any]:
    y = [_safe_float((record.get("trace") or {}).get(feature_name)) for record in records]
    rows = []
    for diagnostic in QUALITY_DIAGNOSTICS:
        x = [_safe_float((record.get("quality") or {}).get(diagnostic)) for record in records]
        corr = _corr(x, y)
        rows.append({"diagnostic": diagnostic, "correlation": corr, "abs_correlation": abs(corr)})
    rows.sort(key=lambda item: float(item["abs_correlation"]), reverse=True)
    best = rows[0] if rows else {"diagnostic": "", "correlation": 0.0, "abs_correlation": 0.0}
    return {
        "best_quality_diagnostic": best["diagnostic"],
        "best_quality_abs_correlation": best["abs_correlation"],
        "rows": rows,
    }


def _source_sign_consistency(
    pairs: Sequence[Mapping[str, Any]], feature_name: str, candidate_feature: str
) -> tuple[int, dict[str, float]]:
    signs: list[float] = []
    source_corr: dict[str, float] = {}
    for source in sorted({str(pair.get("source")) for pair in pairs}):
        local = [pair for pair in pairs if str(pair.get("source")) == source]
        xs = [_safe_float((pair.get("candidate") or {}).get(candidate_feature)) for pair in local]
        ys = [_safe_float((pair.get("trace_delta") or {}).get(feature_name)) for pair in local]
        corr = _corr(xs, ys)
        source_corr[source] = corr
        if abs(corr) > 1.0e-9:
            signs.append(math.copysign(1.0, corr))
    consistent = int(max(signs.count(1.0), signs.count(-1.0))) if signs else 0
    return consistent, source_corr


def _audit_feature_candidate(
    *,
    split: str,
    records: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    feature_name: str,
    candidate_feature: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    values = [_safe_float((record.get("trace") or {}).get(feature_name)) for record in records]
    deltas = [_safe_float((pair.get("trace_delta") or {}).get(feature_name)) for pair in pairs]
    xs = [_safe_float((pair.get("candidate") or {}).get(candidate_feature)) for pair in pairs]
    corr = _corr(xs, deltas)
    hit_pos, obs_pos = _hit_rate(xs, deltas, sign=1.0)
    hit_neg, obs_neg = _hit_rate(xs, deltas, sign=-1.0)
    if hit_neg > hit_pos:
        hit_rate = hit_neg
        observed = obs_neg
        best_direction = -1.0
    else:
        hit_rate = hit_pos
        observed = obs_pos
        best_direction = 1.0
    consistent_sources, source_corr = _source_sign_consistency(pairs, feature_name, candidate_feature)
    quality = _quality_leakage(records, feature_name)
    axis_std = float(np.std(np.asarray(values, dtype=float))) if values else 0.0
    delta_std = float(np.std(np.asarray(deltas, dtype=float))) if deltas else 0.0

    failure_reasons = []
    if axis_std < args.min_axis_std:
        failure_reasons.append("axis_value_degenerate")
    if delta_std < args.min_delta_std:
        failure_reasons.append("axis_delta_degenerate")
    if abs(corr) < args.min_abs_correlation:
        failure_reasons.append("weak_candidate_correlation")
    if hit_rate < args.min_hit_rate:
        failure_reasons.append("weak_directional_hit_rate")
    if observed < args.min_observed:
        failure_reasons.append("insufficient_directional_observations")
    if consistent_sources < args.min_sources_for_axis:
        failure_reasons.append("source_instability")
    if float(quality["best_quality_abs_correlation"]) > args.max_quality_leakage:
        failure_reasons.append("quality_or_safety_dominated")

    return {
        "split": split,
        "trace_feature": feature_name,
        "candidate_feature": candidate_feature,
        "axis_std": axis_std,
        "delta_std": delta_std,
        "correlation": corr,
        "abs_correlation": abs(corr),
        "directional_hit_rate": hit_rate,
        "directional_observed": observed,
        "best_direction": best_direction,
        "consistent_sources": consistent_sources,
        "source_correlations": source_corr,
        "best_quality_diagnostic": quality["best_quality_diagnostic"],
        "best_quality_abs_correlation": quality["best_quality_abs_correlation"],
        "accepted": len(failure_reasons) == 0,
        "failure_reasons": failure_reasons,
    }


def _best_train_candidate(
    *,
    records: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    feature_name: str,
    candidate_features: Sequence[str],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = [
        _audit_feature_candidate(
            split="train_fit",
            records=records,
            pairs=pairs,
            feature_name=feature_name,
            candidate_feature=candidate_feature,
            args=args,
        )
        for candidate_feature in candidate_features
    ]
    rows.sort(
        key=lambda item: (
            bool(item["accepted"]),
            float(item["abs_correlation"]),
            float(item["directional_hit_rate"]),
            int(item["directional_observed"]),
            -len(item["failure_reasons"]),
        ),
        reverse=True,
    )
    return rows[0], rows


def _pairwise_abs_corr(pairs: Sequence[Mapping[str, Any]], left: str, right: str) -> float:
    xs = [_safe_float((pair.get("trace_delta") or {}).get(left)) for pair in pairs]
    ys = [_safe_float((pair.get("trace_delta") or {}).get(right)) for pair in pairs]
    return abs(_corr(xs, ys))


def _select_independent_axes(
    stable_rows: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    *,
    max_axis_pair_correlation: float,
) -> tuple[list[str], list[dict[str, Any]]]:
    candidates = sorted(
        stable_rows,
        key=lambda item: (
            float(item.get("combined_abs_correlation", 0.0)),
            float(item.get("combined_directional_hit_rate", 0.0)),
        ),
        reverse=True,
    )
    selected: list[str] = []
    pair_rows: list[dict[str, Any]] = []
    for row in candidates:
        feature = str(row["trace_feature"])
        too_correlated = False
        for existing in selected:
            corr = _pairwise_abs_corr(pairs, feature, existing)
            pair_rows.append({"left": feature, "right": existing, "combined_delta_abs_correlation": corr})
            if corr > max_axis_pair_correlation:
                too_correlated = True
        if not too_correlated:
            selected.append(feature)
    return selected, pair_rows


def _matrix_rank_for_features(pairs: Sequence[Mapping[str, Any]], features: Sequence[str]) -> int:
    if not features:
        return 0
    matrix = np.asarray(
        [[_safe_float((pair.get("trace_delta") or {}).get(feature)) for feature in features] for pair in pairs],
        dtype=float,
    )
    if matrix.size == 0:
        return 0
    std = np.std(matrix, axis=0)
    std = np.where(std <= 1.0e-12, 1.0, std)
    matrix = (matrix - np.mean(matrix, axis=0)) / std
    return int(np.linalg.matrix_rank(matrix, tol=1.0e-6))


def _markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        "# MARVEL Trace Descriptor V1 Invariant G0 Audit",
        "",
        f"Preliminary invariant candidate pass: `{payload['preliminary_invariant_candidate_pass']}`",
        f"G0 pass: `{payload['g0_trace_descriptor_v1_pass']}`",
        f"Independent stable axes: `{', '.join(payload['independent_stable_axes']) or 'none'}`",
        f"Independent rank: `{payload['independent_rank']}`",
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
        "## Stable Axis Summary",
        "",
        "| Trace feature | Candidate feature | Train corr | Heldout corr | Combined corr | Heldout hit | Quality leak | Accepted |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in payload["feature_audits"]:
        if not bool(row["stable_accepted"]):
            continue
        lines.append(
            "| {trace_feature} | {candidate_feature} | {train_abs_correlation:.4f} | {heldout_abs_correlation:.4f} | {combined_abs_correlation:.4f} | {heldout_directional_hit_rate:.4f} | {heldout_quality_leak:.4f} | `{stable_accepted}` |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            payload["decision"],
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    args = build_argparser().parse_args()
    output_dir = _resolve(args.output_dir)
    train_paths = [_resolve(path) for path in args.train_json]
    heldout_paths = [_resolve(path) for path in args.heldout_json]
    train_records = _load_records(train_paths)
    heldout_records = _load_records(heldout_paths)
    combined_records = list(train_records) + list(heldout_records)
    train_pairs = _candidate_pairs(train_records)
    heldout_pairs = _candidate_pairs(heldout_records)
    combined_pairs = _candidate_pairs(combined_records)

    trace_features = _trace_feature_names(train_records)
    candidate_features = _candidate_feature_names(train_pairs)
    feature_audits: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []

    for trace_feature in trace_features:
        best_train, train_rows = _best_train_candidate(
            records=train_records,
            pairs=train_pairs,
            feature_name=trace_feature,
            candidate_features=candidate_features,
            args=args,
        )
        candidate_rows.extend(train_rows)
        candidate_feature = str(best_train["candidate_feature"])
        heldout = _audit_feature_candidate(
            split="heldout_frozen",
            records=heldout_records,
            pairs=heldout_pairs,
            feature_name=trace_feature,
            candidate_feature=candidate_feature,
            args=args,
        )
        combined = _audit_feature_candidate(
            split="combined_frozen",
            records=combined_records,
            pairs=combined_pairs,
            feature_name=trace_feature,
            candidate_feature=candidate_feature,
            args=args,
        )
        candidate_rows.extend([heldout, combined])
        stable_accepted = bool(best_train["accepted"] and heldout["accepted"] and combined["accepted"])
        failure_reasons = []
        if not best_train["accepted"]:
            failure_reasons.append("train_failed:" + ";".join(best_train["failure_reasons"]))
        if not heldout["accepted"]:
            failure_reasons.append("heldout_failed:" + ";".join(heldout["failure_reasons"]))
        if not combined["accepted"]:
            failure_reasons.append("combined_failed:" + ";".join(combined["failure_reasons"]))
        feature_audits.append(
            {
                "trace_feature": trace_feature,
                "candidate_feature": candidate_feature,
                "stable_accepted": stable_accepted,
                "failure_reasons": failure_reasons,
                "train_abs_correlation": best_train["abs_correlation"],
                "train_directional_hit_rate": best_train["directional_hit_rate"],
                "train_quality_leak": best_train["best_quality_abs_correlation"],
                "heldout_abs_correlation": heldout["abs_correlation"],
                "heldout_directional_hit_rate": heldout["directional_hit_rate"],
                "heldout_quality_leak": heldout["best_quality_abs_correlation"],
                "combined_abs_correlation": combined["abs_correlation"],
                "combined_directional_hit_rate": combined["directional_hit_rate"],
                "combined_quality_leak": combined["best_quality_abs_correlation"],
            }
        )

    stable_rows = [row for row in feature_audits if bool(row["stable_accepted"])]
    independent_axes, pairwise_rows = _select_independent_axes(
        stable_rows,
        combined_pairs,
        max_axis_pair_correlation=args.max_axis_pair_correlation,
    )
    independent_rank = _matrix_rank_for_features(combined_pairs, independent_axes)
    preliminary_pass = len(independent_axes) >= 3 and independent_rank >= 3
    g0_pass = bool(preliminary_pass and args.allow_tiny_g0_pass)
    decision = (
        "Raw trace-feature v1 found at least three independent stable candidate-controllable axes. "
        "Because this is still tiny G0 telemetry, it only justifies a repeated confirmation audit."
        if preliminary_pass
        else "Raw trace-feature v1 did not find three independent stable candidate-controllable axes. "
        "Keep OPQ closed; the current evidence still supports a descriptor stability failure boundary."
    )

    payload = {
        "schema": "md_qd_swarm_marvel_trace_descriptor_v1_invariant_g0",
        "purpose": "map_source_invariant_raw_trace_feature_g0_only",
        "train_json": [str(path) for path in train_paths],
        "heldout_json": [str(path) for path in heldout_paths],
        "training_started": False,
        "weak_gate_started": False,
        "official_rollouts_started_by_this_script": False,
        "paper_table_eligible": False,
        "trace_feature_count": len(trace_features),
        "candidate_feature_count": len(candidate_features),
        "train_record_count": len(train_records),
        "heldout_record_count": len(heldout_records),
        "combined_record_count": len(combined_records),
        "train_pair_count": len(train_pairs),
        "heldout_pair_count": len(heldout_pairs),
        "combined_pair_count": len(combined_pairs),
        "stable_axis_count": len(stable_rows),
        "independent_stable_axes": independent_axes,
        "independent_rank": independent_rank,
        "preliminary_invariant_candidate_pass": bool(preliminary_pass),
        "g0_trace_descriptor_v1_pass": bool(g0_pass),
        "feature_audits": feature_audits,
        "axis_pairwise_correlations": pairwise_rows,
        "decision": decision,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "trace_descriptor_v1_invariant_g0_audit.json", payload)
    _write_csv(output_dir / "table_v1_feature_audit.csv", feature_audits)
    _write_csv(output_dir / "table_v1_split_candidate_correlation.csv", candidate_rows)
    _write_csv(output_dir / "table_v1_axis_pairwise_correlation.csv", pairwise_rows)
    (output_dir / "trace_descriptor_v1_invariant_g0_audit.md").write_text(
        _markdown(payload), encoding="utf-8"
    )
    print(json.dumps(_jsonable(payload), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
