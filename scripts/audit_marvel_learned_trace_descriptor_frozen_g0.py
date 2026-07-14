"""Frozen-projection G0 audit for MARVEL learned trace descriptors.

The earlier trace-latent audits refit PCA per split.  That is useful for
diagnosis, but it can hide axis rotation.  This stricter audit fits the trace
descriptor projection on original telemetry only, then evaluates heldout maps
without refitting the scaler, quality residualizer, or PCA axes.

No rollout is collected and no OPQ policy is trained here.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_marvel_learned_trace_descriptor_g0 import (
    _axis_controllability,
    _candidate_pairs,
    _jsonable,
    _load_records,
    _matrix,
    _pca,
    _quality_leakage,
    _quality_values,
    _safe_float,
    _top_loadings,
    _write_csv,
    _write_json,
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

QUALITY_DIAGNOSTICS = (
    "explored_rate",
    "success_rate",
    "mask_violation_rate",
    "collision_adjacent_rate",
    "safety_correction_rate",
)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-json", nargs="+", default=DEFAULT_TRAIN_INPUTS)
    parser.add_argument("--heldout-json", nargs="+", default=DEFAULT_HELDOUT_INPUTS)
    parser.add_argument(
        "--output-dir",
        default="paper_notes/marvel_opq_20260627_learned_trace_descriptor_frozen_g0",
    )
    parser.add_argument("--components", type=int, default=4)
    parser.add_argument("--min-axis-std", type=float, default=0.10)
    parser.add_argument("--min-abs-correlation", type=float, default=0.30)
    parser.add_argument("--min-hit-rate", type=float, default=0.55)
    parser.add_argument("--min-observed", type=int, default=8)
    parser.add_argument("--max-quality-leakage", type=float, default=0.50)
    parser.add_argument("--min-sources-for-axis", type=int, default=2)
    parser.add_argument("--no-residualize-quality", action="store_true")
    return parser


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else project_root() / value


def _matrix_from_feature_names(records: Sequence[Mapping[str, Any]], feature_names: Sequence[str]) -> np.ndarray:
    rows = []
    for record in records:
        trace = record["trace"]
        rows.append([_safe_float(trace.get(name)) for name in feature_names])
    return np.asarray(rows, dtype=float)


def _fit_standardizer(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.mean(matrix, axis=0)
    std = np.std(matrix, axis=0)
    std = np.where(std <= 1.0e-12, 1.0, std)
    return mean, std


def _apply_standardizer(matrix: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (matrix - mean) / std


def _quality_matrix(records: Sequence[Mapping[str, Any]], names: Sequence[str]) -> np.ndarray:
    rows = []
    for record in records:
        quality = record.get("quality") or {}
        rows.append([_safe_float(quality.get(name)) for name in names])
    return np.asarray(rows, dtype=float)


def _fit_quality_controls(records: Sequence[Mapping[str, Any]]) -> tuple[list[str], np.ndarray, np.ndarray]:
    raw = _quality_matrix(records, QUALITY_DIAGNOSTICS)
    keep = [idx for idx in range(raw.shape[1]) if float(np.std(raw[:, idx])) > 1.0e-12]
    names = [QUALITY_DIAGNOSTICS[idx] for idx in keep]
    if not keep:
        return [], np.zeros(0), np.ones(0)
    matrix = raw[:, keep]
    mean, std = _fit_standardizer(matrix)
    return names, mean, std


def _apply_quality_controls(
    records: Sequence[Mapping[str, Any]], names: Sequence[str], mean: np.ndarray, std: np.ndarray
) -> np.ndarray:
    if not names:
        return np.zeros((len(records), 0), dtype=float)
    matrix = _quality_matrix(records, names)
    return _apply_standardizer(matrix, mean, std)


def _fit_residualizer(features: np.ndarray, controls: np.ndarray) -> np.ndarray:
    if controls.size == 0 or controls.shape[1] == 0:
        return np.zeros((0, features.shape[1]), dtype=float)
    coef, *_ = np.linalg.lstsq(controls, features, rcond=None)
    return coef


def _apply_residualizer(features: np.ndarray, controls: np.ndarray, coef: np.ndarray) -> np.ndarray:
    if controls.size == 0 or controls.shape[1] == 0 or coef.size == 0:
        return features
    return features - controls @ coef


def _distribution(latent: np.ndarray, axis_idx: int) -> dict[str, float]:
    values = latent[:, axis_idx]
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def _audit_split(
    *,
    split_name: str,
    records: Sequence[Mapping[str, Any]],
    latent: np.ndarray,
    loadings: np.ndarray,
    feature_names: Sequence[str],
    explained: Sequence[float],
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    pairs = _candidate_pairs(records, latent)
    axis_audits: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    accepted_axes: list[str] = []
    for axis_idx in range(latent.shape[1]):
        candidate_summary, rows = _axis_controllability(
            pairs,
            axis_idx,
            min_abs_correlation=args.min_abs_correlation,
            min_hit_rate=args.min_hit_rate,
            min_observed=args.min_observed,
            min_sources=args.min_sources_for_axis,
        )
        for row in rows:
            row["split"] = split_name
        candidate_rows.extend(rows)
        leakage = _quality_leakage(records, latent, axis_idx)
        distribution = _distribution(latent, axis_idx)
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
        axis_name = f"latent_pc{axis_idx + 1}"
        if accepted:
            accepted_axes.append(axis_name)
        axis_audits.append(
            {
                "split": split_name,
                "axis": axis_name,
                "accepted": bool(accepted),
                "failure_reasons": reasons,
                "distribution": distribution,
                "explained_variance_ratio_from_train": float(explained[axis_idx]),
                "top_train_loadings": _top_loadings(loadings, feature_names, axis_idx),
                "best_candidate_feature": candidate_summary["feature"],
                "best_candidate_abs_correlation": candidate_summary["abs_correlation"],
                "best_directional_hit_rate": candidate_summary["directional_hit_rate"],
                "best_directional_observed": candidate_summary["directional_observed"],
                "consistent_sources": candidate_summary["consistent_sources"],
                "best_quality_diagnostic": leakage["best_quality_diagnostic"],
                "best_quality_abs_correlation": leakage["best_quality_abs_correlation"],
            }
        )
    return axis_audits, candidate_rows, accepted_axes


def _summary_row(split: str, records: Sequence[Mapping[str, Any]], pairs: int, axes: Sequence[str]) -> dict[str, Any]:
    return {
        "split": split,
        "record_count": len(records),
        "pair_count": pairs,
        "accepted_axis_count": len(axes),
        "accepted_axes": ";".join(axes),
        "preliminary_candidate_pass": len(axes) >= 3,
    }


def _markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        "# MARVEL Frozen Learned Trace Descriptor G0 Audit",
        "",
        f"Frozen G0 pass: `{payload['frozen_g0_pass']}`",
        f"Stable axes: `{', '.join(payload['stable_axes']) or 'none'}`",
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
        "## Split Summary",
        "",
        "| Split | Records | Pairs | Accepted axes | Preliminary pass |",
        "|---|---:|---:|---:|---|",
    ]
    for row in payload["split_summary"]:
        lines.append(
            "| {split} | {record_count} | {pair_count} | {accepted_axis_count} | `{preliminary_candidate_pass}` |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Accepted Axis Details",
            "",
            "| Split | Axis | Feature | Abs corr | Hit | Sources | Quality leak |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for axis in payload["axis_audits"]:
        if not bool(axis["accepted"]):
            continue
        lines.append(
            "| {split} | {axis} | {feature} | {corr:.4f} | {hit:.4f} | {sources} | {quality:.4f} |".format(
                split=axis["split"],
                axis=axis["axis"],
                feature=axis["best_candidate_feature"],
                corr=float(axis["best_candidate_abs_correlation"]),
                hit=float(axis["best_directional_hit_rate"]),
                sources=axis["consistent_sources"],
                quality=float(axis["best_quality_abs_correlation"]),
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
    root = project_root()
    output_dir = _resolve(args.output_dir)
    train_paths = [_resolve(path) for path in args.train_json]
    heldout_paths = [_resolve(path) for path in args.heldout_json]
    train_records = _load_records(train_paths)
    heldout_records = _load_records(heldout_paths)
    all_records = list(train_records) + list(heldout_records)

    train_raw, feature_names = _matrix(train_records, include_candidate_in_latent=False)
    heldout_raw = _matrix_from_feature_names(heldout_records, feature_names)
    all_raw = _matrix_from_feature_names(all_records, feature_names)

    feat_mean, feat_std = _fit_standardizer(train_raw)
    train_features = _apply_standardizer(train_raw, feat_mean, feat_std)
    heldout_features = _apply_standardizer(heldout_raw, feat_mean, feat_std)
    all_features = _apply_standardizer(all_raw, feat_mean, feat_std)

    quality_names: list[str] = []
    quality_mean = np.zeros(0)
    quality_std = np.ones(0)
    residual_coef = np.zeros((0, train_features.shape[1]), dtype=float)
    if not args.no_residualize_quality:
        quality_names, quality_mean, quality_std = _fit_quality_controls(train_records)
        train_controls = _apply_quality_controls(train_records, quality_names, quality_mean, quality_std)
        residual_coef = _fit_residualizer(train_features, train_controls)
        train_features = _apply_residualizer(train_features, train_controls, residual_coef)
        heldout_controls = _apply_quality_controls(heldout_records, quality_names, quality_mean, quality_std)
        all_controls = _apply_quality_controls(all_records, quality_names, quality_mean, quality_std)
        heldout_features = _apply_residualizer(heldout_features, heldout_controls, residual_coef)
        all_features = _apply_residualizer(all_features, all_controls, residual_coef)

    train_latent, loadings, explained = _pca(train_features, args.components)
    heldout_latent = heldout_features @ loadings.T
    all_latent = all_features @ loadings.T

    axis_audits: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    split_axes: dict[str, list[str]] = {}
    split_pairs: dict[str, int] = {}
    for split_name, records, latent in (
        ("train_fit", train_records, train_latent),
        ("heldout_frozen", heldout_records, heldout_latent),
        ("combined_frozen", all_records, all_latent),
    ):
        audits, rows, axes = _audit_split(
            split_name=split_name,
            records=records,
            latent=latent,
            loadings=loadings,
            feature_names=feature_names,
            explained=explained,
            args=args,
        )
        axis_audits.extend(audits)
        candidate_rows.extend(rows)
        split_axes[split_name] = axes
        split_pairs[split_name] = len(_candidate_pairs(records, latent))

    stable_axes = sorted(set(split_axes["train_fit"]) & set(split_axes["heldout_frozen"]) & set(split_axes["combined_frozen"]))
    frozen_g0_pass = len(stable_axes) >= 3
    decision = (
        "Frozen train projection preserves at least three candidate-controllable axes on heldout maps. "
        "This would justify a further repeated G0 confirmation, but still does not unlock OPQ training by itself."
        if frozen_g0_pass
        else "Frozen train projection does not preserve three candidate-controllable axes across heldout maps. "
        "Keep OPQ closed and treat learned trace descriptors as a stability failure boundary."
    )

    split_summary = [
        _summary_row("train_fit", train_records, split_pairs["train_fit"], split_axes["train_fit"]),
        _summary_row("heldout_frozen", heldout_records, split_pairs["heldout_frozen"], split_axes["heldout_frozen"]),
        _summary_row("combined_frozen", all_records, split_pairs["combined_frozen"], split_axes["combined_frozen"]),
    ]
    payload = {
        "schema": "md_qd_swarm_marvel_learned_trace_descriptor_frozen_g0_v0",
        "purpose": "frozen_train_projection_g0_audit_only",
        "train_json": [str(path) for path in train_paths],
        "heldout_json": [str(path) for path in heldout_paths],
        "training_started": False,
        "weak_gate_started": False,
        "official_rollouts_started_by_this_script": False,
        "paper_table_eligible": False,
        "include_candidate_in_latent": False,
        "residualize_quality": not args.no_residualize_quality,
        "quality_residualization_controls": quality_names,
        "feature_count": len(feature_names),
        "components": int(train_latent.shape[1]),
        "explained_variance_ratio_train": explained.tolist(),
        "split_summary": split_summary,
        "stable_axes": stable_axes,
        "frozen_g0_pass": bool(frozen_g0_pass),
        "axis_audits": axis_audits,
        "decision": decision,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "descriptor_trace_latent_frozen_g0_audit.json", payload)
    _write_csv(output_dir / "candidate_trace_latent_frozen_correlation.csv", candidate_rows)
    flat_axes = []
    for axis in axis_audits:
        flat_axes.append(
            {
                "split": axis["split"],
                "axis": axis["axis"],
                "accepted": axis["accepted"],
                "best_candidate_feature": axis["best_candidate_feature"],
                "best_candidate_abs_correlation": axis["best_candidate_abs_correlation"],
                "best_directional_hit_rate": axis["best_directional_hit_rate"],
                "best_directional_observed": axis["best_directional_observed"],
                "consistent_sources": axis["consistent_sources"],
                "best_quality_abs_correlation": axis["best_quality_abs_correlation"],
                "failure_reasons": ";".join(axis["failure_reasons"]),
            }
        )
    _write_csv(output_dir / "table_frozen_axis_summary.csv", flat_axes)
    _write_csv(output_dir / "table_frozen_split_summary.csv", split_summary)
    (output_dir / "descriptor_trace_latent_frozen_g0_audit.md").write_text(
        _markdown(payload), encoding="utf-8"
    )
    print(json.dumps(_jsonable(payload), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
