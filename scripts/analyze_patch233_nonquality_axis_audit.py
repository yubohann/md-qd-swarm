"""Patch233 non-quality behavior-axis audit.

This audit responds to the AutoQD-style descriptor collapse finding.  It uses
only real RL-policy VMAS rollout records and searches for a second archive axis
that is not just task quality and is not redundant with communication_load.

No policy is trained here, no analytic trajectory is used, and descriptor
targets are not fed into the actor.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_GLOBS = [
    "results/patch192_per_agent_gene_executor_smoke/patch219*_s23140*/evaluations.jsonl",
    "results/patch192_per_agent_gene_executor_smoke/patch220*_s23140*/evaluations.jsonl",
    "results/patch192_per_agent_gene_executor_smoke/patch221*_s23140*/evaluations.jsonl",
    "results/patch192_per_agent_gene_executor_smoke/patch222*_s23140*/evaluations.jsonl",
    "results/patch192_per_agent_gene_executor_smoke/patch223*_s23140*/evaluations.jsonl",
    "results/patch192_per_agent_gene_executor_smoke/patch224*_s23140*/evaluations.jsonl",
    "results/patch192_per_agent_gene_executor_smoke/patch225*_s23140*/evaluations.jsonl",
    "results/patch192_per_agent_gene_executor_smoke/patch226*_s23140*/evaluations.jsonl",
    "results/patch192_per_agent_gene_executor_smoke/patch227*_s23140*/evaluations.jsonl",
    "results/patch192_per_agent_gene_executor_smoke/patch228*_s23140*/evaluations.jsonl",
    "results/patch192_per_agent_gene_executor_smoke/patch229*_s23140*/evaluations.jsonl",
    "results/patch192_per_agent_gene_executor_smoke/patch230*_s23140*/evaluations.jsonl",
    "results/patch192_per_agent_gene_executor_smoke/patch231*_s23140*/evaluations.jsonl",
    "results/patch192_per_agent_gene_executor_smoke/patch232*_s23140*/evaluations.jsonl",
]

HARD_TASK_QUALITY_FEATURES = {
    "quality",
    "metrics.success_rate",
    "metrics.coverage_rate",
    "metrics.generalization_score",
    "metrics.episode_return",
    "metrics.vmas_targets_covered",
}

COMMUNICATION_FEATURES = {
    "descriptor.communication_load",
    "metrics.communication_load",
    "metrics.runtime_message_density",
    "metrics.communication_runtime_neighbor_count_mean",
}

DIRECT_DESCRIPTOR_FEATURES = {
    "descriptor.formation_compactness",
    "descriptor.search_dispersion",
    "descriptor.communication_load",
    "descriptor.path_aggressiveness",
    "metrics.formation_compactness",
    "metrics.search_dispersion",
    "metrics.communication_load",
    "metrics.path_aggressiveness",
    "metrics.formation_error",
    "metrics.runtime_message_density",
}


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-glob", action="append", default=None)
    parser.add_argument("--output-dir", default="paper_notes/patch233_nonquality_axis_audit_2026-06-23")
    parser.add_argument("--min-range", type=float, default=0.05)
    parser.add_argument("--min-gene-spearman", type=float, default=0.30)
    parser.add_argument("--max-quality-corr", type=float, default=0.55)
    parser.add_argument("--max-comm-corr", type=float, default=0.70)
    return parser


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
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


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        value = float(value)
        if math.isfinite(value):
            return value
    return default


def _quality(record: dict[str, Any]) -> float:
    if "quality" in record:
        return _safe_float(record["quality"])
    metrics = record.get("metrics") or {}
    return float(
        0.35 * _safe_float(metrics.get("success_rate"))
        + 0.25 * _safe_float(metrics.get("coverage_rate"))
        + 0.20 * _safe_float(metrics.get("search_dispersion"))
        + 0.20 * (1.0 - _safe_float(metrics.get("constraint_violation")))
    )


def _record_contract_ok(record: dict[str, Any]) -> bool:
    return (
        record.get("uses_rl_policy") is True
        and record.get("uses_analytic_trajectory") is False
        and record.get("uses_handwritten_controller") is False
        and record.get("policy_input_contains_descriptor_target") is False
    )


def _load_records(patterns: list[str]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rows: list[dict[str, Any]] = []
    seen_paths: set[Path] = set()
    matched_files = 0
    raw_records = 0
    rejected_records = 0
    for pattern in patterns:
        for path_text in sorted(glob.glob(str(ROOT / pattern))):
            path = Path(path_text)
            if path in seen_paths:
                continue
            seen_paths.add(path)
            matched_files += 1
            for index, record in enumerate(_read_jsonl(path)):
                raw_records += 1
                if not _record_contract_ok(record):
                    rejected_records += 1
                    continue
                item = dict(record)
                item["_source_path"] = str(path.relative_to(ROOT))
                item["_run_id"] = path.parent.name
                item["_row_index"] = index
                item["_quality"] = _quality(item)
                rows.append(item)
    return rows, {
        "matched_files": matched_files,
        "raw_records": raw_records,
        "contract_records": len(rows),
        "rejected_records": rejected_records,
    }


def _corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return 0.0
    value = float(np.corrcoef(x, y)[0, 1])
    return value if math.isfinite(value) else 0.0


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and values[order[j]] == values[order[i]]:
            j += 1
        rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = rank
        i = j
    return ranks


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    return _corr(_rankdata(np.asarray(x, dtype=float)), _rankdata(np.asarray(y, dtype=float)))


def _linear_r2(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < x.shape[1] + 2 or float(np.std(y)) <= 1e-12:
        return 0.0
    design = np.concatenate([x, np.ones((len(x), 1), dtype=float)], axis=1)
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    pred = design @ coef
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - float(np.mean(y))) ** 2))
    return float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0


def _collect_feature_map(records: list[dict[str, Any]]) -> dict[str, list[float]]:
    feature_map: dict[str, list[float]] = {"quality": []}
    for row in records:
        feature_map["quality"].append(_safe_float(row.get("_quality")))
        descriptor = row.get("descriptor") or {}
        for name, value in zip(descriptor.get("names") or [], descriptor.get("values") or []):
            feature_map.setdefault(f"descriptor.{name}", []).append(_safe_float(value))
        for key, value in (row.get("metrics") or {}).items():
            if isinstance(value, (int, float)) and value is not None:
                feature_map.setdefault(f"metrics.{key}", []).append(_safe_float(value))
        for key, value in (row.get("variance_dashboard") or {}).items():
            if isinstance(value, (int, float)) and value is not None:
                feature_map.setdefault(f"variance.{key}", []).append(_safe_float(value))
    n = len(records)
    return {
        key: values
        for key, values in feature_map.items()
        if len(values) == n and float(np.ptp(np.asarray(values, dtype=float))) > 1e-12
    }


def _gene_matrix(records: list[dict[str, Any]]) -> tuple[list[str], np.ndarray]:
    gene_names = list((records[0].get("gene") or {}).get("names") or []) if records else []
    genes = np.asarray([(row.get("gene") or {}).get("values") or [] for row in records], dtype=float)
    if genes.ndim != 2:
        genes = np.zeros((len(records), 0), dtype=float)
    return gene_names, genes


def _max_abs_spearman(feature_values: np.ndarray, feature_map: dict[str, list[float]], keys: set[str]) -> tuple[float, str, float]:
    best_abs = 0.0
    best_key = "-"
    best_value = 0.0
    for key in sorted(keys):
        if key not in feature_map:
            continue
        other = np.asarray(feature_map[key], dtype=float)
        value = _spearman(feature_values, other)
        if abs(value) > best_abs:
            best_abs = abs(value)
            best_key = key
            best_value = value
    return best_abs, best_key, best_value


def _summarize_axes(
    records: list[dict[str, Any]],
    *,
    min_range: float,
    min_gene_spearman: float,
    max_quality_corr: float,
    max_comm_corr: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    feature_map = _collect_feature_map(records)
    gene_names, genes = _gene_matrix(records)
    quality_keys = {key for key in HARD_TASK_QUALITY_FEATURES if key in feature_map}
    comm_keys = {key for key in COMMUNICATION_FEATURES if key in feature_map}
    rows: list[dict[str, Any]] = []
    corr_rows: list[dict[str, Any]] = []
    for feature, values in sorted(feature_map.items()):
        if feature == "quality":
            continue
        y = np.asarray(values, dtype=float)
        realized_range = float(np.ptp(y))
        per_gene = []
        for g_idx, gene_name in enumerate(gene_names):
            if g_idx >= genes.shape[1]:
                continue
            pearson = _corr(genes[:, g_idx], y)
            spearman = _spearman(genes[:, g_idx], y)
            per_gene.append((gene_name, pearson, spearman))
            corr_rows.append(
                {
                    "feature": feature,
                    "gene": gene_name,
                    "pearson": pearson,
                    "spearman": spearman,
                }
            )
        best_pearson = max(per_gene, key=lambda item: abs(item[1])) if per_gene else ("-", 0.0, 0.0)
        best_spearman = max(per_gene, key=lambda item: abs(item[2])) if per_gene else ("-", 0.0, 0.0)
        r2 = _linear_r2(genes, y) if genes.size else 0.0
        quality_corr_abs, quality_corr_key, quality_corr = _max_abs_spearman(y, feature_map, quality_keys)
        comm_corr_abs, comm_corr_key, comm_corr = _max_abs_spearman(y, feature_map, comm_keys - {feature})
        direct_descriptor = feature in DIRECT_DESCRIPTOR_FEATURES
        hard_quality_feature = feature in HARD_TASK_QUALITY_FEATURES
        hard_communication_feature = feature in COMMUNICATION_FEATURES
        range_ok = realized_range >= float(min_range)
        gene_ok = abs(float(best_spearman[2])) >= float(min_gene_spearman) or r2 >= float(min_gene_spearman) ** 2
        quality_clean = quality_corr_abs <= float(max_quality_corr) and not hard_quality_feature
        comm_independent = comm_corr_abs <= float(max_comm_corr) and not hard_communication_feature
        viable = bool(range_ok and gene_ok and quality_clean and comm_independent and not direct_descriptor)
        score = float(
            realized_range
            * max(abs(float(best_spearman[2])), math.sqrt(max(0.0, r2)))
            * max(0.0, 1.0 - quality_corr_abs)
            * max(0.0, 1.0 - comm_corr_abs)
        )
        reason = []
        if not range_ok:
            reason.append("range_too_small")
        if not gene_ok:
            reason.append("weak_gene_control")
        if not quality_clean:
            reason.append("quality_leak_or_task_axis")
        if not comm_independent:
            reason.append("communication_redundant")
        if direct_descriptor:
            reason.append("direct_existing_descriptor_or_alias")
        rows.append(
            {
                "feature": feature,
                "kind": feature.split(".", 1)[0],
                "direct_existing_descriptor": direct_descriptor,
                "hard_task_quality_feature": hard_quality_feature,
                "hard_communication_feature": hard_communication_feature,
                "realized_min": float(np.min(y)),
                "realized_max": float(np.max(y)),
                "realized_range": realized_range,
                "best_gene_pearson": best_pearson[0],
                "best_pearson": float(best_pearson[1]),
                "best_abs_pearson": abs(float(best_pearson[1])),
                "best_gene_spearman": best_spearman[0],
                "best_spearman": float(best_spearman[2]),
                "best_abs_spearman": abs(float(best_spearman[2])),
                "multigene_linear_r2": float(r2),
                "max_abs_quality_spearman": quality_corr_abs,
                "max_quality_spearman_feature": quality_corr_key,
                "quality_spearman": quality_corr,
                "max_abs_comm_spearman": comm_corr_abs,
                "max_comm_spearman_feature": comm_corr_key,
                "comm_spearman": comm_corr,
                "range_ok": range_ok,
                "gene_control_ok": gene_ok,
                "quality_clean": quality_clean,
                "comm_independent": comm_independent,
                "viable_second_axis": viable,
                "candidate_score": score,
                "rejection_reason": ",".join(reason) if reason else "passes_all_thresholds",
            }
        )
    rows.sort(
        key=lambda item: (
            not bool(item["viable_second_axis"]),
            bool(item["hard_task_quality_feature"]),
            bool(item["hard_communication_feature"]),
            bool(item["direct_existing_descriptor"]),
            -float(item["candidate_score"]),
            -float(item["realized_range"]),
        )
    )
    return rows, corr_rows


def _pca_audit(records: list[dict[str, Any]], selected_features: list[str]) -> dict[str, Any]:
    feature_map = _collect_feature_map(records)
    names = [name for name in selected_features if name in feature_map]
    if not names:
        return {"feature_names": [], "components": [], "effective_dims_90": 0}
    matrix = np.asarray([feature_map[name] for name in names], dtype=float).T
    mean = np.mean(matrix, axis=0)
    std = np.std(matrix, axis=0)
    std = np.where(std <= 1e-12, 1.0, std)
    matrix = (matrix - mean) / std
    _, singular_values, vt = np.linalg.svd(matrix, full_matrices=False)
    variance = singular_values ** 2
    total = float(np.sum(variance))
    explained = variance / total if total > 1e-12 else np.zeros_like(variance)
    cumulative = np.cumsum(explained)
    components = []
    for idx, ratio in enumerate(explained[: min(6, len(explained))]):
        loading = vt[idx]
        top = sorted(
            [
                {
                    "feature": names[j],
                    "loading": float(loading[j]),
                    "abs_loading": float(abs(loading[j])),
                }
                for j in range(len(names))
            ],
            key=lambda item: item["abs_loading"],
            reverse=True,
        )[:6]
        components.append(
            {
                "pc": int(idx + 1),
                "explained_variance_ratio": float(ratio),
                "cumulative_variance_ratio": float(cumulative[idx]),
                "top_loadings": top,
            }
        )
    return {
        "feature_names": names,
        "components": components,
        "effective_dims_90": int(np.searchsorted(cumulative, 0.90) + 1) if len(cumulative) else 0,
    }


def _markdown(contract: dict[str, int], rows: list[dict[str, Any]], pca: dict[str, Any]) -> str:
    viable = [row for row in rows if row["viable_second_axis"]]
    clean_near = [
        row
        for row in rows
        if (not row["hard_task_quality_feature"] and not row["hard_communication_feature"])
    ][:12]
    lines = [
        "# Patch233 Non-quality behavior-axis audit",
        "",
        "This audit reads only real VMAS RL-policy rollout records. It does not train a policy.",
        "",
        "## Contract",
        "",
        "```text",
        f"matched_files = {contract['matched_files']}",
        f"raw_records = {contract['raw_records']}",
        f"contract_records = {contract['contract_records']}",
        f"rejected_records = {contract['rejected_records']}",
        "required: uses_rl_policy=true, uses_analytic_trajectory=false, uses_handwritten_controller=false, policy_input_contains_descriptor_target=false",
        "```",
        "",
        "## Viable clean second-axis candidates",
        "",
        "| Feature | Range | Best gene | Spearman | R2 | Quality corr | Comm corr | Score |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    if viable:
        for row in viable[:12]:
            lines.append(
                "| {feature} | {realized_range:.4f} | {best_gene_spearman} | {best_spearman:.4f} | "
                "{multigene_linear_r2:.4f} | {max_abs_quality_spearman:.4f} | {max_abs_comm_spearman:.4f} | "
                "{candidate_score:.4f} |".format(**row)
            )
    else:
        lines.append("| none | 0 | - | 0 | 0 | 0 | 0 | 0 |")
    lines.extend(
        [
            "",
            "## Best non-hard-task / non-communication near misses",
            "",
            "| Feature | Range | Best gene | Spearman | Quality corr | Comm corr | Rejection |",
            "|---|---:|---|---:|---:|---:|---|",
        ]
    )
    for row in clean_near:
        lines.append(
            "| {feature} | {realized_range:.4f} | {best_gene_spearman} | {best_spearman:.4f} | "
            "{max_abs_quality_spearman:.4f} | {max_abs_comm_spearman:.4f} | {rejection_reason} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Behavior PCA over candidate telemetry",
            "",
            f"Effective dims for 90% variance: `{pca.get('effective_dims_90', 0)}`.",
            "",
            "| PC | Explained | Cumulative | Top loading |",
            "|---:|---:|---:|---|",
        ]
    )
    for component in pca.get("components", []):
        top = (component.get("top_loadings") or [{}])[0]
        lines.append(
            "| {pc} | {explained_variance_ratio:.4f} | {cumulative_variance_ratio:.4f} | {feature} ({loading:.4f}) |".format(
                pc=component["pc"],
                explained_variance_ratio=component["explained_variance_ratio"],
                cumulative_variance_ratio=component["cumulative_variance_ratio"],
                feature=top.get("feature", "-"),
                loading=top.get("loading", 0.0),
            )
        )
    decision = (
        "A clean second non-quality axis exists; test comm x the top candidate in the runner."
        if viable
        else "No clean second non-quality axis passes the gate; do not use coverage/targets as a diversity axis and do not escalate VMAS to 3D from this branch."
    )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            "```text",
            decision,
            "Coverage/targets remain task-quality evidence, not archive diversity axes.",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    args = build_argparser().parse_args()
    patterns = args.input_glob or DEFAULT_GLOBS
    records, contract = _load_records(patterns)
    if not records:
        raise RuntimeError("no contract-valid real RL records matched Patch233 input globs")
    axis_rows, corr_rows = _summarize_axes(
        records,
        min_range=float(args.min_range),
        min_gene_spearman=float(args.min_gene_spearman),
        max_quality_corr=float(args.max_quality_corr),
        max_comm_corr=float(args.max_comm_corr),
    )
    pca_features = [
        row["feature"]
        for row in axis_rows
        if not row["hard_task_quality_feature"]
        and not row["hard_communication_feature"]
        and row["feature"] not in DIRECT_DESCRIPTOR_FEATURES
    ][:12]
    pca = _pca_audit(records, pca_features)
    output_dir = ROOT / str(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "md_qd_swarm_patch233_nonquality_axis_audit_v1",
        "input_patterns": patterns,
        "thresholds": {
            "min_range": float(args.min_range),
            "min_gene_spearman": float(args.min_gene_spearman),
            "max_quality_corr": float(args.max_quality_corr),
            "max_comm_corr": float(args.max_comm_corr),
        },
        "contract": contract,
        "hard_task_quality_features": sorted(HARD_TASK_QUALITY_FEATURES),
        "communication_features": sorted(COMMUNICATION_FEATURES),
        "axis_summary": axis_rows,
        "gene_feature_correlations": corr_rows,
        "candidate_pca": pca,
        "viable_second_axis_count": int(sum(1 for row in axis_rows if row["viable_second_axis"])),
    }
    _write_json(output_dir / "patch233_nonquality_axis_audit.json", payload)
    _write_csv(output_dir / "axis_summary.csv", axis_rows)
    _write_csv(output_dir / "gene_feature_correlations.csv", corr_rows)
    pca_rows = []
    for component in pca.get("components", []):
        for loading in component.get("top_loadings", []):
            pca_rows.append(
                {
                    "pc": component["pc"],
                    "explained_variance_ratio": component["explained_variance_ratio"],
                    "cumulative_variance_ratio": component["cumulative_variance_ratio"],
                    **loading,
                }
            )
    _write_csv(output_dir / "candidate_pca_top_loadings.csv", pca_rows)
    report = _markdown(contract, axis_rows, pca)
    (output_dir / "patch233_nonquality_axis_audit.md").write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
