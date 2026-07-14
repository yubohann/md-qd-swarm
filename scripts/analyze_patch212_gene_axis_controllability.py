"""Patch212 gene-to-behavior axis controllability audit.

This audit searches for realized behavior axes that are actually controlled by
the gene-conditioned RL executor. It uses only real RL rollout evaluation
records and refuses mixed/non-RL records.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_GLOBS = [
    "results/patch192_per_agent_gene_executor_smoke/patch195_component_novelty_b72_s23140[1-3]/evaluations.jsonl",
    "results/patch192_per_agent_gene_executor_smoke/patch201_archive_cell_novelty_b72_s23140[1-3]/evaluations.jsonl",
    "results/patch192_per_agent_gene_executor_smoke/patch202_patch195_fixed_b72_10seed_s2314*/evaluations.jsonl",
    "results/patch192_per_agent_gene_executor_smoke/patch209_2d_compactcomm_dw0p30_n0p07_b72_s23140[1-3]/evaluations.jsonl",
    "results/patch192_per_agent_gene_executor_smoke/patch210_2d_compactcomm_best10_b72_s2314*/evaluations.jsonl",
    "results/patch192_per_agent_gene_executor_smoke/patch211_compact_control_*_b72_s23140[1-3]/evaluations.jsonl",
]

TASK_QUALITY_KEYS = {
    "metrics.success_rate",
    "metrics.coverage_rate",
    "metrics.generalization_score",
    "metrics.episode_return",
    "metrics.vmas_targets_covered",
}


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-glob", action="append", default=None)
    parser.add_argument("--output-dir", default="paper_notes/patch212_gene_axis_controllability_2026-06-23")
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


def _load_records(patterns: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for pattern in patterns:
        for path_text in sorted(glob.glob(str(ROOT / pattern))):
            path = Path(path_text)
            for index, record in enumerate(_read_jsonl(path)):
                item = dict(record)
                item["_source_path"] = str(path)
                item["_run_id"] = path.parent.name
                item["_row_index"] = index
                rows.append(item)
    return rows


def _audit_contract(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "records": int(len(records)),
        "uses_rl_policy_true": int(sum(1 for row in records if row.get("uses_rl_policy") is True)),
        "uses_analytic_trajectory_false": int(sum(1 for row in records if row.get("uses_analytic_trajectory") is False)),
        "uses_handwritten_controller_false": int(sum(1 for row in records if row.get("uses_handwritten_controller") is False)),
        "policy_input_excludes_descriptor_target": int(
            sum(1 for row in records if row.get("policy_input_contains_descriptor_target") is False)
        ),
    }


def _corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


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


def _collect_features(records: list[dict[str, Any]]) -> tuple[list[str], np.ndarray, list[str], np.ndarray]:
    gene_names = list((records[0].get("gene") or {}).get("names") or [])
    genes = np.asarray([(row.get("gene") or {}).get("values") or [] for row in records], dtype=float)
    feature_map: dict[str, list[float]] = {}
    for row in records:
        descriptor = row.get("descriptor") or {}
        for name, value in zip(descriptor.get("names") or [], descriptor.get("values") or []):
            feature_map.setdefault(f"descriptor.{name}", []).append(float(value))
        for key, value in (row.get("metrics") or {}).items():
            if isinstance(value, (int, float)):
                feature_map.setdefault(f"metrics.{key}", []).append(float(value))
        for key, value in (row.get("variance_dashboard") or {}).items():
            if isinstance(value, (int, float)) and value is not None:
                feature_map.setdefault(f"variance.{key}", []).append(float(value))
    names = []
    columns = []
    n = len(records)
    for name, values in sorted(feature_map.items()):
        if len(values) == n:
            arr = np.asarray(values, dtype=float)
            if float(np.ptp(arr)) > 1e-12:
                names.append(name)
                columns.append(arr)
    return gene_names, genes, names, np.asarray(columns, dtype=float).T if columns else np.zeros((n, 0), dtype=float)


def _summarize(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    gene_names, genes, feature_names, features = _collect_features(records)
    rows = []
    corr_rows = []
    for idx, feature_name in enumerate(feature_names):
        y = features[:, idx]
        per_gene = []
        for g_idx, gene_name in enumerate(gene_names):
            pearson = _corr(genes[:, g_idx], y)
            spearman = _spearman(genes[:, g_idx], y)
            per_gene.append((gene_name, pearson, spearman))
            corr_rows.append(
                {
                    "feature": feature_name,
                    "gene": gene_name,
                    "pearson": pearson,
                    "spearman": spearman,
                }
            )
        best = max(per_gene, key=lambda item: abs(item[1])) if per_gene else ("-", 0.0, 0.0)
        best_s = max(per_gene, key=lambda item: abs(item[2])) if per_gene else ("-", 0.0, 0.0)
        r2 = _linear_r2(genes, y)
        realized_range = float(np.ptp(y))
        rows.append(
            {
                "feature": feature_name,
                "kind": feature_name.split(".", 1)[0],
                "task_quality_leak": feature_name in TASK_QUALITY_KEYS,
                "realized_min": float(np.min(y)),
                "realized_max": float(np.max(y)),
                "realized_range": realized_range,
                "best_gene_pearson": best[0],
                "best_abs_pearson": abs(float(best[1])),
                "best_pearson": float(best[1]),
                "best_gene_spearman": best_s[0],
                "best_abs_spearman": abs(float(best_s[2])),
                "best_spearman": float(best_s[2]),
                "multigene_linear_r2": r2,
                "controllability_score": float(max(abs(best[1]), abs(best_s[2])) * realized_range),
            }
        )
    rows.sort(
        key=lambda item: (
            bool(item["task_quality_leak"]),
            -float(item["controllability_score"]),
            -float(item["multigene_linear_r2"]),
        )
    )
    return rows, corr_rows


def _markdown(contract: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    non_quality = [row for row in rows if not row["task_quality_leak"]]
    quality = [row for row in rows if row["task_quality_leak"]]
    lines = [
        "# Patch212 Gene-axis controllability audit",
        "",
        "This audit uses only real RL rollout evaluation records.",
        "",
        "## Contract",
        "",
        "```text",
        f"records = {contract['records']}",
        f"uses_rl_policy_true = {contract['uses_rl_policy_true']}",
        f"uses_analytic_trajectory_false = {contract['uses_analytic_trajectory_false']}",
        f"uses_handwritten_controller_false = {contract['uses_handwritten_controller_false']}",
        f"policy_input_excludes_descriptor_target = {contract['policy_input_excludes_descriptor_target']}",
        "```",
        "",
        "## Top non-quality axes",
        "",
        "| Feature | Best gene | Pearson | Spearman | Range | R2 | Score |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in non_quality[:16]:
        lines.append(
            "| {feature} | {best_gene_pearson} | {best_pearson:.4f} | {best_spearman:.4f} | "
            "{realized_range:.4f} | {multigene_linear_r2:.4f} | {controllability_score:.4f} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Quality-linked axes",
            "",
            "| Feature | Best gene | Pearson | Spearman | Range | R2 | Score |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in quality[:8]:
        lines.append(
            "| {feature} | {best_gene_pearson} | {best_pearson:.4f} | {best_spearman:.4f} | "
            "{realized_range:.4f} | {multigene_linear_r2:.4f} | {controllability_score:.4f} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Decision rule",
            "",
            "```text",
            "Prefer a descriptor axis only if it has high gene controllability, enough realized range, and is not just task quality.",
            "If only communication_load is strongly controllable, the next fix should change the executor/gene mechanics, not the archive grid.",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    args = build_argparser().parse_args()
    patterns = args.input_glob or DEFAULT_GLOBS
    records = _load_records(patterns)
    if not records:
        raise RuntimeError("no records matched Patch212 input globs")
    contract = _audit_contract(records)
    if not (
        contract["records"]
        == contract["uses_rl_policy_true"]
        == contract["uses_analytic_trajectory_false"]
        == contract["uses_handwritten_controller_false"]
        == contract["policy_input_excludes_descriptor_target"]
    ):
        raise RuntimeError(f"contract failed; refusing axis audit over mixed/non-RL records: {contract}")
    rows, corr_rows = _summarize(records)
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "md_qd_swarm_patch212_gene_axis_controllability_v1",
        "input_patterns": patterns,
        "contract": contract,
        "axis_summary": rows,
        "gene_feature_correlations": corr_rows,
    }
    _write_json(output_dir / "patch212_gene_axis_controllability.json", payload)
    _write_csv(output_dir / "axis_summary.csv", rows)
    _write_csv(output_dir / "gene_feature_correlations.csv", corr_rows)
    report = _markdown(contract, rows)
    (output_dir / "patch212_gene_axis_controllability.md").write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
