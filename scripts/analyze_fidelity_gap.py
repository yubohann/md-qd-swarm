"""Analyze local-to-official fidelity gaps for MD-QD-Swarm promotion modes.

The paper should not treat a local QD score as interchangeable with official
SAREnv performance. This script turns that mismatch into auditable evidence:
ranking shifts, narrow-to-expanded bridge retention, and local-quality to
official-likelihood correlations.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

from mdqd.io import read_json, write_json


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--narrow-summary",
        default="paper_notes/patch14_clean_combined_official_bridge/sarenv_official_bridge_multiseed_summary.json",
    )
    parser.add_argument(
        "--expanded-summary",
        default="paper_notes/patch15_expanded_official_bridge/sarenv_official_bridge_multiseed_summary.json",
    )
    parser.add_argument(
        "--robust-summary",
        default="paper_notes/patch16_expanded_official_bridge/sarenv_official_bridge_multiseed_summary.json",
    )
    parser.add_argument("--output-dir", default="paper_notes/fidelity_gap_analysis")
    parser.add_argument("--figure-dir", default="figures/fidelity_gap_analysis")
    parser.add_argument(
        "--feedback-generation-summary",
        default="figures/patch20_feedback_generation/patch20_feedback_generation.json",
        help="Optional Patch20-style summary used to audit archive compression under high-fidelity feedback.",
    )
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _scenario_rows(summary: dict[str, Any], scenario: str) -> list[dict[str, Any]]:
    rows = []
    aggregates = list(summary.get("aggregates") or [])
    ranked = sorted(
        aggregates,
        key=lambda row: float(row.get("best_candidate_likelihood_mean", 0.0)),
        reverse=True,
    )
    rank_by_selection = {str(row.get("selection")): idx + 1 for idx, row in enumerate(ranked)}
    for row in aggregates:
        selection = str(row.get("selection"))
        rows.append(
            {
                "scenario": scenario,
                "selection": selection,
                "rank": rank_by_selection.get(selection, 0),
                "run_count": int(row.get("run_count", 0)),
                "best_likelihood": float(row.get("best_candidate_likelihood_mean", 0.0)),
                "best_likelihood_stdev": float(row.get("best_candidate_likelihood_stdev", 0.0)),
                "mean_likelihood": float(row.get("mean_candidate_likelihood_mean", 0.0)),
                "best_victims": float(row.get("best_candidate_victim_found_mean", 0.0)),
                "mean_victims": float(row.get("mean_candidate_victim_found_mean", 0.0)),
                "best_area_km2": float(row.get("best_candidate_area_km2_mean", 0.0)),
                "mean_area_km2": float(row.get("mean_candidate_area_km2_mean", 0.0)),
                "mean_source_quality": float(row.get("mean_source_quality_mean", 0.0)),
            }
        )
    return rows


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    dx = [x - mx for x in xs]
    dy = [y - my for y in ys]
    denom = math.sqrt(sum(x * x for x in dx) * sum(y * y for y in dy))
    if denom <= 1e-12:
        return None
    return sum(x * y for x, y in zip(dx, dy)) / denom


def _run_correlations(summary: dict[str, Any], scenario: str) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, list[float]]] = {}
    for run in summary.get("runs") or []:
        selection = str(run.get("selection", "unknown"))
        bucket = grouped.setdefault(selection, {"source_quality": [], "best_likelihood": [], "mean_likelihood": []})
        bucket["source_quality"].append(float(run.get("mean_source_quality", 0.0)))
        bucket["best_likelihood"].append(float(run.get("best_candidate_likelihood", 0.0)))
        bucket["mean_likelihood"].append(float(run.get("mean_candidate_likelihood", 0.0)))
    rows = []
    for selection, values in sorted(grouped.items()):
        rows.append(
            {
                "scenario": scenario,
                "selection": selection,
                "run_count": len(values["source_quality"]),
                "corr_source_quality_best_likelihood": _pearson(values["source_quality"], values["best_likelihood"]),
                "corr_source_quality_mean_likelihood": _pearson(values["source_quality"], values["mean_likelihood"]),
            }
        )
    return rows


def _comparison_rows(rows: list[dict[str, Any]], narrow: str, expanded: str) -> list[dict[str, Any]]:
    by_key = {(row["scenario"], row["selection"]): row for row in rows}
    selections = sorted(
        {
            selection
            for scenario, selection in by_key
            if scenario in {narrow, expanded}
            and (narrow, selection) in by_key
            and (expanded, selection) in by_key
        }
    )
    comparisons = []
    for selection in selections:
        a = by_key[(narrow, selection)]
        b = by_key[(expanded, selection)]
        narrow_best = float(a["best_likelihood"])
        expanded_best = float(b["best_likelihood"])
        retention = expanded_best / narrow_best if narrow_best > 0 else 0.0
        comparisons.append(
            {
                "selection": selection,
                "from_scenario": narrow,
                "to_scenario": expanded,
                "narrow_rank": int(a["rank"]),
                "expanded_rank": int(b["rank"]),
                "rank_shift": int(b["rank"]) - int(a["rank"]),
                "narrow_best_likelihood": narrow_best,
                "expanded_best_likelihood": expanded_best,
                "absolute_drop": expanded_best - narrow_best,
                "retention_ratio": retention,
                "victim_drop": float(b["best_victims"]) - float(a["best_victims"]),
                "area_drop": float(b["best_area_km2"]) - float(a["best_area_km2"]),
            }
        )
    return sorted(comparisons, key=lambda row: float(row["retention_ratio"]), reverse=True)


def _archive_entropy_proxy_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Build entropy/regret proxies from aggregate archive statistics.

    The Patch20 artifact stores occupied-cell counts and coverage, not per-cell
    visitation masses. We therefore report a conservative proxy: the entropy
    upper bound under a uniform distribution over occupied cells. This is enough
    to audit repertoire compression without pretending to know the full `p_c`.
    """

    aggregates = list(summary.get("run_aggregates") or [])
    quality_by_evaluator = {
        str(row.get("evaluator")): row
        for row in aggregates
        if str(row.get("mode")) == "quality"
    }
    rows: list[dict[str, Any]] = []
    for row in aggregates:
        evaluator = str(row.get("evaluator", "unknown"))
        mode = str(row.get("mode", "unknown"))
        cell_count = float(row.get("archive_cell_count_mean", 0.0))
        coverage = float(row.get("archive_coverage_mean", row.get("archive_coverage", 0.0)) or 0.0)
        if coverage <= 0.0 and cell_count > 0.0:
            # The current aggregate artifact omits coverage means, but run rows
            # show a 6^4 grid. Keep the inference explicit in the report.
            inferred_capacity = 1296.0
            coverage = cell_count / inferred_capacity
        else:
            inferred_capacity = cell_count / coverage if coverage > 0.0 else 0.0
        entropy_upper = math.log(max(1.0, cell_count))
        entropy_capacity_fraction = (
            entropy_upper / math.log(max(2.0, inferred_capacity)) if inferred_capacity > 1.0 else 0.0
        )
        quality = quality_by_evaluator.get(evaluator, {})
        quality_cells = float(quality.get("archive_cell_count_mean", cell_count))
        quality_qd = float(quality.get("qd_score_mean", row.get("qd_score_mean", 0.0)))
        rows.append(
            {
                "evaluator": evaluator,
                "mode": mode,
                "run_count": int(row.get("run_count", 0)),
                "archive_cell_count_mean": cell_count,
                "archive_cell_count_stdev": float(row.get("archive_cell_count_stdev", 0.0)),
                "archive_coverage_proxy": coverage,
                "entropy_upper_bound": entropy_upper,
                "entropy_capacity_fraction": entropy_capacity_fraction,
                "coverage_regret_proxy_vs_quality": max(0.0, quality_cells - cell_count),
                "qd_regret_proxy_vs_quality": max(0.0, quality_qd - float(row.get("qd_score_mean", 0.0))),
            }
        )
    return sorted(rows, key=lambda item: (item["evaluator"], item["mode"]))


def _write_csv(rows: list[dict[str, Any]], path: Path, fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def _bar_svg(rows: list[dict[str, Any]], path: Path, title: str) -> None:
    width = 980
    height = 420
    left = 165
    right = 45
    top = 58
    bottom = 70
    chart_w = width - left - right
    chart_h = height - top - bottom
    values = [float(row.get("retention_ratio", 0.0)) for row in rows]
    max_value = max(values + [1.0])
    gap = chart_h / max(1, len(rows))
    bar_h = gap * 0.56
    colors = {
        "official_prior": "#2364aa",
        "robust_evidence": "#2a9d8f",
        "evidence": "#e76f51",
        "hybrid": "#b7791f",
        "quality": "#6b7280",
    }
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{left}" y="34" font-family="Arial, sans-serif" font-size="22" font-weight="700" fill="#111827">{title}</text>',
    ]
    for i in range(6):
        x = left + chart_w * i / 5
        value = max_value * i / 5
        lines.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + chart_h}" stroke="#e5e7eb"/>')
        lines.append(
            f'<text x="{x:.1f}" y="{top + chart_h + 24}" font-family="Arial, sans-serif" '
            f'font-size="12" text-anchor="middle" fill="#4b5563">{value:.2f}</text>'
        )
    for idx, row in enumerate(rows):
        selection = str(row.get("selection"))
        value = float(row.get("retention_ratio", 0.0))
        y = top + idx * gap + (gap - bar_h) / 2
        w = chart_w * value / max_value
        lines.append(
            f'<text x="{left - 12}" y="{y + bar_h / 2 + 5:.1f}" font-family="Arial, sans-serif" '
            f'font-size="14" text-anchor="end" fill="#111827">{selection}</text>'
        )
        lines.append(
            f'<rect x="{left}" y="{y:.1f}" width="{w:.1f}" height="{bar_h:.1f}" rx="4" '
            f'fill="{colors.get(selection, "#607d8b")}"/>'
        )
        lines.append(
            f'<text x="{left + w + 8:.1f}" y="{y + bar_h / 2 + 5:.1f}" '
            f'font-family="Arial, sans-serif" font-size="13" fill="#111827">{value:.3f}</text>'
        )
    lines.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _fmt(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# Fidelity Gap Analysis",
        "",
        "This analysis quantifies the mismatch between local MD-QD evidence and official SAREnv bridge performance.",
        "It supports a descriptor-calibrated multi-fidelity formulation rather than a plain QD/RL-wrapper claim.",
        "",
        "## Scenario Rows",
        "",
        "| Scenario | Selection | Rank | Best likelihood | Mean likelihood | Best victims | Best area km2 | Mean source quality |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(report["scenario_rows"], key=lambda item: (item["scenario"], item["rank"])):
        lines.append(
            f"| {row['scenario']} | {row['selection']} | {row['rank']} | "
            f"{float(row['best_likelihood']):.6f} +/- {float(row['best_likelihood_stdev']):.6f} | "
            f"{float(row['mean_likelihood']):.6f} | "
            f"{float(row['best_victims']):.4f} | "
            f"{float(row['best_area_km2']):.4f} | "
            f"{float(row['mean_source_quality']):.4f} |"
        )
    lines.extend(
        [
            "",
            "## Narrow-To-Expanded Retention",
            "",
            "| Selection | From | To | Rank shift | Retention ratio | Likelihood drop | Victim drop | Area drop |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in report["narrow_to_expanded"]:
        lines.append(
            f"| {row['selection']} | {row['from_scenario']} | {row['to_scenario']} | "
            f"{row['rank_shift']} | {float(row['retention_ratio']):.4f} | "
            f"{float(row['absolute_drop']):.6f} | {float(row['victim_drop']):.4f} | "
            f"{float(row['area_drop']):.4f} |"
        )
    lines.extend(
        [
            "",
            "## Local-Official Correlation",
            "",
            "| Scenario | Selection | Runs | corr(source quality, best likelihood) | corr(source quality, mean likelihood) |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in sorted(report["correlations"], key=lambda item: (item["scenario"], item["selection"])):
        lines.append(
            f"| {row['scenario']} | {row['selection']} | {row['run_count']} | "
            f"{_fmt(row['corr_source_quality_best_likelihood'])} | "
            f"{_fmt(row['corr_source_quality_mean_likelihood'])} |"
        )
    entropy_rows = report.get("archive_entropy_proxy") or []
    if entropy_rows:
        lines.extend(
            [
                "",
                "## Archive Entropy / Regret Proxy",
                "",
                "Patch20 stores occupied-cell counts, not full per-cell selection masses. The entropy value below is therefore a uniform upper bound, used only as a compression diagnostic.",
                "",
                "| Evaluator | Mode | Runs | Cells | Coverage proxy | H upper | H/capacity | Coverage regret proxy | QD regret proxy |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in entropy_rows:
            lines.append(
                f"| {row['evaluator']} | {row['mode']} | {row['run_count']} | "
                f"{float(row['archive_cell_count_mean']):.2f} +/- {float(row['archive_cell_count_stdev']):.2f} | "
                f"{float(row['archive_coverage_proxy']):.4f} | "
                f"{float(row['entropy_upper_bound']):.4f} | "
                f"{float(row['entropy_capacity_fraction']):.4f} | "
                f"{float(row['coverage_regret_proxy_vs_quality']):.2f} | "
                f"{float(row['qd_regret_proxy_vs_quality']):.4f} |"
            )
    lines.extend(
        [
            "",
            "## Method Implication",
            "",
            "The current data says the novelty should be framed as descriptor-conditioned multi-fidelity QD, not as generic MAP-Elites plus RL.",
            "Patch14 evidence is strong on the narrow bridge but loses rank on the expanded bridge; Patch16 robust evidence improves the expanded result but still trails official-prior selection.",
            "Patch20 shows why the Safe Feedback Principle is needed: high-fidelity feedback should calibrate promotion and archive-aware budget allocation, not globally dominate offspring generation.",
            "Therefore the next algorithmic patch should estimate descriptor-conditioned fidelity gaps and use them to reduce high-fidelity archive regret while preserving QD archive diversity.",
            "",
            "Generated files:",
            "",
            "- `fidelity_gap_analysis.json`",
            "- `scenario_rows.csv`",
            "- `narrow_to_expanded.csv`",
            "- `local_official_correlations.csv`",
            "- `archive_entropy_proxy.csv`",
            "- `figures/fidelity_gap_analysis/narrow_to_expanded_retention.svg`",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    output_dir = root / args.output_dir
    figure_dir = root / args.figure_dir

    narrow = read_json(root / args.narrow_summary)
    expanded = read_json(root / args.expanded_summary)
    robust = read_json(root / args.robust_summary)
    feedback_summary_path = root / args.feedback_generation_summary
    feedback_summary = read_json(feedback_summary_path) if feedback_summary_path.exists() else {}

    scenario_rows = (
        _scenario_rows(narrow, "patch14_narrow")
        + _scenario_rows(expanded, "patch15_expanded")
        + _scenario_rows(robust, "patch16_expanded_with_robust")
    )
    correlations = (
        _run_correlations(narrow, "patch14_narrow")
        + _run_correlations(expanded, "patch15_expanded")
        + _run_correlations(robust, "patch16_expanded_with_robust")
    )
    narrow_to_expanded = _comparison_rows(scenario_rows, "patch14_narrow", "patch15_expanded")
    robust_comparison = _comparison_rows(scenario_rows, "patch14_narrow", "patch16_expanded_with_robust")
    archive_entropy_proxy = _archive_entropy_proxy_rows(feedback_summary) if feedback_summary else []

    report = {
        "schema": "md_qd_swarm_fidelity_gap_analysis_v2",
        "inputs": {
            "narrow_summary": str(root / args.narrow_summary),
            "expanded_summary": str(root / args.expanded_summary),
            "robust_summary": str(root / args.robust_summary),
            "feedback_generation_summary": str(feedback_summary_path),
        },
        "scenario_rows": scenario_rows,
        "correlations": correlations,
        "narrow_to_expanded": narrow_to_expanded,
        "narrow_to_robust_expanded": robust_comparison,
        "archive_entropy_proxy": archive_entropy_proxy,
        "interpretation": [
            "Patch14 evidence improves the narrow official bridge but is not distribution robust.",
            "Patch16 robust evidence improves expanded evidence and nearly matches official_prior, but does not beat it.",
            "Patch20 official-feedback generation compresses archive coverage, supporting the Safe Feedback Principle.",
            "The paper contribution should become descriptor-conditioned multi-fidelity QD: estimate descriptor-cell gaps and reduce high-fidelity archive regret under budget.",
        ],
    }
    write_json(output_dir / "fidelity_gap_analysis.json", report)
    _write_csv(
        scenario_rows,
        output_dir / "scenario_rows.csv",
        [
            "scenario",
            "selection",
            "rank",
            "run_count",
            "best_likelihood",
            "best_likelihood_stdev",
            "mean_likelihood",
            "best_victims",
            "mean_victims",
            "best_area_km2",
            "mean_area_km2",
            "mean_source_quality",
        ],
    )
    _write_csv(
        narrow_to_expanded,
        output_dir / "narrow_to_expanded.csv",
        [
            "selection",
            "from_scenario",
            "to_scenario",
            "narrow_rank",
            "expanded_rank",
            "rank_shift",
            "narrow_best_likelihood",
            "expanded_best_likelihood",
            "absolute_drop",
            "retention_ratio",
            "victim_drop",
            "area_drop",
        ],
    )
    _write_csv(
        correlations,
        output_dir / "local_official_correlations.csv",
        [
            "scenario",
            "selection",
            "run_count",
            "corr_source_quality_best_likelihood",
            "corr_source_quality_mean_likelihood",
        ],
    )
    _write_csv(
        archive_entropy_proxy,
        output_dir / "archive_entropy_proxy.csv",
        [
            "evaluator",
            "mode",
            "run_count",
            "archive_cell_count_mean",
            "archive_cell_count_stdev",
            "archive_coverage_proxy",
            "entropy_upper_bound",
            "entropy_capacity_fraction",
            "coverage_regret_proxy_vs_quality",
            "qd_regret_proxy_vs_quality",
        ],
    )
    _bar_svg(narrow_to_expanded, figure_dir / "narrow_to_expanded_retention.svg", "Narrow-to-Expanded Official Bridge Retention")
    _write_markdown(report, output_dir / "fidelity_gap_analysis.md")
    print({"output_dir": str(output_dir), "figure_dir": str(figure_dir), "rows": len(scenario_rows)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
