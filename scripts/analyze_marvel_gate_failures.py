"""Audit repeated MARVEL Gate-1 failures.

The script compares multiple MARVEL matrix summaries and inspects the
underlying evaluation records. It is intentionally diagnostic: when the weak
gate fails, it explains whether the failure is mainly quality loss, cell
collapse, target landing error, or source/operator degradation.
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from mdqd.io import read_json, read_jsonl, write_json


DEFAULT_SUMMARIES = [
    (
        "patch354_original",
        "paper_notes/patch354_marvel_gate1_b48/marvel_matrix_summary.json",
    ),
    (
        "patch355_reachable",
        "paper_notes/patch355_marvel_reachable_gate1_b48/marvel_matrix_summary.json",
    ),
    (
        "patch356_balanced",
        "paper_notes/patch356_marvel_balanced_gate1_b48/marvel_matrix_summary.json",
    ),
]

WEAK_BASELINES = ("random", "sobol")
KEY_SUMMARY_METRICS = (
    "archive_cell_count",
    "qd_score",
    "best_quality",
    "mean_quality",
    "mean_success_rate",
    "mean_coverage_rate",
    "mean_constrained_fov_score",
    "mean_constraint_violation",
)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary",
        action="append",
        default=[],
        help="Labeled summary as label=path. Defaults to the three MARVEL Gate-1 runs.",
    )
    parser.add_argument(
        "--output-dir",
        default="paper_notes/patch356_marvel_gate1_failure_audit",
    )
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _resolve(root: Path, path: str | Path) -> Path:
    target = Path(path)
    if not target.is_absolute():
        target = root / target
    return target


def _parse_summary_specs(values: list[str]) -> list[tuple[str, str]]:
    if not values:
        return DEFAULT_SUMMARIES
    specs: list[tuple[str, str]] = []
    for item in values:
        if "=" not in item:
            raise ValueError(f"summary must be label=path, got: {item}")
        label, path = item.split("=", 1)
        specs.append((label.strip(), path.strip()))
    return specs


def _metric(row: dict[str, Any], name: str) -> float:
    return float(row.get(f"{name}_mean", row.get(name, 0.0)) or 0.0)


def _summary_by_algorithm(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row.get("algorithm")): row for row in payload.get("summary", [])}


def _records_for_run(root: Path, run: dict[str, Any]) -> list[dict[str, Any]]:
    run_dir = _resolve(root, run["run_dir"])
    return read_jsonl(run_dir / "evaluations.jsonl")


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _std(values: list[float]) -> float | None:
    if len(values) < 2:
        return 0.0 if values else None
    mu = sum(values) / len(values)
    return math.sqrt(sum((value - mu) ** 2 for value in values) / (len(values) - 1))


def _quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lower = math.floor(pos)
    upper = math.ceil(pos)
    if lower == upper:
        return ordered[int(pos)]
    weight = pos - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _numeric_stats(values: list[float]) -> dict[str, Any]:
    return {
        "count": len(values),
        "min": min(values) if values else None,
        "mean": _mean(values),
        "p25": _quantile(values, 0.25),
        "p50": _quantile(values, 0.50),
        "p75": _quantile(values, 0.75),
        "max": max(values) if values else None,
        "std": _std(values),
    }


def _descriptor_values(record: dict[str, Any]) -> tuple[list[str], list[float]] | None:
    descriptor = record.get("descriptor")
    if not isinstance(descriptor, dict):
        return None
    names = descriptor.get("names")
    values = descriptor.get("values")
    if not isinstance(names, list) or not isinstance(values, list):
        return None
    if len(names) != len(values):
        return None
    return [str(name) for name in names], [float(value) for value in values]


def _target_values(record: dict[str, Any]) -> list[float] | None:
    target = record.get("target_descriptor")
    if isinstance(target, list):
        return [float(value) for value in target]
    if isinstance(target, dict) and isinstance(target.get("values"), list):
        return [float(value) for value in target["values"]]
    return None


def _target_distance(record: dict[str, Any]) -> float | None:
    descriptor = _descriptor_values(record)
    target = _target_values(record)
    if descriptor is None or target is None:
        return None
    _, values = descriptor
    if len(values) != len(target):
        return None
    return math.sqrt(sum((value - target_value) ** 2 for value, target_value in zip(values, target)))


def _quality(record: dict[str, Any]) -> float | None:
    value = record.get("quality")
    return float(value) if isinstance(value, (int, float)) else None


def _metric_value(record: dict[str, Any], name: str) -> float | None:
    metrics = record.get("metrics")
    if not isinstance(metrics, dict):
        return None
    value = metrics.get(name)
    return float(value) if isinstance(value, (int, float)) else None


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    x_var = sum((x - x_mean) ** 2 for x in xs)
    y_var = sum((y - y_mean) ** 2 for y in ys)
    if x_var <= 0.0 or y_var <= 0.0:
        return None
    cov = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    return cov / math.sqrt(x_var * y_var)


def _source_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[str(record.get("source", "unknown"))].append(record)
    result: dict[str, Any] = {}
    for source, source_records in sorted(grouped.items()):
        qualities = [value for value in (_quality(record) for record in source_records) if value is not None]
        success = [value for value in (_metric_value(record, "success_rate") for record in source_records) if value is not None]
        coverage = [value for value in (_metric_value(record, "coverage_rate") for record in source_records) if value is not None]
        updates = [bool(record.get("archive_updated")) for record in source_records]
        result[source] = {
            "count": len(source_records),
            "archive_update_rate": sum(1 for value in updates if value) / len(updates) if updates else None,
            "quality": _numeric_stats(qualities),
            "success_rate": _numeric_stats(success),
            "coverage_rate": _numeric_stats(coverage),
        }
    return result


def _descriptor_stats(records: list[dict[str, Any]], bins: int = 6) -> dict[str, Any]:
    per_axis: dict[str, list[float]] = defaultdict(list)
    occupied_bins: dict[str, set[int]] = defaultdict(set)
    cells: set[tuple[int, ...]] = set()
    for record in records:
        descriptor = _descriptor_values(record)
        if descriptor is None:
            continue
        names, values = descriptor
        cell: list[int] = []
        for name, value in zip(names, values):
            per_axis[name].append(value)
            bin_index = min(bins - 1, max(0, int(value * bins)))
            occupied_bins[name].add(bin_index)
            cell.append(bin_index)
        cells.add(tuple(cell))
    return {
        "record_count": len(records),
        "unique_eval_cells": len(cells),
        "axis": {
            name: {
                **_numeric_stats(values),
                "occupied_bins": sorted(occupied_bins[name]),
                "occupied_bin_count": len(occupied_bins[name]),
            }
            for name, values in sorted(per_axis.items())
        },
    }


def _gene_sensitivity(records: list[dict[str, Any]], limit: int = 12) -> list[dict[str, Any]]:
    quality_pairs: dict[str, list[tuple[float, float]]] = defaultdict(list)
    descriptor_pairs: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for record in records:
        quality = _quality(record)
        values = record.get("values")
        descriptor = _descriptor_values(record)
        if not isinstance(values, dict) or quality is None:
            continue
        numeric_genes = {
            str(key): float(value)
            for key, value in values.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        for gene, gene_value in numeric_genes.items():
            quality_pairs[gene].append((gene_value, quality))
        if descriptor is not None:
            names, desc_values = descriptor
            for gene, gene_value in numeric_genes.items():
                for name, desc_value in zip(names, desc_values):
                    descriptor_pairs[(gene, name)].append((gene_value, desc_value))

    rows: list[dict[str, Any]] = []
    for gene, pairs in quality_pairs.items():
        corr = _pearson([pair[0] for pair in pairs], [pair[1] for pair in pairs])
        if corr is not None:
            rows.append(
                {
                    "gene": gene,
                    "target": "quality",
                    "pearson": corr,
                    "abs_pearson": abs(corr),
                    "count": len(pairs),
                }
            )
    for (gene, name), pairs in descriptor_pairs.items():
        corr = _pearson([pair[0] for pair in pairs], [pair[1] for pair in pairs])
        if corr is not None:
            rows.append(
                {
                    "gene": gene,
                    "target": f"descriptor:{name}",
                    "pearson": corr,
                    "abs_pearson": abs(corr),
                    "count": len(pairs),
                }
            )
    return sorted(rows, key=lambda row: row["abs_pearson"], reverse=True)[:limit]


def _target_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    distances = [value for value in (_target_distance(record) for record in records) if value is not None]
    targeted = [record for record in records if _target_values(record) is not None]
    targeted_updates = [bool(record.get("archive_updated")) for record in targeted]
    targeted_quality = [value for value in (_quality(record) for record in targeted) if value is not None]
    return {
        "targeted_record_count": len(targeted),
        "target_distance": _numeric_stats(distances),
        "targeted_update_rate": (
            sum(1 for value in targeted_updates if value) / len(targeted_updates)
            if targeted_updates
            else None
        ),
        "targeted_quality": _numeric_stats(targeted_quality),
    }


def _algorithm_record_audit(root: Path, payload: dict[str, Any]) -> dict[str, Any]:
    by_algorithm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in payload.get("runs", []):
        algorithm = str(run.get("algorithm", "unknown"))
        by_algorithm[algorithm].extend(_records_for_run(root, run))
    result: dict[str, Any] = {}
    for algorithm, records in sorted(by_algorithm.items()):
        qualities = [value for value in (_quality(record) for record in records) if value is not None]
        result[algorithm] = {
            "record_count": len(records),
            "archive_update_rate": (
                sum(1 for record in records if record.get("archive_updated")) / len(records)
                if records
                else None
            ),
            "quality": _numeric_stats(qualities),
            "targeting": _target_stats(records),
            "descriptor": _descriptor_stats(records),
        }
        if algorithm == "md_qd_swarm":
            result[algorithm]["source_stats"] = _source_stats(records)
            result[algorithm]["gene_sensitivity_top"] = _gene_sensitivity(records)
    return result


def _suite_report(root: Path, label: str, summary_path: Path) -> dict[str, Any]:
    payload = read_json(summary_path)
    by_alg = _summary_by_algorithm(payload)
    mdqd = by_alg.get("md_qd_swarm")
    weak_rows = [by_alg[name] for name in WEAK_BASELINES if name in by_alg]
    weak_qd = max((_metric(row, "qd_score") for row in weak_rows), default=None)
    weak_cells = max((_metric(row, "archive_cell_count") for row in weak_rows), default=None)
    weak_mean_quality = max((_metric(row, "mean_quality") for row in weak_rows), default=None)
    pass_weak = False
    margins: dict[str, Any] = {}
    if mdqd is not None and weak_qd is not None and weak_cells is not None and weak_mean_quality is not None:
        margins = {
            "qd_score": _metric(mdqd, "qd_score") - weak_qd,
            "archive_cell_count": _metric(mdqd, "archive_cell_count") - weak_cells,
            "mean_quality": _metric(mdqd, "mean_quality") - weak_mean_quality,
        }
        pass_weak = all(value > 0.0 for value in margins.values())
    summary_rows = {}
    for algorithm, row in sorted(by_alg.items()):
        summary_rows[algorithm] = {metric: _metric(row, metric) for metric in KEY_SUMMARY_METRICS}
    return {
        "label": label,
        "summary_path": str(summary_path),
        "suite_name": payload.get("suite_name"),
        "config": payload.get("config"),
        "budget": payload.get("budget"),
        "fidelity": payload.get("fidelity"),
        "failed_jobs": payload.get("failed_jobs", []),
        "weak_gate_pass": pass_weak,
        "weak_gate_margins": margins,
        "summary": summary_rows,
        "record_audit": _algorithm_record_audit(root, payload),
    }


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "pass" if value else "fail"
    if isinstance(value, (int, float)):
        return f"{float(value):.{digits}f}"
    return str(value)


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# MARVEL Gate-1 Failure Audit",
        "",
        f"Verdict: `{report['verdict']}`",
        "",
        "## Gate Summary",
        "",
        "| Suite | Gate | MD-QD QD | Best weak QD | QD margin | MD-QD cells | Best weak cells | Cell margin | MD-QD mean quality | Best weak mean quality | Quality margin |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for suite in report["suites"]:
        summary = suite["summary"]
        mdqd = summary.get("md_qd_swarm", {})
        weak_rows = [summary[name] for name in WEAK_BASELINES if name in summary]
        weak_qd = max((row["qd_score"] for row in weak_rows), default=None)
        weak_cells = max((row["archive_cell_count"] for row in weak_rows), default=None)
        weak_quality = max((row["mean_quality"] for row in weak_rows), default=None)
        margins = suite["weak_gate_margins"]
        lines.append(
            "| "
            + " | ".join(
                [
                    suite["label"],
                    _fmt(suite["weak_gate_pass"]),
                    _fmt(mdqd.get("qd_score")),
                    _fmt(weak_qd),
                    _fmt(margins.get("qd_score")),
                    _fmt(mdqd.get("archive_cell_count")),
                    _fmt(weak_cells),
                    _fmt(margins.get("archive_cell_count")),
                    _fmt(mdqd.get("mean_quality")),
                    _fmt(weak_quality),
                    _fmt(margins.get("mean_quality")),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## MD-QD Repair Tradeoff",
            "",
            "| Suite | Targeted n | Target distance mean | Target distance p75 | Targeted update rate | Eval cells | Descriptor active axes | Mean quality | QD-score |",
            "|---|---:|---:|---:|---:|---:|---|---:|---:|",
        ]
    )
    for suite in report["suites"]:
        audit = suite["record_audit"].get("md_qd_swarm", {})
        targeting = audit.get("targeting", {})
        target_distance = targeting.get("target_distance", {})
        descriptor = audit.get("descriptor", {})
        axis = descriptor.get("axis", {})
        active_axes = ", ".join(
            f"{name}:{stats.get('occupied_bin_count')}"
            for name, stats in axis.items()
        )
        mdqd = suite["summary"].get("md_qd_swarm", {})
        lines.append(
            "| "
            + " | ".join(
                [
                    suite["label"],
                    _fmt(targeting.get("targeted_record_count"), 0),
                    _fmt(target_distance.get("mean")),
                    _fmt(target_distance.get("p75")),
                    _fmt(targeting.get("targeted_update_rate")),
                    _fmt(descriptor.get("unique_eval_cells"), 0),
                    active_axes,
                    _fmt(mdqd.get("mean_quality")),
                    _fmt(mdqd.get("qd_score")),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## MD-QD Source-Level Quality",
            "",
        ]
    )
    for suite in report["suites"]:
        lines.extend(
            [
                f"### {suite['label']}",
                "",
                "| Source | n | Update rate | Mean quality | Mean success | Mean coverage |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        source_stats = suite["record_audit"].get("md_qd_swarm", {}).get("source_stats", {})
        for source, stats in source_stats.items():
            lines.append(
                "| "
                + " | ".join(
                    [
                        source,
                        _fmt(stats.get("count"), 0),
                        _fmt(stats.get("archive_update_rate")),
                        _fmt(stats.get("quality", {}).get("mean")),
                        _fmt(stats.get("success_rate", {}).get("mean")),
                        _fmt(stats.get("coverage_rate", {}).get("mean")),
                    ]
                )
                + " |"
            )
        lines.append("")

    lines.extend(
        [
            "## Descriptor Manifold",
            "",
        ]
    )
    for suite in report["suites"]:
        lines.extend(
            [
                f"### {suite['label']}",
                "",
                "| Axis | Min | Mean | Max | Occupied bins |",
                "|---|---:|---:|---:|---|",
            ]
        )
        axis = suite["record_audit"].get("md_qd_swarm", {}).get("descriptor", {}).get("axis", {})
        for name, stats in axis.items():
            lines.append(
                "| "
                + " | ".join(
                    [
                        name,
                        _fmt(stats.get("min")),
                        _fmt(stats.get("mean")),
                        _fmt(stats.get("max")),
                        str(stats.get("occupied_bins")),
                    ]
                )
                + " |"
            )
        lines.append("")

    lines.extend(
        [
            "## Evidence-Based Stop Rule",
            "",
            "- All three Gate-1 attempts failed on QD-score against weak baselines.",
            "- The first attempt had competitive cells but lower quality.",
            "- The reachable and balanced repairs improved mean quality but collapsed occupied cells and QD-score.",
            "- This is a method/adapter mismatch signal, not a reason to scale budget or run strong baselines.",
            "",
            "## Literature Direction",
            "",
            "- MARVEL is a MARL policy benchmark with graph attention and frontier/orientation feature fusion; a parameter-only QD adapter does not own the action-generation policy.",
            "- DCRL/DCG-MAP-Elites explicitly trains descriptor-conditioned actor-critic models from evaluated transitions and uses actor injection to generate descriptor-targeted policies.",
            "- PGA-MAP-Elites addresses large neural controllers with policy-gradient variation rather than only random low-dimensional mutation.",
            "- AURORA is relevant if the hand-coded descriptor is not aligned with the realized behavior manifold.",
            "",
            "## Decision",
            "",
            "Do not continue MARVEL Gate 2 under the current adapter/emitter route. The next valid MARVEL work is a descriptor-conditioned MARVEL PolicyNet/executor path or a formal downgrade of MARVEL to negative diagnostic/supporting evidence.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    suites = [
        _suite_report(root, label, _resolve(root, path))
        for label, path in _parse_summary_specs(args.summary)
    ]
    all_failed = all(not suite["weak_gate_pass"] for suite in suites)
    report = {
        "schema": "md_qd_swarm_marvel_gate_failure_audit_v1",
        "verdict": "stop_gate2_all_gate1_attempts_failed" if all_failed else "gate1_not_all_failed",
        "suites": suites,
    }
    output_dir = _resolve(root, args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "marvel_gate_failure_audit.json", report)
    _write_markdown(report, output_dir / "marvel_gate_failure_audit.md")
    print({"verdict": report["verdict"], "output_dir": str(output_dir)})
    return 2 if all_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
