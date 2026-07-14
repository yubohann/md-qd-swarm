"""Audit whether F0_proxy can calibrate F1_short_rollout in descriptor cells.

This script is deliberately a gate, not an optimizer. It pairs existing F1
evaluation records with fresh F0_proxy evaluations of the same candidate genes,
then checks whether descriptor-conditioned fidelity gaps are sample-supported
and ranking-stable enough to be used by acquisition.
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from envs.mission_spec import MissionSpec
from envs.public_adapters.proxy_swarm import evaluate_proxy
from mdqd.descriptors import extract_descriptor
from mdqd.io import read_json, write_json
from mdqd.metrics import compute_quality


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-glob",
        action="append",
        required=True,
        help="Glob(s) for F1 evaluation JSONL files.",
    )
    parser.add_argument("--output-dir", default="paper_notes/patch164_f0_f1_fidelity_gap_audit")
    parser.add_argument("--bins", type=int, default=6)
    parser.add_argument("--max-records", type=int, default=0)
    parser.add_argument("--cell-shrinkage-k", type=float, default=3.0)
    parser.add_argument("--ranking-epsilon", type=float, default=1e-9)
    parser.add_argument("--gate-reversal-max", type=float, default=0.10)
    parser.add_argument("--gate-cell-fraction-min", type=float, default=0.50)
    parser.add_argument("--gate-min-spearman", type=float, default=0.50)
    parser.add_argument(
        "--dedupe",
        choices=["none", "candidate_values"],
        default="candidate_values",
        help="Avoid counting repeated baseline/candidate-value records multiple times.",
    )
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _cell_id(values: list[float], bins: int) -> str:
    coords = []
    for value in values:
        clipped = max(0.0, min(1.0, float(value)))
        coords.append(str(min(bins - 1, int(math.floor(clipped * bins)))))
    return "_".join(coords)


def _descriptor_values(record: dict[str, Any]) -> list[float]:
    descriptor = record.get("descriptor") or {}
    values = descriptor.get("values") if isinstance(descriptor, dict) else None
    if values and len(values) >= 4:
        return [float(item) for item in values[:4]]
    metrics = record.get("metrics") or {}
    return [
        float(metrics.get("formation_compactness", 0.5)),
        float(metrics.get("search_dispersion", 0.5)),
        float(metrics.get("communication_load", 0.5)),
        float(metrics.get("path_aggressiveness", 0.5)),
    ]


def _stable_values_key(values: dict[str, Any]) -> str:
    payload = json.dumps(values, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def _mission_specs_for_run(run_dir: Path) -> list[MissionSpec]:
    missions_path = run_dir / "missions.json"
    if not missions_path.exists():
        raise FileNotFoundError(f"Missing missions.json beside {run_dir}")
    payload = read_json(missions_path)
    if not isinstance(payload, list):
        raise ValueError(f"missions.json must contain a list: {missions_path}")
    return [MissionSpec.from_dict(item) for item in payload]


def _f0_metrics_for_record(record: dict[str, Any], missions: list[MissionSpec]) -> dict[str, float]:
    values = dict(record.get("values") or {})
    candidate_id = str(record.get("candidate_id", "candidate"))
    aggregate: dict[str, float] = {}
    for mission in missions:
        metrics = evaluate_proxy(mission, candidate_id, values, fidelity="F0_proxy")
        for key, value in metrics.items():
            aggregate[key] = aggregate.get(key, 0.0) + float(value)
    return {key: value / max(1, len(missions)) for key, value in aggregate.items()}


def _rank(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda idx: values[idx])
    ranks = [0.0 for _ in values]
    index = 0
    while index < len(order):
        end = index + 1
        while end < len(order) and values[order[end]] == values[order[index]]:
            end += 1
        average_rank = 0.5 * (index + end - 1)
        for pos in range(index, end):
            ranks[order[pos]] = average_rank
        index = end
    return ranks


def _pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 3 or len(xs) != len(ys):
        return 0.0
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    x_var = sum((x - x_mean) ** 2 for x in xs)
    y_var = sum((y - y_mean) ** 2 for y in ys)
    if x_var <= 1e-12 or y_var <= 1e-12:
        return 0.0
    cov = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    return cov / math.sqrt(x_var * y_var)


def _spearman(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 3 or len(xs) != len(ys):
        return 0.0
    return _pearson(_rank(xs), _rank(ys))


def _ranking_reversal_rate(xs: list[float], ys: list[float], epsilon: float) -> float:
    reversals = 0
    comparable = 0
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            dx = xs[i] - xs[j]
            dy = ys[i] - ys[j]
            if abs(dx) <= epsilon or abs(dy) <= epsilon:
                continue
            comparable += 1
            if dx * dy < 0:
                reversals += 1
    return reversals / max(1, comparable)


def _mean(values: list[float]) -> float:
    return sum(values) / max(1, len(values))


def _stdev(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = _mean(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))


def _collect_pairs(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[str]]:
    root = project_root()
    paths: list[Path] = []
    for pattern in args.input_glob:
        paths.extend(Path(item) for item in glob.glob(str(root / pattern), recursive=True))
    paths = sorted({path for path in paths if path.exists()})
    pairs: list[dict[str, Any]] = []
    warnings: list[str] = []
    seen: set[str] = set()
    for path in paths:
        try:
            missions = _mission_specs_for_run(path.parent)
        except Exception as exc:
            warnings.append(f"skip {path}: {exc}")
            continue
        for record in _read_jsonl(path):
            if args.max_records and len(pairs) >= args.max_records:
                return pairs, warnings
            if str(record.get("fidelity", "")).startswith("F0"):
                continue
            values = dict(record.get("values") or {})
            if not values:
                continue
            key = f"{record.get('candidate_id')}:{_stable_values_key(values)}"
            if args.dedupe == "candidate_values" and key in seen:
                continue
            seen.add(key)
            f0_metrics = _f0_metrics_for_record(record, missions)
            f0_quality = compute_quality(f0_metrics)
            f0_descriptor = extract_descriptor(f0_metrics)
            f1_quality = float(record.get("quality", 0.0))
            f1_descriptor = _descriptor_values(record)
            pairs.append(
                {
                    "run_dir": str(path.parent),
                    "candidate_id": str(record.get("candidate_id", "")),
                    "source": str(record.get("source", "")),
                    "f1_fidelity": str(record.get("fidelity", "")),
                    "cell_id": _cell_id(f1_descriptor, args.bins),
                    "f0_quality": f0_quality,
                    "f1_quality": f1_quality,
                    "delta_quality": f1_quality - f0_quality,
                    "f0_descriptor": list(f0_descriptor.values),
                    "f1_descriptor": f1_descriptor,
                    "descriptor_l2": math.sqrt(
                        sum((float(a) - float(b)) ** 2 for a, b in zip(f0_descriptor.values, f1_descriptor))
                        / max(1, min(len(f0_descriptor.values), len(f1_descriptor)))
                    ),
                }
            )
    return pairs, warnings


def _cell_stats(pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pair in pairs:
        grouped[pair["cell_id"]].append(pair)
    rows: list[dict[str, Any]] = []
    for cell, items in sorted(grouped.items()):
        deltas = [float(item["delta_quality"]) for item in items]
        f0_quality = [float(item["f0_quality"]) for item in items]
        f1_quality = [float(item["f1_quality"]) for item in items]
        rows.append(
            {
                "cell_id": cell,
                "count": len(items),
                "delta_mean": _mean(deltas),
                "delta_std": _stdev(deltas),
                "f0_quality_mean": _mean(f0_quality),
                "f1_quality_mean": _mean(f1_quality),
                "spearman_f0_f1": _spearman(f0_quality, f1_quality),
            }
        )
    return rows


def _leave_one_out_calibration(
    pairs: list[dict[str, Any]],
    cell_rows: list[dict[str, Any]],
    shrinkage_k: float,
) -> dict[str, float]:
    global_delta = _mean([float(pair["delta_quality"]) for pair in pairs])
    cell_to_deltas: dict[str, list[float]] = {
        str(row["cell_id"]): [float(pair["delta_quality"]) for pair in pairs if pair["cell_id"] == row["cell_id"]]
        for row in cell_rows
    }
    raw_errors: list[float] = []
    calibrated_errors: list[float] = []
    for pair in pairs:
        cell = str(pair["cell_id"])
        deltas = list(cell_to_deltas.get(cell, []))
        own_delta = float(pair["delta_quality"])
        if len(deltas) > 1:
            local_delta = (sum(deltas) - own_delta) / (len(deltas) - 1)
            local_count = len(deltas) - 1
        else:
            local_delta = global_delta
            local_count = 0
        weight = local_count / max(1e-9, local_count + shrinkage_k)
        predicted_delta = weight * local_delta + (1.0 - weight) * global_delta
        f0_quality = float(pair["f0_quality"])
        f1_quality = float(pair["f1_quality"])
        raw_errors.append(abs(f1_quality - f0_quality))
        calibrated_errors.append(abs(f1_quality - max(0.0, min(1.0, f0_quality + predicted_delta))))
    raw_mae = _mean(raw_errors)
    calibrated_mae = _mean(calibrated_errors)
    return {
        "raw_f0_to_f1_mae": raw_mae,
        "loo_shrunk_calibrated_mae": calibrated_mae,
        "calibration_mae_improvement": raw_mae - calibrated_mae,
    }


def _write_markdown(
    path: Path,
    *,
    summary: dict[str, Any],
    cell_rows: list[dict[str, Any]],
    warnings: list[str],
) -> None:
    lines = [
        "# Patch164 F0->F1 Fidelity-Gap Calibration Audit",
        "",
        "This audit pairs existing `F1_short_rollout` VMAS records with fresh `F0_proxy` evaluations of the same candidate genes.",
        "",
        "## Gate Decision",
        "",
        f"- Pass: `{summary['gate_pass']}`",
        f"- Reason: {summary['gate_reason']}",
        "",
        "## Core Metrics",
        "",
        f"- Paired records: `{summary['paired_records']}`",
        f"- Occupied F1 descriptor cells: `{summary['occupied_cells']}`",
        f"- Fraction of occupied cells with >=3 samples: `{summary['occupied_cell_fraction_ge3']:.4f}`",
        f"- F0/F1 quality Spearman: `{summary['spearman_f0_f1_quality']:.4f}`",
        f"- F0/F1 quality Pearson: `{summary['pearson_f0_f1_quality']:.4f}`",
        f"- Ranking reversal rate: `{summary['ranking_reversal_rate']:.4f}`",
        f"- Mean descriptor L2 drift: `{summary['descriptor_l2_mean']:.4f}`",
        f"- Raw F0->F1 MAE: `{summary['raw_f0_to_f1_mae']:.4f}`",
        f"- LOO shrunk calibrated MAE: `{summary['loo_shrunk_calibrated_mae']:.4f}`",
        f"- Calibration MAE improvement: `{summary['calibration_mae_improvement']:.4f}`",
        "",
        "## Interpretation",
        "",
    ]
    if summary["gate_pass"]:
        lines.append("The F0->F1 gap is sufficiently supported for a guarded E1-lite acquisition test.")
    else:
        lines.append(
            "The F0->F1 gap is not calibrated enough for acquisition. Treat prior E1-local runs as single-fidelity diagnostics only."
        )
    lines.extend(
        [
            "",
            "## Cell Support",
            "",
            "| cell | n | mean Delta | std Delta | mean F0 | mean F1 | Spearman |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in cell_rows[:80]:
        lines.append(
            f"| {row['cell_id']} | {row['count']} | {row['delta_mean']:.4f} | {row['delta_std']:.4f} | "
            f"{row['f0_quality_mean']:.4f} | {row['f1_quality_mean']:.4f} | {row['spearman_f0_f1']:.4f} |"
        )
    if warnings:
        lines.extend(["", "## Warnings", ""])
        lines.extend(f"- {item}" for item in warnings)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    pairs, warnings = _collect_pairs(args)
    if not pairs:
        raise SystemExit("No paired records found.")
    cell_rows = _cell_stats(pairs)
    f0_quality = [float(pair["f0_quality"]) for pair in pairs]
    f1_quality = [float(pair["f1_quality"]) for pair in pairs]
    descriptor_l2 = [float(pair["descriptor_l2"]) for pair in pairs]
    calibration = _leave_one_out_calibration(pairs, cell_rows, args.cell_shrinkage_k)
    occupied_cells = len(cell_rows)
    cells_ge3 = sum(1 for row in cell_rows if int(row["count"]) >= 3)
    occupied_cell_fraction_ge3 = cells_ge3 / max(1, occupied_cells)
    ranking_reversal_rate = _ranking_reversal_rate(f0_quality, f1_quality, args.ranking_epsilon)
    spearman = _spearman(f0_quality, f1_quality)
    pearson = _pearson(f0_quality, f1_quality)

    gate_checks = {
        "ranking_reversal_rate_below_max": ranking_reversal_rate < args.gate_reversal_max,
        "occupied_cell_fraction_ge3_above_min": occupied_cell_fraction_ge3 >= args.gate_cell_fraction_min,
        "spearman_f0_f1_quality_above_min": spearman >= args.gate_min_spearman,
        "calibration_mae_improves_raw": calibration["calibration_mae_improvement"] > 0.0,
    }
    failed = [name for name, ok in gate_checks.items() if not ok]
    summary: dict[str, Any] = {
        "schema": "md_qd_swarm_f0_f1_fidelity_gap_audit_v1",
        "input_globs": args.input_glob,
        "paired_records": len(pairs),
        "occupied_cells": occupied_cells,
        "cells_ge3": cells_ge3,
        "occupied_cell_fraction_ge3": occupied_cell_fraction_ge3,
        "spearman_f0_f1_quality": spearman,
        "pearson_f0_f1_quality": pearson,
        "ranking_reversal_rate": ranking_reversal_rate,
        "descriptor_l2_mean": _mean(descriptor_l2),
        "descriptor_l2_std": _stdev(descriptor_l2),
        "delta_quality_mean": _mean([float(pair["delta_quality"]) for pair in pairs]),
        "delta_quality_std": _stdev([float(pair["delta_quality"]) for pair in pairs]),
        **calibration,
        "gate_thresholds": {
            "ranking_reversal_rate_max": args.gate_reversal_max,
            "occupied_cell_fraction_ge3_min": args.gate_cell_fraction_min,
            "spearman_f0_f1_quality_min": args.gate_min_spearman,
        },
        "gate_checks": gate_checks,
        "gate_pass": not failed,
        "gate_reason": "pass" if not failed else "failed: " + ", ".join(failed),
        "warnings": warnings,
    }

    write_json(output_dir / "f0_f1_fidelity_gap_audit.json", summary)
    write_json(output_dir / "f0_f1_pairs_sample.json", pairs[:200])
    with (output_dir / "cell_gap_stats.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cell_rows[0].keys()))
        writer.writeheader()
        writer.writerows(cell_rows)
    _write_markdown(
        output_dir / "f0_f1_fidelity_gap_audit.md",
        summary=summary,
        cell_rows=cell_rows,
        warnings=warnings,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
