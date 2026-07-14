"""Audit online acquisition-surrogate calibration for adaptive continuations.

The Patch100-Patch104 sequence showed that stronger response models can improve
some point metrics without reliably lowering observable archive regret. This
script reads the actual continuation records, extracts the selected pre-screen
variant predictions, and compares them with the official-driver outcomes.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from mdqd.io import read_json, write_json


DEFAULT_INPUT_GLOBS = [
    "results/patch100_official_response_surrogate_b36_20260620_*_b36_s*/evaluations.jsonl",
    "results/patch102_widebank_official_response_b36_20260620_*_b36_s*/evaluations.jsonl",
    "results/patch103_pvoi_response_b36_20260620_*_b36_s*/evaluations.jsonl",
    "results/patch104_lcb_response_b36_20260620_*_b36_s*/evaluations.jsonl",
]
DEFAULT_OUTPUT_DIR = "paper_notes/acquisition_surrogate_calibration"


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-glob", action="append", default=None)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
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


def _expand(root: Path, patterns: list[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        pattern_path = Path(pattern)
        if pattern_path.is_absolute():
            paths.extend(sorted(pattern_path.parent.glob(pattern_path.name)))
        else:
            paths.extend(Path(item) for item in glob.glob(str(root / pattern), recursive=True))
    return sorted(set(path for path in paths if path.exists()))


def _seed_from_path(path: Path) -> int | None:
    match = re.search(r"_s(\d+)(?:__|\\|/|$)", str(path.parent))
    return int(match.group(1)) if match else None


def _algorithm_from_path(path: Path) -> str:
    summary_path = path.parent / "run_summary.json"
    if summary_path.exists():
        return str(read_json(summary_path).get("algorithm", path.parent.name))
    config_path = path.parent / "run_config.json"
    if config_path.exists():
        config = read_json(config_path)
        algorithm = config.get("algorithm") or {}
        if isinstance(algorithm, dict):
            return str(algorithm.get("name", path.parent.name))
    return path.parent.name


def _float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _selected_prescreen_row(record: dict[str, Any]) -> dict[str, Any] | None:
    region = record.get("region_gain_continuation") or {}
    prescreen = region.get("descriptor_prescreen") or {}
    rows = prescreen.get("candidate_rows") or []
    if not rows:
        return None
    selected = int(prescreen.get("selected_variant_index") or 0)
    selected = max(0, min(selected, len(rows) - 1))
    return dict(rows[selected])


def _record_rows(path: Path) -> list[dict[str, Any]]:
    algorithm = _algorithm_from_path(path)
    seed = _seed_from_path(path)
    out: list[dict[str, Any]] = []
    for record in _read_jsonl(path):
        selected = _selected_prescreen_row(record)
        if selected is None:
            continue
        region = record.get("region_gain_continuation") or {}
        metrics = record.get("metrics") or {}
        old_quality = region.get("old_realized_cell_quality")
        quality = _float(record.get("quality"))
        actual_gain = quality if old_quality is None else max(0.0, quality - _float(old_quality))
        predicted_cell = str(selected.get("predicted_cell_id") or "")
        realized_cell = str(region.get("realized_cell_id") or "")
        target_cell = str(region.get("selected_target_cell_id") or region.get("target_cell_id") or "")
        out.append(
            {
                "algorithm": algorithm,
                "seed": seed,
                "run_dir": str(path.parent),
                "candidate_id": record.get("candidate_id"),
                "proposal_mode": selected.get("proposal_mode")
                or (region.get("descriptor_prescreen") or {}).get("proposal_mode"),
                "predicted_cell_id": predicted_cell,
                "realized_cell_id": realized_cell,
                "target_cell_id": target_cell,
                "predicted_cell_realized_hit": predicted_cell == realized_cell,
                "target_cell_hit": target_cell == realized_cell,
                "predicted_archive_update": bool(selected.get("predicted_archive_update", False)),
                "actual_archive_update": bool(record.get("archive_updated", False)),
                "predicted_archive_gain": _float(selected.get("predicted_archive_gain")),
                "predicted_archive_gain_lcb": _float(selected.get("predicted_archive_gain_lcb")),
                "actual_archive_gain": actual_gain,
                "predicted_quality": _float(selected.get("predicted_quality")),
                "point_quality_proxy": _float(selected.get("point_quality_proxy")),
                "point_quality_lcb": _float(selected.get("point_quality_lcb")),
                "actual_quality": quality,
                "predicted_official_likelihood": _float(selected.get("predicted_official_likelihood")),
                "actual_official_likelihood": _float(metrics.get("official_likelihood")),
                "official_prior_score": _float(selected.get("official_prior_score")),
                "response_uncertainty": _float(selected.get("response_uncertainty")),
                "descriptor_uncertainty": _float(selected.get("descriptor_uncertainty")),
                "prior_response_disagreement": _float(selected.get("prior_response_disagreement")),
                "prescreen_score": _float(selected.get("prescreen_score")),
                "archive_rank_score": _float(selected.get("archive_rank_score")),
            }
        )
    return out


def _mean(values: list[float]) -> float:
    return sum(values) / max(1, len(values))


def _std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mu = _mean(values)
    return math.sqrt(sum((value - mu) ** 2 for value in values) / (len(values) - 1))


def _corr(rows: list[dict[str, Any]], x_key: str, y_key: str) -> float:
    x = np.asarray([_float(row.get(x_key)) for row in rows], dtype=float)
    y = np.asarray([_float(row.get(y_key)) for row in rows], dtype=float)
    if len(x) < 2 or float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["algorithm"])].append(row)
    out: list[dict[str, Any]] = []
    for algorithm, items in sorted(grouped.items()):
        likelihood_abs_error = [
            abs(_float(row["predicted_official_likelihood"]) - _float(row["actual_official_likelihood"]))
            for row in items
        ]
        quality_abs_error = [abs(_float(row["point_quality_proxy"]) - _float(row["actual_quality"])) for row in items]
        predicted_updates = sum(1 for row in items if row["predicted_archive_update"])
        actual_updates = sum(1 for row in items if row["actual_archive_update"])
        out.append(
            {
                "algorithm": algorithm,
                "records": len(items),
                "predicted_update_rate": predicted_updates / max(1, len(items)),
                "actual_update_rate": actual_updates / max(1, len(items)),
                "predicted_realized_cell_hit_rate": sum(
                    1 for row in items if row["predicted_cell_realized_hit"]
                )
                / max(1, len(items)),
                "target_cell_hit_rate": sum(1 for row in items if row["target_cell_hit"]) / max(1, len(items)),
                "predicted_archive_gain_mean": _mean([_float(row["predicted_archive_gain"]) for row in items]),
                "predicted_archive_gain_lcb_mean": _mean(
                    [_float(row["predicted_archive_gain_lcb"]) for row in items]
                ),
                "actual_archive_gain_mean": _mean([_float(row["actual_archive_gain"]) for row in items]),
                "actual_archive_gain_std": _std([_float(row["actual_archive_gain"]) for row in items]),
                "likelihood_mae": _mean(likelihood_abs_error),
                "quality_mae": _mean(quality_abs_error),
                "pred_gain_actual_gain_corr": _corr(items, "predicted_archive_gain", "actual_archive_gain"),
                "pred_lcb_gain_actual_gain_corr": _corr(
                    items, "predicted_archive_gain_lcb", "actual_archive_gain"
                ),
                "pred_likelihood_actual_likelihood_corr": _corr(
                    items, "predicted_official_likelihood", "actual_official_likelihood"
                ),
                "point_quality_actual_quality_corr": _corr(items, "point_quality_proxy", "actual_quality"),
                "response_uncertainty_likelihood_error_corr": _corr(
                    [
                        {
                            **row,
                            "likelihood_abs_error": abs(
                                _float(row["predicted_official_likelihood"])
                                - _float(row["actual_official_likelihood"])
                            ),
                        }
                        for row in items
                    ],
                    "response_uncertainty",
                    "likelihood_abs_error",
                ),
                "descriptor_uncertainty_cell_hit_corr": _corr(
                    [{**row, "cell_miss": 0.0 if row["predicted_cell_realized_hit"] else 1.0} for row in items],
                    "descriptor_uncertainty",
                    "cell_miss",
                ),
            }
        )
    return out


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Acquisition Surrogate Calibration Audit",
        "",
        "This audit compares selected cheap pre-screen predictions with official-driver continuation outcomes.",
        "",
        "## Aggregate",
        "",
        "| Algorithm | Records | Pred update | Actual update | Pred cell=realized | Target hit | Pred gain | Actual gain | Likelihood MAE | Pred gain corr | Likelihood corr | Unc-error corr |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report.get("aggregate", []):
        lines.append(
            f"| {row['algorithm']} | {row['records']} | "
            f"{float(row['predicted_update_rate']):.4f} | {float(row['actual_update_rate']):.4f} | "
            f"{float(row['predicted_realized_cell_hit_rate']):.4f} | {float(row['target_cell_hit_rate']):.4f} | "
            f"{float(row['predicted_archive_gain_mean']):.4f} | {float(row['actual_archive_gain_mean']):.4f} | "
            f"{float(row['likelihood_mae']):.6f} | {float(row['pred_gain_actual_gain_corr']):.4f} | "
            f"{float(row['pred_likelihood_actual_likelihood_corr']):.4f} | "
            f"{float(row['response_uncertainty_likelihood_error_corr']):.4f} |"
        )
    lines.extend(["", "## Interpretation", ""])
    for item in report.get("interpretation", []):
        lines.append(f"- {item}")
    lines.extend(["", "## Limits", ""])
    for item in report.get("limits", []):
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    patterns = args.input_glob or DEFAULT_INPUT_GLOBS
    paths = _expand(root, patterns)
    rows: list[dict[str, Any]] = []
    for path in paths:
        rows.extend(_record_rows(path))
    aggregate = _aggregate(rows)
    by_algorithm = {row["algorithm"]: row for row in aggregate}
    pvoi = next((row for key, row in by_algorithm.items() if "pvoi_response" in key), {})
    lcb = next((row for key, row in by_algorithm.items() if "lcb_response" in key), {})
    response = next(
        (
            row
            for key, row in by_algorithm.items()
            if "learned_official_response_acquisition" in key and "widebank" not in key
        ),
        {},
    )
    interpretation = [
        "This is a mechanism audit over selected continuation candidates, not a new optimizer run.",
        "Read this together with the high-fidelity archive-regret audit: high actual-update rate is insufficient if the updates do not reduce observable archive regret.",
    ]
    if pvoi:
        interpretation.append(
            "Patch103-style PVOI should be treated as a diagnostic if uncertainty correlates with error but not with useful archive gain."
        )
    if lcb and response:
        delta = _float(lcb.get("actual_archive_gain_mean")) - _float(response.get("actual_archive_gain_mean"))
        interpretation.append(
            f"Patch104 LCB actual selected-gain delta versus Patch100 selected response acquisition: {delta:.4f}."
        )
    report = {
        "schema": "md_qd_swarm_acquisition_surrogate_calibration_v1",
        "inputs": {
            "input_glob": patterns,
            "paths": [str(path) for path in paths],
        },
        "selected_rows": rows,
        "aggregate": aggregate,
        "interpretation": interpretation,
        "limits": [
            "Only selected pre-screen variants have official outcomes; rejected cheap variants are not official-evaluated.",
            "Archive gain is reconstructed from each record's old realized cell quality, not from the true high-fidelity optimum.",
            "The audit covers the supplied b36 official-driver continuation records.",
        ],
    }
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "acquisition_surrogate_calibration.json", report)
    _write_csv(output_dir / "acquisition_surrogate_calibration_selected_rows.csv", rows)
    _write_csv(output_dir / "acquisition_surrogate_calibration_aggregate.csv", aggregate)
    (output_dir / "acquisition_surrogate_calibration.md").write_text(_markdown(report), encoding="utf-8")
    print({"output_dir": str(output_dir), "paths": len(paths), "selected_rows": len(rows)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
