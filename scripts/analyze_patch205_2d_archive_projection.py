"""Patch205 two-dimensional archive projection audit.

Patch204 showed that the four hand descriptor dimensions are partly redundant
and that the realized range is compressed for three of the four dimensions. This
script retrospectively replays the same real RL rollout records into smaller
2-D archives. It does not generate new controller evidence.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_GLOBS = [
    "results/patch192_per_agent_gene_executor_smoke/patch195_component_novelty_b72_s23140[1-3]/evaluations.jsonl",
    "results/patch192_per_agent_gene_executor_smoke/patch201_archive_cell_novelty_b72_s23140[1-3]/evaluations.jsonl",
    "results/patch192_per_agent_gene_executor_smoke/patch202_patch195_fixed_b72_10seed_s2314*/evaluations.jsonl",
]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-glob", action="append", default=None)
    parser.add_argument("--output-dir", default="paper_notes/patch205_2d_archive_projection_2026-06-23")
    parser.add_argument("--bins", default="2,3,4")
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


def _descriptor(record: dict[str, Any]) -> tuple[float, ...]:
    values = ((record.get("descriptor") or {}).get("values") or [])
    return tuple(float(x) for x in values)


def _quality(record: dict[str, Any]) -> float:
    if "quality" in record:
        return float(record["quality"])
    metrics = record.get("metrics") or {}
    return float(metrics.get("success_rate", 0.0)) + 0.35 * float(metrics.get("coverage_rate", 0.0))


def _run_id_from_path(path: Path) -> str:
    return path.parent.name


def _family_from_run(run_id: str) -> str:
    if run_id.startswith("patch195_"):
        return "patch195_recent_memory"
    if run_id.startswith("patch201_"):
        return "patch201_archive_cell"
    if run_id.startswith("patch202_"):
        return "patch202_patch195_10seed"
    return "other"


def _load_records(patterns: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for pattern in patterns:
        for path_text in sorted(glob.glob(str(ROOT / pattern))):
            path = Path(path_text)
            run_id = _run_id_from_path(path)
            for index, record in enumerate(_read_jsonl(path)):
                item = dict(record)
                item["_source_path"] = str(path)
                item["_run_id"] = run_id
                item["_family"] = _family_from_run(run_id)
                item["_row_index"] = index
                item["_descriptor"] = _descriptor(item)
                item["_quality"] = _quality(item)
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


def _project(record: dict[str, Any], mode: str) -> tuple[float, ...]:
    descriptor = record["_descriptor"]
    metrics = record.get("metrics") or {}
    communication = float(descriptor[2])
    coverage = float(metrics.get("coverage_rate", metrics.get("vmas_targets_covered", 0.0) / max(1.0, metrics.get("vmas_n_targets", 1.0))))
    targets = float(metrics.get("vmas_targets_covered", 0.0)) / max(1.0, float(metrics.get("vmas_n_targets", 1.0)))
    compactness = float(descriptor[0])
    dispersion = float(descriptor[1])
    aggressiveness = float(descriptor[3])
    if mode == "4d_original":
        return tuple(float(x) for x in descriptor)
    if mode == "comm_coverage":
        return (communication, coverage)
    if mode == "comm_targets":
        return (communication, targets)
    if mode == "comm_aggressiveness":
        return (communication, aggressiveness)
    if mode == "compact_comm":
        return (compactness, communication)
    if mode == "dispersion_comm":
        return (dispersion, communication)
    raise ValueError(f"unknown projection mode: {mode}")


def _cell_id(values: tuple[float, ...], bins: int) -> tuple[int, ...]:
    return tuple(int(max(0, min(bins - 1, value * bins))) for value in values)


def _pairwise_mean(arr: np.ndarray) -> float:
    if len(arr) < 2:
        return 0.0
    values = []
    for i in range(len(arr)):
        for j in range(i + 1, len(arr)):
            values.append(float(np.linalg.norm(arr[i] - arr[j])))
    return float(np.mean(values)) if values else 0.0


def _entropy_norm(cells: list[tuple[int, ...]]) -> float:
    if not cells:
        return 0.0
    counts = Counter(cells)
    probs = np.asarray([count / len(cells) for count in counts.values()], dtype=float)
    entropy = -float(np.sum(probs * np.log(np.maximum(probs, 1e-12))))
    max_entropy = float(np.log(max(1, len(counts))))
    return entropy / max_entropy if max_entropy > 1e-12 else 0.0


def _archive_summary(records: list[dict[str, Any]], *, mode: str, bins: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    cells: dict[tuple[int, ...], dict[str, Any]] = {}
    projected_rows = []
    for record in records:
        projection = _project(record, mode)
        cell = _cell_id(projection, bins)
        projected_rows.append(
            {
                "candidate_id": record.get("candidate_id", ""),
                "quality": record["_quality"],
                "projection": json.dumps(projection),
                "cell": json.dumps(cell),
            }
        )
        old = cells.get(cell)
        if old is None or record["_quality"] > old["_quality"]:
            cells[cell] = record
    elites = list(cells.values())
    projected = np.asarray([_project(row, mode) for row in records], dtype=float)
    elite_projected = np.asarray([_project(row, mode) for row in elites], dtype=float) if elites else np.zeros((0, 2))
    all_cells = [_cell_id(tuple(item), bins) for item in projected]
    summary = {
        "projection": mode,
        "bins": int(bins),
        "candidate_count": int(len(records)),
        "archive_dims": int(len(_project(records[0], mode))) if records else 0,
        "max_cells": int(bins ** (len(_project(records[0], mode)) if records else 0)),
        "cell_count": int(len(cells)),
        "fill_ratio": float(len(cells) / max(1, bins ** (len(_project(records[0], mode)) if records else 0))),
        "qd_score": float(sum(max(0.0, row["_quality"]) for row in elites)),
        "quality_mean": float(np.mean([row["_quality"] for row in elites])) if elites else 0.0,
        "quality_max": float(max([row["_quality"] for row in elites], default=0.0)),
        "candidate_projection_spread": _pairwise_mean(projected),
        "elite_projection_spread": _pairwise_mean(elite_projected),
        "candidate_cell_entropy_norm": _entropy_norm(all_cells),
    }
    return summary, projected_rows


def _aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int, str], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((str(row["family"]), int(row["bins"]), str(row["projection"])), []).append(row)
    keys = [
        "cell_count",
        "fill_ratio",
        "qd_score",
        "quality_mean",
        "quality_max",
        "candidate_projection_spread",
        "elite_projection_spread",
        "candidate_cell_entropy_norm",
    ]
    out = []
    for (family, bins, projection), items in sorted(grouped.items()):
        row: dict[str, Any] = {"family": family, "bins": bins, "projection": projection, "runs": len(items)}
        for key in keys:
            row[f"mean_{key}"] = float(np.mean([float(item[key]) for item in items]))
            row[f"median_{key}"] = float(np.median([float(item[key]) for item in items]))
        out.append(row)
    return out


def _markdown(contract: dict[str, Any], aggregate_rows: list[dict[str, Any]]) -> str:
    preferred = [row for row in aggregate_rows if row["projection"] in {"4d_original", "comm_coverage", "comm_targets"}]
    lines = [
        "# Patch205 2D archive projection audit",
        "",
        "Retrospective replay over real RL rollout records only.",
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
        "## Main comparison",
        "",
        "| Family | Bins | Projection | Runs | Mean cells | Mean fill | Mean QD | Mean entropy |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in preferred:
        lines.append(
            "| {family} | {bins} | {projection} | {runs} | {mean_cell_count:.4f} | {mean_fill_ratio:.4f} | "
            "{mean_qd_score:.4f} | {mean_candidate_cell_entropy_norm:.4f} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            "```text",
            "2D archive projection is only a retrospective archive audit here.",
            "communication_load x coverage_rate and communication_load x targets_covered are diagnostic-only projections.",
            "They must not be promoted to formal archive axes because coverage/targets are task-quality metrics.",
            "The actor still must remain gene-conditioned and descriptor-target-free.",
            "A formal smaller archive still needs two non-quality, gene-controllable, physically realized behavior axes.",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    args = build_argparser().parse_args()
    patterns = args.input_glob or DEFAULT_GLOBS
    bins_values = [int(item.strip()) for item in str(args.bins).split(",") if item.strip()]
    records = _load_records(patterns)
    if not records:
        raise RuntimeError("no records matched Patch205 input globs")
    contract = _audit_contract(records)
    if not (
        contract["records"]
        == contract["uses_rl_policy_true"]
        == contract["uses_analytic_trajectory_false"]
        == contract["uses_handwritten_controller_false"]
        == contract["policy_input_excludes_descriptor_target"]
    ):
        raise RuntimeError(f"contract failed; refusing archive projection audit over mixed/non-RL records: {contract}")
    by_run: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in records:
        by_run.setdefault((row["_family"], row["_run_id"]), []).append(row)
    modes = [
        "4d_original",
        "comm_coverage",
        "comm_targets",
        "comm_aggressiveness",
        "compact_comm",
        "dispersion_comm",
    ]
    detail_rows = []
    selected_rows = []
    for (family, run_id), rows in sorted(by_run.items()):
        for bins in bins_values:
            for mode in modes:
                summary, projected = _archive_summary(rows, mode=mode, bins=bins)
                summary["family"] = family
                summary["run_id"] = run_id
                detail_rows.append(summary)
                for item in projected:
                    selected_rows.append({"family": family, "run_id": run_id, "bins": bins, "projection_mode": mode, **item})
    aggregate_rows = _aggregate(detail_rows)
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "md_qd_swarm_patch205_2d_archive_projection_v1",
        "description": "Retrospective replay of real RL rollout records into 2D archive projections.",
        "input_patterns": patterns,
        "contract": contract,
        "detail": detail_rows,
        "aggregate": aggregate_rows,
    }
    _write_json(output_dir / "patch205_2d_archive_projection.json", payload)
    _write_csv(output_dir / "detail_by_run.csv", detail_rows)
    _write_csv(output_dir / "aggregate.csv", aggregate_rows)
    _write_csv(output_dir / "projected_records.csv", selected_rows)
    report = _markdown(contract, aggregate_rows)
    (output_dir / "patch205_2d_archive_projection.md").write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
