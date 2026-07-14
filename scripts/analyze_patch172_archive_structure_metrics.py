"""Patch172 archive structure metrics.

The goal is to audit whether high coverage/QD comes from meaningful behavioral
spread or from many redundant candidates landing in nearby cells. These metrics
are diagnostic only: they do not prove real role emergence because the cf2x
trajectory evaluator does not expose per-agent policy traces.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from mdqd.io import write_json


DESCRIPTOR_KEYS = (
    "formation_compactness",
    "search_dispersion",
    "communication_load",
    "path_aggressiveness",
)

METRIC_BEHAVIOR_KEYS = (
    "success_rate",
    "coverage_rate",
    "formation_error",
    "formation_tracking_error_m",
    "final_pairwise_mean_m",
    "final_pairwise_min_m",
    "runtime_message_density",
    "communication_runtime_neighbor_count_mean",
    "path_cost",
    "completion_time",
    "constraint_violation",
)

GENE_PROXY_KEYS = (
    "leader_ratio",
    "scout_ratio",
    "relay_ratio",
    "role_switch_threshold",
    "neighbor_top_k",
    "communication_radius",
    "dropout_rate",
    "message_delay",
    "formation_spacing_m",
    "target_speed_mps",
    "aggressiveness_factor",
    "formation_weight",
    "communication_penalty",
)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-glob",
        action="append",
        default=["results/patch170_b120_*_b120_s*/evaluations.jsonl"],
        help="Evaluation JSONL glob. Can be repeated.",
    )
    parser.add_argument("--output-dir", default="paper_notes/patch172_archive_structure_metrics")
    parser.add_argument("--bins", type=int, default=6)
    parser.add_argument("--min-cell-samples", type=int, default=2)
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _algorithm_from_run_dir(path: Path) -> str:
    summary = path.parent / "run_summary.json"
    if summary.exists():
        try:
            payload = json.loads(summary.read_text(encoding="utf-8"))
            algorithm = str(payload.get("algorithm") or "")
            if algorithm:
                return algorithm
        except json.JSONDecodeError:
            pass
    name = path.parent.name
    if "_b120_s" in name:
        return name.split("_b120_s")[0].replace("patch170_b120_", "")
    return name


def _seed_from_run_dir(path: Path) -> int:
    name = path.parent.name
    if "_s" in name:
        try:
            return int(name.rsplit("_s", 1)[1])
        except ValueError:
            return -1
    return -1


def _descriptor(record: dict[str, Any]) -> list[float]:
    descriptor = record.get("descriptor") or {}
    values = descriptor.get("values") if isinstance(descriptor, dict) else None
    if isinstance(values, list) and len(values) >= 4:
        return [float(value) for value in values[:4]]
    metrics = record.get("metrics") or {}
    return [float(metrics.get(key, 0.0)) for key in DESCRIPTOR_KEYS]


def _cell(values: list[float], bins: int) -> tuple[int, ...]:
    return tuple(int(max(0, min(bins - 1, float(value) * bins))) for value in values)


def _quality(record: dict[str, Any]) -> float:
    return float(record.get("quality", record.get("official_alignment_score", 0.0)))


def _vector_from_keys(source: dict[str, Any], keys: tuple[str, ...]) -> np.ndarray:
    return np.asarray([float(source.get(key, 0.0)) for key in keys], dtype=float)


def _safe_mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def _safe_std(values: list[float]) -> float:
    return float(np.std(values)) if values else 0.0


def _pairwise_mean_distance(arr: np.ndarray) -> float:
    if arr.shape[0] < 2:
        return 0.0
    dists = []
    for i in range(arr.shape[0]):
        for j in range(i + 1, arr.shape[0]):
            dists.append(float(np.linalg.norm(arr[i] - arr[j])))
    return _safe_mean(dists)


def _normalized_entropy(cells: list[tuple[int, ...]], bins: int) -> float:
    if not cells:
        return 0.0
    counts: dict[tuple[int, ...], int] = {}
    for cell in cells:
        counts[cell] = counts.get(cell, 0) + 1
    probs = np.asarray(list(counts.values()), dtype=float)
    probs /= max(1.0, float(np.sum(probs)))
    entropy = float(-np.sum(probs * np.log(probs + 1e-12)))
    return float(entropy / max(1e-12, math.log(bins**4)))


def _load_rows(root: Path, patterns: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for pattern in patterns:
        resolved = str((root / pattern).resolve()) if not Path(pattern).is_absolute() else pattern
        for path_text in glob.glob(resolved):
            path = Path(path_text)
            if path in seen or not path.is_file():
                continue
            seen.add(path)
            algorithm = _algorithm_from_run_dir(path)
            seed = _seed_from_run_dir(path)
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    descriptor = _descriptor(record)
                    metrics = record.get("metrics") or {}
                    values = record.get("values") or {}
                    rows.append(
                        {
                            "algorithm": algorithm,
                            "seed": seed,
                            "candidate_id": str(record.get("candidate_id", "")),
                            "descriptor": descriptor,
                            "cell": _cell(descriptor, 6),
                            "quality": _quality(record),
                            "metrics": metrics if isinstance(metrics, dict) else {},
                            "values": values if isinstance(values, dict) else {},
                            "archive_updated": bool(record.get("archive_updated", False)),
                            "source": str(record.get("source", "")),
                        }
                    )
    return rows


def _cell_elites(rows: list[dict[str, Any]], bins: int) -> list[dict[str, Any]]:
    best: dict[tuple[int, ...], dict[str, Any]] = {}
    for row in rows:
        cell = _cell(row["descriptor"], bins)
        old = best.get(cell)
        if old is None or float(row["quality"]) > float(old["quality"]):
            best[cell] = row
    return list(best.values())


def _summarize_group(rows: list[dict[str, Any]], bins: int, min_cell_samples: int) -> dict[str, Any]:
    descriptors = np.asarray([row["descriptor"] for row in rows], dtype=float) if rows else np.zeros((0, 4), dtype=float)
    cells = [_cell(row["descriptor"], bins) for row in rows]
    elites = _cell_elites(rows, bins)
    elite_descriptors = np.asarray([row["descriptor"] for row in elites], dtype=float) if elites else np.zeros((0, 4), dtype=float)

    cell_rows: dict[tuple[int, ...], list[dict[str, Any]]] = defaultdict(list)
    for row, cell in zip(rows, cells):
        cell_rows[cell].append(row)

    intra_descriptor = []
    intra_metric = []
    intra_gene = []
    multi_sample_cells = 0
    for items in cell_rows.values():
        if len(items) < min_cell_samples:
            continue
        multi_sample_cells += 1
        desc = np.asarray([item["descriptor"] for item in items], dtype=float)
        metric = np.asarray([_vector_from_keys(item["metrics"], METRIC_BEHAVIOR_KEYS) for item in items], dtype=float)
        gene = np.asarray([_vector_from_keys(item["values"], GENE_PROXY_KEYS) for item in items], dtype=float)
        intra_descriptor.append(_pairwise_mean_distance(desc))
        intra_metric.append(_pairwise_mean_distance(metric))
        intra_gene.append(_pairwise_mean_distance(gene))

    role_ratios = np.asarray(
        [
            [
                float(row["values"].get("leader_ratio", 0.0)),
                float(row["values"].get("scout_ratio", 0.0)),
                float(row["values"].get("relay_ratio", 0.0)),
                float(row["values"].get("role_switch_threshold", 0.0)),
            ]
            for row in rows
        ],
        dtype=float,
    )
    if role_ratios.size:
        role_proxy_variance = float(np.mean(np.var(role_ratios, axis=0)))
        role_proxy_entropy = _safe_mean(
            [
                float(-np.sum((np.abs(vec) / max(1e-12, float(np.sum(np.abs(vec))))) * np.log(np.abs(vec) / max(1e-12, float(np.sum(np.abs(vec)))) + 1e-12)))
                for vec in role_ratios[:, :3]
            ]
        )
    else:
        role_proxy_variance = 0.0
        role_proxy_entropy = 0.0

    archive_updates = [row for row in rows if row["archive_updated"]]
    return {
        "records": len(rows),
        "candidate_unique_cells": len(set(cells)),
        "candidate_descriptor_entropy": _normalized_entropy(cells, bins),
        "candidate_descriptor_pairwise_distance": _pairwise_mean_distance(descriptors),
        "archive_cells_by_recomputed_elites": len(elites),
        "archive_elite_descriptor_entropy": _normalized_entropy([_cell(row["descriptor"], bins) for row in elites], bins),
        "archive_elite_inter_cell_distance": _pairwise_mean_distance(elite_descriptors),
        "archive_update_rate": len(archive_updates) / max(1, len(rows)),
        "quality_mean": _safe_mean([float(row["quality"]) for row in rows]),
        "quality_std": _safe_std([float(row["quality"]) for row in rows]),
        "quality_best": max([float(row["quality"]) for row in rows] or [0.0]),
        "multi_sample_cells": multi_sample_cells,
        "intra_cell_descriptor_diversity": _safe_mean(intra_descriptor),
        "intra_cell_metric_diversity": _safe_mean(intra_metric),
        "intra_cell_gene_proxy_diversity": _safe_mean(intra_gene),
        "role_gene_proxy_variance": role_proxy_variance,
        "role_gene_proxy_entropy": role_proxy_entropy,
        "success_mean": _safe_mean([float(row["metrics"].get("success_rate", 0.0)) for row in rows]),
        "constraint_violation_mean": _safe_mean([float(row["metrics"].get("constraint_violation", 0.0)) for row in rows]),
    }


def _aggregate(rows: list[dict[str, Any]], bins: int, min_cell_samples: int) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["algorithm"])].append(row)
    out = []
    for algorithm, items in grouped.items():
        by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for item in items:
            by_seed[int(item["seed"])].append(item)
        seed_summaries = [_summarize_group(seed_rows, bins, min_cell_samples) for seed_rows in by_seed.values()]
        keys = sorted(seed_summaries[0].keys()) if seed_summaries else []
        aggregate = {"algorithm": algorithm, "runs": len(seed_summaries)}
        for key in keys:
            values = [float(summary[key]) for summary in seed_summaries if isinstance(summary.get(key), (int, float))]
            aggregate[f"{key}_mean"] = _safe_mean(values)
            aggregate[f"{key}_std"] = _safe_std(values)
        out.append(aggregate)
    return sorted(out, key=lambda item: float(item.get("archive_cells_by_recomputed_elites_mean", 0.0)), reverse=True)


def _write_note(output_dir: Path, aggregate_rows: list[dict[str, Any]], rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Patch172 Archive Structure Metrics",
        "",
        "This audit checks whether archive coverage is accompanied by descriptor spread and candidate-pool structure.",
        "",
        "Important limitation: role metrics are gene/communication proxies only. They do not prove true per-agent role emergence.",
        "",
        "## Aggregate",
        "",
        "| Algorithm | Runs | records | archive cells | candidate entropy | elite entropy | elite inter-cell dist | intra-cell metric div | intra-cell gene proxy div | role proxy var | success | violation |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate_rows:
        lines.append(
            "| {algorithm} | {runs} | {records_mean:.1f} | {archive_cells_by_recomputed_elites_mean:.1f} | {candidate_descriptor_entropy_mean:.4f} | {archive_elite_descriptor_entropy_mean:.4f} | {archive_elite_inter_cell_distance_mean:.4f} | {intra_cell_metric_diversity_mean:.4f} | {intra_cell_gene_proxy_diversity_mean:.4f} | {role_gene_proxy_variance_mean:.4f} | {success_mean_mean:.4f} | {constraint_violation_mean_mean:.4f} |".format(
                **row
            )
        )
    best_cells = aggregate_rows[0]["algorithm"] if aggregate_rows else "none"
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            f"- Highest recomputed elite-cell count in this input set: `{best_cells}`.",
            "- `candidate_descriptor_entropy` measures how broadly the evaluated pool spreads over descriptor bins.",
            "- `archive_elite_inter_cell_distance` measures spread among final per-cell elites.",
            "- `intra_cell_metric_diversity` is a same-cell behavioral-metric proxy; higher means same descriptor cell still contains varied metric signatures.",
            "- `role_gene_proxy_variance` and `role_gene_proxy_entropy` are only role-gene proxies from candidate parameters; they cannot be cited as agent specialization.",
            "",
            "## Guard",
            "",
            "Patch172 is an audit. It should not change acquisition by itself and should not be used to claim decentralized role emergence.",
        ]
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "patch172_archive_structure_metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    rows = _load_rows(root, args.input_glob)
    aggregate_rows = _aggregate(rows, int(args.bins), int(args.min_cell_samples))
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "patch172_archive_structure_metrics.json", {"aggregate": aggregate_rows, "record_count": len(rows)})
    _write_note(output_dir, aggregate_rows, rows)
    print(json.dumps({"record_count": len(rows), "aggregate": aggregate_rows[:5]}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
