"""Patch118 descriptor-validity audit for official-driver archives.

The theory contract in Patch117 requires the four hand-designed descriptor
dimensions to be treated as hypotheses, not as unquestioned ground truth. This
script audits whether descriptor cells carry measurable information about
official/high-fidelity outcomes and fidelity gaps on the current Patch100
SAREnv official-driver archive records.
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from mdqd.io import write_json


DEFAULT_INPUT_GLOBS = [
    "results/patch100_official_response_surrogate_b72_20260620_"
    "mdqdage2adaptiveportfoliolearnedofficialresponseacquisition_b72_s*/evaluations.jsonl"
]
DEFAULT_OUTPUT_DIR = "paper_notes/patch118_descriptor_validity"
DESCRIPTOR_NAMES = [
    "formation_compactness",
    "search_dispersion",
    "communication_load",
    "path_aggressiveness",
]
TARGETS = [
    "quality",
    "official_likelihood_norm",
    "official_likelihood",
    "official_victim_found_rate",
    "official_area_km2",
    "delta_norm_quality",
    "archive_updated_float",
]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-glob", action="append", default=None)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--bins", type=int, default=6)
    parser.add_argument("--target-bins", type=int, default=5)
    parser.add_argument("--include-component-runs", action="store_true")
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def expand_inputs(root: Path, patterns: list[str], include_component_runs: bool) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        paths.extend(Path(item) for item in glob.glob(str(root / pattern), recursive=True))
    unique = sorted(set(path for path in paths if path.exists()))
    if include_component_runs:
        return unique
    return [path for path in unique if "__" not in path.parent.name]


def descriptor_cell(values: list[float], bins: int, omit_index: int | None = None) -> tuple[int, ...]:
    coords: list[int] = []
    for index, value in enumerate(values):
        if omit_index is not None and index == omit_index:
            continue
        clipped = min(1.0, max(0.0, float(value)))
        coords.append(min(bins - 1, int(math.floor(clipped * bins))))
    return tuple(coords)


def cell_id(cell: tuple[int, ...]) -> str:
    return "_".join(str(item) for item in cell)


def stable_record_key(record: dict[str, Any], cell: tuple[int, ...]) -> str:
    payload = {
        "candidate_id": record.get("candidate_id"),
        "values": record.get("values") or {},
        "descriptor": (record.get("descriptor") or {}).get("values") or [],
        "metrics": record.get("metrics") or {},
        "cell": cell,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(encoded.encode("utf-8")).hexdigest()


def seed_from_path(path: Path) -> int | None:
    match = re.search(r"_s(\d+)(?:$|_)", path.parent.name)
    return int(match.group(1)) if match else None


def load_records(root: Path, patterns: list[str], bins: int, include_component_runs: bool) -> tuple[list[dict[str, Any]], list[Path], dict[str, Any]]:
    paths = expand_inputs(root, patterns, include_component_runs)
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    duplicates = 0
    skipped = 0
    for path in paths:
        for record in read_jsonl(path):
            descriptor = (record.get("descriptor") or {}).get("values") or []
            metrics = record.get("metrics") or {}
            if len(descriptor) != 4 or not metrics:
                skipped += 1
                continue
            descriptor_values = [float(item) for item in descriptor]
            full_cell = descriptor_cell(descriptor_values, bins)
            key = stable_record_key(record, full_cell)
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            quality = float(record.get("quality", 0.0))
            official_norm = float(metrics.get("official_likelihood_norm", metrics.get("official_likelihood", 0.0)))
            rows.append(
                {
                    "path": str(path),
                    "run_dir": str(path.parent),
                    "run_name": path.parent.name,
                    "seed": seed_from_path(path),
                    "candidate_id": str(record.get("candidate_id", "")),
                    "source": str(record.get("source", "")),
                    "portfolio_component": str(record.get("portfolio_component", "")),
                    "descriptor_values": descriptor_values,
                    "cell": full_cell,
                    "cell_id": cell_id(full_cell),
                    "quality": quality,
                    "official_likelihood_norm": official_norm,
                    "official_likelihood": float(metrics.get("official_likelihood", 0.0)),
                    "official_victim_found_rate": float(metrics.get("official_victim_found_rate", 0.0)),
                    "official_area_km2": float(metrics.get("official_area_km2", 0.0)),
                    "delta_norm_quality": official_norm - quality,
                    "archive_updated_float": 1.0 if record.get("archive_updated", False) else 0.0,
                    "archive_updated": bool(record.get("archive_updated", False)),
                }
            )
    summary = {
        "input_path_count": len(paths),
        "raw_record_count_after_filter": len(rows) + duplicates,
        "kept_record_count": len(rows),
        "duplicate_records_skipped": duplicates,
        "skipped_records": skipped,
        "run_count": len({row["run_name"] for row in rows}),
        "seeds": sorted({int(row["seed"]) for row in rows if row["seed"] is not None}),
    }
    return rows, paths, summary


def shannon_entropy(counts: list[int]) -> float:
    total = float(sum(counts))
    if total <= 0.0:
        return 0.0
    entropy = 0.0
    for count in counts:
        if count <= 0:
            continue
        p = float(count) / total
        entropy -= p * math.log(p)
    return entropy


def rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        rank = (start + end - 1) / 2.0 + 1.0
        ranks[order[start:end]] = rank
        start = end
    return ranks


def pearson(xs: np.ndarray, ys: np.ndarray) -> float | None:
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    x = xs.astype(float)
    y = ys.astype(float)
    x = x - x.mean()
    y = y - y.mean()
    denom = float(np.sqrt(np.sum(x * x) * np.sum(y * y)))
    if denom <= 1e-12:
        return None
    return float(np.sum(x * y) / denom)


def spearman(xs: np.ndarray, ys: np.ndarray) -> float | None:
    if len(xs) < 3 or len(set(xs.tolist())) < 2 or len(set(ys.tolist())) < 2:
        return None
    return pearson(rankdata(xs), rankdata(ys))


def target_bins(values: np.ndarray, bins: int) -> np.ndarray:
    if len(values) == 0 or len(set(values.tolist())) <= 1:
        return np.zeros(len(values), dtype=int)
    quantiles = np.linspace(0.0, 1.0, bins + 1)[1:-1]
    edges = np.unique(np.quantile(values, quantiles))
    if len(edges) == 0:
        return np.zeros(len(values), dtype=int)
    return np.searchsorted(edges, values, side="right").astype(int)


def mutual_information(x_bins: np.ndarray, y_bins: np.ndarray) -> tuple[float, float]:
    if len(x_bins) == 0 or len(x_bins) != len(y_bins):
        return 0.0, 0.0
    joint: Counter[tuple[int, int]] = Counter(zip(x_bins.astype(int).tolist(), y_bins.astype(int).tolist()))
    x_counts: Counter[int] = Counter(x_bins.astype(int).tolist())
    y_counts: Counter[int] = Counter(y_bins.astype(int).tolist())
    n = float(len(x_bins))
    mi = 0.0
    for (x, y), count in joint.items():
        pxy = count / n
        px = x_counts[x] / n
        py = y_counts[y] / n
        if pxy > 0.0 and px > 0.0 and py > 0.0:
            mi += pxy * math.log(pxy / (px * py))
    hy = shannon_entropy(list(y_counts.values()))
    normalized = mi / hy if hy > 1e-12 else 0.0
    return float(mi), float(normalized)


def pairwise_reversal_rate(low: np.ndarray, high: np.ndarray, max_pairs: int = 20000) -> float:
    n = len(low)
    if n < 2:
        return 0.0
    pairs = list(combinations(range(n), 2))
    if len(pairs) > max_pairs:
        step = max(1, len(pairs) // max_pairs)
        pairs = pairs[::step][:max_pairs]
    comparable = 0
    reversed_pairs = 0
    for i, j in pairs:
        low_delta = low[i] - low[j]
        high_delta = high[i] - high[j]
        if abs(low_delta) <= 1e-12 or abs(high_delta) <= 1e-12:
            continue
        comparable += 1
        if low_delta * high_delta < 0.0:
            reversed_pairs += 1
    return reversed_pairs / comparable if comparable else 0.0


def eta_squared(groups: list[str], values: np.ndarray) -> float:
    if len(values) < 2:
        return 0.0
    grand = float(values.mean())
    total = float(np.sum((values - grand) ** 2))
    if total <= 1e-12:
        return 0.0
    grouped: defaultdict[str, list[float]] = defaultdict(list)
    for group, value in zip(groups, values):
        grouped[group].append(float(value))
    between = 0.0
    for items in grouped.values():
        arr = np.asarray(items, dtype=float)
        between += len(arr) * float((arr.mean() - grand) ** 2)
    return between / total


def archive_summary(rows: list[dict[str, Any]], bins: int) -> dict[str, Any]:
    cell_counts = Counter(row["cell_id"] for row in rows)
    capacity = bins ** 4
    entropy = shannon_entropy(list(cell_counts.values()))
    return {
        "record_count": len(rows),
        "unique_cell_count": len(cell_counts),
        "archive_capacity": capacity,
        "coverage": len(cell_counts) / capacity,
        "archive_entropy": entropy,
        "archive_entropy_capacity_fraction": entropy / math.log(capacity) if capacity > 1 else 0.0,
        "archive_entropy_occupied_fraction": entropy / math.log(len(cell_counts)) if len(cell_counts) > 1 else 0.0,
        "singleton_cell_fraction": sum(1 for count in cell_counts.values() if count == 1) / max(1, len(cell_counts)),
        "sparse_cell_fraction_lt3": sum(1 for count in cell_counts.values() if count < 3) / max(1, len(cell_counts)),
        "top_cells": [{"cell_id": key, "count": value} for key, value in cell_counts.most_common(12)],
    }


def dimension_occupancy(rows: list[dict[str, Any]], bins: int) -> list[dict[str, Any]]:
    arr = np.asarray([row["descriptor_values"] for row in rows], dtype=float)
    out: list[dict[str, Any]] = []
    for idx, name in enumerate(DESCRIPTOR_NAMES):
        values = arr[:, idx]
        binned = np.asarray([descriptor_cell(row["descriptor_values"], bins)[idx] for row in rows], dtype=int)
        counts = Counter(binned.tolist())
        out.append(
            {
                "descriptor": name,
                "min": float(values.min()),
                "max": float(values.max()),
                "mean": float(values.mean()),
                "std": float(values.std(ddof=0)),
                "occupied_bin_count": len(counts),
                "bin_entropy": shannon_entropy(list(counts.values())),
                "bin_entropy_fraction": shannon_entropy(list(counts.values())) / math.log(bins) if bins > 1 else 0.0,
                "bin_counts": {str(key): value for key, value in sorted(counts.items())},
            }
        )
    return out


def relationship_rows(rows: list[dict[str, Any]], bins: int, target_bin_count: int) -> list[dict[str, Any]]:
    descriptors = np.asarray([row["descriptor_values"] for row in rows], dtype=float)
    descriptor_bins = np.asarray([descriptor_cell(row["descriptor_values"], bins) for row in rows], dtype=int)
    out: list[dict[str, Any]] = []
    for idx, name in enumerate(DESCRIPTOR_NAMES):
        x = descriptors[:, idx]
        x_bins = descriptor_bins[:, idx]
        for target in TARGETS:
            y = np.asarray([float(row[target]) for row in rows], dtype=float)
            y_bins = target_bins(y, target_bin_count)
            mi, nmi = mutual_information(x_bins, y_bins)
            out.append(
                {
                    "descriptor": name,
                    "target": target,
                    "spearman": spearman(x, y),
                    "mutual_information": mi,
                    "normalized_mutual_information": nmi,
                    "target_std": float(y.std(ddof=0)),
                }
            )
    return out


def cell_consistency_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    grouped: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["cell_id"]].append(row)
    cell_rows: list[dict[str, Any]] = []
    for cell, items in sorted(grouped.items()):
        record: dict[str, Any] = {"cell_id": cell, "count": len(items)}
        for target in TARGETS:
            values = np.asarray([float(row[target]) for row in items], dtype=float)
            record[f"{target}_mean"] = float(values.mean())
            record[f"{target}_std"] = float(values.std(ddof=0))
        cell_rows.append(record)
    repeated = [row for row in cell_rows if int(row["count"]) >= 2]
    summary: dict[str, Any] = {
        "cell_count": len(cell_rows),
        "repeated_cell_count": len(repeated),
    }
    groups = [row["cell_id"] for row in rows]
    for target in ["official_likelihood_norm", "quality", "delta_norm_quality", "archive_updated_float"]:
        values = np.asarray([float(row[target]) for row in rows], dtype=float)
        summary[f"{target}_eta_squared_by_full_cell"] = eta_squared(groups, values)
        if repeated:
            std_values = [float(row[f"{target}_std"]) for row in repeated]
            summary[f"{target}_mean_within_repeated_cell_std"] = float(np.mean(std_values))
        else:
            summary[f"{target}_mean_within_repeated_cell_std"] = 0.0
    return cell_rows, summary


def ablation_rows(rows: list[dict[str, Any]], bins: int) -> list[dict[str, Any]]:
    full_groups = [row["cell_id"] for row in rows]
    official = np.asarray([float(row["official_likelihood_norm"]) for row in rows], dtype=float)
    delta = np.asarray([float(row["delta_norm_quality"]) for row in rows], dtype=float)
    full_eta_official = eta_squared(full_groups, official)
    full_eta_delta = eta_squared(full_groups, delta)

    full_cell_best: dict[str, float] = {}
    for row in rows:
        full_cell_best[row["cell_id"]] = max(full_cell_best.get(row["cell_id"], -1e9), float(row["official_likelihood_norm"]))
    full_qd = sum(full_cell_best.values())

    out: list[dict[str, Any]] = []
    for omit_idx, name in enumerate(DESCRIPTOR_NAMES):
        ablated_groups = [cell_id(descriptor_cell(row["descriptor_values"], bins, omit_idx)) for row in rows]
        ablated_to_full: defaultdict[str, set[str]] = defaultdict(set)
        for group, row in zip(ablated_groups, rows):
            ablated_to_full[group].add(row["cell_id"])
        merged_groups = {group: cells for group, cells in ablated_to_full.items() if len(cells) > 1}
        records_in_merged = sum(1 for group in ablated_groups if group in merged_groups)

        ablated_best_full_cell: dict[str, tuple[str, float]] = {}
        for row, group in zip(rows, ablated_groups):
            value = float(row["official_likelihood_norm"])
            if group not in ablated_best_full_cell or value > ablated_best_full_cell[group][1]:
                ablated_best_full_cell[group] = (row["cell_id"], value)
        retained_full_cells = {cell for cell, _ in ablated_best_full_cell.values()}
        dropped_full_cells = set(full_cell_best) - retained_full_cells
        qd_lost_by_merge = sum(full_cell_best[cell] for cell in dropped_full_cells)

        group_ranges: list[float] = []
        delta_ranges: list[float] = []
        for group, cells in merged_groups.items():
            cell_official_means = []
            cell_delta_means = []
            for full_cell in cells:
                members = [row for row in rows if row["cell_id"] == full_cell]
                cell_official_means.append(float(np.mean([row["official_likelihood_norm"] for row in members])))
                cell_delta_means.append(float(np.mean([row["delta_norm_quality"] for row in members])))
            if len(cell_official_means) > 1:
                group_ranges.append(max(cell_official_means) - min(cell_official_means))
                delta_ranges.append(max(cell_delta_means) - min(cell_delta_means))
        eta_official = eta_squared(ablated_groups, official)
        eta_delta = eta_squared(ablated_groups, delta)
        out.append(
            {
                "omitted_descriptor": name,
                "full_cell_count": len(full_cell_best),
                "ablated_cell_count": len(set(ablated_groups)),
                "merged_ablated_group_count": len(merged_groups),
                "record_merge_fraction": records_in_merged / max(1, len(rows)),
                "retained_full_cell_fraction": len(retained_full_cells) / max(1, len(full_cell_best)),
                "dropped_full_cell_count": len(dropped_full_cells),
                "qd_lost_by_merge": qd_lost_by_merge,
                "qd_lost_by_merge_fraction": qd_lost_by_merge / full_qd if full_qd > 1e-12 else 0.0,
                "official_eta_squared": eta_official,
                "official_eta_squared_drop": full_eta_official - eta_official,
                "delta_eta_squared": eta_delta,
                "delta_eta_squared_drop": full_eta_delta - eta_delta,
                "mean_merged_group_official_range": float(np.mean(group_ranges)) if group_ranges else 0.0,
                "mean_merged_group_delta_range": float(np.mean(delta_ranges)) if delta_ranges else 0.0,
            }
        )
    return out


def fidelity_gap_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    quality = np.asarray([float(row["quality"]) for row in rows], dtype=float)
    official = np.asarray([float(row["official_likelihood_norm"]) for row in rows], dtype=float)
    delta = official - quality
    by_cell: defaultdict[str, list[float]] = defaultdict(list)
    for row, value in zip(rows, delta):
        by_cell[row["cell_id"]].append(float(value))
    gap_means = np.asarray([np.mean(items) for items in by_cell.values()], dtype=float)
    return {
        "mean_delta_norm_quality": float(delta.mean()),
        "std_delta_norm_quality": float(delta.std(ddof=0)),
        "min_cell_mean_delta": float(gap_means.min()) if len(gap_means) else 0.0,
        "max_cell_mean_delta": float(gap_means.max()) if len(gap_means) else 0.0,
        "std_cell_mean_delta": float(gap_means.std(ddof=0)) if len(gap_means) else 0.0,
        "quality_official_spearman": spearman(quality, official),
        "quality_official_pairwise_reversal_rate": pairwise_reversal_rate(quality, official),
        "cell_count_with_gap": len(by_cell),
    }


def validity_assessment(
    dataset: dict[str, Any],
    archive: dict[str, Any],
    occupancy: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    ablations: list[dict[str, Any]],
    consistency: dict[str, Any],
) -> dict[str, Any]:
    official_rows = [row for row in relationships if row["target"] == "official_likelihood_norm"]
    delta_rows = [row for row in relationships if row["target"] == "delta_norm_quality"]
    dimension_signal: list[dict[str, Any]] = []
    for name in DESCRIPTOR_NAMES:
        official = next(row for row in official_rows if row["descriptor"] == name)
        delta = next(row for row in delta_rows if row["descriptor"] == name)
        ablation = next(row for row in ablations if row["omitted_descriptor"] == name)
        occ = next(row for row in occupancy if row["descriptor"] == name)
        max_abs_spearman = max(
            abs(float(official.get("spearman") or 0.0)),
            abs(float(delta.get("spearman") or 0.0)),
        )
        max_nmi = max(
            float(official.get("normalized_mutual_information") or 0.0),
            float(delta.get("normalized_mutual_information") or 0.0),
        )
        merge_loss = float(ablation.get("qd_lost_by_merge_fraction", 0.0))
        signal_score = max_abs_spearman + max_nmi + merge_loss
        dimension_signal.append(
            {
                "descriptor": name,
                "occupied_bin_count": occ.get("occupied_bin_count"),
                "std": occ.get("std"),
                "max_abs_spearman_official_or_delta": max_abs_spearman,
                "max_nmi_official_or_delta": max_nmi,
                "qd_lost_by_merge_fraction": merge_loss,
                "signal_score": signal_score,
                "status": "active" if signal_score >= 0.10 and int(occ.get("occupied_bin_count", 0)) >= 2 else "weak",
            }
        )
    active_count = sum(1 for row in dimension_signal if row["status"] == "active")
    complete = (
        int(dataset.get("kept_record_count", 0)) >= 300
        and int(dataset.get("run_count", 0)) >= 5
        and int(archive.get("unique_cell_count", 0)) >= 20
        and all(int(row.get("occupied_bin_count", 0)) >= 2 for row in occupancy)
        and len(relationships) == len(DESCRIPTOR_NAMES) * len(TARGETS)
        and len(ablations) == len(DESCRIPTOR_NAMES)
    )
    if active_count >= 3:
        decision = "keep_as_partial_descriptor_validity_evidence_with_ablation_caveats"
    elif active_count >= 2:
        decision = "keep_as_mixed_descriptor_validity_evidence_requires_learned_descriptor_followup"
    else:
        decision = "keep_as_negative_descriptor_validity_audit_replace_or_learn_descriptors"
    return {
        "audit_complete": bool(complete),
        "decision": decision,
        "active_descriptor_count": active_count,
        "dimension_signal": dimension_signal,
        "reviewer_claim": (
            "Patch118 supports reporting descriptor validity as measured evidence, not as an assumption. "
            "The current descriptors are usable only with the listed caveats; they are not proven optimal."
        ),
        "top_journal_readiness": (
            "insufficient_without_pvoi_ablation_and_larger_official_matrix"
            if active_count < 4
            else "descriptor_axis_evidence_present_but_still_needs_pvoi_ablation"
        ),
        "guards": {
            "records_ge_300": int(dataset.get("kept_record_count", 0)) >= 300,
            "runs_ge_5": int(dataset.get("run_count", 0)) >= 5,
            "unique_cells_ge_20": int(archive.get("unique_cell_count", 0)) >= 20,
            "all_dimensions_occupied": all(int(row.get("occupied_bin_count", 0)) >= 2 for row in occupancy),
            "full_relationship_matrix": len(relationships) == len(DESCRIPTOR_NAMES) * len(TARGETS),
            "full_ablation_matrix": len(ablations) == len(DESCRIPTOR_NAMES),
            "cell_consistency_present": bool(consistency.get("cell_count", 0)),
        },
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Patch118 Descriptor Validity Audit",
        "",
        "This audit tests whether the four descriptor axes are empirically useful under the current SAREnv official-driver records. It is a validity audit, not a new optimizer result.",
        "",
        "## Data",
        "",
        f"- Records: `{report['dataset']['kept_record_count']}`",
        f"- Runs: `{report['dataset']['run_count']}`; seeds `{', '.join(str(item) for item in report['dataset']['seeds'])}`",
        f"- Occupied cells: `{report['archive']['unique_cell_count']}` / `{report['archive']['archive_capacity']}`",
        f"- Archive entropy/capacity: `{report['archive']['archive_entropy_capacity_fraction']:.4f}`",
        f"- Singleton cell fraction: `{report['archive']['singleton_cell_fraction']:.4f}`",
        "",
        "## Descriptor Occupancy",
        "",
        "| Descriptor | Occupied bins | Std | Bin entropy fraction | Min | Max |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in report["dimension_occupancy"]:
        lines.append(
            f"| {row['descriptor']} | {row['occupied_bin_count']} | {float(row['std']):.4f} | "
            f"{float(row['bin_entropy_fraction']):.4f} | {float(row['min']):.4f} | {float(row['max']):.4f} |"
        )
    lines.extend(
        [
            "",
            "## Descriptor Signal",
            "",
            "| Descriptor | Status | Max abs Spearman | Max NMI | QD lost if omitted | Signal score |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in report["assessment"]["dimension_signal"]:
        lines.append(
            f"| {row['descriptor']} | {row['status']} | "
            f"{float(row['max_abs_spearman_official_or_delta']):.4f} | "
            f"{float(row['max_nmi_official_or_delta']):.4f} | "
            f"{float(row['qd_lost_by_merge_fraction']):.4f} | "
            f"{float(row['signal_score']):.4f} |"
        )
    lines.extend(
        [
            "",
            "## Ablation",
            "",
            "| Omitted descriptor | Ablated cells | Merge fraction | Retained full cells | QD lost by merge | Official eta drop | Delta eta drop |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in report["descriptor_ablation"]:
        lines.append(
            f"| {row['omitted_descriptor']} | {row['ablated_cell_count']} | "
            f"{float(row['record_merge_fraction']):.4f} | "
            f"{float(row['retained_full_cell_fraction']):.4f} | "
            f"{float(row['qd_lost_by_merge_fraction']):.4f} | "
            f"{float(row['official_eta_squared_drop']):.4f} | "
            f"{float(row['delta_eta_squared_drop']):.4f} |"
        )
    gap = report["fidelity_gap_summary"]
    consistency = report["cell_consistency_summary"]
    lines.extend(
        [
            "",
            "## Fidelity Gap And Cell Consistency",
            "",
            f"- Mean `official_likelihood_norm - quality`: `{gap['mean_delta_norm_quality']:.6f}`",
            f"- Cell mean gap range: `{gap['min_cell_mean_delta']:.6f}` to `{gap['max_cell_mean_delta']:.6f}`",
            f"- Quality/official Spearman: `{gap['quality_official_spearman']}`",
            f"- Pairwise ranking reversal rate: `{gap['quality_official_pairwise_reversal_rate']:.4f}`",
            f"- Official eta squared by full cell: `{consistency['official_likelihood_norm_eta_squared_by_full_cell']:.4f}`",
            f"- Delta eta squared by full cell: `{consistency['delta_norm_quality_eta_squared_by_full_cell']:.4f}`",
            "",
            "## Decision",
            "",
            f"- Audit complete: `{report['assessment']['audit_complete']}`",
            f"- Decision: `{report['assessment']['decision']}`",
            f"- Top-journal readiness note: `{report['assessment']['top_journal_readiness']}`",
            "",
            "## Limits",
            "",
        ]
    )
    for item in report["limits"]:
        lines.append(f"- {item}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def write_decision(path_json: Path, path_md: Path, report: dict[str, Any]) -> None:
    assessment = report["assessment"]
    decision = {
        "schema": "md_qd_swarm_patch118_descriptor_validity_decision_v1",
        "status": assessment["decision"],
        "audit_complete": assessment["audit_complete"],
        "active_descriptor_count": assessment["active_descriptor_count"],
        "top_journal_readiness": assessment["top_journal_readiness"],
        "claim_boundary": [
            "Patch118 is descriptor-validity evidence, not an optimizer improvement.",
            "Do not claim the four descriptors are optimal or learned from first principles.",
            "Report weak descriptor axes and use them to motivate learned or task-structured descriptors.",
            "PVOI ablations and larger official-driver matrices are still required before top-journal claims.",
        ],
        "next_actions": [
            "Run PVOI-term ablations under the same official-driver archive-regret protocol.",
            "Test descriptor replacement or learned descriptor candidates if weak axes persist.",
            "Report descriptor-cell fidelity-gap uncertainty, not only global low/high-fidelity correlation.",
        ],
    }
    write_json(path_json, decision)
    lines = [
        "# Patch118 Decision",
        "",
        f"- Status: `{decision['status']}`",
        f"- Audit complete: `{decision['audit_complete']}`",
        f"- Active descriptor count: `{decision['active_descriptor_count']}` / 4",
        f"- Top-journal readiness: `{decision['top_journal_readiness']}`",
        "",
        "Claim boundary:",
        "",
    ]
    for item in decision["claim_boundary"]:
        lines.append(f"- {item}")
    lines.extend(["", "Next actions:", ""])
    for item in decision["next_actions"]:
        lines.append(f"- {item}")
    path_md.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    patterns = args.input_glob or DEFAULT_INPUT_GLOBS
    rows, paths, dataset = load_records(root, patterns, args.bins, args.include_component_runs)
    if len(rows) < 20:
        raise SystemExit(f"Need at least 20 usable records, found {len(rows)}")

    archive = archive_summary(rows, args.bins)
    occupancy = dimension_occupancy(rows, args.bins)
    relationships = relationship_rows(rows, args.bins, args.target_bins)
    cell_rows, consistency = cell_consistency_rows(rows)
    ablations = ablation_rows(rows, args.bins)
    gap = fidelity_gap_summary(rows)
    assessment = validity_assessment(dataset, archive, occupancy, relationships, ablations, consistency)

    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": "md_qd_swarm_patch118_descriptor_validity_v1",
        "config": {
            "input_glob": patterns,
            "bins": args.bins,
            "target_bins": args.target_bins,
            "include_component_runs": args.include_component_runs,
        },
        "inputs": [str(path) for path in paths],
        "dataset": dataset,
        "archive": archive,
        "dimension_occupancy": occupancy,
        "descriptor_target_relationships": relationships,
        "cell_consistency_summary": consistency,
        "descriptor_ablation": ablations,
        "fidelity_gap_summary": gap,
        "assessment": assessment,
        "limits": [
            "This audit uses existing Patch100 SAREnv official-driver records; it does not spend new official evaluations.",
            "The observed archive is a finite evaluated candidate union, not the unknown high-fidelity optimum.",
            "Mutual information is discretized and descriptive; it is not a causal proof that a descriptor axis creates performance.",
            "A weak axis should be treated as a prompt to replace or learn descriptors, not as a reason to hide the result.",
        ],
    }
    json_path = output_dir / "descriptor_validity_patch118.json"
    write_json(json_path, report)
    write_markdown(output_dir / "descriptor_validity_patch118.md", report)
    write_csv(output_dir / "descriptor_validity_relationships.csv", relationships)
    write_csv(output_dir / "descriptor_validity_ablation.csv", ablations)
    write_csv(output_dir / "descriptor_validity_cells.csv", cell_rows)
    write_decision(output_dir / "patch118_decision.json", output_dir / "patch118_decision.md", report)
    print(
        {
            "json": str(json_path),
            "records": len(rows),
            "unique_cells": archive["unique_cell_count"],
            "decision": assessment["decision"],
            "audit_complete": assessment["audit_complete"],
        }
    )
    return 0 if assessment["audit_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
