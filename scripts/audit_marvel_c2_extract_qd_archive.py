"""Audit Extract-QD style archive repair for MARVEL C-route diagnostics.

This script does not run MARVEL. It reuses an existing
marvel_official_alignment_gate.json and recomputes three archive views:

* search archive: the single-evaluation/source archive used during search;
* depth archive: an Extract-QD-style depth-limited container per source cell;
* corrected archive: a repeated-evaluation modal-cell archive for paper tables.

It also proposes an extraction queue: candidates that should consume repeated
reevaluation budget first because they are unstable, uncertain, or mismatched
between source and official repeated evaluation.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any

from mdqd.io import write_json


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def build_argparser() -> argparse.ArgumentParser:
    root = project_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--alignment-json",
        nargs="+",
        required=True,
        help="One or more marvel_official_alignment_gate.json files.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(root / "paper_notes" / "abc_exec_20260626_C2_extract_qd_archive_audit"),
    )
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--extraction-ratio", type=float, default=0.25)
    parser.add_argument("--uncertainty-penalty", type=float, default=0.05)
    parser.add_argument("--safety-penalty", type=float, default=0.0001)
    return parser


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default


def _mean(values: list[float]) -> float:
    return float(mean(values)) if values else 0.0


def _median(values: list[float]) -> float:
    return float(median(values)) if values else 0.0


def _nonnegative_qd(cells: dict[str, float]) -> float:
    return float(sum(max(0.0, value) for value in cells.values()))


def _episode_qualities(row: dict[str, Any]) -> list[float]:
    qualities: list[float] = []
    for episode_row in row.get("episode_rows", []) or []:
        for key in ("official_quality", "quality", "explored_rate"):
            if key in episode_row and episode_row.get(key) is not None:
                qualities.append(_safe_float(episode_row.get(key)))
                break
    if not qualities:
        metrics = row.get("episode_metrics", {}) or {}
        if metrics.get("quality_mean") is not None:
            qualities.append(_safe_float(metrics.get("quality_mean")))
    return qualities


def _episode_safety_cost(row: dict[str, Any]) -> float:
    values: list[float] = []
    for episode_row in row.get("episode_rows", []) or []:
        values.append(_safe_float(episode_row.get("collision_proxy_count"), 0.0))
        values.append(_safe_float(episode_row.get("waypoint_conflict_resolution_count"), 0.0))
    if values:
        return _mean(values)
    metrics = row.get("episode_metrics", {}) or {}
    return _safe_float(metrics.get("collision_proxy_count_mean"), 0.0) + _safe_float(
        metrics.get("waypoint_conflict_resolution_count_mean"), 0.0
    )


def _modal_cell(row: dict[str, Any]) -> tuple[str, float]:
    modal_cell_id = row.get("official_modal_cell_id")
    modal_fraction = _safe_float(row.get("official_modal_cell_fraction"), 0.0)
    episode_cell_ids = [str(item) for item in row.get("episode_cell_ids", []) or []]
    if not modal_cell_id and episode_cell_ids:
        modal_cell_id, count = Counter(episode_cell_ids).most_common(1)[0]
        modal_fraction = count / max(1, len(episode_cell_ids))
    return str(modal_cell_id or ""), float(modal_fraction)


def _candidate_record(
    row: dict[str, Any],
    *,
    uncertainty_penalty: float,
    safety_penalty: float,
) -> dict[str, Any]:
    source_cell = str(row.get("archive_cell_id") or row.get("source_cell_id") or "")
    source_quality = _safe_float(row.get("source_quality"), _safe_float(row.get("official_quality"), 0.0))
    mean_cell = str(row.get("official_cell_id") or "")
    modal_cell, modal_fraction = _modal_cell(row)
    episode_cells = [str(item) for item in row.get("episode_cell_ids", []) or []]
    episode_qualities = _episode_qualities(row)
    repeated_median_quality = _median(episode_qualities)
    official_quality = _safe_float(row.get("official_quality"), repeated_median_quality)
    robust_quality = _safe_float(row.get("official_quality_robust"), official_quality)
    uncertainty = _safe_float(row.get("official_descriptor_std_mean"), 0.0)
    stability = _safe_float(row.get("official_cell_stability"), 0.0)
    safety_cost = _episode_safety_cost(row)
    corrected_quality = max(
        0.0,
        repeated_median_quality - float(uncertainty_penalty) * uncertainty - float(safety_penalty) * safety_cost,
    )
    source_official_gap = abs(source_quality - official_quality)
    quality_std = _safe_float((row.get("episode_metrics") or {}).get("quality_std"), 0.0)
    mean_modal_disagree = bool(modal_cell and mean_cell and modal_cell != mean_cell)
    extraction_priority = (
        (1.0 - stability)
        + uncertainty
        + source_official_gap
        + quality_std
        + (1.0 if mean_modal_disagree else 0.0)
        + (1.0 if stability <= 0.0 else 0.0)
    )
    return {
        "algorithm": row.get("algorithm"),
        "policy_id": row.get("policy_id"),
        "source_cell_id": source_cell,
        "source_quality": source_quality,
        "mean_cell_id": mean_cell,
        "modal_cell_id": modal_cell,
        "episode_cell_ids": episode_cells,
        "episode_count": len(episode_cells),
        "official_quality": official_quality,
        "official_quality_robust": robust_quality,
        "repeated_median_quality": repeated_median_quality,
        "corrected_modal_quality": corrected_quality,
        "stability_weighted_corrected_quality": corrected_quality * modal_fraction,
        "official_cell_stability": stability,
        "official_modal_cell_fraction": modal_fraction,
        "official_descriptor_std_mean": uncertainty,
        "episode_quality_std": quality_std,
        "episode_safety_cost_proxy": safety_cost,
        "source_official_quality_gap": source_official_gap,
        "mean_modal_disagree": mean_modal_disagree,
        "extraction_priority": extraction_priority,
    }


def _archive_best(rows: list[dict[str, Any]], *, cell_key: str, quality_key: str) -> dict[str, Any]:
    cells: dict[str, float] = {}
    for row in rows:
        cell = str(row.get(cell_key) or "")
        if not cell:
            continue
        value = _safe_float(row.get(quality_key), 0.0)
        cells[cell] = max(cells.get(cell, -1.0e9), value)
    return {"cells": len(cells), "qd": _nonnegative_qd(cells), "cell_values": cells}


def _depth_archive(rows: list[dict[str, Any]], *, depth: int) -> dict[str, Any]:
    containers: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in sorted(rows, key=lambda item: _safe_float(item.get("source_quality")), reverse=True):
        cell = str(row.get("source_cell_id") or "")
        if not cell:
            continue
        if len(containers[cell]) < depth:
            containers[cell].append(row)
    retained_rows = [item for bucket in containers.values() for item in bucket]
    occupancy = {cell: len(bucket) for cell, bucket in containers.items()}
    return {
        "cells": len(containers),
        "retained_candidates": len(retained_rows),
        "mean_container_depth": _mean(list(map(float, occupancy.values()))),
        "max_container_depth": max(occupancy.values()) if occupancy else 0,
        "occupancy": occupancy,
        "source_qd": _archive_best(retained_rows, cell_key="source_cell_id", quality_key="source_quality"),
        "official_best_qd": _archive_best(retained_rows, cell_key="source_cell_id", quality_key="official_quality"),
    }


def _extraction_queue(rows: list[dict[str, Any]], *, extraction_ratio: float) -> list[dict[str, Any]]:
    if not rows:
        return []
    count = max(1, int(math.ceil(len(rows) * float(extraction_ratio))))
    ranked = sorted(rows, key=lambda item: _safe_float(item.get("extraction_priority")), reverse=True)
    return [
        {
            "rank": index + 1,
            "algorithm": row.get("algorithm"),
            "policy_id": row.get("policy_id"),
            "source_cell_id": row.get("source_cell_id"),
            "modal_cell_id": row.get("modal_cell_id"),
            "priority": row.get("extraction_priority"),
            "stability": row.get("official_cell_stability"),
            "modal_fraction": row.get("official_modal_cell_fraction"),
            "uncertainty": row.get("official_descriptor_std_mean"),
            "source_official_quality_gap": row.get("source_official_quality_gap"),
        }
        for index, row in enumerate(ranked[:count])
    ]


def _algorithm_audit(
    name: str,
    candidate_rows: list[dict[str, Any]],
    *,
    depth: int,
    extraction_ratio: float,
    uncertainty_penalty: float,
    safety_penalty: float,
) -> dict[str, Any]:
    rows = [
        _candidate_record(row, uncertainty_penalty=uncertainty_penalty, safety_penalty=safety_penalty)
        for row in candidate_rows
    ]
    search_archive = _archive_best(rows, cell_key="source_cell_id", quality_key="source_quality")
    depth_container = _depth_archive(rows, depth=depth)
    corrected_modal_archive = _archive_best(rows, cell_key="modal_cell_id", quality_key="corrected_modal_quality")
    stability_weighted_modal_archive = _archive_best(
        rows,
        cell_key="modal_cell_id",
        quality_key="stability_weighted_corrected_quality",
    )
    extraction_queue = _extraction_queue(rows, extraction_ratio=extraction_ratio)
    blockers: list[str] = []
    if len(rows) <= depth:
        blockers.append("too_few_candidates_to_test_depth_pressure")
    if rows and min(int(row.get("episode_count", 0)) for row in rows) < 3:
        blockers.append("too_few_repeated_evals_for_paper_corrected_archive")
    if _mean([_safe_float(row.get("official_cell_stability")) for row in rows]) < 0.4:
        blockers.append("cell_stability_below_gate")
    if not extraction_queue:
        blockers.append("empty_extraction_queue")
    return {
        "algorithm": name,
        "candidate_count": len(rows),
        "search_archive": search_archive,
        "depth_archive": depth_container,
        "corrected_modal_archive": corrected_modal_archive,
        "stability_weighted_modal_archive": stability_weighted_modal_archive,
        "mean_cell_stability": _mean([_safe_float(row.get("official_cell_stability")) for row in rows]),
        "mean_cell_unseen_rate": _mean([1.0 if _safe_float(row.get("official_cell_stability")) <= 0.0 else 0.0 for row in rows]),
        "mean_modal_fraction": _mean([_safe_float(row.get("official_modal_cell_fraction")) for row in rows]),
        "mean_episode_count": _mean([float(row.get("episode_count", 0)) for row in rows]),
        "mean_source_official_quality_gap": _mean([_safe_float(row.get("source_official_quality_gap")) for row in rows]),
        "extraction_queue": extraction_queue,
        "candidate_rows": rows,
        "blockers": blockers,
        "ready_for_c2_diagnostic": bool(rows),
        "ready_for_c2_claim": False,
        "ready_for_official_scaleup": False,
    }


def _collect_rows(payload: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    by_algorithm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for name, summary in (payload.get("algorithm_summaries") or {}).items():
        for row in summary.get("candidate_rows", []) or []:
            by_algorithm[str(row.get("algorithm") or name)].append(row)
    return dict(by_algorithm)


def _audit_file(path: Path, args: argparse.Namespace) -> dict[str, Any]:
    payload = _read_json(path)
    rows_by_algorithm = _collect_rows(payload)
    algorithm_audits = {
        name: _algorithm_audit(
            name,
            rows,
            depth=int(args.depth),
            extraction_ratio=float(args.extraction_ratio),
            uncertainty_penalty=float(args.uncertainty_penalty),
            safety_penalty=float(args.safety_penalty),
        )
        for name, rows in sorted(rows_by_algorithm.items())
    }
    all_rows = [row for rows in rows_by_algorithm.values() for row in rows]
    global_audit = _algorithm_audit(
        "all_algorithms",
        all_rows,
        depth=int(args.depth),
        extraction_ratio=float(args.extraction_ratio),
        uncertainty_penalty=float(args.uncertainty_penalty),
        safety_penalty=float(args.safety_penalty),
    )
    return {
        "alignment_json": str(path),
        "gate": payload.get("gate"),
        "selection_mode": payload.get("selection_mode"),
        "episode_indices": payload.get("episode_indices"),
        "algorithm_audits": algorithm_audits,
        "global_audit": global_audit,
    }


def _decision(payload: dict[str, Any]) -> tuple[str, list[str]]:
    blockers: list[str] = []
    any_diagnostic = False
    for file_audit in payload.get("file_audits", []):
        for audit in file_audit.get("algorithm_audits", {}).values():
            any_diagnostic = any_diagnostic or bool(audit.get("ready_for_c2_diagnostic"))
            blockers.extend(str(item) for item in audit.get("blockers", []))
    blockers = sorted(set(blockers))
    if not any_diagnostic:
        return "c2_extract_qd_no_candidates", blockers + ["no_candidates"]
    return "c2_extract_qd_diagnostic_only", blockers


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# MARVEL C2 Extract-QD Archive Audit",
        "",
        f"Decision: `{payload.get('decision')}`",
        f"Depth: `{payload.get('depth')}`",
        f"Extraction ratio: `{payload.get('extraction_ratio')}`",
        "",
        "This is a diagnostic audit only. It does not pass P0, weak gate, or official scale-up.",
        "",
    ]
    for file_audit in payload.get("file_audits", []):
        lines.extend(
            [
                f"## {Path(file_audit['alignment_json']).parent.name}",
                "",
                "| Algorithm | Candidates | Search cells/QD | Depth cells/retained | Corrected modal cells/QD | Stability-weighted QD | Stability | Modal frac | Extraction queue |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name, audit in sorted(file_audit.get("algorithm_audits", {}).items()):
            lines.append(
                "| "
                f"{name} | "
                f"{audit['candidate_count']} | "
                f"{audit['search_archive']['cells']}/{audit['search_archive']['qd']:.4f} | "
                f"{audit['depth_archive']['cells']}/{audit['depth_archive']['retained_candidates']} | "
                f"{audit['corrected_modal_archive']['cells']}/{audit['corrected_modal_archive']['qd']:.4f} | "
                f"{audit['stability_weighted_modal_archive']['qd']:.4f} | "
                f"{audit['mean_cell_stability']:.4f} | "
                f"{audit['mean_modal_fraction']:.4f} | "
                f"{len(audit['extraction_queue'])} |"
            )
        lines.extend(["", "Blockers:", ""])
        for blocker in file_audit.get("global_audit", {}).get("blockers", []):
            lines.append(f"- `{blocker}`")
        lines.append("")
    lines.extend(["## Extraction Queue", ""])
    for file_audit in payload.get("file_audits", []):
        for audit in file_audit.get("algorithm_audits", {}).values():
            for item in audit.get("extraction_queue", []):
                lines.append(
                    "- "
                    f"{item['algorithm']} / {item['policy_id']}: "
                    f"priority={_safe_float(item.get('priority')):.4f}, "
                    f"stability={_safe_float(item.get('stability')):.4f}, "
                    f"modal_fraction={_safe_float(item.get('modal_fraction')):.4f}"
                )
    if lines[-1] == "":
        lines.append("- none")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    if int(args.depth) <= 0:
        raise ValueError("--depth must be positive")
    if not (0.0 < float(args.extraction_ratio) <= 1.0):
        raise ValueError("--extraction-ratio must be in (0, 1]")
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = project_root() / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    file_audits = [_audit_file(Path(path).resolve(), args) for path in args.alignment_json]
    payload: dict[str, Any] = {
        "schema": "md_qd_swarm_marvel_c2_extract_qd_archive_audit_v1",
        "depth": int(args.depth),
        "extraction_ratio": float(args.extraction_ratio),
        "uncertainty_penalty": float(args.uncertainty_penalty),
        "safety_penalty": float(args.safety_penalty),
        "file_audits": file_audits,
        "ready_for_c2_claim": False,
        "ready_for_official_scaleup": False,
    }
    decision, blockers = _decision(payload)
    payload["decision"] = decision
    payload["blockers"] = blockers
    payload["ready_for_c2_diagnostic"] = decision == "c2_extract_qd_diagnostic_only"
    write_json(output_dir / "marvel_c2_extract_qd_archive_audit.json", payload)
    _write_markdown(output_dir / "marvel_c2_extract_qd_archive_audit.md", payload)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "decision": decision,
                "ready_for_c2_diagnostic": payload["ready_for_c2_diagnostic"],
                "ready_for_c2_claim": False,
                "ready_for_official_scaleup": False,
                "blockers": blockers,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
