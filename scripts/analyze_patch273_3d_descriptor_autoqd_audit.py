"""Patch273: AutoQD-style descriptor audit for realized 8-agent cf2x telemetry.

This diagnostic reads Patch269/Patch272 archive-audit records and asks which
realized 3D descriptors actually add archive resolution.  It does not run a new
simulator rollout and it does not use coverage, targets, or success rate as
archive axes.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = (
    ROOT
    / "paper_notes"
    / "patch269_virtual_slot_archive_audit_2026-06-23"
    / "patch269_virtual_slot_archive_audit_summary.json"
)
DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / "patch273_3d_descriptor_autoqd_audit_2026-06-23"


CANDIDATE_AXES = [
    "z_span_tail_mean_m",
    "formation_vertical_fraction_tail_mean",
    "mean_pairwise_distance_tail_3d_m",
    "communication_neighbor_load_3d_tail_mean",
    "formation_band_count_tail_mean",
    "formation_lateral_fraction_tail_mean",
    "formation_aspect_ratio_capped_tail_mean",
]

SAFETY_DIAGNOSTICS = [
    "min_pairwise_distance_3d_m",
    "min_pairwise_distance_tail_3d_m",
]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-summary", default=str(DEFAULT_INPUT))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--bins", type=int, default=3)
    parser.add_argument("--top-k", type=int, default=12)
    return parser


def _resolve(path_raw: str | Path) -> Path:
    path = Path(path_raw)
    if not path.is_absolute():
        path = ROOT / path
    return path


def _rel(path: str | Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _as_float(value: Any, default: float = float("nan")) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if math.isinf(out):
        return default
    return out


def _load_records(path: Path) -> list[dict[str, Any]]:
    summary = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for record in summary.get("records", []):
        if not bool(record.get("feasible")):
            continue
        descriptor = record.get("descriptor", {})
        row = {
            "run_dir": record.get("run_dir"),
            "label": record.get("override_gene_label") or Path(str(record.get("run_dir", ""))).name,
            "group": _group_name(record),
            "cell_id": record.get("cell_id"),
            "quality": _as_float(record.get("quality"), 0.0),
        }
        for key in CANDIDATE_AXES + SAFETY_DIAGNOSTICS:
            if key in descriptor:
                row[key] = _as_float(descriptor.get(key))
        rows.append(row)
    return rows


def _group_name(record: dict[str, Any]) -> str:
    label = str(record.get("override_gene_label") or record.get("run_dir") or "")
    run_dir = str(record.get("run_dir") or "")
    text = f"{label} {run_dir}".lower()
    if "patch276" in text and "guided" in text:
        return "free_layout_guided_patch276"
    if "patch276" in text and "random" in text:
        return "free_layout_random_patch276"
    if "patch276" in text and "sobol" in text:
        return "free_layout_sobol_patch276"
    if "patch276" in text:
        return "free_layout_patch276_other"
    if "patch277" in text and "guided" in text:
        return "free_layout_guided_patch277"
    if "patch277" in text and "random" in text:
        return "free_layout_random_patch277"
    if "patch277" in text and "sobol" in text:
        return "free_layout_sobol_patch277"
    if "patch277" in text:
        return "free_layout_patch277_other"
    if "patch272" in text and "random" in text:
        return "random"
    if "patch272" in text and "sobol" in text:
        return "sobol"
    if "patch272" in text:
        return "designed_patch272"
    if "patch274" in text:
        return "targeted_patch274"
    if "patch275" in text:
        return "free_layout_patch275"
    return "prior_smoke"


def _matrix(rows: list[dict[str, Any]], axes: list[str]) -> np.ndarray:
    values = []
    for row in rows:
        values.append([_as_float(row.get(axis)) for axis in axes])
    arr = np.asarray(values, dtype=float)
    keep = np.all(np.isfinite(arr), axis=1)
    return arr[keep]


def _corr(rows: list[dict[str, Any]], axes: list[str]) -> list[dict[str, Any]]:
    arr = _matrix(rows, axes)
    if arr.shape[0] < 3:
        return []
    corr = np.corrcoef(arr, rowvar=False)
    pairs = []
    for idx, jdx in itertools.combinations(range(len(axes)), 2):
        value = float(corr[idx, jdx])
        pairs.append(
            {
                "axis_a": axes[idx],
                "axis_b": axes[jdx],
                "pearson": value,
                "abs_pearson": abs(value),
            }
        )
    return sorted(pairs, key=lambda item: item["abs_pearson"], reverse=True)


def _pca(rows: list[dict[str, Any]], axes: list[str]) -> dict[str, Any]:
    arr = _matrix(rows, axes)
    if arr.shape[0] < 3 or arr.shape[1] < 2:
        return {"available": False}
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    std[std < 1.0e-9] = 1.0
    z = (arr - mean) / std
    cov = np.cov(z, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    total = float(np.sum(np.maximum(eigvals, 0.0)))
    explained = [float(max(value, 0.0) / total) if total > 1.0e-12 else 0.0 for value in eigvals]
    cumulative = np.cumsum(np.asarray(explained))
    effective_90 = int(np.searchsorted(cumulative, 0.90) + 1) if len(cumulative) else 0
    effective_95 = int(np.searchsorted(cumulative, 0.95) + 1) if len(cumulative) else 0
    loadings = []
    for pc_idx in range(min(3, eigvecs.shape[1])):
        axis_loadings = []
        for axis_idx, axis in enumerate(axes):
            axis_loadings.append({"axis": axis, "loading": float(eigvecs[axis_idx, pc_idx])})
        loadings.append(
            {
                "pc": pc_idx + 1,
                "explained": explained[pc_idx],
                "top_loadings": sorted(axis_loadings, key=lambda item: abs(item["loading"]), reverse=True)[:4],
            }
        )
    return {
        "available": True,
        "axes": axes,
        "record_count": int(arr.shape[0]),
        "explained_variance_ratio": explained,
        "effective_dimensions_90": effective_90,
        "effective_dimensions_95": effective_95,
        "loadings": loadings,
    }


def _axis_bin(values: list[float], value: float, bins: int) -> int:
    finite = [float(item) for item in values if math.isfinite(float(item))]
    if not finite:
        return 0
    lo = min(finite)
    hi = max(finite)
    if hi - lo < 1.0e-9:
        return 0
    raw = int(math.floor((float(value) - lo) / (hi - lo + 1.0e-12) * bins))
    return max(0, min(bins - 1, raw))


def _archive_for_axes(rows: list[dict[str, Any]], axes: tuple[str, ...], bins: int) -> dict[str, dict[str, Any]]:
    axis_values = {
        axis: [_as_float(row.get(axis)) for row in rows if math.isfinite(_as_float(row.get(axis)))]
        for axis in axes
    }
    archive: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not all(math.isfinite(_as_float(row.get(axis))) for axis in axes):
            continue
        cell = "_".join(f"{axis[:8]}{_axis_bin(axis_values[axis], _as_float(row.get(axis)), bins)}" for axis in axes)
        if cell not in archive or float(row.get("quality", 0.0)) > float(archive[cell].get("quality", 0.0)):
            archive[cell] = row
    return archive


def _combo_scores(rows: list[dict[str, Any]], axes: list[str], bins: int, dims: int) -> list[dict[str, Any]]:
    scores = []
    for combo in itertools.combinations(axes, dims):
        archive = _archive_for_axes(rows, combo, bins)
        qd = sum(float(row.get("quality", 0.0)) for row in archive.values())
        groups = sorted({str(row.get("group")) for row in archive.values()})
        scores.append(
            {
                "axes": list(combo),
                "dims": dims,
                "bins": bins,
                "cell_count": len(archive),
                "qd_score": qd,
                "groups_in_elites": groups,
                "elite_labels": [archive[cell].get("label") for cell in sorted(archive)],
            }
        )
    return sorted(scores, key=lambda item: (item["cell_count"], item["qd_score"]), reverse=True)


def _write_markdown(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Patch273 3D descriptor AutoQD audit",
        "",
        f"Date: {summary['created_at'][:10]}",
        "",
        "## Scope",
        "",
        "This audit reuses realized 8-agent new-cf2x telemetry records from Patch268-272.",
        "It is diagnostic only: no new simulator rollout, no descriptor target in actor input, and no coverage/target/success-rate archive axes.",
        "",
        "## Dataset",
        "",
        "```text",
        f"input_summary = {summary['input_summary']}",
        f"feasible_records = {summary['record_count']}",
        f"candidate_axes = {', '.join(summary['candidate_axes'])}",
        "```",
        "",
        "## PCA",
        "",
    ]
    pca = summary["pca"]
    if pca.get("available"):
        lines.extend(
            [
                "```text",
                f"effective_dimensions_90 = {pca['effective_dimensions_90']}",
                f"effective_dimensions_95 = {pca['effective_dimensions_95']}",
                "explained_variance_ratio = "
                + ", ".join(f"{value:.3f}" for value in pca["explained_variance_ratio"]),
                "```",
                "",
            ]
        )
        for pc in pca["loadings"]:
            tops = ", ".join(f"{item['axis']}({item['loading']:+.3f})" for item in pc["top_loadings"])
            lines.append(f"- PC{pc['pc']} explained={pc['explained']:.3f}: {tops}")
        lines.append("")
    else:
        lines.append("PCA unavailable: not enough finite records.")
        lines.append("")
    lines.extend(
        [
            "## Strong Correlations",
            "",
            "| Axis A | Axis B | Pearson |",
            "|---|---|---:|",
        ]
    )
    for row in summary["correlations"][:12]:
        lines.append(f"| {row['axis_a']} | {row['axis_b']} | {row['pearson']:.3f} |")
    lines.extend(
        [
            "",
            "## Top 2D Descriptor Combos",
            "",
            "| Rank | Cells | QD | Axes | Elite labels |",
            "|---:|---:|---:|---|---|",
        ]
    )
    for idx, row in enumerate(summary["top_2d"], start=1):
        lines.append(
            f"| {idx} | {row['cell_count']} | {row['qd_score']:.3f} | "
            f"{' x '.join(row['axes'])} | {', '.join(str(label) for label in row['elite_labels'])} |"
        )
    lines.extend(
        [
            "",
            "## Top 3D Descriptor Combos",
            "",
            "| Rank | Cells | QD | Axes | Elite labels |",
            "|---:|---:|---:|---|---|",
        ]
    )
    for idx, row in enumerate(summary["top_3d"], start=1):
        lines.append(
            f"| {idx} | {row['cell_count']} | {row['qd_score']:.3f} | "
            f"{' x '.join(row['axes'])} | {', '.join(str(label) for label in row['elite_labels'])} |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            "The current Patch271/Patch272 axes are real 3D axes, but the audit should guide the next archive revision.",
            "Prefer descriptor axes that increase realized cell count without using task outcome leakage.",
            "",
            "Recommended Patch274 direction:",
            "",
            "```text",
            "keep z_span_tail_mean_m or formation_vertical_fraction_tail_mean for vertical structure",
            "add communication_neighbor_load_3d_tail_mean or formation_band_count_tail_mean for topology/search allocation",
            "compare against random/Sobol under the same budget",
            "do not use coverage, targets, or success rate as archive axes",
            "```",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, Any]:
    input_path = _resolve(args.input_summary)
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = _load_records(input_path)
    candidate_axes = [
        axis
        for axis in CANDIDATE_AXES
        if sum(1 for row in rows if math.isfinite(_as_float(row.get(axis)))) >= 3
    ]
    correlations = _corr(rows, candidate_axes)
    pca = _pca(rows, candidate_axes)
    top_2d = _combo_scores(rows, candidate_axes, bins=int(args.bins), dims=2)[: int(args.top_k)]
    top_3d = _combo_scores(rows, candidate_axes, bins=int(args.bins), dims=3)[: int(args.top_k)]
    summary = {
        "schema": "md_qd_swarm_patch273_3d_descriptor_autoqd_audit_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "input_summary": _rel(input_path),
        "record_count": len(rows),
        "candidate_axes": candidate_axes,
        "bins": int(args.bins),
        "correlations": correlations,
        "pca": pca,
        "top_2d": top_2d,
        "top_3d": top_3d,
        "warnings": [
            "Diagnostic only: observed-range bins are for descriptor audit, not formal preregistered QD metrics.",
            "Coverage, targets, and success rate are intentionally excluded from candidate archive axes.",
            "Safety diagnostics are not used as archive diversity axes.",
        ],
    }
    json_path = output_dir / "patch273_3d_descriptor_autoqd_audit_summary.json"
    md_path = output_dir / "patch273_3d_descriptor_autoqd_audit.md"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_markdown(md_path, summary)
    print(
        json.dumps(
            {
                "record_count": summary["record_count"],
                "effective_dimensions_90": summary["pca"].get("effective_dimensions_90"),
                "top_2d": summary["top_2d"][:3],
                "top_3d": summary["top_3d"][:3],
                "output_dir": _rel(output_dir),
            },
            indent=2,
        )
    )
    return summary


def main() -> int:
    run(build_argparser().parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
