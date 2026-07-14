"""Offline MARVEL descriptor-bank independence audit.

This consumes existing smoke JSON artifacts and ranks candidate descriptor axes
by measurability, quality leakage, pairwise redundancy, and 3-axis subset rank.
It does not collect rollouts, train models, or unlock OPQ gates.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke-json",
        nargs="+",
        default=[
            "paper_notes/marvel_opq_20260626_lite_no_degrade_smoke_m3_redesign/marvel_opq_lite_no_degrade_smoke.json",
            "paper_notes/marvel_opq_20260627_axis_intervention_smoke_m3_blend1_combined/marvel_redesigned_axis_intervention_smoke.json",
            "paper_notes/marvel_opq_20260627_o_lite_bounded_scorer_causality_m3_r2/marvel_o_lite_bounded_scorer_causality_smoke.json",
        ],
    )
    parser.add_argument("--output-dir", default="paper_notes/marvel_opq_20260627_descriptor_bank_independence_audit")
    parser.add_argument("--min-std", type=float, default=1.0e-3)
    parser.add_argument("--max-quality-corr", type=float, default=0.85)
    parser.add_argument("--max-pairwise-corr", type=float, default=0.95)
    parser.add_argument("--relative-rank-threshold", type=float, default=0.05)
    return parser


def _resolve(path: str | Path) -> Path:
    out = Path(path)
    return out if out.is_absolute() else project_root() / out


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "tolist"):
        return _jsonable(value.tolist())
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    try:
        return float(value)
    except Exception:
        return str(value)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except Exception:
        return default
    return number if math.isfinite(number) else default


def _clip01(value: Any) -> float:
    return max(0.0, min(1.0, _safe_float(value)))


def _std(values: Sequence[float]) -> float:
    if len(values) <= 1:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))


def _corr(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 3:
        return 0.0
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    x_var = sum((value - x_mean) ** 2 for value in xs)
    y_var = sum((value - y_mean) ** 2 for value in ys)
    if x_var <= 1.0e-12 or y_var <= 1.0e-12:
        return 0.0
    return float(sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / math.sqrt(x_var * y_var))


def _payload(row: Mapping[str, Any]) -> Mapping[str, Any]:
    payload = row.get("descriptor_metric_payload")
    if isinstance(payload, Mapping):
        return payload
    payload = row.get("episode")
    if isinstance(payload, Mapping):
        return payload
    return row


def _axis_values(row: Mapping[str, Any]) -> dict[str, float]:
    payload = _payload(row)
    compact = row.get("compact_metrics")
    if not isinstance(compact, Mapping):
        compact = {}
    explored = _clip01(payload.get("explored_rate", compact.get("explored_rate", 0.0)))
    travel = max(0.0, _safe_float(payload.get("travel_dist", compact.get("travel_dist", 0.0))))
    travel_norm = _clip01(payload.get("travel_dist_normalized", travel / 520.0))
    mean_overlap = _clip01(payload.get("mean_overlap_ratio", payload.get("overlap_ratio_mean", compact.get("mean_overlap_ratio", 0.0))))
    final_overlap = _clip01(payload.get("final_overlap_ratio", mean_overlap))
    spread = _clip01(payload.get("agent_spread_on_graph", payload.get("agent_pairwise_distance_mean", 0.0)))
    comm_density = _clip01(payload.get("communication_graph_density", 0.0))
    components = _clip01(_safe_float(payload.get("communication_components", 0.0)) / 6.0)
    gain = _clip01(payload.get("exploration_gain_per_step", explored))
    return {
        "revisit_overlap_ratio": mean_overlap,
        "final_overlap_ratio": final_overlap,
        "agent_spread_on_graph": spread,
        "travel_intensity": travel_norm,
        "communication_density": comm_density,
        "communication_components_norm": components,
        "communication_connected_rate": _clip01(payload.get("communication_connected_rate", 0.0)),
        "communication_margin": _clip01(payload.get("communication_margin", 0.0)),
        "frontier_cluster_entropy": _clip01(payload.get("frontier_cluster_entropy", payload.get("coverage_cluster_entropy", 0.0))),
        "frontier_advance_rate": _clip01(payload.get("frontier_advance_rate", 0.0)),
        "heading_change_rate": _clip01(payload.get("heading_change_rate", 0.0)),
        "travel_efficiency": _clip01(explored / max(1.0e-6, travel_norm)),
        "exploration_gain_per_step": gain,
        "explored_rate_quality": explored,
        "safety_correction_rate": _clip01(payload.get("safety_correction_rate", payload.get("collision_adjacent_rate", 0.0))),
    }


def _load_rows(paths: Sequence[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    for item in paths:
        path = _resolve(item)
        if not path.is_file():
            sources.append({"path": str(path), "ok": False, "episode_count": 0})
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        loaded = []
        for row in payload.get("episodes", []):
            if isinstance(row, dict):
                item_row = dict(row)
                item_row["_source_path"] = str(path)
                loaded.append(item_row)
        rows.extend(loaded)
        sources.append({"path": str(path), "ok": True, "episode_count": len(loaded)})
    return rows, sources


def _effective_rank(matrix: Any, relative_threshold: float) -> tuple[int, list[float]]:
    import numpy as np

    if matrix.size == 0:
        return 0, []
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    singular = np.linalg.svd(centered, compute_uv=False)
    if singular.size == 0:
        return 0, []
    threshold = float(relative_threshold) * float(singular[0])
    rank = int(sum(float(value) > max(1.0e-9, threshold) for value in singular))
    return rank, list(singular)


def _write_markdown(path: Path, report: Mapping[str, Any]) -> None:
    lines = [
        "# MARVEL Descriptor Bank Independence Audit",
        "",
        f"Bank independence pass: `{report.get('bank_independence_pass')}`",
        f"records: `{report.get('record_count')}`",
        "",
        "## Axis Ranking",
        "",
        "| Axis | Std | Quality corr | Travel corr | Eligible |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in report.get("axis_rows", []):
        lines.append(
            "| "
            f"`{row.get('name')}` | "
            f"{float(row.get('std', 0.0)):.4f} | "
            f"{float(row.get('quality_corr', 0.0)):.4f} | "
            f"{float(row.get('travel_corr', 0.0)):.4f} | "
            f"`{row.get('eligible')}` |"
        )
    lines.extend(["", "## Top 3-Axis Subsets", "", "| Axes | Rank | Max pair corr | Max quality corr | Eligible |", "|---|---:|---:|---:|---:|"])
    for row in report.get("top_subsets", [])[:10]:
        lines.append(
            "| "
            f"`{', '.join(row.get('axes', []))}` | "
            f"{int(row.get('rank', 0))} | "
            f"{float(row.get('max_pairwise_corr', 0.0)):.4f} | "
            f"{float(row.get('max_quality_corr', 0.0)):.4f} | "
            f"`{row.get('eligible')}` |"
        )
    lines.extend(["", "Decision:", "", str(report.get("decision"))])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    import numpy as np

    args = build_argparser().parse_args()
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows, sources = _load_rows(args.smoke_json)
    axis_maps = [_axis_values(row) for row in rows]
    axis_names = sorted(axis_maps[0].keys()) if axis_maps else []
    quality = [axis_map.get("explored_rate_quality", 0.0) for axis_map in axis_maps]
    travel = [axis_map.get("travel_intensity", 0.0) for axis_map in axis_maps]
    axis_rows = []
    for name in axis_names:
        values = [axis_map.get(name, 0.0) for axis_map in axis_maps]
        std = _std(values)
        quality_corr = _corr(values, quality)
        travel_corr = _corr(values, travel)
        eligible = bool(
            std >= float(args.min_std)
            and abs(quality_corr) <= float(args.max_quality_corr)
            and name not in {"explored_rate_quality"}
        )
        axis_rows.append(
            {
                "name": name,
                "std": std,
                "minimum": min(values) if values else 0.0,
                "maximum": max(values) if values else 0.0,
                "quality_corr": quality_corr,
                "travel_corr": travel_corr,
                "eligible": eligible,
            }
        )
    eligible_axes = [row["name"] for row in axis_rows if bool(row["eligible"])]
    subsets = []
    for axes in itertools.combinations(eligible_axes, 3):
        matrix = np.asarray([[axis_map.get(axis, 0.0) for axis in axes] for axis_map in axis_maps], dtype=float)
        rank, singular = _effective_rank(matrix, float(args.relative_rank_threshold))
        max_pair = 0.0
        for left, right in itertools.combinations(axes, 2):
            max_pair = max(max_pair, abs(_corr([axis_map[left] for axis_map in axis_maps], [axis_map[right] for axis_map in axis_maps])))
        max_quality = max(abs(_corr([axis_map[axis] for axis_map in axis_maps], quality)) for axis in axes)
        eligible = bool(rank >= 3 and max_pair <= float(args.max_pairwise_corr) and max_quality <= float(args.max_quality_corr))
        subsets.append(
            {
                "axes": list(axes),
                "rank": rank,
                "singular_values": singular,
                "max_pairwise_corr": max_pair,
                "max_quality_corr": max_quality,
                "eligible": eligible,
            }
        )
    subsets.sort(key=lambda row: (not row["eligible"], -int(row["rank"]), float(row["max_pairwise_corr"]), float(row["max_quality_corr"])))
    passing = [row for row in subsets if bool(row["eligible"])]
    report = {
        "schema": "md_qd_swarm_marvel_descriptor_bank_independence_audit_v1",
        "purpose": "offline_descriptor_bank_independence_after_safe_intervention_rank_failure",
        "training_started": False,
        "official_rollouts_started": False,
        "weak_gate_started": False,
        "paper_table_eligible": False,
        "sources": sources,
        "record_count": len(rows),
        "axis_rows": sorted(axis_rows, key=lambda row: (not row["eligible"], -float(row["std"]))),
        "eligible_axes": eligible_axes,
        "top_subsets": subsets[:25],
        "passing_subset_count": len(passing),
        "best_passing_subset": passing[0] if passing else None,
        "bank_independence_pass": bool(len(passing) > 0),
        "decision": (
            "At least one offline descriptor-bank subset is independent enough to justify a new G0-redesign audit."
            if passing
            else "No 3-axis descriptor-bank subset is independent and low-leakage enough in existing telemetry. Collect better telemetry or downgrade MARVEL OPQ to failure-boundary analysis."
        ),
    }
    json_report = _jsonable(report)
    (output_dir / "marvel_descriptor_bank_independence_audit.json").write_text(
        json.dumps(json_report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_dir / "marvel_descriptor_bank_independence_audit.md", json_report)
    print(json.dumps({"output_dir": str(output_dir), "bank_independence_pass": report["bank_independence_pass"], "passing_subset_count": len(passing)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
