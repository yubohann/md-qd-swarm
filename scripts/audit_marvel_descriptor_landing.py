"""Audit target-vs-realized descriptor landing for MARVEL A/B/C replay.

This is a gate audit, not a success claim. It checks whether desc_prime targets
actually land in official MARVEL descriptor space after TestWorker rollout.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from mdqd.io import write_json
from method.marvel_official_contract import OFFICIAL_DESCRIPTOR_NAMES, official_cell_id


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-replay", required=True, help="Path to marvel_abc_replay_episodes.jsonl")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bins", type=int, default=6)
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


def _mean(values: list[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    return float(sum(vals) / len(vals)) if vals else 0.0


def _stdev(values: list[float]) -> float:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    if len(vals) < 2:
        return 0.0
    mu = _mean(vals)
    return math.sqrt(sum((v - mu) ** 2 for v in vals) / (len(vals) - 1))


def _pearson(x: list[float], y: list[float]) -> float:
    pairs = [(float(a), float(b)) for a, b in zip(x, y) if math.isfinite(float(a)) and math.isfinite(float(b))]
    if len(pairs) < 2:
        return 0.0
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    mx = _mean(xs)
    my = _mean(ys)
    vx = sum((v - mx) ** 2 for v in xs)
    vy = sum((v - my) ** 2 for v in ys)
    if vx <= 1.0e-12 or vy <= 1.0e-12:
        return 0.0
    cov = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    return float(cov / math.sqrt(vx * vy))


def _rank(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0 for _ in values]
    idx = 0
    while idx < len(order):
        j = idx
        while j + 1 < len(order) and values[order[j + 1]] == values[order[idx]]:
            j += 1
        rank = (idx + j) / 2.0
        for k in range(idx, j + 1):
            ranks[order[k]] = rank
        idx = j + 1
    return ranks


def _spearman(x: list[float], y: list[float]) -> float:
    pairs = [(float(a), float(b)) for a, b in zip(x, y) if math.isfinite(float(a)) and math.isfinite(float(b))]
    if len(pairs) < 2:
        return 0.0
    return _pearson(_rank([p[0] for p in pairs]), _rank([p[1] for p in pairs]))


def _cell_tuple(cell_id: str) -> tuple[int, ...]:
    try:
        return tuple(int(part) for part in str(cell_id).split("_"))
    except Exception:
        return tuple()


def _adjacent_cell(target_cell: str, realized_cell: str) -> bool:
    a = _cell_tuple(target_cell)
    b = _cell_tuple(realized_cell)
    if len(a) != len(b) or not a:
        return False
    return max(abs(x - y) for x, y in zip(a, b)) <= 1


def _summarize(rows: list[dict[str, Any]], *, bins: int) -> dict[str, Any]:
    usable: list[dict[str, Any]] = []
    for row in rows:
        target = row.get("descriptor_prime")
        realized = row.get("official_descriptor")
        if isinstance(target, list) and isinstance(realized, list) and len(target) >= 4 and len(realized) >= 4:
            target4 = [float(v) for v in target[:4]]
            realized4 = [float(v) for v in realized[:4]]
            target_cell = official_cell_id(tuple(target4), bins=bins)
            realized_cell = str(row.get("official_cell_id") or official_cell_id(tuple(realized4), bins=bins))
            usable.append(
                {
                    "target": target4,
                    "realized": realized4,
                    "target_cell": target_cell,
                    "realized_cell": realized_cell,
                    "exact_hit": target_cell == realized_cell,
                    "adjacent_hit": _adjacent_cell(target_cell, realized_cell),
                    "l2": math.sqrt(sum((a - b) ** 2 for a, b in zip(target4, realized4)) / 4.0),
                    "route": str(row.get("route", "")),
                    "policy_id": str(row.get("policy_id", "")),
                    "descriptor_prime_source": row.get("descriptor_prime_source"),
                }
            )
    dim_summaries = []
    for dim, name in enumerate(OFFICIAL_DESCRIPTOR_NAMES):
        errors = [abs(item["target"][dim] - item["realized"][dim]) for item in usable]
        target_values = [item["target"][dim] for item in usable]
        realized_values = [item["realized"][dim] for item in usable]
        dim_summaries.append(
            {
                "dim": dim,
                "name": name,
                "mae": _mean(errors),
                "std_abs_error": _stdev(errors),
                "pearson": _pearson(target_values, realized_values),
                "spearman": _spearman(target_values, realized_values),
                "target_mean": _mean(target_values),
                "realized_mean": _mean(realized_values),
            }
        )
    return {
        "count": len(usable),
        "mean_l2": _mean([item["l2"] for item in usable]),
        "std_l2": _stdev([item["l2"] for item in usable]),
        "exact_cell_hit_rate": _mean([1.0 if item["exact_hit"] else 0.0 for item in usable]),
        "adjacent_cell_hit_rate": _mean([1.0 if item["adjacent_hit"] else 0.0 for item in usable]),
        "dim_summaries": dim_summaries,
        "descriptor_prime_sources": sorted({str(item["descriptor_prime_source"]) for item in usable}),
    }


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# MARVEL Descriptor Landing Audit",
        "",
        f"Episode replay: `{report.get('episode_replay')}`",
        f"Rows: `{report.get('row_count')}`",
        f"Usable rows: `{(report.get('overall') or {}).get('count')}`",
        f"Descriptor sources: `{(report.get('overall') or {}).get('descriptor_prime_sources')}`",
        "",
        "## Overall",
        "",
        f"- Mean L2: `{(report.get('overall') or {}).get('mean_l2')}`",
        f"- Exact cell hit rate: `{(report.get('overall') or {}).get('exact_cell_hit_rate')}`",
        f"- Adjacent cell hit rate: `{(report.get('overall') or {}).get('adjacent_cell_hit_rate')}`",
        "",
        "## Dimensions",
        "",
        "| Dim | Name | MAE | Pearson | Spearman | Target mean | Realized mean |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in (report.get("overall") or {}).get("dim_summaries") or []:
        lines.append(
            "| "
            f"{int(row['dim'])} | `{row['name']}` | "
            f"{float(row['mae']):.6f} | "
            f"{float(row['pearson']):.6f} | "
            f"{float(row['spearman']):.6f} | "
            f"{float(row['target_mean']):.6f} | "
            f"{float(row['realized_mean']):.6f} |"
        )
    lines.extend(
        [
            "",
            "## By Route",
            "",
            "| Route | Count | Mean L2 | Exact hit | Adjacent hit |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for route, summary in sorted((report.get("by_route") or {}).items()):
        lines.append(
            "| "
            f"`{route}` | {int(summary.get('count', 0))} | "
            f"{float(summary.get('mean_l2', 0.0)):.6f} | "
            f"{float(summary.get('exact_cell_hit_rate', 0.0)):.6f} | "
            f"{float(summary.get('adjacent_cell_hit_rate', 0.0)):.6f} |"
        )
    lines.extend(
        [
            "",
            "## Claim Boundary",
            "",
            "- This audit checks whether `desc_prime` lands in official descriptor space.",
            "- It is not a final QD result and does not replace official baseline comparison.",
            "- Poor landing requires fixing A/B/C executor or descriptor contract before scaling budget.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    episode_replay = Path(args.episode_replay)
    if not episode_replay.is_absolute():
        episode_replay = root / episode_replay
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = _read_jsonl(episode_replay)
    by_route_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_route_rows[str(row.get("route", ""))].append(row)
    report = {
        "schema": "md_qd_swarm_marvel_descriptor_landing_audit_v1",
        "episode_replay": str(episode_replay),
        "row_count": len(rows),
        "bins": int(args.bins),
        "overall": _summarize(rows, bins=int(args.bins)),
        "by_route": {route: _summarize(items, bins=int(args.bins)) for route, items in by_route_rows.items()},
    }
    write_json(output_dir / "marvel_descriptor_landing_audit.json", report)
    _write_markdown(output_dir / "marvel_descriptor_landing_audit.md", report)
    print(json.dumps(report["overall"], ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
