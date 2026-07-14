"""Aggregate MARVEL official candidate parameter bridges across seeds."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from mdqd.io import read_json, write_json


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pattern",
        default="results/public_benchmarks/marvel_official_candidates_patch11*_s*_top3/marvel_official_candidate_bridge.json",
    )
    parser.add_argument("--output-dir", default="paper_notes/patch112_marvel_official_multiseed")
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _mean(values: list[float]) -> float:
    return mean(values) if values else 0.0


def _stdev(values: list[float]) -> float:
    return stdev(values) if len(values) > 1 else 0.0


def _group_label(path: Path) -> str:
    name = path.parent.name
    match = re.search(r"_(mdqd|random|age2)_s\d+_", name)
    if not match:
        return name
    return {"mdqd": "MD-QD-Swarm", "random": "random", "age2": "pymoo AGE2"}[match.group(1)]


def _seed(path: Path) -> int | None:
    match = re.search(r"_s(\d+)_", path.parent.name)
    return int(match.group(1)) if match else None


def _bridge_summary(path: Path) -> dict[str, Any]:
    payload = read_json(path)
    rows = payload.get("candidate_summaries") or []
    aggregates = [row.get("aggregate") or {} for row in rows]
    explored = [float(item.get("mean_explored_rate", 0.0)) for item in aggregates]
    success = [float(item.get("mean_success_rate", 0.0)) for item in aggregates]
    overlap = [float(item.get("mean_overlap_ratio", 0.0)) for item in aggregates]
    score = [float(item.get("mean_parameter_bridge_score", 0.0)) for item in aggregates]
    return {
        "path": str(path),
        "seed": _seed(path),
        "label": _group_label(path),
        "ok": bool(payload.get("ok")),
        "candidate_count": int(payload.get("candidate_count", len(rows))),
        "mean_explored_rate": _mean(explored),
        "max_explored_rate": max(explored) if explored else 0.0,
        "mean_success_rate": _mean(success),
        "mean_overlap_ratio": _mean(overlap),
        "mean_parameter_bridge_score": _mean(score),
        "candidate_policy_status": payload.get("candidate_policy_status", ""),
    }


def _aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["label"]), []).append(row)
    output = []
    for label, items in sorted(grouped.items()):
        output.append(
            {
                "label": label,
                "run_count": len(items),
                "seeds": [item.get("seed") for item in sorted(items, key=lambda row: int(row.get("seed") or 0))],
                "candidate_count_total": sum(int(item.get("candidate_count", 0)) for item in items),
                "mean_explored_rate_mean": _mean([float(item["mean_explored_rate"]) for item in items]),
                "mean_explored_rate_stdev": _stdev([float(item["mean_explored_rate"]) for item in items]),
                "max_explored_rate_mean": _mean([float(item["max_explored_rate"]) for item in items]),
                "max_explored_rate_stdev": _stdev([float(item["max_explored_rate"]) for item in items]),
                "mean_success_rate_mean": _mean([float(item["mean_success_rate"]) for item in items]),
                "mean_success_rate_stdev": _stdev([float(item["mean_success_rate"]) for item in items]),
                "mean_overlap_ratio_mean": _mean([float(item["mean_overlap_ratio"]) for item in items]),
                "mean_overlap_ratio_stdev": _stdev([float(item["mean_overlap_ratio"]) for item in items]),
                "mean_parameter_bridge_score_mean": _mean(
                    [float(item["mean_parameter_bridge_score"]) for item in items]
                ),
                "mean_parameter_bridge_score_stdev": _stdev(
                    [float(item["mean_parameter_bridge_score"]) for item in items]
                ),
            }
        )
    return output


def _write_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        "# MARVEL Official Candidate Parameter Bridge Multi-Seed Summary",
        "",
        "| Source | Runs | Seeds | Mean explored | Max explored | Mean success | Mean overlap | Bridge score |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(
        payload.get("aggregates", []),
        key=lambda item: float(item.get("mean_explored_rate_mean", 0.0)),
        reverse=True,
    ):
        lines.append(
            "| "
            f"{row['label']} | "
            f"{row['run_count']} | "
            f"{','.join(str(item) for item in row['seeds'])} | "
            f"{row['mean_explored_rate_mean']:.6f} +/- {row['mean_explored_rate_stdev']:.6f} | "
            f"{row['max_explored_rate_mean']:.6f} +/- {row['max_explored_rate_stdev']:.6f} | "
            f"{row['mean_success_rate_mean']:.6f} +/- {row['mean_success_rate_stdev']:.6f} | "
            f"{row['mean_overlap_ratio_mean']:.6f} +/- {row['mean_overlap_ratio_stdev']:.6f} | "
            f"{row['mean_parameter_bridge_score_mean']:.6f} +/- {row['mean_parameter_bridge_score_stdev']:.6f} |"
        )
    lines.extend(
        [
            "",
            "Claim boundary:",
            "",
            "- Every row uses the official MARVEL TestWorker and the official pretrained MARVEL checkpoint.",
            "- Candidate genes affect official parameters only; candidate neural policies are not injected.",
            "- The short horizon produces zero success for all compared sources, so explored-rate and overlap are the useful diagnostics.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    paths = sorted(root.glob(args.pattern))
    rows = [_bridge_summary(path) for path in paths]
    payload = {
        "schema": "md_qd_swarm_marvel_official_multiseed_summary_v1",
        "paths": [str(path) for path in paths],
        "rows": rows,
        "aggregates": _aggregate(rows),
        "claim_boundary": [
            "official TestWorker and official checkpoint are used for every candidate",
            "candidate genes map to official parameters only",
            "not policy injection and not a full official MARVEL outer-loop matrix",
        ],
    }
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "marvel_official_multiseed_summary.json", payload)
    _write_markdown(payload, output_dir / "marvel_official_multiseed_summary.md")
    print({"count": len(rows), "output": str(output_dir)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
