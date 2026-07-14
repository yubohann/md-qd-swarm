"""Summarize MARVEL official candidate parameter-bridge runs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from mdqd.io import read_json, write_json


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pattern",
        default="results/public_benchmarks/marvel_official_candidates*/marvel_official_candidate_bridge.json",
    )
    parser.add_argument("--output-dir", default="paper_notes")
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _label(path: Path) -> str:
    name = path.parent.name
    label = name.replace("marvel_official_candidates_", "").replace("_top3", "")
    label = label.replace("formal_heavy_", "")
    return "md_qd_swarm" if label == "latest" else label


def _mean(values: list[float]) -> float:
    return sum(values) / max(1, len(values))


def _summarize(path: Path) -> dict[str, Any]:
    payload = read_json(path)
    rows = payload.get("candidate_summaries") or []
    best = max(
        rows,
        key=lambda item: float((item.get("aggregate") or {}).get("mean_explored_rate", 0.0)),
    ) if rows else {}
    aggregates = [row.get("aggregate") or {} for row in rows]
    return {
        "label": _label(path),
        "path": str(path),
        "ok": bool(payload.get("ok")),
        "candidate_count": int(payload.get("candidate_count", len(rows))),
        "candidate_injection": payload.get("candidate_injection", ""),
        "mean_explored_rate": _mean([float(item.get("mean_explored_rate", 0.0)) for item in aggregates]),
        "max_explored_rate": float((best.get("aggregate") or {}).get("mean_explored_rate", 0.0)) if best else 0.0,
        "mean_success_rate": _mean([float(item.get("mean_success_rate", 0.0)) for item in aggregates]),
        "mean_overlap_ratio": _mean([float(item.get("mean_overlap_ratio", 0.0)) for item in aggregates]),
        "mean_parameter_bridge_score": _mean(
            [float(item.get("mean_parameter_bridge_score", 0.0)) for item in aggregates]
        ),
        "best_candidate_id": best.get("candidate_id", ""),
        "best_candidate_source_quality": float(best.get("source_quality", 0.0)) if best else 0.0,
    }


def _write_markdown(rows: list[dict[str, Any]], path: Path) -> None:
    lines = [
        "# MARVEL Official Candidate Parameter-Bridge Comparison",
        "",
        "| Label | Candidates | Mean explored | Max explored | Mean success | Mean overlap | Bridge score | Best candidate |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in sorted(rows, key=lambda item: float(item["mean_explored_rate"]), reverse=True):
        lines.append(
            "| "
            f"{row['label']} | "
            f"{row['candidate_count']} | "
            f"{row['mean_explored_rate']:.6f} | "
            f"{row['max_explored_rate']:.6f} | "
            f"{row['mean_success_rate']:.6f} | "
            f"{row['mean_overlap_ratio']:.6f} | "
            f"{row['mean_parameter_bridge_score']:.6f} | "
            f"`{row['best_candidate_id']}` |"
        )
    lines.extend(
        [
            "",
            "Notes:",
            "",
            "- These rows use the official MARVEL TestWorker and official checkpoint.",
            "- They are parameter-bridge runs, not injected MD-QD policy evaluations.",
            "- Use this table as a public-benchmark sanity layer and as evidence for what remains to be implemented.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    paths = sorted(root.glob(args.pattern))
    rows = [_summarize(path) for path in paths]
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "marvel_official_candidate_bridge_comparison.json", {"rows": rows})
    _write_markdown(rows, output_dir / "marvel_official_candidate_bridge_comparison.md")
    print(
        {
            "count": len(rows),
            "json": str(output_dir / "marvel_official_candidate_bridge_comparison.json"),
            "md": str(output_dir / "marvel_official_candidate_bridge_comparison.md"),
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
