"""Summarize SAREnv official selected-candidate bridge runs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from mdqd.io import read_json, write_json


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pattern",
        default="results/public_benchmarks/sarenv_official_candidates*/sarenv_official_candidate_bridge.json",
    )
    parser.add_argument("--output-dir", default="paper_notes")
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _label(path: Path) -> str:
    name = path.parent.name
    label = name.replace("sarenv_official_candidates_", "").replace("_top5", "")
    label = label.replace("formal_heavy_", "")
    label = label.replace("patch11_", "patch11/")
    label = label.replace("continuation_", "continuation/")
    return "md_qd_swarm" if label == "top5" else label


def _mean(values: list[float]) -> float:
    return sum(values) / max(1, len(values))


def _summarize(path: Path) -> dict[str, Any]:
    payload = read_json(path)
    rows = payload.get("candidate_summaries") or []
    best = max(rows, key=lambda item: float(item.get("mean_best_likelihood", 0.0))) if rows else {}
    return {
        "label": _label(path),
        "path": str(path),
        "ok": bool(payload.get("ok")),
        "candidate_count": int(payload.get("candidate_count", len(rows))),
        "mean_official_likelihood": _mean([float(item.get("mean_best_likelihood", 0.0)) for item in rows]),
        "max_official_likelihood": float(best.get("mean_best_likelihood", 0.0)) if best else 0.0,
        "mean_victim_found": _mean([float(item.get("mean_best_victim_found", 0.0)) for item in rows]),
        "mean_area_km2": _mean([float(item.get("mean_best_area_km2", 0.0)) for item in rows]),
        "best_candidate_id": best.get("candidate_id", ""),
        "best_candidate_source_quality": float(best.get("source_quality", 0.0)) if best else 0.0,
        "best_generator": best.get("best_generator", ""),
    }


def _write_markdown(rows: list[dict[str, Any]], path: Path) -> None:
    lines = [
        "# SAREnv Official Selected-Candidate Bridge Comparison",
        "",
        "| Label | Candidates | Mean likelihood | Max likelihood | Mean victim found | Mean area km2 | Best candidate | Best generator |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for row in sorted(rows, key=lambda item: float(item["mean_official_likelihood"]), reverse=True):
        lines.append(
            "| "
            f"{row['label']} | "
            f"{row['candidate_count']} | "
            f"{row['mean_official_likelihood']:.6f} | "
            f"{row['max_official_likelihood']:.6f} | "
            f"{row['mean_victim_found']:.4f} | "
            f"{row['mean_area_km2']:.4f} | "
            f"`{row['best_candidate_id']}` | "
            f"{row['best_generator']} |"
        )
    lines.extend(
        [
            "",
            "Notes:",
            "",
            "- These are selected top-5 official bridge runs, not full official-driver outer-loop matrices.",
            "- All rows use the same SAREnv datasets, sizes, victim count, and official path generators from the bridge script.",
            "- Use this table as a credibility check and to choose which candidate families deserve full official-driver evaluation.",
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
    write_json(output_dir / "sarenv_official_candidate_bridge_comparison.json", {"rows": rows})
    _write_markdown(rows, output_dir / "sarenv_official_candidate_bridge_comparison.md")
    print(
        {
            "count": len(rows),
            "json": str(output_dir / "sarenv_official_candidate_bridge_comparison.json"),
            "md": str(output_dir / "sarenv_official_candidate_bridge_comparison.md"),
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
