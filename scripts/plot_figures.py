"""Create dependency-free comparison tables and SVG figures for smoke runs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from mdqd.io import read_json, read_jsonl


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dirs", nargs="+", required=True)
    parser.add_argument("--output-dir", default="figures/latest")
    return parser


def load_run(run_dir: Path) -> dict[str, Any]:
    records = read_jsonl(run_dir / "evaluations.jsonl")
    archive = read_json(run_dir / "archive.json")
    config = read_json(run_dir / "run_config.json")
    algorithm = str(config.get("algorithm", {}).get("name", run_dir.name))
    best_quality = max((float(item.get("quality", 0.0)) for item in records), default=0.0)
    return {
        "run_dir": run_dir,
        "algorithm": algorithm,
        "evaluator": str(config.get("evaluator", "proxy")),
        "fidelity": str(config.get("fidelity", {}).get("initial", "F0_proxy")),
        "records": records,
        "archive": archive,
        "evaluations": len(records),
        "cell_count": int(archive.get("cell_count", 0)),
        "coverage": float(archive.get("coverage", 0.0)),
        "qd_score": float(archive.get("qd_score", 0.0)),
        "best_quality": best_quality,
    }


def cumulative_qd(records: list[dict[str, Any]]) -> list[float]:
    total = 0.0
    curve = []
    for item in records:
        if item.get("archive_updated"):
            total += max(0.0, float(item.get("quality", 0.0)))
        curve.append(total)
    return curve


def write_csv(runs: list[dict[str, Any]], output_dir: Path) -> None:
    with (output_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "algorithm",
                "evaluator",
                "fidelity",
                "evaluations",
                "archive_cells",
                "archive_coverage",
                "qd_score",
                "best_quality",
                "run_dir",
            ],
        )
        writer.writeheader()
        for run in runs:
            writer.writerow(
                {
                    "algorithm": run["algorithm"],
                    "evaluator": run["evaluator"],
                    "fidelity": run["fidelity"],
                    "evaluations": run["evaluations"],
                    "archive_cells": run["cell_count"],
                    "archive_coverage": f"{run['coverage']:.6f}",
                    "qd_score": f"{run['qd_score']:.6f}",
                    "best_quality": f"{run['best_quality']:.6f}",
                    "run_dir": run["run_dir"],
                }
            )


def write_markdown(runs: list[dict[str, Any]], output_dir: Path) -> None:
    lines = [
        "# MD-QD-Swarm Smoke Matrix",
        "",
        "These are smoke-scale runs. They validate plumbing and relative metric contracts only; do not cite them as paper evidence.",
        "",
        "| Algorithm | Evaluator | Fidelity | Evaluations | Archive cells | Coverage | QD-score | Best quality |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for run in sorted(runs, key=lambda item: item["qd_score"], reverse=True):
        lines.append(
            f"| {run['algorithm']} | {run['evaluator']} | {run['fidelity']} | {run['evaluations']} | {run['cell_count']} | "
            f"{run['coverage']:.4f} | {run['qd_score']:.4f} | {run['best_quality']:.4f} |"
        )
    lines.extend(
        [
            "",
            "Generated artifacts:",
            "",
            "- `comparison.csv`",
            "- `search_curves.svg`",
            "- `archive_heatmap_*.svg`",
        ]
    )
    (output_dir / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def svg_header(width: int, height: int) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;font-size:12px;fill:#172033}.axis{stroke:#526070;stroke-width:1}.grid{stroke:#d7dde5;stroke-width:1}.line{fill:none;stroke-width:2.5}.label{font-size:13px;font-weight:600}</style>',
    ]


def write_search_curves(runs: list[dict[str, Any]], output_dir: Path) -> None:
    width, height = 960, 520
    left, right, top, bottom = 68, 220, 44, 60
    plot_w = width - left - right
    plot_h = height - top - bottom
    colors = ["#2662d9", "#d64550", "#16805f", "#cc7a00", "#7f4bb2", "#425466", "#008a9a"]
    curves = [(run, cumulative_qd(run["records"])) for run in runs]
    max_x = max((len(curve) for _, curve in curves), default=1)
    max_y = max((max(curve) if curve else 0.0 for _, curve in curves), default=1.0)
    max_y = max(1.0, max_y)
    lines = svg_header(width, height)
    lines.append('<text x="68" y="28" class="label">QD-score search curves (smoke scale)</text>')
    for i in range(6):
        y = top + plot_h - (plot_h * i / 5)
        val = max_y * i / 5
        lines.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" class="grid"/>')
        lines.append(f'<text x="16" y="{y + 4:.1f}">{val:.2f}</text>')
    lines.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" class="axis"/>')
    lines.append(f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" class="axis"/>')
    lines.append(f'<text x="{left + plot_w / 2 - 34:.1f}" y="{height - 18}">evaluation</text>')
    lines.append(f'<text x="14" y="{top - 16}">QD</text>')
    for idx, (run, curve) in enumerate(curves):
        if not curve:
            continue
        color = colors[idx % len(colors)]
        points = []
        for i, val in enumerate(curve):
            x = left + (plot_w * i / max(1, max_x - 1))
            y = top + plot_h - (plot_h * val / max_y)
            points.append(f"{x:.1f},{y:.1f}")
        lines.append(f'<polyline points="{" ".join(points)}" class="line" stroke="{color}"/>')
        legend_y = top + 18 + idx * 24
        lines.append(f'<line x1="{width-right+30}" y1="{legend_y}" x2="{width-right+58}" y2="{legend_y}" class="line" stroke="{color}"/>')
        lines.append(f'<text x="{width-right+66}" y="{legend_y + 4}">{run["algorithm"]}</text>')
    lines.append("</svg>")
    (output_dir / "search_curves.svg").write_text("\n".join(lines), encoding="utf-8")


def write_archive_heatmap(run: dict[str, Any], output_dir: Path) -> None:
    cells = run["archive"].get("cells", [])
    width, height = 620, 560
    margin = 72
    grid = 360
    bins = max(2, int(run["archive"].get("bins", 6)))
    cell = grid / bins
    max_quality = max((float(item.get("quality", 0.0)) for item in cells), default=1.0)
    lines = svg_header(width, height)
    title = f"Archive heatmap: {run['algorithm']} (dims 0-1 projection)"
    lines.append(f'<text x="72" y="30" class="label">{title}</text>')
    lines.append(f'<rect x="{margin}" y="{margin}" width="{grid}" height="{grid}" fill="#f8fafc" stroke="#526070"/>')
    occupied: dict[tuple[int, int], float] = {}
    for item in cells:
        cell_id = str(item.get("cell_id", ""))
        parts = [int(part) for part in cell_id.split("_") if part.isdigit()]
        if len(parts) < 2:
            continue
        key = (parts[0], parts[1])
        occupied[key] = max(occupied.get(key, 0.0), float(item.get("quality", 0.0)))
    for x_idx in range(bins):
        for y_idx in range(bins):
            quality = occupied.get((x_idx, y_idx))
            x = margin + x_idx * cell
            y = margin + grid - (y_idx + 1) * cell
            if quality is None:
                fill = "#eef2f7"
            else:
                ratio = min(1.0, max(0.0, quality / max(1e-9, max_quality)))
                r = int(238 - 170 * ratio)
                g = int(242 - 95 * ratio)
                b = int(247 - 50 * ratio)
                fill = f"#{r:02x}{g:02x}{b:02x}"
            lines.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{cell:.1f}" height="{cell:.1f}" fill="{fill}" stroke="white"/>')
    lines.append(f'<text x="{margin + grid / 2 - 88:.1f}" y="{margin + grid + 42}">formation compactness bin</text>')
    lines.append(f'<text x="18" y="{margin - 18}">search dispersion bin</text>')
    lines.append(f'<text x="{margin}" y="{height - 38}">cells={run["cell_count"]}, qd_score={run["qd_score"]:.3f}, best={run["best_quality"]:.3f}</text>')
    lines.append("</svg>")
    safe_name = str(run["algorithm"]).replace("/", "_").replace("\\", "_")
    (output_dir / f"archive_heatmap_{safe_name}.svg").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    runs = [load_run(Path(item)) for item in args.run_dirs]
    write_csv(runs, output_dir)
    write_markdown(runs, output_dir)
    write_search_curves(runs, output_dir)
    for run in runs:
        write_archive_heatmap(run, output_dir)
    print({"output_dir": str(output_dir), "runs": [str(run["run_dir"]) for run in runs]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
