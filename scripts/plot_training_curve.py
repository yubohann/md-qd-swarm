"""Render inner-RL training curves as dependency-free SVG."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from mdqd.io import read_json


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", required=True, help="Path to training_result.json")
    parser.add_argument("--output", default=None)
    return parser


def _series(curve: list[dict[str, Any]], key: str) -> list[float]:
    return [float(item.get(key, 0.0)) for item in curve]


def _polyline(xs: list[float], ys: list[float], *, left: int, top: int, width: int, height: int, ymin: float, ymax: float) -> str:
    if not xs:
        return ""
    xmin, xmax = min(xs), max(xs)
    span_x = max(1e-9, xmax - xmin)
    span_y = max(1e-9, ymax - ymin)
    pts = []
    for xval, yval in zip(xs, ys):
        x = left + width * (xval - xmin) / span_x
        y = top + height - height * (yval - ymin) / span_y
        pts.append(f"{x:.1f},{y:.1f}")
    return " ".join(pts)


def main() -> int:
    args = build_argparser().parse_args()
    result_path = Path(args.result)
    payload = read_json(result_path)
    curve = payload.get("training_curve", [])
    output = Path(args.output) if args.output else result_path.with_name("training_curve.svg")
    output.parent.mkdir(parents=True, exist_ok=True)

    xs = _series(curve, "episode")
    success = _series(curve, "success_rate")
    coverage = _series(curve, "coverage_rate")
    violation = _series(curve, "constraint_violation")
    returns = _series(curve, "eval_return")
    ymin = min([0.0, *returns, *success, *coverage, *violation])
    ymax = max([1.0, *returns, *success, *coverage, *violation])

    width, height = 880, 500
    left, top, plot_w, plot_h = 70, 48, 610, 370
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;font-size:12px;fill:#172033}.axis{stroke:#526070;stroke-width:1}.grid{stroke:#d7dde5;stroke-width:1}.line{fill:none;stroke-width:2.5}.label{font-size:13px;font-weight:600}</style>',
        '<text x="70" y="30" class="label">Inner RL training curve</text>',
    ]
    for i in range(6):
        y = top + plot_h - plot_h * i / 5
        val = ymin + (ymax - ymin) * i / 5
        lines.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+plot_w}" y2="{y:.1f}" class="grid"/>')
        lines.append(f'<text x="18" y="{y+4:.1f}">{val:.2f}</text>')
    lines.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" class="axis"/>')
    lines.append(f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" class="axis"/>')
    specs = [
        ("success_rate", success, "#16805f"),
        ("coverage_rate", coverage, "#2662d9"),
        ("constraint_violation", violation, "#d64550"),
        ("eval_return", returns, "#cc7a00"),
    ]
    for idx, (name, values, color) in enumerate(specs):
        pts = _polyline(xs, values, left=left, top=top, width=plot_w, height=plot_h, ymin=ymin, ymax=ymax)
        lines.append(f'<polyline points="{pts}" class="line" stroke="{color}"/>')
        legend_y = top + 20 + idx * 26
        lines.append(f'<line x1="{left+plot_w+36}" y1="{legend_y}" x2="{left+plot_w+66}" y2="{legend_y}" class="line" stroke="{color}"/>')
        lines.append(f'<text x="{left+plot_w+76}" y="{legend_y+4}">{name}</text>')
    final = curve[-1] if curve else {}
    lines.append(f'<text x="{left}" y="{height-38}">final: {final}</text>')
    lines.append("</svg>")
    output.write_text("\n".join(lines), encoding="utf-8")
    print({"output": str(output)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
