"""Render a simple top-down trajectory SVG from checkpoint replay output."""

from __future__ import annotations

import argparse
from pathlib import Path

from mdqd.io import read_json


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", required=True)
    parser.add_argument("--output", default=None)
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    eval_dir = Path(args.eval_dir)
    eval_payload = read_json(eval_dir / "checkpoint_eval.json")
    trajectory_payload = read_json(eval_dir / "trajectory.json")
    mission = eval_payload["mission"]
    map_x = float(mission["map_size"][0])
    map_y = float(mission["map_size"][1])
    trajectory = trajectory_payload["trajectory"]
    output = Path(args.output) if args.output else eval_dir / "trajectory.svg"
    width, height = 760, 520
    left, top, plot_w, plot_h = 70, 54, 560, 380
    colors = ["#2662d9", "#d64550", "#16805f", "#cc7a00", "#7f4bb2", "#008a9a", "#425466", "#aa3377"]

    def xy(point: list[float]) -> tuple[float, float]:
        x = left + plot_w * float(point[0]) / max(1e-9, map_x)
        y = top + plot_h - plot_h * float(point[1]) / max(1e-9, map_y)
        return x, y

    n_agents = len(trajectory[0]) if trajectory else 0
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;font-size:12px;fill:#172033}.axis{stroke:#526070;stroke-width:1}.path{fill:none;stroke-width:2;opacity:.9}.label{font-size:13px;font-weight:600}</style>',
        f'<text x="{left}" y="30" class="label">Top-down trajectory: {mission["mission_id"]}</text>',
        f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="#f8fafc" stroke="#526070"/>',
    ]
    for agent_idx in range(n_agents):
        pts = []
        for frame in trajectory:
            x, y = xy(frame[agent_idx])
            pts.append(f"{x:.1f},{y:.1f}")
        color = colors[agent_idx % len(colors)]
        lines.append(f'<polyline points="{" ".join(pts)}" class="path" stroke="{color}"/>')
        if trajectory:
            sx, sy = xy(trajectory[0][agent_idx])
            ex, ey = xy(trajectory[-1][agent_idx])
            lines.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="3" fill="{color}" opacity=".55"/>')
            lines.append(f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="4" fill="{color}"/>')
    metrics = eval_payload["metrics"]
    lines.append(
        f'<text x="{left}" y="{height-52}">success={metrics["success_rate"]:.3f}, coverage={metrics["coverage_rate"]:.3f}, violation={metrics["constraint_violation"]:.3f}, steps={eval_payload["steps"]}</text>'
    )
    lines.append(f'<text x="{left}" y="{height-28}">start: small dots, final: solid dots</text>')
    lines.append("</svg>")
    output.write_text("\n".join(lines), encoding="utf-8")
    print({"output": str(output)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
