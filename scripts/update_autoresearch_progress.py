"""Refresh the autoresearch progress figure from the canonical TSV log."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt

from style_presets import OKABE_ITO, rcparams


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="autoresearch-results.tsv")
    parser.add_argument("--output", default="progress.png")
    parser.add_argument(
        "--target",
        type=float,
        default=8.0,
        help="Ordinal evidence-stage target declared by research.md (default: 8).",
    )
    parser.add_argument(
        "--pdf-output",
        default=None,
        help="Optional PDF destination; defaults to the PNG output with a .pdf suffix.",
    )
    return parser


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _load_rows(path: Path) -> list[dict[str, object]]:
    """Load the canonical metric_value column and accept legacy score logs."""
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            try:
                score = row.get("metric_value") or row.get("score")
                if score is None:
                    continue
                rows.append(
                    {
                        "iteration": int(row["iteration"]),
                        "score": float(score),
                        "status": row.get("status", ""),
                    }
                )
            except (KeyError, TypeError, ValueError):
                continue
    return sorted(rows, key=lambda item: int(item["iteration"]))


def _is_kept(status: str) -> bool:
    return status.strip().casefold() in {"baseline", "kept", "reference"}


def main() -> int:
    args = build_argparser().parse_args()
    root = _project_root()
    input_path = (root / args.input).resolve()
    output_path = (root / args.output).resolve()
    pdf_output_path = (
        (root / args.pdf_output).resolve()
        if args.pdf_output
        else output_path.with_suffix(".pdf")
    )
    rows = _load_rows(input_path)
    if not rows:
        raise RuntimeError(f"No valid progress rows found in {input_path}")

    xs = [int(row["iteration"]) for row in rows]
    ys = [float(row["score"]) for row in rows]
    best: list[float] = []
    current_best = -math.inf
    for score in ys:
        current_best = max(current_best, score)
        best.append(current_best)

    kept = [row for row in rows if _is_kept(str(row["status"]))]
    other = [row for row in rows if row not in kept]

    rcparams()
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(xs, best, color=OKABE_ITO[2], linewidth=1.8, label="best so far")
    if kept:
        ax.scatter(
            [int(row["iteration"]) for row in kept],
            [float(row["score"]) for row in kept],
            s=42,
            color=OKABE_ITO[4],
            label="kept",
        )
    if other:
        ax.scatter(
            [int(row["iteration"]) for row in other],
            [float(row["score"]) for row in other],
            s=42,
            facecolors="white",
            edgecolors=OKABE_ITO[5],
            linewidths=1.4,
            label="reverted",
        )
    ax.axhline(args.target, color=OKABE_ITO[0], linestyle="--", linewidth=1.1, label="target")
    ax.set_xlabel("iteration")
    ax.set_ylabel("evidence-stage ordinal")
    x_pad = 0.35 if len(xs) == 1 else 0.2
    ax.set_xlim(min(xs) - x_pad, max(xs) + x_pad)
    ax.set_ylim(min(0.0, min(ys) - 0.25), max(args.target, max(ys)) + 0.4)
    ax.grid(axis="y", alpha=0.18, linewidth=0.6)
    legend = ax.legend(loc="lower right", frameon=True, edgecolor="black", framealpha=1.0)
    legend_colors = [OKABE_ITO[2], OKABE_ITO[4], OKABE_ITO[5], OKABE_ITO[0]]
    for text, color in zip(legend.get_texts(), legend_colors, strict=False):
        text.set_color(color)
    fig.tight_layout(pad=1.5)
    fig.savefig(output_path, dpi=600)
    fig.savefig(pdf_output_path)
    plt.close(fig)
    print(
        json.dumps(
            {
                "status": "pass",
                "input": str(input_path),
                "png_output": str(output_path),
                "pdf_output": str(pdf_output_path),
                "row_count": len(rows),
                "latest_iteration": xs[-1],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
