"""Apply MARVEL go/no-go gates to a matrix summary."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from mdqd.io import read_json, write_json


WEAK_BASELINES = {"random", "sobol"}
STRONG_BASELINES = {"map_elites", "cma_me", "nsga2", "sa_rvea", "age_moea2"}


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--gate", choices=["weak", "strong"], default="weak")
    parser.add_argument("--output-dir", required=True)
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _metric(row: dict[str, Any], name: str) -> float:
    return float(row.get(f"{name}_mean", 0.0))


def _by_algorithm(summary: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row.get("algorithm")): row for row in summary}


def _mdqd_rows(summary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for row in summary:
        name = str(row.get("algorithm", ""))
        if name == "md_qd_swarm" or name.startswith("mdqd") or name.startswith("md_qd"):
            rows.append(row)
    return rows


def _best_mdqd(summary: list[dict[str, Any]]) -> dict[str, Any] | None:
    rows = _mdqd_rows(summary)
    if not rows:
        return None
    return max(rows, key=lambda row: (_metric(row, "qd_score"), _metric(row, "archive_cell_count")))


def _rank_by(summary: list[dict[str, Any]], metric: str) -> list[str]:
    rows = sorted(summary, key=lambda row: _metric(row, metric), reverse=True)
    return [str(row.get("algorithm", "unknown")) for row in rows]


def _weak_gate(summary: list[dict[str, Any]]) -> dict[str, Any]:
    by_alg = _by_algorithm(summary)
    best = _best_mdqd(summary)
    checks: list[dict[str, Any]] = []
    if best is None:
        return {"pass": False, "reason": "no MD-QD row found", "checks": checks}
    missing = sorted(name for name in WEAK_BASELINES if name not in by_alg)
    if missing:
        return {"pass": False, "reason": f"missing weak baselines: {missing}", "best_mdqd": best, "checks": checks}

    max_weak_qd = max(_metric(by_alg[name], "qd_score") for name in WEAK_BASELINES)
    max_weak_cells = max(_metric(by_alg[name], "archive_cell_count") for name in WEAK_BASELINES)
    max_weak_best_quality = max(_metric(by_alg[name], "best_quality") for name in WEAK_BASELINES)
    max_weak_mean_quality = max(_metric(by_alg[name], "mean_quality") for name in WEAK_BASELINES)
    checks.extend(
        [
            {
                "name": "mdqd_qd_score_gt_weak",
                "pass": _metric(best, "qd_score") > max_weak_qd,
                "mdqd": _metric(best, "qd_score"),
                "threshold": max_weak_qd,
            },
            {
                "name": "mdqd_cells_gt_weak",
                "pass": _metric(best, "archive_cell_count") > max_weak_cells,
                "mdqd": _metric(best, "archive_cell_count"),
                "threshold": max_weak_cells,
            },
            {
                "name": "mdqd_quality_gt_one_weak_quality_metric",
                "pass": (
                    _metric(best, "best_quality") > max_weak_best_quality
                    or _metric(best, "mean_quality") > max_weak_mean_quality
                ),
                "mdqd_best_quality": _metric(best, "best_quality"),
                "weak_best_quality": max_weak_best_quality,
                "mdqd_mean_quality": _metric(best, "mean_quality"),
                "weak_mean_quality": max_weak_mean_quality,
            },
        ]
    )
    return {
        "pass": all(bool(item["pass"]) for item in checks),
        "best_mdqd": best,
        "checks": checks,
        "rank_qd_score": _rank_by(summary, "qd_score"),
        "rank_cells": _rank_by(summary, "archive_cell_count"),
    }


def _strong_gate(summary: list[dict[str, Any]]) -> dict[str, Any]:
    weak = _weak_gate(summary)
    checks: list[dict[str, Any]] = list(weak.get("checks", []))
    best = _best_mdqd(summary)
    by_alg = _by_algorithm(summary)
    if best is None:
        return {"pass": False, "reason": "no MD-QD row found", "checks": checks}
    missing = sorted(name for name in STRONG_BASELINES if name not in by_alg)
    if missing:
        return {"pass": False, "reason": f"missing strong baselines: {missing}", "best_mdqd": best, "checks": checks}

    qd_rank = _rank_by(summary, "qd_score")
    mdqd_name = str(best.get("algorithm"))
    qd_wins = sum(_metric(best, "qd_score") > _metric(by_alg[name], "qd_score") for name in STRONG_BASELINES)
    cell_wins = sum(
        _metric(best, "archive_cell_count") > _metric(by_alg[name], "archive_cell_count")
        for name in STRONG_BASELINES
    )
    max_strong_best_quality = max(_metric(by_alg[name], "best_quality") for name in STRONG_BASELINES)
    checks.extend(
        [
            {
                "name": "mdqd_top2_qd_score",
                "pass": mdqd_name in qd_rank[:2],
                "rank_qd_score": qd_rank,
            },
            {
                "name": "mdqd_qd_score_beats_4_of_5_strong",
                "pass": qd_wins >= 4,
                "wins": qd_wins,
                "needed": 4,
            },
            {
                "name": "mdqd_cells_beats_3_of_5_strong",
                "pass": cell_wins >= 3,
                "wins": cell_wins,
                "needed": 3,
            },
            {
                "name": "mdqd_best_quality_within_95pct_of_best_strong",
                "pass": _metric(best, "best_quality") >= 0.95 * max_strong_best_quality,
                "mdqd": _metric(best, "best_quality"),
                "threshold": 0.95 * max_strong_best_quality,
                "best_strong": max_strong_best_quality,
            },
        ]
    )
    return {
        "pass": all(bool(item["pass"]) for item in checks),
        "best_mdqd": best,
        "checks": checks,
        "rank_qd_score": qd_rank,
        "rank_cells": _rank_by(summary, "archive_cell_count"),
        "strong_qd_wins": qd_wins,
        "strong_cell_wins": cell_wins,
    }


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# MARVEL Matrix Gate",
        "",
        f"Gate: `{report['gate']}`",
        f"Pass: `{report['pass']}`",
        f"Summary: `{report['summary_path']}`",
        "",
    ]
    if report.get("reason"):
        lines.extend(["Reason:", "", f"- {report['reason']}", ""])
    best = report.get("best_mdqd") or {}
    if best:
        lines.extend(
            [
                "## Best MD-QD Row",
                "",
                f"- algorithm: `{best.get('algorithm')}`",
                f"- QD-score: `{_metric(best, 'qd_score'):.6f}`",
                f"- cells: `{_metric(best, 'archive_cell_count'):.6f}`",
                f"- best_quality: `{_metric(best, 'best_quality'):.6f}`",
                f"- mean_quality: `{_metric(best, 'mean_quality'):.6f}`",
                "",
            ]
        )
    lines.extend(["## Checks", "", "| Check | Pass | Value | Threshold |", "|---|---:|---:|---:|"])
    for item in report.get("checks", []):
        value = item.get("mdqd", item.get("wins", ""))
        threshold = item.get("threshold", item.get("needed", ""))
        lines.append(f"| {item.get('name')} | {item.get('pass')} | {value} | {threshold} |")
    lines.extend(
        [
            "",
            "## Ranks",
            "",
            f"- QD-score rank: `{report.get('rank_qd_score', [])}`",
            f"- Cell rank: `{report.get('rank_cells', [])}`",
            "",
        ]
    )
    if not report.get("pass"):
        lines.extend(
            [
                "## Stop Rule",
                "",
                "This gate failed. Do not scale MARVEL budget or move to official bridge until the failure diagnosis is complete.",
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    summary_path = Path(args.summary)
    if not summary_path.is_absolute():
        summary_path = root / summary_path
    payload = read_json(summary_path)
    summary = list(payload.get("summary", []))
    result = _weak_gate(summary) if args.gate == "weak" else _strong_gate(summary)
    report = {
        "schema": "md_qd_swarm_marvel_matrix_gate_v1",
        "summary_path": str(summary_path),
        "gate": args.gate,
        **result,
    }
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "marvel_matrix_gate.json", report)
    _write_markdown(report, output_dir / "marvel_matrix_gate.md")
    print({"gate": args.gate, "pass": bool(report.get("pass")), "output_dir": str(output_dir)})
    return 0 if bool(report.get("pass")) else 2


if __name__ == "__main__":
    raise SystemExit(main())

