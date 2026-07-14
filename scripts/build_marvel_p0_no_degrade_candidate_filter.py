"""Build a conservative MARVEL P0 no-degrade candidate filter.

This is a guard, not a training script.  It selects only candidates that have
already appeared in multiple official-alignment diagnostics and stayed within
the allowed explored/quality margin relative to the official checkpoint.
If no candidate passes, the correct output is an empty filter plus a blocked
decision.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_ALIGNMENT_JSONS = [
    "paper_notes/abc_exec_20260626_P0_official_alignment_matrix_e2_k2/marvel_official_alignment_gate.json",
    "paper_notes/abc_exec_20260626_P0_mdqd_official_cell_pool_n6_e1_k12/marvel_official_alignment_gate.json",
    "paper_notes/abc_exec_20260626_P0_mdqd_official_cell_top3_holdout_n6_e2/marvel_official_alignment_gate.json",
    "paper_notes/abc_exec_20260626_C_official_robust_alignment_e2_top1_modal_v2/marvel_official_alignment_gate.json",
]


def _num(value: Any) -> float | None:
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _candidate_rows(path: Path, algorithm: str) -> list[dict[str, Any]]:
    data = _read_json(path)
    official = data.get("official_checkpoint_summary", {})
    official_explored = _num(official.get("explored_rate_mean"))
    official_quality = _num(official.get("quality_mean"))
    out: list[dict[str, Any]] = []
    summary = data.get("algorithm_summaries", {}).get(algorithm, {})
    rows = summary.get("candidate_rows", [])
    if not isinstance(rows, list):
        return out
    for row in rows:
        if not isinstance(row, dict):
            continue
        policy_id = row.get("policy_id")
        if not policy_id:
            continue
        metrics = row.get("episode_metrics", {})
        explored = _num(metrics.get("explored_rate_mean"))
        quality = _num(metrics.get("quality_mean"))
        out.append(
            {
                "policy_id": str(policy_id),
                "source_run": path.parent.name,
                "official_explored": official_explored,
                "official_quality": official_quality,
                "explored": explored,
                "quality": quality,
                "success": _num(metrics.get("success_rate_mean")),
                "explored_gap": (explored - official_explored) if explored is not None and official_explored is not None else None,
                "quality_gap": (quality - official_quality) if quality is not None and official_quality is not None else None,
                "cell": row.get("official_cell_id"),
                "modal_cell": row.get("official_modal_cell_id"),
                "cell_stability": _num(row.get("official_cell_stability")),
                "modal_fraction": _num(row.get("official_modal_cell_fraction")),
                "descriptor_uncertainty": _num(row.get("official_descriptor_std_mean")),
            }
        )
    return out


def _safe_mean(values: list[float | None]) -> float | None:
    items = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(mean(items)) if items else None


def build_filter(
    paths: list[Path],
    *,
    algorithm: str,
    min_support: int,
    explored_margin: float,
    quality_margin: float,
    max_descriptor_uncertainty: float,
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    missing: list[str] = []
    for path in paths:
        if not path.exists():
            missing.append(str(path))
            continue
        for row in _candidate_rows(path, algorithm):
            grouped[row["policy_id"]].append(row)

    candidate_reports: list[dict[str, Any]] = []
    selected: list[str] = []
    for policy_id, rows in sorted(grouped.items()):
        support = len({row["source_run"] for row in rows})
        explored_gaps = [row["explored_gap"] for row in rows]
        quality_gaps = [row["quality_gap"] for row in rows]
        uncertainties = [row["descriptor_uncertainty"] for row in rows]
        cells = [row.get("cell") for row in rows]
        pass_support = support >= min_support
        pass_explored = all(
            gap is not None and gap >= -abs(explored_margin)
            for gap in explored_gaps
        )
        pass_quality = all(
            gap is not None and gap >= -abs(quality_margin)
            for gap in quality_gaps
        )
        pass_uncertainty = all(
            value is None or value <= max_descriptor_uncertainty
            for value in uncertainties
        )
        pass_filter = pass_support and pass_explored and pass_quality and pass_uncertainty
        if pass_filter:
            selected.append(policy_id)
        candidate_reports.append(
            {
                "policy_id": policy_id,
                "support": support,
                "pass_support": pass_support,
                "pass_explored": pass_explored,
                "pass_quality": pass_quality,
                "pass_uncertainty": pass_uncertainty,
                "pass_filter": pass_filter,
                "mean_explored_gap": _safe_mean(explored_gaps),
                "min_explored_gap": min((gap for gap in explored_gaps if gap is not None), default=None),
                "mean_quality_gap": _safe_mean(quality_gaps),
                "min_quality_gap": min((gap for gap in quality_gaps if gap is not None), default=None),
                "mean_descriptor_uncertainty": _safe_mean(uncertainties),
                "cell_change_count": max(0, len(set(cells)) - 1),
                "rows": rows,
            }
        )

    return {
        "schema": "md_qd_swarm_marvel_p0_no_degrade_candidate_filter_v1",
        "algorithm": algorithm,
        "alignment_jsons": [str(path) for path in paths if path.exists()],
        "missing_alignment_jsons": missing,
        "min_support": min_support,
        "explored_margin": explored_margin,
        "quality_margin": quality_margin,
        "max_descriptor_uncertainty": max_descriptor_uncertainty,
        "selected_policy_ids": selected,
        "selected_count": len(selected),
        "candidate_count": len(candidate_reports),
        "scaleup_allowed_by_filter": bool(selected),
        "decision": (
            "candidate_filter_passed"
            if selected
            else "no_candidate_passed_multirun_no_degrade_filter"
        ),
        "candidate_reports": candidate_reports,
    }


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def write_markdown(report: dict[str, Any], output: Path) -> None:
    rows = [
        "# MARVEL P0 No-Degrade Candidate Filter",
        "",
        f"Schema: `{report['schema']}`",
        "",
        f"Decision: `{report['decision']}`",
        f"Selected count: `{report['selected_count']}`",
        f"Scale-up allowed by filter: `{report['scaleup_allowed_by_filter']}`",
        "",
        "## Thresholds",
        "",
        "```text",
        f"min_support = {report['min_support']}",
        f"explored_margin = {report['explored_margin']}",
        f"quality_margin = {report['quality_margin']}",
        f"max_descriptor_uncertainty = {report['max_descriptor_uncertainty']}",
        "```",
        "",
        "## Candidate Summary",
        "",
        "| Policy | Support | Pass | Min explored gap | Min quality gap | Mean uncertainty | Cell changes |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for item in report["candidate_reports"]:
        rows.append(
            "| {policy} | {support} | {passed} | {egap} | {qgap} | {unc} | {cells} |".format(
                policy=item["policy_id"],
                support=item["support"],
                passed=item["pass_filter"],
                egap=_fmt(item["min_explored_gap"]),
                qgap=_fmt(item["min_quality_gap"]),
                unc=_fmt(item["mean_descriptor_uncertainty"]),
                cells=item["cell_change_count"],
            )
        )
    rows.extend(
        [
            "",
            "## Guard",
            "",
            "```text",
            "An empty selected list is a stop signal, not a reason to relax gates.",
            "Do not use this filter as evidence of learned-executor success.",
            "Use it only to prevent unstable candidates from entering broader official gates.",
            "```",
            "",
        ]
    )
    output.write_text("\n".join(rows), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--alignment-json", nargs="*", default=DEFAULT_ALIGNMENT_JSONS)
    parser.add_argument("--algorithm", default="md_qd_swarm")
    parser.add_argument("--min-support", type=int, default=2)
    parser.add_argument("--explored-margin", type=float, default=0.10)
    parser.add_argument("--quality-margin", type=float, default=0.15)
    parser.add_argument("--max-descriptor-uncertainty", type=float, default=0.15)
    parser.add_argument("--output-dir", default="paper_notes/abc_exec_20260626_P0_no_degrade_candidate_filter_v1")
    args = parser.parse_args()

    paths = [Path(item) if Path(item).is_absolute() else ROOT / item for item in args.alignment_json]
    output_dir = (ROOT / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    report = build_filter(
        paths,
        algorithm=args.algorithm,
        min_support=args.min_support,
        explored_margin=args.explored_margin,
        quality_margin=args.quality_margin,
        max_descriptor_uncertainty=args.max_descriptor_uncertainty,
    )
    (output_dir / "marvel_p0_no_degrade_candidate_filter.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_markdown(report, output_dir / "marvel_p0_no_degrade_candidate_filter.md")
    (output_dir / "selected_policy_ids.txt").write_text(
        "\n".join(report["selected_policy_ids"]) + ("\n" if report["selected_policy_ids"] else ""),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "selected_count": report["selected_count"],
                "decision": report["decision"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
