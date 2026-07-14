"""Analyze CROC region/operator credit from an MD-QD-Swarm run."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from mdqd.io import read_json, read_jsonl, write_json
from mdqd.region_credit import record_region_key


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output-dir", default=None)
    return parser


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# CROC Region Operator Credit Diagnostic",
        "",
        f"Run: `{report['run_dir']}`",
        f"Evaluations: `{report['evaluation_count']}`",
        f"CROC updates: `{report['update_count']}`",
        "",
        "## Operator Summary",
        "",
        "| Operator | Uses | Mean credit | Mean quality delta | Archive update rate |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in report["operator_summary"]:
        lines.append(
            f"| {row['operator_id']} | {row['uses']} | {row['mean_credit']:.5f} | "
            f"{row['mean_quality_delta']:.5f} | {row['archive_update_rate']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Best Region/Operator Pairs",
            "",
            "| Region | Operator | Uses | Mean credit | Archive update rate |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in report["best_region_operator_pairs"][:20]:
        lines.append(
            f"| {row['region_key']} | {row['operator_id']} | {row['uses']} | "
            f"{row['mean_credit']:.5f} | {row['archive_update_rate']:.4f} |"
        )
    lines.extend(
        [
            "",
            "Notes:",
            "",
            "- CROC is useful only if positive credit is region-specific rather than one operator dominating globally.",
            "- Low archive update rate with positive local quality indicates possible descriptor collapse and should not be promoted to the main method.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    run_dir = Path(args.run_dir)
    out_dir = Path(args.output_dir) if args.output_dir else run_dir / "croc_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    records = read_jsonl(run_dir / "evaluations.jsonl")
    croc_path = run_dir / "region_operator_credit.json"
    croc_payload = read_json(croc_path) if croc_path.exists() else {}

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        operator_id = record.get("operator_id")
        if not operator_id:
            continue
        region_key = record_region_key(record, bins=int(croc_payload.get("bins", 6)))
        parent = None
        parent_ids = set(record.get("parent_ids") or [])
        if parent_ids:
            parent = next((item for item in records if item.get("candidate_id") in parent_ids), None)
        grouped[(region_key, str(operator_id))].append(
            {
                "quality_delta": _safe_float(record.get("quality")) - _safe_float(parent.get("quality") if parent else 0.0),
                "credit": _safe_float((record.get("region_operator_credit_update") or {}).get("credit")),
                "archive_updated": 1.0 if record.get("archive_updated") else 0.0,
            }
        )

    region_rows = []
    for (region_key, operator_id), items in grouped.items():
        region_rows.append(
            {
                "region_key": region_key,
                "operator_id": operator_id,
                "uses": len(items),
                "mean_credit": mean([item["credit"] for item in items]),
                "mean_quality_delta": mean([item["quality_delta"] for item in items]),
                "archive_update_rate": mean([item["archive_updated"] for item in items]),
            }
        )
    operator_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in region_rows:
        operator_groups[row["operator_id"]].append(row)
    operator_rows = [
        {
            "operator_id": operator_id,
            "uses": sum(int(item["uses"]) for item in items),
            "mean_credit": mean([float(item["mean_credit"]) for item in items]),
            "mean_quality_delta": mean([float(item["mean_quality_delta"]) for item in items]),
            "archive_update_rate": mean([float(item["archive_update_rate"]) for item in items]),
        }
        for operator_id, items in sorted(operator_groups.items())
    ]
    report = {
        "schema": "md_qd_swarm_croc_analysis_v1",
        "run_dir": str(run_dir),
        "evaluation_count": len(records),
        "update_count": sum(int(row["uses"]) for row in region_rows),
        "operator_summary": sorted(operator_rows, key=lambda item: item["mean_credit"], reverse=True),
        "best_region_operator_pairs": sorted(region_rows, key=lambda item: item["mean_credit"], reverse=True),
        "croc_payload_summary": {
            "region_operator_count": croc_payload.get("region_operator_count", 0),
            "exploration_rate": croc_payload.get("exploration_rate"),
            "min_region_uses": croc_payload.get("min_region_uses"),
        },
    }
    write_json(out_dir / "croc_analysis.json", report)
    _write_csv(report["operator_summary"], out_dir / "operator_summary.csv")
    _write_csv(report["best_region_operator_pairs"], out_dir / "region_operator_pairs.csv")
    _write_markdown(report, out_dir / "croc_analysis.md")
    print({"analysis": str(out_dir / "croc_analysis.md"), "updates": report["update_count"]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
