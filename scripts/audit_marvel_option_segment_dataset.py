"""Audit offline target-conditioned option-segment rows before training.

This script consumes official option-segment interface smoke JSON artifacts and
checks whether they are strong enough to unlock a tiny supervised warmstart.
It does not run MARVEL, does not train, and does not authorize weak gates.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.marvel_option_segment_dataset import (
    audit_option_segment_dataset,
    rows_from_interface_payload,
)


DEFAULT_INPUTS = [
    "paper_notes/marvel_opq_20260627_option_segment_interface_smoke_m2/marvel_option_segment_interface_smoke.json",
]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-jsons", nargs="+", default=DEFAULT_INPUTS)
    parser.add_argument(
        "--output-dir",
        default="paper_notes/marvel_opq_20260627_option_segment_dataset_audit",
    )
    parser.add_argument("--min-rows-per-schedule", type=int, default=2)
    parser.add_argument("--min-action-change-rate", type=float, default=1.0e-6)
    parser.add_argument("--min-target-axis-hit-rate", type=float, default=0.5)
    parser.add_argument("--strict", action="store_true")
    return parser


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def _read_json(path: str | Path) -> Mapping[str, Any]:
    with _resolve(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, Mapping):
        raise ValueError(f"{path} is not a JSON object")
    return payload


def _write_markdown(path: Path, report: Mapping[str, Any]) -> None:
    audit = report.get("audit") if isinstance(report.get("audit"), Mapping) else {}
    lines = [
        "# MARVEL Option-Segment Dataset Audit",
        "",
        "```text",
        "training_started = false",
        "official_rollouts_started = false",
        "weak_gate_started = false",
        "b48_b80_b120_b160_allowed = false",
        "paper_table_eligible = false",
        "```",
        "",
        f"Dataset audit pass: `{audit.get('dataset_audit_pass')}`",
        f"Minimal warmstart allowed: `{audit.get('minimal_warmstart_allowed')}`",
        "",
        "## Counts",
        "",
        "```text",
        f"row_count = {audit.get('row_count')}",
        f"neutral_row_count = {audit.get('neutral_row_count')}",
        f"nonneutral_row_count = {audit.get('nonneutral_row_count')}",
        f"neutral_ok = {audit.get('neutral_ok')}",
        f"mask_ok = {audit.get('mask_ok')}",
        f"coverage_ok = {audit.get('coverage_ok')}",
        f"action_change_ok = {audit.get('action_change_ok')}",
        f"target_axis_coverage_ok = {audit.get('target_axis_coverage_ok')}",
        f"landing_ok = {audit.get('landing_ok')}",
        "```",
        "",
        "## Schedule Summary",
        "",
        "| Schedule | Rows | Action change | Coverage | Effect |",
        "|---|---:|---:|---|---|",
    ]
    for row in audit.get("schedule_summary", []):
        lines.append(
            "| `{}` | {} | {:.4f} | `{}` | `{}` |".format(
                row.get("schedule_name"),
                row.get("rows"),
                float(row.get("mean_action_change_rate_vs_official", 0.0)),
                row.get("coverage_ok"),
                row.get("action_change_ok"),
            )
        )
    lines.extend(["", "## Axis Summary", "", "| Axis | Rows | Hits | Observed | Hit rate | Landing |", "|---|---:|---:|---:|---:|---|"])
    for row in audit.get("axis_summary", []):
        lines.append(
            "| `{}` | {} | {} | {} | {:.4f} | `{}` |".format(
                row.get("axis"),
                row.get("rows"),
                row.get("direction_hits"),
                row.get("direction_observed"),
                float(row.get("direction_hit_rate", 0.0)),
                row.get("landing_ok"),
            )
        )
    lines.extend(
        [
            "",
            "Decision:",
            "",
            str(report.get("decision")),
            "",
            "Boundary: offline dataset audit only. A pass here is not a weak gate, not b48+, and not paper evidence.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    sources = []
    for input_json in args.input_jsons:
        path = _resolve(input_json)
        payload = _read_json(path)
        source_rows = rows_from_interface_payload(payload, source=str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path))
        rows.extend(source_rows)
        sources.append({"path": str(path), "rows": len(source_rows)})
    audit = audit_option_segment_dataset(
        rows,
        min_rows_per_schedule=int(args.min_rows_per_schedule),
        min_action_change_rate=float(args.min_action_change_rate),
        min_target_axis_hit_rate=float(args.min_target_axis_hit_rate),
    )
    decision = (
        "Dataset audit permits a minimal supervised option/sequence warmstart only; weak gate remains forbidden."
        if audit["minimal_warmstart_allowed"]
        else "Dataset audit does not unlock training. Continue official tiny data/landing diagnostics or revise schedules."
    )
    report = {
        "schema": "md_qd_swarm_marvel_option_segment_dataset_audit_v0",
        "purpose": "offline_target_conditioned_option_sequence_dataset_audit_no_training",
        "training_started": False,
        "official_rollouts_started": False,
        "weak_gate_started": False,
        "b48_b80_b120_b160_allowed": False,
        "paper_table_eligible": False,
        "config": vars(args),
        "sources": sources,
        "rows": [row.to_dict() for row in rows],
        "audit": audit,
        "decision": decision,
    }
    (output_dir / "marvel_option_segment_dataset_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_dir / "marvel_option_segment_dataset_audit.md", report)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "dataset_audit_pass": audit["dataset_audit_pass"],
                "minimal_warmstart_allowed": audit["minimal_warmstart_allowed"],
                "rows": len(rows),
            },
            indent=2,
        )
    )
    if bool(args.strict) and not bool(audit["dataset_audit_pass"]):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
