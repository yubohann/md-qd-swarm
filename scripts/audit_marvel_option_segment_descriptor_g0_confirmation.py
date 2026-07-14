"""Confirm a frozen option-segment MARVEL descriptor-bank G0 candidate.

This report-only script turns the option-segment descriptor-bank screen into
the missing G0 artifacts: distribution report, feasible envelope, candidate
correlation table, and a scoped decision.  It does not run official rollouts,
train OPQ, or unlock weak gates.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_marvel_descriptor_bank_controllability import _axis_values, _load_smoke_rows


DEFAULT_TRAIN_JSON = [
    "paper_notes/marvel_opq_20260627_option_segment_telemetry_train_m2_s12/marvel_descriptor_bank_targeted_telemetry.json",
    "paper_notes/marvel_opq_20260627_option_segment_telemetry_train_m1_map2_s12/marvel_descriptor_bank_targeted_telemetry.json",
]

DEFAULT_HELDOUT_JSON = [
    "paper_notes/marvel_opq_20260627_option_segment_telemetry_heldout_m2_s12/marvel_descriptor_bank_targeted_telemetry.json",
    "paper_notes/marvel_opq_20260627_option_segment_telemetry_heldout_m1_map5_s12/marvel_descriptor_bank_targeted_telemetry.json",
]

DEFAULT_TRAIN_AUDIT = "paper_notes/marvel_opq_20260627_option_segment_descriptor_bank_train_m3_g0/marvel_descriptor_bank_controllability_audit.json"
DEFAULT_HELDOUT_AUDIT = "paper_notes/marvel_opq_20260627_option_segment_descriptor_bank_heldout_m3_g0/marvel_descriptor_bank_controllability_audit.json"
DEFAULT_COMBINED_AUDIT = "paper_notes/marvel_opq_20260627_option_segment_descriptor_bank_train_heldout_m3_g0/marvel_descriptor_bank_controllability_audit.json"

FROZEN_AXES = (
    "communication_density",
    "final_overlap_ratio",
    "revisit_overlap_ratio",
)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-json", nargs="+", default=DEFAULT_TRAIN_JSON)
    parser.add_argument("--heldout-json", nargs="+", default=DEFAULT_HELDOUT_JSON)
    parser.add_argument("--train-audit-json", default=DEFAULT_TRAIN_AUDIT)
    parser.add_argument("--heldout-audit-json", default=DEFAULT_HELDOUT_AUDIT)
    parser.add_argument("--combined-audit-json", default=DEFAULT_COMBINED_AUDIT)
    parser.add_argument("--frozen-axes", nargs="+", default=list(FROZEN_AXES))
    parser.add_argument(
        "--output-dir",
        default="paper_notes/marvel_opq_20260627_option_segment_descriptor_g0_confirmation",
    )
    return parser


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def _read_json(path: str | Path) -> Mapping[str, Any]:
    with _resolve(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    try:
        return float(value)
    except Exception:
        return str(value)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(_jsonable(payload), handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _load_rows(paths: Sequence[str]) -> list[dict[str, Any]]:
    rows, _sources = _load_smoke_rows(paths)
    return rows


def _row_split_values(rows: Sequence[Mapping[str, Any]], axes: Sequence[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in rows:
        values = _axis_values(row)
        out.append(
            {
                "variant": row.get("variant"),
                "feature_name": row.get("feature_name"),
                "map_index": row.get("map_index"),
                "repeat": row.get("repeat"),
                "seed": row.get("seed"),
                "is_neutral": str(row.get("variant")) == "official",
                **{axis: float(values.get(axis, 0.0)) for axis in axes},
            }
        )
    return out


def _distribution(rows: Sequence[Mapping[str, Any]], axes: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for axis in axes:
        values = [float(row.get(axis, 0.0)) for row in rows]
        neutral_values = [float(row.get(axis, 0.0)) for row in rows if bool(row.get("is_neutral"))]
        out[axis] = {
            "count": len(values),
            "mean": statistics.fmean(values) if values else 0.0,
            "median": statistics.median(values) if values else 0.0,
            "min": min(values) if values else 0.0,
            "max": max(values) if values else 0.0,
            "neutral_median": statistics.median(neutral_values) if neutral_values else 0.0,
            "neutral_count": len(neutral_values),
        }
    return out


def _axis_lookup(audit: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {str(row.get("name")): row for row in audit.get("axis_rows", [])}


def _subset_passes(audit: Mapping[str, Any], axes: Sequence[str]) -> bool:
    target = tuple(sorted(str(axis) for axis in axes))
    for row in audit.get("candidate_subsets", audit.get("subset_rows", [])):
        row_axes = tuple(sorted(str(axis) for axis in row.get("axes", [])))
        if row_axes == target:
            return bool(row.get("controllability_pass", row.get("pass")))
    return False


def _axis_status(split: str, audit: Mapping[str, Any], axes: Sequence[str]) -> list[dict[str, Any]]:
    lookup = _axis_lookup(audit)
    rows = []
    for axis in axes:
        item = lookup.get(axis, {})
        best = item.get("best_feature") or {}
        rows.append(
            {
                "split": split,
                "axis": axis,
                "accepted": bool(item.get("accepted")),
                "best_candidate_feature": best.get("name"),
                "abs_correlation": best.get("abs_correlation"),
                "directional_hit_rate": best.get("directional_hit_rate"),
                "directional_observed": best.get("directional_observed"),
                "realized_std": item.get("realized_std"),
                "reason": item.get("reason"),
            }
        )
    return rows


def _markdown(payload: Mapping[str, Any]) -> str:
    axes = ", ".join(payload["frozen_axes"])
    lines = [
        "# MARVEL Option-Segment Descriptor G0 Confirmation",
        "",
        f"Scoped G0 pass: `{payload['g0_option_segment_descriptor_pass']}`",
        f"Frozen axes: `{axes}`",
        "",
        "## Contract",
        "",
        "```text",
        "training_started = false",
        "official_rollouts_started_by_this_script = false",
        f"opq_lite_interface_gate_allowed = {str(payload['opq_lite_interface_gate_allowed']).lower()}",
        f"opq_lite_training_allowed = {str(payload['opq_lite_training_allowed']).lower()}",
        "weak_gate_allowed = false",
        "paper_table_eligible = false",
        "```",
        "",
        "## Split Status",
        "",
        "| Split | G0 bank pass | Frozen subset pass |",
        "|---|---|---|",
    ]
    for row in payload["split_status"]:
        lines.append(
            f"| {row['split']} | `{row['g0_bank_controllability_pass']}` | `{row['frozen_subset_pass']}` |"
        )
    lines.extend(
        [
            "",
            "## Axis Grounding",
            "",
            "| Split | Axis | Feature | Abs corr | Hit | Observed | Accepted |",
            "|---|---|---|---:|---:|---:|---|",
        ]
    )
    for row in payload["axis_status"]:
        lines.append(
            "| {split} | `{axis}` | `{feature}` | {corr:.4f} | {hit:.4f} | {obs} | `{accepted}` |".format(
                split=row["split"],
                axis=row["axis"],
                feature=row.get("best_candidate_feature"),
                corr=float(row.get("abs_correlation") or 0.0),
                hit=float(row.get("directional_hit_rate") or 0.0),
                obs=int(row.get("directional_observed") or 0),
                accepted=row["accepted"],
            )
        )
    lines.extend(["", "## Decision", "", str(payload["decision"]), ""])
    return "\n".join(lines)


def main() -> int:
    args = build_argparser().parse_args()
    output_dir = _resolve(args.output_dir)
    axes = [str(axis) for axis in args.frozen_axes]
    train_rows = _row_split_values(_load_rows(args.train_json), axes)
    heldout_rows = _row_split_values(_load_rows(args.heldout_json), axes)
    combined_rows = list(train_rows) + list(heldout_rows)
    train_audit = _read_json(args.train_audit_json)
    heldout_audit = _read_json(args.heldout_audit_json)
    combined_audit = _read_json(args.combined_audit_json)

    split_payloads = [
        ("train", train_audit),
        ("heldout", heldout_audit),
        ("combined", combined_audit),
    ]
    split_status = [
        {
            "split": split,
            "g0_bank_controllability_pass": bool(audit.get("g0_bank_controllability_pass")),
            "frozen_subset_pass": _subset_passes(audit, axes),
        }
        for split, audit in split_payloads
    ]
    axis_status: list[dict[str, Any]] = []
    for split, audit in split_payloads:
        axis_status.extend(_axis_status(split, audit, axes))

    g0_pass = all(row["g0_bank_controllability_pass"] and row["frozen_subset_pass"] for row in split_status) and all(
        row["accepted"] for row in axis_status
    )
    decision = (
        "Scoped option-segment descriptor G0 passes for the frozen descriptor-bank subset. "
        "This can reopen only OPQ interface-gate preparation for option/sequence-conditioned descriptors; "
        "it does not authorize weak gate, b48+, paper claims, or any OPQ-lite training before interface retention checks."
        if g0_pass
        else "Scoped option-segment descriptor G0 does not pass. Keep OPQ closed."
    )
    payload = {
        "schema": "md_qd_swarm_marvel_option_segment_descriptor_g0_confirmation_v0",
        "purpose": "scoped_g0_confirmation_report_only",
        "training_started": False,
        "official_rollouts_started_by_this_script": False,
        "weak_gate_allowed": False,
        "paper_table_eligible": False,
        "frozen_axes": axes,
        "train_json": args.train_json,
        "heldout_json": args.heldout_json,
        "train_audit_json": args.train_audit_json,
        "heldout_audit_json": args.heldout_audit_json,
        "combined_audit_json": args.combined_audit_json,
        "split_status": split_status,
        "axis_status": axis_status,
        "descriptor_distribution_report": {
            "train": _distribution(train_rows, axes),
            "heldout": _distribution(heldout_rows, axes),
            "combined": _distribution(combined_rows, axes),
        },
        "descriptor_feasible_envelope": _distribution(combined_rows, axes),
        "g0_option_segment_descriptor_pass": bool(g0_pass),
        "opq_lite_interface_gate_allowed": bool(g0_pass),
        "opq_lite_training_allowed": False,
        "decision": decision,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "marvel_option_segment_descriptor_g0_confirmation.json", payload)
    _write_json(output_dir / "descriptor_distribution_report.json", payload["descriptor_distribution_report"])
    _write_json(output_dir / "descriptor_feasible_envelope.json", payload["descriptor_feasible_envelope"])
    _write_csv(output_dir / "candidate_descriptor_correlation.csv", axis_status)
    (output_dir / "marvel_option_segment_descriptor_g0_confirmation.md").write_text(
        _markdown(payload), encoding="utf-8"
    )
    print(json.dumps(_jsonable({
        "output_dir": str(output_dir),
        "g0_option_segment_descriptor_pass": g0_pass,
        "opq_lite_interface_gate_allowed": bool(g0_pass),
        "opq_lite_training_allowed": False,
    }), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
