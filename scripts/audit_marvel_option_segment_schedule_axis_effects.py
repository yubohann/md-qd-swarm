"""Audit descriptor-axis effects of fixed option-segment schedules."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.marvel_option_segment_dataset import axis_values
from method.marvel_option_segment_interface import FROZEN_DESCRIPTOR_AXES


DEFAULT_INPUT = (
    "paper_notes/marvel_opq_20260627_option_segment_schedule_diagnostic_maps6_8_s12/"
    "marvel_descriptor_bank_targeted_telemetry.json"
)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-json", default=DEFAULT_INPUT)
    parser.add_argument(
        "--output-dir",
        default="paper_notes/marvel_opq_20260627_option_segment_schedule_axis_effects_maps6_8_s12",
    )
    parser.add_argument("--epsilon", type=float, default=1.0e-9)
    parser.add_argument("--strict", action="store_true")
    return parser


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def _read(path: str | Path) -> Mapping[str, Any]:
    with _resolve(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, Mapping):
        raise ValueError(f"{path} is not a JSON object")
    return payload


def _safe_float(value: Any) -> float:
    try:
        number = float(value)
    except Exception:
        return 0.0
    return number if math.isfinite(number) else 0.0


def _mean(values: Sequence[float]) -> float:
    vals = [float(value) for value in values if math.isfinite(float(value))]
    return float(sum(vals) / len(vals)) if vals else 0.0


def _episode_key(row: Mapping[str, Any]) -> tuple[int, int]:
    return int(row.get("map_index", 0)), int(row.get("repeat", 0))


def _write_markdown(path: Path, report: Mapping[str, Any]) -> None:
    lines = [
        "# MARVEL Option-Segment Schedule Axis Effects",
        "",
        "```text",
        "training_started = false",
        "weak_gate_started = false",
        "b48_b80_b120_b160_allowed = false",
        "paper_table_eligible = false",
        "```",
        "",
        f"Audit OK: `{report.get('ok')}`",
        f"Recommended positive communication schedule: `{report.get('recommended_positive_communication_schedule')}`",
        "",
        "## Schedule Effects",
        "",
        "| Schedule | Axis | Rows | Mean delta | Pos hit | Neg hit | Action change | Mask |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report.get("axis_effect_summary", []):
        lines.append(
            "| `{}` | `{}` | {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} |".format(
                row.get("schedule_name"),
                row.get("axis"),
                row.get("rows"),
                float(row.get("mean_delta", 0.0)),
                float(row.get("positive_hit_rate", 0.0)),
                float(row.get("negative_hit_rate", 0.0)),
                float(row.get("mean_action_change_rate_vs_official", 0.0)),
                float(row.get("max_mask_violation_rate", 0.0)),
            )
        )
    lines.extend(["", "Decision:", "", str(report.get("decision")), ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    payload = _read(args.input_json)
    episodes = payload.get("episodes")
    if not isinstance(episodes, Sequence):
        raise ValueError("input JSON has no episodes list")
    official_by_key = {
        _episode_key(row): row
        for row in episodes
        if isinstance(row, Mapping) and str(row.get("variant")) == "official"
    }
    deltas: dict[tuple[str, str], list[float]] = defaultdict(list)
    action_change: dict[str, list[float]] = defaultdict(list)
    mask_rates: dict[str, list[float]] = defaultdict(list)
    for row in episodes:
        if not isinstance(row, Mapping):
            continue
        schedule = str(row.get("variant", ""))
        if schedule == "official":
            continue
        official = official_by_key.get(_episode_key(row))
        if not isinstance(official, Mapping):
            continue
        row_axes = axis_values(row)
        official_axes = axis_values(official)
        for axis in FROZEN_DESCRIPTOR_AXES:
            deltas[(schedule, axis)].append(row_axes[axis] - official_axes[axis])
        stats = row.get("wrapper_stats")
        if not isinstance(stats, Mapping):
            stats = {}
        action_change[schedule].append(_safe_float(stats.get("action_change_rate_vs_official")))
        mask_rates[schedule].append(_safe_float(stats.get("mask_violation_rate")))
    summary = []
    for (schedule, axis), values in sorted(deltas.items()):
        observed = [value for value in values if abs(value) > float(args.epsilon)]
        pos = [value for value in observed if value > 0.0]
        neg = [value for value in observed if value < 0.0]
        summary.append(
            {
                "schedule_name": schedule,
                "axis": axis,
                "rows": len(values),
                "observed": len(observed),
                "mean_delta": _mean(values),
                "positive_hit_rate": len(pos) / max(1, len(observed)),
                "negative_hit_rate": len(neg) / max(1, len(observed)),
                "mean_action_change_rate_vs_official": _mean(action_change.get(schedule, [])),
                "max_mask_violation_rate": max(mask_rates.get(schedule, [0.0])),
            }
        )
    comm_rows = [
        row for row in summary
        if row["axis"] == "communication_density"
        and float(row["max_mask_violation_rate"]) == 0.0
        and float(row["mean_action_change_rate_vs_official"]) > 0.0
    ]
    comm_rows.sort(
        key=lambda row: (
            float(row["positive_hit_rate"]),
            float(row["mean_delta"]),
            float(row["mean_action_change_rate_vs_official"]),
        ),
        reverse=True,
    )
    recommended = str(comm_rows[0]["schedule_name"]) if comm_rows else ""
    ok = bool(recommended)
    report = {
        "schema": "md_qd_swarm_marvel_option_segment_schedule_axis_effects_v0",
        "purpose": "diagnose_schedule_axis_effects_after_heldout_router_comm_failure",
        "training_started": False,
        "weak_gate_started": False,
        "b48_b80_b120_b160_allowed": False,
        "paper_table_eligible": False,
        "config": vars(args),
        "source": str(_resolve(args.input_json)),
        "axis_effect_summary": summary,
        "recommended_positive_communication_schedule": recommended,
        "ok": ok,
        "decision": (
            f"Use `{recommended}` as the candidate positive communication schedule in the next tiny router/interface diagnostic."
            if ok else
            "No positive communication schedule found; do not retrain router."
        ),
    }
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "marvel_option_segment_schedule_axis_effects.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_dir / "marvel_option_segment_schedule_axis_effects.md", report)
    print(json.dumps({"output_dir": str(output_dir), "ok": ok, "recommended": recommended}, indent=2))
    if bool(args.strict) and not ok:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
