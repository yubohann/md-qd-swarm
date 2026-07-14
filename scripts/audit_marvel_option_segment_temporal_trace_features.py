"""Audit first-H temporal candidate-state trace features in MARVEL telemetry."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


DEFAULT_INPUT = (
    "paper_notes/marvel_opq_20260627_option_segment_temporal_trace_probe_m3_maps0_6_7_s4/"
    "marvel_descriptor_bank_targeted_telemetry.json"
)

TEMPORAL_STEP_RE = re.compile(r"^temporal_step_(\d+)_")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-json", default=DEFAULT_INPUT)
    parser.add_argument(
        "--output-dir",
        default="paper_notes/marvel_opq_20260627_option_segment_temporal_trace_feature_audit_v0",
    )
    parser.add_argument("--min-state-groups", type=int, default=3)
    parser.add_argument("--min-schedule-rows", type=int, default=8)
    parser.add_argument("--min-temporal-steps", type=int, default=2)
    parser.add_argument("--min-nondegenerate-keys", type=int, default=10)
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


def _temporal_stats(row: Mapping[str, Any]) -> dict[str, float]:
    stats = row.get("wrapper_stats")
    if not isinstance(stats, Mapping):
        return {}
    return {
        str(key): _safe_float(value)
        for key, value in stats.items()
        if str(key).startswith("temporal_step_")
    }


def _state_key(row: Mapping[str, Any]) -> tuple[int, int]:
    return int(row.get("map_index", 0)), int(row.get("repeat", 0))


def _step_ids(keys: Sequence[str]) -> list[int]:
    out = set()
    for key in keys:
        match = TEMPORAL_STEP_RE.match(str(key))
        if match:
            out.add(int(match.group(1)))
    return sorted(out)


def _write_markdown(path: Path, report: Mapping[str, Any]) -> None:
    lines = [
        "# MARVEL Option-Segment Temporal Trace Feature Audit",
        "",
        "```text",
        "training_started = false",
        "official_policy_trained = false",
        "weak_gate_started = false",
        "b48_b80_b120_b160_allowed = false",
        "paper_table_eligible = false",
        "```",
        "",
        f"Temporal trace audit pass: `{report.get('temporal_trace_feature_audit_pass')}`",
        f"State groups: `{report.get('state_group_count')}`",
        f"Schedule rows: `{report.get('schedule_row_count')}`",
        f"Temporal steps: `{report.get('temporal_steps')}`",
        f"Temporal key count: `{report.get('temporal_key_count')}`",
        f"Nondegenerate key count: `{report.get('nondegenerate_key_count')}`",
        "",
        "## Nondegenerate Keys",
        "",
        "| Key | Min | Max | Range |",
        "|---|---:|---:|---:|",
    ]
    for row in report.get("nondegenerate_keys", [])[:50]:
        lines.append(
            "| `{}` | {:.6f} | {:.6f} | {:.6f} |".format(
                row.get("key"),
                float(row.get("min", 0.0)),
                float(row.get("max", 0.0)),
                float(row.get("range", 0.0)),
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
    state_groups = set()
    temporal_rows: list[dict[str, Any]] = []
    rows_missing_temporal = 0
    for row in episodes:
        if not isinstance(row, Mapping) or str(row.get("variant", "")) == "official":
            continue
        stats = _temporal_stats(row)
        if not stats:
            rows_missing_temporal += 1
            continue
        state_groups.add(_state_key(row))
        temporal_rows.append(
            {
                "map_index": int(row.get("map_index", 0)),
                "repeat": int(row.get("repeat", 0)),
                "schedule_name": str(row.get("variant", "")),
                "temporal_stats": stats,
            }
        )
    by_key: dict[str, list[float]] = defaultdict(list)
    for row in temporal_rows:
        for key, value in row["temporal_stats"].items():
            by_key[key].append(float(value))
    key_summaries = []
    for key, values in sorted(by_key.items()):
        lower = min(values)
        upper = max(values)
        key_summaries.append(
            {
                "key": key,
                "min": lower,
                "max": upper,
                "range": upper - lower,
                "nondegenerate": (upper - lower) > float(args.epsilon),
            }
        )
    nondegenerate = [row for row in key_summaries if bool(row["nondegenerate"])]
    steps = _step_ids(list(by_key))
    state_ok = len(state_groups) >= int(args.min_state_groups)
    schedule_ok = len(temporal_rows) >= int(args.min_schedule_rows)
    step_ok = len(steps) >= int(args.min_temporal_steps)
    nondegenerate_ok = len(nondegenerate) >= int(args.min_nondegenerate_keys)
    audit_pass = bool(state_ok and schedule_ok and step_ok and nondegenerate_ok)
    report = {
        "schema": "md_qd_swarm_marvel_option_segment_temporal_trace_feature_audit_v0",
        "purpose": "audit_first_h_candidate_state_trace_feature_availability",
        "training_started": False,
        "official_policy_trained": False,
        "weak_gate_started": False,
        "b48_b80_b120_b160_allowed": False,
        "paper_table_eligible": False,
        "config": vars(args),
        "input_json": str(_resolve(args.input_json)),
        "telemetry_ok": bool(payload.get("ok")),
        "episode_count": len(episodes),
        "state_group_count": len(state_groups),
        "schedule_row_count": len(temporal_rows),
        "rows_missing_temporal_stats": rows_missing_temporal,
        "temporal_steps": steps,
        "temporal_key_count": len(key_summaries),
        "nondegenerate_key_count": len(nondegenerate),
        "state_ok": state_ok,
        "schedule_ok": schedule_ok,
        "step_ok": step_ok,
        "nondegenerate_ok": nondegenerate_ok,
        "nondegenerate_keys": nondegenerate,
        "all_key_summaries": key_summaries,
        "temporal_rows": temporal_rows,
        "temporal_trace_feature_audit_pass": audit_pass,
        "weak_gate_allowed": False,
        "decision": (
            "First-H temporal candidate-state trace features are available and nondegenerate enough for a deeper offline temporal-state analysis."
            if audit_pass
            else "Temporal trace features are insufficient; stop mechanism work or revise instrumentation before training."
        ),
    }
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "marvel_option_segment_temporal_trace_feature_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_dir / "marvel_option_segment_temporal_trace_feature_audit.md", report)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "pass": audit_pass,
                "state_group_count": len(state_groups),
                "schedule_row_count": len(temporal_rows),
                "temporal_steps": steps,
                "nondegenerate_key_count": len(nondegenerate),
            },
            indent=2,
        )
    )
    if bool(args.strict) and not audit_pass:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
