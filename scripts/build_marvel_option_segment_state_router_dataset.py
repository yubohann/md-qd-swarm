"""Build oracle rows for a state-conditioned option-segment router.

The input is all-schedule official telemetry.  For each map/repeat state, this
script chooses the schedule that best moves each target descriptor axis.  It is
an offline dataset builder only; it does not train and does not run MARVEL.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.marvel_option_segment_dataset import axis_values
from method.marvel_option_segment_interface import FROZEN_DESCRIPTOR_AXES


DEFAULT_INPUTS = [
    "paper_notes/marvel_opq_20260627_option_segment_telemetry_train_m2_s12/marvel_descriptor_bank_targeted_telemetry.json",
    "paper_notes/marvel_opq_20260627_option_segment_telemetry_train_m1_map2_s12/marvel_descriptor_bank_targeted_telemetry.json",
    "paper_notes/marvel_opq_20260627_option_segment_telemetry_heldout_m2_s12/marvel_descriptor_bank_targeted_telemetry.json",
    "paper_notes/marvel_opq_20260627_option_segment_telemetry_heldout_m1_map5_s12/marvel_descriptor_bank_targeted_telemetry.json",
    "paper_notes/marvel_opq_20260627_option_segment_schedule_diagnostic_maps6_8_s12/marvel_descriptor_bank_targeted_telemetry.json",
]


TARGETS = {
    "neutral": {"axis": None, "sign": 0},
    "higher_comm": {"axis": "communication_density", "sign": 1},
    "lower_final_overlap": {"axis": "final_overlap_ratio", "sign": -1},
    "lower_revisit": {"axis": "revisit_overlap_ratio", "sign": -1},
}


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-jsons", nargs="+", default=DEFAULT_INPUTS)
    parser.add_argument(
        "--output-dir",
        default="paper_notes/marvel_opq_20260627_option_segment_state_router_dataset_v0",
    )
    parser.add_argument("--min-abs-oracle-delta", type=float, default=1.0e-9)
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


def _episode_key(source_index: int, row: Mapping[str, Any]) -> tuple[int, int, int]:
    return source_index, int(row.get("map_index", 0)), int(row.get("repeat", 0))


def _target_delta(probe_name: str, magnitude: float = 0.05) -> dict[str, float]:
    out = {axis: 0.0 for axis in FROZEN_DESCRIPTOR_AXES}
    spec = TARGETS[probe_name]
    if spec["axis"] is not None:
        out[str(spec["axis"])] = float(spec["sign"]) * float(magnitude)
    return out


def _compact(row: Mapping[str, Any]) -> Mapping[str, Any]:
    compact = row.get("compact_metrics")
    return compact if isinstance(compact, Mapping) else {}


def _schedule_rows(source_index: int, payload: Mapping[str, Any]) -> dict[tuple[int, int, int], list[Mapping[str, Any]]]:
    groups: dict[tuple[int, int, int], list[Mapping[str, Any]]] = defaultdict(list)
    episodes = payload.get("episodes")
    if not isinstance(episodes, Sequence):
        return groups
    for row in episodes:
        if isinstance(row, Mapping):
            groups[_episode_key(source_index, row)].append(row)
    return groups


def _choose_schedule(
    official: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
    *,
    axis: str,
    sign: int,
) -> tuple[Mapping[str, Any] | None, float]:
    official_value = axis_values(official)[axis]
    best_row: Mapping[str, Any] | None = None
    best_score = -float("inf")
    best_delta = 0.0
    for row in candidates:
        schedule = str(row.get("variant", ""))
        if schedule == "official":
            continue
        stats = row.get("wrapper_stats")
        if isinstance(stats, Mapping) and _safe_float(stats.get("mask_violation_rate")) > 0.0:
            continue
        delta = axis_values(row)[axis] - official_value
        score = float(sign) * delta
        if score > best_score:
            best_score = score
            best_delta = delta
            best_row = row
    return best_row, best_delta


def _write_markdown(path: Path, report: Mapping[str, Any]) -> None:
    lines = [
        "# MARVEL Option-Segment State Router Dataset",
        "",
        "```text",
        "training_started = false",
        "official_rollouts_started = false",
        "weak_gate_started = false",
        "b48_b80_b120_b160_allowed = false",
        "paper_table_eligible = false",
        "```",
        "",
        f"Dataset pass: `{report.get('state_router_dataset_pass')}`",
        f"Rows: `{report.get('row_count')}`",
        "",
        "## Target Summary",
        "",
        "| Probe | Rows | Accepted | Mean oracle score | Schedules |",
        "|---|---:|---:|---:|---|",
    ]
    for row in report.get("target_summary", []):
        lines.append(
            "| `{}` | {} | {} | {:.4f} | `{}` |".format(
                row.get("probe_name"),
                row.get("rows"),
                row.get("accepted_rows"),
                float(row.get("mean_oracle_score", 0.0)),
                ", ".join(row.get("schedule_counts", {}).keys()),
            )
        )
    lines.extend(["", "Decision:", "", str(report.get("decision")), ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    rows: list[dict[str, Any]] = []
    source_reports = []
    for source_index, input_json in enumerate(args.input_jsons):
        path = _resolve(input_json)
        payload = _read(path)
        groups = _schedule_rows(source_index, payload)
        source_reports.append({"path": str(path), "groups": len(groups)})
        for key, group_rows in groups.items():
            official = next((row for row in group_rows if str(row.get("variant")) == "official"), None)
            if not isinstance(official, Mapping):
                continue
            neutral_axes = axis_values(official)
            compact = _compact(official)
            map_index = int(official.get("map_index", key[1]))
            repeat = int(official.get("repeat", key[2]))
            rows.append(
                {
                    "source_index": source_index,
                    "source": str(path),
                    "map_index": map_index,
                    "repeat": repeat,
                    "probe_name": "neutral",
                    "target_axis": None,
                    "target_sign": 0,
                    "target_delta": _target_delta("neutral"),
                    "neutral_axes": neutral_axes,
                    "neutral_explored_rate": _safe_float(compact.get("explored_rate")),
                    "schedule_name": "official",
                    "oracle_delta": 0.0,
                    "oracle_score": 0.0,
                    "accepted": True,
                }
            )
            for probe_name, spec in TARGETS.items():
                if probe_name == "neutral":
                    continue
                axis = str(spec["axis"])
                sign = int(spec["sign"])
                best_row, best_delta = _choose_schedule(official, group_rows, axis=axis, sign=sign)
                if best_row is None:
                    continue
                oracle_score = float(sign) * float(best_delta)
                rows.append(
                    {
                        "source_index": source_index,
                        "source": str(path),
                        "map_index": map_index,
                        "repeat": repeat,
                        "probe_name": probe_name,
                        "target_axis": axis,
                        "target_sign": sign,
                        "target_delta": _target_delta(probe_name),
                        "neutral_axes": neutral_axes,
                        "neutral_explored_rate": _safe_float(compact.get("explored_rate")),
                        "schedule_name": str(best_row.get("variant")),
                        "oracle_delta": best_delta,
                        "oracle_score": oracle_score,
                        "accepted": oracle_score > float(args.min_abs_oracle_delta),
                    }
                )
    by_probe: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_probe[str(row["probe_name"])].append(row)
    target_summary = []
    for probe_name in sorted(by_probe):
        local = by_probe[probe_name]
        accepted = [row for row in local if bool(row.get("accepted"))]
        schedule_counts = Counter(str(row.get("schedule_name")) for row in accepted)
        target_summary.append(
            {
                "probe_name": probe_name,
                "rows": len(local),
                "accepted_rows": len(accepted),
                "mean_oracle_score": sum(float(row.get("oracle_score", 0.0)) for row in accepted) / max(1, len(accepted)),
                "schedule_counts": dict(schedule_counts),
            }
        )
    required = {"neutral", "higher_comm", "lower_final_overlap", "lower_revisit"}
    present = {row["probe_name"] for row in rows if bool(row.get("accepted"))}
    pass_status = required.issubset(present)
    report = {
        "schema": "md_qd_swarm_marvel_option_segment_state_router_dataset_v0",
        "purpose": "offline_oracle_dataset_for_state_conditioned_option_segment_router",
        "training_started": False,
        "official_rollouts_started": False,
        "weak_gate_started": False,
        "b48_b80_b120_b160_allowed": False,
        "paper_table_eligible": False,
        "config": vars(args),
        "sources": source_reports,
        "rows": rows,
        "row_count": len(rows),
        "target_summary": target_summary,
        "state_router_dataset_pass": pass_status,
        "decision": (
            "State-conditioned router dataset is ready for a minimal offline warmstart."
            if pass_status else
            "State-conditioned router dataset is incomplete; do not train."
        ),
    }
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "marvel_option_segment_state_router_dataset.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_dir / "marvel_option_segment_state_router_dataset.md", report)
    print(json.dumps({"output_dir": str(output_dir), "pass": pass_status, "rows": len(rows)}, indent=2))
    return 0 if pass_status else 1


if __name__ == "__main__":
    raise SystemExit(main())
