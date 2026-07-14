"""Augment option-segment outcome rows with schedule-specific temporal traces."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


DEFAULT_OUTCOME = (
    "paper_notes/marvel_opq_20260627_option_segment_outcome_dataset_v0/"
    "marvel_option_segment_outcome_dataset.json"
)
DEFAULT_TEMPORAL = (
    "paper_notes/marvel_opq_20260627_option_segment_temporal_trace_probe_m3_maps0_6_7_s4/"
    "marvel_descriptor_bank_targeted_telemetry.json"
)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outcome-dataset-json", default=DEFAULT_OUTCOME)
    parser.add_argument("--temporal-json", default=DEFAULT_TEMPORAL)
    parser.add_argument(
        "--temporal-jsons",
        nargs="+",
        default=None,
        help="Optional list of temporal telemetry JSON files to merge. Overrides --temporal-json.",
    )
    parser.add_argument(
        "--output-dir",
        default="paper_notes/marvel_opq_20260627_option_segment_temporal_outcome_dataset_v0",
    )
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


def _row_key(row: Mapping[str, Any]) -> tuple[int, int, str]:
    schedule = str(row.get("schedule_name", row.get("variant", "")))
    if not schedule:
        schedule = str(row.get("variant", ""))
    return int(row.get("map_index", 0)), int(row.get("repeat", 0)), schedule


def _temporal_trace_features(payload: Mapping[str, Any]) -> dict[tuple[int, int, str], dict[str, float]]:
    episodes = payload.get("episodes")
    if not isinstance(episodes, Sequence):
        return {}
    out: dict[tuple[int, int, str], dict[str, float]] = {}
    for row in episodes:
        if not isinstance(row, Mapping) or str(row.get("variant", "")) == "official":
            continue
        stats = row.get("wrapper_stats")
        if not isinstance(stats, Mapping):
            continue
        features = {
            f"temporal_trace_{key}": _safe_float(value)
            for key, value in stats.items()
            if str(key).startswith("temporal_step_")
        }
        if features:
            out[_row_key(row)] = features
    return out


def _write_markdown(path: Path, report: Mapping[str, Any]) -> None:
    lines = [
        "# MARVEL Option-Segment Temporal Outcome Dataset",
        "",
        "```text",
        "training_started = false",
        "official_policy_trained = false",
        "weak_gate_started = false",
        "b48_b80_b120_b160_allowed = false",
        "paper_table_eligible = false",
        "deployable_selector_claim_allowed = false",
        "```",
        "",
        f"Dataset pass: `{report.get('temporal_outcome_dataset_pass')}`",
        f"Rows: `{report.get('row_count')}`",
        f"Nonofficial rows with temporal trace: `{report.get('nonofficial_rows_with_temporal_trace')}`",
        f"Missing nonofficial rows: `{report.get('missing_nonofficial_row_count')}`",
        "",
        "Decision:",
        "",
        str(report.get("decision")),
        "",
    ]
    if report.get("missing_nonofficial_rows"):
        lines.extend(["Missing rows:", ""])
        for row in report.get("missing_nonofficial_rows", [])[:40]:
            lines.append(
                "- map={map_index}, repeat={repeat}, schedule=`{schedule_name}`".format(**row)
            )
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    outcome_payload = _read(args.outcome_dataset_json)
    base_pass = bool(outcome_payload.get("outcome_dataset_pass")) or bool(
        outcome_payload.get("presegment_outcome_dataset_pass")
    )
    if not base_pass:
        raise SystemExit("Base outcome dataset has not passed.")
    temporal_paths = list(args.temporal_jsons or [args.temporal_json])
    temporal_features: dict[tuple[int, int, str], dict[str, float]] = {}
    for temporal_json in temporal_paths:
        temporal_features.update(_temporal_trace_features(_read(temporal_json)))
    rows = outcome_payload.get("rows")
    if not isinstance(rows, Sequence):
        raise ValueError("base outcome dataset has no rows")
    augmented_rows = []
    missing_nonofficial = []
    attached_nonofficial = 0
    nonofficial_count = 0
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        item = dict(row)
        features = dict(item.get("features") or {})
        schedule = str(item.get("schedule_name", ""))
        is_official = schedule == "official"
        extra = temporal_features.get(_row_key(item))
        if is_official:
            features["temporal_trace_available"] = 0.0
        else:
            nonofficial_count += 1
            if extra:
                features.update(extra)
                features["temporal_trace_available"] = 1.0
                attached_nonofficial += 1
            else:
                features["temporal_trace_available"] = 0.0
                missing_nonofficial.append(
                    {
                        "map_index": int(item.get("map_index", 0)),
                        "repeat": int(item.get("repeat", 0)),
                        "schedule_name": schedule,
                    }
                )
        item["features"] = features
        item["temporal_trace_attached"] = bool(extra)
        augmented_rows.append(item)
    pass_status = bool(augmented_rows) and attached_nonofficial == nonofficial_count
    report = {
        "schema": "md_qd_swarm_marvel_option_segment_temporal_outcome_dataset_v0",
        "purpose": "augment_outcome_dataset_with_first_h_schedule_specific_temporal_trace_features",
        "training_started": False,
        "official_policy_trained": False,
        "weak_gate_started": False,
        "b48_b80_b120_b160_allowed": False,
        "paper_table_eligible": False,
        "deployable_selector_claim_allowed": False,
        "config": vars(args),
        "base_outcome_dataset": str(_resolve(args.outcome_dataset_json)),
        "temporal_jsons": [str(_resolve(path)) for path in temporal_paths],
        "rows": augmented_rows,
        "row_count": len(augmented_rows),
        "nonofficial_row_count": nonofficial_count,
        "nonofficial_rows_with_temporal_trace": attached_nonofficial,
        "missing_nonofficial_row_count": len(missing_nonofficial),
        "missing_nonofficial_rows": missing_nonofficial,
        "temporal_outcome_dataset_pass": pass_status,
        "weak_gate_allowed": False,
        "decision": (
            "Temporal outcome dataset is ready for offline leave-map-out analysis. This is not a deployable selector claim unless the trace can be generated before commitment."
            if pass_status
            else "Temporal outcome dataset is incomplete; collect matching temporal trace telemetry before analysis."
        ),
    }
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "marvel_option_segment_temporal_outcome_dataset.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_dir / "marvel_option_segment_temporal_outcome_dataset.md", report)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "pass": pass_status,
                "rows": len(augmented_rows),
                "missing_nonofficial_row_count": len(missing_nonofficial),
            },
            indent=2,
        )
    )
    return 0 if pass_status else 1


if __name__ == "__main__":
    raise SystemExit(main())
