"""Build an offline schedule-outcome dataset from all-schedule telemetry."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.marvel_option_segment_outcome_critic import (
    OFFICIAL_SCHEDULE_NAME,
    OptionSegmentOutcomeRow,
    outcome_row_from_episode,
)


DEFAULT_INPUTS = [
    "paper_notes/marvel_opq_20260627_option_segment_telemetry_train_m2_s12/marvel_descriptor_bank_targeted_telemetry.json",
    "paper_notes/marvel_opq_20260627_option_segment_telemetry_train_m1_map2_s12/marvel_descriptor_bank_targeted_telemetry.json",
    "paper_notes/marvel_opq_20260627_option_segment_telemetry_heldout_m2_s12/marvel_descriptor_bank_targeted_telemetry.json",
    "paper_notes/marvel_opq_20260627_option_segment_telemetry_heldout_m1_map5_s12/marvel_descriptor_bank_targeted_telemetry.json",
    "paper_notes/marvel_opq_20260627_option_segment_schedule_diagnostic_maps6_8_s12/marvel_descriptor_bank_targeted_telemetry.json",
]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-jsons", nargs="+", default=DEFAULT_INPUTS)
    parser.add_argument(
        "--output-dir",
        default="paper_notes/marvel_opq_20260627_option_segment_outcome_dataset_v0",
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


def _episode_key(row: Mapping[str, Any]) -> tuple[int, int]:
    return int(row.get("map_index", 0)), int(row.get("repeat", 0))


def _episode_groups(payload: Mapping[str, Any]) -> dict[tuple[int, int], list[Mapping[str, Any]]]:
    episodes = payload.get("episodes")
    if not isinstance(episodes, Sequence):
        return {}
    groups: dict[tuple[int, int], list[Mapping[str, Any]]] = {}
    for row in episodes:
        if isinstance(row, Mapping):
            groups.setdefault(_episode_key(row), []).append(row)
    return groups


def _write_markdown(path: Path, report: Mapping[str, Any]) -> None:
    lines = [
        "# MARVEL Option-Segment Outcome Dataset",
        "",
        "```text",
        "training_started = false",
        "official_rollouts_started = false",
        "weak_gate_started = false",
        "b48_b80_b120_b160_allowed = false",
        "paper_table_eligible = false",
        "```",
        "",
        f"Dataset pass: `{report.get('outcome_dataset_pass')}`",
        f"Rows: `{report.get('row_count')}`",
        f"State groups: `{report.get('state_group_count')}`",
        "",
        "## Source Summary",
        "",
        "| Source | Groups | Rows | Missing official |",
        "|---|---:|---:|---:|",
    ]
    for row in report.get("source_summary", []):
        lines.append(
            "| `{}` | {} | {} | {} |".format(
                Path(str(row.get("path"))).name,
                row.get("groups"),
                row.get("rows"),
                row.get("missing_official_groups"),
            )
        )
    lines.extend(["", "Decision:", "", str(report.get("decision")), ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    rows: list[OptionSegmentOutcomeRow] = []
    source_summary = []
    state_keys = set()
    for source_index, input_json in enumerate(args.input_jsons):
        path = _resolve(input_json)
        payload = _read(path)
        groups = _episode_groups(payload)
        missing_official = 0
        source_row_count = 0
        for group_key, group_rows in groups.items():
            official = next(
                (row for row in group_rows if str(row.get("variant")) == OFFICIAL_SCHEDULE_NAME),
                None,
            )
            if not isinstance(official, Mapping):
                missing_official += 1
                continue
            state_keys.add((source_index, group_key[0], group_key[1]))
            for row in group_rows:
                if not isinstance(row, Mapping):
                    continue
                rows.append(
                    outcome_row_from_episode(
                        row,
                        official,
                        source=str(path),
                        source_index=source_index,
                    )
                )
                source_row_count += 1
        source_summary.append(
            {
                "path": str(path),
                "groups": len(groups),
                "rows": source_row_count,
                "missing_official_groups": missing_official,
            }
        )
    dict_rows = [row.to_dict() for row in rows]
    nonofficial_rows = [row for row in dict_rows if row["schedule_name"] != OFFICIAL_SCHEDULE_NAME]
    mask_ok = bool(dict_rows) and max(float(row["mask_violation_rate"]) for row in dict_rows) == 0.0
    dataset_pass = bool(dict_rows) and bool(nonofficial_rows) and mask_ok and len(state_keys) >= 3
    report = {
        "schema": "md_qd_swarm_marvel_option_segment_outcome_dataset_v0",
        "purpose": "offline_schedule_outcome_critic_dataset",
        "training_started": False,
        "official_rollouts_started": False,
        "weak_gate_started": False,
        "b48_b80_b120_b160_allowed": False,
        "paper_table_eligible": False,
        "config": vars(args),
        "source_summary": source_summary,
        "rows": dict_rows,
        "row_count": len(dict_rows),
        "nonofficial_row_count": len(nonofficial_rows),
        "state_group_count": len(state_keys),
        "mask_ok": mask_ok,
        "outcome_dataset_pass": dataset_pass,
        "weak_gate_allowed": False,
        "decision": (
            "Outcome dataset is ready for an offline leave-map-out schedule-outcome critic."
            if dataset_pass
            else "Outcome dataset is incomplete; do not train an outcome critic."
        ),
    }
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "marvel_option_segment_outcome_dataset.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_dir / "marvel_option_segment_outcome_dataset.md", report)
    print(json.dumps({"output_dir": str(output_dir), "pass": dataset_pass, "rows": len(dict_rows)}, indent=2))
    return 0 if dataset_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
