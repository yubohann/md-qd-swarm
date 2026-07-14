"""Augment the option-segment outcome dataset with pre-segment state features."""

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
DEFAULT_PRESEGMENT = (
    "paper_notes/marvel_opq_20260627_option_segment_presegment_feature_probe_m3_maps0_6_7_s4/"
    "marvel_descriptor_bank_targeted_telemetry.json"
)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outcome-dataset-json", default=DEFAULT_OUTCOME)
    parser.add_argument("--presegment-json", default=DEFAULT_PRESEGMENT)
    parser.add_argument(
        "--presegment-jsons",
        nargs="+",
        default=None,
        help="Optional list of presegment telemetry JSON files to merge. Overrides --presegment-json.",
    )
    parser.add_argument(
        "--output-dir",
        default="paper_notes/marvel_opq_20260627_option_segment_presegment_outcome_dataset_v0",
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


def _state_key(row: Mapping[str, Any]) -> tuple[int, int]:
    return int(row.get("map_index", 0)), int(row.get("repeat", 0))


def _presegment_state_features(payload: Mapping[str, Any]) -> dict[tuple[int, int], dict[str, float]]:
    episodes = payload.get("episodes")
    if not isinstance(episodes, Sequence):
        return {}
    out: dict[tuple[int, int], dict[str, float]] = {}
    for row in episodes:
        if not isinstance(row, Mapping) or str(row.get("variant", "")) == "official":
            continue
        stats = row.get("wrapper_stats")
        if not isinstance(stats, Mapping):
            continue
        features = {
            f"prestate_{key}": _safe_float(value)
            for key, value in stats.items()
            if str(key).startswith("presegment_")
        }
        if features:
            out.setdefault(_state_key(row), features)
    return out


def _write_markdown(path: Path, report: Mapping[str, Any]) -> None:
    lines = [
        "# MARVEL Option-Segment Presegment Outcome Dataset",
        "",
        "```text",
        "training_started = false",
        "official_policy_trained = false",
        "weak_gate_started = false",
        "b48_b80_b120_b160_allowed = false",
        "paper_table_eligible = false",
        "```",
        "",
        f"Dataset pass: `{report.get('presegment_outcome_dataset_pass')}`",
        f"Rows: `{report.get('row_count')}`",
        f"Rows with presegment features: `{report.get('rows_with_presegment_features')}`",
        f"Missing states: `{report.get('missing_state_count')}`",
        "",
        "Decision:",
        "",
        str(report.get("decision")),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    outcome_payload = _read(args.outcome_dataset_json)
    if not bool(outcome_payload.get("outcome_dataset_pass")):
        raise SystemExit("Base outcome dataset has not passed.")
    presegment_paths = list(args.presegment_jsons or [args.presegment_json])
    state_features: dict[tuple[int, int], dict[str, float]] = {}
    for presegment_json in presegment_paths:
        presegment_payload = _read(presegment_json)
        state_features.update(_presegment_state_features(presegment_payload))
    rows = outcome_payload.get("rows")
    if not isinstance(rows, Sequence):
        raise ValueError("base outcome dataset has no rows")
    augmented_rows = []
    missing_states = set()
    with_features = 0
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        item = dict(row)
        features = dict(item.get("features") or {})
        state = _state_key(item)
        extra = state_features.get(state)
        if extra:
            features.update(extra)
            with_features += 1
        else:
            missing_states.add(state)
        item["features"] = features
        item["presegment_features_attached"] = bool(extra)
        augmented_rows.append(item)
    pass_status = bool(augmented_rows) and with_features == len(augmented_rows)
    report = {
        "schema": "md_qd_swarm_marvel_option_segment_presegment_outcome_dataset_v0",
        "purpose": "augment_outcome_dataset_with_presegment_candidate_state_features",
        "training_started": False,
        "official_policy_trained": False,
        "weak_gate_started": False,
        "b48_b80_b120_b160_allowed": False,
        "paper_table_eligible": False,
        "config": vars(args),
        "base_outcome_dataset": str(_resolve(args.outcome_dataset_json)),
        "presegment_jsons": [str(_resolve(path)) for path in presegment_paths],
        "rows": augmented_rows,
        "row_count": len(augmented_rows),
        "rows_with_presegment_features": with_features,
        "missing_state_count": len(missing_states),
        "missing_states": [
            {"map_index": key[0], "repeat": key[1]}
            for key in sorted(missing_states)
        ],
        "presegment_outcome_dataset_pass": pass_status,
        "weak_gate_allowed": False,
        "decision": (
            "Presegment outcome dataset is ready for offline leave-map-out critic training."
            if pass_status
            else "Presegment outcome dataset is incomplete; collect matching presegment telemetry before training."
        ),
    }
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "marvel_option_segment_presegment_outcome_dataset.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_dir / "marvel_option_segment_presegment_outcome_dataset.md", report)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "pass": pass_status,
                "rows": len(augmented_rows),
                "missing_state_count": len(missing_states),
            },
            indent=2,
        )
    )
    return 0 if pass_status else 1


if __name__ == "__main__":
    raise SystemExit(main())
