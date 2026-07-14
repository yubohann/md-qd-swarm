"""Audit availability of pre-segment candidate-state features in telemetry."""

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


DEFAULT_INPUT = (
    "paper_notes/marvel_opq_20260627_option_segment_presegment_feature_probe_m1_map6_s4/"
    "marvel_descriptor_bank_targeted_telemetry.json"
)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-json", default=DEFAULT_INPUT)
    parser.add_argument(
        "--output-dir",
        default="paper_notes/marvel_opq_20260627_option_segment_presegment_feature_audit_v0",
    )
    parser.add_argument("--min-feature-keys", type=int, default=20)
    parser.add_argument("--min-nondegenerate-keys", type=int, default=5)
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


def _state_key(row: Mapping[str, Any]) -> tuple[int, int]:
    return int(row.get("map_index", 0)), int(row.get("repeat", 0))


def _presegment_stats(row: Mapping[str, Any]) -> dict[str, float]:
    stats = row.get("wrapper_stats")
    if not isinstance(stats, Mapping):
        return {}
    return {
        str(key): _safe_float(value)
        for key, value in stats.items()
        if str(key).startswith("presegment_")
    }


def _write_markdown(path: Path, report: Mapping[str, Any]) -> None:
    lines = [
        "# MARVEL Option-Segment Pre-Segment Feature Audit",
        "",
        "```text",
        "training_started = false",
        "official_policy_trained = false",
        "weak_gate_started = false",
        "b48_b80_b120_b160_allowed = false",
        "paper_table_eligible = false",
        "```",
        "",
        f"Feature audit pass: `{report.get('presegment_feature_audit_pass')}`",
        f"State groups: `{report.get('state_group_count')}`",
        f"Presegment key count: `{report.get('presegment_key_count')}`",
        f"Nondegenerate key count: `{report.get('nondegenerate_key_count')}`",
        "",
        "## Nondegenerate Keys",
        "",
        "| Key | Min | Max | Range |",
        "|---|---:|---:|---:|",
    ]
    for row in report.get("nondegenerate_keys", [])[:40]:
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
    state_rows: dict[tuple[int, int], dict[str, float]] = {}
    missing_rows = 0
    for row in episodes:
        if not isinstance(row, Mapping):
            continue
        if str(row.get("variant", "")) == "official":
            continue
        stats = _presegment_stats(row)
        if not stats:
            missing_rows += 1
            continue
        state_rows.setdefault(_state_key(row), stats)
    by_key: dict[str, list[float]] = defaultdict(list)
    for stats in state_rows.values():
        for key, value in stats.items():
            by_key[key].append(float(value))
    key_summaries = []
    for key, values in sorted(by_key.items()):
        if not values:
            continue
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
    key_count_ok = len(key_summaries) >= int(args.min_feature_keys)
    nondegenerate_ok = len(nondegenerate) >= int(args.min_nondegenerate_keys)
    state_count_ok = len(state_rows) >= 3
    audit_pass = bool(key_count_ok and nondegenerate_ok and state_count_ok)
    report = {
        "schema": "md_qd_swarm_marvel_option_segment_presegment_feature_audit_v0",
        "purpose": "audit_presegment_candidate_state_feature_availability",
        "training_started": False,
        "official_policy_trained": False,
        "weak_gate_started": False,
        "b48_b80_b120_b160_allowed": False,
        "paper_table_eligible": False,
        "config": vars(args),
        "input_json": str(_resolve(args.input_json)),
        "telemetry_ok": bool(payload.get("ok")),
        "episode_count": len(episodes),
        "state_group_count": len(state_rows),
        "rows_missing_presegment_stats": missing_rows,
        "presegment_key_count": len(key_summaries),
        "nondegenerate_key_count": len(nondegenerate),
        "key_count_ok": key_count_ok,
        "nondegenerate_ok": nondegenerate_ok,
        "state_count_ok": state_count_ok,
        "nondegenerate_keys": nondegenerate,
        "all_key_summaries": key_summaries,
        "presegment_feature_audit_pass": audit_pass,
        "weak_gate_allowed": False,
        "decision": (
            "Pre-segment candidate-state features are available and nondegenerate enough for a new offline state-feature outcome dataset."
            if audit_pass
            else "Pre-segment candidate-state features are not yet sufficient; do not train a state-feature outcome critic."
        ),
    }
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "marvel_option_segment_presegment_feature_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_dir / "marvel_option_segment_presegment_feature_audit.md", report)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "pass": audit_pass,
                "state_group_count": len(state_rows),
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
