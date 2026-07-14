"""Audit the scoped MARVEL option-segment interface contract.

This is a report-only interface gate preparation step.  It reads the formal G0
confirmation artifact and verifies that the frozen descriptor axes and allowed
actions match the option-segment contract.  It does not train or run MARVEL.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.marvel_option_segment_interface import (
    FROZEN_DESCRIPTOR_AXES,
    OPTION_SEGMENT_SCHEDULES,
    clamp_descriptor_target,
    schedule_for_target_delta,
    validate_g0_confirmation,
)


DEFAULT_G0 = "paper_notes/marvel_opq_20260627_option_segment_descriptor_g0_confirmation/marvel_option_segment_descriptor_g0_confirmation.json"
DEFAULT_ENVELOPE = "paper_notes/marvel_opq_20260627_option_segment_descriptor_g0_confirmation/descriptor_feasible_envelope.json"


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--g0-confirmation-json", default=DEFAULT_G0)
    parser.add_argument("--feasible-envelope-json", default=DEFAULT_ENVELOPE)
    parser.add_argument(
        "--output-dir",
        default="paper_notes/marvel_opq_20260627_option_segment_interface_contract",
    )
    return parser


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def _read(path: str | Path) -> Mapping[str, Any]:
    with _resolve(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def _markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        "# MARVEL Option-Segment Interface Contract",
        "",
        f"Contract valid: `{payload['contract']['valid']}`",
        f"Interface gate allowed: `{payload['contract']['interface_gate_allowed']}`",
        "",
        "```text",
        "training_started = false",
        f"opq_lite_training_allowed = {str(payload['contract']['training_allowed']).lower()}",
        f"weak_gate_allowed = {str(payload['contract']['weak_gate_allowed']).lower()}",
        "paper_table_eligible = false",
        "```",
        "",
        "## Frozen Axes",
        "",
    ]
    for axis in payload["frozen_axes"]:
        lines.append(f"- `{axis}`")
    lines.extend(["", "## Schedules", ""])
    for schedule in payload["schedules"]:
        segments = " -> ".join(f"{item['feature_name']}:{item['sign']:+d}" for item in schedule["segments"])
        lines.append(f"- `{schedule['name']}`: {segments}")
    lines.extend(
        [
            "",
            "## Probe Targets",
            "",
            "| Probe | Target | Clamped | Schedule |",
            "|---|---|---|---|",
        ]
    )
    for row in payload["probe_targets"]:
        lines.append(
            f"| `{row['name']}` | `{row['target']}` | `{row['clamped']}` | `{row['schedule']}` |"
        )
    if payload["contract"]["errors"]:
        lines.extend(["", "## Errors", ""])
        for error in payload["contract"]["errors"]:
            lines.append(f"- `{error}`")
    lines.extend(
        [
            "",
            "Decision:",
            "",
            str(payload["decision"]),
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    args = build_argparser().parse_args()
    g0_payload = _read(args.g0_confirmation_json)
    envelope = _read(args.feasible_envelope_json)
    contract = validate_g0_confirmation(g0_payload)
    neutral = {
        axis: float((envelope.get(axis) or {}).get("neutral_median", 0.0))
        for axis in FROZEN_DESCRIPTOR_AXES
    }
    probes = [
        ("neutral", neutral),
        (
            "higher_comm",
            {**neutral, "communication_density": neutral["communication_density"] + 0.05},
        ),
        (
            "lower_final_overlap",
            {**neutral, "final_overlap_ratio": neutral["final_overlap_ratio"] - 0.05},
        ),
        (
            "lower_revisit",
            {**neutral, "revisit_overlap_ratio": neutral["revisit_overlap_ratio"] - 0.05},
        ),
    ]
    probe_rows = []
    for name, target in probes:
        clamped = clamp_descriptor_target(target, envelope)
        delta = {axis: clamped[axis] - neutral[axis] for axis in FROZEN_DESCRIPTOR_AXES}
        probe_rows.append(
            {
                "name": name,
                "target": target,
                "clamped": clamped,
                "schedule": schedule_for_target_delta(delta),
            }
        )

    payload = {
        "schema": "md_qd_swarm_marvel_option_segment_interface_contract_v0",
        "purpose": "interface_gate_preparation_only",
        "training_started": False,
        "official_rollouts_started_by_this_script": False,
        "weak_gate_allowed": False,
        "paper_table_eligible": False,
        "g0_confirmation_json": str(_resolve(args.g0_confirmation_json)),
        "feasible_envelope_json": str(_resolve(args.feasible_envelope_json)),
        "contract": contract,
        "frozen_axes": list(FROZEN_DESCRIPTOR_AXES),
        "schedules": [
            {
                "name": schedule.name,
                "segments": [
                    {"feature_name": segment.feature_name, "sign": segment.sign}
                    for segment in schedule.segments
                ],
            }
            for schedule in OPTION_SEGMENT_SCHEDULES
        ],
        "probe_targets": probe_rows,
        "decision": (
            "Interface contract is valid. Next allowed step is an official interface-retention smoke; training remains forbidden."
            if contract["valid"]
            else "Interface contract is invalid. Do not proceed."
        ),
    }
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "marvel_option_segment_interface_contract.json", payload)
    (output_dir / "marvel_option_segment_interface_contract.md").write_text(
        _markdown(payload), encoding="utf-8"
    )
    print(json.dumps({"output_dir": str(output_dir), "valid": contract["valid"]}, indent=2))
    return 0 if contract["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
