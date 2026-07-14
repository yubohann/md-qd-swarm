"""Audit option-segment interface retention from existing official telemetry.

This report-only audit checks whether the scoped option-segment interface keeps
hard masks valid, preserves official neutral rows, and produces nonzero action
changes for scheduled probes.  It does not run MARVEL or train a policy.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_TELEMETRY = [
    "paper_notes/marvel_opq_20260627_option_segment_telemetry_train_m2_s12/marvel_descriptor_bank_targeted_telemetry.json",
    "paper_notes/marvel_opq_20260627_option_segment_telemetry_train_m1_map2_s12/marvel_descriptor_bank_targeted_telemetry.json",
    "paper_notes/marvel_opq_20260627_option_segment_telemetry_heldout_m2_s12/marvel_descriptor_bank_targeted_telemetry.json",
    "paper_notes/marvel_opq_20260627_option_segment_telemetry_heldout_m1_map5_s12/marvel_descriptor_bank_targeted_telemetry.json",
]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--telemetry-json", nargs="+", default=DEFAULT_TELEMETRY)
    parser.add_argument(
        "--output-dir",
        default="paper_notes/marvel_opq_20260627_option_segment_interface_retention",
    )
    parser.add_argument("--min-scheduled-action-change", type=float, default=0.01)
    return parser


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def _read(path: str | Path) -> Mapping[str, Any]:
    with _resolve(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def _episodes(paths: Sequence[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        payload = _read(path)
        for row in payload.get("episodes", []):
            if isinstance(row, dict):
                item = dict(row)
                item["_source_path"] = str(_resolve(path))
                rows.append(item)
    return rows


def _mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def _summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_variant: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        by_variant.setdefault(str(row.get("variant")), []).append(row)
    out: dict[str, Any] = {}
    for variant, items in sorted(by_variant.items()):
        mask = [_safe_float((item.get("wrapper_stats") or {}).get("mask_violation_rate")) for item in items]
        change = [
            _safe_float((item.get("wrapper_stats") or {}).get("action_change_rate_vs_official"))
            for item in items
        ]
        explored = [_safe_float((item.get("compact_metrics") or {}).get("explored_rate")) for item in items]
        out[variant] = {
            "episode_count": len(items),
            "mean_mask_violation_rate": _mean(mask),
            "max_mask_violation_rate": max(mask) if mask else 0.0,
            "mean_action_change_rate_vs_official": _mean(change),
            "mean_explored_rate": _mean(explored),
        }
    return out


def _markdown(payload: Mapping[str, Any]) -> str:
    lines = [
        "# MARVEL Option-Segment Interface Retention Audit",
        "",
        f"Retention pass: `{payload['interface_retention_pass']}`",
        "",
        "```text",
        "training_started = false",
        "official_rollouts_started_by_this_script = false",
        "opq_lite_training_allowed = false",
        "weak_gate_allowed = false",
        "```",
        "",
        "| Variant | Episodes | Mask max | Action change | Explored |",
        "|---|---:|---:|---:|---:|",
    ]
    for variant, row in payload["variant_summary"].items():
        lines.append(
            "| `{}` | {} | {:.4f} | {:.4f} | {:.4f} |".format(
                variant,
                row["episode_count"],
                row["max_mask_violation_rate"],
                row["mean_action_change_rate_vs_official"],
                row["mean_explored_rate"],
            )
        )
    lines.extend(["", "Decision:", "", payload["decision"], ""])
    return "\n".join(lines)


def main() -> int:
    args = build_argparser().parse_args()
    rows = _episodes(args.telemetry_json)
    summary = _summarize(rows)
    official = summary.get("official", {})
    scheduled = {key: value for key, value in summary.items() if key != "official"}
    mask_ok = all(float(row.get("max_mask_violation_rate", 1.0)) == 0.0 for row in summary.values())
    official_neutral_ok = (
        int(official.get("episode_count", 0)) > 0
        and float(official.get("max_mask_violation_rate", 1.0)) == 0.0
        and float(official.get("mean_action_change_rate_vs_official", 0.0)) == 0.0
    )
    scheduled_change = _mean(
        [float(row.get("mean_action_change_rate_vs_official", 0.0)) for row in scheduled.values()]
    )
    scheduled_effect_ok = scheduled_change >= float(args.min_scheduled_action_change)
    retention_pass = bool(mask_ok and official_neutral_ok and scheduled_effect_ok)
    payload = {
        "schema": "md_qd_swarm_marvel_option_segment_interface_retention_v0",
        "purpose": "interface_retention_audit_over_existing_official_telemetry",
        "training_started": False,
        "official_rollouts_started_by_this_script": False,
        "weak_gate_allowed": False,
        "paper_table_eligible": False,
        "telemetry_json": [str(_resolve(path)) for path in args.telemetry_json],
        "episode_count": len(rows),
        "variant_summary": summary,
        "mask_ok": mask_ok,
        "official_neutral_ok": official_neutral_ok,
        "scheduled_mean_action_change_rate": scheduled_change,
        "scheduled_effect_ok": scheduled_effect_ok,
        "interface_retention_pass": retention_pass,
        "decision": (
            "Interface retention passes over existing tiny official option-segment telemetry. "
            "Next allowed step is a minimal option-segment interface smoke; training remains forbidden."
            if retention_pass
            else "Interface retention failed. Do not proceed."
        ),
    }
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "marvel_option_segment_interface_retention.json", payload)
    (output_dir / "marvel_option_segment_interface_retention.md").write_text(
        _markdown(payload), encoding="utf-8"
    )
    print(json.dumps({"output_dir": str(output_dir), "retention_pass": retention_pass}, indent=2))
    return 0 if retention_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
