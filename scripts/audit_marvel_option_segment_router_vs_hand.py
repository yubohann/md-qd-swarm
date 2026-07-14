"""Compare learned-router official smoke against hand-schedule smoke."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[1]


DEFAULT_HAND = (
    "paper_notes/marvel_opq_20260627_option_segment_interface_smoke_m3_maps0_5/"
    "marvel_option_segment_interface_smoke.json"
)
DEFAULT_ROUTER = (
    "paper_notes/marvel_opq_20260627_option_segment_router_official_smoke_m3_maps0_5/"
    "marvel_option_segment_interface_smoke.json"
)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hand-json", default=DEFAULT_HAND)
    parser.add_argument("--router-json", default=DEFAULT_ROUTER)
    parser.add_argument(
        "--output-dir",
        default="paper_notes/marvel_opq_20260627_option_segment_router_vs_hand_audit",
    )
    parser.add_argument("--tolerance", type=float, default=1.0e-12)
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


def _compare_probe_summary(hand: Mapping[str, Any], router: Mapping[str, Any], tolerance: float) -> list[dict[str, Any]]:
    rows = []
    hand_summary = hand.get("probe_summary") if isinstance(hand.get("probe_summary"), Mapping) else {}
    router_summary = router.get("probe_summary") if isinstance(router.get("probe_summary"), Mapping) else {}
    for probe in sorted(set(hand_summary) | set(router_summary)):
        hand_row = hand_summary.get(probe, {}) if isinstance(hand_summary.get(probe), Mapping) else {}
        router_row = router_summary.get(probe, {}) if isinstance(router_summary.get(probe), Mapping) else {}
        diffs = {}
        ok = True
        for key in ("episode_count", "max_mask_violation_rate", "mean_action_change_rate_vs_official", "mean_explored_rate"):
            delta = abs(_safe_float(hand_row.get(key)) - _safe_float(router_row.get(key)))
            diffs[key] = delta
            ok = ok and delta <= float(tolerance)
        rows.append({"probe_name": probe, "ok": ok, "diffs": diffs})
    return rows


def _landing_key(row: Mapping[str, Any]) -> tuple[str, str]:
    return str(row.get("probe_name")), str(row.get("axis"))


def _compare_landing_summary(hand: Mapping[str, Any], router: Mapping[str, Any], tolerance: float) -> list[dict[str, Any]]:
    hand_rows = {
        _landing_key(row): row
        for row in hand.get("landing_summary", [])
        if isinstance(row, Mapping)
    }
    router_rows = {
        _landing_key(row): row
        for row in router.get("landing_summary", [])
        if isinstance(row, Mapping)
    }
    out = []
    for key in sorted(set(hand_rows) | set(router_rows)):
        hand_row = hand_rows.get(key, {})
        router_row = router_rows.get(key, {})
        ok = True
        diffs = {}
        for metric in ("direction_hits", "direction_observed", "mean_realized_delta"):
            delta = abs(_safe_float(hand_row.get(metric)) - _safe_float(router_row.get(metric)))
            diffs[metric] = delta
            ok = ok and delta <= float(tolerance)
        out.append({"probe_name": key[0], "axis": key[1], "ok": ok, "diffs": diffs})
    return out


def _write_markdown(path: Path, report: Mapping[str, Any]) -> None:
    lines = [
        "# MARVEL Option-Segment Router vs Hand Audit",
        "",
        "```text",
        "training_started = false",
        "official_rollouts_started = false",
        "weak_gate_started = false",
        "b48_b80_b120_b160_allowed = false",
        "paper_table_eligible = false",
        "```",
        "",
        f"Audit pass: `{report.get('router_vs_hand_audit_pass')}`",
        f"Router prediction all match hand: `{report.get('router_prediction_all_match_hand')}`",
        "",
        "## Probe Diffs",
        "",
        "| Probe | OK | Max diff |",
        "|---|---|---:|",
    ]
    for row in report.get("probe_comparison", []):
        max_diff = max((float(value) for value in row.get("diffs", {}).values()), default=0.0)
        lines.append(f"| `{row.get('probe_name')}` | `{row.get('ok')}` | {max_diff:.3e} |")
    lines.extend(["", "## Landing Diffs", "", "| Probe | Axis | OK | Max diff |", "|---|---|---|---:|"])
    for row in report.get("landing_comparison", []):
        max_diff = max((float(value) for value in row.get("diffs", {}).values()), default=0.0)
        lines.append(f"| `{row.get('probe_name')}` | `{row.get('axis')}` | `{row.get('ok')}` | {max_diff:.3e} |")
    lines.extend(["", "Decision:", "", str(report.get("decision")), ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    hand = _read(args.hand_json)
    router = _read(args.router_json)
    probe_comparison = _compare_probe_summary(hand, router, float(args.tolerance))
    landing_comparison = _compare_landing_summary(hand, router, float(args.tolerance))
    router_prediction_all_match = bool(router.get("router_prediction_all_match_hand"))
    pass_status = bool(
        hand.get("interface_smoke_pass")
        and router.get("interface_smoke_pass")
        and router.get("router_used")
        and router_prediction_all_match
        and all(row["ok"] for row in probe_comparison)
        and all(row["ok"] for row in landing_comparison)
    )
    report = {
        "schema": "md_qd_swarm_marvel_option_segment_router_vs_hand_audit_v0",
        "purpose": "corrected_router_vs_hand_interface_landing_audit_no_new_rollouts",
        "training_started": False,
        "official_rollouts_started": False,
        "weak_gate_started": False,
        "b48_b80_b120_b160_allowed": False,
        "paper_table_eligible": False,
        "config": vars(args),
        "hand_json": str(_resolve(args.hand_json)),
        "router_json": str(_resolve(args.router_json)),
        "router_prediction_all_match_hand": router_prediction_all_match,
        "probe_comparison": probe_comparison,
        "landing_comparison": landing_comparison,
        "router_vs_hand_audit_pass": pass_status,
        "weak_gate_allowed": False,
        "decision": (
            "Learned router reproduces hand-schedule official smoke exactly at this tiny gate. Next legal step is a small heldout/repeated router interface smoke, not weak gate."
            if pass_status
            else "Router does not reproduce hand-schedule smoke; do not proceed."
        ),
    }
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "marvel_option_segment_router_vs_hand_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_dir / "marvel_option_segment_router_vs_hand_audit.md", report)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "router_vs_hand_audit_pass": pass_status,
            },
            indent=2,
        )
    )
    if bool(args.strict) and not pass_status:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
