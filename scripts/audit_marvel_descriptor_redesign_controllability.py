"""G0-redesign candidate-feature controllability audit for MARVEL descriptors.

This consumes existing tiny official smoke JSON files.  It does not start
MARVEL workers, collect rollouts, train policies, or enter a weak gate.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _add_project_path() -> None:
    root = project_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke-json",
        nargs="+",
        default=[
            "paper_notes/marvel_opq_20260626_lite_descriptor_causality_smoke_m3_o_directional_features/marvel_opq_lite_no_degrade_smoke.json",
            "paper_notes/marvel_opq_20260626_lite_descriptor_causality_smoke_m3_o_directional_features_h16/marvel_opq_lite_no_degrade_smoke.json",
        ],
    )
    parser.add_argument("--output-dir", default="paper_notes/marvel_opq_20260626_descriptor_redesign_controllability_audit")
    parser.add_argument("--min-std", type=float, default=1.0e-3)
    parser.add_argument("--min-predicted-std", type=float, default=1.0e-4)
    parser.add_argument("--min-positive-correlation", type=float, default=0.05)
    parser.add_argument("--min-directional-hit-rate", type=float, default=0.50)
    parser.add_argument("--strict", action="store_true")
    return parser


def _resolve(path: str | Path) -> Path:
    out = Path(path)
    return out if out.is_absolute() else project_root() / out


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    try:
        return float(value)
    except Exception:
        return str(value)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except Exception:
        return default
    return out if math.isfinite(out) else default


def _median(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    return float(ordered[len(ordered) // 2])


def _load_rows(path: Path, source_index: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for row in payload.get("episodes", []):
        if isinstance(row, dict):
            item = dict(row)
            item["_source_index"] = int(source_index)
            item["_source_path"] = str(path)
            rows.append(item)
    return rows, payload if isinstance(payload, dict) else {}


def _pair_key(row: Mapping[str, Any]) -> tuple[int, int, int]:
    return (int(row.get("_source_index", 0)), int(row.get("map_index", 0)), int(row.get("repeat", 0)))


def _build_envelope(descriptors: Sequence[Sequence[float]], axes: Sequence[str]) -> dict[str, Any]:
    if not descriptors:
        return {
            "axes": list(axes),
            "minimum": [0.0 for _ in axes],
            "maximum": [0.0 for _ in axes],
            "median": [0.0 for _ in axes],
            "count": 0,
        }
    cols = list(zip(*[[float(value) for value in row] for row in descriptors]))
    return {
        "axes": list(axes),
        "minimum": [float(min(col)) for col in cols],
        "maximum": [float(max(col)) for col in cols],
        "median": [_median(list(col)) for col in cols],
        "count": len(descriptors),
    }


def _write_markdown(path: Path, report: Mapping[str, Any]) -> None:
    lines = [
        "# MARVEL Descriptor Redesign Controllability Audit",
        "",
        f"G0 redesign pass: `{report.get('g0_redesign_pass')}`",
        f"candidate controllability checked: `{report.get('candidate_controllability_checked')}`",
        f"record count: `{report.get('record_count')}`",
        f"pair count: `{report.get('pair_count')}`",
        "",
        "| Axis | Nondegenerate | Cand. corr | Hit rate | Accepted | Reason |",
        "|---|---:|---:|---:|---:|---|",
    ]
    nondegenerate_by_name = {
        str(row.get("name")): bool(row.get("non_degenerate"))
        for row in (report.get("measurability") or {}).get("dimensions", [])
    }
    for row in report.get("dimensions", []):
        name = str(row.get("name"))
        lines.append(
            "| "
            f"`{name}` | "
            f"`{nondegenerate_by_name.get(name, False)}` | "
            f"{float(row.get('candidate_correlation', 0.0)):.4f} | "
            f"{float(row.get('directional_hit_rate', 0.0)):.4f} | "
            f"`{row.get('accepted')}` | "
            f"{row.get('reason')} |"
        )
    lines.extend(
        [
            "",
            f"Accepted redesigned axes: `{', '.join(report.get('accepted_descriptor_dimensions') or [])}`",
            f"Diagnostic/rejected axes: `{', '.join(report.get('diagnostic_descriptor_dimensions') or [])}`",
            "",
            "## Decision",
            "",
            str(report.get("decision")),
            "",
            "Boundary: this is a G0-redesign smoke audit over existing official-smoke telemetry. It is not b48/b80/b120/b160, not a weak gate, and not paper evidence.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_candidate_csv(path: Path, report: Mapping[str, Any]) -> None:
    lines = [
        "dimension,candidate_correlation,directional_hit_rate,directional_observed,accepted,reason",
    ]
    for row in report.get("dimensions", []):
        lines.append(
            ",".join(
                [
                    str(row.get("name")),
                    str(row.get("candidate_correlation")),
                    str(row.get("directional_hit_rate")),
                    str(row.get("directional_observed")),
                    str(row.get("accepted")),
                    str(row.get("reason", "")).replace(",", ";"),
                ]
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    _add_project_path()
    from method.marvel_descriptor_redesign import (
        REDESIGNED_DESCRIPTOR_NAMES,
        audit_redesigned_candidate_controllability,
        audit_redesigned_descriptor_records,
        candidate_redesign_delta_from_wrapper_stats,
        redesigned_descriptor_from_episode,
    )

    args = build_argparser().parse_args()
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    for source_index, item in enumerate(args.smoke_json):
        path = _resolve(item)
        loaded, payload = _load_rows(path, source_index)
        rows.extend(loaded)
        sources.append(
            {
                "path": str(path),
                "episode_count": len(loaded),
                "ok": bool(payload.get("ok", False)),
                "max_episode_step": (payload.get("config") or {}).get("max_episode_step"),
            }
        )

    official = {
        _pair_key(row): row
        for row in rows
        if str(row.get("route")) == "official" and str(row.get("desc_name")) == "neutral"
    }
    pairs: list[dict[str, Any]] = []
    for row in rows:
        if str(row.get("route")) == "official":
            continue
        stats = row.get("wrapper_stats")
        if not isinstance(stats, Mapping):
            continue
        if not (
            any(str(key).startswith("selected_feature_") for key in stats)
            or any(str(key).startswith("selected_minus_official_") for key in stats)
        ):
            continue
        base = official.get(_pair_key(row))
        if base is None:
            continue
        predicted_delta = candidate_redesign_delta_from_wrapper_stats(stats)
        realized = redesigned_descriptor_from_episode(row)
        base_realized = redesigned_descriptor_from_episode(base)
        realized_delta = tuple(float(value - ref) for value, ref in zip(realized, base_realized))
        pairs.append(
            {
                "source_index": row.get("_source_index"),
                "map_index": row.get("map_index"),
                "repeat": row.get("repeat"),
                "route": row.get("route"),
                "desc_name": row.get("desc_name"),
                "predicted_delta": list(predicted_delta),
                "realized_delta": list(realized_delta),
                "action_change_rate_vs_official": _safe_float(stats.get("action_change_rate_vs_official")),
                "mask_violation_rate": _safe_float(stats.get("mask_violation_rate")),
            }
        )

    measurability = audit_redesigned_descriptor_records(rows, min_std=float(args.min_std))
    controllability = audit_redesigned_candidate_controllability(
        pairs,
        min_std=float(args.min_std),
        min_predicted_std=float(args.min_predicted_std),
        min_positive_correlation=float(args.min_positive_correlation),
        min_directional_hit_rate=float(args.min_directional_hit_rate),
    )
    route_summaries = {
        route: audit_redesigned_candidate_controllability(
            [pair for pair in pairs if str(pair.get("route")) == route],
            min_std=float(args.min_std),
            min_predicted_std=float(args.min_predicted_std),
            min_positive_correlation=float(args.min_positive_correlation),
            min_directional_hit_rate=float(args.min_directional_hit_rate),
        )
        for route in ("O", "P", "Q")
    }

    all_descriptors = [redesigned_descriptor_from_episode(row) for row in rows]
    official_descriptors = [redesigned_descriptor_from_episode(row) for row in official.values()]
    envelope = _build_envelope(all_descriptors, REDESIGNED_DESCRIPTOR_NAMES)
    neutral_envelope = _build_envelope(official_descriptors, REDESIGNED_DESCRIPTOR_NAMES)
    nondegenerate_by_name = {
        str(row.get("name")): bool(row.get("non_degenerate"))
        for row in measurability.get("dimensions", [])
    }
    accepted = [
        str(row.get("name"))
        for row in controllability.get("dimensions", [])
        if bool(row.get("accepted")) and nondegenerate_by_name.get(str(row.get("name")), False)
    ]
    diagnostic = [name for name in REDESIGNED_DESCRIPTOR_NAMES if name not in accepted]
    g0_redesign_pass = bool(len(accepted) >= 3 and int(measurability.get("nondegenerate_count", 0)) >= 3 and envelope.get("count", 0) > 0)

    report: dict[str, Any] = {
        **controllability,
        "record_count": len(rows),
        "sources": sources,
        "measurability": measurability,
        "feasible_envelope": envelope,
        "neutral_desc": neutral_envelope.get("median", [0.0 for _ in REDESIGNED_DESCRIPTOR_NAMES]),
        "accepted_descriptor_dimensions": accepted,
        "diagnostic_descriptor_dimensions": diagnostic,
        "route_summaries": route_summaries,
        "training_started": False,
        "official_rollouts_started_by_this_script": False,
        "source_official_smoke_rollouts": True,
        "weak_gate_started": False,
        "strong_gate_started": False,
        "paper_table_eligible": False,
        "b80_b120_b160_allowed": False,
        "g0_redesign_pass": g0_redesign_pass,
        "decision": (
            "G0-redesign smoke passed for at least three replacement axes. Next legal step is to freeze these accepted axes in OPQ-lite configs and rerun only the lite interface/no-degrade/causality diagnostics, not b48."
            if g0_redesign_pass
            else "G0-redesign smoke did not establish three candidate-controllable replacement axes. Do not return to OPQ-lite training; write/extend descriptor redesign failure audit first."
        ),
        "next_action": (
            "freeze accepted redesigned axes; update OPQ-lite descriptor schema; rerun lite diagnostics only"
            if g0_redesign_pass
            else "extend MARVEL_DESCRIPTOR_REDESIGN_AUDIT with failed axes and inspect candidate grounding features"
        ),
        "pairs": pairs,
    }

    json_report = _jsonable(report)
    (output_dir / "marvel_descriptor_redesign_controllability_audit.json").write_text(
        json.dumps(json_report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "descriptor_distribution_report.json").write_text(
        json.dumps(json_report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "descriptor_redesign_measurability_report.json").write_text(
        json.dumps(_jsonable(measurability), indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (output_dir / "descriptor_feasible_envelope.json").write_text(
        json.dumps(_jsonable(envelope), indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_candidate_csv(output_dir / "candidate_descriptor_correlation.csv", json_report)
    _write_markdown(output_dir / "marvel_descriptor_redesign_controllability_audit.md", json_report)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "g0_redesign_pass": g0_redesign_pass,
                "accepted_descriptor_dimensions": accepted,
                "pair_count": len(pairs),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if g0_redesign_pass or not args.strict else 1


if __name__ == "__main__":
    raise SystemExit(main())
