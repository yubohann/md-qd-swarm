"""Audit descriptor-causal specificity from a tiny OPQ-lite official smoke.

This is an analyzer, not a rollout runner and not a weak gate.  It expects a
smoke report produced by ``run_marvel_opq_lite_no_degrade_smoke.py`` with
``--include-zero-desc`` so neutral/nonneutral/shuffled/zero can be compared on
paired maps and seeds.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence


DEFAULT_DESCRIPTOR_AXES = ("compactness", "dispersion", "communication", "aggressiveness")


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke-json",
        default="paper_notes/marvel_opq_20260626_lite_descriptor_causality_smoke_m3/marvel_opq_lite_no_degrade_smoke.json",
    )
    parser.add_argument("--output-dir", default="paper_notes/marvel_opq_20260626_lite_descriptor_causality_audit_m3")
    parser.add_argument("--min-action-change-rate", type=float, default=0.02)
    parser.add_argument("--min-directional-alignment", type=float, default=0.50)
    parser.add_argument("--min-specificity-margin", type=float, default=0.05)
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


def _safe_mean(values: Sequence[Any]) -> float:
    rows = [_safe_float(value, float("nan")) for value in values]
    rows = [value for value in rows if math.isfinite(value)]
    return float(sum(rows) / len(rows)) if rows else 0.0


def _as_vec(values: Sequence[Any], size: int = 4) -> list[float]:
    out = [_safe_float(value) for value in list(values)[:size]]
    while len(out) < size:
        out.append(0.0)
    return out


def _sub(a: Sequence[float], b: Sequence[float]) -> list[float]:
    return [float(x) - float(y) for x, y in zip(a, b)]


def _norm(values: Sequence[float]) -> float:
    return math.sqrt(sum(float(value) * float(value) for value in values))


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    denom = _norm(a) * _norm(b)
    if denom <= 1.0e-12:
        return 0.0
    return float(sum(float(x) * float(y) for x, y in zip(a, b)) / denom)


def _axis_indices(names: Sequence[str], axes: Sequence[str]) -> list[int]:
    indices = []
    for name in names:
        if str(name) in axes:
            indices.append(list(axes).index(str(name)))
    if indices:
        return indices
    fallback = [index for index, axis in enumerate(axes) if axis in ("compactness", "communication", "aggressiveness")]
    return fallback or list(range(min(3, len(axes))))


def _select(values: Sequence[float], indices: Sequence[int]) -> list[float]:
    return [float(values[index]) for index in indices]


def _pair_key(row: Mapping[str, Any]) -> tuple[int, int]:
    return (int(row.get("map_index", 0)), int(row.get("repeat", 0)))


def _group_episodes(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str], dict[tuple[int, int], Mapping[str, Any]]]:
    grouped: dict[tuple[str, str], dict[tuple[int, int], Mapping[str, Any]]] = {}
    for row in rows:
        route = str(row.get("route", ""))
        desc_name = str(row.get("desc_name", ""))
        grouped.setdefault((route, desc_name), {})[_pair_key(row)] = row
    return grouped


def _mean_vec(rows: Sequence[Sequence[float]], width: int) -> list[float]:
    if not rows:
        return [0.0 for _ in range(width)]
    out = []
    for index in range(width):
        out.append(_safe_mean([row[index] for row in rows if len(row) > index]))
    return out


def _variant_metrics(
    *,
    route: str,
    desc_name: str,
    route_neutral: Mapping[tuple[int, int], Mapping[str, Any]],
    variant_rows: Mapping[tuple[int, int], Mapping[str, Any]],
    official_rows: Mapping[tuple[int, int], Mapping[str, Any]],
    descriptor_axes: Sequence[str],
    accepted_indices: Sequence[int],
) -> dict[str, Any]:
    paired = sorted(set(route_neutral).intersection(variant_rows).intersection(official_rows))
    target_deltas: list[list[float]] = []
    realized_deltas: list[list[float]] = []
    axis_hits = 0
    axis_total = 0
    cosine_values: list[float] = []
    dot_values: list[float] = []
    explored_delta_vs_official: list[float] = []
    explored_delta_vs_neutral: list[float] = []
    action_changes: list[float] = []
    mask_rates: list[float] = []
    landing_values: list[float] = []
    per_pair: list[dict[str, Any]] = []

    for key in paired:
        neutral = route_neutral[key]
        variant = variant_rows[key]
        official = official_rows[key]
        target_delta = _select(
            _sub(
                _as_vec(variant.get("desc_prime", []), size=len(descriptor_axes)),
                _as_vec(neutral.get("desc_prime", []), size=len(descriptor_axes)),
            ),
            accepted_indices,
        )
        realized_delta = _select(
            _sub(
                _as_vec(variant.get("realized_descriptor_episode", []), size=len(descriptor_axes)),
                _as_vec(neutral.get("realized_descriptor_episode", []), size=len(descriptor_axes)),
            ),
            accepted_indices,
        )
        target_deltas.append(target_delta)
        realized_deltas.append(realized_delta)
        cosine = _cosine(target_delta, realized_delta)
        dot = sum(x * y for x, y in zip(target_delta, realized_delta))
        cosine_values.append(cosine)
        dot_values.append(dot)
        for target, realized in zip(target_delta, realized_delta):
            if abs(float(target)) <= 1.0e-9:
                continue
            axis_total += 1
            axis_hits += int(float(target) * float(realized) > 0.0)
        v_explored = _safe_float((variant.get("compact_metrics") or {}).get("explored_rate"))
        n_explored = _safe_float((neutral.get("compact_metrics") or {}).get("explored_rate"))
        o_explored = _safe_float((official.get("compact_metrics") or {}).get("explored_rate"))
        explored_delta_vs_official.append(v_explored - o_explored)
        explored_delta_vs_neutral.append(v_explored - n_explored)
        action_changes.append(_safe_float((variant.get("wrapper_stats") or {}).get("action_change_rate_vs_official")))
        mask_rates.append(_safe_float((variant.get("wrapper_stats") or {}).get("mask_violation_rate")))
        landing_values.append(_safe_float(variant.get("landing_error")))
        per_pair.append(
            {
                "map_index": key[0],
                "repeat": key[1],
                "target_delta": target_delta,
                "realized_delta": realized_delta,
                "cosine": cosine,
                "dot": dot,
                "explored_delta_vs_official": v_explored - o_explored,
                "explored_delta_vs_route_neutral": v_explored - n_explored,
                "action_change_rate_vs_official": action_changes[-1],
                "mask_violation_rate": mask_rates[-1],
            }
        )

    return {
        "route": route,
        "desc_name": desc_name,
        "paired_episode_count": len(paired),
        "accepted_axes": [list(descriptor_axes)[index] for index in accepted_indices],
        "mean_target_delta": _mean_vec(target_deltas, len(accepted_indices)),
        "mean_realized_delta": _mean_vec(realized_deltas, len(accepted_indices)),
        "mean_directional_cosine": _safe_mean(cosine_values),
        "mean_target_realized_dot": _safe_mean(dot_values),
        "axis_direction_hit_rate": float(axis_hits / max(1, axis_total)),
        "axis_direction_observed": int(axis_total),
        "mean_explored_delta_vs_official": _safe_mean(explored_delta_vs_official),
        "mean_explored_delta_vs_route_neutral": _safe_mean(explored_delta_vs_neutral),
        "mean_action_change_rate_vs_official": _safe_mean(action_changes),
        "mean_mask_violation_rate": _safe_mean(mask_rates),
        "mean_landing_error": _safe_mean(landing_values),
        "pairs": per_pair,
    }


def _write_markdown(path: Path, report: Mapping[str, Any]) -> None:
    lines = [
        "# MARVEL OPQ-Lite Descriptor Causality Audit",
        "",
        f"OK for weak gate: `{report.get('ok_for_weak_gate')}`",
        f"official_rollouts_started: `{report.get('official_rollouts_started')}`",
        f"weak_gate_started: `{report.get('weak_gate_started')}`",
        f"paper_table_eligible: `{report.get('paper_table_eligible')}`",
        "",
        "| Route | Nonneutral cosine | Nonneutral axis hit | Action change | Best control cosine | Specificity pass | Route ready |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for route in ("O", "P", "Q"):
        row = (report.get("routes") or {}).get(route, {})
        non = (row.get("variants") or {}).get("nonneutral", {})
        lines.append(
            "| "
            f"`{route}` | "
            f"{float(non.get('mean_directional_cosine', 0.0)):.4f} | "
            f"{float(non.get('axis_direction_hit_rate', 0.0)):.4f} | "
            f"{float(non.get('mean_action_change_rate_vs_official', 0.0)):.4f} | "
            f"{float(row.get('best_control_cosine', 0.0)):.4f} | "
            f"`{row.get('specificity_pass')}` | "
            f"`{row.get('route_ready_for_weak_gate')}` |"
        )
    lines.extend(
        [
            "",
            "Boundary: descriptor-causality diagnostic only. It does not start b48, weak/strong gates, paper-scale evaluation, or any paper claim.",
            "",
            "## Decision",
            "",
            str(report.get("decision")),
        ]
    )
    if report.get("notes"):
        lines.extend(["", "## Notes", ""])
        for note in report.get("notes", []):
            lines.append(f"- {note}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    smoke_json = _resolve(args.smoke_json)
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    smoke = json.loads(smoke_json.read_text(encoding="utf-8"))
    rows = list(smoke.get("episodes", []))
    grouped = _group_episodes(rows)
    descriptor_axes = [str(axis) for axis in smoke.get("descriptor_axes", [])] or list(DEFAULT_DESCRIPTOR_AXES)
    accepted_indices = _axis_indices(
        smoke.get("accepted_descriptor_dimensions") or ["compactness", "communication", "aggressiveness"],
        descriptor_axes,
    )
    official_rows = grouped.get(("official", "neutral"), {})
    routes: dict[str, Any] = {}
    blockers: list[str] = []

    for route in ("O", "P", "Q"):
        neutral = grouped.get((route, "neutral"), {})
        variants: dict[str, Any] = {}
        for desc_name in ("nonneutral", "shuffled", "zero"):
            if (route, desc_name) not in grouped:
                blockers.append(f"{route}:{desc_name}_missing")
                continue
            variants[desc_name] = _variant_metrics(
                route=route,
                desc_name=desc_name,
                route_neutral=neutral,
                variant_rows=grouped[(route, desc_name)],
                official_rows=official_rows,
                descriptor_axes=descriptor_axes,
                accepted_indices=accepted_indices,
            )
        non = variants.get("nonneutral", {})
        controls = [variants.get("shuffled", {}), variants.get("zero", {})]
        best_control_cosine = max((_safe_float(control.get("mean_directional_cosine")) for control in controls), default=0.0)
        best_control_hit = max((_safe_float(control.get("axis_direction_hit_rate")) for control in controls), default=0.0)
        no_degrade = bool((smoke.get("aggregates") or {}).get(f"{route}:nonneutral", {}).get("no_degrade_smoke_pass", False))
        action_effect = _safe_float(non.get("mean_action_change_rate_vs_official")) >= float(args.min_action_change_rate)
        directional = (
            _safe_float(non.get("mean_directional_cosine")) >= float(args.min_directional_alignment)
            and _safe_float(non.get("axis_direction_hit_rate")) >= float(args.min_directional_alignment)
            and _safe_float(non.get("mean_target_realized_dot")) > 0.0
        )
        specificity = (
            _safe_float(non.get("mean_directional_cosine")) >= best_control_cosine + float(args.min_specificity_margin)
            and _safe_float(non.get("axis_direction_hit_rate")) >= best_control_hit
        )
        route_ready = bool(no_degrade and action_effect and directional and specificity)
        routes[route] = {
            "variants": variants,
            "no_degrade_nonneutral": no_degrade,
            "action_effect_pass": bool(action_effect),
            "directional_pass": bool(directional),
            "best_control_cosine": best_control_cosine,
            "best_control_axis_hit_rate": best_control_hit,
            "specificity_pass": bool(specificity),
            "route_ready_for_weak_gate": route_ready,
        }

    any_route_ready = any(bool(row.get("route_ready_for_weak_gate", False)) for row in routes.values())
    ok_for_weak_gate = bool(any_route_ready and not blockers)
    report = {
        "schema": "md_qd_swarm_marvel_opq_lite_descriptor_causality_audit_v1",
        "purpose": "tiny_official_descriptor_causal_specificity_diagnostic_only",
        "smoke_json": str(smoke_json),
        "official_rollouts_started": False,
        "training_started": False,
        "weak_gate_started": False,
        "strong_gate_started": False,
        "paper_table_eligible": False,
        "b80_b120_b160_allowed": False,
        "descriptor_axes": descriptor_axes,
        "accepted_descriptor_dimensions": [descriptor_axes[index] for index in accepted_indices],
        "routes": routes,
        "blockers": blockers,
        "ok_for_weak_gate": ok_for_weak_gate,
        "decision": (
            "At least one OPQ-lite route has nonneutral descriptor causality stronger than shuffled/zero controls under the tiny smoke."
            if ok_for_weak_gate
            else "Do not start weak gate: descriptor-causal specificity is not established under the tiny official smoke."
        ),
        "notes": [
            "This analyzer relies on paired route-neutral vs variant rollouts from the same map/repeat seeds.",
            "A passing smoke is still not a paper claim; weak gate requires b48-equivalent baseline protocol.",
            "Rejected/diagnostic descriptor axes remain outside the main objective unless G0 redesign later accepts them.",
        ],
    }
    (output_dir / "marvel_opq_lite_descriptor_causality_audit.json").write_text(
        json.dumps(_jsonable(report), indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_dir / "marvel_opq_lite_descriptor_causality_audit.md", _jsonable(report))
    print(json.dumps({"output_dir": str(output_dir), "ok_for_weak_gate": ok_for_weak_gate, "blockers": blockers}, indent=2, ensure_ascii=False))
    return 0 if ok_for_weak_gate or not args.strict else 1


if __name__ == "__main__":
    raise SystemExit(main())
