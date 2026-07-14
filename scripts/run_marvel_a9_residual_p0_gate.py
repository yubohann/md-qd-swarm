"""Build a P0-style gate from A9 residual-policy smoke outputs.

The normal official alignment gate evaluates archive waypoint executors. A9 is
a learned residual policy saved by ``run_marvel_descriptor_residual_policy_smoke``.
This adapter consumes those smoke directories and emits a P0-style table for
the A9 residual policy versus the official checkpoint on the same maps/seeds.

Boundary: this adapter does not rerun paper-scale MARVEL evaluation and does
not authorize official scale-up. It creates auditable gate evidence for the
next residual-policy P0 runner step.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

from mdqd.io import write_json
from method.marvel_official_contract import official_cell_id, official_descriptor, official_metric_quality
from scripts.audit_marvel_constrained_safe_action_set import (
    _official_safe_set,
    _policy_choice_stats,
    _semantic_metrics,
)


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_marvel_a9_residual_p0_gate_v1"
DEFAULT_SMOKE_DIRS = [
    "paper_notes/abc_exec_20260626_a9_p0_repair_smoke_m2_s16",
    "paper_notes/abc_exec_20260626_a9_p0_repair_smoke_m4_s24",
    "paper_notes/abc_exec_20260626_a9_p0_repair_smoke_m5_s32",
]


def _resolve(path: str | Path) -> Path:
    item = Path(path)
    return item if item.is_absolute() else ROOT / item


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload if isinstance(payload, dict) else {}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                payload = json.loads(line)
                if isinstance(payload, dict):
                    rows.append(payload)
    return rows


def _float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _mean(values: list[float]) -> float:
    return float(mean(values)) if values else 0.0


def _std(values: list[float]) -> float:
    return float(pstdev(values)) if len(values) > 1 else 0.0


def _metric(row: dict[str, Any], key: str) -> float:
    metrics = row.get("official_metrics") if isinstance(row.get("official_metrics"), dict) else {}
    return _float(metrics.get(key))


def _quality(row: dict[str, Any]) -> float:
    if isinstance(row.get("official_quality"), (int, float)):
        return _float(row.get("official_quality"))
    metrics = row.get("official_metrics") if isinstance(row.get("official_metrics"), dict) else {}
    return float(official_metric_quality(metrics))


def _descriptor(row: dict[str, Any]) -> list[float]:
    raw = row.get("official_descriptor")
    if isinstance(raw, list) and raw:
        return [_float(value) for value in raw[:4]]
    metrics = row.get("official_metrics") if isinstance(row.get("official_metrics"), dict) else {}
    return [float(value) for value in official_descriptor(metrics)]


def _aggregate_episode_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    qualities = [_quality(row) for row in rows]
    explored = [_metric(row, "explored_rate") for row in rows]
    success = [_metric(row, "success_rate") for row in rows]
    overlap = [_metric(row, "mean_overlap_ratio") for row in rows]
    final_overlap = [_metric(row, "final_overlap_ratio") for row in rows]
    travel = [_metric(row, "travel_dist") for row in rows]
    descs = [_descriptor(row) for row in rows]
    desc_mean = [_mean([desc[i] for desc in descs if i < len(desc)]) for i in range(4)] if descs else [0.0] * 4
    desc_std = [_std([desc[i] for desc in descs if i < len(desc)]) for i in range(4)] if descs else [0.0] * 4
    cells = [official_cell_id(tuple(desc)) for desc in descs]
    aggregate_cell = official_cell_id(tuple(desc_mean))
    modal_cell = None
    modal_fraction = 0.0
    if cells:
        modal_cell, modal_count = Counter(cells).most_common(1)[0]
        modal_fraction = modal_count / max(1, len(cells))
    cell_stability = sum(1 for cell in cells if cell == aggregate_cell) / max(1, len(cells))
    return {
        "episode_count": len(rows),
        "quality_mean": _mean(qualities),
        "quality_std": _std(qualities),
        "explored_rate_mean": _mean(explored),
        "success_rate_mean": _mean(success),
        "overlap_ratio_mean": _mean(overlap),
        "final_overlap_ratio_mean": _mean(final_overlap),
        "travel_dist_mean": _mean(travel),
        "official_descriptor": desc_mean,
        "official_descriptor_std": desc_std,
        "official_descriptor_std_mean": _mean(desc_std),
        "official_cell_id": aggregate_cell,
        "episode_cell_ids": cells,
        "official_cell_stability": cell_stability,
        "official_modal_cell_id": modal_cell,
        "official_modal_cell_fraction": modal_fraction,
    }


def _transition_safe_summary(rows: list[dict[str, Any]], *, top_k: int, logp_margin: float) -> dict[str, Any]:
    usable = 0
    safe_sizes: list[float] = []
    changed: list[float] = []
    safe_exec: list[float] = []
    safe_nonofficial: list[float] = []
    waypoint_changed: list[float] = []
    heading_changed: list[float] = []
    nontrivial: list[float] = []
    for row in rows:
        topk, safe, _gap = _official_safe_set(row, k=int(top_k), logp_margin=float(logp_margin))
        if not topk:
            continue
        usable += 1
        safe_sizes.append(float(len(safe)))
        choices = _policy_choice_stats(row, safe)
        official_idx = choices.get("official_top")
        executed_idx = choices.get("executed_action")
        safe_exec.append(1.0 if choices.get("executed_in_safe_set") else 0.0)
        safe_nonofficial.append(
            1.0 if choices.get("executed_in_safe_set") and executed_idx is not None and executed_idx != official_idx else 0.0
        )
        changed.append(1.0 if executed_idx is not None and official_idx is not None and executed_idx != official_idx else 0.0)
        metrics = _semantic_metrics(row, safe)
        nontrivial.append(1.0 if metrics.get("nontrivial_semantic_diversity") else 0.0)
        action_map = {
            int(action.get("action_index", -1)): action
            for action in ((row.get("action_semantics_contract") or {}).get("actions") or [])
            if isinstance(action, dict)
        }
        official_action = action_map.get(int(official_idx), {}) if official_idx is not None else {}
        executed_action = action_map.get(int(executed_idx), {}) if executed_idx is not None else {}
        waypoint_changed.append(
            1.0 if official_action.get("waypoint_slot") != executed_action.get("waypoint_slot") else 0.0
        )
        heading_changed.append(
            1.0
            if official_action.get("heading_center_bin_proxy") != executed_action.get("heading_center_bin_proxy")
            else 0.0
        )
    return {
        "transition_count": len(rows),
        "usable_transition_count": usable,
        "mean_safe_set_size": _mean(safe_sizes),
        "executed_in_safe_set_rate": _mean(safe_exec),
        "executed_changed_vs_official_rate": _mean(changed),
        "executed_safe_nonofficial_rate": _mean(safe_nonofficial),
        "executed_waypoint_changed_rate": _mean(waypoint_changed),
        "executed_heading_changed_rate": _mean(heading_changed),
        "nontrivial_semantic_diversity_rate": _mean(nontrivial),
    }


def _route_rows(rows: list[dict[str, Any]], route: str) -> list[dict[str, Any]]:
    return [row for row in rows if str(row.get("route")) == route]


def _build_smoke_summary(smoke_dir: Path, *, top_k: int, logp_margin: float) -> dict[str, Any]:
    episode_path = smoke_dir / "marvel_abc_replay_episodes.jsonl"
    transition_path = smoke_dir / "marvel_abc_replay_transitions.jsonl"
    report_path = smoke_dir / "marvel_descriptor_residual_policy_smoke.json"
    episodes = _read_jsonl(episode_path)
    transitions = _read_jsonl(transition_path)
    report = _read_json(report_path) if report_path.exists() else {}
    official_rows = _route_rows(episodes, "A_eval_official_checkpoint")
    residual_rows = _route_rows(episodes, "A_eval_descriptor_residual_policy")
    residual_transitions = [
        row
        for row in transitions
        if (row.get("action_contract") or {}).get("executed_action_source") == "descriptor_residual_policy"
    ]
    official = _aggregate_episode_rows(official_rows)
    residual = _aggregate_episode_rows(residual_rows)
    safe_summary = _transition_safe_summary(residual_transitions, top_k=top_k, logp_margin=logp_margin)
    candidate_ids = sorted({str(row.get("candidate_id")) for row in residual_rows if row.get("candidate_id")})
    candidate_id = "+".join(candidate_ids) if candidate_ids else str(smoke_dir.name)
    deltas = {
        "score_delta": _float((report.get("guard") or {}).get("mean_residual_delta_vs_official"), residual["quality_mean"] - official["quality_mean"]),
        "quality_delta": residual["quality_mean"] - official["quality_mean"],
        "explored_rate_delta": residual["explored_rate_mean"] - official["explored_rate_mean"],
        "success_rate_delta": residual["success_rate_mean"] - official["success_rate_mean"],
        "overlap_ratio_delta": residual["overlap_ratio_mean"] - official["overlap_ratio_mean"],
        "travel_dist_delta": residual["travel_dist_mean"] - official["travel_dist_mean"],
    }
    return {
        "smoke_dir": str(smoke_dir),
        "run_name": smoke_dir.name,
        "candidate_id": candidate_id,
        "report_ok": bool(report.get("ok", True)),
        "guard": report.get("guard", {}),
        "official_checkpoint": official,
        "a9_residual_policy": residual,
        "deltas": deltas,
        "safe_action_summary": safe_summary,
        "episode_rows": {
            "official_checkpoint": official_rows,
            "a9_residual_policy": residual_rows,
        },
    }


def _pass_smoke(summary: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    guard = summary.get("guard") if isinstance(summary.get("guard"), dict) else {}
    deltas = summary["deltas"]
    safe = summary["safe_action_summary"]
    checks = {
        "report_ok": bool(summary.get("report_ok")),
        "pass_no_degrade_guard": bool(guard.get("pass_no_degrade", True)),
        "score_delta": _float(deltas.get("score_delta")) >= float(args.min_score_delta),
        "quality_delta": _float(deltas.get("quality_delta")) >= float(args.min_quality_delta),
        "explored_delta": _float(deltas.get("explored_rate_delta")) >= float(args.min_explored_delta),
        "success_delta": _float(deltas.get("success_rate_delta")) >= float(args.min_success_delta),
        "safe_exec": _float(safe.get("executed_in_safe_set_rate")) >= float(args.min_safe_exec_rate),
        "changed": _float(safe.get("executed_changed_vs_official_rate")) >= float(args.min_changed_rate),
    }
    return {
        "checks": checks,
        "pass": all(checks.values()),
    }


def _aggregate_smokes(smokes: list[dict[str, Any]], key: str) -> dict[str, Any]:
    rows = [smoke[key] for smoke in smokes]
    if not rows:
        return {}
    return {
        "episode_count": sum(int(row.get("episode_count", 0)) for row in rows),
        "quality_mean": _mean([_float(row.get("quality_mean")) for row in rows]),
        "quality_std": _std([_float(row.get("quality_mean")) for row in rows]),
        "explored_rate_mean": _mean([_float(row.get("explored_rate_mean")) for row in rows]),
        "success_rate_mean": _mean([_float(row.get("success_rate_mean")) for row in rows]),
        "overlap_ratio_mean": _mean([_float(row.get("overlap_ratio_mean")) for row in rows]),
        "travel_dist_mean": _mean([_float(row.get("travel_dist_mean")) for row in rows]),
        "official_descriptor_uncertainty_mean": _mean([_float(row.get("official_descriptor_std_mean")) for row in rows]),
        "official_cell_stability_mean": _mean([_float(row.get("official_cell_stability")) for row in rows]),
        "official_modal_cell_fraction_mean": _mean([_float(row.get("official_modal_cell_fraction")) for row in rows]),
    }


def build_gate(args: argparse.Namespace) -> dict[str, Any]:
    smoke_dirs = [_resolve(path) for path in args.smoke_dir]
    missing = [str(path) for path in smoke_dirs if not path.exists()]
    smokes = [
        _build_smoke_summary(path, top_k=int(args.safe_action_top_k), logp_margin=float(args.safe_action_logp_margin))
        for path in smoke_dirs
        if path.exists()
    ]
    for smoke in smokes:
        smoke["gate"] = _pass_smoke(smoke, args)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for smoke in smokes:
        grouped[str(smoke["candidate_id"])].append(smoke)
    selected: list[str] = []
    candidate_rows: list[dict[str, Any]] = []
    for candidate_id, rows in sorted(grouped.items()):
        support = len(rows)
        pass_support = support >= int(args.min_support)
        pass_all = pass_support and all(row["gate"]["pass"] for row in rows)
        if pass_all:
            selected.append(candidate_id)
        residual_agg = _aggregate_smokes(rows, "a9_residual_policy")
        safe_rates = [row["safe_action_summary"] for row in rows]
        smoke_gates = [row["gate"] for row in rows]
        smoke_deltas = [row["deltas"] for row in rows]
        candidate_rows.append(
            {
                "policy_id": f"a9_residual_policy_{candidate_id}",
                "algorithm": "a9_residual_policy",
                "candidate_id": candidate_id,
                "support": support,
                "pass_support": pass_support,
                "pass_filter": pass_all,
                "smoke_gate_pass_rate": _mean([1.0 if gate.get("pass") else 0.0 for gate in smoke_gates]),
                "min_score_delta": min((_float(delta.get("score_delta")) for delta in smoke_deltas), default=0.0),
                "min_quality_delta": min((_float(delta.get("quality_delta")) for delta in smoke_deltas), default=0.0),
                "min_explored_rate_delta": min(
                    (_float(delta.get("explored_rate_delta")) for delta in smoke_deltas),
                    default=0.0,
                ),
                "min_overlap_ratio_delta": min(
                    (_float(delta.get("overlap_ratio_delta")) for delta in smoke_deltas),
                    default=0.0,
                ),
                "max_overlap_ratio_delta": max(
                    (_float(delta.get("overlap_ratio_delta")) for delta in smoke_deltas),
                    default=0.0,
                ),
                "min_travel_dist_delta": min(
                    (_float(delta.get("travel_dist_delta")) for delta in smoke_deltas),
                    default=0.0,
                ),
                "max_travel_dist_delta": max(
                    (_float(delta.get("travel_dist_delta")) for delta in smoke_deltas),
                    default=0.0,
                ),
                "episode_metrics": residual_agg,
                "official_quality": residual_agg.get("quality_mean", 0.0),
                "official_quality_robust": max(
                    0.0,
                    _float(residual_agg.get("quality_mean"))
                    - 0.05 * _float(residual_agg.get("official_descriptor_uncertainty_mean")),
                ),
                "official_descriptor_uncertainty_mean": residual_agg.get("official_descriptor_uncertainty_mean", 0.0),
                "official_cell_stability": residual_agg.get("official_cell_stability_mean", 0.0),
                "safe_action_summary": {
                    "min_safe_exec_rate": min((_float(item.get("executed_in_safe_set_rate")) for item in safe_rates), default=0.0),
                    "min_changed_rate": min(
                        (_float(item.get("executed_changed_vs_official_rate")) for item in safe_rates),
                        default=0.0,
                    ),
                    "mean_changed_rate": _mean([
                        _float(item.get("executed_changed_vs_official_rate")) for item in safe_rates
                    ]),
                },
                "smoke_rows": rows,
            }
        )
    official_summary = _aggregate_smokes(smokes, "official_checkpoint")
    residual_summary = _aggregate_smokes(smokes, "a9_residual_policy")
    payload = {
        "schema": SCHEMA,
        "smoke_dirs": [str(path) for path in smoke_dirs if path.exists()],
        "missing_smoke_dirs": missing,
        "safe_action_contract": {
            "top_k": int(args.safe_action_top_k),
            "logp_margin": float(args.safe_action_logp_margin),
        },
        "thresholds": {
            "min_support": int(args.min_support),
            "min_score_delta": float(args.min_score_delta),
            "min_quality_delta": float(args.min_quality_delta),
            "min_explored_delta": float(args.min_explored_delta),
            "min_success_delta": float(args.min_success_delta),
            "min_safe_exec_rate": float(args.min_safe_exec_rate),
            "min_changed_rate": float(args.min_changed_rate),
        },
        "official_checkpoint_summary": official_summary,
        "algorithm_summaries": {
            "a9_residual_policy": {
                "candidate_count": len(candidate_rows),
                "selected_count": len(selected),
                "quality_mean": residual_summary.get("quality_mean", 0.0),
                "explored_rate_mean": residual_summary.get("explored_rate_mean", 0.0),
                "success_rate_mean": residual_summary.get("success_rate_mean", 0.0),
                "overlap_ratio_mean": residual_summary.get("overlap_ratio_mean", 0.0),
                "travel_dist_mean": residual_summary.get("travel_dist_mean", 0.0),
                "candidate_rows": candidate_rows,
            }
        },
        "deltas_vs_official": {
            "quality_delta": _float(residual_summary.get("quality_mean")) - _float(official_summary.get("quality_mean")),
            "explored_rate_delta": _float(residual_summary.get("explored_rate_mean")) - _float(official_summary.get("explored_rate_mean")),
            "success_rate_delta": _float(residual_summary.get("success_rate_mean")) - _float(official_summary.get("success_rate_mean")),
            "overlap_ratio_delta": _float(residual_summary.get("overlap_ratio_mean")) - _float(official_summary.get("overlap_ratio_mean")),
            "travel_dist_delta": _float(residual_summary.get("travel_dist_mean")) - _float(official_summary.get("travel_dist_mean")),
        },
        "smoke_summaries": smokes,
        "selected_candidate_ids": selected,
        "selected_count": len(selected),
        "ready_for_a9_residual_p0_runner": bool(selected),
        "official_scaleup_allowed": False,
        "decision": "a9_residual_p0_gate_passed_for_runner"
        if selected
        else "a9_residual_p0_gate_failed",
        "boundary": (
            "P0-style adapter from A9 same-seed residual smoke outputs. This is "
            "not the full official MARVEL alignment gate and does not authorize "
            "b80/b120/b160, 10-seed paper tables, or official success claims."
        ),
    }
    return payload


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    official = payload["official_checkpoint_summary"]
    summary = payload["algorithm_summaries"]["a9_residual_policy"]
    deltas = payload["deltas_vs_official"]
    lines = [
        "# MARVEL A9 Residual P0 Gate",
        "",
        f"Decision: `{payload['decision']}`",
        f"Selected count: `{payload['selected_count']}`",
        f"Ready for A9 residual P0 runner: `{payload['ready_for_a9_residual_p0_runner']}`",
        f"Official scale-up allowed: `{payload['official_scaleup_allowed']}`",
        "",
        "## Summary",
        "",
        "| Policy | Episodes | Quality | Explored | Success | Overlap | Travel |",
        "|---|---:|---:|---:|---:|---:|---:|",
        "| official_checkpoint | {eps} | {quality} | {explored} | {success} | {overlap} | {travel} |".format(
            eps=official.get("episode_count", 0),
            quality=_fmt(official.get("quality_mean", 0.0)),
            explored=_fmt(official.get("explored_rate_mean", 0.0)),
            success=_fmt(official.get("success_rate_mean", 0.0)),
            overlap=_fmt(official.get("overlap_ratio_mean", 0.0)),
            travel=_fmt(official.get("travel_dist_mean", 0.0)),
        ),
        "| a9_residual_policy | {eps} | {quality} | {explored} | {success} | {overlap} | {travel} |".format(
            eps=summary.get("episode_count", official.get("episode_count", 0)),
            quality=_fmt(summary.get("quality_mean", 0.0)),
            explored=_fmt(summary.get("explored_rate_mean", 0.0)),
            success=_fmt(summary.get("success_rate_mean", 0.0)),
            overlap=_fmt(summary.get("overlap_ratio_mean", 0.0)),
            travel=_fmt(summary.get("travel_dist_mean", 0.0)),
        ),
        "",
        "## Deltas",
        "",
        "```text",
    ]
    for key, value in deltas.items():
        lines.append(f"{key} = {_fmt(value)}")
    lines.extend(
        [
            "```",
            "",
            "## Candidates",
            "",
            "| Candidate | Support | Pass | Min safe exec | Min changed | Min score delta | Min quality delta | Min explored delta | Quality | Explored |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary["candidate_rows"]:
        safe = row.get("safe_action_summary", {})
        metrics = row.get("episode_metrics", {})
        lines.append(
            "| {candidate} | {support} | {passed} | {safe_exec} | {changed} | {min_score} | {min_quality} | {min_explored} | {quality} | {explored} |".format(
                candidate=row.get("candidate_id"),
                support=row.get("support"),
                passed=row.get("pass_filter"),
                safe_exec=_fmt(safe.get("min_safe_exec_rate", 0.0)),
                changed=_fmt(safe.get("min_changed_rate", 0.0)),
                min_score=_fmt(row.get("min_score_delta", 0.0)),
                min_quality=_fmt(row.get("min_quality_delta", 0.0)),
                min_explored=_fmt(row.get("min_explored_rate_delta", 0.0)),
                quality=_fmt(metrics.get("quality_mean", 0.0)),
                explored=_fmt(metrics.get("explored_rate_mean", 0.0)),
            )
        )
    lines.extend(["", "## Boundary", "", payload["boundary"], ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-dir", nargs="+", default=DEFAULT_SMOKE_DIRS)
    parser.add_argument("--output-dir", default="paper_notes/abc_exec_20260626_a9_residual_p0_gate")
    parser.add_argument("--safe-action-top-k", type=int, default=5)
    parser.add_argument("--safe-action-logp-margin", type=float, default=6.0)
    parser.add_argument("--min-support", type=int, default=3)
    parser.add_argument("--min-score-delta", type=float, default=0.0)
    parser.add_argument("--min-quality-delta", type=float, default=0.0)
    parser.add_argument("--min-explored-delta", type=float, default=0.0)
    parser.add_argument("--min-success-delta", type=float, default=0.0)
    parser.add_argument("--min-safe-exec-rate", type=float, default=0.99)
    parser.add_argument("--min-changed-rate", type=float, default=0.25)
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    payload = build_gate(args)
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "marvel_a9_residual_p0_gate.json", payload)
    _write_markdown(output_dir / "marvel_a9_residual_p0_gate.md", payload)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "decision": payload["decision"],
                "selected_count": payload["selected_count"],
                "ready_for_a9_residual_p0_runner": payload["ready_for_a9_residual_p0_runner"],
                "official_scaleup_allowed": False,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
