"""Analyze A9 constrained safe-action-set smoke matrices.

This script is intentionally diagnostic-only. It reads outputs from
``run_marvel_descriptor_residual_policy_smoke.py`` and checks whether the
constrained selector is merely wired, or actually moves actions inside the
official top-k/margin set without tripping the no-degrade guard.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any

from mdqd.io import write_json
from scripts.audit_marvel_constrained_safe_action_set import (
    _heading_distance,
    _official_safe_set,
    _policy_choice_stats,
    _semantic_metrics,
)


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_marvel_a9_safe_action_matrix_analysis_v1"


def _resolve(path: str | Path) -> Path:
    item = Path(path)
    return item if item.is_absolute() else ROOT / item


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload if isinstance(payload, dict) else {}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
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


def _rate(flags: list[bool]) -> float:
    return float(sum(1 for flag in flags if flag) / max(1, len(flags)))


def _action_map(row: dict[str, Any]) -> dict[int, dict[str, Any]]:
    contract = row.get("action_semantics_contract")
    actions = contract.get("actions") if isinstance(contract, dict) else None
    out: dict[int, dict[str, Any]] = {}
    if not isinstance(actions, list):
        return out
    for action in actions:
        if isinstance(action, dict):
            out[int(action.get("action_index", -1))] = action
    return out


def _xy(action: dict[str, Any]) -> tuple[float, float] | None:
    xy = action.get("neighbor_relative_xy_norm")
    if not (isinstance(xy, list) and len(xy) >= 2):
        return None
    return (_float(xy[0]), _float(xy[1]))


def _movement_metrics(row: dict[str, Any]) -> dict[str, Any]:
    action_contract = row.get("action_contract") if isinstance(row.get("action_contract"), dict) else {}
    official_idx = action_contract.get("official_action_index")
    executed_idx = action_contract.get("executed_action_index")
    if official_idx is None or executed_idx is None:
        return {
            "available": False,
            "changed": False,
            "waypoint_changed": False,
            "neighbor_changed": False,
            "heading_changed": False,
            "xy_distance": 0.0,
            "heading_distance": 0.0,
        }
    official_idx = int(official_idx)
    executed_idx = int(executed_idx)
    actions = _action_map(row)
    official_action = actions.get(official_idx, {})
    executed_action = actions.get(executed_idx, {})
    semantics = row.get("action_semantics_contract") if isinstance(row.get("action_semantics_contract"), dict) else {}
    n_bins = int(semantics.get("num_heading_bins") or 36)
    official_xy = _xy(official_action)
    executed_xy = _xy(executed_action)
    xy_distance = 0.0
    if official_xy is not None and executed_xy is not None:
        xy_distance = math.sqrt((official_xy[0] - executed_xy[0]) ** 2 + (official_xy[1] - executed_xy[1]) ** 2)
    official_heading = official_action.get("heading_center_bin_proxy")
    executed_heading = executed_action.get("heading_center_bin_proxy")
    heading_distance = 0.0
    if official_heading is not None and executed_heading is not None:
        heading_distance = _heading_distance(int(official_heading), int(executed_heading), n_bins)
    return {
        "available": True,
        "changed": bool(executed_idx != official_idx),
        "waypoint_changed": bool(official_action.get("waypoint_slot") != executed_action.get("waypoint_slot")),
        "neighbor_changed": bool(official_action.get("neighbor_node_index") != executed_action.get("neighbor_node_index")),
        "heading_changed": bool(official_heading != executed_heading),
        "xy_distance": float(xy_distance),
        "heading_distance": float(heading_distance),
    }


def _summarize_transition_rows(rows: list[dict[str, Any]], *, top_k: int, logp_margin: float) -> dict[str, Any]:
    safe_sizes: list[float] = []
    semantic_rows = 0
    nontrivial: list[bool] = []
    unique_waypoints: list[float] = []
    unique_headings: list[float] = []
    max_xy: list[float] = []
    max_heading: list[float] = []
    executed_in_safe: list[bool] = []
    executed_safe_nonofficial: list[bool] = []
    residual_safe_nonofficial: list[bool] = []
    candidate_safe_nonofficial: list[bool] = []
    target_safe_nonofficial: list[bool] = []
    changed: list[bool] = []
    waypoint_changed: list[bool] = []
    neighbor_changed: list[bool] = []
    heading_changed: list[bool] = []
    xy_distances: list[float] = []
    heading_distances: list[float] = []
    usable = 0
    for row in rows:
        _topk, safe, _gap = _official_safe_set(row, k=int(top_k), logp_margin=float(logp_margin))
        if not safe:
            continue
        usable += 1
        safe_sizes.append(float(len(safe)))
        semantic = _semantic_metrics(row, safe)
        if bool(semantic.get("semantics_available")):
            semantic_rows += 1
            nontrivial.append(bool(semantic.get("nontrivial_semantic_diversity")))
            unique_waypoints.append(_float(semantic.get("unique_waypoint_slots")))
            unique_headings.append(_float(semantic.get("unique_heading_centers")))
            max_xy.append(_float(semantic.get("max_xy_pairwise_distance")))
            max_heading.append(_float(semantic.get("max_heading_center_distance")))
        choices = _policy_choice_stats(row, safe)
        official_top = choices.get("official_top")
        executed_action = choices.get("executed_action")
        executed_in_safe.append(bool(choices.get("executed_in_safe_set")))
        executed_safe_nonofficial.append(
            bool(choices.get("executed_in_safe_set") and executed_action is not None and executed_action != official_top)
        )
        residual_safe_nonofficial.append(bool(choices.get("residual_safe_nonofficial")))
        candidate_safe_nonofficial.append(bool(choices.get("candidate_safe_nonofficial")))
        target_safe_nonofficial.append(bool(choices.get("target_safe_nonofficial")))
        movement = _movement_metrics(row)
        if bool(movement.get("available")):
            changed.append(bool(movement.get("changed")))
            waypoint_changed.append(bool(movement.get("waypoint_changed")))
            neighbor_changed.append(bool(movement.get("neighbor_changed")))
            heading_changed.append(bool(movement.get("heading_changed")))
            xy_distances.append(_float(movement.get("xy_distance")))
            heading_distances.append(_float(movement.get("heading_distance")))
    return {
        "row_count": int(len(rows)),
        "usable_row_count": int(usable),
        "semantic_available_row_count": int(semantic_rows),
        "mean_safe_set_size": _mean(safe_sizes),
        "nontrivial_semantic_diversity_rate": _rate(nontrivial),
        "mean_unique_waypoint_slots": _mean(unique_waypoints),
        "mean_unique_heading_centers": _mean(unique_headings),
        "mean_max_xy_pairwise_distance": _mean(max_xy),
        "mean_max_heading_center_distance": _mean(max_heading),
        "executed_in_safe_set_rate": _rate(executed_in_safe),
        "executed_safe_nonofficial_rate": _rate(executed_safe_nonofficial),
        "residual_safe_nonofficial_rate": _rate(residual_safe_nonofficial),
        "candidate_safe_nonofficial_rate": _rate(candidate_safe_nonofficial),
        "target_safe_nonofficial_rate": _rate(target_safe_nonofficial),
        "executed_changed_vs_official_rate": _rate(changed),
        "executed_waypoint_changed_rate": _rate(waypoint_changed),
        "executed_neighbor_changed_rate": _rate(neighbor_changed),
        "executed_heading_changed_rate": _rate(heading_changed),
        "mean_executed_xy_distance_vs_official": _mean(xy_distances),
        "mean_executed_heading_distance_vs_official": _mean(heading_distances),
    }


def _mean_vector(vectors: list[list[float]]) -> list[float]:
    if not vectors:
        return []
    width = max(len(vector) for vector in vectors)
    out: list[float] = []
    for i in range(width):
        vals = [_float(vector[i]) for vector in vectors if i < len(vector)]
        out.append(_mean(vals))
    return out


def _summarize_episodes(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_route: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_route.setdefault(str(row.get("route", "")), []).append(row)
    route_summary: dict[str, Any] = {}
    for route, route_rows in sorted(by_route.items()):
        descriptors = [
            [float(x) for x in row.get("official_descriptor", [])]
            for row in route_rows
            if isinstance(row.get("official_descriptor"), list)
        ]
        target_descriptors = [
            [float(x) for x in row.get("descriptor_prime", [])]
            for row in route_rows
            if isinstance(row.get("descriptor_prime"), list)
        ]
        qualities = [_float(row.get("official_quality")) for row in route_rows]
        explored = [_float((row.get("official_metrics") or {}).get("explored_rate")) for row in route_rows]
        success = [_float((row.get("official_metrics") or {}).get("success_rate")) for row in route_rows]
        overlap = [_float((row.get("official_metrics") or {}).get("mean_overlap_ratio")) for row in route_rows]
        travel = [_float((row.get("official_metrics") or {}).get("travel_dist")) for row in route_rows]
        landing_l1: list[float] = []
        for descriptor, target in zip(descriptors, target_descriptors):
            width = min(len(descriptor), len(target), 4)
            if width:
                landing_l1.append(sum(abs(descriptor[i] - target[i]) for i in range(width)) / float(width))
        route_summary[route] = {
            "episode_count": len(route_rows),
            "mean_official_quality": _mean(qualities),
            "mean_explored_rate": _mean(explored),
            "mean_success_rate": _mean(success),
            "mean_overlap_ratio": _mean(overlap),
            "mean_travel_dist": _mean(travel),
            "mean_official_descriptor": _mean_vector(descriptors),
            "mean_descriptor_l1_to_target": _mean(landing_l1),
        }
    official = route_summary.get("A_eval_official_checkpoint", {})
    residual = route_summary.get("A_eval_descriptor_residual_policy", {})
    descriptor_delta_l1 = 0.0
    official_descriptor = official.get("mean_official_descriptor") or []
    residual_descriptor = residual.get("mean_official_descriptor") or []
    width = min(len(official_descriptor), len(residual_descriptor), 4)
    if width:
        descriptor_delta_l1 = sum(abs(float(residual_descriptor[i]) - float(official_descriptor[i])) for i in range(width)) / float(width)
    return {
        "route_summary": route_summary,
        "residual_vs_official": {
            "quality_delta": _float(residual.get("mean_official_quality")) - _float(official.get("mean_official_quality")),
            "explored_rate_delta": _float(residual.get("mean_explored_rate")) - _float(official.get("mean_explored_rate")),
            "success_rate_delta": _float(residual.get("mean_success_rate")) - _float(official.get("mean_success_rate")),
            "overlap_ratio_delta": _float(residual.get("mean_overlap_ratio")) - _float(official.get("mean_overlap_ratio")),
            "travel_dist_delta": _float(residual.get("mean_travel_dist")) - _float(official.get("mean_travel_dist")),
            "descriptor_l1_delta_vs_official": float(descriptor_delta_l1),
            "landing_l1_delta": _float(residual.get("mean_descriptor_l1_to_target"))
            - _float(official.get("mean_descriptor_l1_to_target")),
        },
    }


def _run_dir_name(path: Path) -> str:
    return path.name.rstrip("/\\")


def _analyze_run_dir(run_dir: Path) -> dict[str, Any]:
    report_path = run_dir / "marvel_descriptor_residual_policy_smoke.json"
    transition_path = run_dir / "marvel_abc_replay_transitions.jsonl"
    episode_path = run_dir / "marvel_abc_replay_episodes.jsonl"
    report = _read_json(report_path)
    safe_contract = report.get("safe_action_set_contract") if isinstance(report.get("safe_action_set_contract"), dict) else {}
    top_k = int(safe_contract.get("top_k") or 5)
    logp_margin = float(safe_contract.get("logp_margin") or 10.0)
    transitions = _read_jsonl(transition_path)
    residual_rows = [
        row
        for row in transitions
        if (row.get("action_contract") or {}).get("executed_action_source") == "descriptor_residual_policy"
    ]
    collection_rows = [
        row
        for row in transitions
        if (row.get("action_contract") or {}).get("executed_action_source") != "descriptor_residual_policy"
    ]
    episodes = _read_jsonl(episode_path)
    guard = report.get("guard") if isinstance(report.get("guard"), dict) else {}
    max_degrade = abs(_float(guard.get("max_degrade"), 0.03))
    score_delta = _float(guard.get("mean_residual_delta_vs_official"))
    residual_summary = _summarize_transition_rows(residual_rows, top_k=top_k, logp_margin=logp_margin)
    all_summary = _summarize_transition_rows(transitions, top_k=top_k, logp_margin=logp_margin)
    episode_summary = _summarize_episodes(episodes)
    movement = _float(residual_summary.get("executed_changed_vs_official_rate"))
    safe_rate = _float(residual_summary.get("executed_in_safe_set_rate"))
    active_no_degrade = bool(
        report.get("ok")
        and guard.get("pass_no_degrade")
        and safe_rate >= 0.99
        and movement >= 0.15
        and score_delta >= -max_degrade
    )
    near_guard_edge = bool(score_delta < -0.75 * max_degrade)
    if active_no_degrade and near_guard_edge:
        decision = "a9_active_but_near_degrade_edge"
    elif active_no_degrade:
        decision = "a9_active_no_degrade_candidate"
    elif bool(report.get("ok")) and safe_rate >= 0.99 and movement < 0.05:
        decision = "a9_wired_but_inert"
    else:
        decision = "a9_not_ready"
    selector_score = (
        0.35 * max(0.0, min(1.0, movement / 0.5))
        + 0.25 * max(0.0, min(1.0, _float(residual_summary.get("executed_safe_nonofficial_rate")) / 0.35))
        + 0.20 * max(0.0, min(1.0, (score_delta + max_degrade) / max(1.0e-9, max_degrade)))
        + 0.20 * max(0.0, min(1.0, safe_rate))
    )
    return {
        "run_dir": str(run_dir),
        "run_name": _run_dir_name(run_dir),
        "ok": bool(report.get("ok")),
        "top_k": top_k,
        "logp_margin": logp_margin,
        "guard": guard,
        "training": report.get("training", {}),
        "transition_summary_all": all_summary,
        "transition_summary_collection": _summarize_transition_rows(collection_rows, top_k=top_k, logp_margin=logp_margin),
        "transition_summary_residual": residual_summary,
        "episode_summary": episode_summary,
        "decision": decision,
        "selector_score": float(selector_score),
        "ready_for_a9_guarded_selector_smoke": bool(active_no_degrade),
        "ready_for_official_scaleup": False,
        "boundary": "Tiny same-seed diagnostic only; does not pass P0, weak gate, strong gate, or paper-scale official MARVEL evaluation.",
    }


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# MARVEL A9 Safe-Action-Set Matrix Analysis",
        "",
        f"Decision: `{payload.get('decision')}`",
        f"Best run: `{(payload.get('best_run') or {}).get('run_name')}`",
        f"Ready for A9 guarded selector smoke: `{payload.get('ready_for_a9_guarded_selector_smoke')}`",
        f"Ready for official scale-up: `{payload.get('ready_for_official_scaleup')}`",
        "",
        "| Run | k | margin | pass no-degrade | delta | safe exec | changed | safe nonofficial | q delta | desc L1 delta | selector score | decision |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for run in payload.get("runs", []):
        guard = run.get("guard") or {}
        residual = run.get("transition_summary_residual") or {}
        episode_delta = ((run.get("episode_summary") or {}).get("residual_vs_official") or {})
        lines.append(
            "| "
            f"{run.get('run_name')} | "
            f"{run.get('top_k')} | "
            f"{float(run.get('logp_margin', 0.0)):.1f} | "
            f"{bool(guard.get('pass_no_degrade'))} | "
            f"{float(guard.get('mean_residual_delta_vs_official', 0.0)):.4f} | "
            f"{float(residual.get('executed_in_safe_set_rate', 0.0)):.3f} | "
            f"{float(residual.get('executed_changed_vs_official_rate', 0.0)):.3f} | "
            f"{float(residual.get('executed_safe_nonofficial_rate', 0.0)):.3f} | "
            f"{float(episode_delta.get('quality_delta', 0.0)):.4f} | "
            f"{float(episode_delta.get('descriptor_l1_delta_vs_official', 0.0)):.4f} | "
            f"{float(run.get('selector_score', 0.0)):.3f} | "
            f"{run.get('decision')} |"
        )
    lines.extend(["", "## Boundary", "", str(payload.get("boundary", "")), ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dirs", nargs="+", required=True)
    parser.add_argument("--output-dir", default="paper_notes/abc_exec_20260626_a9_safe_action_matrix_analysis")
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    run_dirs = [_resolve(path) for path in args.run_dirs]
    runs = [_analyze_run_dir(path) for path in run_dirs]
    best_run = max(runs, key=lambda item: float(item.get("selector_score", 0.0))) if runs else {}
    active_runs = [run for run in runs if run.get("ready_for_a9_guarded_selector_smoke")]
    near_edge_runs = [run for run in active_runs if run.get("decision") == "a9_active_but_near_degrade_edge"]
    if active_runs and not near_edge_runs:
        decision = "a9_guarded_selector_ready_for_next_smoke"
    elif active_runs:
        decision = "a9_guarded_selector_promising_but_needs_tuning"
    elif any(run.get("decision") == "a9_wired_but_inert" for run in runs):
        decision = "a9_safe_set_wired_but_current_selector_inert"
    else:
        decision = "a9_not_ready"
    payload = {
        "schema": SCHEMA,
        "run_count": len(runs),
        "runs": runs,
        "best_run": best_run,
        "decision": decision,
        "ready_for_a9_guarded_selector_smoke": bool(active_runs),
        "ready_for_official_scaleup": False,
        "boundary": (
            "This analysis only covers tiny same-seed A9 diagnostics. It may justify "
            "a P0 repair smoke, but it does not justify b80/b120/b160, a 10-seed "
            "main table, or an official MARVEL success claim."
        ),
    }
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "marvel_a9_safe_action_matrix_analysis.json", payload)
    _write_markdown(output_dir / "marvel_a9_safe_action_matrix_analysis.md", payload)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "decision": decision,
                "best_run": best_run.get("run_name"),
                "ready_for_a9_guarded_selector_smoke": payload["ready_for_a9_guarded_selector_smoke"],
                "ready_for_official_scaleup": False,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
