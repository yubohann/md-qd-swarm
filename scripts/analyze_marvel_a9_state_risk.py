"""Analyze A9 residual state-risk features from runner replay.

This is a diagnostic tool only. It does not authorize scale-up and does not
learn a fallback policy. Its purpose is to turn transition replay into
state-risk evidence before another A9 repair is attempted.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_marvel_a9_state_risk_analysis_v1"


def _resolve(path: str | Path) -> Path:
    item = Path(path)
    return item if item.is_absolute() else ROOT / item


def _float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                if isinstance(item, dict):
                    rows.append(item)
    return rows


def _action(row: dict[str, Any], index: Any) -> dict[str, Any]:
    actions = ((row.get("action_semantics_contract") or {}).get("actions") or [])
    try:
        idx = int(index)
    except (TypeError, ValueError):
        return {}
    if idx < 0 or idx >= len(actions):
        return {}
    item = actions[idx]
    return item if isinstance(item, dict) else {}


def _feature(action: dict[str, Any], index: int) -> float:
    prefix = action.get("neighbor_node_features_prefix") or []
    if index < len(prefix):
        return _float(prefix[index], math.nan)
    return math.nan


def _official_gap(row: dict[str, Any]) -> float:
    logp = ((row.get("logit_contract") or {}).get("official_logp_prefix") or [])
    valid = ((row.get("action_contract") or {}).get("valid_action_mask") or [])
    values = sorted([_float(x) for x, ok in zip(logp, valid) if bool(ok) and _float(x) > -1.0e7], reverse=True)
    return values[0] - values[1] if len(values) > 1 else 0.0


def _safe_count(row: dict[str, Any]) -> int:
    residual = ((row.get("logit_contract") or {}).get("residual_logp_prefix") or [])
    return sum(1 for item in residual if _float(item, -1.0e9) > -1.0e8)


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    values = [_float(row.get(key), math.nan) for row in rows]
    values = [value for value in values if math.isfinite(value)]
    return float(mean(values)) if values else 0.0


def _corr(xs: list[float], ys: list[float]) -> float:
    pairs = [(x, y) for x, y in zip(xs, ys) if math.isfinite(x) and math.isfinite(y)]
    if len(pairs) < 3:
        return 0.0
    xs = [x for x, _ in pairs]
    ys = [y for _, y in pairs]
    mx = mean(xs)
    my = mean(ys)
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 0.0 or vy <= 0.0:
        return 0.0
    return float(sum((x - mx) * (y - my) for x, y in pairs) / math.sqrt(vx * vy))


def _episode_deltas(episodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_map: dict[tuple[int, str], dict[str, dict[str, Any]]] = {}
    for row in episodes:
        key = (int(row.get("map_index", -1)), str(row.get("map_file", "")))
        by_map.setdefault(key, {})[str(row.get("route"))] = row

    out: list[dict[str, Any]] = []
    for (map_index, map_file), routes in sorted(by_map.items()):
        official = routes.get("A9_p0_official_checkpoint")
        residual = routes.get("A9_p0_descriptor_residual_policy")
        if not official or not residual:
            continue
        off_m = official.get("official_metrics") or {}
        res_m = residual.get("official_metrics") or {}
        out.append(
            {
                "map_index": map_index,
                "map_file": map_file,
                "quality_delta": _float(residual.get("official_quality")) - _float(official.get("official_quality")),
                "explored_delta": _float(res_m.get("explored_rate")) - _float(off_m.get("explored_rate")),
                "overlap_delta": _float(res_m.get("mean_overlap_ratio")) - _float(off_m.get("mean_overlap_ratio")),
                "travel_delta": _float(res_m.get("travel_dist")) - _float(off_m.get("travel_dist")),
            }
        )
    return out


def _transition_features(transitions: list[dict[str, Any]]) -> dict[int, dict[str, float]]:
    by_map: dict[int, list[dict[str, Any]]] = {}
    for row in transitions:
        actions = row.get("action_contract") or {}
        official_index = actions.get("official_action_index")
        executed_index = actions.get("executed_action_index")
        candidate_index = actions.get("candidate_action_index")
        official_action = _action(row, official_index)
        executed_action = _action(row, executed_index)
        candidate_action = _action(row, candidate_index)
        changed = int(executed_index != official_index)
        waypoint_changed = int(
            changed
            and executed_action.get("waypoint_slot") != official_action.get("waypoint_slot")
        )
        heading_only = int(
            changed
            and executed_action.get("waypoint_slot") == official_action.get("waypoint_slot")
            and executed_action.get("heading_candidate_rank") != official_action.get("heading_candidate_rank")
        )
        candidate_exact = int(changed and executed_index == candidate_index)
        candidate_same_slot = int(
            changed
            and executed_action.get("waypoint_slot") == candidate_action.get("waypoint_slot")
        )
        frontier_delta = _feature(executed_action, 2) - _feature(official_action, 2)
        semantic_risk = int(
            changed
            and _official_gap(row) >= 3.5
            and candidate_exact == 0
            and candidate_same_slot == 0
            and (not math.isfinite(frontier_delta) or frontier_delta <= 0.005)
        )
        by_map.setdefault(int(row.get("map_index", -1)), []).append(
            {
                "changed": float(changed),
                "waypoint_changed": float(waypoint_changed),
                "heading_only": float(heading_only),
                "candidate_exact": float(candidate_exact),
                "candidate_same_slot": float(candidate_same_slot),
                "frontier_delta": frontier_delta,
                "f5_delta": _feature(executed_action, 5) - _feature(official_action, 5),
                "official_gap": _official_gap(row),
                "safe_count": float(_safe_count(row)),
                "official_entropy": _float((row.get("logit_contract") or {}).get("official_entropy")),
                "residual_entropy": _float((row.get("logit_contract") or {}).get("residual_entropy")),
                "candidate_entropy": _float((row.get("logit_contract") or {}).get("candidate_entropy")),
                "semantic_risk": float(semantic_risk),
            }
        )

    summaries: dict[int, dict[str, float]] = {}
    for map_index, rows in by_map.items():
        summaries[map_index] = {
            "transition_count": float(len(rows)),
            "changed_rate": _mean(rows, "changed"),
            "waypoint_changed_rate": _mean(rows, "waypoint_changed"),
            "heading_only_rate": _mean(rows, "heading_only"),
            "candidate_exact_rate": _mean(rows, "candidate_exact"),
            "candidate_same_slot_rate": _mean(rows, "candidate_same_slot"),
            "frontier_delta_mean": _mean(rows, "frontier_delta"),
            "f5_delta_mean": _mean(rows, "f5_delta"),
            "official_gap_mean": _mean(rows, "official_gap"),
            "safe_count_mean": _mean(rows, "safe_count"),
            "official_entropy_mean": _mean(rows, "official_entropy"),
            "residual_entropy_mean": _mean(rows, "residual_entropy"),
            "candidate_entropy_mean": _mean(rows, "candidate_entropy"),
            "semantic_risk_rate": _mean(rows, "semantic_risk"),
        }
    return summaries


def analyze_runner(runner_dir: Path) -> dict[str, Any]:
    episodes = _read_jsonl(runner_dir / "marvel_a9_residual_p0_runner_episodes.jsonl")
    transitions = _read_jsonl(runner_dir / "marvel_a9_residual_p0_runner_transitions.jsonl")
    deltas = _episode_deltas(episodes)
    features = _transition_features(transitions)
    per_map = []
    for item in deltas:
        merged = dict(item)
        merged.update(features.get(int(item["map_index"]), {}))
        per_map.append(merged)

    feature_keys = [
        "changed_rate",
        "waypoint_changed_rate",
        "heading_only_rate",
        "candidate_exact_rate",
        "candidate_same_slot_rate",
        "frontier_delta_mean",
        "f5_delta_mean",
        "official_gap_mean",
        "safe_count_mean",
        "official_entropy_mean",
        "residual_entropy_mean",
        "candidate_entropy_mean",
        "semantic_risk_rate",
    ]
    correlations = {
        key: _corr([_float(row.get(key), math.nan) for row in per_map], [_float(row.get("explored_delta"), math.nan) for row in per_map])
        for key in feature_keys
    }
    failure_maps = [row for row in per_map if _float(row.get("explored_delta")) < -0.05]
    return {
        "runner_dir": str(runner_dir),
        "episode_count": len(episodes),
        "transition_count": len(transitions),
        "per_map": per_map,
        "correlations_with_explored_delta": correlations,
        "failure_maps": failure_maps,
    }


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# MARVEL A9 State-Risk Analysis",
        "",
        f"Schema: `{payload.get('schema')}`",
        f"Runner count: `{len(payload.get('runs') or [])}`",
        "",
    ]
    for run in payload.get("runs", []):
        lines.extend(
            [
                "## Run",
                "",
                f"Runner dir: `{run.get('runner_dir')}`",
                f"Episodes: `{run.get('episode_count')}`",
                f"Transitions: `{run.get('transition_count')}`",
                "",
                "### Failure Maps",
                "",
            ]
        )
        failures = run.get("failure_maps") or []
        if not failures:
            lines.append("None with `explored_delta < -0.05`.")
        else:
            lines.extend(
                [
                    "| Map | File | Explored delta | Overlap delta | Changed | Gap | Cand slot | Frontier delta | Semantic risk |",
                    "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for row in failures:
                lines.append(
                    "| {map_index} | `{map_file}` | {explored:+.4f} | {overlap:+.4f} | {changed:.3f} | {gap:.3f} | {cand:.3f} | {frontier:+.4f} | {risk:.3f} |".format(
                        map_index=row.get("map_index"),
                        map_file=row.get("map_file"),
                        explored=_float(row.get("explored_delta")),
                        overlap=_float(row.get("overlap_delta")),
                        changed=_float(row.get("changed_rate")),
                        gap=_float(row.get("official_gap_mean")),
                        cand=_float(row.get("candidate_same_slot_rate")),
                        frontier=_float(row.get("frontier_delta_mean")),
                        risk=_float(row.get("semantic_risk_rate")),
                    )
                )
        lines.extend(
            [
                "",
                "### Feature Correlations With Explored Delta",
                "",
                "| Feature | Corr |",
                "|---|---:|",
            ]
        )
        for key, value in sorted((run.get("correlations_with_explored_delta") or {}).items(), key=lambda kv: abs(_float(kv[1])), reverse=True):
            lines.append(f"| `{key}` | {_float(value):+.3f} |")
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner-dir", nargs="+", required=True)
    parser.add_argument("--output-dir", default="paper_notes/abc_exec_20260626_a9_state_risk_analysis")
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    runs = [analyze_runner(_resolve(path)) for path in args.runner_dir]
    payload = {
        "schema": SCHEMA,
        "runs": runs,
        "boundary": "Diagnostic only. Do not use feature correlations as a paper claim or scale-up approval.",
    }
    json_path = output_dir / "marvel_a9_state_risk_analysis.json"
    md_path = output_dir / "marvel_a9_state_risk_analysis.md"
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    _write_markdown(md_path, payload)
    print(json.dumps({"json": str(json_path), "md": str(md_path), "runs": len(runs)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

