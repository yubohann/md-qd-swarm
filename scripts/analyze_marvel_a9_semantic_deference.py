"""Diagnose A9 residual semantic-distance deference.

The hypothesis is deliberately narrow:

    A9 residual usually stays close to official top-1.
    If it picks an action semantically far from official top-1, defer to official.

This script only analyzes existing A9 runner replay.  It does not deploy a
fallback and does not authorize scale-up.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any

from mdqd.io import write_json
from scripts.run_marvel_a11_direct_projection_p0_runner import _semantic_action_distance


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_marvel_a9_semantic_deference_analysis_v1"


def _resolve(path: str | Path) -> Path:
    item = Path(path)
    return item if item.is_absolute() else ROOT / item


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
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


def _episode_deltas(episodes: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    by_map: dict[int, dict[str, dict[str, Any]]] = {}
    for row in episodes:
        by_map.setdefault(int(row.get("map_index", -1)), {})[str(row.get("route"))] = row
    out: dict[int, dict[str, Any]] = {}
    for map_index, routes in by_map.items():
        official = routes.get("A9_p0_official_checkpoint")
        residual = routes.get("A9_p0_descriptor_residual_policy")
        if not official or not residual:
            continue
        off_m = official.get("official_metrics") or {}
        res_m = residual.get("official_metrics") or {}
        out[map_index] = {
            "map_index": map_index,
            "map_file": residual.get("map_file") or official.get("map_file"),
            "quality_delta": _float(residual.get("official_quality")) - _float(official.get("official_quality")),
            "explored_delta": _float(res_m.get("explored_rate")) - _float(off_m.get("explored_rate")),
            "overlap_delta": _float(res_m.get("mean_overlap_ratio")) - _float(off_m.get("mean_overlap_ratio")),
            "travel_delta": _float(res_m.get("travel_dist")) - _float(off_m.get("travel_dist")),
        }
    return out


def _transition_rows(transitions: list[dict[str, Any]]) -> dict[int, list[dict[str, float]]]:
    by_map: dict[int, list[dict[str, float]]] = {}
    for row in transitions:
        action = row.get("action_contract") if isinstance(row.get("action_contract"), dict) else {}
        official_idx = action.get("official_action_index")
        executed_idx = action.get("executed_action_index")
        candidate_idx = action.get("candidate_action_index")
        changed = int(official_idx is not None and executed_idx is not None and int(official_idx) != int(executed_idx))
        candidate_changed = int(official_idx is not None and candidate_idx is not None and int(official_idx) != int(candidate_idx))
        distance = _semantic_action_distance(row, int(official_idx) if official_idx is not None else None, int(executed_idx) if executed_idx is not None else None)
        cand_distance = _semantic_action_distance(row, int(official_idx) if official_idx is not None else None, int(candidate_idx) if candidate_idx is not None else None)
        by_map.setdefault(int(row.get("map_index", -1)), []).append(
            {
                "changed": float(changed),
                "candidate_changed": float(candidate_changed),
                "semantic_distance": float(distance),
                "candidate_semantic_distance": float(cand_distance),
            }
        )
    return by_map


def analyze_runner(runner_dir: Path, thresholds: list[float]) -> dict[str, Any]:
    episodes = _read_jsonl(runner_dir / "marvel_a9_residual_p0_runner_episodes.jsonl")
    transitions = _read_jsonl(runner_dir / "marvel_a9_residual_p0_runner_transitions.jsonl")
    deltas = _episode_deltas(episodes)
    by_map = _transition_rows(transitions)
    per_map: list[dict[str, Any]] = []
    for map_index in sorted(deltas):
        rows = by_map.get(map_index, [])
        distances = [_float(row.get("semantic_distance")) for row in rows]
        changed = [_float(row.get("changed")) for row in rows]
        item = dict(deltas[map_index])
        item.update(
            {
                "transition_count": len(rows),
                "changed_rate": _mean(changed),
                "semantic_distance_mean": _mean(distances),
                "semantic_distance_changed_mean": _mean([d for d, c in zip(distances, changed) if c > 0.5]),
                "semantic_distance_p90": sorted(distances)[int(0.9 * (len(distances) - 1))] if distances else 0.0,
            }
        )
        for threshold in thresholds:
            far = [1.0 if c > 0.5 and d > threshold else 0.0 for d, c in zip(distances, changed)]
            item[f"defer_rate_t{threshold:.2f}"] = _mean(far)
            item[f"kept_changed_rate_t{threshold:.2f}"] = max(0.0, item["changed_rate"] - item[f"defer_rate_t{threshold:.2f}"])
        per_map.append(item)

    correlations = {
        "semantic_distance_mean": _corr([_float(row.get("semantic_distance_mean")) for row in per_map], [_float(row.get("explored_delta")) for row in per_map]),
        "semantic_distance_changed_mean": _corr([_float(row.get("semantic_distance_changed_mean")) for row in per_map], [_float(row.get("explored_delta")) for row in per_map]),
        "changed_rate": _corr([_float(row.get("changed_rate")) for row in per_map], [_float(row.get("explored_delta")) for row in per_map]),
    }
    for threshold in thresholds:
        correlations[f"defer_rate_t{threshold:.2f}"] = _corr(
            [_float(row.get(f"defer_rate_t{threshold:.2f}")) for row in per_map],
            [_float(row.get("explored_delta")) for row in per_map],
        )

    threshold_summaries: list[dict[str, Any]] = []
    for threshold in thresholds:
        key = f"defer_rate_t{threshold:.2f}"
        kept_key = f"kept_changed_rate_t{threshold:.2f}"
        failure_maps = [row for row in per_map if _float(row.get("explored_delta")) < -0.05]
        nonfailure_maps = [row for row in per_map if _float(row.get("explored_delta")) >= -0.05]
        threshold_summaries.append(
            {
                "threshold": threshold,
                "mean_defer_rate": _mean([_float(row.get(key)) for row in per_map]),
                "max_defer_rate": max([_float(row.get(key)) for row in per_map], default=0.0),
                "mean_kept_changed_rate": _mean([_float(row.get(kept_key)) for row in per_map]),
                "min_kept_changed_rate": min([_float(row.get(kept_key)) for row in per_map], default=0.0),
                "failure_mean_defer_rate": _mean([_float(row.get(key)) for row in failure_maps]),
                "nonfailure_mean_defer_rate": _mean([_float(row.get(key)) for row in nonfailure_maps]),
                "failure_coverage_count": sum(1 for row in failure_maps if _float(row.get(key)) > 0.0),
                "failure_count": len(failure_maps),
            }
        )

    return {
        "runner_dir": str(runner_dir),
        "episode_count": len(episodes),
        "transition_count": len(transitions),
        "per_map": per_map,
        "failure_maps": [row for row in per_map if _float(row.get("explored_delta")) < -0.05],
        "correlations_with_explored_delta": correlations,
        "threshold_summaries": threshold_summaries,
    }


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# MARVEL A9 Semantic-Deference Analysis",
        "",
        f"Schema: `{payload['schema']}`",
        f"Decision: `{payload['decision']}`",
        "",
        "## Boundary",
        "",
        "This is a replay-only diagnostic. It does not implement deference and does not authorize scale-up.",
        "",
    ]
    for run in payload["runs"]:
        lines.extend(
            [
                "## Run",
                "",
                f"Runner: `{run['runner_dir']}`",
                f"Episodes: `{run['episode_count']}`",
                f"Transitions: `{run['transition_count']}`",
                "",
                "### Threshold Sweep",
                "",
                "| T | Mean defer | Max defer | Kept changed | Min kept changed | Failure defer | Nonfailure defer | Failure coverage |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in run["threshold_summaries"]:
            lines.append(
                "| {t:.2f} | {mean:.3f} | {maxv:.3f} | {kept:.3f} | {minkept:.3f} | {fail:.3f} | {nonfail:.3f} | {cov}/{cnt} |".format(
                    t=_float(row.get("threshold")),
                    mean=_float(row.get("mean_defer_rate")),
                    maxv=_float(row.get("max_defer_rate")),
                    kept=_float(row.get("mean_kept_changed_rate")),
                    minkept=_float(row.get("min_kept_changed_rate")),
                    fail=_float(row.get("failure_mean_defer_rate")),
                    nonfail=_float(row.get("nonfailure_mean_defer_rate")),
                    cov=int(row.get("failure_coverage_count", 0)),
                    cnt=int(row.get("failure_count", 0)),
                )
            )
        lines.extend(["", "### Failure Maps", "", "| Map | File | Explored d | Overlap d | Changed | Dist changed mean | Dist p90 |"])
        lines.append("|---:|---|---:|---:|---:|---:|---:|")
        for row in run["failure_maps"]:
            lines.append(
                "| {map} | `{file}` | {exp:+.4f} | {ov:+.4f} | {chg:.3f} | {dist:.3f} | {p90:.3f} |".format(
                    map=row.get("map_index"),
                    file=row.get("map_file"),
                    exp=_float(row.get("explored_delta")),
                    ov=_float(row.get("overlap_delta")),
                    chg=_float(row.get("changed_rate")),
                    dist=_float(row.get("semantic_distance_changed_mean")),
                    p90=_float(row.get("semantic_distance_p90")),
                )
            )
        lines.extend(["", "### Correlations", "", "```text"])
        for key, value in sorted((run.get("correlations_with_explored_delta") or {}).items()):
            lines.append(f"{key} = {_float(value):+.4f}")
        lines.extend(["```", ""])
    lines.extend(["## Interpretation", "", payload.get("interpretation", ""), ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner-dir", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.15, 0.20, 0.25, 0.30, 0.35, 0.40])
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    runs = [analyze_runner(_resolve(path), [float(x) for x in args.thresholds]) for path in args.runner_dir]
    # Conservative adoption rule: a threshold is promising only if it covers all
    # failure maps, keeps mean changed >= 0.25, and does not defer more on
    # nonfailure maps than failure maps in every run.
    promising: list[dict[str, Any]] = []
    for threshold in [float(x) for x in args.thresholds]:
        ok = True
        rows: list[dict[str, Any]] = []
        for run in runs:
            summary = next((row for row in run["threshold_summaries"] if abs(float(row["threshold"]) - threshold) < 1.0e-9), None)
            if not summary:
                ok = False
                continue
            rows.append(summary)
            if int(summary["failure_coverage_count"]) < int(summary["failure_count"]):
                ok = False
            if _float(summary["mean_kept_changed_rate"]) < 0.25:
                ok = False
            if _float(summary["failure_mean_defer_rate"]) <= _float(summary["nonfailure_mean_defer_rate"]):
                ok = False
        if ok:
            promising.append({"threshold": threshold, "summaries": rows})
    decision = "semantic_deference_promising_for_smoke" if promising else "semantic_deference_not_supported_offline"
    interpretation = (
        "Adopt only if a threshold covers all known failure maps while preserving non-inert changed rate. "
        "If no threshold passes that replay diagnostic, do not implement the deference rule as an online fallback."
    )
    payload = {
        "schema": SCHEMA,
        "decision": decision,
        "runner_dirs": [str(_resolve(path)) for path in args.runner_dir],
        "thresholds": [float(x) for x in args.thresholds],
        "promising_thresholds": promising,
        "runs": runs,
        "interpretation": interpretation,
    }
    write_json(output_dir / "marvel_a9_semantic_deference_analysis.json", payload)
    _write_markdown(output_dir / "marvel_a9_semantic_deference_analysis.md", payload)
    print(json.dumps({"decision": decision, "promising_threshold_count": len(promising), "output_dir": str(output_dir)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
