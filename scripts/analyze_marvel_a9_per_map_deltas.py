"""Per-map A9 residual-policy deltas from smoke episode/transition replay."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from mdqd.io import write_json
from scripts.audit_marvel_constrained_safe_action_set import _official_safe_set, _policy_choice_stats


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_marvel_a9_per_map_delta_audit_v1"


def _resolve(path: str | Path) -> Path:
    item = Path(path)
    return item if item.is_absolute() else ROOT / item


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


def _metric(row: dict[str, Any], key: str) -> float:
    metrics = row.get("official_metrics") if isinstance(row.get("official_metrics"), dict) else {}
    return _float(metrics.get(key))


def _quality(row: dict[str, Any]) -> float:
    return _float(row.get("official_quality"))


def _episode_key(row: dict[str, Any]) -> tuple[int, int]:
    return (int(row.get("map_index", -1)), int(row.get("seed", -1)))


def _transition_summary(rows: list[dict[str, Any]], *, top_k: int, logp_margin: float) -> dict[str, Any]:
    safe_exec: list[float] = []
    changed: list[float] = []
    safe_nonofficial: list[float] = []
    for row in rows:
        _topk, safe, _gap = _official_safe_set(row, k=top_k, logp_margin=logp_margin)
        if not safe:
            continue
        choices = _policy_choice_stats(row, safe)
        official_idx = choices.get("official_top")
        executed_idx = choices.get("executed_action")
        safe_exec.append(1.0 if choices.get("executed_in_safe_set") else 0.0)
        changed.append(1.0 if executed_idx is not None and official_idx is not None and executed_idx != official_idx else 0.0)
        safe_nonofficial.append(
            1.0 if choices.get("executed_in_safe_set") and executed_idx is not None and executed_idx != official_idx else 0.0
        )
    return {
        "transition_count": len(rows),
        "safe_exec_rate": _mean(safe_exec),
        "changed_rate": _mean(changed),
        "safe_nonofficial_rate": _mean(safe_nonofficial),
    }


def analyze_run(run_dir: Path, *, top_k: int, logp_margin: float) -> dict[str, Any]:
    episodes = _read_jsonl(run_dir / "marvel_abc_replay_episodes.jsonl")
    transitions = _read_jsonl(run_dir / "marvel_abc_replay_transitions.jsonl")
    official = {
        _episode_key(row): row
        for row in episodes
        if str(row.get("route")) == "A_eval_official_checkpoint"
    }
    residual = {
        _episode_key(row): row
        for row in episodes
        if str(row.get("route")) == "A_eval_descriptor_residual_policy"
    }
    transitions_by_key: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in transitions:
        action_contract = row.get("action_contract") if isinstance(row.get("action_contract"), dict) else {}
        if action_contract.get("executed_action_source") != "descriptor_residual_policy":
            continue
        transitions_by_key[_episode_key(row)].append(row)
    rows: list[dict[str, Any]] = []
    for key in sorted(set(official) & set(residual)):
        off = official[key]
        res = residual[key]
        deltas = {
            "quality_delta": _quality(res) - _quality(off),
            "explored_rate_delta": _metric(res, "explored_rate") - _metric(off, "explored_rate"),
            "success_rate_delta": _metric(res, "success_rate") - _metric(off, "success_rate"),
            "overlap_ratio_delta": _metric(res, "mean_overlap_ratio") - _metric(off, "mean_overlap_ratio"),
            "travel_dist_delta": _metric(res, "travel_dist") - _metric(off, "travel_dist"),
        }
        pareto_strict = bool(
            deltas["quality_delta"] >= 0.0
            and deltas["explored_rate_delta"] >= 0.0
            and deltas["overlap_ratio_delta"] <= 0.0
            and deltas["travel_dist_delta"] <= 0.0
        )
        rows.append(
            {
                "map_index": key[0],
                "seed": key[1],
                "map_file": res.get("map_file"),
                "candidate_id": res.get("candidate_id"),
                "official_quality": _quality(off),
                "residual_quality": _quality(res),
                "official_explored_rate": _metric(off, "explored_rate"),
                "residual_explored_rate": _metric(res, "explored_rate"),
                "official_overlap_ratio": _metric(off, "mean_overlap_ratio"),
                "residual_overlap_ratio": _metric(res, "mean_overlap_ratio"),
                "official_travel_dist": _metric(off, "travel_dist"),
                "residual_travel_dist": _metric(res, "travel_dist"),
                **deltas,
                "pareto_strict_quality_explored_overlap_travel": pareto_strict,
                "transition_summary": _transition_summary(
                    transitions_by_key.get(key, []),
                    top_k=top_k,
                    logp_margin=logp_margin,
                ),
            }
        )
    quality_wins = [row["quality_delta"] >= 0.0 for row in rows]
    explored_wins = [row["explored_rate_delta"] >= 0.0 for row in rows]
    overlap_wins = [row["overlap_ratio_delta"] <= 0.0 for row in rows]
    travel_wins = [row["travel_dist_delta"] <= 0.0 for row in rows]
    pareto_wins = [bool(row["pareto_strict_quality_explored_overlap_travel"]) for row in rows]
    return {
        "schema": SCHEMA,
        "run_dir": str(run_dir),
        "run_name": run_dir.name,
        "top_k": int(top_k),
        "logp_margin": float(logp_margin),
        "map_count": len(rows),
        "mean_quality_delta": _mean([row["quality_delta"] for row in rows]),
        "mean_explored_rate_delta": _mean([row["explored_rate_delta"] for row in rows]),
        "mean_overlap_ratio_delta": _mean([row["overlap_ratio_delta"] for row in rows]),
        "mean_travel_dist_delta": _mean([row["travel_dist_delta"] for row in rows]),
        "quality_win_rate": sum(quality_wins) / max(1, len(quality_wins)),
        "explored_win_rate": sum(explored_wins) / max(1, len(explored_wins)),
        "overlap_win_rate": sum(overlap_wins) / max(1, len(overlap_wins)),
        "travel_win_rate": sum(travel_wins) / max(1, len(travel_wins)),
        "pareto_strict_win_rate": sum(pareto_wins) / max(1, len(pareto_wins)),
        "rows": rows,
        "boundary": "Per-map same-seed smoke audit only; not paper-scale P0 or official success evidence.",
    }


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# MARVEL A9 Per-Map Delta Audit",
        "",
        f"Run: `{payload['run_name']}`",
        f"Map count: `{payload['map_count']}`",
        "",
        "## Aggregate",
        "",
        "```text",
        f"mean_quality_delta = {payload['mean_quality_delta']:.4f}",
        f"mean_explored_rate_delta = {payload['mean_explored_rate_delta']:.4f}",
        f"mean_overlap_ratio_delta = {payload['mean_overlap_ratio_delta']:.4f}",
        f"mean_travel_dist_delta = {payload['mean_travel_dist_delta']:.4f}",
        f"quality_win_rate = {payload['quality_win_rate']:.4f}",
        f"explored_win_rate = {payload['explored_win_rate']:.4f}",
        f"overlap_win_rate = {payload['overlap_win_rate']:.4f}",
        f"travel_win_rate = {payload['travel_win_rate']:.4f}",
        f"pareto_strict_win_rate = {payload['pareto_strict_win_rate']:.4f}",
        "```",
        "",
        "## Per Map",
        "",
        "| Map | File | q delta | explored delta | overlap delta | travel delta | changed | pareto |",
        "|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in payload["rows"]:
        transition = row.get("transition_summary", {})
        lines.append(
            "| {idx} | {file} | {q:.4f} | {explored:.4f} | {overlap:.4f} | {travel:.4f} | {changed:.4f} | {pareto} |".format(
                idx=row["map_index"],
                file=row.get("map_file"),
                q=row["quality_delta"],
                explored=row["explored_rate_delta"],
                overlap=row["overlap_ratio_delta"],
                travel=row["travel_dist_delta"],
                changed=float(transition.get("changed_rate", 0.0)),
                pareto=row["pareto_strict_quality_explored_overlap_travel"],
            )
        )
    lines.extend(["", "## Boundary", "", payload["boundary"], ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output-dir", default="paper_notes/abc_exec_20260626_a9_per_map_delta_audit")
    parser.add_argument("--safe-action-top-k", type=int, default=5)
    parser.add_argument("--safe-action-logp-margin", type=float, default=6.0)
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    run_dir = _resolve(args.run_dir)
    payload = analyze_run(
        run_dir,
        top_k=int(args.safe_action_top_k),
        logp_margin=float(args.safe_action_logp_margin),
    )
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "marvel_a9_per_map_delta_audit.json", payload)
    _write_markdown(output_dir / "marvel_a9_per_map_delta_audit.md", payload)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "map_count": payload["map_count"],
                "mean_quality_delta": payload["mean_quality_delta"],
                "mean_explored_rate_delta": payload["mean_explored_rate_delta"],
                "pareto_strict_win_rate": payload["pareto_strict_win_rate"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
