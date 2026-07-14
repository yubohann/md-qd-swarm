"""Build transition-level A2/C1 no-degrade labels from A1 official replay.

The A1 large replay contains transition-level observations/logits for
`A_descriptor_residual_collection` and episode-level official checkpoint rows
for the same candidate/map pairs. This script joins them and assigns each
transition an episode-level no-degrade label relative to the official
checkpoint under the same short-horizon A1 protocol.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from mdqd.io import read_jsonl, write_json
from method.marvel_descriptor_replay import descriptor_landing_error, replay_episode_key, write_jsonl


SCHEMA = "md_qd_swarm_marvel_a2_transition_no_degrade_index_v1"


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transition-replay", required=True)
    parser.add_argument("--episode-replay", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--candidate-route", default="A_descriptor_residual_collection")
    parser.add_argument("--official-route", default="A_eval_official_checkpoint")
    parser.add_argument("--explored-absolute-margin", type=float, default=0.05)
    parser.add_argument("--travel-ratio-margin", type=float, default=1.25)
    parser.add_argument("--overlap-absolute-margin", type=float, default=0.08)
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _metrics(row: dict[str, Any]) -> dict[str, Any]:
    metrics = row.get("official_metrics") or {}
    overlap = metrics.get("mean_overlap_ratio", metrics.get("overlap_ratio_mean", metrics.get("overlap_ratio", 0.0)))
    return {
        "explored_rate": _float(metrics.get("explored_rate")),
        "success_rate": 1.0 if bool(metrics.get("success_rate", False)) else 0.0,
        "travel_dist": _float(metrics.get("travel_dist")),
        "overlap_ratio_mean": _float(overlap),
        "official_quality": _float(row.get("official_quality")),
    }


def _label(candidate: dict[str, Any], official: dict[str, Any], *, explored_margin: float, travel_ratio: float, overlap_margin: float) -> dict[str, Any]:
    cand = _metrics(candidate)
    off = _metrics(official)
    off_travel = max(1.0, off["travel_dist"])
    explored_guard = cand["explored_rate"] >= off["explored_rate"] - float(explored_margin)
    success_guard = cand["success_rate"] >= off["success_rate"]
    travel_guard = cand["travel_dist"] <= off_travel * float(travel_ratio)
    overlap_guard = cand["overlap_ratio_mean"] <= off["overlap_ratio_mean"] + float(overlap_margin)
    quality_delta = cand["official_quality"] - off["official_quality"]
    return {
        "no_degrade_label": bool(explored_guard and success_guard and travel_guard and overlap_guard),
        "explored_guard": bool(explored_guard),
        "success_guard": bool(success_guard),
        "travel_guard": bool(travel_guard),
        "overlap_guard": bool(overlap_guard),
        "explored_delta": float(cand["explored_rate"] - off["explored_rate"]),
        "success_delta": float(cand["success_rate"] - off["success_rate"]),
        "travel_ratio": float(cand["travel_dist"] / off_travel),
        "overlap_delta": float(cand["overlap_ratio_mean"] - off["overlap_ratio_mean"]),
        "quality_delta": float(quality_delta),
        "candidate_metrics": cand,
        "official_checkpoint_metrics": off,
    }


def _official_key(row: dict[str, Any]) -> tuple[str, int]:
    return (str(row.get("candidate_id", "")), int(row.get("map_index", -1)))


def _summarize(index_rows: list[dict[str, Any]]) -> dict[str, Any]:
    route_counts = Counter(str(row.get("route", "")) for row in index_rows)
    labels = [1.0 if row.get("no_degrade_label") else 0.0 for row in index_rows]
    explored = [1.0 if row.get("explored_guard") else 0.0 for row in index_rows]
    success = [1.0 if row.get("success_guard") else 0.0 for row in index_rows]
    quality_delta = [_float(row.get("quality_delta")) for row in index_rows]
    landing = [_float(row.get("landing_l2")) for row in index_rows]
    cells = [str(row.get("realized_cell", "")) for row in index_rows]
    return {
        "indexed_transition_count": len(index_rows),
        "route_counts": dict(route_counts),
        "candidate_count": len({str(row.get("candidate_id", "")) for row in index_rows}),
        "episode_count": len({tuple(row.get("episode_key", [])) for row in index_rows}),
        "realized_cell_count": len(set(cells)),
        "no_degrade_positive_rate": sum(labels) / max(1, len(labels)),
        "explored_guard_positive_rate": sum(explored) / max(1, len(explored)),
        "success_guard_positive_rate": sum(success) / max(1, len(success)),
        "quality_delta_mean": sum(quality_delta) / max(1, len(quality_delta)),
        "landing_l2_mean": sum(landing) / max(1, len(landing)),
        "most_common_realized_cells": Counter(cells).most_common(12),
    }


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    summary = report["summary"]
    lines = [
        "# MARVEL A2/C1 Transition No-Degrade Index",
        "",
        f"Transition replay: `{report['transition_replay']}`",
        f"Episode replay: `{report['episode_replay']}`",
        f"Index path: `{report['index_path']}`",
        "",
        "## Summary",
        "",
        f"- Indexed transitions: `{summary['indexed_transition_count']}`",
        f"- Episodes: `{summary['episode_count']}`",
        f"- Candidates: `{summary['candidate_count']}`",
        f"- Realized cells: `{summary['realized_cell_count']}`",
        f"- No-degrade positive rate: `{summary['no_degrade_positive_rate']}`",
        f"- Explored guard positive rate: `{summary['explored_guard_positive_rate']}`",
        f"- Success guard positive rate: `{summary['success_guard_positive_rate']}`",
        f"- Quality delta mean: `{summary['quality_delta_mean']}`",
        f"- Landing L2 mean: `{summary['landing_l2_mean']}`",
        "",
        "## Boundary",
        "",
        "- Labels are episode-level and inherited by transitions.",
        "- This is short-horizon A1 replay, not the full P0 100-map official benchmark.",
        "- Full SAC remains blocked until a transition-level ranker/critic beats baselines.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    transition_replay = Path(args.transition_replay)
    if not transition_replay.is_absolute():
        transition_replay = root / transition_replay
    episode_replay = Path(args.episode_replay)
    if not episode_replay.is_absolute():
        episode_replay = root / episode_replay
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    transition_rows = read_jsonl(transition_replay)
    episode_rows = read_jsonl(episode_replay)
    official_by_pair = {
        _official_key(row): row
        for row in episode_rows
        if str(row.get("route", "")) == str(args.official_route)
    }
    candidate_by_episode = {
        replay_episode_key(row): row
        for row in episode_rows
        if str(row.get("route", "")) == str(args.candidate_route)
    }
    index_rows: list[dict[str, Any]] = []
    missing_episode = 0
    missing_official = 0
    for index, transition in enumerate(transition_rows):
        if str(transition.get("route", "")) != str(args.candidate_route):
            continue
        episode = candidate_by_episode.get(replay_episode_key(transition))
        if episode is None:
            missing_episode += 1
            continue
        official = official_by_pair.get(_official_key(episode))
        if official is None:
            missing_official += 1
            continue
        landing = descriptor_landing_error(episode)
        label = _label(
            episode,
            official,
            explored_margin=float(args.explored_absolute_margin),
            travel_ratio=float(args.travel_ratio_margin),
            overlap_margin=float(args.overlap_absolute_margin),
        )
        index_rows.append(
            {
                "schema": SCHEMA,
                "transition_index": int(index),
                "episode_key": list(replay_episode_key(transition)),
                "route": str(transition.get("route", "")),
                "policy_id": str(transition.get("policy_id", "")),
                "candidate_id": str(transition.get("candidate_id", "")),
                "map_index": int(transition.get("map_index", -1)),
                "seed": transition.get("seed"),
                "step_index": transition.get("step_index"),
                "agent_id": transition.get("agent_id"),
                "descriptor_prime": transition.get("descriptor_prime"),
                "descriptor_prime_source": transition.get("descriptor_prime_source"),
                "target_cell": landing.get("target_cell"),
                "realized_cell": landing.get("realized_cell"),
                "exact_cell_hit": bool(landing.get("exact_cell_hit")),
                "adjacent_cell_hit": bool(landing.get("adjacent_cell_hit")),
                "landing_l2": float(landing.get("l2", 0.0)),
                "official_quality": float(episode.get("official_quality", 0.0)),
                **{key: value for key, value in label.items() if key not in {"candidate_metrics", "official_checkpoint_metrics"}},
                "candidate_metrics": label["candidate_metrics"],
                "official_checkpoint_metrics": label["official_checkpoint_metrics"],
            }
        )
    index_path = output_dir / "marvel_a2_transition_no_degrade_index.jsonl"
    write_jsonl(index_path, index_rows)
    report = {
        "schema": "md_qd_swarm_marvel_a2_transition_no_degrade_index_report_v1",
        "transition_replay": str(transition_replay),
        "episode_replay": str(episode_replay),
        "index_path": str(index_path),
        "config": {
            "candidate_route": str(args.candidate_route),
            "official_route": str(args.official_route),
            "explored_absolute_margin": float(args.explored_absolute_margin),
            "travel_ratio_margin": float(args.travel_ratio_margin),
            "overlap_absolute_margin": float(args.overlap_absolute_margin),
        },
        "missing_episode_transitions": int(missing_episode),
        "missing_official_transitions": int(missing_official),
        "summary": _summarize(index_rows),
    }
    write_json(output_dir / "marvel_a2_transition_no_degrade_index_report.json", report)
    _write_markdown(output_dir / "marvel_a2_transition_no_degrade_index_report.md", report)
    print(json.dumps(report["summary"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
