"""Audit whether A2 no-degrade labels match the executed policy contract."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from mdqd.io import read_jsonl, write_json
from method.marvel_descriptor_replay import replay_episode_key


SCHEMA = "md_qd_swarm_marvel_a2_replay_label_contract_audit_v1"


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transition-replay", required=True)
    parser.add_argument("--episode-replay", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--candidate-route", default="A_descriptor_residual_collection")
    parser.add_argument("--official-route", default="A_eval_official_checkpoint")
    return parser


def _float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _route(row: dict[str, Any]) -> str:
    return str(row.get("route", ""))


def _pair_key(row: dict[str, Any]) -> tuple[str, int]:
    return (str(row.get("candidate_id", "")), int(row.get("map_index", -1)))


def _policy_rows_by_pair(episode_rows: list[dict[str, Any]], route: str) -> dict[tuple[str, int], list[dict[str, Any]]]:
    out: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in episode_rows:
        if _route(row) == route:
            out[_pair_key(row)].append(row)
    return out


def _compact_seed_pairs(candidate_rows: dict[tuple[str, int], list[dict[str, Any]]], official_rows: dict[tuple[str, int], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    for key, rows in sorted(candidate_rows.items()):
        official = official_rows.get(key, [])
        if not official:
            continue
        for candidate in rows:
            nearest = min(official, key=lambda row: abs(int(row.get("seed", -1)) - int(candidate.get("seed", -1))))
            pairs.append(
                {
                    "candidate_id": key[0],
                    "map_index": key[1],
                    "candidate_seed": int(candidate.get("seed", -1)),
                    "official_seed": int(nearest.get("seed", -1)),
                    "seed_delta": int(candidate.get("seed", -1)) - int(nearest.get("seed", -1)),
                    "candidate_policy_id": candidate.get("policy_id"),
                    "official_policy_id": nearest.get("policy_id"),
                    "candidate_quality": _float(candidate.get("official_quality")),
                    "official_quality": _float(nearest.get("official_quality")),
                    "quality_delta": _float(candidate.get("official_quality")) - _float(nearest.get("official_quality")),
                }
            )
    return pairs


def main() -> int:
    args = build_argparser().parse_args()
    transition_replay = Path(args.transition_replay).resolve()
    episode_replay = Path(args.episode_replay).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    transition_rows = read_jsonl(transition_replay)
    episode_rows = read_jsonl(episode_replay)
    candidate_transitions = [row for row in transition_rows if _route(row) == str(args.candidate_route)]
    candidate_episodes = [row for row in episode_rows if _route(row) == str(args.candidate_route)]
    official_episodes = [row for row in episode_rows if _route(row) == str(args.official_route)]

    action_counts = Counter()
    collector_policy_values = Counter()
    executed_sources = Counter()
    for row in candidate_transitions:
        action = row.get("action_contract") or {}
        reward = row.get("reward_components") or {}
        official_action = action.get("official_action_index")
        candidate_action = action.get("candidate_action_index")
        target_action = action.get("target_action_index")
        residual_action = action.get("residual_action_index")
        executed_action = action.get("executed_action_index")
        collector_policy_values[str(reward.get("collector_policy"))] += 1
        executed_sources[str(action.get("executed_action_source", "missing"))] += 1
        action_counts["rows"] += 1
        action_counts["candidate_differs_from_official"] += int(candidate_action is not None and candidate_action != official_action)
        action_counts["target_differs_from_official"] += int(target_action is not None and target_action != official_action)
        action_counts["residual_differs_from_official"] += int(residual_action is not None and residual_action != official_action)
        action_counts["executed_differs_from_official"] += int(executed_action is not None and executed_action != official_action)
        action_counts["residual_present"] += int(residual_action is not None)
        action_counts["target_missing"] += int(target_action is None)

    candidate_by_pair = _policy_rows_by_pair(episode_rows, str(args.candidate_route))
    official_by_pair = _policy_rows_by_pair(episode_rows, str(args.official_route))
    seed_pairs = _compact_seed_pairs(candidate_by_pair, official_by_pair)
    exact_seed_matches = sum(1 for row in seed_pairs if int(row["seed_delta"]) == 0)
    mean_abs_seed_delta = (
        sum(abs(int(row["seed_delta"])) for row in seed_pairs) / max(1, len(seed_pairs))
    )
    source_set = set(executed_sources.keys())
    collection_returns_official = source_set.issubset({"official", "missing"})
    same_seed_pairing_ok = exact_seed_matches == len(seed_pairs) and bool(seed_pairs)
    residual_sources = {"residual", "descriptor_residual", "descriptor_residual_policy"}
    residual_label = bool(source_set & residual_sources)
    valid_executed_policy_label = bool(not collection_returns_official and same_seed_pairing_ok)
    episode_key_counts = Counter(tuple(replay_episode_key(row)) for row in candidate_episodes)
    report = {
        "schema": SCHEMA,
        "transition_replay": str(transition_replay),
        "episode_replay": str(episode_replay),
        "output_dir": str(output_dir),
        "candidate_route": str(args.candidate_route),
        "official_route": str(args.official_route),
        "transition_route_counts": dict(Counter(_route(row) for row in transition_rows)),
        "episode_route_counts": dict(Counter(_route(row) for row in episode_rows)),
        "candidate_transition_rows": len(candidate_transitions),
        "candidate_episode_rows": len(candidate_episodes),
        "official_episode_rows": len(official_episodes),
        "candidate_episode_keys_unique": len(episode_key_counts),
        "candidate_episode_keys_duplicate_count": sum(1 for count in episode_key_counts.values() if count > 1),
        "collector_policy_values": dict(collector_policy_values),
        "executed_action_sources": dict(executed_sources),
        "action_contract": {
            "candidate_differs_from_official_rate": action_counts["candidate_differs_from_official"] / max(1, action_counts["rows"]),
            "target_differs_from_official_rate": action_counts["target_differs_from_official"] / max(1, action_counts["rows"]),
            "residual_differs_from_official_rate": action_counts["residual_differs_from_official"] / max(1, action_counts["rows"]),
            "executed_differs_from_official_rate": action_counts["executed_differs_from_official"] / max(1, action_counts["rows"]),
            "residual_present_rate": action_counts["residual_present"] / max(1, action_counts["rows"]),
            "target_missing_rate": action_counts["target_missing"] / max(1, action_counts["rows"]),
        },
        "seed_pairing": {
            "paired_candidate_episode_count": len(seed_pairs),
            "exact_seed_matches": exact_seed_matches,
            "exact_seed_match_rate": exact_seed_matches / max(1, len(seed_pairs)),
            "mean_abs_seed_delta": mean_abs_seed_delta,
            "seed_delta_counts_top": Counter(str(row["seed_delta"]) for row in seed_pairs).most_common(12),
        },
        "seed_pairs_preview": seed_pairs[:20],
        "contract_failure": {
            "candidate_collection_returns_official_actions": collection_returns_official,
            "same_seed_pairing_ok": same_seed_pairing_ok,
            "valid_executed_policy_no_degrade_label": valid_executed_policy_label,
            "labels_are_not_residual_policy_no_degrade": not residual_label,
            "official_pair_seed_mismatch": not same_seed_pairing_ok,
            "full_sac_guard_invalid_from_this_label": not (valid_executed_policy_label and residual_label),
            "allow_sac": False,
            "allow_budget_scaleup": False,
        },
    }
    write_json(output_dir / "marvel_a2_replay_label_contract_audit.json", report)
    md_lines = [
        "# MARVEL A2/C1 Replay Label Contract Audit",
        "",
        f"Transition replay: `{transition_replay}`",
        f"Episode replay: `{episode_replay}`",
        "",
        "## Route Counts",
        "",
        f"- candidate transition rows: `{len(candidate_transitions)}`",
        f"- candidate episode rows: `{len(candidate_episodes)}`",
        f"- official episode rows: `{len(official_episodes)}`",
        "",
        "## Action Contract",
        "",
        f"- collector_policy values: `{dict(collector_policy_values)}`",
        f"- executed action sources: `{dict(executed_sources)}`",
        f"- candidate action differs from official rate: `{report['action_contract']['candidate_differs_from_official_rate']:.4f}`",
        f"- target action differs from official rate: `{report['action_contract']['target_differs_from_official_rate']:.4f}`",
        f"- residual action differs from official rate: `{report['action_contract']['residual_differs_from_official_rate']:.4f}`",
        f"- executed action differs from official rate: `{report['action_contract']['executed_differs_from_official_rate']:.4f}`",
        f"- residual action present rate: `{report['action_contract']['residual_present_rate']:.4f}`",
        "",
        "## Seed Pairing",
        "",
        f"- paired candidate episodes: `{len(seed_pairs)}`",
        f"- exact seed matches: `{exact_seed_matches}`",
        f"- exact seed match rate: `{report['seed_pairing']['exact_seed_match_rate']:.4f}`",
        f"- mean absolute seed delta: `{mean_abs_seed_delta:.4f}`",
        "",
        "## Decision",
        "",
        "The current A2 no-degrade labels are audited against the executed-policy contract.",
        "",
        "Findings:",
        "",
        f"1. Collection returns official actions: `{collection_returns_official}`.",
        f"2. Same-seed official pairing is OK: `{same_seed_pairing_ok}`.",
        f"3. Valid executed-policy no-degrade label: `{valid_executed_policy_label}`.",
        f"4. Label is residual-policy no-degrade: `{residual_label}`.",
        "",
        "Full residual SAC and b80/b120/b160 scale-up remain blocked unless the label is both valid for the executed policy and generated by an actual residual/SAC policy route.",
        "",
        "Next legal repair: generate a new official-active replay where the executed policy is explicitly one of `official`, `candidate`, `target_blend`, or `residual`, and where the official no-degrade baseline is evaluated on the same map/seed contract.",
        "",
    ]
    (output_dir / "marvel_a2_replay_label_contract_audit.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(json.dumps(report["contract_failure"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
