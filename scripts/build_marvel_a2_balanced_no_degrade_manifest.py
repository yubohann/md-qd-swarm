"""Build a balanced A2/C1 no-degrade episode manifest for diagnostics.

The manifest pairs each no-degrade negative episode with a similar positive
episode. It is a diagnostic dataset only; it does not unlock SAC or paper
claims by itself.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from mdqd.io import read_jsonl, write_json


SCHEMA = "md_qd_swarm_marvel_a2_balanced_no_degrade_manifest_v1"


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transition-index", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--val-pair-modulo", type=int, default=5)
    parser.add_argument("--val-pair-remainder", type=int, default=4)
    return parser


def _float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _episode_key(row: dict[str, Any]) -> tuple[Any, ...]:
    key = row.get("episode_key")
    if isinstance(key, list):
        return tuple(key)
    if isinstance(key, tuple):
        return key
    return (
        row.get("route"),
        row.get("policy_id"),
        row.get("candidate_id"),
        row.get("map_index"),
        row.get("seed"),
    )


def _episode_rows(index_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    episodes: dict[tuple[Any, ...], dict[str, Any]] = {}
    transition_indices: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    for row in index_rows:
        key = _episode_key(row)
        transition_indices[key].append(int(row.get("transition_index", -1)))
        if key not in episodes:
            episodes[key] = dict(row)
    out: list[dict[str, Any]] = []
    for key, row in episodes.items():
        row = dict(row)
        row["episode_key"] = list(key)
        row["transition_indices"] = sorted(idx for idx in transition_indices[key] if idx >= 0)
        row["transition_count_indexed"] = len(row["transition_indices"])
        out.append(row)
    return out


def _desc_distance(left: dict[str, Any], right: dict[str, Any]) -> float:
    a = left.get("descriptor_prime") or []
    b = right.get("descriptor_prime") or []
    width = min(len(a), len(b))
    if width <= 0:
        return 0.0
    return math.sqrt(sum((_float(a[idx]) - _float(b[idx])) ** 2 for idx in range(width)))


def _match_cost(negative: dict[str, Any], positive: dict[str, Any]) -> float:
    cost = 0.0
    cost += 0.0 if negative.get("map_index") == positive.get("map_index") else 3.0
    cost += 0.0 if negative.get("candidate_id") == positive.get("candidate_id") else 1.0
    cost += 0.0 if negative.get("target_cell") == positive.get("target_cell") else 0.5
    cost += _desc_distance(negative, positive)
    cost += min(2.0, abs(_float(negative.get("landing_l2")) - _float(positive.get("landing_l2"))))
    return cost


def _compact_episode(row: dict[str, Any], *, pair_id: int, role: str, split: str, match_cost: float) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "pair_id": pair_id,
        "role": role,
        "split": split,
        "match_cost": match_cost,
        "episode_key": row.get("episode_key"),
        "route": row.get("route"),
        "policy_id": row.get("policy_id"),
        "candidate_id": row.get("candidate_id"),
        "map_index": row.get("map_index"),
        "seed": row.get("seed"),
        "target_cell": row.get("target_cell"),
        "realized_cell": row.get("realized_cell"),
        "descriptor_prime": row.get("descriptor_prime"),
        "no_degrade_label": bool(row.get("no_degrade_label")),
        "explored_guard": bool(row.get("explored_guard")),
        "success_guard": bool(row.get("success_guard")),
        "travel_guard": bool(row.get("travel_guard")),
        "overlap_guard": bool(row.get("overlap_guard")),
        "quality_delta": _float(row.get("quality_delta")),
        "explored_delta": _float(row.get("explored_delta")),
        "success_delta": _float(row.get("success_delta")),
        "overlap_delta": _float(row.get("overlap_delta")),
        "travel_ratio": _float(row.get("travel_ratio"), 1.0),
        "landing_l2": _float(row.get("landing_l2")),
        "official_quality": _float(row.get("official_quality")),
        "transition_count_indexed": int(row.get("transition_count_indexed", 0)),
        "transition_indices": row.get("transition_indices") or [],
    }


def main() -> int:
    args = build_argparser().parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    index_path = Path(args.transition_index).resolve()
    index_rows = list(read_jsonl(index_path))
    episodes = _episode_rows(index_rows)
    positives = [row for row in episodes if row.get("no_degrade_label")]
    negatives = [row for row in episodes if not row.get("no_degrade_label")]
    positives_available = list(positives)
    pairs: list[tuple[dict[str, Any], dict[str, Any], float]] = []
    negatives_sorted = sorted(
        negatives,
        key=lambda row: (
            str(row.get("map_index")),
            str(row.get("candidate_id")),
            _float(row.get("quality_delta")),
        ),
    )
    for negative in negatives_sorted:
        if not positives_available:
            break
        best_idx = min(range(len(positives_available)), key=lambda idx: _match_cost(negative, positives_available[idx]))
        positive = positives_available.pop(best_idx)
        pairs.append((negative, positive, _match_cost(negative, positive)))

    manifest_rows: list[dict[str, Any]] = []
    for pair_id, (negative, positive, cost) in enumerate(pairs):
        split = "val" if pair_id % int(args.val_pair_modulo) == int(args.val_pair_remainder) else "train"
        manifest_rows.append(_compact_episode(negative, pair_id=pair_id, role="negative", split=split, match_cost=cost))
        manifest_rows.append(_compact_episode(positive, pair_id=pair_id, role="positive", split=split, match_cost=cost))

    manifest_path = output_dir / "marvel_a2_balanced_no_degrade_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for row in manifest_rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    same_map = sum(1 for neg, pos, _ in pairs if neg.get("map_index") == pos.get("map_index"))
    same_candidate = sum(1 for neg, pos, _ in pairs if neg.get("candidate_id") == pos.get("candidate_id"))
    same_target_cell = sum(1 for neg, pos, _ in pairs if neg.get("target_cell") == pos.get("target_cell"))
    train_pairs = sum(1 for pair_id in range(len(pairs)) if pair_id % int(args.val_pair_modulo) != int(args.val_pair_remainder))
    val_pairs = len(pairs) - train_pairs
    report = {
        "schema": SCHEMA,
        "transition_index": str(index_path),
        "output_dir": str(output_dir),
        "manifest_path": str(manifest_path),
        "episode_count": len(episodes),
        "positive_episode_count": len(positives),
        "negative_episode_count": len(negatives),
        "pair_count": len(pairs),
        "train_pair_count": train_pairs,
        "val_pair_count": val_pairs,
        "same_map_pairs": same_map,
        "same_candidate_pairs": same_candidate,
        "same_target_cell_pairs": same_target_cell,
        "mean_match_cost": sum(cost for _, _, cost in pairs) / max(1, len(pairs)),
        "decision": {
            "diagnostic_only": True,
            "allow_sac": False,
            "allow_budget_scaleup": False,
        },
    }
    write_json(output_dir / "marvel_a2_balanced_no_degrade_manifest_report.json", report)

    md_lines = [
        "# MARVEL A2/C1 Balanced No-Degrade Manifest",
        "",
        f"Transition index: `{index_path}`",
        f"Manifest: `{manifest_path}`",
        "",
        "## Summary",
        "",
        f"- episodes: `{len(episodes)}`",
        f"- positive episodes: `{len(positives)}`",
        f"- negative episodes: `{len(negatives)}`",
        f"- matched pairs: `{len(pairs)}`",
        f"- train / val pairs: `{train_pairs}` / `{val_pairs}`",
        f"- same-map pairs: `{same_map}`",
        f"- same-candidate pairs: `{same_candidate}`",
        f"- same-target-cell pairs: `{same_target_cell}`",
        f"- mean match cost: `{report['mean_match_cost']:.4f}`",
        "",
        "## Boundary",
        "",
        "- This manifest is diagnostic only.",
        "- It does not unlock full SAC.",
        "- It does not satisfy MARVEL P0 official alignment.",
        "- It exists to test whether transition-only features can separate matched no-degrade positives and negatives.",
        "",
    ]
    (output_dir / "marvel_a2_balanced_no_degrade_manifest.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
