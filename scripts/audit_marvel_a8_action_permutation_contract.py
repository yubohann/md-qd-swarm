"""Audit whether A8 rotated MARVEL replay supports a stable action permutation.

The previous A8 audit checked same-index logits and per-transition semantic
matching. This contract audit asks a stricter question: can those local matches
be collapsed into a stable, nearly bijective

    original_action_index -> rotated_action_index

mapping that is good enough to support a rotation/action-equivariance claim?

This script is diagnostic-only. It does not run MARVEL rollouts and does not
authorize scale-up.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from mdqd.io import write_json


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_marvel_a8_action_permutation_contract_v1"


def _resolve(path: str | Path) -> Path:
    item = Path(path)
    return item if item.is_absolute() else ROOT / item


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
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


def _mean(values: list[float]) -> float | None:
    return float(mean(values)) if values else None


def _key(row: dict[str, Any]) -> tuple[int, int, int]:
    return (
        int(row.get("step_index", -1)),
        int(row.get("agent_id", -1)),
        int(row.get("call_index", -1)),
    )


def _valid_actions(semantics: dict[str, Any]) -> list[dict[str, Any]]:
    actions = semantics.get("actions") if isinstance(semantics.get("actions"), list) else []
    return [action for action in actions if isinstance(action, dict) and bool(action.get("valid"))]


def _bins(action: dict[str, Any], *, shift: int = 0, n_bins: int = 0) -> set[int]:
    values = action.get("heading_bins") if isinstance(action.get("heading_bins"), list) else []
    if n_bins <= 0:
        return {int(item) for item in values}
    return {int((int(item) + int(shift)) % int(n_bins)) for item in values}


def _xy(action: dict[str, Any]) -> tuple[float, float] | None:
    xy = action.get("neighbor_relative_xy_norm")
    if not (isinstance(xy, list) and len(xy) >= 2):
        return None
    return (_float(xy[0]), _float(xy[1]))


def _rotate_xy(xy: tuple[float, float], degrees: float, convention: str) -> tuple[float, float]:
    theta = math.radians(float(degrees) if convention == "ccw" else -float(degrees))
    c = math.cos(theta)
    s = math.sin(theta)
    x, y = xy
    return (c * x - s * y, s * x + c * y)


def _xy_distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.sqrt((float(a[0]) - float(b[0])) ** 2 + (float(a[1]) - float(b[1])) ** 2)


def _logp_l1(orig: dict[str, Any], rot: dict[str, Any], mapping: dict[int, int], name: str) -> float | None:
    o = ((orig.get("logit_contract") or {}).get(name)) or []
    r = ((rot.get("logit_contract") or {}).get(name)) or []
    if not (isinstance(o, list) and isinstance(r, list) and mapping):
        return None
    values: list[float] = []
    for i, j in mapping.items():
        if 0 <= int(i) < len(o) and 0 <= int(j) < len(r):
            oi = _float(o[int(i)])
            rj = _float(r[int(j)])
            if abs(oi) < 1.0e7 and abs(rj) < 1.0e7:
                values.append(abs(oi - rj))
    return float(sum(values) / len(values)) if values else None


def _infer_mapping(
    orig_sem: dict[str, Any],
    rot_sem: dict[str, Any],
    metadata: dict[str, Any],
    *,
    mode: str,
) -> tuple[dict[int, int], list[float], list[float]]:
    orig_actions = _valid_actions(orig_sem)
    rot_actions = _valid_actions(rot_sem)
    n_bins = int(rot_sem.get("num_heading_bins") or orig_sem.get("num_heading_bins") or 0)
    if not orig_actions or not rot_actions or n_bins <= 0:
        return {}, [], []
    degrees = _float(metadata.get("rotation_degrees"), 0.0)
    shift = int(round(degrees / 360.0 * n_bins)) % n_bins
    use_xy = mode.startswith("waypoint_heading_")
    convention = "ccw" if mode.endswith("ccw") else "cw"

    mapping: dict[int, int] = {}
    ious: list[float] = []
    xy_distances: list[float] = []
    used_targets: set[int] = set()
    for orig_action in orig_actions:
        orig_index = int(orig_action.get("action_index", -1))
        shifted_bins = _bins(orig_action, shift=shift, n_bins=n_bins)
        if not shifted_bins:
            continue
        best_score: tuple[float, float, float, float, float] | None = None
        best_target = -1
        best_iou = 0.0
        best_xy_dist = 999.0
        for rot_action in rot_actions:
            rot_index = int(rot_action.get("action_index", -1))
            rot_bins = _bins(rot_action, n_bins=n_bins)
            if not rot_bins:
                continue
            union = shifted_bins | rot_bins
            iou = len(shifted_bins & rot_bins) / max(1, len(union))
            xy_score = 0.0
            xy_dist = 0.0
            if use_xy:
                orig_xy = _xy(orig_action)
                rot_xy = _xy(rot_action)
                if orig_xy is None or rot_xy is None:
                    xy_dist = 999.0
                else:
                    xy_dist = _xy_distance(_rotate_xy(orig_xy, degrees, convention), rot_xy)
                xy_score = -xy_dist
            rank_penalty = -abs(
                int(orig_action.get("heading_candidate_rank", 0))
                - int(rot_action.get("heading_candidate_rank", 0))
            )
            reuse_penalty = -1.0 if rot_index in used_targets else 0.0
            score = (float(iou), float(xy_score), float(rank_penalty), float(reuse_penalty), -float(rot_index))
            if best_score is None or score > best_score:
                best_score = score
                best_target = rot_index
                best_iou = float(iou)
                best_xy_dist = float(xy_dist)
        if best_target >= 0:
            mapping[orig_index] = best_target
            used_targets.add(best_target)
            ious.append(best_iou)
            if use_xy:
                xy_distances.append(best_xy_dist)
    return mapping, ious, xy_distances


def _majority_table(observed: dict[int, list[int]]) -> dict[int, int]:
    table: dict[int, int] = {}
    for src, targets in observed.items():
        if targets:
            table[int(src)] = int(Counter(targets).most_common(1)[0][0])
    return table


def _aggregate_strategy(
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    *,
    mode: str,
) -> dict[str, Any]:
    observed: dict[int, list[int]] = defaultdict(list)
    ious: list[float] = []
    xy_distances: list[float] = []
    local_exec_agreement: list[float] = []
    local_official_l1: list[float] = []
    local_candidate_l1: list[float] = []
    local_mapping_sizes: list[float] = []
    duplicate_target_rates: list[float] = []

    for orig, rot in pairs:
        orig_sem = orig.get("action_semantics_contract") if isinstance(orig.get("action_semantics_contract"), dict) else {}
        rot_sem = rot.get("action_semantics_contract") if isinstance(rot.get("action_semantics_contract"), dict) else {}
        metadata = rot.get("map_metadata") if isinstance(rot.get("map_metadata"), dict) else {}
        if not (orig_sem.get("available") and rot_sem.get("available")):
            continue
        mapping, local_ious, local_xy = _infer_mapping(orig_sem, rot_sem, metadata, mode=mode)
        if not mapping:
            continue
        for src, target in mapping.items():
            observed[int(src)].append(int(target))
        ious.extend(local_ious)
        xy_distances.extend(local_xy)
        local_mapping_sizes.append(float(len(mapping)))
        duplicate_target_rates.append(1.0 - len(set(mapping.values())) / max(1, len(mapping)))
        oa = orig.get("action_contract") or {}
        ra = rot.get("action_contract") or {}
        src_exec = int(oa.get("executed_action_index", -1))
        rot_exec = int(ra.get("executed_action_index", -2))
        if src_exec in mapping:
            local_exec_agreement.append(1.0 if int(mapping[src_exec]) == rot_exec else 0.0)
        official_l1 = _logp_l1(orig, rot, mapping, "official_logp_prefix")
        candidate_l1 = _logp_l1(orig, rot, mapping, "candidate_logp_prefix")
        if official_l1 is not None:
            local_official_l1.append(float(official_l1))
        if candidate_l1 is not None:
            local_candidate_l1.append(float(candidate_l1))

    majority = _majority_table(observed)
    stability_by_action: dict[str, Any] = {}
    weighted_hits = 0
    weighted_total = 0
    conflicting_actions = 0
    for src, targets in sorted(observed.items()):
        counts = Counter(targets)
        target, count = counts.most_common(1)[0]
        total = len(targets)
        weighted_hits += int(count)
        weighted_total += int(total)
        if len(counts) > 1:
            conflicting_actions += 1
        stability_by_action[str(src)] = {
            "samples": total,
            "majority_target": int(target),
            "majority_fraction": float(count / max(1, total)),
            "unique_targets": len(counts),
            "target_counts": {str(k): int(v) for k, v in sorted(counts.items())},
        }

    target_counts = Counter(majority.values())
    global_mapping = {str(k): int(v) for k, v in sorted(majority.items())}
    global_is_bijective = bool(majority) and len(set(majority.values())) == len(majority)
    global_duplicate_target_count = sum(1 for value in target_counts.values() if value > 1)
    global_exec_agreement: list[float] = []
    for orig, rot in pairs:
        oa = orig.get("action_contract") or {}
        ra = rot.get("action_contract") or {}
        src_exec = int(oa.get("executed_action_index", -1))
        rot_exec = int(ra.get("executed_action_index", -2))
        if src_exec in majority:
            global_exec_agreement.append(1.0 if int(majority[src_exec]) == rot_exec else 0.0)

    global_stability = weighted_hits / max(1, weighted_total)
    conflict_rate = conflicting_actions / max(1, len(observed))
    ready = bool(
        len(pairs) >= 64
        and global_is_bijective
        and global_stability >= 0.95
        and (_mean(local_exec_agreement) or 0.0) >= 0.80
        and (_mean(global_exec_agreement) or 0.0) >= 0.80
        and conflict_rate <= 0.05
    )
    return {
        "mode": mode,
        "matched_transition_count": len(pairs),
        "mapped_source_action_count": len(observed),
        "global_mapping": global_mapping,
        "global_mapping_is_bijective": global_is_bijective,
        "global_duplicate_target_count": global_duplicate_target_count,
        "global_mapping_weighted_stability": global_stability,
        "conflicting_source_action_count": conflicting_actions,
        "conflicting_source_action_rate": conflict_rate,
        "mean_local_mapping_size": _mean(local_mapping_sizes),
        "mean_local_duplicate_target_rate": _mean(duplicate_target_rates),
        "mean_heading_iou": _mean(ious),
        "mean_waypoint_xy_distance": _mean(xy_distances),
        "local_executed_action_agreement": _mean(local_exec_agreement),
        "global_majority_executed_action_agreement": _mean(global_exec_agreement),
        "mean_official_logp_l1_local_permutation": _mean(local_official_l1),
        "mean_candidate_logp_l1_local_permutation": _mean(local_candidate_l1),
        "stability_by_action": stability_by_action,
        "ready_for_action_permutation_claim": ready,
        "blockers": []
        if ready
        else [
            "global_action_mapping_not_stable_or_not_bijective",
            "executed_action_agreement_below_gate",
            "tiny_one_source_smoke_not_whole_source_holdout",
        ],
    }


def build_report(original_dir: Path, rotated_dir: Path) -> dict[str, Any]:
    original_rows = _read_jsonl(original_dir / "marvel_abc_replay_transitions.jsonl")
    rotated_rows = _read_jsonl(rotated_dir / "marvel_abc_replay_transitions.jsonl")
    rotated_by_key = {_key(row): row for row in rotated_rows}
    pairs = [(row, rotated_by_key[_key(row)]) for row in original_rows if _key(row) in rotated_by_key]
    strategy_audits = {
        mode: _aggregate_strategy(pairs, mode=mode)
        for mode in ("heading_only", "waypoint_heading_ccw", "waypoint_heading_cw")
    }
    best_mode = max(
        strategy_audits,
        key=lambda mode: (
            strategy_audits[mode].get("global_mapping_weighted_stability") or 0.0,
            strategy_audits[mode].get("local_executed_action_agreement") or 0.0,
            strategy_audits[mode].get("global_majority_executed_action_agreement") or 0.0,
        ),
    )
    ready = any(bool(audit.get("ready_for_action_permutation_claim")) for audit in strategy_audits.values())
    blockers = sorted(
        {
            blocker
            for audit in strategy_audits.values()
            for blocker in audit.get("blockers", [])
        }
    )
    if not ready:
        blockers.append("no_candidate_strategy_passed_action_permutation_contract")
    return {
        "schema": SCHEMA,
        "original_dir": str(original_dir),
        "rotated_dir": str(rotated_dir),
        "matched_transition_count": len(pairs),
        "strategy_audits": strategy_audits,
        "best_mode_by_stability": best_mode,
        "ready_for_action_permutation_claim": ready,
        "ready_for_equivariance_claim": False,
        "ready_for_official_scaleup": False,
        "decision": "a8_action_permutation_contract_passed_tiny_only"
        if ready
        else "a8_action_permutation_contract_failed",
        "blockers": blockers,
        "boundary": (
            "This audit checks whether replay action semantics imply a stable "
            "original-to-rotated action-index permutation. It does not pass P0, "
            "does not run a whole-source holdout, and does not authorize b80/b120/b160."
        ),
    }


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# MARVEL A8 Action Permutation Contract Audit",
        "",
        f"Decision: `{report['decision']}`",
        f"Matched transitions: `{report['matched_transition_count']}`",
        f"Best mode by stability: `{report['best_mode_by_stability']}`",
        f"Ready for action permutation claim: `{report['ready_for_action_permutation_claim']}`",
        f"Ready for equivariance claim: `{report['ready_for_equivariance_claim']}`",
        f"Ready for official scale-up: `{report['ready_for_official_scaleup']}`",
        "",
        "| Mode | Source actions | Bijective | Stability | Local exec agreement | Global exec agreement | Conflicts | Mean heading IoU | Mean xy dist |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, audit in report.get("strategy_audits", {}).items():
        lines.append(
            "| "
            f"{mode} | "
            f"{audit['mapped_source_action_count']} | "
            f"{audit['global_mapping_is_bijective']} | "
            f"{_float(audit.get('global_mapping_weighted_stability')):.4f} | "
            f"{_float(audit.get('local_executed_action_agreement')):.4f} | "
            f"{_float(audit.get('global_majority_executed_action_agreement')):.4f} | "
            f"{audit['conflicting_source_action_count']} | "
            f"{_float(audit.get('mean_heading_iou')):.4f} | "
            f"{_float(audit.get('mean_waypoint_xy_distance')):.4f} |"
        )
    lines.extend(["", "## Blockers", ""])
    for blocker in report.get("blockers", []):
        lines.append(f"- `{blocker}`")
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            str(report.get("boundary", "")),
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_outputs(report: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "marvel_a8_action_permutation_contract.json", report)
    _write_markdown(output_dir / "marvel_a8_action_permutation_contract.md", report)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-dir", required=True)
    parser.add_argument("--rotated-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    report = build_report(_resolve(args.original_dir), _resolve(args.rotated_dir))
    output_dir = _resolve(args.output_dir)
    write_outputs(report, output_dir)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "decision": report["decision"],
                "best_mode_by_stability": report["best_mode_by_stability"],
                "ready_for_action_permutation_claim": report["ready_for_action_permutation_claim"],
                "ready_for_official_scaleup": report["ready_for_official_scaleup"],
                "blockers": report["blockers"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
