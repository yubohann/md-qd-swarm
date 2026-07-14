"""Audit whether MARVEL official top-k safe actions contain useful behavior slack.

This is a fast diagnostic for the A-route lever:

    do not push residual logits outside the official safe action region;
    instead, re-rank the official valid top-k action set using desc_prime.

The audit reads replay transitions with official logits, valid action masks,
candidate/target distributions, and action semantics. It measures whether the
official high-probability valid action set already contains meaningful
waypoint/heading/xy diversity. If yes, a constrained safe-action-set selector is
worth implementing before more budget is spent.

This script does not run MARVEL rollouts and does not pass P0.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any

from mdqd.io import write_json


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_marvel_constrained_safe_action_set_audit_v1"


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


def _mean(values: list[float]) -> float:
    return float(mean(values)) if values else 0.0


def _top_index(values: list[float], valid: list[bool]) -> int | None:
    candidates = [(i, _float(value, -1.0e30)) for i, value in enumerate(values) if i < len(valid) and valid[i]]
    if not candidates:
        return None
    return max(candidates, key=lambda item: item[1])[0]


def _official_safe_set(row: dict[str, Any], *, k: int, logp_margin: float) -> tuple[list[int], list[int], float]:
    action_contract = row.get("action_contract") if isinstance(row.get("action_contract"), dict) else {}
    valid_mask = action_contract.get("valid_action_mask")
    logp = ((row.get("logit_contract") or {}).get("official_logp_prefix")) or []
    if not (isinstance(valid_mask, list) and isinstance(logp, list) and valid_mask and logp):
        return [], [], 0.0
    n = min(len(valid_mask), len(logp))
    valid = [bool(valid_mask[i]) and _float(logp[i], -1.0e30) > -1.0e7 for i in range(n)]
    ranked = sorted(
        [i for i in range(n) if valid[i]],
        key=lambda idx: _float(logp[idx], -1.0e30),
        reverse=True,
    )
    if not ranked:
        return [], [], 0.0
    topk = ranked[: max(1, int(k))]
    best = _float(logp[topk[0]], -1.0e30)
    safe = [idx for idx in topk if best - _float(logp[idx], -1.0e30) <= float(logp_margin)]
    if topk[0] not in safe:
        safe.insert(0, topk[0])
    kth_gap = best - _float(logp[topk[-1]], -1.0e30)
    return topk, safe, float(kth_gap)


def _action_by_index(row: dict[str, Any]) -> dict[int, dict[str, Any]]:
    semantics = row.get("action_semantics_contract") if isinstance(row.get("action_semantics_contract"), dict) else {}
    actions = semantics.get("actions") if isinstance(semantics.get("actions"), list) else []
    out: dict[int, dict[str, Any]] = {}
    for action in actions:
        if isinstance(action, dict):
            out[int(action.get("action_index", -1))] = action
    return out


def _xy(action: dict[str, Any]) -> tuple[float, float] | None:
    xy = action.get("neighbor_relative_xy_norm")
    if not (isinstance(xy, list) and len(xy) >= 2):
        return None
    return (_float(xy[0]), _float(xy[1]))


def _pairwise(items: list[Any]) -> list[tuple[Any, Any]]:
    pairs = []
    for i, left in enumerate(items):
        for right in items[i + 1 :]:
            pairs.append((left, right))
    return pairs


def _heading_distance(a: int, b: int, n_bins: int) -> float:
    if n_bins <= 0:
        return 0.0
    raw = abs(int(a) - int(b)) % int(n_bins)
    return float(min(raw, int(n_bins) - raw) / max(1, int(n_bins)))


def _heading_iou_distance(left: dict[str, Any], right: dict[str, Any]) -> float:
    lb = set(int(x) for x in left.get("heading_bins", []) if isinstance(x, int) or str(x).lstrip("-").isdigit())
    rb = set(int(x) for x in right.get("heading_bins", []) if isinstance(x, int) or str(x).lstrip("-").isdigit())
    if not lb or not rb:
        return 0.0
    return float(1.0 - len(lb & rb) / max(1, len(lb | rb)))


def _semantic_metrics(row: dict[str, Any], indices: list[int]) -> dict[str, Any]:
    action_map = _action_by_index(row)
    actions = [action_map[idx] for idx in indices if idx in action_map]
    semantics = row.get("action_semantics_contract") if isinstance(row.get("action_semantics_contract"), dict) else {}
    n_bins = int(semantics.get("num_heading_bins") or 36)
    if not actions:
        return {
            "semantics_available": False,
            "action_count": 0,
            "unique_waypoint_slots": 0,
            "unique_neighbor_nodes": 0,
            "unique_heading_centers": 0,
            "mean_xy_pairwise_distance": 0.0,
            "max_xy_pairwise_distance": 0.0,
            "mean_heading_center_distance": 0.0,
            "max_heading_center_distance": 0.0,
            "mean_heading_iou_distance": 0.0,
            "nontrivial_semantic_diversity": False,
        }
    xy_distances: list[float] = []
    heading_distances: list[float] = []
    heading_iou_distances: list[float] = []
    for left, right in _pairwise(actions):
        lxy = _xy(left)
        rxy = _xy(right)
        if lxy is not None and rxy is not None:
            xy_distances.append(math.sqrt((lxy[0] - rxy[0]) ** 2 + (lxy[1] - rxy[1]) ** 2))
        lc = left.get("heading_center_bin_proxy")
        rc = right.get("heading_center_bin_proxy")
        if lc is not None and rc is not None:
            heading_distances.append(_heading_distance(int(lc), int(rc), n_bins))
        heading_iou_distances.append(_heading_iou_distance(left, right))
    unique_waypoints = {int(action.get("waypoint_slot", -1)) for action in actions}
    unique_nodes = {int(action.get("neighbor_node_index", -1)) for action in actions}
    unique_headings = {int(action.get("heading_center_bin_proxy", -1)) for action in actions}
    max_xy = max(xy_distances) if xy_distances else 0.0
    max_heading = max(heading_distances) if heading_distances else 0.0
    mean_heading_iou = _mean(heading_iou_distances)
    nontrivial = bool(
        len(unique_waypoints) >= 2
        or len(unique_nodes) >= 2
        or max_xy >= 0.035
        or max_heading >= 0.12
        or mean_heading_iou >= 0.35
    )
    return {
        "semantics_available": True,
        "action_count": len(actions),
        "unique_waypoint_slots": len(unique_waypoints),
        "unique_neighbor_nodes": len(unique_nodes),
        "unique_heading_centers": len(unique_headings),
        "mean_xy_pairwise_distance": _mean(xy_distances),
        "max_xy_pairwise_distance": float(max_xy),
        "mean_heading_center_distance": _mean(heading_distances),
        "max_heading_center_distance": float(max_heading),
        "mean_heading_iou_distance": float(mean_heading_iou),
        "nontrivial_semantic_diversity": nontrivial,
    }


def _policy_choice_stats(row: dict[str, Any], safe_indices: list[int]) -> dict[str, Any]:
    action_contract = row.get("action_contract") if isinstance(row.get("action_contract"), dict) else {}
    valid_mask = action_contract.get("valid_action_mask")
    if not isinstance(valid_mask, list):
        valid_mask = []
    valid = [bool(item) for item in valid_mask]
    logit_contract = row.get("logit_contract") if isinstance(row.get("logit_contract"), dict) else {}
    official_logp = logit_contract.get("official_logp_prefix") if isinstance(logit_contract.get("official_logp_prefix"), list) else []
    candidate_logp = logit_contract.get("candidate_logp_prefix") if isinstance(logit_contract.get("candidate_logp_prefix"), list) else []
    residual_logp = logit_contract.get("residual_logp_prefix") if isinstance(logit_contract.get("residual_logp_prefix"), list) else []
    target_prob = logit_contract.get("target_prob_prefix") if isinstance(logit_contract.get("target_prob_prefix"), list) else []
    official_top = _top_index(official_logp, valid)
    candidate_top = _top_index(candidate_logp, valid) if candidate_logp else None
    residual_top = _top_index(residual_logp, valid) if residual_logp else None
    target_top = _top_index(target_prob, valid) if target_prob else None
    safe = set(int(idx) for idx in safe_indices)
    executed = action_contract.get("executed_action_index")
    executed_idx = int(executed) if executed is not None else None
    return {
        "official_top": official_top,
        "candidate_top": candidate_top,
        "residual_top": residual_top,
        "target_top": target_top,
        "executed_action": executed_idx,
        "candidate_in_safe_set": bool(candidate_top is not None and candidate_top in safe),
        "target_in_safe_set": bool(target_top is not None and target_top in safe),
        "residual_in_safe_set": bool(residual_top is not None and residual_top in safe),
        "executed_in_safe_set": bool(executed_idx is not None and executed_idx in safe),
        "candidate_safe_nonofficial": bool(candidate_top is not None and candidate_top in safe and candidate_top != official_top),
        "target_safe_nonofficial": bool(target_top is not None and target_top in safe and target_top != official_top),
        "residual_safe_nonofficial": bool(residual_top is not None and residual_top in safe and residual_top != official_top),
    }


def _audit_rows(rows: list[dict[str, Any]], *, k_values: list[int], logp_margin: float) -> dict[str, Any]:
    by_k: dict[str, Any] = {}
    usable_rows = 0
    for k in k_values:
        safe_sizes: list[float] = []
        topk_sizes: list[float] = []
        kth_gaps: list[float] = []
        semantic_available_flags: list[float] = []
        unique_waypoints: list[float] = []
        unique_nodes: list[float] = []
        unique_headings: list[float] = []
        max_xy: list[float] = []
        max_heading: list[float] = []
        heading_iou: list[float] = []
        nontrivial_flags: list[float] = []
        candidate_in_safe: list[float] = []
        candidate_safe_nonofficial: list[float] = []
        target_in_safe: list[float] = []
        target_safe_nonofficial: list[float] = []
        residual_in_safe: list[float] = []
        residual_safe_nonofficial: list[float] = []
        executed_in_safe: list[float] = []
        examples: list[dict[str, Any]] = []
        row_count = 0
        for row in rows:
            topk, safe, kth_gap = _official_safe_set(row, k=int(k), logp_margin=float(logp_margin))
            if not topk:
                continue
            row_count += 1
            if k == k_values[0]:
                usable_rows += 1
            metrics = _semantic_metrics(row, safe)
            choices = _policy_choice_stats(row, safe)
            safe_sizes.append(float(len(safe)))
            topk_sizes.append(float(len(topk)))
            kth_gaps.append(float(kth_gap))
            semantic_available = bool(metrics.get("semantics_available"))
            semantic_available_flags.append(1.0 if semantic_available else 0.0)
            if semantic_available:
                unique_waypoints.append(float(metrics["unique_waypoint_slots"]))
                unique_nodes.append(float(metrics["unique_neighbor_nodes"]))
                unique_headings.append(float(metrics["unique_heading_centers"]))
                max_xy.append(float(metrics["max_xy_pairwise_distance"]))
                max_heading.append(float(metrics["max_heading_center_distance"]))
                heading_iou.append(float(metrics["mean_heading_iou_distance"]))
                nontrivial_flags.append(1.0 if metrics["nontrivial_semantic_diversity"] else 0.0)
            candidate_in_safe.append(1.0 if choices["candidate_in_safe_set"] else 0.0)
            candidate_safe_nonofficial.append(1.0 if choices["candidate_safe_nonofficial"] else 0.0)
            target_in_safe.append(1.0 if choices["target_in_safe_set"] else 0.0)
            target_safe_nonofficial.append(1.0 if choices["target_safe_nonofficial"] else 0.0)
            residual_in_safe.append(1.0 if choices["residual_in_safe_set"] else 0.0)
            residual_safe_nonofficial.append(1.0 if choices["residual_safe_nonofficial"] else 0.0)
            executed_in_safe.append(1.0 if choices["executed_in_safe_set"] else 0.0)
            if len(examples) < 8 and len(safe) >= 2 and metrics["nontrivial_semantic_diversity"]:
                examples.append(
                    {
                        "policy_id": row.get("policy_id"),
                        "candidate_id": row.get("candidate_id"),
                        "step_index": row.get("step_index"),
                        "agent_id": row.get("agent_id"),
                        "call_index": row.get("call_index"),
                        "topk_indices": topk,
                        "safe_indices": safe,
                        "safe_semantics": metrics,
                        "choices": choices,
                    }
                )
        lever_score = (
            0.35 * _mean(nontrivial_flags)
            + 0.20 * min(1.0, max(0.0, (_mean(safe_sizes) - 1.0) / max(1.0, float(k) - 1.0)))
            + 0.15 * min(1.0, _mean(max_xy) / 0.08)
            + 0.15 * min(1.0, _mean(max_heading) / 0.25)
            + 0.15 * max(_mean(candidate_safe_nonofficial), _mean(target_safe_nonofficial), _mean(residual_safe_nonofficial))
        )
        by_k[str(k)] = {
            "k": int(k),
            "row_count": int(row_count),
            "official_logp_margin": float(logp_margin),
            "mean_topk_size": _mean(topk_sizes),
            "mean_safe_set_size": _mean(safe_sizes),
            "mean_official_topk_gap": _mean(kth_gaps),
            "semantic_available_row_count": int(sum(semantic_available_flags)),
            "semantic_available_rate": _mean(semantic_available_flags),
            "nontrivial_semantic_diversity_rate": _mean(nontrivial_flags),
            "mean_unique_waypoint_slots": _mean(unique_waypoints),
            "mean_unique_neighbor_nodes": _mean(unique_nodes),
            "mean_unique_heading_centers": _mean(unique_headings),
            "mean_max_xy_pairwise_distance": _mean(max_xy),
            "mean_max_heading_center_distance": _mean(max_heading),
            "mean_heading_iou_distance": _mean(heading_iou),
            "candidate_in_safe_set_rate": _mean(candidate_in_safe),
            "candidate_safe_nonofficial_rate": _mean(candidate_safe_nonofficial),
            "target_in_safe_set_rate": _mean(target_in_safe),
            "target_safe_nonofficial_rate": _mean(target_safe_nonofficial),
            "residual_in_safe_set_rate": _mean(residual_in_safe),
            "residual_safe_nonofficial_rate": _mean(residual_safe_nonofficial),
            "executed_in_safe_set_rate": _mean(executed_in_safe),
            "lever_score": float(lever_score),
            "examples": examples,
        }
    best_k = max(by_k, key=lambda key: by_k[key]["lever_score"]) if by_k else None
    best = by_k[best_k] if best_k else {}
    ready = bool(
        best
        and best.get("semantic_available_row_count", 0) >= 64
        and best.get("mean_safe_set_size", 0.0) >= 1.8
        and best.get("nontrivial_semantic_diversity_rate", 0.0) >= 0.55
        and best.get("lever_score", 0.0) >= 0.45
    )
    blockers: list[str] = []
    if not best or best.get("semantic_available_row_count", 0) < 64:
        blockers.append("too_few_semantic_replay_rows_for_topk_diagnostic")
    if best and best.get("mean_safe_set_size", 0.0) < 1.8:
        blockers.append("official_topk_safe_set_too_small")
    if best and best.get("nontrivial_semantic_diversity_rate", 0.0) < 0.55:
        blockers.append("official_topk_actions_not_behaviorally_diverse_enough")
    if best and best.get("lever_score", 0.0) < 0.45:
        blockers.append("safe_action_set_lever_score_below_gate")
    return {
        "usable_row_count": int(usable_rows),
        "k_audits": by_k,
        "best_k": int(best_k) if best_k is not None else None,
        "best_k_audit": best,
        "safe_action_set_lever_present": ready,
        "ready_for_constrained_selector_smoke": ready,
        "blockers": blockers,
    }


def _audit_file(path: Path, *, k_values: list[int], logp_margin: float) -> dict[str, Any]:
    rows = _read_jsonl(path)
    audit = _audit_rows(rows, k_values=k_values, logp_margin=logp_margin)
    return {
        "transition_jsonl": str(path),
        "row_count": len(rows),
        **audit,
    }


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# MARVEL Constrained Safe-Action-Set Top-k Audit",
        "",
        f"Decision: `{payload.get('decision')}`",
        f"Ready for constrained selector smoke: `{payload.get('ready_for_constrained_selector_smoke')}`",
        f"Safe-action-set lever present: `{payload.get('safe_action_set_lever_present')}`",
        f"Logp margin: `{payload.get('official_logp_margin')}`",
        "",
        "| File | Rows | Semantic rows | Best k | Safe size | Nontrivial rate | Max xy | Max heading | Candidate safe nonofficial | Lever score |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for audit in payload.get("file_audits", []):
        best = audit.get("best_k_audit") or {}
        lines.append(
            "| "
            f"{Path(audit['transition_jsonl']).parent.name} | "
            f"{audit.get('row_count', 0)} | "
            f"{int(best.get('semantic_available_row_count', 0))} | "
            f"{audit.get('best_k')} | "
            f"{float(best.get('mean_safe_set_size', 0.0)):.4f} | "
            f"{float(best.get('nontrivial_semantic_diversity_rate', 0.0)):.4f} | "
            f"{float(best.get('mean_max_xy_pairwise_distance', 0.0)):.4f} | "
            f"{float(best.get('mean_max_heading_center_distance', 0.0)):.4f} | "
            f"{float(best.get('candidate_safe_nonofficial_rate', 0.0)):.4f} | "
            f"{float(best.get('lever_score', 0.0)):.4f} |"
        )
    lines.extend(["", "## Global Best", ""])
    best = payload.get("global_audit", {}).get("best_k_audit", {}) if isinstance(payload.get("global_audit"), dict) else {}
    for key in (
        "k",
        "row_count",
        "semantic_available_row_count",
        "semantic_available_rate",
        "mean_safe_set_size",
        "nontrivial_semantic_diversity_rate",
        "mean_unique_waypoint_slots",
        "mean_unique_heading_centers",
        "mean_max_xy_pairwise_distance",
        "mean_max_heading_center_distance",
        "candidate_safe_nonofficial_rate",
        "target_safe_nonofficial_rate",
        "residual_safe_nonofficial_rate",
        "lever_score",
    ):
        lines.append(f"- `{key}`: `{best.get(key)}`")
    lines.extend(["", "## Blockers", ""])
    for blocker in payload.get("blockers", []):
        lines.append(f"- `{blocker}`")
    lines.extend(["", "## Boundary", "", str(payload.get("boundary", ""))])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transition-jsonl", nargs="+", required=True)
    parser.add_argument("--output-dir", default="paper_notes/abc_exec_20260626_safe_action_set_topk_audit")
    parser.add_argument("--k-values", nargs="+", type=int, default=[2, 3, 5])
    parser.add_argument("--official-logp-margin", type=float, default=3.0)
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    paths = [_resolve(path) for path in args.transition_jsonl]
    k_values = sorted({int(k) for k in args.k_values if int(k) > 0})
    file_audits = [
        _audit_file(path, k_values=k_values, logp_margin=float(args.official_logp_margin))
        for path in paths
    ]
    all_rows: list[dict[str, Any]] = []
    for path in paths:
        all_rows.extend(_read_jsonl(path))
    global_audit = _audit_rows(all_rows, k_values=k_values, logp_margin=float(args.official_logp_margin))
    ready = bool(global_audit.get("ready_for_constrained_selector_smoke"))
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "transition_jsonl_count": len(paths),
        "official_logp_margin": float(args.official_logp_margin),
        "k_values": k_values,
        "file_audits": file_audits,
        "global_audit": global_audit,
        "safe_action_set_lever_present": ready,
        "ready_for_constrained_selector_smoke": ready,
        "ready_for_official_scaleup": False,
        "decision": "safe_action_set_lever_present"
        if ready
        else "safe_action_set_lever_not_proven",
        "blockers": global_audit.get("blockers", []),
        "boundary": (
            "This is an offline top-k action-semantics diagnostic from replay. "
            "It can justify implementing a constrained selector smoke, but it "
            "does not prove official MARVEL success, P0 alignment, weak gate, or scale-up."
        ),
    }
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "marvel_constrained_safe_action_set_audit.json", payload)
    _write_markdown(output_dir / "marvel_constrained_safe_action_set_audit.md", payload)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "decision": payload["decision"],
                "safe_action_set_lever_present": ready,
                "ready_for_constrained_selector_smoke": ready,
                "best_k": global_audit.get("best_k"),
                "best_lever_score": (global_audit.get("best_k_audit") or {}).get("lever_score"),
                "blockers": payload["blockers"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
