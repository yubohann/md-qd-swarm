"""Summarize paired runtime-split actor_off vs actor_on live results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _iter_row_paths(root: Path) -> list[Path]:
    return sorted(
        path
        for path in root.rglob("gate_decision.json")
        if "row_" in str(path.parent.name)
    )


def _load_rows(root: Path) -> dict[int, dict[str, Any]]:
    rows: dict[int, dict[str, Any]] = {}
    for path in _iter_row_paths(root):
        row = _read_json(path)
        seed = int(row.get("smoke_seed", -1))
        if seed < 0:
            continue
        row["_artifact_path"] = str(path)
        rows[seed] = row
    return rows


def _load_rows_many(roots: list[Path]) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
    merged: dict[int, dict[str, Any]] = {}
    duplicates: list[dict[str, Any]] = []
    for root in roots:
        root_rows = _load_rows(root)
        for seed, row in root_rows.items():
            if seed in merged:
                duplicates.append(
                    {
                        "seed": int(seed),
                        "kept_artifact_path": str(merged[seed].get("_artifact_path", "")),
                        "dropped_artifact_path": str(row.get("_artifact_path", "")),
                    }
                )
                continue
            merged[seed] = row
    return merged, duplicates


def _mean(values: list[float]) -> float:
    return float(statistics.mean(values)) if values else 0.0


def _maybe_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _maybe_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _find_candidate_rank(report: dict[str, Any], action_id: str) -> int | None:
    if not action_id:
        return None
    for candidate in list(report.get("candidate_actions", []) or []):
        if str(candidate.get("action_id", "")) != action_id:
            continue
        metadata = candidate.get("metadata", {}) or {}
        rank = _maybe_int(metadata.get("candidate_rank"))
        if rank is not None:
            return rank
    return None


def _runtime_diag(row: dict[str, Any]) -> dict[str, Any]:
    reports = list(row.get("candidate_action_decision_reports", []) or [])
    runtime_reports = [
        report
        for report in reports
        if str(report.get("decision_context", "")) == "runtime_retask"
    ]
    guard_max_rank = _maybe_int(
        row.get("candidate_action_heuristic_rank_guard_max_rank")
        or row.get("t32_candidate_action_runtime_heuristic_rank_guard_max_rank")
    )
    selected_ranks: list[int] = []
    heuristic_ranks: list[int] = []
    rank_gaps: list[int] = []
    guard_trigger_count = 0
    guard_violation_count = 0
    diff_count = 0
    route_exec_fail_count = 0
    fallback_reason_counts: dict[str, int] = {}
    tail: list[dict[str, Any]] = []
    for report in runtime_reports:
        selected_action_id = str(report.get("actor_selected_action_id", "") or "")
        heuristic_action_id = str(report.get("heuristic_default_action_id", "") or "")
        selected_rank = _maybe_int(report.get("candidate_action_selected_heuristic_rank"))
        if selected_rank is None:
            selected_rank = _find_candidate_rank(report, selected_action_id)
        heuristic_rank = _maybe_int(report.get("heuristic_default_heuristic_rank"))
        if heuristic_rank is None:
            heuristic_rank = _find_candidate_rank(report, heuristic_action_id)
        if selected_action_id and heuristic_action_id and selected_action_id != heuristic_action_id:
            diff_count += 1
        if selected_rank is not None:
            selected_ranks.append(selected_rank)
        if heuristic_rank is not None:
            heuristic_ranks.append(heuristic_rank)
        if selected_rank is not None and heuristic_rank is not None:
            rank_gaps.append(int(selected_rank - heuristic_rank))
        fallback_reason = str(report.get("fallback_reason", "") or "")
        if fallback_reason:
            fallback_reason_counts[fallback_reason] = fallback_reason_counts.get(fallback_reason, 0) + 1
        guard_triggered = bool(
            report.get("candidate_action_heuristic_rank_guard_triggered", False)
            or fallback_reason == "heuristic_rank_guard"
        )
        if guard_triggered:
            guard_trigger_count += 1
        if guard_max_rank is not None and selected_rank is not None and selected_rank > guard_max_rank:
            guard_violation_count += 1
        route_execution_ok = bool(report.get("route_execution_ok", True))
        if not route_execution_ok:
            route_exec_fail_count += 1
        tail.append(
            {
                "policy_update_index": _maybe_int(report.get("policy_update_index")),
                "selected_action_id": selected_action_id,
                "heuristic_default_action_id": heuristic_action_id,
                "selected_public_cell_index": _maybe_int(report.get("actor_selected_public_cell_index")),
                "heuristic_default_public_cell_index": _maybe_int(report.get("heuristic_default_public_cell_index")),
                "selected_rank": selected_rank,
                "heuristic_default_rank": heuristic_rank,
                "rank_gap_vs_heuristic": (
                    None
                    if selected_rank is None or heuristic_rank is None
                    else int(selected_rank - heuristic_rank)
                ),
                "fallback_reason": fallback_reason,
                "guard_triggered": guard_triggered,
                "route_execution_ok": route_execution_ok,
            }
        )
    return {
        "decision_count": int(len(runtime_reports)),
        "actor_diff_count": int(diff_count),
        "fallback_reason_counts": fallback_reason_counts,
        "guard_max_rank": guard_max_rank,
        "guard_trigger_count": int(guard_trigger_count),
        "guard_violation_count": int(guard_violation_count),
        "route_execution_fail_count": int(route_exec_fail_count),
        "selected_rank_mean": _mean([float(value) for value in selected_ranks]),
        "selected_rank_max": max(selected_ranks) if selected_ranks else None,
        "heuristic_default_rank_mean": _mean([float(value) for value in heuristic_ranks]),
        "heuristic_default_rank_max": max(heuristic_ranks) if heuristic_ranks else None,
        "rank_gap_vs_heuristic_mean": _mean([float(value) for value in rank_gaps]),
        "rank_gap_vs_heuristic_max": max(rank_gaps) if rank_gaps else None,
        "tail_decisions": tail[-3:],
    }


def summarize(actor_off_roots: list[Path], actor_on_roots: list[Path]) -> dict[str, Any]:
    off_rows, off_duplicates = _load_rows_many(actor_off_roots)
    on_rows, on_duplicates = _load_rows_many(actor_on_roots)
    shared_seeds = sorted(set(off_rows) & set(on_rows))
    off_only_seeds = sorted(set(off_rows) - set(on_rows))
    on_only_seeds = sorted(set(on_rows) - set(off_rows))
    records: list[dict[str, Any]] = []
    win = tie = loss = 0
    for seed in shared_seeds:
        off = off_rows[seed]
        on = on_rows[seed]
        off_confirmed = int(off.get("targets_confirmed", 0) or 0)
        on_confirmed = int(on.get("targets_confirmed", 0) or 0)
        off_found = int(off.get("targets_found", 0) or 0)
        on_found = int(on.get("targets_found", 0) or 0)
        off_qd = float(off.get("qd_score", off.get("quality", 0.0)) or 0.0)
        on_qd = float(on.get("qd_score", on.get("quality", 0.0)) or 0.0)
        delta_confirmed = int(on_confirmed - off_confirmed)
        if delta_confirmed > 0:
            win += 1
        elif delta_confirmed < 0:
            loss += 1
        else:
            tie += 1
        records.append(
            {
                "seed": int(seed),
                "actor_off": {
                    "targets_found": off_found,
                    "targets_confirmed": off_confirmed,
                    "qd_score": off_qd,
                    "route_execution_ok": bool(off.get("route_execution_ok", False)),
                    "runtime_diag": _runtime_diag(off),
                    "artifact_path": off["_artifact_path"],
                },
                "runtime_actor_on": {
                    "targets_found": on_found,
                    "targets_confirmed": on_confirmed,
                    "qd_score": on_qd,
                    "route_execution_ok": bool(on.get("route_execution_ok", False)),
                    "runtime_diag": _runtime_diag(on),
                    "artifact_path": on["_artifact_path"],
                },
                "delta": {
                    "targets_found": int(on_found - off_found),
                    "targets_confirmed": int(delta_confirmed),
                    "qd_score": float(on_qd - off_qd),
                },
            }
        )
    off_confirmed_values = [float(item["actor_off"]["targets_confirmed"]) for item in records]
    on_confirmed_values = [float(item["runtime_actor_on"]["targets_confirmed"]) for item in records]
    off_found_values = [float(item["actor_off"]["targets_found"]) for item in records]
    on_found_values = [float(item["runtime_actor_on"]["targets_found"]) for item in records]
    off_qd_values = [float(item["actor_off"]["qd_score"]) for item in records]
    on_qd_values = [float(item["runtime_actor_on"]["qd_score"]) for item in records]
    return {
        "schema": "md_qd_swarm_t32_runtime_split_paired_summary_v1",
        "actor_off_roots": [str(path) for path in actor_off_roots],
        "runtime_actor_on_roots": [str(path) for path in actor_on_roots],
        "shared_seed_count": int(len(shared_seeds)),
        "shared_seeds": [int(seed) for seed in shared_seeds],
        "actor_off_only_seeds": [int(seed) for seed in off_only_seeds],
        "runtime_actor_on_only_seeds": [int(seed) for seed in on_only_seeds],
        "duplicate_seed_rows": {
            "actor_off": off_duplicates,
            "runtime_actor_on": on_duplicates,
        },
        "wins_ties_losses_confirmed": {
            "runtime_actor_on_wins": int(win),
            "ties": int(tie),
            "runtime_actor_on_losses": int(loss),
        },
        "means": {
            "actor_off_targets_found": _mean(off_found_values),
            "runtime_actor_on_targets_found": _mean(on_found_values),
            "delta_targets_found": _mean([on - off for on, off in zip(on_found_values, off_found_values)]),
            "actor_off_targets_confirmed": _mean(off_confirmed_values),
            "runtime_actor_on_targets_confirmed": _mean(on_confirmed_values),
            "delta_targets_confirmed": _mean([on - off for on, off in zip(on_confirmed_values, off_confirmed_values)]),
            "actor_off_qd_score": _mean(off_qd_values),
            "runtime_actor_on_qd_score": _mean(on_qd_values),
            "delta_qd_score": _mean([on - off for on, off in zip(on_qd_values, off_qd_values)]),
        },
        "paired_rows": records,
        "claim_boundary": [
            "This is paired multi-seed runtime-split evidence only.",
            "It compares initial actor_off + runtime actor_off vs initial actor_off + runtime actor_on.",
            "It is not by itself a final paper table or proof of true online actor-critic/QD closure.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor-off-root", action="append", required=True)
    parser.add_argument("--runtime-actor-on-root", action="append", required=True)
    parser.add_argument("--expected-seeds", nargs="*", type=int, default=[])
    parser.add_argument("--fail-on-empty", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    off_roots = [Path(value) for value in list(args.actor_off_root or [])]
    on_roots = [Path(value) for value in list(args.runtime_actor_on_root or [])]
    summary = summarize(off_roots, on_roots)
    expected_seeds = sorted(set(int(seed) for seed in list(args.expected_seeds or [])))
    if expected_seeds:
        shared = set(int(seed) for seed in list(summary.get("shared_seeds", [])))
        summary["expected_seeds"] = expected_seeds
        summary["missing_expected_shared_seeds"] = [int(seed) for seed in expected_seeds if seed not in shared]
    if args.fail_on_empty and int(summary.get("shared_seed_count", 0)) <= 0:
        raise SystemExit("No shared runtime-split paired seeds were found; refusing to emit a misleading all-zero summary.")
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
