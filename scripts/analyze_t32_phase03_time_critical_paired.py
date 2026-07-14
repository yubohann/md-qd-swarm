"""Summarize time-critical paired T32 Phase03 rows.

This is a read-only analyzer for search-and-rescue style evidence:
RL-on should find/confirm more targets under the same short time budget.
"""

from __future__ import annotations

import argparse
import math
import json
from pathlib import Path
from statistics import mean
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _seed_from_row_name(name: str) -> int | None:
    marker = "_seed_"
    if marker not in name:
        return None
    tail = name.split(marker, 1)[1]
    seed_text = tail.split("_repeat", 1)[0]
    try:
        return int(seed_text)
    except ValueError:
        return None


def _row_dirs(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(
        [p for p in root.iterdir() if p.is_dir() and p.name.startswith("row_")],
        key=lambda p: p.name,
    )


def _unique_confirm_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    confirmed: dict[int, dict[str, Any]] = {}
    for event in events:
        if event.get("event") != "target_confirmed_release_agents":
            continue
        try:
            idx = int(event.get("target_index"))
        except (TypeError, ValueError):
            continue
        previous = confirmed.get(idx)
        if previous is None or float(event.get("time_s", 1e18)) < float(previous.get("time_s", 1e18)):
            confirmed[idx] = event
    return sorted(
        confirmed.values(),
        key=lambda e: (float(e.get("time_s", 1e18)), int(e.get("policy_update_index", 10**9))),
    )


def _time_to_k(events: list[dict[str, Any]], k: int) -> float | None:
    confirmed = _unique_confirm_events(events)
    if len(confirmed) < k:
        return None
    return float(confirmed[k - 1].get("time_s"))


def _confirmed_by_update(events: list[dict[str, Any]], update: int) -> int:
    seen: set[int] = set()
    for event in events:
        if event.get("event") != "target_confirmed_release_agents":
            continue
        try:
            event_update = int(event.get("policy_update_index"))
            idx = int(event.get("target_index"))
        except (TypeError, ValueError):
            continue
        if event_update <= int(update):
            seen.add(idx)
    return len(seen)


def _aurc_confirmed(events: list[dict[str, Any]], horizon_update: int) -> float:
    """Area under confirmed-count curve, measured in update-count units."""
    if horizon_update <= 0:
        return 0.0
    points = [(0, 0)]
    seen: set[int] = set()
    for event in sorted(events, key=lambda e: int(e.get("policy_update_index", 10**9))):
        if event.get("event") != "target_confirmed_release_agents":
            continue
        try:
            update = int(event.get("policy_update_index"))
            idx = int(event.get("target_index"))
        except (TypeError, ValueError):
            continue
        if update > horizon_update or idx in seen:
            continue
        seen.add(idx)
        points.append((update, len(seen)))
    points.append((horizon_update, len(seen)))
    area = 0.0
    for (u0, c0), (u1, _c1) in zip(points, points[1:]):
        area += max(0, u1 - u0) * c0
    return area


def _load_rows(roots: list[Path], label: str, checkpoints: list[int], k_values: list[int]) -> dict[int, dict[str, Any]]:
    rows: dict[int, dict[str, Any]] = {}
    for root in roots:
        for row_dir in _row_dirs(root):
            seed = _seed_from_row_name(row_dir.name)
            if seed is None:
                continue
            summary_path = row_dir / "row_summary.json"
            gate_path = row_dir / "gate_decision.json"
            if not summary_path.is_file() or not gate_path.is_file():
                continue
            summary = _read_json(summary_path)
            gate = _read_json(gate_path)
            events = list(gate.get("target_state_events") or [])
            horizon = int(gate.get("policy_update_count") or gate.get("planned_policy_update_count") or 0)
            if horizon <= 0:
                horizon = int(summary.get("policy_update_count") or summary.get("planned_policy_update_count") or 0)
            row = {
                "label": label,
                "seed": seed,
                "row_dir": str(row_dir),
                "found": int(summary.get("targets_found") or gate.get("targets_found") or 0),
                "confirmed": int(summary.get("targets_confirmed") or gate.get("targets_confirmed") or 0),
                "target_count": int(summary.get("hidden_target_count") or gate.get("hidden_target_count") or 0),
                "quality": float(summary.get("quality") or 0.0),
                "policy_update_count": horizon,
                "time_to_first_target_s": summary.get("time_to_first_target_s"),
                "time_to_all_targets_s": summary.get("time_to_all_targets_s"),
                "aurc_confirmed": _aurc_confirmed(events, horizon),
                "safety": {
                    "trajectory_segment_collision_count": int(summary.get("trajectory_segment_collision_count") or 0),
                    "out_of_bounds_count": int(summary.get("out_of_bounds_count") or 0),
                    "max_contact_force_n": float(summary.get("max_contact_force_n") or 0.0),
                },
                "hidden_leakage": bool(
                    summary.get("policy_receives_pre_detection_hidden_target_coordinates")
                    or gate.get("policy_receives_pre_detection_hidden_target_coordinates")
                    or summary.get("planner_uses_hidden_target_coordinates")
                    or gate.get("planner_uses_hidden_target_coordinates")
                ),
                "live_descriptor_mode_effective": summary.get("live_descriptor_mode_effective")
                or gate.get("live_descriptor_mode_effective"),
                "live_descriptor_selected_pool_index": summary.get("live_descriptor_selected_pool_index")
                or gate.get("live_descriptor_selected_pool_index"),
                "live_descriptor_pool_unique_count": summary.get("live_descriptor_pool_unique_count")
                or gate.get("live_descriptor_pool_unique_count"),
                "live_descriptor_target_coordinates_used": bool(
                    summary.get("live_descriptor_target_coordinates_used")
                    or gate.get("live_descriptor_target_coordinates_used")
                ),
                "effective_actor_command_residual_gain_m": summary.get("effective_actor_command_residual_gain_m")
                or gate.get("effective_actor_command_residual_gain_m"),
            }
            for checkpoint in checkpoints:
                row[f"confirmed_by_update_{checkpoint}"] = _confirmed_by_update(events, checkpoint)
            for k in k_values:
                row[f"time_to_{k}_confirmed_s"] = _time_to_k(events, k)
            rows[seed] = row
    return rows


def _mean(values: list[float]) -> float | None:
    clean = [float(v) for v in values if v is not None]
    return mean(clean) if clean else None


def _paired_summary(
    actor_rows: dict[int, dict[str, Any]],
    rl_rows: dict[int, dict[str, Any]],
    checkpoints: list[int],
    k_values: list[int],
    sar_fraction: float,
    sar_min_mean_delta_confirmed: float,
) -> dict[str, Any]:
    seeds = sorted(set(actor_rows) & set(rl_rows))
    pairs: list[dict[str, Any]] = []
    for seed in seeds:
        left = actor_rows[seed]
        right = rl_rows[seed]
        pair = {
            "seed": seed,
            "actor_off": left,
            "rl_on": right,
            "delta_found": right["found"] - left["found"],
            "delta_confirmed": right["confirmed"] - left["confirmed"],
            "delta_quality": right["quality"] - left["quality"],
            "delta_aurc_confirmed": right["aurc_confirmed"] - left["aurc_confirmed"],
            "safety_ok": not any(
                row["safety"]["trajectory_segment_collision_count"] > 0
                or row["safety"]["out_of_bounds_count"] > 0
                or row["safety"]["max_contact_force_n"] > 0
                for row in (left, right)
            ),
            "hidden_leakage": bool(left["hidden_leakage"] or right["hidden_leakage"]),
        }
        for checkpoint in checkpoints:
            key = f"confirmed_by_update_{checkpoint}"
            pair[f"delta_{key}"] = right[key] - left[key]
        for k in k_values:
            key = f"time_to_{k}_confirmed_s"
            l_val = left.get(key)
            r_val = right.get(key)
            pair[f"delta_{key}"] = None if l_val is None or r_val is None else float(r_val) - float(l_val)
        pairs.append(pair)

    aggregate: dict[str, Any] = {
        "paired_seed_count": len(seeds),
        "paired_seeds": seeds,
        "mean_actor_off_confirmed": _mean([p["actor_off"]["confirmed"] for p in pairs]),
        "mean_rl_on_confirmed": _mean([p["rl_on"]["confirmed"] for p in pairs]),
        "mean_delta_found": _mean([p["delta_found"] for p in pairs]),
        "mean_delta_confirmed": _mean([p["delta_confirmed"] for p in pairs]),
        "mean_delta_quality": _mean([p["delta_quality"] for p in pairs]),
        "mean_delta_aurc_confirmed": _mean([p["delta_aurc_confirmed"] for p in pairs]),
        "confirmed_wins": sum(1 for p in pairs if p["delta_confirmed"] > 0),
        "confirmed_ties": sum(1 for p in pairs if p["delta_confirmed"] == 0),
        "confirmed_losses": sum(1 for p in pairs if p["delta_confirmed"] < 0),
        "quality_wins": sum(1 for p in pairs if p["delta_quality"] > 0),
        "quality_losses": sum(1 for p in pairs if p["delta_quality"] < 0),
        "all_safety_ok": all(p["safety_ok"] for p in pairs),
        "any_hidden_leakage": any(p["hidden_leakage"] for p in pairs),
    }
    target_counts = [
        int(row["target_count"])
        for pair in pairs
        for row in (pair["actor_off"], pair["rl_on"])
        if int(row.get("target_count") or 0) > 0
    ]
    sar_k = int(math.ceil(float(sar_fraction) * max(target_counts))) if target_counts else None
    aggregate["sar_fraction"] = sar_fraction
    aggregate["sar80_k_confirmed"] = sar_k
    aggregate["sar80_min_mean_delta_confirmed"] = sar_min_mean_delta_confirmed
    if sar_k is not None:
        actor_reached = [
            p for p in pairs if int(p["actor_off"]["confirmed"]) >= sar_k
        ]
        rl_reached = [
            p for p in pairs if int(p["rl_on"]["confirmed"]) >= sar_k
        ]
        aggregate["sar80_actor_off_reached_seed_count"] = len(actor_reached)
        aggregate["sar80_rl_on_reached_seed_count"] = len(rl_reached)
        aggregate["sar80_rl_only_seed_count"] = sum(
            1
            for p in pairs
            if int(p["rl_on"]["confirmed"]) >= sar_k and int(p["actor_off"]["confirmed"]) < sar_k
        )
        aggregate["sar80_actor_only_seed_count"] = sum(
            1
            for p in pairs
            if int(p["actor_off"]["confirmed"]) >= sar_k and int(p["rl_on"]["confirmed"]) < sar_k
        )
        time_key = f"delta_time_to_{sar_k}_confirmed_s"
        aggregate["mean_delta_time_to_sar80_confirmed_s"] = _mean(
            [p.get(time_key) for p in pairs]
        )
        mean_rl = aggregate["mean_rl_on_confirmed"]
        mean_delta = aggregate["mean_delta_confirmed"]
        aggregate["sar80_gate_pass"] = bool(
            aggregate["all_safety_ok"]
            and not aggregate["any_hidden_leakage"]
            and mean_rl is not None
            and mean_rl >= sar_k
            and mean_delta is not None
            and mean_delta >= sar_min_mean_delta_confirmed
            and aggregate["confirmed_wins"] > aggregate["confirmed_losses"]
        )
    else:
        aggregate["sar80_gate_pass"] = False
    for checkpoint in checkpoints:
        key = f"delta_confirmed_by_update_{checkpoint}"
        aggregate[f"mean_{key}"] = _mean([p[key] for p in pairs])
    for k in k_values:
        key = f"delta_time_to_{k}_confirmed_s"
        aggregate[f"mean_{key}"] = _mean([p[key] for p in pairs])
    return {"aggregate": aggregate, "pairs": pairs}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--actor-off-dir", action="append", required=True)
    parser.add_argument("--rl-on-dir", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoints", nargs="*", type=int, default=[40, 80, 120, 160, 220])
    parser.add_argument("--k-values", nargs="*", type=int, default=[8, 16, 24, 26, 30])
    parser.add_argument("--sar-fraction", type=float, default=0.8)
    parser.add_argument("--sar-min-mean-delta-confirmed", type=float, default=2.0)
    args = parser.parse_args()
    k_values = sorted(set(args.k_values))

    actor_rows = _load_rows([Path(p) for p in args.actor_off_dir], "actor_off", args.checkpoints, k_values)
    rl_rows = _load_rows([Path(p) for p in args.rl_on_dir], "rl_on", args.checkpoints, k_values)
    payload = {
        "schema": "t32_phase03_time_critical_paired_summary_v1",
        "actor_off_dirs": args.actor_off_dir,
        "rl_on_dirs": args.rl_on_dir,
        "checkpoints": args.checkpoints,
        "k_values": k_values,
        **_paired_summary(
            actor_rows,
            rl_rows,
            args.checkpoints,
            k_values,
            args.sar_fraction,
            args.sar_min_mean_delta_confirmed,
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(payload["aggregate"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
