"""A10b transition/action-level consequence-risk critic calibration.

This is the A10 route proper: predict rollout harm from action-level support
features, then aggregate transition risks back to an episode/map decision.

It deliberately avoids the earlier A10 mistake of treating only map-level
summary features as an online guard. It also avoids the opposite mistake of
counting thousands of transitions as independent labels: calibration is
leave-one-run-out and metrics are computed per episode/map after aggregating
transition scores.

Passing this script would only allow a guarded diagnostic rerun. It never emits
an online policy, never authorizes b80/b120/b160, and never proves official
MARVEL success.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any

from mdqd.io import write_json


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_marvel_a10b_transition_risk_calibration_v1"

TRANSITION_FILES = [
    "marvel_a9_residual_p0_runner_transitions.jsonl",
    "marvel_a11_direct_projection_p0_runner_transitions.jsonl",
    "marvel_a12_support_native_distill_smoke_transitions.jsonl",
]
EPISODE_FILES = [
    "marvel_a9_residual_p0_runner_episodes.jsonl",
    "marvel_a11_direct_projection_p0_runner_episodes.jsonl",
    "marvel_a12_support_native_distill_smoke_episodes.jsonl",
]

FEATURE_KEYS = [
    "changed_vs_official",
    "proposal_changed_vs_official",
    "proposal_in_safe_set",
    "projected_from_proposal",
    "deferred_to_official",
    "waypoint_changed",
    "heading_only",
    "candidate_same_slot",
    "candidate_exact",
    "official_gap",
    "safe_set_size",
    "valid_action_count",
    "official_entropy",
    "candidate_entropy",
    "residual_entropy",
    "official_rel_logp_executed",
    "candidate_rel_logp_executed",
    "frontier_delta_exec_minus_official",
    "occupancy_delta_exec_minus_official",
    "distance_delta_exec_minus_official",
    "projection_semantic_distance",
    "support_distance_delta_vs_legacy",
    "step_fraction",
    "agent_id_norm",
]


def _resolve(path: str | Path) -> Path:
    item = Path(path)
    return item if item.is_absolute() else ROOT / item


def _float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _mean(values: list[float]) -> float:
    values = [value for value in values if math.isfinite(value)]
    return float(mean(values)) if values else 0.0


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                if isinstance(item, dict):
                    rows.append(item)
    return rows


def _first_existing(base: Path, names: list[str]) -> Path:
    for name in names:
        path = base / name
        if path.exists():
            return path
    raise FileNotFoundError(f"none of {names} exists in {base}")


def _run_label(path: Path) -> str:
    name = path.name
    return name[len("abc_exec_") :] if name.startswith("abc_exec_") else name


def _action(row: dict[str, Any], index: Any) -> dict[str, Any]:
    actions = ((row.get("action_semantics_contract") or {}).get("actions") or [])
    try:
        idx = int(index)
    except (TypeError, ValueError):
        return {}
    if 0 <= idx < len(actions):
        item = actions[idx]
        return item if isinstance(item, dict) else {}
    return {}


def _node_feature(action: dict[str, Any], index: int) -> float:
    prefix = action.get("neighbor_node_features_prefix") or []
    if isinstance(prefix, list) and index < len(prefix):
        return _float(prefix[index], math.nan)
    return math.nan


def _xy_distance(action: dict[str, Any]) -> float:
    xy = action.get("neighbor_relative_xy_norm")
    if isinstance(xy, list) and len(xy) >= 2:
        return math.sqrt(_float(xy[0]) ** 2 + _float(xy[1]) ** 2)
    return math.nan


def _relative_logp(logp: list[Any], valid: list[bool], idx: Any) -> float:
    try:
        idx = int(idx)
    except (TypeError, ValueError):
        return -20.0
    valid_values = [_float(value, -1.0e9) for value, ok in zip(logp, valid) if bool(ok) and _float(value, -1.0e9) > -1.0e7]
    if not valid_values or idx >= len(logp):
        return -20.0
    best = max(valid_values)
    return max(-20.0, min(5.0, _float(logp[idx], -1.0e9) - best))


def _official_gap(row: dict[str, Any]) -> float:
    logp = ((row.get("logit_contract") or {}).get("official_logp_prefix") or [])
    valid = ((row.get("action_contract") or {}).get("valid_action_mask") or [])
    values = sorted(
        [_float(value, -1.0e9) for value, ok in zip(logp, valid) if bool(ok) and _float(value, -1.0e9) > -1.0e7],
        reverse=True,
    )
    return values[0] - values[1] if len(values) > 1 else 0.0


def _safe_set(row: dict[str, Any]) -> list[int]:
    for key in ("a11_projection_contract", "a12_support_native_contract"):
        contract = row.get(key) if isinstance(row.get(key), dict) else {}
        safe = contract.get("official_safe_set_indices")
        if isinstance(safe, list):
            return [int(idx) for idx in safe]
    residual = ((row.get("logit_contract") or {}).get("residual_logp_prefix") or [])
    return [idx for idx, value in enumerate(residual) if _float(value, -1.0e9) > -1.0e8]


def _episode_key(row: dict[str, Any]) -> tuple[str, int, int]:
    return (str(row.get("candidate_id", "")), int(row.get("map_index", -1)), int(row.get("seed", -1)))


def _quality(metrics: dict[str, Any]) -> float:
    return (
        0.78 * _float(metrics.get("explored_rate"))
        + 0.18 * _float(metrics.get("success_rate"))
        - 0.04 * _float(metrics.get("mean_overlap_ratio"))
    )


def _episode_labels(episodes: list[dict[str, Any]], args: argparse.Namespace) -> dict[tuple[str, int, int], dict[str, Any]]:
    grouped: dict[tuple[str, int, int], dict[str, dict[str, Any]]] = {}
    for row in episodes:
        route = str(row.get("route", ""))
        key = _episode_key(row)
        bucket = grouped.setdefault(key, {})
        if "official_checkpoint" in route:
            bucket["official"] = row
        else:
            bucket["candidate"] = row

    labels: dict[tuple[str, int, int], dict[str, Any]] = {}
    for key, bucket in grouped.items():
        official = bucket.get("official")
        candidate = bucket.get("candidate")
        if not official or not candidate:
            continue
        off_m = official.get("official_metrics") or {}
        cand_m = candidate.get("official_metrics") or {}
        explored_delta = _float(cand_m.get("explored_rate")) - _float(off_m.get("explored_rate"))
        overlap_delta = _float(cand_m.get("mean_overlap_ratio")) - _float(off_m.get("mean_overlap_ratio"))
        travel_delta = _float(cand_m.get("travel_dist")) - _float(off_m.get("travel_dist"))
        quality_delta = _quality(cand_m) - _quality(off_m)
        explored_failure = int(explored_delta < float(args.failure_explored_delta))
        overlap_failure = int(overlap_delta > float(args.failure_overlap_delta))
        labels[key] = {
            "candidate_id": key[0],
            "map_index": key[1],
            "seed": key[2],
            "map_file": candidate.get("map_file") or official.get("map_file"),
            "explored_delta": explored_delta,
            "overlap_delta": overlap_delta,
            "travel_delta": travel_delta,
            "quality_delta": quality_delta,
            "failure_label": int(explored_failure or overlap_failure),
            "explored_failure_label": explored_failure,
            "overlap_failure_label": overlap_failure,
            "soft_risk_score": max(0.0, float(args.failure_explored_delta) - explored_delta)
            + max(0.0, overlap_delta - float(args.failure_overlap_delta)),
        }
    return labels


def _transition_features(row: dict[str, Any]) -> dict[str, float]:
    action = row.get("action_contract") if isinstance(row.get("action_contract"), dict) else {}
    official_idx = action.get("official_action_index")
    executed_idx = action.get("executed_action_index")
    candidate_idx = action.get("candidate_action_index")
    official_action = _action(row, official_idx)
    executed_action = _action(row, executed_idx)
    candidate_action = _action(row, candidate_idx)
    changed = int(executed_idx is not None and official_idx is not None and int(executed_idx) != int(official_idx))
    waypoint_changed = int(changed and executed_action.get("waypoint_slot") != official_action.get("waypoint_slot"))
    heading_only = int(
        changed
        and executed_action.get("waypoint_slot") == official_action.get("waypoint_slot")
        and executed_action.get("heading_candidate_rank") != official_action.get("heading_candidate_rank")
    )
    candidate_exact = int(changed and candidate_idx is not None and int(executed_idx) == int(candidate_idx))
    candidate_same_slot = int(changed and executed_action.get("waypoint_slot") == candidate_action.get("waypoint_slot"))
    logit = row.get("logit_contract") if isinstance(row.get("logit_contract"), dict) else {}
    official_logp = logit.get("official_logp_prefix") if isinstance(logit.get("official_logp_prefix"), list) else []
    candidate_logp = logit.get("candidate_logp_prefix") if isinstance(logit.get("candidate_logp_prefix"), list) else []
    valid = action.get("valid_action_mask") if isinstance(action.get("valid_action_mask"), list) else []
    projection = row.get("a11_projection_contract") if isinstance(row.get("a11_projection_contract"), dict) else {}
    support = projection.get("support_aware_proposer") if isinstance(projection.get("support_aware_proposer"), dict) else {}
    safe = _safe_set(row)
    step_index = int(row.get("step_index", int(row.get("call_index", 0)) // 4))
    return {
        "changed_vs_official": float(changed),
        "proposal_changed_vs_official": float(candidate_idx is not None and official_idx is not None and int(candidate_idx) != int(official_idx)),
        "proposal_in_safe_set": float(candidate_idx is not None and int(candidate_idx) in set(safe)),
        "projected_from_proposal": float(bool(projection.get("projected_from_proposal", False))),
        "deferred_to_official": float(bool(projection.get("deferred_to_official", False))),
        "waypoint_changed": float(waypoint_changed),
        "heading_only": float(heading_only),
        "candidate_same_slot": float(candidate_same_slot),
        "candidate_exact": float(candidate_exact),
        "official_gap": _official_gap(row),
        "safe_set_size": float(len(safe)),
        "valid_action_count": float(action.get("valid_action_count", len(valid))),
        "official_entropy": _float(logit.get("official_entropy")),
        "candidate_entropy": _float(logit.get("candidate_entropy")),
        "residual_entropy": _float(logit.get("residual_entropy")),
        "official_rel_logp_executed": _relative_logp(official_logp, valid, executed_idx),
        "candidate_rel_logp_executed": _relative_logp(candidate_logp, valid, executed_idx),
        "frontier_delta_exec_minus_official": _node_feature(executed_action, 2) - _node_feature(official_action, 2),
        "occupancy_delta_exec_minus_official": _node_feature(executed_action, 4) - _node_feature(official_action, 4),
        "distance_delta_exec_minus_official": _xy_distance(executed_action) - _xy_distance(official_action),
        "projection_semantic_distance": _float(projection.get("projection_semantic_distance")),
        "support_distance_delta_vs_legacy": _float(support.get("semantic_distance_delta_vs_legacy")),
        "step_fraction": float(step_index) / 32.0,
        "agent_id_norm": float(row.get("agent_id", 0)) / 4.0,
    }


def _load_runner_rows(runner_dir: Path, args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    transitions = _read_jsonl(_first_existing(runner_dir, TRANSITION_FILES))
    episodes = _read_jsonl(_first_existing(runner_dir, EPISODE_FILES))
    labels = _episode_labels(episodes, args)
    run_label = _run_label(runner_dir)
    transition_rows: list[dict[str, Any]] = []
    episode_rows: list[dict[str, Any]] = []
    for key, label in labels.items():
        item = dict(label)
        item["run_label"] = run_label
        item["runner_dir"] = str(runner_dir)
        episode_rows.append(item)
    for row in transitions:
        key = _episode_key(row)
        label = labels.get(key)
        if label is None:
            continue
        features = _transition_features(row)
        transition_rows.append(
            {
                "run_label": run_label,
                "runner_dir": str(runner_dir),
                "candidate_id": key[0],
                "map_index": key[1],
                "seed": key[2],
                "map_file": label.get("map_file"),
                "step_index": int(row.get("step_index", int(row.get("call_index", 0)) // 4)),
                "agent_id": int(row.get("agent_id", int(row.get("call_index", 0)) % 4)),
                "failure_label": int(label["failure_label"]),
                "explored_failure_label": int(label["explored_failure_label"]),
                "overlap_failure_label": int(label["overlap_failure_label"]),
                "soft_risk_score": float(label["soft_risk_score"]),
                "explored_delta": float(label["explored_delta"]),
                "overlap_delta": float(label["overlap_delta"]),
                "quality_delta": float(label["quality_delta"]),
                **features,
            }
        )
    return transition_rows, episode_rows


def _standardize(train_x: list[list[float]], test_x: list[list[float]]) -> tuple[list[list[float]], list[list[float]], list[float], list[float]]:
    if not train_x:
        return train_x, test_x, [], []
    n = len(train_x[0])
    mus = [_mean([row[j] for row in train_x]) for j in range(n)]
    stds: list[float] = []
    for j in range(n):
        var = _mean([(row[j] - mus[j]) ** 2 for row in train_x])
        stds.append(math.sqrt(var) if var > 1.0e-12 else 1.0)

    def transform(rows: list[list[float]]) -> list[list[float]]:
        return [[(_float(row[j]) - mus[j]) / stds[j] for j in range(n)] for row in rows]

    return transform(train_x), transform(test_x), mus, stds


def _fit_logistic(train_x: list[list[float]], train_y: list[int], *, steps: int, lr: float, l2: float) -> tuple[list[float], float]:
    if not train_x:
        return [], 0.0
    n = len(train_x[0])
    weights = [0.0] * n
    bias = 0.0
    pos = max(1, sum(train_y))
    neg = max(1, len(train_y) - sum(train_y))
    sample_weights = [0.5 / pos if y else 0.5 / neg for y in train_y]
    for _ in range(int(steps)):
        grad_w = [0.0] * n
        grad_b = 0.0
        total = sum(sample_weights)
        for x, y, sw in zip(train_x, train_y, sample_weights):
            pred = _sigmoid(bias + sum(w * v for w, v in zip(weights, x)))
            err = (pred - y) * sw
            grad_b += err
            for j, value in enumerate(x):
                grad_w[j] += err * value
        inv = 1.0 / max(total, 1.0e-12)
        bias -= float(lr) * grad_b * inv
        for j in range(n):
            weights[j] -= float(lr) * (grad_w[j] * inv + float(l2) * weights[j])
    return weights, bias


def _predict(xs: list[list[float]], weights: list[float], bias: float) -> list[float]:
    return [_sigmoid(bias + sum(w * v for w, v in zip(weights, x))) for x in xs]


def _episode_scores(rows: list[dict[str, Any]], scores: list[float]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int, int], dict[str, Any]] = {}
    for row, score in zip(rows, scores):
        key = (str(row["run_label"]), int(row["map_index"]), int(row["seed"]))
        bucket = grouped.setdefault(
            key,
            {
                "run_label": row["run_label"],
                "map_index": int(row["map_index"]),
                "seed": int(row["seed"]),
                "map_file": row.get("map_file"),
                "failure_label": int(row["failure_label"]),
                "explored_delta": float(row["explored_delta"]),
                "overlap_delta": float(row["overlap_delta"]),
                "quality_delta": float(row["quality_delta"]),
                "scores": [],
            },
        )
        bucket["scores"].append(float(score))
    out: list[dict[str, Any]] = []
    for bucket in grouped.values():
        scores_sorted = sorted(bucket.pop("scores"), reverse=True)
        top_n = max(1, int(math.ceil(0.10 * len(scores_sorted))))
        bucket["risk_score_max"] = max(scores_sorted) if scores_sorted else 0.0
        bucket["risk_score_top10_mean"] = _mean(scores_sorted[:top_n])
        bucket["risk_score_mean"] = _mean(scores_sorted)
        out.append(bucket)
    return out


def _metrics(labels: list[int], scores: list[float], threshold: float) -> dict[str, float]:
    preds = [int(score >= threshold) for score in scores]
    tp = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 1)
    fp = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 1)
    tn = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 0)
    fn = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    fallback_rate = (tp + fp) / len(labels) if labels else 0.0
    accuracy = (tp + tn) / len(labels) if labels else 0.0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "precision": precision, "recall": recall, "f1": f1, "fallback_rate": fallback_rate, "accuracy": accuracy}


def _thresholds(scores: list[float]) -> list[float]:
    finite = sorted({score for score in scores if math.isfinite(score)})
    if not finite:
        return [0.5]
    vals = [finite[0] - 1.0e-9, finite[-1] + 1.0e-9, 0.5]
    vals.extend(finite)
    vals.extend((a + b) * 0.5 for a, b in zip(finite, finite[1:]))
    return sorted(set(vals))


def _choose_threshold(episodes: list[dict[str, Any]], score_key: str, max_fallback: float) -> tuple[float, dict[str, float]]:
    labels = [int(row["failure_label"]) for row in episodes]
    scores = [float(row[score_key]) for row in episodes]
    best_t = 0.5
    best_m = _metrics(labels, scores, best_t)
    best_score = -1.0e9
    for threshold in _thresholds(scores):
        metric = _metrics(labels, scores, threshold)
        if metric["fallback_rate"] > max_fallback:
            continue
        score = metric["recall"] * 100.0 + metric["precision"] * 10.0 + metric["f1"] - metric["fallback_rate"]
        if score > best_score:
            best_score = score
            best_t = threshold
            best_m = metric
    return best_t, best_m


def _run_calibration(rows: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    run_labels = sorted({str(row["run_label"]) for row in rows})
    folds: list[dict[str, Any]] = []
    for heldout in run_labels:
        train = [row for row in rows if str(row["run_label"]) != heldout]
        test = [row for row in rows if str(row["run_label"]) == heldout]
        train_y = [int(row["failure_label"]) for row in train]
        if len(set(train_y)) < 2:
            folds.append({"heldout_run": heldout, "skipped": True, "reason": "train fold has one class"})
            continue
        train_x_raw = [[_float(row.get(key), 0.0) for key in FEATURE_KEYS] for row in train]
        test_x_raw = [[_float(row.get(key), 0.0) for key in FEATURE_KEYS] for row in test]
        train_x, test_x, mus, stds = _standardize(train_x_raw, test_x_raw)
        weights, bias = _fit_logistic(train_x, train_y, steps=int(args.steps), lr=float(args.lr), l2=float(args.l2))
        train_scores = _predict(train_x, weights, bias)
        test_scores = _predict(test_x, weights, bias)
        train_eps = _episode_scores(train, train_scores)
        test_eps = _episode_scores(test, test_scores)
        threshold, train_metric = _choose_threshold(train_eps, str(args.episode_score_key), float(args.max_train_fallback_rate))
        test_labels = [int(row["failure_label"]) for row in test_eps]
        test_scores_ep = [float(row[str(args.episode_score_key)]) for row in test_eps]
        test_metric = _metrics(test_labels, test_scores_ep, threshold)
        folds.append(
            {
                "heldout_run": heldout,
                "skipped": False,
                "train_transition_count": len(train),
                "test_transition_count": len(test),
                "train_episode_count": len(train_eps),
                "test_episode_count": len(test_eps),
                "train_failures": sum(int(row["failure_label"]) for row in train_eps),
                "test_failures": sum(int(row["failure_label"]) for row in test_eps),
                "threshold": threshold,
                "episode_score_key": str(args.episode_score_key),
                "train_metrics": train_metric,
                "test_metrics": test_metric,
                "test_predictions": [
                    {
                        **row,
                        "risk_score": float(row[str(args.episode_score_key)]),
                        "prediction": int(float(row[str(args.episode_score_key)]) >= threshold),
                    }
                    for row in test_eps
                ],
                "feature_importance": sorted(
                    [{"feature": key, "weight": weight, "abs_weight": abs(weight)} for key, weight in zip(FEATURE_KEYS, weights)],
                    key=lambda item: float(item["abs_weight"]),
                    reverse=True,
                )[:12],
                "standardization": {"mean": dict(zip(FEATURE_KEYS, mus)), "std": dict(zip(FEATURE_KEYS, stds))},
                "bias": bias,
            }
        )
    return folds


def _summary(rows: list[dict[str, Any]], episodes: list[dict[str, Any]], folds: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    metrics = [(fold.get("test_metrics") or {}) for fold in folds if not fold.get("skipped")]
    run_count = len({str(row["run_label"]) for row in episodes})
    failure_count = sum(int(row["failure_label"]) for row in episodes)
    min_precision = min((_float(m.get("precision")) for m in metrics), default=0.0)
    min_recall = min((_float(m.get("recall")) for m in metrics), default=0.0)
    max_fallback = max((_float(m.get("fallback_rate")) for m in metrics), default=1.0)
    mean_f1 = _mean([_float(m.get("f1")) for m in metrics])
    data_ready = (
        run_count >= int(args.min_runs_for_gate)
        and len(episodes) >= int(args.min_episodes_for_gate)
        and failure_count >= int(args.min_failures_for_gate)
    )
    qualified = (
        data_ready
        and len(metrics) == len(folds)
        and min_precision >= float(args.min_loro_precision)
        and min_recall >= float(args.min_loro_recall)
        and max_fallback <= float(args.max_loro_fallback_rate)
    )
    return {
        "transition_count": len(rows),
        "episode_count": len(episodes),
        "run_count": run_count,
        "failure_count": failure_count,
        "data_ready": bool(data_ready),
        "min_precision": min_precision,
        "min_recall": min_recall,
        "max_fallback_rate": max_fallback,
        "mean_f1": mean_f1,
        "qualified_for_guarded_rerun": bool(qualified),
        "online_gate_authorized": False,
        "decision": "a10b_transition_risk_calibrated_for_guarded_diagnostic_only" if qualified else "a10b_transition_risk_not_deployable",
        "required": {
            "min_runs_for_gate": int(args.min_runs_for_gate),
            "min_episodes_for_gate": int(args.min_episodes_for_gate),
            "min_failures_for_gate": int(args.min_failures_for_gate),
            "min_loro_precision": float(args.min_loro_precision),
            "min_loro_recall": float(args.min_loro_recall),
            "max_loro_fallback_rate": float(args.max_loro_fallback_rate),
        },
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    s = payload["summary"]
    lines = [
        "# MARVEL A10b Transition-Risk Critic Calibration",
        "",
        f"Schema: `{payload['schema']}`",
        f"Transitions: `{s['transition_count']}`",
        f"Episodes: `{s['episode_count']}`",
        f"Runs: `{s['run_count']}`",
        f"Failures: `{s['failure_count']}`",
        f"Decision: `{s['decision']}`",
        f"Qualified for guarded rerun: `{s['qualified_for_guarded_rerun']}`",
        f"Online gate authorized: `{s['online_gate_authorized']}`",
        "",
        "## Boundary",
        "",
        "This is an A10 consequence-risk critic calibration. It emits no online policy and does not authorize b80/b120/b160 or official MARVEL success claims.",
        "",
        "## LORO Summary",
        "",
        f"Min precision: `{s['min_precision']:.3f}`",
        f"Min recall: `{s['min_recall']:.3f}`",
        f"Max fallback rate: `{s['max_fallback_rate']:.3f}`",
        f"Mean F1: `{s['mean_f1']:.3f}`",
        "",
        "## Fold Details",
        "",
        "| Heldout | Train ep | Test ep | Test fail | Precision | Recall | Fallback |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for fold in payload.get("folds", []):
        metric = fold.get("test_metrics") or {}
        lines.append(
            "| `{heldout}` | {train_ep} | {test_ep} | {test_fail} | {precision:.3f} | {recall:.3f} | {fallback:.3f} |".format(
                heldout=fold.get("heldout_run"),
                train_ep=fold.get("train_episode_count", 0),
                test_ep=fold.get("test_episode_count", 0),
                test_fail=fold.get("test_failures", 0),
                precision=_float(metric.get("precision")),
                recall=_float(metric.get("recall")),
                fallback=_float(metric.get("fallback_rate")),
            )
        )
    lines.extend(["", "## Top Feature Importances", ""])
    for fold in payload.get("folds", [])[:3]:
        lines.append(f"### Heldout `{fold.get('heldout_run')}`")
        lines.append("")
        for item in fold.get("feature_importance", [])[:8]:
            lines.append(f"- `{item['feature']}`: {float(item['weight']):+.4f}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner-dir", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--failure-explored-delta", type=float, default=-0.05)
    parser.add_argument("--failure-overlap-delta", type=float, default=0.05)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--lr", type=float, default=0.08)
    parser.add_argument("--l2", type=float, default=0.05)
    parser.add_argument("--episode-score-key", choices=["risk_score_max", "risk_score_top10_mean", "risk_score_mean"], default="risk_score_top10_mean")
    parser.add_argument("--max-train-fallback-rate", type=float, default=0.45)
    parser.add_argument("--min-runs-for-gate", type=int, default=3)
    parser.add_argument("--min-episodes-for-gate", type=int, default=40)
    parser.add_argument("--min-failures-for-gate", type=int, default=10)
    parser.add_argument("--min-loro-precision", type=float, default=0.5)
    parser.add_argument("--min-loro-recall", type=float, default=0.8)
    parser.add_argument("--max-loro-fallback-rate", type=float, default=0.45)
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    transition_rows: list[dict[str, Any]] = []
    episode_rows: list[dict[str, Any]] = []
    for runner_arg in args.runner_dir:
        t_rows, e_rows = _load_runner_rows(_resolve(runner_arg), args)
        transition_rows.extend(t_rows)
        episode_rows.extend(e_rows)
    folds = _run_calibration(transition_rows, args)
    payload = {
        "schema": SCHEMA,
        "runner_dirs": [str(_resolve(path)) for path in args.runner_dir],
        "feature_keys": FEATURE_KEYS,
        "thresholds": {
            "failure_explored_delta": float(args.failure_explored_delta),
            "failure_overlap_delta": float(args.failure_overlap_delta),
        },
        "summary": _summary(transition_rows, episode_rows, folds, args),
        "folds": folds,
    }
    write_json(output_dir / "marvel_a10b_transition_risk_calibration.json", payload)
    _write_csv(output_dir / "marvel_a10b_transition_risk_episode_rows.csv", episode_rows)
    _write_markdown(output_dir / "marvel_a10b_transition_risk_calibration.md", payload)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "decision": payload["summary"]["decision"],
                "qualified_for_guarded_rerun": payload["summary"]["qualified_for_guarded_rerun"],
                "online_gate_authorized": payload["summary"]["online_gate_authorized"],
                "min_precision": payload["summary"]["min_precision"],
                "min_recall": payload["summary"]["min_recall"],
                "max_fallback_rate": payload["summary"]["max_fallback_rate"],
                "episode_count": payload["summary"]["episode_count"],
                "failure_count": payload["summary"]["failure_count"],
            },
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
