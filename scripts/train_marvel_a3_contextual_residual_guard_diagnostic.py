"""Context-rich residual no-degrade guard diagnostic for MARVEL A3.

This script is deliberately diagnostic-only. It combines already collected
same-seed residual-policy replay/index reports, builds balanced positive /
negative episode pairs, and tests whether non-leaking context features can
predict official no-degrade labels.

Forbidden leakage fields are not used as features:
candidate_metrics, quality_delta, explored_delta, success_delta, overlap_delta,
travel_ratio, and no_degrade_label components. They remain labels/report fields.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from mdqd.io import read_jsonl, write_json
from scripts.train_marvel_a2_transition_no_degrade_ranker_smoke import (
    _binary_metrics,
    _float,
    _regression_metrics,
    _standardize,
    project_root,
)


SCHEMA = "md_qd_swarm_marvel_a3_contextual_residual_guard_diagnostic_v1"
FORBIDDEN_FEATURE_FIELDS = [
    "candidate_metrics",
    "quality_delta",
    "explored_delta",
    "success_delta",
    "overlap_delta",
    "travel_ratio",
    "no_degrade_label",
]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index-report", action="append", required=True, help="Path to marvel_a2_transition_no_degrade_index_report.json")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-logp-prefix", type=int, default=48)
    parser.add_argument("--max-obs-prefix", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--landing-loss-weight", type=float, default=0.25)
    parser.add_argument("--val-pair-modulo", type=int, default=5)
    parser.add_argument("--val-pair-remainder", type=int, default=4)
    parser.add_argument(
        "--holdout-source-contains",
        default="",
        help="If set, use episodes whose source tag contains this string as validation; diagnostic for source/config holdout.",
    )
    parser.add_argument("--seed", type=int, default=260692)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    return parser


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _prefix(values: Any, width: int, *, pad: float = 0.0, low: float = -30.0, high: float = 30.0) -> list[float]:
    if not isinstance(values, list):
        values = []
    out = [max(low, min(high, _float(value, pad))) for value in values[:width]]
    if len(out) < width:
        out.extend([pad] * (width - len(out)))
    return out


def _stats(values: Any, *, low: float = -30.0, high: float = 30.0) -> list[float]:
    if not isinstance(values, list):
        values = []
    rows = [max(low, min(high, _float(value))) for value in values if math.isfinite(_float(value, float("nan")))]
    if not rows:
        return [0.0, 0.0, 0.0, 0.0, 0.0]
    mean = sum(rows) / len(rows)
    var = sum((value - mean) ** 2 for value in rows) / max(1, len(rows))
    nonzero = sum(1 for value in rows if abs(value) > 1.0e-9) / len(rows)
    return [mean, math.sqrt(var), min(rows), max(rows), nonzero]


def _logp_at(values: Any, index: Any, *, default: float = -30.0) -> float:
    if not isinstance(values, list):
        return default
    idx = int(_float(index, -1))
    if idx < 0 or idx >= len(values):
        return default
    return max(-30.0, min(0.0, _float(values[idx], default)))


def _prob_at(values: Any, index: Any, *, default: float = 0.0) -> float:
    if not isinstance(values, list):
        return default
    idx = int(_float(index, -1))
    if idx < 0 or idx >= len(values):
        return default
    return max(0.0, min(1.0, _float(values[idx], default)))


def _cell_features(cell: Any, *, width: int = 4) -> list[float]:
    parts = [0.0] * width
    if isinstance(cell, str):
        raw = cell.split("_")
        for idx in range(min(width, len(raw))):
            parts[idx] = _float(raw[idx]) / 5.0
    return parts


def _episode_key(row: dict[str, Any], tag: str) -> tuple[Any, ...]:
    key = row.get("episode_key")
    if isinstance(key, list):
        return (tag, *tuple(key))
    return (
        tag,
        row.get("route"),
        row.get("policy_id"),
        row.get("candidate_id"),
        row.get("map_index"),
        row.get("seed"),
    )


def _transition_key(row: dict[str, Any], tag: str) -> tuple[Any, ...]:
    return (
        tag,
        row.get("route"),
        row.get("policy_id"),
        row.get("candidate_id"),
        row.get("map_index"),
        row.get("seed"),
    )


def _safe_metric(metrics: Any, key: str, default: float = 0.0) -> float:
    return _float(metrics.get(key, default) if isinstance(metrics, dict) else default, default)


def _load_index_report(root: Path, report_path: Path) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    tag = report_path.parent.name
    transition_replay = _resolve(root, report["transition_replay"])
    index_path = _resolve(root, report["index_path"])
    transitions = list(read_jsonl(transition_replay))
    index_rows = list(read_jsonl(index_path))
    for row in transitions:
        row["_source_tag"] = tag
    for row in index_rows:
        row["_source_tag"] = tag
    return tag, transitions, index_rows


def _transition_context(transition: dict[str, Any], episode_progress: float, episode_stats: dict[str, float], *, logp_width: int, obs_width: int) -> list[float]:
    action = transition.get("action_contract") or {}
    logit = transition.get("logit_contract") or {}
    observation = transition.get("observation_contract") or {}
    descriptor = transition.get("descriptor_prime") or [0.5, 0.5, 0.5, 0.5]

    action_count = max(1.0, _float(action.get("action_count"), 1.0))
    valid_count = max(0.0, min(action_count, _float(action.get("valid_action_count"), action_count)))
    official_action = _float(action.get("official_action_index"), -1.0)
    candidate_action = _float(action.get("candidate_action_index"), -1.0)
    target_action = _float(action.get("target_action_index"), -1.0)
    residual_action = _float(action.get("residual_action_index"), -1.0)
    executed_action = _float(action.get("executed_action_index"), official_action)
    official_logp = logit.get("official_logp_prefix")
    candidate_logp = logit.get("candidate_logp_prefix")
    residual_logp = logit.get("residual_logp_prefix")
    target_prob = logit.get("target_prob_prefix")

    official_entropy = _float(logit.get("official_entropy")) / 5.0
    candidate_entropy = _float(logit.get("candidate_entropy")) / 5.0
    residual_entropy = _float(logit.get("residual_entropy")) / 5.0

    features: list[float] = []
    features.extend(_prefix(descriptor, 4, pad=0.5, low=0.0, high=1.0))
    features.extend(
        [
            _float(transition.get("step_index")) / 128.0,
            episode_progress,
            _float(transition.get("agent_id")) / 8.0,
            action_count / 128.0,
            valid_count / action_count,
            (action_count - valid_count) / action_count,
            official_action / action_count,
            candidate_action / action_count,
            target_action / action_count,
            residual_action / action_count if residual_action >= 0 else -1.0,
            executed_action / action_count,
            abs(candidate_action - official_action) / action_count,
            abs(target_action - official_action) / action_count,
            abs(residual_action - official_action) / action_count if residual_action >= 0 else 0.0,
            abs(executed_action - official_action) / action_count,
            1.0 if candidate_action != official_action else 0.0,
            1.0 if target_action != official_action else 0.0,
            1.0 if residual_action >= 0 and residual_action != official_action else 0.0,
            1.0 if executed_action != official_action else 0.0,
            official_entropy,
            candidate_entropy,
            residual_entropy,
            candidate_entropy - official_entropy,
            residual_entropy - official_entropy,
            _logp_at(official_logp, official_action),
            _logp_at(official_logp, executed_action),
            _logp_at(candidate_logp, executed_action),
            _logp_at(residual_logp, executed_action),
            _prob_at(target_prob, executed_action),
            _prob_at(target_prob, official_action),
            _prob_at(target_prob, candidate_action),
            _prob_at(target_prob, residual_action),
            episode_stats.get("mean_valid_ratio", 0.0),
            episode_stats.get("min_valid_ratio", 0.0),
            episode_stats.get("mean_action_diff", 0.0),
            episode_stats.get("mean_residual_entropy", 0.0),
            episode_stats.get("mean_frontier_sum", 0.0),
        ]
    )

    features.extend(_stats(official_logp, low=-30.0, high=0.0))
    features.extend(_stats(candidate_logp, low=-30.0, high=0.0))
    features.extend(_stats(residual_logp, low=-30.0, high=0.0))
    features.extend(_stats(target_prob, low=0.0, high=1.0))
    features.extend(_prefix(official_logp, logp_width, pad=-30.0, low=-30.0, high=0.0))
    features.extend(_prefix(candidate_logp, logp_width, pad=-30.0, low=-30.0, high=0.0))
    features.extend(_prefix(residual_logp, logp_width, pad=-30.0, low=-30.0, high=0.0))
    features.extend(_prefix(target_prob, logp_width, pad=0.0, low=0.0, high=1.0))

    node = observation.get("node_inputs_prefix")
    frontier = observation.get("frontier_distribution_prefix")
    current_edge = observation.get("current_edge_prefix")
    edge_padding = observation.get("edge_padding_mask_prefix")
    headings = observation.get("headings_visited_prefix")
    neighbor_headings = observation.get("neighbor_best_headings_prefix")
    features.extend(_stats(node, low=-10.0, high=10.0))
    features.extend(_stats(frontier, low=0.0, high=10.0))
    features.extend(_stats(current_edge, low=0.0, high=400.0))
    features.extend(_stats(edge_padding, low=0.0, high=1.0))
    features.extend(_stats(headings, low=0.0, high=1.0))
    features.extend(_stats(neighbor_headings, low=0.0, high=1.0))
    features.extend(_prefix(node, obs_width, pad=0.0, low=-10.0, high=10.0))
    features.extend(_prefix(frontier, obs_width, pad=0.0, low=0.0, high=10.0))
    features.extend(_prefix(current_edge, obs_width, pad=0.0, low=0.0, high=400.0))
    features.extend(_prefix(edge_padding, obs_width, pad=1.0, low=0.0, high=1.0))
    features.extend(_prefix(headings, obs_width, pad=0.0, low=0.0, high=1.0))
    features.extend(_prefix(neighbor_headings, obs_width, pad=0.0, low=0.0, high=1.0))
    return features


def _basic_transition_stats(rows: list[dict[str, Any]]) -> dict[str, float]:
    valid_ratios: list[float] = []
    action_diffs: list[float] = []
    residual_entropies: list[float] = []
    frontier_sums: list[float] = []
    for row in rows:
        action = row.get("action_contract") or {}
        logit = row.get("logit_contract") or {}
        obs = row.get("observation_contract") or {}
        action_count = max(1.0, _float(action.get("action_count"), 1.0))
        valid_ratios.append(_float(action.get("valid_action_count"), action_count) / action_count)
        official_action = _float(action.get("official_action_index"), -1.0)
        executed_action = _float(action.get("executed_action_index"), official_action)
        action_diffs.append(abs(executed_action - official_action) / action_count)
        residual_entropies.append(_float(logit.get("residual_entropy")) / 5.0)
        frontier = obs.get("frontier_distribution_prefix")
        frontier_sums.append(sum(max(0.0, _float(value)) for value in frontier) / 100.0 if isinstance(frontier, list) else 0.0)

    def mean(values: list[float]) -> float:
        return sum(values) / max(1, len(values))

    return {
        "mean_valid_ratio": mean(valid_ratios),
        "min_valid_ratio": min(valid_ratios) if valid_ratios else 0.0,
        "mean_action_diff": mean(action_diffs),
        "mean_residual_entropy": mean(residual_entropies),
        "mean_frontier_sum": mean(frontier_sums),
    }


def _episode_match_cost(negative: dict[str, Any], positive: dict[str, Any]) -> float:
    cost = 0.0
    cost += 0.0 if negative.get("map_index") == positive.get("map_index") else 3.0
    cost += 0.0 if negative.get("candidate_id") == positive.get("candidate_id") else 1.0
    cost += 0.0 if negative.get("target_cell") == positive.get("target_cell") else 0.5
    cost += sum(
        abs(_float(a, 0.5) - _float(b, 0.5))
        for a, b in zip(negative.get("descriptor_prime") or [], positive.get("descriptor_prime") or [])
    )
    return cost


def _build_episode_pairs(episodes: dict[tuple[Any, ...], dict[str, Any]]) -> list[tuple[tuple[Any, ...], tuple[Any, ...], float]]:
    positives = [(key, row) for key, row in episodes.items() if row.get("no_degrade")]
    negatives = [(key, row) for key, row in episodes.items() if not row.get("no_degrade")]
    positives_available = list(positives)
    pairs: list[tuple[tuple[Any, ...], tuple[Any, ...], float]] = []
    for negative_key, negative in sorted(negatives, key=lambda item: (str(item[1].get("map_index")), str(item[1].get("candidate_id")))):
        if not positives_available:
            break
        best_idx = min(range(len(positives_available)), key=lambda idx: _episode_match_cost(negative, positives_available[idx][1]))
        positive_key, positive = positives_available.pop(best_idx)
        pairs.append((negative_key, positive_key, _episode_match_cost(negative, positive)))
    return pairs


def _aggregate_episode(rows: list[dict[str, Any]], scores: list[float], landing_pred: list[float]) -> tuple[list[float], list[float], list[float], list[float]]:
    grouped: dict[tuple[Any, ...], dict[str, Any]] = defaultdict(lambda: {"scores": [], "landing": [], "label": 0.0, "landing_label": 0.0})
    for row, score, landing in zip(rows, scores, landing_pred):
        key = tuple(row["episode_key"])
        grouped[key]["scores"].append(float(score))
        grouped[key]["landing"].append(float(landing))
        grouped[key]["label"] = float(row["no_degrade"])
        grouped[key]["landing_label"] = float(row["landing_l2"])
    episode_scores: list[float] = []
    episode_labels: list[float] = []
    episode_landing_pred: list[float] = []
    episode_landing_labels: list[float] = []
    for item in grouped.values():
        episode_scores.append(sum(item["scores"]) / len(item["scores"]))
        episode_labels.append(float(item["label"]))
        episode_landing_pred.append(sum(item["landing"]) / len(item["landing"]))
        episode_landing_labels.append(float(item["landing_label"]))
    return episode_scores, episode_labels, episode_landing_pred, episode_landing_labels


def _binary_metrics_at_threshold(scores: list[float], labels: list[float], threshold: float) -> dict[str, float]:
    if not labels:
        return {}
    pred = [1.0 if score >= float(threshold) else 0.0 for score in scores]
    tp = sum(1 for p, y in zip(pred, labels) if p == 1 and y == 1)
    tn = sum(1 for p, y in zip(pred, labels) if p == 0 and y == 0)
    fp = sum(1 for p, y in zip(pred, labels) if p == 1 and y == 0)
    fn = sum(1 for p, y in zip(pred, labels) if p == 0 and y == 1)
    positives = sum(1 for y in labels if y == 1.0)
    negatives = len(labels) - positives
    tpr = tp / max(1, positives)
    tnr = tn / max(1, negatives)
    precision = tp / max(1, tp + fp)
    recall = tpr
    f1 = 2 * precision * recall / max(1.0e-9, precision + recall)
    pairwise = _binary_metrics(scores, labels)
    return {
        "threshold": float(threshold),
        "accuracy": float((tp + tn) / max(1, len(labels))),
        "balanced_accuracy": float(0.5 * (tpr + tnr)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "positive_rate": float(positives / max(1, len(labels))),
        "predicted_positive_rate": float(sum(pred) / max(1, len(pred))),
        "pairwise_auc": float(pairwise.get("pairwise_auc", 0.0)),
        "pairwise_pairs": float(pairwise.get("pairwise_pairs", 0.0)),
    }


def _calibrate_threshold(scores: list[float], labels: list[float]) -> dict[str, Any]:
    if not scores or len(set(labels)) < 2:
        return {
            "threshold": 0.5,
            "train_metrics": _binary_metrics_at_threshold(scores, labels, 0.5),
            "reason": "insufficient_label_diversity",
        }
    candidates = sorted(set([0.0, 0.5, 1.0] + [float(score) for score in scores]))
    mids: list[float] = []
    for idx in range(len(candidates) - 1):
        mids.append(0.5 * (candidates[idx] + candidates[idx + 1]))
    thresholds = sorted(set(candidates + mids))
    best_threshold = 0.5
    best_metrics = _binary_metrics_at_threshold(scores, labels, best_threshold)

    def key(metrics: dict[str, float]) -> tuple[float, float, float, float]:
        return (
            metrics.get("balanced_accuracy", 0.0),
            metrics.get("recall", 0.0),
            metrics.get("precision", 0.0),
            metrics.get("f1", 0.0),
        )

    for threshold in thresholds:
        metrics = _binary_metrics_at_threshold(scores, labels, threshold)
        if key(metrics) > key(best_metrics):
            best_threshold = float(threshold)
            best_metrics = metrics
    return {
        "threshold": best_threshold,
        "train_metrics": best_metrics,
        "reason": "train_balanced_accuracy_max",
    }


def _balanced_pair_capacity(keys: set[tuple[Any, ...]], episodes: dict[tuple[Any, ...], dict[str, Any]]) -> int:
    positives = sum(1 for key in keys if bool(episodes.get(key, {}).get("no_degrade")))
    negatives = sum(1 for key in keys if not bool(episodes.get(key, {}).get("no_degrade")))
    return min(positives, negatives)


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    output_dir = _resolve(root, args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    random.seed(int(args.seed))
    all_transitions: dict[str, list[dict[str, Any]]] = {}
    all_index_rows: list[dict[str, Any]] = []
    input_reports: list[dict[str, Any]] = []
    for raw_report in args.index_report:
        report_path = _resolve(root, raw_report)
        tag, transitions, index_rows = _load_index_report(root, report_path)
        all_transitions[tag] = transitions
        all_index_rows.extend(index_rows)
        input_reports.append(
            {
                "tag": tag,
                "report": str(report_path),
                "transition_count": len(transitions),
                "index_count": len(index_rows),
            }
        )

    transitions_by_episode: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for tag, transitions in all_transitions.items():
        for transition in transitions:
            transitions_by_episode[_transition_key(transition, tag)].append(transition)
    episode_stats = {key: _basic_transition_stats(rows) for key, rows in transitions_by_episode.items()}
    max_step_by_episode = {
        key: max((_float(row.get("step_index")) for row in rows), default=0.0)
        for key, rows in transitions_by_episode.items()
    }

    episodes: dict[tuple[Any, ...], dict[str, Any]] = {}
    for index in all_index_rows:
        tag = str(index["_source_tag"])
        key = _episode_key(index, tag)
        if key not in episodes:
            official_metrics = index.get("official_checkpoint_metrics") or {}
            episodes[key] = {
                "episode_key": key,
                "source_tag": tag,
                "candidate_id": index.get("candidate_id"),
                "map_index": index.get("map_index"),
                "seed": index.get("seed"),
                "target_cell": index.get("target_cell"),
                "realized_cell": index.get("realized_cell"),
                "descriptor_prime": index.get("descriptor_prime") or [],
                "no_degrade": bool(index.get("no_degrade_label")),
                "landing_l2": _float(index.get("landing_l2")),
                "official_explored_rate": _safe_metric(official_metrics, "explored_rate"),
                "official_success_rate": _safe_metric(official_metrics, "success_rate"),
                "official_travel_dist": _safe_metric(official_metrics, "travel_dist") / 1000.0,
                "official_overlap": _safe_metric(official_metrics, "mean_overlap_ratio", _safe_metric(official_metrics, "final_overlap_ratio")),
            }

    pairs = _build_episode_pairs(episodes)
    train_keys: set[tuple[Any, ...]] = set()
    val_keys: set[tuple[Any, ...]] = set()
    split_mode = "pair_modulo"
    holdout_substring = str(args.holdout_source_contains or "")
    if holdout_substring:
        split_mode = f"source_holdout:{holdout_substring}"
        for key, episode in episodes.items():
            source_tag = str(episode.get("source_tag", ""))
            if holdout_substring in source_tag:
                val_keys.add(key)
            else:
                train_keys.add(key)
    else:
        for pair_id, (neg_key, pos_key, _cost) in enumerate(pairs):
            split_val = pair_id % int(args.val_pair_modulo) == int(args.val_pair_remainder)
            target = val_keys if split_val else train_keys
            target.add(neg_key)
            target.add(pos_key)

    rows: list[dict[str, Any]] = []
    transition_lookup_by_tag = all_transitions
    for index in all_index_rows:
        tag = str(index["_source_tag"])
        episode_key = _episode_key(index, tag)
        if episode_key not in train_keys and episode_key not in val_keys:
            continue
        transition_index = int(index.get("transition_index", -1))
        transitions = transition_lookup_by_tag.get(tag) or []
        if transition_index < 0 or transition_index >= len(transitions):
            continue
        transition = transitions[transition_index]
        base_key = _transition_key(transition, tag)
        max_step = max(1.0, max_step_by_episode.get(base_key, 0.0))
        progress = _float(transition.get("step_index")) / max_step
        features = []
        episode = episodes[episode_key]
        features.extend(_cell_features(episode.get("target_cell")))
        features.extend(_cell_features(episode.get("realized_cell")))
        features.extend(
            [
                _float(episode.get("map_index")) / 100.0,
                _float(episode.get("official_explored_rate")),
                _float(episode.get("official_success_rate")),
                _float(episode.get("official_travel_dist")),
                _float(episode.get("official_overlap")),
            ]
        )
        features.extend(
            _transition_context(
                transition,
                progress,
                episode_stats.get(base_key, {}),
                logp_width=int(args.max_logp_prefix),
                obs_width=int(args.max_obs_prefix),
            )
        )
        rows.append(
            {
                "features": features,
                "no_degrade": 1.0 if episode["no_degrade"] else 0.0,
                "landing_l2": float(episode["landing_l2"]),
                "episode_key": episode_key,
                "candidate_id": str(episode.get("candidate_id", "")),
                "map_index": int(_float(episode.get("map_index"), -1)),
                "source_tag": tag,
                "transition_index": transition_index,
            }
        )

    train_rows = [row for row in rows if tuple(row["episode_key"]) in train_keys]
    val_rows = [row for row in rows if tuple(row["episode_key"]) in val_keys]
    if not train_rows or not val_rows:
        report = {
            "schema": SCHEMA,
            "input_reports": input_reports,
            "episode_count": len(episodes),
            "positive_episode_count": sum(1 for row in episodes.values() if row.get("no_degrade")),
            "negative_episode_count": sum(1 for row in episodes.values() if not row.get("no_degrade")),
            "pair_count": len(pairs),
            "train_pair_count": len(train_keys) // 2,
            "val_pair_count": len(val_keys) // 2,
            "split_mode": split_mode,
            "diagnostic": {
                "diagnostic_signal": False,
                "allow_full_sac": False,
                "allow_budget_scaleup": False,
                "reason": "empty_train_or_val_split",
            },
            "forbidden_feature_fields_excluded": FORBIDDEN_FEATURE_FIELDS,
        }
        write_json(output_dir / "marvel_a3_contextual_residual_guard.json", report)
        (output_dir / "marvel_a3_contextual_residual_guard.md").write_text(
            "# MARVEL A3 Contextual Residual Guard Diagnostic\n\n"
            "No train/val split could be constructed. Full SAC remains blocked.\n",
            encoding="utf-8",
        )
        print(json.dumps(report["diagnostic"], indent=2, sort_keys=True))
        return 0

    import torch

    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))

    train_x, val_x, scaler = _standardize([row["features"] for row in train_rows], [row["features"] for row in val_rows])
    x_train = torch.tensor(train_x, dtype=torch.float32, device=device)
    x_val = torch.tensor(val_x, dtype=torch.float32, device=device)
    y_cls_train = torch.tensor([row["no_degrade"] for row in train_rows], dtype=torch.float32, device=device).reshape(-1, 1)
    y_cls_val = torch.tensor([row["no_degrade"] for row in val_rows], dtype=torch.float32, device=device).reshape(-1, 1)
    y_land_train = torch.tensor([row["landing_l2"] for row in train_rows], dtype=torch.float32, device=device).reshape(-1, 1)
    y_land_val = torch.tensor([row["landing_l2"] for row in val_rows], dtype=torch.float32, device=device).reshape(-1, 1)
    positive_count = float(y_cls_train.sum().item())
    negative_count = float(y_cls_train.numel() - positive_count)
    pos_weight = torch.tensor([negative_count / max(1.0, positive_count)], dtype=torch.float32, device=device)
    landing_mean = float(y_land_train.mean().detach().cpu().item())

    model = torch.nn.Sequential(
        torch.nn.Linear(x_train.shape[1], int(args.hidden_dim)),
        torch.nn.ReLU(),
        torch.nn.Dropout(p=0.08),
        torch.nn.Linear(int(args.hidden_dim), int(args.hidden_dim)),
        torch.nn.ReLU(),
        torch.nn.Linear(int(args.hidden_dim), 2),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.learning_rate), weight_decay=float(args.weight_decay))
    losses: list[float] = []
    for _epoch in range(int(args.epochs)):
        order = torch.randperm(x_train.shape[0], device=device)
        output = model(x_train[order])
        cls_loss = torch.nn.functional.binary_cross_entropy_with_logits(output[:, :1], y_cls_train[order], pos_weight=pos_weight)
        landing_loss = torch.nn.functional.smooth_l1_loss(output[:, 1:2].sigmoid(), y_land_train[order])
        loss = cls_loss + float(args.landing_loss_weight) * landing_loss
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu().item()))

    model.eval()
    with torch.no_grad():
        train_output = model(x_train)
        val_output = model(x_val)
    train_scores = [float(v) for v in train_output[:, 0].sigmoid().detach().cpu().tolist()]
    val_scores = [float(v) for v in val_output[:, 0].sigmoid().detach().cpu().tolist()]
    train_landing_pred = [float(v) for v in train_output[:, 1].sigmoid().detach().cpu().tolist()]
    val_landing_pred = [float(v) for v in val_output[:, 1].sigmoid().detach().cpu().tolist()]
    train_episode_scores, train_episode_labels, train_episode_landing_pred, train_episode_landing = _aggregate_episode(train_rows, train_scores, train_landing_pred)
    val_episode_scores, val_episode_labels, val_episode_landing_pred, val_episode_landing = _aggregate_episode(val_rows, val_scores, val_landing_pred)
    train_cls_metrics = _binary_metrics(train_episode_scores, train_episode_labels)
    val_cls_metrics = _binary_metrics(val_episode_scores, val_episode_labels)
    threshold_calibration = _calibrate_threshold(train_episode_scores, train_episode_labels)
    calibrated_threshold = float(threshold_calibration["threshold"])
    val_calibrated_cls_metrics = _binary_metrics_at_threshold(
        val_episode_scores,
        val_episode_labels,
        calibrated_threshold,
    )
    train_landing_metrics = _regression_metrics(train_episode_landing_pred, train_episode_landing, landing_mean)
    val_landing_metrics = _regression_metrics(val_episode_landing_pred, val_episode_landing, landing_mean)
    train_pair_count = _balanced_pair_capacity(train_keys, episodes)
    val_pair_count = _balanced_pair_capacity(val_keys, episodes)
    val_has_both_labels = len(set(val_episode_labels)) >= 2
    diagnostic_signal = bool(
        len(pairs) >= 4
        and (val_pair_count >= 2 or bool(holdout_substring))
        and val_has_both_labels
        and val_calibrated_cls_metrics.get("balanced_accuracy", 0.0) > 0.55
        and val_calibrated_cls_metrics.get("recall", 0.0) > 0.55
        and val_calibrated_cls_metrics.get("pairwise_auc", 0.0) > 0.6
    )
    report = {
        "schema": SCHEMA,
        "input_reports": input_reports,
        "output_dir": str(output_dir),
        "device": str(device),
        "episode_count": len(episodes),
        "positive_episode_count": sum(1 for row in episodes.values() if row.get("no_degrade")),
        "negative_episode_count": sum(1 for row in episodes.values() if not row.get("no_degrade")),
        "pair_count": len(pairs),
        "train_pair_count": train_pair_count,
        "val_pair_count": val_pair_count,
        "split_mode": split_mode,
        "holdout_source_contains": holdout_substring,
        "val_has_both_labels": val_has_both_labels,
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "feature_dim": int(x_train.shape[1]),
        "source_tag_counts": dict(Counter(row["source_tag"] for row in rows)),
        "train_episode_classification": train_cls_metrics,
        "val_episode_classification": val_cls_metrics,
        "threshold_calibration": threshold_calibration,
        "val_episode_classification_calibrated": val_calibrated_cls_metrics,
        "train_episode_landing": train_landing_metrics,
        "val_episode_landing": val_landing_metrics,
        "final_loss": losses[-1] if losses else None,
        "diagnostic": {
            "diagnostic_signal": diagnostic_signal,
            "allow_full_sac": False,
            "allow_budget_scaleup": False,
            "allow_more_official_active_replay": False,
            "boundary": "Context-rich residual guard diagnostic only; not MARVEL P0 official alignment.",
        },
        "forbidden_feature_fields_excluded": FORBIDDEN_FEATURE_FIELDS,
        "scaler": scaler,
    }
    torch.save({"model": model.state_dict(), "report": report}, output_dir / "marvel_a3_contextual_residual_guard.pt")
    write_json(output_dir / "marvel_a3_contextual_residual_guard.json", report)
    lines = [
        "# MARVEL A3 Contextual Residual Guard Diagnostic",
        "",
        f"Episodes: `{report['episode_count']}`",
        f"Positive / negative episodes: `{report['positive_episode_count']}` / `{report['negative_episode_count']}`",
        f"Matched pairs: `{report['pair_count']}`",
        f"Train / val pairs: `{train_pair_count}` / `{val_pair_count}`",
        f"Split mode: `{split_mode}`",
        f"Train / val rows: `{len(train_rows)}` / `{len(val_rows)}`",
        f"Feature dim: `{report['feature_dim']}`",
        "",
        "## Episode-Aggregated Validation",
        "",
        f"- no-degrade balanced accuracy: `{val_cls_metrics.get('balanced_accuracy')}`",
        f"- no-degrade pairwise AUC: `{val_cls_metrics.get('pairwise_auc')}`",
        f"- calibrated threshold: `{calibrated_threshold}`",
        f"- calibrated no-degrade balanced accuracy: `{val_calibrated_cls_metrics.get('balanced_accuracy')}`",
        f"- calibrated no-degrade recall: `{val_calibrated_cls_metrics.get('recall')}`",
        f"- landing MAE: `{val_landing_metrics.get('mae')}`",
        f"- landing mean-baseline MAE: `{val_landing_metrics.get('baseline_mean_mae')}`",
        f"- landing pairwise accuracy: `{val_landing_metrics.get('pairwise_accuracy')}`",
        "",
        "## Boundary",
        "",
        f"- diagnostic signal: `{diagnostic_signal}`",
        f"- validation has both labels: `{val_has_both_labels}`",
        "- allow full SAC: `False`",
        "- allow budget scale-up: `False`",
        f"- forbidden feature fields excluded: `{', '.join(FORBIDDEN_FEATURE_FIELDS)}`",
    ]
    (output_dir / "marvel_a3_contextual_residual_guard.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "diagnostic": report["diagnostic"],
                "pair_count": len(pairs),
                "val_episode_classification": val_cls_metrics,
                "val_episode_classification_calibrated": val_calibrated_cls_metrics,
                "val_episode_landing": val_landing_metrics,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
