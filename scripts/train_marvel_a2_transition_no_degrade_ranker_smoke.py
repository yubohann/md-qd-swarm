"""Train a transition-level A2/C1 no-degrade / landing ranker smoke.

This joins A1 transition replay with the A2 transition no-degrade index. The
gate is evaluated on held-out maps and on episode-aggregated predictions, so
repeated transitions from the same episode cannot by themselves justify full
SAC.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from mdqd.io import read_jsonl, write_json


SCHEMA = "md_qd_swarm_marvel_a2_transition_no_degrade_ranker_smoke_v1"


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transition-replay", required=True)
    parser.add_argument("--transition-index", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-logp-prefix", type=int, default=48)
    parser.add_argument("--max-obs-prefix", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--landing-loss-weight", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=260670)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _prefix(values: Any, width: int, *, pad: float = 0.0, low: float = -30.0, high: float = 30.0) -> list[float]:
    if not isinstance(values, list):
        values = []
    out = [max(low, min(high, _float(value, pad))) for value in values[:width]]
    if len(out) < width:
        out.extend([pad] * (width - len(out)))
    return out


def _build_rows(transition_rows: list[dict[str, Any]], index_rows: list[dict[str, Any]], *, logp_width: int, obs_width: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index in index_rows:
        transition_index = int(index.get("transition_index", -1))
        if transition_index < 0 or transition_index >= len(transition_rows):
            continue
        transition = transition_rows[transition_index]
        action = transition.get("action_contract") or {}
        logit = transition.get("logit_contract") or {}
        observation = transition.get("observation_contract") or {}
        descriptor = transition.get("descriptor_prime") or [0.5, 0.5, 0.5, 0.5]
        action_count = max(1.0, _float(action.get("action_count"), 1.0))
        valid_count = _float(action.get("valid_action_count"), action_count)
        official_action = _float(action.get("official_action_index")) / action_count
        candidate_action = _float(action.get("candidate_action_index")) / action_count
        target_action = _float(action.get("target_action_index")) / action_count
        features: list[float] = []
        features.extend(_prefix(descriptor, 4, pad=0.5, low=0.0, high=1.0))
        features.extend(
            [
                _float(transition.get("step_index")) / 128.0,
                _float(transition.get("agent_id")) / 8.0,
                action_count / 128.0,
                valid_count / action_count,
                official_action,
                candidate_action,
                target_action,
                abs(candidate_action - official_action),
                _float(logit.get("official_entropy")) / 5.0,
                _float(logit.get("candidate_entropy")) / 5.0,
            ]
        )
        features.extend(_prefix(logit.get("official_logp_prefix"), logp_width, pad=-30.0, low=-30.0, high=0.0))
        features.extend(_prefix(logit.get("candidate_logp_prefix"), logp_width, pad=-30.0, low=-30.0, high=0.0))
        features.extend(_prefix(logit.get("target_prob_prefix"), logp_width, pad=0.0, low=0.0, high=1.0))
        features.extend(_prefix(observation.get("node_inputs_prefix"), obs_width, pad=0.0, low=-10.0, high=10.0))
        features.extend(_prefix(observation.get("frontier_distribution_prefix"), obs_width, pad=0.0, low=-10.0, high=10.0))
        features.extend(_prefix(observation.get("current_edge_prefix"), obs_width, pad=0.0, low=-10.0, high=400.0))
        features.extend(_prefix(observation.get("edge_padding_mask_prefix"), obs_width, pad=1.0, low=0.0, high=1.0))
        features.extend(_prefix(observation.get("headings_visited_prefix"), obs_width, pad=0.0, low=0.0, high=1.0))
        features.extend(_prefix(observation.get("neighbor_best_headings_prefix"), obs_width, pad=0.0, low=0.0, high=1.0))
        rows.append(
            {
                "features": features,
                "no_degrade": 1.0 if index.get("no_degrade_label") else 0.0,
                "landing_l2": _float(index.get("landing_l2")),
                "quality_delta": _float(index.get("quality_delta")),
                "map_index": int(index.get("map_index", -1)),
                "episode_key": tuple(index.get("episode_key") or []),
                "transition_index": transition_index,
                "candidate_id": str(index.get("candidate_id", "")),
            }
        )
    return rows


def _split_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train = [row for row in rows if int(row["map_index"]) % 5 != 4]
    val = [row for row in rows if int(row["map_index"]) % 5 == 4]
    if train and val:
        return train, val
    shuffled = list(rows)
    random.shuffle(shuffled)
    split = max(1, int(0.8 * len(shuffled)))
    return shuffled[:split], shuffled[split:]


def _standardize(train_x: list[list[float]], val_x: list[list[float]]) -> tuple[list[list[float]], list[list[float]], dict[str, list[float]]]:
    width = len(train_x[0])
    mean: list[float] = []
    std: list[float] = []
    for idx in range(width):
        values = [row[idx] for row in train_x]
        mu = sum(values) / len(values)
        var = sum((value - mu) ** 2 for value in values) / max(1, len(values))
        sigma = math.sqrt(var) if var > 1.0e-12 else 1.0
        mean.append(mu)
        std.append(sigma)

    def apply(rows: list[list[float]]) -> list[list[float]]:
        return [[(row[idx] - mean[idx]) / std[idx] for idx in range(width)] for row in rows]

    return apply(train_x), apply(val_x), {"mean": mean, "std": std}


def _binary_metrics(scores: list[float], labels: list[float]) -> dict[str, float]:
    if not labels:
        return {}
    pred = [1.0 if score >= 0.5 else 0.0 for score in scores]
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
    pair_correct = 0
    pair_total = 0
    for i in range(len(scores)):
        for j in range(i + 1, len(scores)):
            if labels[i] == labels[j]:
                continue
            pair_total += 1
            if (labels[i] > labels[j] and scores[i] > scores[j]) or (labels[i] < labels[j] and scores[i] < scores[j]):
                pair_correct += 1
    return {
        "accuracy": float((tp + tn) / max(1, len(labels))),
        "balanced_accuracy": float(0.5 * (tpr + tnr)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "positive_rate": float(positives / max(1, len(labels))),
        "pairwise_auc": float(pair_correct / pair_total) if pair_total else 0.0,
        "pairwise_pairs": float(pair_total),
    }


def _regression_metrics(pred: list[float], labels: list[float], baseline: float, *, lower_better: bool = True) -> dict[str, float]:
    mae = sum(abs(p - y) for p, y in zip(pred, labels)) / max(1, len(labels))
    baseline_mae = sum(abs(baseline - y) for y in labels) / max(1, len(labels))
    pair_correct = 0
    pair_total = 0
    for i in range(len(pred)):
        for j in range(i + 1, len(pred)):
            label_delta = labels[i] - labels[j]
            pred_delta = pred[i] - pred[j]
            if abs(label_delta) <= 1.0e-9:
                continue
            pair_total += 1
            if lower_better:
                ok = (label_delta < 0 and pred_delta < 0) or (label_delta > 0 and pred_delta > 0)
            else:
                ok = (label_delta > 0 and pred_delta > 0) or (label_delta < 0 and pred_delta < 0)
            pair_correct += int(ok)
    return {
        "mae": float(mae),
        "baseline_mean_mae": float(baseline_mae),
        "mae_delta_vs_baseline": float(baseline_mae - mae),
        "pairwise_accuracy": float(pair_correct / pair_total) if pair_total else 0.0,
        "pairwise_pairs": float(pair_total),
    }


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


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    transition_replay = Path(args.transition_replay)
    if not transition_replay.is_absolute():
        transition_replay = root / transition_replay
    transition_index = Path(args.transition_index)
    if not transition_index.is_absolute():
        transition_index = root / transition_index
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    import torch

    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))

    transition_rows = read_jsonl(transition_replay)
    index_rows = read_jsonl(transition_index)
    rows = _build_rows(
        transition_rows,
        index_rows,
        logp_width=int(args.max_logp_prefix),
        obs_width=int(args.max_obs_prefix),
    )
    if not rows:
        raise RuntimeError("No transition no-degrade rows")
    train_rows, val_rows = _split_rows(rows)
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
        torch.nn.Dropout(p=0.05),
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
    train_cls = [float(row["no_degrade"]) for row in train_rows]
    val_cls = [float(row["no_degrade"]) for row in val_rows]
    train_landing = [float(row["landing_l2"]) for row in train_rows]
    val_landing = [float(row["landing_l2"]) for row in val_rows]
    val_episode_scores, val_episode_labels, val_episode_landing_pred, val_episode_landing = _aggregate_episode(
        val_rows,
        val_scores,
        val_landing_pred,
    )
    train_episode_scores, train_episode_labels, train_episode_landing_pred, train_episode_landing = _aggregate_episode(
        train_rows,
        train_scores,
        train_landing_pred,
    )
    train_cls_metrics = _binary_metrics(train_scores, train_cls)
    val_cls_metrics = _binary_metrics(val_scores, val_cls)
    train_episode_cls_metrics = _binary_metrics(train_episode_scores, train_episode_labels)
    val_episode_cls_metrics = _binary_metrics(val_episode_scores, val_episode_labels)
    train_landing_metrics = _regression_metrics(train_landing_pred, train_landing, landing_mean)
    val_landing_metrics = _regression_metrics(val_landing_pred, val_landing, landing_mean)
    train_episode_landing_metrics = _regression_metrics(train_episode_landing_pred, train_episode_landing, landing_mean)
    val_episode_landing_metrics = _regression_metrics(val_episode_landing_pred, val_episode_landing, landing_mean)
    pass_no_degrade = bool(
        val_episode_cls_metrics.get("balanced_accuracy", 0.0) > 0.5
        and val_episode_cls_metrics.get("pairwise_auc", 0.0) > 0.55
    )
    pass_landing = bool(
        val_episode_landing_metrics.get("mae", float("inf")) < val_episode_landing_metrics.get("baseline_mean_mae", 0.0)
        and val_episode_landing_metrics.get("pairwise_accuracy", 0.0) >= 0.55
    )
    allow_more_official_active_replay = bool(pass_no_degrade and pass_landing)
    report = {
        "schema": SCHEMA,
        "transition_replay": str(transition_replay),
        "transition_index": str(transition_index),
        "output_dir": str(output_dir),
        "device": str(device),
        "row_count": len(rows),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_episode_count": len(train_episode_labels),
        "val_episode_count": len(val_episode_labels),
        "feature_dim": int(x_train.shape[1]),
        "train_positive_rate": float(sum(train_cls) / max(1, len(train_cls))),
        "val_positive_rate": float(sum(val_cls) / max(1, len(val_cls))),
        "train_episode_positive_rate": float(sum(train_episode_labels) / max(1, len(train_episode_labels))),
        "val_episode_positive_rate": float(sum(val_episode_labels) / max(1, len(val_episode_labels))),
        "landing_train_mean_baseline": landing_mean,
        "epochs": int(args.epochs),
        "final_loss": losses[-1] if losses else None,
        "losses": losses,
        "train_transition_classification": train_cls_metrics,
        "val_transition_classification": val_cls_metrics,
        "train_episode_classification": train_episode_cls_metrics,
        "val_episode_classification": val_episode_cls_metrics,
        "train_transition_landing": train_landing_metrics,
        "val_transition_landing": val_landing_metrics,
        "train_episode_landing": train_episode_landing_metrics,
        "val_episode_landing": val_episode_landing_metrics,
        "gate": {
            "pass_no_degrade_ranker": pass_no_degrade,
            "pass_landing_head": pass_landing,
            "allow_more_official_active_replay": allow_more_official_active_replay,
            "allow_full_sac": False,
            "decision": "collect_more_official_active_replay" if allow_more_official_active_replay else "transition_ranker_failed_keep_full_sac_blocked",
        },
        "claim_boundary": "Transition-level smoke on A1 short-horizon replay; not full SAC and not P0 official benchmark success.",
        "scaler": scaler,
    }
    torch.save({"model": model.state_dict(), "report": report}, output_dir / "marvel_a2_transition_no_degrade_ranker.pt")
    write_json(output_dir / "marvel_a2_transition_no_degrade_ranker.json", report)
    lines = [
        "# MARVEL A2/C1 Transition No-Degrade Ranker Smoke",
        "",
        f"Transition rows train/val: `{report['train_rows']}` / `{report['val_rows']}`",
        f"Episodes train/val: `{report['train_episode_count']}` / `{report['val_episode_count']}`",
        f"Feature dim: `{report['feature_dim']}`",
        "",
        "## Episode-Aggregated Validation",
        "",
        f"- positive rate: `{report['val_episode_positive_rate']}`",
        f"- no-degrade balanced accuracy: `{val_episode_cls_metrics.get('balanced_accuracy')}`",
        f"- no-degrade pairwise AUC: `{val_episode_cls_metrics.get('pairwise_auc')}`",
        f"- landing MAE: `{val_episode_landing_metrics.get('mae')}`",
        f"- landing mean-baseline MAE: `{val_episode_landing_metrics.get('baseline_mean_mae')}`",
        f"- landing pairwise accuracy: `{val_episode_landing_metrics.get('pairwise_accuracy')}`",
        "",
        "## Gate",
        "",
        f"- pass no-degrade ranker: `{pass_no_degrade}`",
        f"- pass landing head: `{pass_landing}`",
        f"- allow more official-active replay: `{allow_more_official_active_replay}`",
        f"- allow full SAC: `False`",
        f"- decision: `{report['gate']['decision']}`",
        "",
        "## Boundary",
        "",
        "- Gate is based on episode-aggregated validation, not raw transition accuracy.",
        "- Passing permits more official-active replay collection only.",
        "- Full SAC remains blocked until later official no-degrade rollout gates pass.",
    ]
    (output_dir / "marvel_a2_transition_no_degrade_ranker.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"gate": report["gate"], "val_episode_classification": val_episode_cls_metrics, "val_episode_landing": val_episode_landing_metrics}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
