"""Train a lightweight descriptor-conditioned critic smoke for MARVEL A1.

This is not full SAC. It checks whether the replay/index features contain enough
signal to predict official quality and descriptor landing error. If this smoke
fails, full A1 SAC should not be scaled.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

from mdqd.io import read_jsonl, write_json


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transition-replay", required=True)
    parser.add_argument("--replay-index", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-logp-prefix", type=int, default=48)
    parser.add_argument("--max-obs-prefix", type=int, default=48)
    parser.add_argument("--max-policy-embedding-prefix", type=int, default=64)
    parser.add_argument("--disable-policy-embeddings", action="store_true")
    parser.add_argument("--aggregate-by-episode", action="store_true")
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--rank-loss-coef", type=float, default=0.0)
    parser.add_argument("--rank-pairs-per-epoch", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=260625)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
        return out if math.isfinite(out) else default
    except Exception:
        return default


def _prefix(values: list[Any], width: int, pad: float = -30.0, low: float = -30.0, high: float = 5.0) -> list[float]:
    out = [max(low, min(high, _float(value, pad))) for value in values[:width]]
    if len(out) < width:
        out.extend([pad] * (width - len(out)))
    return out


def _pearson(x: list[float], y: list[float]) -> float:
    pairs = [(a, b) for a, b in zip(x, y) if math.isfinite(a) and math.isfinite(b)]
    if len(pairs) < 2:
        return 0.0
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    vx = sum((v - mx) ** 2 for v in xs)
    vy = sum((v - my) ** 2 for v in ys)
    if vx <= 1.0e-12 or vy <= 1.0e-12:
        return 0.0
    return float(sum((a - mx) * (b - my) for a, b in pairs) / math.sqrt(vx * vy))


def _pairwise_accuracy(pred: list[float], target: list[float], *, higher_better: bool) -> float:
    correct = 0
    total = 0
    for i in range(len(pred)):
        for j in range(i + 1, len(pred)):
            target_delta = float(target[i]) - float(target[j])
            pred_delta = float(pred[i]) - float(pred[j])
            if not higher_better:
                target_delta = -target_delta
                pred_delta = -pred_delta
            if abs(target_delta) <= 1.0e-9:
                continue
            total += 1
            correct += int((target_delta > 0 and pred_delta > 0) or (target_delta < 0 and pred_delta < 0))
    return float(correct / total) if total else 0.0


def _build_dataset(
    transition_rows: list[dict[str, Any]],
    index_rows: list[dict[str, Any]],
    *,
    width: int,
    obs_width: int,
    embedding_width: int,
    disable_policy_embeddings: bool,
) -> list[dict[str, Any]]:
    dataset: list[dict[str, Any]] = []
    for index in index_rows:
        transition_index = int(index.get("transition_index", -1))
        if transition_index < 0 or transition_index >= len(transition_rows):
            continue
        transition = transition_rows[transition_index]
        action = transition.get("action_contract") or {}
        logit = transition.get("logit_contract") or {}
        observation = transition.get("observation_contract") or {}
        policy_embedding = {} if disable_policy_embeddings else (transition.get("policy_embedding_contract") or {})
        descriptor = transition.get("descriptor_prime") or [0.5, 0.5, 0.5, 0.5]
        action_count = max(1.0, _float(action.get("action_count"), 1.0))
        features = []
        features.extend(_prefix(descriptor, 4, pad=0.5))
        features.extend(
            [
                _float(transition.get("step_index")) / 128.0,
                _float(transition.get("agent_id")) / 4.0,
                action_count / 128.0,
                _float(action.get("valid_action_count")) / action_count,
                _float(action.get("official_action_index")) / action_count,
                _float(action.get("candidate_action_index")) / action_count,
                _float(action.get("target_action_index")) / action_count,
                _float(logit.get("official_entropy")) / 5.0,
                _float(logit.get("candidate_entropy")) / 5.0,
            ]
        )
        features.extend(_prefix(logit.get("official_logp_prefix") or [], width, low=-30.0, high=0.0))
        features.extend(_prefix(logit.get("candidate_logp_prefix") or [], width, low=-30.0, high=0.0))
        features.extend(_prefix(logit.get("target_prob_prefix") or [], width, pad=0.0, low=0.0, high=1.0))
        features.extend(_prefix(observation.get("node_inputs_prefix") or [], obs_width, pad=0.0, low=-10.0, high=10.0))
        features.extend(_prefix(observation.get("frontier_distribution_prefix") or [], obs_width, pad=0.0, low=-10.0, high=10.0))
        features.extend(_prefix(observation.get("current_edge_prefix") or [], obs_width, pad=0.0, low=-10.0, high=10.0))
        features.extend(_prefix(observation.get("headings_visited_prefix") or [], obs_width, pad=0.0, low=-10.0, high=10.0))
        features.extend(_prefix(observation.get("neighbor_best_headings_prefix") or [], obs_width, pad=0.0, low=-10.0, high=10.0))
        features.extend([1.0 if policy_embedding.get("available") else 0.0])
        features.extend(_prefix(policy_embedding.get("graph_mean_prefix") or [], embedding_width, pad=0.0, low=-20.0, high=20.0))
        features.extend(_prefix(policy_embedding.get("graph_std_prefix") or [], embedding_width, pad=0.0, low=0.0, high=20.0))
        features.extend(_prefix(policy_embedding.get("current_node_prefix") or [], embedding_width, pad=0.0, low=-20.0, high=20.0))
        features.extend(_prefix(policy_embedding.get("enhanced_current_prefix") or [], embedding_width, pad=0.0, low=-20.0, high=20.0))
        features.extend(_prefix(policy_embedding.get("current_state_prefix") or [], embedding_width, pad=0.0, low=-20.0, high=20.0))
        features.extend(_prefix(policy_embedding.get("neighbor_mean_prefix") or [], embedding_width, pad=0.0, low=-20.0, high=20.0))
        features.extend(_prefix(policy_embedding.get("neighbor_std_prefix") or [], embedding_width, pad=0.0, low=0.0, high=20.0))
        features.extend(_prefix(policy_embedding.get("valid_neighbor_count") or [], 8, pad=0.0, low=0.0, high=32.0))
        dataset.append(
            {
                "episode_key": tuple(index.get("episode_key") or []),
                "features": features,
                "targets": [
                    _float(index.get("official_quality")),
                    _float(index.get("landing_l2")),
                    1.0 if index.get("adjacent_cell_hit") else 0.0,
                ],
                "weight": max(0.1, _float(index.get("sample_weight"), 1.0)),
                "map_index": int(index.get("map_index", -1)),
                "candidate_id": str(index.get("candidate_id", "")),
            }
        )
    return dataset


def _aggregate_by_episode(dataset: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in dataset:
        key = tuple(row.get("episode_key") or (row.get("candidate_id"), row.get("map_index")))
        groups.setdefault(key, []).append(row)
    out: list[dict[str, Any]] = []
    for key, rows in groups.items():
        width = len(rows[0]["features"])
        means: list[float] = []
        stds: list[float] = []
        for idx in range(width):
            values = [float(row["features"][idx]) for row in rows]
            mu = sum(values) / len(values)
            var = sum((value - mu) ** 2 for value in values) / len(values)
            means.append(mu)
            stds.append(math.sqrt(var))
        out.append(
            {
                "episode_key": key,
                "features": means + stds,
                "targets": list(rows[0]["targets"]),
                "weight": sum(float(row["weight"]) for row in rows) / len(rows),
                "map_index": int(rows[0]["map_index"]),
                "candidate_id": str(rows[0]["candidate_id"]),
            }
        )
    return out


def _metrics(pred: Any, target: Any) -> dict[str, Any]:
    pred_cpu = pred.detach().cpu()
    target_cpu = target.detach().cpu()
    out: dict[str, Any] = {}
    names = ["official_quality", "landing_l2", "adjacent_hit_logit"]
    for idx, name in enumerate(names[:2]):
        p = [float(v) for v in pred_cpu[:, idx].tolist()]
        y = [float(v) for v in target_cpu[:, idx].tolist()]
        mae = sum(abs(a - b) for a, b in zip(p, y)) / max(1, len(p))
        out[f"{name}_mae"] = float(mae)
        out[f"{name}_pearson"] = _pearson(p, y)
        out[f"{name}_pairwise_accuracy"] = _pairwise_accuracy(p, y, higher_better=(idx == 0))
    adjacent_prob = pred_cpu[:, 2].sigmoid()
    adjacent_true = target_cpu[:, 2]
    if adjacent_true.numel():
        pred_label = (adjacent_prob >= 0.5).float()
        out["adjacent_hit_accuracy"] = float((pred_label == adjacent_true).float().mean().item())
        out["adjacent_hit_positive_rate"] = float(adjacent_true.float().mean().item())
    return out


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    transition_replay = Path(args.transition_replay)
    if not transition_replay.is_absolute():
        transition_replay = root / transition_replay
    replay_index = Path(args.replay_index)
    if not replay_index.is_absolute():
        replay_index = root / replay_index
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))

    transition_rows = read_jsonl(transition_replay)
    index_rows = read_jsonl(replay_index)
    dataset = _build_dataset(
        transition_rows,
        index_rows,
        width=int(args.max_logp_prefix),
        obs_width=int(args.max_obs_prefix),
        embedding_width=int(args.max_policy_embedding_prefix),
        disable_policy_embeddings=bool(args.disable_policy_embeddings),
    )
    if args.aggregate_by_episode:
        dataset = _aggregate_by_episode(dataset)
    if not dataset:
        raise RuntimeError("No joined replay rows available")
    train_rows = [row for row in dataset if int(row["map_index"]) % 5 != 4]
    val_rows = [row for row in dataset if int(row["map_index"]) % 5 == 4]
    if not val_rows:
        random.shuffle(dataset)
        split = max(1, int(0.8 * len(dataset)))
        train_rows, val_rows = dataset[:split], dataset[split:]

    def tensorize(rows: list[dict[str, Any]]) -> tuple[Any, Any, Any]:
        x = torch.tensor([row["features"] for row in rows], dtype=torch.float32, device=device)
        y = torch.tensor([row["targets"] for row in rows], dtype=torch.float32, device=device)
        w = torch.tensor([row["weight"] for row in rows], dtype=torch.float32, device=device).reshape(-1, 1)
        return x, y, w

    x_train, y_train, w_train = tensorize(train_rows)
    x_val, y_val, _ = tensorize(val_rows)
    model = torch.nn.Sequential(
        torch.nn.Linear(x_train.shape[1], int(args.hidden_dim)),
        torch.nn.ReLU(),
        torch.nn.Linear(int(args.hidden_dim), int(args.hidden_dim)),
        torch.nn.ReLU(),
        torch.nn.Linear(int(args.hidden_dim), 3),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(args.learning_rate))

    def rank_loss(pred: Any, target: Any) -> Any:
        if float(args.rank_loss_coef) <= 0.0 or pred.shape[0] < 2:
            return pred.sum() * 0.0
        pair_count = min(int(args.rank_pairs_per_epoch), int(pred.shape[0] * max(1, pred.shape[0] - 1) // 2))
        i = torch.randint(0, pred.shape[0], (pair_count,), device=pred.device)
        j = torch.randint(0, pred.shape[0], (pair_count,), device=pred.device)
        valid = i != j
        i = i[valid]
        j = j[valid]
        if i.numel() == 0:
            return pred.sum() * 0.0

        quality_delta = target[i, 0] - target[j, 0]
        quality_sign = quality_delta.sign()
        quality_valid = quality_sign.abs() > 1.0e-6
        quality_pred_delta = pred[i, 0] - pred[j, 0]
        quality_loss = (
            torch.nn.functional.softplus(-quality_sign[quality_valid] * quality_pred_delta[quality_valid]).mean()
            if bool(quality_valid.any())
            else pred.sum() * 0.0
        )

        landing_delta = target[j, 1] - target[i, 1]
        landing_sign = landing_delta.sign()
        landing_valid = landing_sign.abs() > 1.0e-6
        landing_pred_delta = pred[j, 1] - pred[i, 1]
        landing_loss = (
            torch.nn.functional.softplus(-landing_sign[landing_valid] * landing_pred_delta[landing_valid]).mean()
            if bool(landing_valid.any())
            else pred.sum() * 0.0
        )
        return 0.5 * (quality_loss + landing_loss)

    losses: list[float] = []
    rank_losses: list[float] = []
    for epoch in range(int(args.epochs)):
        order = torch.randperm(x_train.shape[0], device=device)
        x_epoch = x_train[order]
        y_epoch = y_train[order]
        w_epoch = w_train[order]
        pred = model(x_epoch)
        regression = (pred[:, :2] - y_epoch[:, :2]).pow(2)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(pred[:, 2], y_epoch[:, 2], reduction="none").reshape(-1, 1)
        supervised_loss = ((regression.sum(dim=1, keepdim=True) + 0.2 * bce) * w_epoch).mean()
        ranking_loss = rank_loss(pred, y_epoch)
        loss = supervised_loss + float(args.rank_loss_coef) * ranking_loss
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu().item()))
        rank_losses.append(float(ranking_loss.detach().cpu().item()))

    model.eval()
    with torch.no_grad():
        train_pred = model(x_train)
        val_pred = model(x_val)
    report = {
        "schema": "md_qd_swarm_marvel_a1_descriptor_critic_smoke_v1",
        "transition_replay": str(transition_replay),
        "replay_index": str(replay_index),
        "output_dir": str(output_dir),
        "device": str(device),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "feature_dim": int(x_train.shape[1]),
        "aggregate_by_episode": bool(args.aggregate_by_episode),
        "epochs": int(args.epochs),
        "rank_loss_coef": float(args.rank_loss_coef),
        "rank_pairs_per_epoch": int(args.rank_pairs_per_epoch),
        "final_loss": losses[-1] if losses else None,
        "final_rank_loss": rank_losses[-1] if rank_losses else None,
        "losses": losses,
        "rank_losses": rank_losses,
        "train_metrics": _metrics(train_pred, y_train),
        "val_metrics": _metrics(val_pred, y_val),
        "claim_boundary": "critic signal smoke only; not full SAC and not a policy result",
    }
    torch.save({"model": model.state_dict(), "report": report}, output_dir / "marvel_a1_descriptor_critic_smoke.pt")
    write_json(output_dir / "marvel_a1_descriptor_critic_smoke.json", report)
    lines = [
        "# MARVEL A1 Descriptor Critic Smoke",
        "",
        f"Train rows: `{report['train_rows']}`",
        f"Validation rows: `{report['val_rows']}`",
        f"Feature dim: `{report['feature_dim']}`",
        f"Final loss: `{report['final_loss']}`",
        "",
        "## Validation Metrics",
        "",
    ]
    for key, value in sorted(report["val_metrics"].items()):
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(
        [
            "",
            "## Claim Boundary",
            "",
            "- This only tests whether replay features can support an A1 critic.",
            "- It does not replace official TestWorker evaluation.",
        ]
    )
    (output_dir / "marvel_a1_descriptor_critic_smoke.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report["val_metrics"], ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
