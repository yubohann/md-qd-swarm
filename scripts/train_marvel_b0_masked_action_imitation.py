"""B0 masked waypoint-heading action imitation for MARVEL.

This is the first practical smoke for the B route. It trains a masked model to
predict the official MARVEL selected waypoint-heading action from observation
summaries and desc_prime. It does not use official log-probabilities as input by
default, because that would leak the teacher answer.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

from mdqd.io import read_jsonl, write_json


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transition-replay", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-obs-prefix", type=int, default=96)
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--seed", type=int, default=260625)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--use-teacher-logp-feature", action="store_true")
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
        return out if math.isfinite(out) else default
    except Exception:
        return default


def _prefix(values: list[Any], width: int, *, pad: float = 0.0, low: float = -10.0, high: float = 10.0) -> list[float]:
    out = [max(low, min(high, _float(value, pad))) for value in values[:width]]
    if len(out) < width:
        out.extend([pad] * (width - len(out)))
    return out


def _build_rows(records: list[dict[str, Any]], *, obs_width: int, use_teacher_logp_feature: bool) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    max_actions = 0
    for record in records:
        action = record.get("action_contract") or {}
        observation = record.get("observation_contract") or {}
        logit = record.get("logit_contract") or {}
        target = int(action.get("official_action_index", -1))
        action_count = int(action.get("action_count", 0))
        valid_count = int(action.get("valid_action_count", 0))
        if target < 0 or action_count <= 0 or target >= action_count:
            continue
        max_actions = max(max_actions, action_count)
        descriptor = record.get("descriptor_prime") or [0.5, 0.5, 0.5, 0.5]
        features: list[float] = []
        features.extend(_prefix(descriptor, 4, pad=0.5, low=0.0, high=1.0))
        features.extend(
            [
                _float(record.get("step_index")) / 128.0,
                _float(record.get("agent_id")) / 4.0,
                action_count / 128.0,
                valid_count / max(1.0, float(action_count)),
            ]
        )
        features.extend(_prefix(observation.get("node_inputs_prefix") or [], obs_width))
        features.extend(_prefix(observation.get("frontier_distribution_prefix") or [], obs_width))
        features.extend(_prefix(observation.get("current_edge_prefix") or [], obs_width))
        features.extend(_prefix(observation.get("edge_padding_mask_prefix") or [], obs_width, low=0.0, high=1.0))
        features.extend(_prefix(observation.get("headings_visited_prefix") or [], obs_width))
        features.extend(_prefix(observation.get("neighbor_best_headings_prefix") or [], obs_width))
        if use_teacher_logp_feature:
            features.extend(_prefix(logit.get("official_logp_prefix") or [], obs_width, pad=-30.0, low=-30.0, high=0.0))
        rows.append(
            {
                "features": features,
                "target": target,
                "action_count": action_count,
                "map_index": int(record.get("map_index", -1)),
                "candidate_id": str(record.get("candidate_id", "")),
            }
        )
    return rows, max_actions


def _majority_baseline(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {"top1": 0.0, "top3": 0.0}
    counts = Counter(int(row["target"]) for row in rows)
    common = [item for item, _ in counts.most_common(3)]
    top1_action = common[0] if common else 0
    top3_actions = set(common)
    return {
        "top1": sum(1 for row in rows if int(row["target"]) == top1_action) / len(rows),
        "top3": sum(1 for row in rows if int(row["target"]) in top3_actions) / len(rows),
    }


def _metrics(logits: Any, targets: Any, action_counts: Any) -> dict[str, float]:
    masked = logits.clone()
    for row_idx in range(masked.shape[0]):
        count = int(action_counts[row_idx].item())
        if count < masked.shape[1]:
            masked[row_idx, count:] = -1.0e9
    top1 = masked.argmax(dim=1)
    k = min(3, masked.shape[1])
    topk = masked.topk(k=k, dim=1).indices
    invalid = 0
    for row_idx in range(masked.shape[0]):
        invalid += int(top1[row_idx].item() >= int(action_counts[row_idx].item()))
    return {
        "top1_accuracy": float((top1 == targets).float().mean().detach().cpu().item()),
        "top3_accuracy": float((topk == targets.reshape(-1, 1)).any(dim=1).float().mean().detach().cpu().item()),
        "invalid_top1_rate": float(invalid / max(1, int(masked.shape[0]))),
    }


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    transition_replay = Path(args.transition_replay)
    if not transition_replay.is_absolute():
        transition_replay = root / transition_replay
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

    records = read_jsonl(transition_replay)
    rows, max_actions = _build_rows(
        records,
        obs_width=int(args.max_obs_prefix),
        use_teacher_logp_feature=bool(args.use_teacher_logp_feature),
    )
    if not rows:
        raise RuntimeError("No valid transition rows")
    train_rows = [row for row in rows if int(row["map_index"]) % 5 != 4]
    val_rows = [row for row in rows if int(row["map_index"]) % 5 == 4]
    if not val_rows:
        random.shuffle(rows)
        split = max(1, int(0.8 * len(rows)))
        train_rows, val_rows = rows[:split], rows[split:]

    def tensorize(items: list[dict[str, Any]]) -> tuple[Any, Any, Any]:
        x = torch.tensor([row["features"] for row in items], dtype=torch.float32, device=device)
        y = torch.tensor([int(row["target"]) for row in items], dtype=torch.long, device=device)
        counts = torch.tensor([int(row["action_count"]) for row in items], dtype=torch.long, device=device)
        return x, y, counts

    x_train, y_train, c_train = tensorize(train_rows)
    x_val, y_val, c_val = tensorize(val_rows)
    model = torch.nn.Sequential(
        torch.nn.Linear(x_train.shape[1], int(args.hidden_dim)),
        torch.nn.ReLU(),
        torch.nn.Linear(int(args.hidden_dim), int(args.hidden_dim)),
        torch.nn.ReLU(),
        torch.nn.Linear(int(args.hidden_dim), int(max_actions)),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(args.learning_rate))
    losses: list[float] = []
    for _ in range(int(args.epochs)):
        order = torch.randperm(x_train.shape[0], device=device)
        logits = model(x_train[order])
        counts = c_train[order]
        for row_idx in range(logits.shape[0]):
            count = int(counts[row_idx].item())
            if count < logits.shape[1]:
                logits[row_idx, count:] = -1.0e9
        loss = torch.nn.functional.cross_entropy(logits, y_train[order])
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu().item()))

    model.eval()
    with torch.no_grad():
        train_logits = model(x_train)
        val_logits = model(x_val)
    report = {
        "schema": "md_qd_swarm_marvel_b0_masked_action_imitation_v1",
        "transition_replay": str(transition_replay),
        "output_dir": str(output_dir),
        "device": str(device),
        "use_teacher_logp_feature": bool(args.use_teacher_logp_feature),
        "row_count": len(rows),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "feature_dim": int(x_train.shape[1]),
        "max_actions": int(max_actions),
        "epochs": int(args.epochs),
        "final_loss": losses[-1] if losses else None,
        "losses": losses,
        "train_metrics": _metrics(train_logits, y_train, c_train),
        "val_metrics": _metrics(val_logits, y_val, c_val),
        "train_majority_baseline": _majority_baseline(train_rows),
        "val_majority_baseline": _majority_baseline(val_rows),
        "claim_boundary": "B0 masked action imitation smoke only; not an executed sequence policy",
    }
    torch.save({"model": model.state_dict(), "report": report}, output_dir / "marvel_b0_masked_action_imitation.pt")
    write_json(output_dir / "marvel_b0_masked_action_imitation.json", report)
    lines = [
        "# MARVEL B0 Masked Action Imitation",
        "",
        f"Rows: `{report['row_count']}`",
        f"Train/val: `{report['train_rows']}` / `{report['val_rows']}`",
        f"Feature dim: `{report['feature_dim']}`",
        f"Max actions: `{report['max_actions']}`",
        f"Teacher logp feature: `{report['use_teacher_logp_feature']}`",
        "",
        "## Validation Metrics",
        "",
    ]
    for key, value in sorted(report["val_metrics"].items()):
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(
        [
            "",
            "## Validation Majority Baseline",
            "",
        ]
    )
    for key, value in sorted(report["val_majority_baseline"].items()):
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(
        [
            "",
            "## Claim Boundary",
            "",
            "- This is offline masked imitation, not a MARVEL rollout policy.",
            "- Passing this smoke only permits building B0 sequence execution.",
        ]
    )
    (output_dir / "marvel_b0_masked_action_imitation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report["val_metrics"], ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
