"""Train a balanced-manifest transition ranker diagnostic for A2/C1.

This is not a policy-training gate. It tests whether the current transition
features contain no-degrade signal once episode labels are balanced.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from mdqd.io import read_jsonl, write_json
from scripts.train_marvel_a2_transition_no_degrade_ranker_smoke import (
    _aggregate_episode,
    _binary_metrics,
    _build_rows,
    _regression_metrics,
    _standardize,
    project_root,
)


SCHEMA = "md_qd_swarm_marvel_a2_balanced_transition_ranker_diagnostic_v1"


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transition-replay", required=True)
    parser.add_argument("--transition-index", required=True)
    parser.add_argument("--balanced-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-logp-prefix", type=int, default=48)
    parser.add_argument("--max-obs-prefix", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--landing-loss-weight", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=260671)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    return parser


def _resolve(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _load_manifest(path: Path) -> dict[tuple[Any, ...], dict[str, Any]]:
    rows = read_jsonl(path)
    manifest: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        key = tuple(row.get("episode_key") or [])
        if key:
            manifest[key] = row
    return manifest


def _split_manifest_rows(rows: list[dict[str, Any]], manifest: dict[tuple[Any, ...], dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    for row in rows:
        info = manifest.get(tuple(row["episode_key"]))
        if not info:
            continue
        enriched = dict(row)
        enriched["manifest_role"] = info.get("role")
        enriched["manifest_pair_id"] = info.get("pair_id")
        if info.get("split") == "val":
            val.append(enriched)
        else:
            train.append(enriched)
    return train, val


def _episode_count(rows: list[dict[str, Any]]) -> int:
    return len({tuple(row["episode_key"]) for row in rows})


def _positive_rate(rows: list[dict[str, Any]]) -> float:
    if not rows:
        return 0.0
    by_episode: dict[tuple[Any, ...], float] = {}
    for row in rows:
        by_episode[tuple(row["episode_key"])] = float(row["no_degrade"])
    return sum(by_episode.values()) / max(1, len(by_episode))


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    transition_replay = _resolve(root, args.transition_replay)
    transition_index = _resolve(root, args.transition_index)
    balanced_manifest = _resolve(root, args.balanced_manifest)
    output_dir = _resolve(root, args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    import torch

    device = torch.device("cuda" if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))

    transition_rows = read_jsonl(transition_replay)
    index_rows = read_jsonl(transition_index)
    manifest = _load_manifest(balanced_manifest)
    rows = _build_rows(
        transition_rows,
        index_rows,
        logp_width=int(args.max_logp_prefix),
        obs_width=int(args.max_obs_prefix),
    )
    train_rows, val_rows = _split_manifest_rows(rows, manifest)
    if not train_rows or not val_rows:
        raise RuntimeError("Balanced manifest produced an empty train/val split")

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

    train_episode_cls_metrics = _binary_metrics(train_episode_scores, train_episode_labels)
    val_episode_cls_metrics = _binary_metrics(val_episode_scores, val_episode_labels)
    train_episode_landing_metrics = _regression_metrics(train_episode_landing_pred, train_episode_landing, landing_mean)
    val_episode_landing_metrics = _regression_metrics(val_episode_landing_pred, val_episode_landing, landing_mean)
    diagnostic_signal = bool(
        val_episode_cls_metrics.get("balanced_accuracy", 0.0) > 0.55
        and val_episode_cls_metrics.get("pairwise_auc", 0.0) > 0.6
    )
    report = {
        "schema": SCHEMA,
        "transition_replay": str(transition_replay),
        "transition_index": str(transition_index),
        "balanced_manifest": str(balanced_manifest),
        "output_dir": str(output_dir),
        "device": str(device),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_episode_count": _episode_count(train_rows),
        "val_episode_count": _episode_count(val_rows),
        "train_episode_positive_rate": _positive_rate(train_rows),
        "val_episode_positive_rate": _positive_rate(val_rows),
        "feature_dim": int(x_train.shape[1]),
        "epochs": int(args.epochs),
        "final_loss": losses[-1] if losses else None,
        "train_episode_classification": train_episode_cls_metrics,
        "val_episode_classification": val_episode_cls_metrics,
        "train_episode_landing": train_episode_landing_metrics,
        "val_episode_landing": val_episode_landing_metrics,
        "diagnostic": {
            "diagnostic_signal": diagnostic_signal,
            "allow_full_sac": False,
            "allow_budget_scaleup": False,
            "boundary": "Balanced diagnostic only; not MARVEL P0 official alignment and not a policy gate.",
        },
        "scaler": scaler,
    }
    torch.save({"model": model.state_dict(), "report": report}, output_dir / "marvel_a2_balanced_transition_ranker.pt")
    write_json(output_dir / "marvel_a2_balanced_transition_ranker.json", report)
    lines = [
        "# MARVEL A2/C1 Balanced Transition Ranker Diagnostic",
        "",
        f"Train / val rows: `{report['train_rows']}` / `{report['val_rows']}`",
        f"Train / val episodes: `{report['train_episode_count']}` / `{report['val_episode_count']}`",
        f"Val positive rate: `{report['val_episode_positive_rate']}`",
        "",
        "## Episode-Aggregated Validation",
        "",
        f"- no-degrade balanced accuracy: `{val_episode_cls_metrics.get('balanced_accuracy')}`",
        f"- no-degrade pairwise AUC: `{val_episode_cls_metrics.get('pairwise_auc')}`",
        f"- landing MAE: `{val_episode_landing_metrics.get('mae')}`",
        f"- landing mean-baseline MAE: `{val_episode_landing_metrics.get('baseline_mean_mae')}`",
        f"- landing pairwise accuracy: `{val_episode_landing_metrics.get('pairwise_accuracy')}`",
        "",
        "## Diagnostic Boundary",
        "",
        f"- diagnostic signal: `{diagnostic_signal}`",
        "- allow full SAC: `False`",
        "- allow budget scale-up: `False`",
        "- This is a balanced diagnostic, not official MARVEL P0 success.",
    ]
    (output_dir / "marvel_a2_balanced_transition_ranker.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "diagnostic": report["diagnostic"],
                "val_episode_classification": val_episode_cls_metrics,
                "val_episode_landing": val_episode_landing_metrics,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
