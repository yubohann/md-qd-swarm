"""Train an A2/C1 episode-level no-degrade / landing ranker smoke.

This is deliberately smaller than SAC. It tests whether pre-official-eval
candidate features contain enough signal to rank candidates for official
no-degrade and descriptor landing. If this smoke fails, full residual SAC stays
blocked.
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


SCHEMA = "md_qd_swarm_marvel_a2_no_degrade_ranker_smoke_v1"


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode-dataset", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--algorithm", default="md_qd_swarm", help="Use 'all' for diagnostic training on every algorithm.")
    parser.add_argument("--val-source-contains", default="top3_holdout")
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=3.0e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--landing-loss-weight", type=float, default=0.35)
    parser.add_argument("--include-algorithm-feature", action="store_true")
    parser.add_argument("--include-map-feature", action="store_true")
    parser.add_argument("--seed", type=int, default=260668)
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


def _clip(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def _parse_cell(cell_id: Any, *, bins: int = 6, width: int = 4) -> list[float]:
    parts: list[float] = []
    if isinstance(cell_id, str):
        for item in cell_id.split("_")[:width]:
            try:
                parts.append(_clip(int(item) / max(1, bins - 1)))
            except ValueError:
                parts.append(0.0)
    while len(parts) < width:
        parts.append(0.0)
    return parts


def _vec(value: Any, width: int, *, default: float = 0.0) -> list[float]:
    if not isinstance(value, list):
        value = []
    out = [_clip(_float(item, default), -2.0, 2.0) for item in value[:width]]
    while len(out) < width:
        out.append(default)
    return out


def _algorithm_onehot(algorithm: str) -> list[float]:
    names = ["md_qd_swarm", "random", "sobol", "map_elites"]
    return [1.0 if algorithm == name else 0.0 for name in names]


def _build_features(row: dict[str, Any], *, include_algorithm: bool, include_map: bool) -> list[float]:
    candidate = row.get("candidate") or {}
    official = row.get("official_checkpoint") or {}
    labels = row.get("labels") or {}
    descriptor_prime = _vec(candidate.get("descriptor_prime"), 4, default=0.5)
    source_descriptor = _vec(candidate.get("source_descriptor"), 4, default=0.5)
    target_cell = _parse_cell(candidate.get("target_cell_id"))
    archive_cell = _parse_cell(row.get("archive_cell_id"))
    official_cell = _parse_cell(official.get("cell_id"))
    features: list[float] = []
    features.extend(descriptor_prime)
    features.extend(source_descriptor)
    features.extend([abs(a - b) for a, b in zip(descriptor_prime, source_descriptor)])
    features.extend(target_cell)
    features.extend(archive_cell)
    features.extend(official_cell)
    features.extend(
        [
            _float(candidate.get("source_quality")),
            _float(labels.get("travel_ratio"), 1.0),
            _float(labels.get("overlap_delta")),
        ]
    )
    # These are target-independent static hints: missing values become 0.
    proxy = candidate.get("proxy") or {}
    features.extend(
        [
            _float(proxy.get("min_pairwise_distance_mean")) / 20.0,
            _float(proxy.get("mean_pairwise_distance_mean")) / 40.0,
            _float(proxy.get("communication_connected_fraction")),
            _float(proxy.get("communication_components_mean")) / 6.0,
        ]
    )
    if include_algorithm:
        features.extend(_algorithm_onehot(str(row.get("algorithm", ""))))
    if include_map:
        features.extend([_float(row.get("episode")) / 100.0])
    return [float(x) for x in features]


def _build_rows(
    records: list[dict[str, Any]],
    *,
    algorithm: str,
    include_algorithm: bool,
    include_map: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in records:
        if algorithm != "all" and str(record.get("algorithm")) != algorithm:
            continue
        landing = record.get("landing") or {}
        labels = record.get("labels") or {}
        source = str(record.get("source_alignment_json", ""))
        rows.append(
            {
                "features": _build_features(record, include_algorithm=include_algorithm, include_map=include_map),
                "no_degrade": 1.0 if labels.get("no_degrade_label") else 0.0,
                "landing_l2": _float(landing.get("l2")),
                "source_alignment_json": source,
                "algorithm": str(record.get("algorithm", "")),
                "policy_id": str(record.get("policy_id", "")),
                "episode": int(record.get("episode", -1)),
            }
        )
    return rows


def _split_rows(rows: list[dict[str, Any]], val_source_contains: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    if val_source_contains:
        val = [row for row in rows if val_source_contains in row["source_alignment_json"]]
        train = [row for row in rows if val_source_contains not in row["source_alignment_json"]]
        if train and val:
            return train, val, f"source_contains:{val_source_contains}"
    shuffled = list(rows)
    random.shuffle(shuffled)
    split = max(1, int(0.75 * len(shuffled)))
    return shuffled[:split], shuffled[split:], "random_75_25"


def _standardize(train_x: list[list[float]], val_x: list[list[float]]) -> tuple[list[list[float]], list[list[float]], dict[str, list[float]]]:
    width = len(train_x[0])
    means: list[float] = []
    stds: list[float] = []
    for idx in range(width):
        values = [row[idx] for row in train_x]
        mu = sum(values) / len(values)
        var = sum((value - mu) ** 2 for value in values) / max(1, len(values))
        sigma = math.sqrt(var) if var > 1.0e-12 else 1.0
        means.append(mu)
        stds.append(sigma)

    def apply(rows: list[list[float]]) -> list[list[float]]:
        return [[(row[idx] - means[idx]) / stds[idx] for idx in range(width)] for row in rows]

    return apply(train_x), apply(val_x), {"mean": means, "std": stds}


def _classification_metrics(scores: list[float], labels: list[float]) -> dict[str, float]:
    if not labels:
        return {}
    pred = [1.0 if score >= 0.5 else 0.0 for score in scores]
    tp = sum(1 for p, y in zip(pred, labels) if p == 1.0 and y == 1.0)
    tn = sum(1 for p, y in zip(pred, labels) if p == 0.0 and y == 0.0)
    fp = sum(1 for p, y in zip(pred, labels) if p == 1.0 and y == 0.0)
    fn = sum(1 for p, y in zip(pred, labels) if p == 0.0 and y == 1.0)
    positives = sum(1 for y in labels if y == 1.0)
    negatives = len(labels) - positives
    accuracy = (tp + tn) / max(1, len(labels))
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
        "accuracy": float(accuracy),
        "balanced_accuracy": float(0.5 * (tpr + tnr)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "positive_rate": float(positives / max(1, len(labels))),
        "pairwise_auc": float(pair_correct / pair_total) if pair_total else 0.0,
        "pairwise_pairs": float(pair_total),
    }


def _landing_metrics(pred: list[float], labels: list[float], baseline: float) -> dict[str, float]:
    mae = sum(abs(a - b) for a, b in zip(pred, labels)) / max(1, len(labels))
    baseline_mae = sum(abs(baseline - b) for b in labels) / max(1, len(labels))
    pair_correct = 0
    pair_total = 0
    for i in range(len(pred)):
        for j in range(i + 1, len(pred)):
            target_delta = labels[i] - labels[j]
            pred_delta = pred[i] - pred[j]
            if abs(target_delta) <= 1.0e-9:
                continue
            pair_total += 1
            if (target_delta < 0 and pred_delta < 0) or (target_delta > 0 and pred_delta > 0):
                pair_correct += 1
    return {
        "mae": float(mae),
        "baseline_mean_mae": float(baseline_mae),
        "mae_delta_vs_baseline": float(baseline_mae - mae),
        "pairwise_accuracy": float(pair_correct / pair_total) if pair_total else 0.0,
        "pairwise_pairs": float(pair_total),
    }


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    dataset_path = Path(args.episode_dataset)
    if not dataset_path.is_absolute():
        dataset_path = root / dataset_path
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

    records = read_jsonl(dataset_path)
    rows = _build_rows(
        records,
        algorithm=str(args.algorithm),
        include_algorithm=bool(args.include_algorithm_feature),
        include_map=bool(args.include_map_feature),
    )
    if len(rows) < 8:
        raise RuntimeError(f"Too few rows for ranker smoke: {len(rows)}")
    train_rows, val_rows, split_mode = _split_rows(rows, str(args.val_source_contains))
    if not train_rows or not val_rows:
        raise RuntimeError("Empty train/val split")
    train_x_raw = [row["features"] for row in train_rows]
    val_x_raw = [row["features"] for row in val_rows]
    train_x_scaled, val_x_scaled, scaler = _standardize(train_x_raw, val_x_raw)
    x_train = torch.tensor(train_x_scaled, dtype=torch.float32, device=device)
    x_val = torch.tensor(val_x_scaled, dtype=torch.float32, device=device)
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
        cls_loss = torch.nn.functional.binary_cross_entropy_with_logits(
            output[:, :1],
            y_cls_train[order],
            pos_weight=pos_weight,
        )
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
    train_cls = [float(v) for v in y_cls_train.detach().cpu().reshape(-1).tolist()]
    val_cls = [float(v) for v in y_cls_val.detach().cpu().reshape(-1).tolist()]
    train_landing = [float(v) for v in y_land_train.detach().cpu().reshape(-1).tolist()]
    val_landing = [float(v) for v in y_land_val.detach().cpu().reshape(-1).tolist()]
    train_class_metrics = _classification_metrics(train_scores, train_cls)
    val_class_metrics = _classification_metrics(val_scores, val_cls)
    train_landing_metrics = _landing_metrics(train_landing_pred, train_landing, landing_mean)
    val_landing_metrics = _landing_metrics(val_landing_pred, val_landing, landing_mean)

    majority_positive = 1.0 if sum(train_cls) >= len(train_cls) / 2 else 0.0
    val_majority_accuracy = sum(1 for y in val_cls if y == majority_positive) / max(1, len(val_cls))
    val_majority_balanced = 0.5 if len(set(val_cls)) > 1 else 1.0
    pass_no_degrade = bool(
        len(set(val_cls)) > 1
        and val_class_metrics.get("balanced_accuracy", 0.0) > val_majority_balanced
        and val_class_metrics.get("pairwise_auc", 0.0) > 0.5
    )
    pass_landing = bool(
        val_landing_metrics.get("mae", float("inf")) < val_landing_metrics.get("baseline_mean_mae", 0.0)
        and val_landing_metrics.get("pairwise_accuracy", 0.0) >= 0.5
    )
    allow_full_sac = bool(pass_no_degrade and pass_landing)

    report = {
        "schema": SCHEMA,
        "episode_dataset": str(dataset_path),
        "output_dir": str(output_dir),
        "algorithm": str(args.algorithm),
        "split_mode": split_mode,
        "device": str(device),
        "row_count": len(rows),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "feature_dim": int(x_train.shape[1]),
        "train_positive_rate": float(sum(train_cls) / max(1, len(train_cls))),
        "val_positive_rate": float(sum(val_cls) / max(1, len(val_cls))),
        "val_majority_accuracy": float(val_majority_accuracy),
        "val_majority_balanced_accuracy": float(val_majority_balanced),
        "landing_train_mean_baseline": float(landing_mean),
        "epochs": int(args.epochs),
        "final_loss": losses[-1] if losses else None,
        "losses": losses,
        "train_classification": train_class_metrics,
        "val_classification": val_class_metrics,
        "train_landing": train_landing_metrics,
        "val_landing": val_landing_metrics,
        "gate": {
            "pass_no_degrade_ranker": pass_no_degrade,
            "pass_landing_head": pass_landing,
            "allow_full_sac": allow_full_sac,
            "decision": "full_sac_remains_blocked" if not allow_full_sac else "ranker_smoke_passed_collect_more_official_active_replay",
        },
        "claim_boundary": "A2/C1 episode-level ranker smoke only; not full SAC and not official MARVEL success.",
        "scaler": scaler,
    }
    torch.save({"model": model.state_dict(), "report": report}, output_dir / "marvel_a2_no_degrade_ranker.pt")
    write_json(output_dir / "marvel_a2_no_degrade_ranker.json", report)

    lines = [
        "# MARVEL A2/C1 No-Degrade Ranker Smoke",
        "",
        f"Dataset: `{dataset_path}`",
        f"Algorithm filter: `{report['algorithm']}`",
        f"Split: `{split_mode}`",
        f"Rows train/val: `{report['train_rows']}` / `{report['val_rows']}`",
        f"Feature dim: `{report['feature_dim']}`",
        "",
        "## Validation",
        "",
        f"- positive rate: `{report['val_positive_rate']}`",
        f"- majority accuracy: `{report['val_majority_accuracy']}`",
        f"- no-degrade balanced accuracy: `{val_class_metrics.get('balanced_accuracy', 0.0)}`",
        f"- no-degrade pairwise AUC: `{val_class_metrics.get('pairwise_auc', 0.0)}`",
        f"- landing MAE: `{val_landing_metrics.get('mae')}`",
        f"- landing mean-baseline MAE: `{val_landing_metrics.get('baseline_mean_mae')}`",
        f"- landing pairwise accuracy: `{val_landing_metrics.get('pairwise_accuracy')}`",
        "",
        "## Gate",
        "",
        f"- pass no-degrade ranker: `{pass_no_degrade}`",
        f"- pass landing head: `{pass_landing}`",
        f"- allow full SAC: `{allow_full_sac}`",
        f"- decision: `{report['gate']['decision']}`",
        "",
        "## Boundary",
        "",
        "- This is an episode-level smoke, not full SAC.",
        "- Passing would only permit collecting more official-active replay.",
        "- Failing keeps full residual SAC blocked.",
    ]
    (output_dir / "marvel_a2_no_degrade_ranker.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"gate": report["gate"], "val_classification": val_class_metrics, "val_landing": val_landing_metrics}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
