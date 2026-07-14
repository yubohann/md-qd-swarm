"""Minimal supervised warmstart for the MARVEL option-segment router.

This is the first legal training step after the option-segment dataset audit.
It trains only a tiny target-delta -> schedule classifier.  It does not train
the MARVEL policy, does not run official evaluation, and does not unlock weak
gate scale-up by itself.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from method.marvel_option_segment_interface import FROZEN_DESCRIPTOR_AXES
from method.marvel_option_segment_router import (
    ROUTER_SCHEDULE_CLASSES,
    OptionSegmentRouterNet,
    batch_from_rows,
)


DEFAULT_DATASET_AUDIT = (
    "paper_notes/marvel_opq_20260627_option_segment_dataset_audit_m3_maps0_5/"
    "marvel_option_segment_dataset_audit.json"
)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-audit-json", default=DEFAULT_DATASET_AUDIT)
    parser.add_argument(
        "--output-dir",
        default="paper_notes/marvel_opq_20260627_option_segment_router_warmstart_m3",
    )
    parser.add_argument("--train-map-max", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--seed", type=int, default=20260627)
    parser.add_argument("--min-val-accuracy", type=float, default=0.99)
    parser.add_argument("--strict", action="store_true")
    return parser


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def _read_json(path: str | Path) -> Mapping[str, Any]:
    with _resolve(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, Mapping):
        raise ValueError(f"{path} is not a JSON object")
    return payload


def _rows(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = payload.get("rows")
    if not isinstance(rows, Sequence):
        return []
    return [dict(row) for row in rows if isinstance(row, Mapping)]


def _split_rows(rows: Sequence[Mapping[str, Any]], train_map_max: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train = [dict(row) for row in rows if int(row.get("map_index", 0)) <= int(train_map_max)]
    val = [dict(row) for row in rows if int(row.get("map_index", 0)) > int(train_map_max)]
    if train and val:
        return train, val
    midpoint = max(1, len(rows) // 2)
    return [dict(row) for row in rows[:midpoint]], [dict(row) for row in rows[midpoint:]]


def _metrics(model: torch.nn.Module, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"rows": 0, "accuracy": 0.0, "neutral_accuracy": 0.0, "nonneutral_accuracy": 0.0}
    x, y = batch_from_rows(rows)
    with torch.no_grad():
        logits = model(x)
        pred = logits.argmax(dim=-1)
    correct = (pred == y).float()
    neutral_mask = torch.tensor([str(row.get("schedule_name")) == "official" for row in rows], dtype=torch.bool)
    nonneutral_mask = ~neutral_mask
    def masked_acc(mask: torch.Tensor) -> float:
        if int(mask.sum().item()) == 0:
            return 0.0
        return float(correct[mask].mean().item())
    return {
        "rows": len(rows),
        "accuracy": float(correct.mean().item()),
        "neutral_accuracy": masked_acc(neutral_mask),
        "nonneutral_accuracy": masked_acc(nonneutral_mask),
        "predicted_class_counts": {
            ROUTER_SCHEDULE_CLASSES[index]: int((pred == index).sum().item())
            for index in range(len(ROUTER_SCHEDULE_CLASSES))
        },
    }


def _zero_target_accuracy(model: torch.nn.Module, rows: Sequence[Mapping[str, Any]]) -> float:
    if not rows:
        return 0.0
    zeroed = []
    for row in rows:
        copy = dict(row)
        copy["target_delta"] = {axis: 0.0 for axis in FROZEN_DESCRIPTOR_AXES}
        zeroed.append(copy)
    return float(_metrics(model, zeroed)["accuracy"])


def _write_markdown(path: Path, report: Mapping[str, Any]) -> None:
    lines = [
        "# MARVEL Option-Segment Router Warmstart",
        "",
        "```text",
        "training_started = true",
        "trained_component = target_delta_to_option_segment_schedule_router",
        "official_policy_trained = false",
        "official_rollouts_started = false",
        "weak_gate_started = false",
        "b48_b80_b120_b160_allowed = false",
        "paper_table_eligible = false",
        "```",
        "",
        f"Warmstart pass: `{report.get('warmstart_pass')}`",
        "",
        "## Metrics",
        "",
        "| Split | Rows | Accuracy | Neutral | Non-neutral |",
        "|---|---:|---:|---:|---:|",
    ]
    for split in ("train", "val"):
        metrics = report.get(f"{split}_metrics") or {}
        lines.append(
            "| `{}` | {} | {:.4f} | {:.4f} | {:.4f} |".format(
                split,
                metrics.get("rows", 0),
                float(metrics.get("accuracy", 0.0)),
                float(metrics.get("neutral_accuracy", 0.0)),
                float(metrics.get("nonneutral_accuracy", 0.0)),
            )
        )
    lines.extend(
        [
            "",
            "## Ablation",
            "",
            "```text",
            f"val_zero_target_accuracy = {report.get('val_zero_target_accuracy')}",
            "```",
            "",
            "Decision:",
            "",
            str(report.get("decision")),
            "",
            "Boundary: this is only a tiny router warmstart. It is not MARVEL policy training, not a weak gate, and not paper-scale evidence.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    dataset_payload = _read_json(args.dataset_audit_json)
    audit = dataset_payload.get("audit")
    if not isinstance(audit, Mapping) or not bool(audit.get("minimal_warmstart_allowed")):
        raise SystemExit("Dataset audit has not unlocked minimal warmstart training.")
    rows = _rows(dataset_payload)
    train_rows, val_rows = _split_rows(rows, int(args.train_map_max))
    x_train, y_train = batch_from_rows(train_rows)
    model = OptionSegmentRouterNet(hidden_dim=int(args.hidden_dim))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )
    loss_history = []
    for _epoch in range(int(args.epochs)):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(x_train)
        loss = F.cross_entropy(logits, y_train)
        loss.backward()
        optimizer.step()
        loss_history.append(float(loss.detach().cpu().item()))
    train_metrics = _metrics(model, train_rows)
    val_metrics = _metrics(model, val_rows)
    val_zero_target_accuracy = _zero_target_accuracy(model, val_rows)
    warmstart_pass = (
        float(val_metrics["accuracy"]) >= float(args.min_val_accuracy)
        and float(val_metrics["neutral_accuracy"]) >= float(args.min_val_accuracy)
        and float(val_metrics["nonneutral_accuracy"]) >= float(args.min_val_accuracy)
    )
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "option_segment_router.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "descriptor_axes": list(FROZEN_DESCRIPTOR_AXES),
            "schedule_classes": list(ROUTER_SCHEDULE_CLASSES),
            "config": vars(args),
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
        },
        checkpoint_path,
    )
    report = {
        "schema": "md_qd_swarm_marvel_option_segment_router_warmstart_v0",
        "purpose": "minimal_target_delta_to_option_segment_schedule_warmstart",
        "training_started": True,
        "official_policy_trained": False,
        "official_rollouts_started": False,
        "weak_gate_started": False,
        "b48_b80_b120_b160_allowed": False,
        "paper_table_eligible": False,
        "config": vars(args),
        "dataset_audit_json": str(_resolve(args.dataset_audit_json)),
        "checkpoint_path": str(checkpoint_path),
        "loss_initial": loss_history[0] if loss_history else None,
        "loss_final": loss_history[-1] if loss_history else None,
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "val_zero_target_accuracy": val_zero_target_accuracy,
        "warmstart_pass": warmstart_pass,
        "opq_lite_training_allowed": False,
        "weak_gate_allowed": False,
        "decision": (
            "Minimal router warmstart passes. Next legal step is an official router-vs-hand-schedule interface smoke, still not weak gate."
            if warmstart_pass
            else "Minimal router warmstart failed. Do not run official router smoke."
        ),
    }
    (output_dir / "marvel_option_segment_router_warmstart.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_dir / "marvel_option_segment_router_warmstart.md", report)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "warmstart_pass": warmstart_pass,
                "val_accuracy": val_metrics["accuracy"],
                "checkpoint_path": str(checkpoint_path),
            },
            indent=2,
        )
    )
    if bool(args.strict) and not warmstart_pass:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
