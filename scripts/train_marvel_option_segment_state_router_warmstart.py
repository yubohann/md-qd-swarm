"""Minimal warmstart for a state-conditioned option-segment router."""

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
    STATE_ROUTER_SCHEDULE_CLASSES,
    StateConditionedOptionSegmentRouterNet,
    state_batch_from_rows,
)


DEFAULT_DATASET = (
    "paper_notes/marvel_opq_20260627_option_segment_state_router_dataset_v0/"
    "marvel_option_segment_state_router_dataset.json"
)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-json", default=DEFAULT_DATASET)
    parser.add_argument(
        "--output-dir",
        default="paper_notes/marvel_opq_20260627_option_segment_state_router_warmstart_v0",
    )
    parser.add_argument("--train-map-max", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=1.0e-4)
    parser.add_argument("--seed", type=int, default=20260627)
    parser.add_argument("--min-val-accuracy", type=float, default=0.75)
    parser.add_argument("--strict", action="store_true")
    return parser


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def _read(path: str | Path) -> Mapping[str, Any]:
    with _resolve(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, Mapping):
        raise ValueError(f"{path} is not a JSON object")
    return payload


def _rows(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = payload.get("rows")
    if not isinstance(rows, Sequence):
        return []
    return [dict(row) for row in rows if isinstance(row, Mapping) and bool(row.get("accepted", True))]


def _split(rows: Sequence[Mapping[str, Any]], train_map_max: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train = [dict(row) for row in rows if int(row.get("map_index", 0)) <= int(train_map_max)]
    val = [dict(row) for row in rows if int(row.get("map_index", 0)) > int(train_map_max)]
    if train and val:
        return train, val
    midpoint = max(1, len(rows) // 2)
    return [dict(row) for row in rows[:midpoint]], [dict(row) for row in rows[midpoint:]]


def _metrics(model: torch.nn.Module, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"rows": 0, "accuracy": 0.0}
    x, y = state_batch_from_rows(rows)
    with torch.no_grad():
        pred = model(x).argmax(dim=-1)
    correct = (pred == y).float()
    by_probe: dict[str, list[float]] = {}
    for idx, row in enumerate(rows):
        by_probe.setdefault(str(row.get("probe_name")), []).append(float(correct[idx].item()))
    return {
        "rows": len(rows),
        "accuracy": float(correct.mean().item()),
        "by_probe_accuracy": {
            key: float(sum(values) / max(1, len(values)))
            for key, values in sorted(by_probe.items())
        },
        "predicted_class_counts": {
            STATE_ROUTER_SCHEDULE_CLASSES[index]: int((pred == index).sum().item())
            for index in range(len(STATE_ROUTER_SCHEDULE_CLASSES))
        },
    }


def _zero_state_accuracy(model: torch.nn.Module, rows: Sequence[Mapping[str, Any]]) -> float:
    if not rows:
        return 0.0
    zero_rows = []
    for row in rows:
        copy = dict(row)
        copy["neutral_axes"] = {axis: 0.0 for axis in FROZEN_DESCRIPTOR_AXES}
        copy["neutral_explored_rate"] = 0.0
        zero_rows.append(copy)
    return float(_metrics(model, zero_rows)["accuracy"])


def _write_markdown(path: Path, report: Mapping[str, Any]) -> None:
    lines = [
        "# MARVEL Option-Segment State Router Warmstart",
        "",
        "```text",
        "training_started = true",
        "trained_component = state_conditioned_option_segment_router",
        "official_policy_trained = false",
        "official_rollouts_started = false",
        "weak_gate_started = false",
        "b48_b80_b120_b160_allowed = false",
        "paper_table_eligible = false",
        "```",
        "",
        f"Warmstart pass: `{report.get('warmstart_pass')}`",
        "",
        "| Split | Rows | Accuracy |",
        "|---|---:|---:|",
    ]
    for split in ("train", "val"):
        metrics = report.get(f"{split}_metrics") or {}
        lines.append(f"| `{split}` | {metrics.get('rows', 0)} | {float(metrics.get('accuracy', 0.0)):.4f} |")
    lines.extend(
        [
            "",
            "```text",
            f"val_zero_state_accuracy = {report.get('val_zero_state_accuracy')}",
            "```",
            "",
            "Decision:",
            "",
            str(report.get("decision")),
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    dataset = _read(args.dataset_json)
    if not bool(dataset.get("state_router_dataset_pass")):
        raise SystemExit("State-router dataset has not passed.")
    rows = _rows(dataset)
    train_rows, val_rows = _split(rows, int(args.train_map_max))
    x_train, y_train = state_batch_from_rows(train_rows)
    model = StateConditionedOptionSegmentRouterNet(hidden_dim=int(args.hidden_dim))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    loss_history = []
    for _epoch in range(int(args.epochs)):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x_train), y_train)
        loss.backward()
        optimizer.step()
        loss_history.append(float(loss.detach().cpu().item()))
    train_metrics = _metrics(model, train_rows)
    val_metrics = _metrics(model, val_rows)
    val_zero_state_accuracy = _zero_state_accuracy(model, val_rows)
    warmstart_pass = float(val_metrics["accuracy"]) >= float(args.min_val_accuracy)
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "state_conditioned_option_segment_router.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "descriptor_axes": list(FROZEN_DESCRIPTOR_AXES),
            "schedule_classes": list(STATE_ROUTER_SCHEDULE_CLASSES),
            "config": vars(args),
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
        },
        checkpoint_path,
    )
    report = {
        "schema": "md_qd_swarm_marvel_option_segment_state_router_warmstart_v0",
        "purpose": "minimal_state_conditioned_option_segment_router_warmstart",
        "training_started": True,
        "official_policy_trained": False,
        "official_rollouts_started": False,
        "weak_gate_started": False,
        "b48_b80_b120_b160_allowed": False,
        "paper_table_eligible": False,
        "config": vars(args),
        "checkpoint_path": str(checkpoint_path),
        "loss_initial": loss_history[0] if loss_history else None,
        "loss_final": loss_history[-1] if loss_history else None,
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "val_zero_state_accuracy": val_zero_state_accuracy,
        "warmstart_pass": warmstart_pass,
        "weak_gate_allowed": False,
        "decision": (
            "State-conditioned router warmstart passes offline. Next legal step is a tiny official state-router interface smoke."
            if warmstart_pass
            else "State-conditioned router warmstart failed heldout validation; do not run official state-router smoke."
        ),
    }
    (output_dir / "marvel_option_segment_state_router_warmstart.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_dir / "marvel_option_segment_state_router_warmstart.md", report)
    print(json.dumps({"output_dir": str(output_dir), "warmstart_pass": warmstart_pass, "val_accuracy": val_metrics["accuracy"]}, indent=2))
    if bool(args.strict) and not warmstart_pass:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
