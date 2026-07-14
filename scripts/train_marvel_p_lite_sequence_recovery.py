"""Tiny P-lite official sequence recovery warmstart.

This is not diffusion and not free segment execution. It trains the P-lite
masked GRU head on short official MARVEL waypoint-heading sequences from the
OPQ-lite tensor cache.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _add_project_path() -> None:
    root = project_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tensor-cache", default="paper_notes/marvel_opq_20260626_lite_replay_m3/marvel_opq_lite_tensor_cache.pt")
    parser.add_argument("--output-dir", default="paper_notes/marvel_opq_20260626_p_lite_sequence_recovery_m3")
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--learning-rate", type=float, default=5.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--max-action-diff-rate", type=float, default=0.70)
    parser.add_argument("--seed", type=int, default=20260626)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    return parser


def _resolve(path: str) -> Path:
    out = Path(path)
    return out if out.is_absolute() else project_root() / out


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "detach"):
        return _jsonable(value.detach().cpu())
    if hasattr(value, "tolist"):
        return _jsonable(value.tolist())
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    try:
        return float(value)
    except Exception:
        return str(value)


def _pad_2d(torch: Any, value: Any, width: int) -> Any:
    value = value.float()
    if int(value.shape[0]) >= width:
        return value[:width]
    pad = torch.zeros(width - int(value.shape[0]), int(value.shape[1]), dtype=value.dtype)
    return torch.cat((value, pad), dim=0)


def _pad_1d(torch: Any, value: Any, width: int, *, pad_value: float = -1.0e8) -> Any:
    if int(value.shape[0]) >= width:
        return value[:width]
    pad = torch.full((width - int(value.shape[0]),), float(pad_value), dtype=value.dtype)
    return torch.cat((value, pad), dim=0)


def _build_samples(rows: Sequence[dict[str, Any]], *, horizon: int, max_actions: int, torch: Any) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row.get("episode_id", "")), str(row.get("map_id", "")), int(row.get("agent_id", 0)))].append(row)
    samples: list[dict[str, Any]] = []
    for (_episode_id, map_id, agent_id), items in grouped.items():
        seq = sorted(items, key=lambda item: int(item.get("step_index", 0)))
        if len(seq) < horizon:
            continue
        for start in range(0, len(seq) - horizon + 1):
            chunk = seq[start:start + horizon]
            previous_actions: list[int] = []
            for offset in range(horizon):
                source_index = start + offset - 1
                if source_index < 0:
                    previous_actions.append(int(max_actions))
                else:
                    previous_actions.append(int(seq[source_index]["official_action"].item()))
            graph_context = torch.stack([row["base_current_state"].reshape(-1) for row in chunk], dim=0).mean(dim=0)
            valid_masks = torch.stack([
                _pad_1d(torch, row["valid_action_mask"].bool(), max_actions, pad_value=0.0).bool()
                for row in chunk
            ], dim=0)
            candidate_features = torch.stack([
                _pad_2d(torch, row["candidate_descriptor_features"], max_actions)
                for row in chunk
            ], dim=0)
            candidate_keys = torch.stack([
                _pad_2d(torch, row["base_candidate_keys"], max_actions)
                for row in chunk
            ], dim=0)
            official_actions = torch.tensor([int(row["official_action"].item()) for row in chunk], dtype=torch.long)
            samples.append(
                {
                    "map_id": str(map_id),
                    "agent_id": int(agent_id),
                    "start_step": int(chunk[0].get("step_index", 0)),
                    "graph_context": graph_context,
                    "previous_actions": torch.tensor(previous_actions, dtype=torch.long),
                    "desc_prime": chunk[0]["desc_prime"].float(),
                    "valid_action_masks": valid_masks,
                    "candidate_descriptor_features": candidate_features,
                    "candidate_action_embeddings": candidate_keys,
                    "official_actions": official_actions,
                }
            )
    return samples


def _split_samples(samples: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    map_ids = sorted({str(sample["map_id"]) for sample in samples})
    if len(map_ids) > 1:
        val_map = map_ids[-1]
        train = [sample for sample in samples if str(sample["map_id"]) != val_map]
        val = [sample for sample in samples if str(sample["map_id"]) == val_map]
        if train and val:
            return train, val
    shuffled = list(samples)
    random.shuffle(shuffled)
    split = max(1, int(0.8 * len(shuffled)))
    return shuffled[:split], shuffled[split:]


def _batch(samples: Sequence[dict[str, Any]], device: Any) -> dict[str, Any]:
    import torch

    return {
        "graph_context": torch.stack([sample["graph_context"] for sample in samples], dim=0).to(device),
        "previous_actions": torch.stack([sample["previous_actions"] for sample in samples], dim=0).to(device),
        "desc_prime": torch.stack([sample["desc_prime"] for sample in samples], dim=0).to(device),
        "valid_action_masks": torch.stack([sample["valid_action_masks"] for sample in samples], dim=0).to(device),
        "candidate_descriptor_features": torch.stack([sample["candidate_descriptor_features"] for sample in samples], dim=0).to(device),
        "candidate_action_embeddings": torch.stack([sample["candidate_action_embeddings"] for sample in samples], dim=0).to(device),
        "official_actions": torch.stack([sample["official_actions"] for sample in samples], dim=0).to(device),
    }


def _metrics(model: Any, samples: Sequence[dict[str, Any]], device: Any, batch_size: int) -> dict[str, float]:
    import torch
    import torch.nn.functional as F

    if not samples:
        return {
            "sample_count": 0.0,
            "token_count": 0.0,
            "action_diff_rate": 1.0,
            "top3_accuracy": 0.0,
            "mask_violation_rate": 1.0,
            "mean_ce": 0.0,
        }
    model.eval()
    diff = 0
    top3 = 0
    tokens = 0
    mask_violations = 0
    ce_sum = 0.0
    with torch.no_grad():
        for start in range(0, len(samples), batch_size):
            batch = _batch(samples[start:start + batch_size], device)
            out = model(**batch)
            flat_logp = out.logp.reshape(-1, out.logp.shape[-1])
            flat_targets = batch["official_actions"].reshape(-1)
            ce = F.nll_loss(flat_logp, flat_targets, reduction="sum")
            pred = out.logp.argmax(dim=-1)
            topk = out.logp.topk(k=min(3, out.logp.shape[-1]), dim=-1).indices
            diff += int((pred != batch["official_actions"]).sum().detach().cpu().item())
            top3 += int((topk == batch["official_actions"].unsqueeze(-1)).any(dim=-1).sum().detach().cpu().item())
            tokens += int(batch["official_actions"].numel())
            mask_violations += int(out.mask_violation_count)
            ce_sum += float(ce.detach().cpu().item())
    total = max(1, tokens)
    return {
        "sample_count": float(len(samples)),
        "token_count": float(tokens),
        "action_diff_rate": float(diff / total),
        "top3_accuracy": float(top3 / total),
        "mask_violation_rate": float(mask_violations / total),
        "mean_ce": float(ce_sum / total),
    }


def _majority_baseline(samples: Sequence[dict[str, Any]]) -> dict[str, float]:
    targets: list[int] = []
    for sample in samples:
        targets.extend(int(item) for item in sample["official_actions"].tolist())
    if not targets:
        return {"top1_accuracy": 0.0, "top3_accuracy": 0.0}
    counts = Counter(targets)
    common = [item for item, _count in counts.most_common(3)]
    return {
        "top1_accuracy": float(sum(1 for item in targets if item == common[0]) / len(targets)),
        "top3_accuracy": float(sum(1 for item in targets if item in set(common)) / len(targets)),
    }


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# MARVEL P-Lite Sequence Recovery",
        "",
        f"OK: `{report.get('ok')}`",
        f"training_started: `{report.get('training_started')}`",
        f"official_rollouts_started: `{report.get('official_rollouts_started')}`",
        f"samples: `{report.get('sample_count')}`",
        f"sequence_recovery_pass: `{report.get('sequence_recovery_pass')}`",
        "",
        "## Validation Metrics",
        "",
    ]
    for key, value in sorted((report.get("final_val_metrics") or {}).items()):
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## Majority Baseline", ""])
    for key, value in sorted((report.get("val_majority_baseline") or {}).items()):
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(
        [
            "",
            "Boundary: P-lite official sequence recovery only. No diffusion, no free segment execution, no official rollout policy claim.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    _add_project_path()
    from method.marvel_p_lite_sequence_recovery import MarvelPLiteSequenceRecovery

    args = build_argparser().parse_args()
    tensor_cache = _resolve(args.tensor_cache)
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    import torch
    import torch.nn.functional as F

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but torch.cuda.is_available() is false")
    device = torch.device(args.device)
    random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))

    cache = torch.load(tensor_cache, map_location="cpu")
    rows = list(cache.get("rows", []))
    if not rows:
        raise RuntimeError(f"No tensor rows in {tensor_cache}")
    max_actions = max(int(row["action_count"]) for row in rows)
    embedding_dim = int(rows[0]["base_candidate_keys"].shape[-1])
    candidate_feature_dim = int(rows[0]["candidate_descriptor_features"].shape[-1])
    samples = _build_samples(rows, horizon=int(args.horizon), max_actions=max_actions, torch=torch)
    if not samples:
        raise RuntimeError("No sequence samples constructed")
    train_samples, val_samples = _split_samples(samples)
    model = MarvelPLiteSequenceRecovery(
        embedding_dim=embedding_dim,
        action_count=max_actions,
        horizon=int(args.horizon),
        candidate_feature_dim=candidate_feature_dim,
        hidden_dim=int(args.hidden_dim),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.learning_rate), weight_decay=float(args.weight_decay))
    initial_train = _metrics(model, train_samples, device, int(args.batch_size))
    initial_val = _metrics(model, val_samples, device, int(args.batch_size))
    losses: list[float] = []
    for _epoch in range(int(args.epochs)):
        order = list(range(len(train_samples)))
        random.shuffle(order)
        model.train()
        for start in range(0, len(order), int(args.batch_size)):
            items = [train_samples[index] for index in order[start:start + int(args.batch_size)]]
            batch = _batch(items, device)
            out = model(**batch)
            loss = F.nll_loss(out.logp.reshape(-1, max_actions), batch["official_actions"].reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))

    final_train = _metrics(model, train_samples, device, int(args.batch_size))
    final_val = _metrics(model, val_samples, device, int(args.batch_size))
    sequence_recovery_pass = bool(
        final_val.get("mask_violation_rate", 1.0) == 0.0
        and final_val.get("action_diff_rate", 1.0) <= float(args.max_action_diff_rate)
        and final_val.get("action_diff_rate", 1.0) < 0.9336
    )
    report = {
        "schema": "md_qd_swarm_marvel_p_lite_sequence_recovery_warmstart_v1",
        "purpose": "p_lite_official_sequence_recovery_only",
        "tensor_cache": str(tensor_cache),
        "output_dir": str(output_dir),
        "training_started": True,
        "official_rollouts_started": False,
        "diffusion_started": False,
        "free_generation_started": False,
        "weak_gate_started": False,
        "paper_table_eligible": False,
        "device": str(device),
        "row_count": len(rows),
        "sample_count": len(samples),
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "horizon": int(args.horizon),
        "max_actions": int(max_actions),
        "embedding_dim": int(embedding_dim),
        "candidate_feature_dim": int(candidate_feature_dim),
        "epochs": int(args.epochs),
        "losses": losses,
        "initial_train_metrics": initial_train,
        "initial_val_metrics": initial_val,
        "final_train_metrics": final_train,
        "final_val_metrics": final_val,
        "train_majority_baseline": _majority_baseline(train_samples),
        "val_majority_baseline": _majority_baseline(val_samples),
        "sequence_recovery_pass": sequence_recovery_pass,
        "ok": sequence_recovery_pass,
        "claim_boundary": "Offline P-lite sequence recovery only; no descriptor-conditioned execution and no official rollout policy evidence.",
        "cache_metadata": {
            "schema": cache.get("schema"),
            "checkpoint_hash": cache.get("checkpoint_hash"),
            "config_hash": cache.get("config_hash"),
            "candidate_feature_order": cache.get("candidate_feature_order"),
            "accepted_descriptor_dimensions": cache.get("accepted_descriptor_dimensions"),
            "diagnostic_descriptor_dimensions": cache.get("diagnostic_descriptor_dimensions"),
        },
    }
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "report": report,
            "cache_metadata": report["cache_metadata"],
        },
        output_dir / "marvel_p_lite_sequence_recovery.pt",
    )
    (output_dir / "marvel_p_lite_sequence_recovery_report.json").write_text(
        json.dumps(_jsonable(report), indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_dir / "marvel_p_lite_sequence_recovery_report.md", _jsonable(report))
    print(json.dumps({"output_dir": str(output_dir), "ok": report["ok"], "final_val_metrics": final_val}, indent=2, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
