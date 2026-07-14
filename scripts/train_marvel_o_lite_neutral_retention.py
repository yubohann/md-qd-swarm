"""Tiny O-lite neutral-retention warmstart on official pointer tensors.

This is offline supervised warmstart only. It does not run MARVEL TestWorker,
does not start SAC, and does not constitute a weak/strong/paper gate.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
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
    parser.add_argument("--output-dir", default="paper_notes/marvel_opq_20260626_o_lite_neutral_retention_m3")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--learning-rate", type=float, default=2.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--ce-weight", type=float, default=0.05)
    parser.add_argument("--kl-weight", type=float, default=1.0)
    parser.add_argument("--logp-mse-weight", type=float, default=0.25)
    parser.add_argument("--max-neutral-action-diff", type=float, default=0.05)
    parser.add_argument("--max-val-mean-kl", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20260626)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    return parser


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


def _resolve(path: str) -> Path:
    out = Path(path)
    return out if out.is_absolute() else project_root() / out


def _split_rows(rows: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    map_ids = sorted({str(row.get("map_id", "")) for row in rows})
    if len(map_ids) > 1:
        val_map = map_ids[-1]
        train = [row for row in rows if str(row.get("map_id", "")) != val_map]
        val = [row for row in rows if str(row.get("map_id", "")) == val_map]
        if train and val:
            return train, val
    shuffled = list(rows)
    random.shuffle(shuffled)
    split = max(1, int(0.8 * len(shuffled)))
    return shuffled[:split], shuffled[split:]


def _tensorize(row: dict[str, Any], device: Any) -> dict[str, Any]:
    current = row["base_current_state"].to(device)
    if current.dim() == 1:
        current = current.reshape(1, -1)
    current = current.unsqueeze(0)
    return {
        "base_current_state": current,
        "base_candidate_keys": row["base_candidate_keys"].to(device).unsqueeze(0),
        "desc_prime": row["desc_prime"].to(device).reshape(1, -1),
        "candidate_descriptor_features": row["candidate_descriptor_features"].to(device).unsqueeze(0),
        "valid_action_mask": row["valid_action_mask"].to(device).reshape(1, -1),
        "base_logits": row["base_logits"].to(device).reshape(1, -1),
        "official_action": row["official_action"].to(device).reshape(1),
    }


def _loss_terms(adapter: Any, row: dict[str, Any], device: Any) -> tuple[Any, dict[str, float]]:
    import torch.nn.functional as F

    batch = _tensorize(row, device)
    out = adapter(
        base_current_state=batch["base_current_state"],
        base_candidate_keys=batch["base_candidate_keys"],
        desc_prime=batch["desc_prime"],
        candidate_descriptor_features=batch["candidate_descriptor_features"],
        valid_action_mask=batch["valid_action_mask"],
        base_logits=batch["base_logits"],
    )
    valid = batch["valid_action_mask"]
    teacher_logp = batch["base_logits"].masked_fill(~valid, -1.0e8)
    teacher_prob = teacher_logp.exp().masked_fill(~valid, 0.0)
    ce = F.nll_loss(out.logp, batch["official_action"])
    kl = (teacher_prob * (teacher_logp - out.logp)).masked_fill(~valid, 0.0).sum(dim=-1).mean()
    delta = (out.logp - teacher_logp).masked_select(valid)
    mse = delta.pow(2).mean() if delta.numel() else torch.zeros((), dtype=out.logp.dtype, device=out.logp.device)
    metrics = {
        "ce": float(ce.detach().cpu().item()),
        "kl": float(kl.detach().cpu().item()),
        "logp_mse": float(mse.detach().cpu().item()),
        "mask_violation_count": float(out.mask_violation_count),
        "candidate_delta_norm": float(out.candidate_delta_norm),
        "query_delta_norm": float(out.query_delta_norm),
    }
    return (ce, kl, mse), metrics


def _evaluate(adapter: Any, rows: Sequence[dict[str, Any]], device: Any) -> dict[str, float]:
    import torch

    if not rows:
        return {
            "row_count": 0.0,
            "action_diff_rate": 0.0,
            "mask_violation_rate": 0.0,
            "mean_kl": 0.0,
            "mean_ce": 0.0,
            "mean_logp_mse": 0.0,
            "max_abs_logp_delta": 0.0,
            "mean_candidate_delta_norm": 0.0,
        }
    action_diff = 0
    mask_violations = 0
    kls: list[float] = []
    ces: list[float] = []
    mses: list[float] = []
    max_abs_delta = 0.0
    candidate_norms: list[float] = []
    with torch.no_grad():
        for row in rows:
            batch = _tensorize(row, device)
            out = adapter(
                base_current_state=batch["base_current_state"],
                base_candidate_keys=batch["base_candidate_keys"],
                desc_prime=batch["desc_prime"],
                candidate_descriptor_features=batch["candidate_descriptor_features"],
                valid_action_mask=batch["valid_action_mask"],
                base_logits=batch["base_logits"],
            )
            valid = batch["valid_action_mask"]
            teacher_logp = batch["base_logits"].masked_fill(~valid, -1.0e8)
            teacher_prob = teacher_logp.exp().masked_fill(~valid, 0.0)
            pred = int(out.logp.argmax(dim=-1).detach().cpu().item())
            target = int(batch["official_action"].detach().cpu().item())
            action_diff += int(pred != target)
            mask_violations += int(out.mask_violation_count)
            row_metrics = _loss_terms(adapter, row, device)[1]
            ces.append(float(row_metrics["ce"]))
            kls.append(float(row_metrics["kl"]))
            mses.append(float(row_metrics["logp_mse"]))
            delta = (out.logp - teacher_logp).masked_select(valid)
            if delta.numel():
                max_abs_delta = max(max_abs_delta, float(delta.abs().max().detach().cpu().item()))
            candidate_norms.append(float(out.candidate_delta_norm))
    total = max(1, len(rows))
    return {
        "row_count": float(len(rows)),
        "action_diff_rate": float(action_diff / total),
        "mask_violation_rate": float(mask_violations / total),
        "mean_kl": float(sum(kls) / total),
        "mean_ce": float(sum(ces) / total),
        "mean_logp_mse": float(sum(mses) / total),
        "max_abs_logp_delta": float(max_abs_delta),
        "mean_candidate_delta_norm": float(sum(candidate_norms) / total),
    }


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# MARVEL O-Lite Neutral Retention Warmstart",
        "",
        f"OK: `{report.get('ok')}`",
        f"training_started: `{report.get('training_started')}`",
        f"official_rollouts_started: `{report.get('official_rollouts_started')}`",
        f"tensor rows: `{report.get('row_count')}`",
        f"retention pass: `{report.get('neutral_retention_pass')}`",
        "",
        "## Validation Metrics",
        "",
    ]
    for key, value in sorted((report.get("final_val_metrics") or {}).items()):
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(
        [
            "",
            "Boundary: offline O-lite neutral-retention warmstart only. It is not SAC, not a MARVEL weak gate, and not paper evidence.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    _add_project_path()
    from method.marvel_o_lite_pointer_adapter import MarvelOLitePointerAdapter

    args = build_argparser().parse_args()
    tensor_cache = _resolve(args.tensor_cache)
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    import torch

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
    train_rows, val_rows = _split_rows(rows)
    first = rows[0]
    embedding_dim = int(first["base_candidate_keys"].shape[-1])
    candidate_feature_dim = int(first["candidate_descriptor_features"].shape[-1])
    adapter = MarvelOLitePointerAdapter(
        embedding_dim=embedding_dim,
        candidate_feature_dim=candidate_feature_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=float(args.learning_rate), weight_decay=float(args.weight_decay))

    initial_train = _evaluate(adapter, train_rows, device)
    initial_val = _evaluate(adapter, val_rows, device)
    losses: list[float] = []
    for _epoch in range(int(args.epochs)):
        order = list(range(len(train_rows)))
        random.shuffle(order)
        for index in order:
            ce, kl, mse = _loss_terms(adapter, train_rows[index], device)[0]
            loss = float(args.ce_weight) * ce + float(args.kl_weight) * kl + float(args.logp_mse_weight) * mse
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), max_norm=5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))

    final_train = _evaluate(adapter, train_rows, device)
    final_val = _evaluate(adapter, val_rows, device)
    zero_identity_pass = bool(
        initial_val.get("action_diff_rate", 1.0) == 0.0
        and initial_val.get("mask_violation_rate", 1.0) == 0.0
        and initial_val.get("max_abs_logp_delta", 1.0) <= 1.0e-5
    )
    neutral_retention_pass = bool(
        final_val.get("action_diff_rate", 1.0) <= float(args.max_neutral_action_diff)
        and final_val.get("mask_violation_rate", 1.0) == 0.0
        and final_val.get("mean_kl", 1.0) <= float(args.max_val_mean_kl)
    )
    report = {
        "schema": "md_qd_swarm_marvel_o_lite_neutral_retention_warmstart_v1",
        "purpose": "o_lite_offline_neutral_retention_warmstart_only",
        "tensor_cache": str(tensor_cache),
        "output_dir": str(output_dir),
        "training_started": True,
        "official_rollouts_started": False,
        "sac_started": False,
        "weak_gate_started": False,
        "paper_table_eligible": False,
        "device": str(device),
        "row_count": len(rows),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "embedding_dim": embedding_dim,
        "candidate_feature_dim": candidate_feature_dim,
        "epochs": int(args.epochs),
        "losses": losses,
        "initial_train_metrics": initial_train,
        "initial_val_metrics": initial_val,
        "final_train_metrics": final_train,
        "final_val_metrics": final_val,
        "zero_identity_pass": zero_identity_pass,
        "neutral_retention_pass": neutral_retention_pass,
        "ok": bool(zero_identity_pass and neutral_retention_pass),
        "claim_boundary": "Offline O-lite neutral retention only; no non-neutral descriptor control and no official rollout policy evidence.",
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
            "adapter_state_dict": adapter.state_dict(),
            "report": report,
            "cache_metadata": report["cache_metadata"],
        },
        output_dir / "marvel_o_lite_neutral_retention_adapter.pt",
    )
    (output_dir / "marvel_o_lite_neutral_retention_report.json").write_text(
        json.dumps(_jsonable(report), indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_dir / "marvel_o_lite_neutral_retention_report.md", _jsonable(report))
    print(json.dumps({"output_dir": str(output_dir), "ok": report["ok"], "final_val_metrics": final_val}, indent=2, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
