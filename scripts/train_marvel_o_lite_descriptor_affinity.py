"""O-lite descriptor-action affinity warmstart.

This is the minimal follow-up to the non-neutral effect failure audit. It keeps
neutral descriptor retention against the official checkpoint and trains only a
non-neutral valid-action pseudo target derived from candidate descriptor
features plus G0 correlation signs.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _add_project_path() -> None:
    root = project_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tensor-cache", default="paper_notes/marvel_opq_20260626_lite_replay_m3/marvel_opq_lite_tensor_cache.pt")
    parser.add_argument("--descriptor-grounding-dir", default="paper_notes/marvel_opq_20260626_descriptor_grounding_m3")
    parser.add_argument("--base-o-checkpoint", default="paper_notes/marvel_opq_20260626_o_lite_neutral_retention_m3/marvel_o_lite_neutral_retention_adapter.pt")
    parser.add_argument("--output-dir", default="paper_notes/marvel_opq_20260626_o_lite_descriptor_affinity_m3")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--learning-rate", type=float, default=2.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--neutral-kl-weight", type=float, default=1.0)
    parser.add_argument("--neutral-ce-weight", type=float, default=0.05)
    parser.add_argument("--nonneutral-ce-weight", type=float, default=0.25)
    parser.add_argument("--max-neutral-action-diff", type=float, default=0.05)
    parser.add_argument("--min-nonneutral-action-change", type=float, default=0.01)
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


def _load_grounding(path: Path) -> dict[str, Any]:
    payload = json.loads((path / "descriptor_distribution_report.json").read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def _correlation_weights(grounding: Mapping[str, Any]) -> list[float]:
    # Feature order in tensor cache:
    # compactness, dispersion, communication, aggressiveness, ...
    weights = [0.0, 0.0, 0.0, 0.0]
    for row in grounding.get("dimensions", []):
        if not isinstance(row, Mapping) or not bool(row.get("accepted", False)):
            continue
        name = str(row.get("name"))
        corr = float(row.get("candidate_correlation", 0.0))
        if name == "compactness":
            weights[0] = 1.0 if corr >= 0 else -1.0
        elif name == "communication":
            weights[2] = 1.0 if corr >= 0 else -1.0
        elif name == "aggressiveness":
            weights[3] = 1.0 if corr >= 0 else -1.0
    return weights


def _perturb_desc(desc: Any) -> Any:
    import torch

    delta = torch.tensor([0.12, 0.0, 0.12, 0.12], dtype=desc.dtype, device=desc.device).reshape(1, -1)
    return (desc + delta).clamp(0.0, 1.0)


def _tensorize(row: dict[str, Any], device: Any) -> dict[str, Any]:
    current = row["base_current_state"].to(device)
    if current.dim() == 1:
        current = current.reshape(1, -1)
    return {
        "base_current_state": current.unsqueeze(0),
        "base_candidate_keys": row["base_candidate_keys"].to(device).unsqueeze(0),
        "desc_prime": row["desc_prime"].to(device).reshape(1, -1),
        "candidate_descriptor_features": row["candidate_descriptor_features"].to(device).unsqueeze(0),
        "valid_action_mask": row["valid_action_mask"].to(device).reshape(1, -1),
        "base_logits": row["base_logits"].to(device).reshape(1, -1),
        "official_action": row["official_action"].to(device).reshape(1),
    }


def _pseudo_target(row: dict[str, Any], weights: Sequence[float]) -> int:
    import torch

    features = row["candidate_descriptor_features"].float()
    valid = row["valid_action_mask"].bool()
    score = torch.zeros(features.shape[0], dtype=torch.float32)
    for idx, weight in enumerate(weights[:4]):
        if abs(float(weight)) > 0:
            score = score + float(weight) * features[:, idx]
    score = score.masked_fill(~valid, -1.0e8)
    return int(score.argmax().item())


def _loss(adapter: Any, row: dict[str, Any], weights: Sequence[float], device: Any, args: argparse.Namespace) -> tuple[Any, dict[str, float]]:
    import torch
    import torch.nn.functional as F

    batch = _tensorize(row, device)
    neutral = adapter(
        batch["base_current_state"],
        batch["base_candidate_keys"],
        batch["desc_prime"],
        batch["candidate_descriptor_features"],
        batch["valid_action_mask"],
        batch["base_logits"],
    )
    perturbed = adapter(
        batch["base_current_state"],
        batch["base_candidate_keys"],
        _perturb_desc(batch["desc_prime"]),
        batch["candidate_descriptor_features"],
        batch["valid_action_mask"],
        batch["base_logits"],
    )
    valid = batch["valid_action_mask"]
    teacher_logp = batch["base_logits"].masked_fill(~valid, -1.0e8)
    teacher_prob = teacher_logp.exp().masked_fill(~valid, 0.0)
    neutral_kl = (teacher_prob * (teacher_logp - neutral.logp)).masked_fill(~valid, 0.0).sum(dim=-1).mean()
    neutral_ce = F.nll_loss(neutral.logp, batch["official_action"])
    pseudo = torch.tensor([_pseudo_target(row, weights)], dtype=torch.long, device=device)
    nonneutral_ce = F.nll_loss(perturbed.logp, pseudo)
    loss = (
        float(args.neutral_kl_weight) * neutral_kl
        + float(args.neutral_ce_weight) * neutral_ce
        + float(args.nonneutral_ce_weight) * nonneutral_ce
    )
    return loss, {
        "neutral_kl": float(neutral_kl.detach().cpu().item()),
        "neutral_ce": float(neutral_ce.detach().cpu().item()),
        "nonneutral_ce": float(nonneutral_ce.detach().cpu().item()),
        "pseudo_target": int(pseudo.detach().cpu().item()),
        "official_action": int(batch["official_action"].detach().cpu().item()),
    }


def _evaluate(adapter: Any, rows: Sequence[dict[str, Any]], weights: Sequence[float], device: Any) -> dict[str, float]:
    import torch

    neutral_diff = 0
    changed = 0
    pseudo_hit = 0
    mask_violations = 0
    abs_delta_sum = 0.0
    pseudo_change = 0
    with torch.no_grad():
        for row in rows:
            batch = _tensorize(row, device)
            neutral = adapter(
                batch["base_current_state"],
                batch["base_candidate_keys"],
                batch["desc_prime"],
                batch["candidate_descriptor_features"],
                batch["valid_action_mask"],
                batch["base_logits"],
            )
            perturbed = adapter(
                batch["base_current_state"],
                batch["base_candidate_keys"],
                _perturb_desc(batch["desc_prime"]),
                batch["candidate_descriptor_features"],
                batch["valid_action_mask"],
                batch["base_logits"],
            )
            official = int(batch["official_action"].item())
            pseudo = _pseudo_target(row, weights)
            neutral_action = int(neutral.logp.argmax(dim=-1).item())
            perturbed_action = int(perturbed.logp.argmax(dim=-1).item())
            neutral_diff += int(neutral_action != official)
            changed += int(neutral_action != perturbed_action)
            pseudo_hit += int(perturbed_action == pseudo)
            pseudo_change += int(pseudo != official)
            mask_violations += int(neutral.mask_violation_count + perturbed.mask_violation_count)
            delta = (perturbed.logp - neutral.logp).masked_select(batch["valid_action_mask"])
            abs_delta_sum += float(delta.abs().mean().detach().cpu().item()) if delta.numel() else 0.0
    total = max(1, len(rows))
    return {
        "row_count": float(len(rows)),
        "neutral_action_diff_rate": float(neutral_diff / total),
        "nonneutral_action_change_rate": float(changed / total),
        "nonneutral_pseudo_hit_rate": float(pseudo_hit / total),
        "pseudo_target_diff_vs_official_rate": float(pseudo_change / total),
        "mask_violation_rate": float(mask_violations / max(1, 2 * total)),
        "mean_abs_logp_delta": float(abs_delta_sum / total),
    }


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


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# MARVEL O-Lite Descriptor Affinity Warmstart",
        "",
        f"OK: `{report.get('ok')}`",
        f"training_started: `{report.get('training_started')}`",
        f"official_rollouts_started: `{report.get('official_rollouts_started')}`",
        "",
        "## Validation Metrics",
        "",
    ]
    for key, value in sorted((report.get("final_val_metrics") or {}).items()):
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(
        [
            "",
            "Boundary: offline O-lite descriptor-action affinity warmstart only; no official rollout and no weak gate.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    _add_project_path()
    from method.marvel_o_lite_pointer_adapter import MarvelOLitePointerAdapter

    args = build_argparser().parse_args()
    tensor_cache = _resolve(args.tensor_cache)
    grounding_dir = _resolve(args.descriptor_grounding_dir)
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
    weights = _correlation_weights(_load_grounding(grounding_dir))
    embedding_dim = int(rows[0]["base_candidate_keys"].shape[-1])
    candidate_feature_dim = int(rows[0]["candidate_descriptor_features"].shape[-1])
    adapter = MarvelOLitePointerAdapter(embedding_dim=embedding_dim, candidate_feature_dim=candidate_feature_dim).to(device)
    base_payload = torch.load(_resolve(args.base_o_checkpoint), map_location="cpu")
    adapter.load_state_dict(base_payload["adapter_state_dict"])
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=float(args.learning_rate), weight_decay=float(args.weight_decay))

    initial_train = _evaluate(adapter, train_rows, weights, device)
    initial_val = _evaluate(adapter, val_rows, weights, device)
    losses: list[float] = []
    for _epoch in range(int(args.epochs)):
        order = list(range(len(train_rows)))
        random.shuffle(order)
        adapter.train()
        for index in order:
            loss, _metrics = _loss(adapter, train_rows[index], weights, device, args)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), max_norm=5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))
    adapter.eval()
    final_train = _evaluate(adapter, train_rows, weights, device)
    final_val = _evaluate(adapter, val_rows, weights, device)
    descriptor_affinity_pass = bool(
        final_val.get("neutral_action_diff_rate", 1.0) <= float(args.max_neutral_action_diff)
        and final_val.get("nonneutral_action_change_rate", 0.0) >= float(args.min_nonneutral_action_change)
        and final_val.get("mask_violation_rate", 1.0) == 0.0
    )
    report = {
        "schema": "md_qd_swarm_marvel_o_lite_descriptor_affinity_warmstart_v1",
        "purpose": "o_lite_minimal_descriptor_action_affinity_after_nonneutral_failure",
        "tensor_cache": str(tensor_cache),
        "base_o_checkpoint": str(_resolve(args.base_o_checkpoint)),
        "output_dir": str(output_dir),
        "training_started": True,
        "official_rollouts_started": False,
        "weak_gate_started": False,
        "paper_table_eligible": False,
        "row_count": len(rows),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "correlation_weights": list(weights),
        "epochs": int(args.epochs),
        "losses": losses,
        "initial_train_metrics": initial_train,
        "initial_val_metrics": initial_val,
        "final_train_metrics": final_train,
        "final_val_metrics": final_val,
        "descriptor_affinity_pass": descriptor_affinity_pass,
        "ok": descriptor_affinity_pass,
        "claim_boundary": "Offline pseudo-target descriptor-action affinity only; no official rollout and no paper evidence.",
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
        output_dir / "marvel_o_lite_descriptor_affinity_adapter.pt",
    )
    (output_dir / "marvel_o_lite_descriptor_affinity_report.json").write_text(
        json.dumps(_jsonable(report), indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_dir / "marvel_o_lite_descriptor_affinity_report.md", _jsonable(report))
    print(json.dumps({"output_dir": str(output_dir), "ok": report["ok"], "final_val_metrics": final_val}, indent=2, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
