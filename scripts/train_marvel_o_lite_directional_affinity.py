"""Train O-lite with descriptor-directional candidate pseudo-targets.

This is the minimum repair after the descriptor-causality audit: keep neutral
official retention, but make the non-neutral target depend on
``desc_target - neutral_desc`` instead of a fixed correlation-sign target.

No official rollout is started here and this is not a weak gate.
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
    parser.add_argument("--descriptor-grounding-dir", default="paper_notes/marvel_opq_20260626_descriptor_redesign_controllability_audit")
    parser.add_argument("--base-o-checkpoint", default="paper_notes/marvel_opq_20260626_o_lite_neutral_retention_m3/marvel_o_lite_neutral_retention_adapter.pt")
    parser.add_argument("--output-dir", default="paper_notes/marvel_opq_20260626_o_lite_directional_affinity_m3_redesign")
    parser.add_argument("--desc-delta", nargs=4, type=float, default=[0.0, 0.08, 0.08, -0.08])
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--learning-rate", type=float, default=1.5e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--neutral-kl-weight", type=float, default=1.0)
    parser.add_argument("--neutral-ce-weight", type=float, default=0.05)
    parser.add_argument("--directional-ce-weight", type=float, default=0.18)
    parser.add_argument("--max-neutral-action-diff", type=float, default=0.05)
    parser.add_argument("--min-directional-action-change", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=20260626)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    return parser


def _resolve(path: str | Path) -> Path:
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


def _clip_desc(values: Sequence[Any]) -> list[float]:
    out = []
    for value in list(values)[:4]:
        try:
            number = float(value)
        except Exception:
            number = 0.0
        out.append(max(0.0, min(1.0, number)))
    while len(out) < 4:
        out.append(0.0)
    return out


def _bounds(grounding: Mapping[str, Any]) -> tuple[list[float], list[float]]:
    envelope = grounding.get("feasible_envelope")
    if isinstance(envelope, Mapping):
        return _clip_desc(envelope.get("minimum") or [0.0, 0.0, 0.0, 0.0]), _clip_desc(
            envelope.get("maximum") or [1.0, 1.0, 1.0, 1.0]
        )
    return [0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]


def _target_desc(grounding: Mapping[str, Any], delta: Sequence[float]) -> tuple[list[float], list[float]]:
    neutral = _clip_desc(grounding.get("neutral_desc") or [0.0, 0.0, 0.0, 0.0])
    lo, hi = _bounds(grounding)
    target = [max(lo[i], min(hi[i], neutral[i] + float(delta[i]))) for i in range(4)]
    return neutral, target


def _accepted_mask(grounding: Mapping[str, Any]) -> list[bool]:
    from method.marvel_descriptor_redesign import accepted_axes_from_grounding_report, descriptor_axes_from_grounding_report

    accepted = set(accepted_axes_from_grounding_report(grounding))
    axes = descriptor_axes_from_grounding_report(grounding)
    return [axis in accepted for axis in axes[:4]]


def _tensorize(row: dict[str, Any], device: Any, desc_prime: Sequence[float] | None = None) -> dict[str, Any]:
    import torch

    current = row["base_current_state"].to(device)
    if current.dim() == 1:
        current = current.reshape(1, -1)
    if desc_prime is None:
        desc_tensor = row["desc_prime"].to(device).reshape(1, -1)
    else:
        desc_tensor = torch.tensor(list(desc_prime)[:4], dtype=row["desc_prime"].dtype, device=device).reshape(1, -1)
    return {
        "base_current_state": current.unsqueeze(0),
        "base_candidate_keys": row["base_candidate_keys"].to(device).unsqueeze(0),
        "desc_prime": desc_tensor,
        "candidate_descriptor_features": row["candidate_descriptor_features"].to(device).unsqueeze(0),
        "valid_action_mask": row["valid_action_mask"].to(device).reshape(1, -1),
        "base_logits": row["base_logits"].to(device).reshape(1, -1),
        "official_action": row["official_action"].to(device).reshape(1),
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


def _directional_target(row: dict[str, Any], feature_weights: Sequence[float]) -> int:
    import torch

    features = row["candidate_descriptor_features"].float()
    valid = row["valid_action_mask"].bool()
    weights = torch.tensor(list(feature_weights)[: int(features.shape[-1])], dtype=torch.float32)
    if int(weights.numel()) < int(features.shape[-1]):
        weights = torch.cat((weights, torch.zeros(int(features.shape[-1]) - int(weights.numel()), dtype=torch.float32)), dim=0)
    score = (features * weights.reshape(1, -1)).sum(dim=-1)
    score = score.masked_fill(~valid, -1.0e8)
    return int(score.argmax().item())


def _loss(adapter: Any, row: dict[str, Any], neutral_desc: Sequence[float], target_desc: Sequence[float], feature_weights: Sequence[float], device: Any, args: argparse.Namespace) -> tuple[Any, dict[str, float]]:
    import torch
    import torch.nn.functional as F

    batch = _tensorize(row, device, neutral_desc)
    target = torch.tensor(target_desc, dtype=batch["desc_prime"].dtype, device=device).reshape(1, -1)
    neutral = adapter(
        batch["base_current_state"],
        batch["base_candidate_keys"],
        batch["desc_prime"],
        batch["candidate_descriptor_features"],
        batch["valid_action_mask"],
        batch["base_logits"],
    )
    directed = adapter(
        batch["base_current_state"],
        batch["base_candidate_keys"],
        target,
        batch["candidate_descriptor_features"],
        batch["valid_action_mask"],
        batch["base_logits"],
    )
    valid = batch["valid_action_mask"]
    teacher_logp = batch["base_logits"].masked_fill(~valid, -1.0e8)
    teacher_prob = teacher_logp.exp().masked_fill(~valid, 0.0)
    neutral_kl = (teacher_prob * (teacher_logp - neutral.logp)).masked_fill(~valid, 0.0).sum(dim=-1).mean()
    neutral_ce = F.nll_loss(neutral.logp, batch["official_action"])
    pseudo = torch.tensor([_directional_target(row, feature_weights)], dtype=torch.long, device=device)
    directional_ce = F.nll_loss(directed.logp, pseudo)
    loss = (
        float(args.neutral_kl_weight) * neutral_kl
        + float(args.neutral_ce_weight) * neutral_ce
        + float(args.directional_ce_weight) * directional_ce
    )
    return loss, {
        "neutral_kl": float(neutral_kl.detach().cpu().item()),
        "neutral_ce": float(neutral_ce.detach().cpu().item()),
        "directional_ce": float(directional_ce.detach().cpu().item()),
        "pseudo_target": int(pseudo.detach().cpu().item()),
        "official_action": int(batch["official_action"].detach().cpu().item()),
    }


def _evaluate(adapter: Any, rows: Sequence[dict[str, Any]], neutral_desc: Sequence[float], target_desc: Sequence[float], feature_weights: Sequence[float], device: Any) -> dict[str, float]:
    import torch

    neutral_diff = 0
    changed = 0
    pseudo_hit = 0
    pseudo_change = 0
    mask_violations = 0
    abs_delta_sum = 0.0
    with torch.no_grad():
        for row in rows:
            batch = _tensorize(row, device, neutral_desc)
            target = torch.tensor(target_desc, dtype=batch["desc_prime"].dtype, device=device).reshape(1, -1)
            neutral = adapter(
                batch["base_current_state"],
                batch["base_candidate_keys"],
                batch["desc_prime"],
                batch["candidate_descriptor_features"],
                batch["valid_action_mask"],
                batch["base_logits"],
            )
            directed = adapter(
                batch["base_current_state"],
                batch["base_candidate_keys"],
                target,
                batch["candidate_descriptor_features"],
                batch["valid_action_mask"],
                batch["base_logits"],
            )
            official = int(batch["official_action"].item())
            pseudo = _directional_target(row, feature_weights)
            neutral_action = int(neutral.logp.argmax(dim=-1).item())
            directed_action = int(directed.logp.argmax(dim=-1).item())
            neutral_diff += int(neutral_action != official)
            changed += int(neutral_action != directed_action)
            pseudo_hit += int(directed_action == pseudo)
            pseudo_change += int(pseudo != official)
            mask_violations += int(neutral.mask_violation_count + directed.mask_violation_count)
            delta = (directed.logp - neutral.logp).masked_select(batch["valid_action_mask"])
            abs_delta_sum += float(delta.abs().mean().detach().cpu().item()) if delta.numel() else 0.0
    total = max(1, len(rows))
    return {
        "row_count": float(len(rows)),
        "neutral_action_diff_rate": float(neutral_diff / total),
        "directional_action_change_rate": float(changed / total),
        "directional_pseudo_hit_rate": float(pseudo_hit / total),
        "pseudo_target_diff_vs_official_rate": float(pseudo_change / total),
        "mask_violation_rate": float(mask_violations / max(1, 2 * total)),
        "mean_abs_logp_delta": float(abs_delta_sum / total),
    }


def _write_markdown(path: Path, report: Mapping[str, Any]) -> None:
    lines = [
        "# MARVEL O-Lite Directional Affinity Repair",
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
            "Boundary: offline directional O-lite repair only. No official rollout, no weak gate, no O-full component.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    _add_project_path()
    from method.marvel_o_lite_pointer_adapter import MarvelOLitePointerAdapter

    args = build_argparser().parse_args()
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

    cache = torch.load(_resolve(args.tensor_cache), map_location="cpu")
    rows = list(cache.get("rows", []))
    if not rows:
        raise RuntimeError(f"No tensor rows in {_resolve(args.tensor_cache)}")
    train_rows, val_rows = _split_rows(rows)
    grounding = _load_grounding(_resolve(args.descriptor_grounding_dir))
    neutral_desc, target_desc = _target_desc(grounding, args.desc_delta)
    target_delta = [float(target_desc[i]) - float(neutral_desc[i]) for i in range(4)]
    accepted = _accepted_mask(grounding)
    from method.marvel_descriptor_redesign import candidate_feature_weights_from_grounding_report, descriptor_axes_from_grounding_report

    descriptor_axes = descriptor_axes_from_grounding_report(grounding)
    feature_weights = candidate_feature_weights_from_grounding_report(grounding, target_delta, feature_dim=9)
    embedding_dim = int(rows[0]["base_candidate_keys"].shape[-1])
    candidate_feature_dim = int(rows[0]["candidate_descriptor_features"].shape[-1])
    adapter = MarvelOLitePointerAdapter(embedding_dim=embedding_dim, candidate_feature_dim=candidate_feature_dim).to(device)
    base_payload = torch.load(_resolve(args.base_o_checkpoint), map_location="cpu")
    adapter.load_state_dict(base_payload["adapter_state_dict"])
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=float(args.learning_rate), weight_decay=float(args.weight_decay))

    initial_train = _evaluate(adapter, train_rows, neutral_desc, target_desc, feature_weights, device)
    initial_val = _evaluate(adapter, val_rows, neutral_desc, target_desc, feature_weights, device)
    losses: list[float] = []
    for _epoch in range(int(args.epochs)):
        order = list(range(len(train_rows)))
        random.shuffle(order)
        adapter.train()
        for index in order:
            loss, _metrics = _loss(adapter, train_rows[index], neutral_desc, target_desc, feature_weights, device, args)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), max_norm=5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))
    adapter.eval()
    final_train = _evaluate(adapter, train_rows, neutral_desc, target_desc, feature_weights, device)
    final_val = _evaluate(adapter, val_rows, neutral_desc, target_desc, feature_weights, device)
    directional_affinity_pass = bool(
        final_val.get("neutral_action_diff_rate", 1.0) <= float(args.max_neutral_action_diff)
        and final_val.get("directional_action_change_rate", 0.0) >= float(args.min_directional_action_change)
        and final_val.get("mask_violation_rate", 1.0) == 0.0
    )
    report = {
        "schema": "md_qd_swarm_marvel_o_lite_directional_affinity_repair_v1",
        "purpose": "o_lite_directional_descriptor_action_affinity_after_causality_failure",
        "training_started": True,
        "official_rollouts_started": False,
        "weak_gate_started": False,
        "paper_table_eligible": False,
        "tensor_cache": str(_resolve(args.tensor_cache)),
        "base_o_checkpoint": str(_resolve(args.base_o_checkpoint)),
        "output_dir": str(output_dir),
        "row_count": len(rows),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "neutral_desc": neutral_desc,
        "target_desc": target_desc,
        "target_delta": target_delta,
        "descriptor_axes": descriptor_axes,
        "accepted_descriptor_mask": accepted,
        "candidate_feature_weights": feature_weights,
        "epochs": int(args.epochs),
        "losses": losses,
        "initial_train_metrics": initial_train,
        "initial_val_metrics": initial_val,
        "final_train_metrics": final_train,
        "final_val_metrics": final_val,
        "directional_affinity_pass": directional_affinity_pass,
        "ok": directional_affinity_pass,
        "claim_boundary": "Offline O-lite directional pseudo-target repair only; no official rollout and no paper evidence.",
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
        output_dir / "marvel_o_lite_directional_affinity_adapter.pt",
    )
    (output_dir / "marvel_o_lite_directional_affinity_report.json").write_text(
        json.dumps(_jsonable(report), indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_dir / "marvel_o_lite_directional_affinity_report.md", _jsonable(report))
    print(json.dumps({"output_dir": str(output_dir), "ok": report["ok"], "final_val_metrics": final_val}, indent=2, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
