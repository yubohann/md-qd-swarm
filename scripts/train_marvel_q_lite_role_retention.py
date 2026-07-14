"""Tiny Q-lite neutral role-retention warmstart.

This script checks the Q-lite role-token interface on the same OPQ-lite tensor
cache used by O/P. It is offline only: no option duration, no SND/DiCo loss, no
role-option SAC, and no official rollout policy execution.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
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
    parser.add_argument("--descriptor-grounding-dir", default="paper_notes/marvel_opq_20260626_descriptor_redesign_controllability_audit")
    parser.add_argument("--output-dir", default="paper_notes/marvel_opq_20260626_q_lite_role_retention_m3_redesign")
    parser.add_argument("--desc-delta", nargs=4, type=float, default=[0.0, 0.08, 0.08, -0.08])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=2.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--ce-weight", type=float, default=0.05)
    parser.add_argument("--kl-weight", type=float, default=1.0)
    parser.add_argument("--max-neutral-action-diff", type=float, default=0.05)
    parser.add_argument("--max-val-mean-kl", type=float, default=0.05)
    parser.add_argument("--min-role-entropy-norm", type=float, default=0.20)
    parser.add_argument("--min-desc-role-effect", type=float, default=1.0e-5)
    parser.add_argument("--num-roles", type=int, default=8)
    parser.add_argument("--desc-init-scale", type=float, default=1.0)
    parser.add_argument("--role-prototype-scale", type=float, default=0.5)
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


def _pad_1d(torch: Any, value: Any, width: int, *, pad_value: float = -1.0e8) -> Any:
    if int(value.shape[0]) >= width:
        return value[:width]
    pad = torch.full((width - int(value.shape[0]),), float(pad_value), dtype=value.dtype)
    return torch.cat((value, pad), dim=0)


def _pad_2d(torch: Any, value: Any, width: int) -> Any:
    if int(value.shape[0]) >= width:
        return value[:width]
    pad = torch.zeros(width - int(value.shape[0]), int(value.shape[1]), dtype=value.dtype)
    return torch.cat((value, pad), dim=0)


def _candidate_mean(torch: Any, value: Any) -> Any:
    if int(value.shape[0]) <= 0:
        return torch.zeros(int(value.shape[-1]), dtype=torch.float32)
    return value.float().mean(dim=0)


def _build_samples(rows: Sequence[dict[str, Any]], *, max_actions: int, torch: Any) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row.get("episode_id", "")), str(row.get("map_id", "")), int(row.get("step_index", 0)))].append(row)
    samples: list[dict[str, Any]] = []
    for (_episode_id, map_id, step_index), items in grouped.items():
        agents = sorted(items, key=lambda item: int(item.get("agent_id", 0)))
        if len(agents) < 2:
            continue
        base_features = torch.stack([row["base_current_state"].reshape(-1).float() for row in agents], dim=0)
        candidate_means = torch.stack([_candidate_mean(torch, row["candidate_descriptor_features"]) for row in agents], dim=0)
        valid_masks = torch.stack([
            _pad_1d(torch, row["valid_action_mask"].bool(), max_actions, pad_value=0.0).bool()
            for row in agents
        ], dim=0)
        candidate_features = torch.stack([
            _pad_2d(torch, row["candidate_descriptor_features"].float(), max_actions)
            for row in agents
        ], dim=0)
        base_logits = torch.stack([
            _pad_1d(torch, row["base_logits"].float(), max_actions, pad_value=-1.0e8)
            for row in agents
        ], dim=0)
        action_counts = torch.tensor([float(row["action_count"]) for row in agents], dtype=torch.float32).reshape(-1, 1)
        valid_counts = torch.tensor([float(row["valid_action_mask"].sum().item()) for row in agents], dtype=torch.float32).reshape(-1, 1)
        agent_ids = torch.tensor([float(row["agent_id"]) for row in agents], dtype=torch.float32).reshape(-1, 1)
        step_ids = torch.full((len(agents), 1), float(step_index), dtype=torch.float32)
        agent_state = torch.cat(
            (
                base_features,
                agent_ids / max(1.0, float(len(agents) - 1)),
                step_ids / 32.0,
                action_counts / max(1.0, float(max_actions)),
                valid_counts / max(1.0, float(max_actions)),
            ),
            dim=-1,
        )
        samples.append(
            {
                "map_id": str(map_id),
                "step_index": int(step_index),
                "agent_count": int(len(agents)),
                "desc_prime": agents[0]["desc_prime"].float(),
                "node_features": base_features,
                "frontier_distribution": candidate_means,
                "candidate_descriptor_features": candidate_features,
                "agent_state": agent_state,
                "base_agent_feature": base_features,
                "valid_action_mask": valid_masks,
                "base_logits": base_logits,
                "official_actions": torch.tensor([int(row["official_action"].item()) for row in agents], dtype=torch.long),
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
        "desc_prime": torch.stack([sample["desc_prime"] for sample in samples], dim=0).to(device),
        "node_features": torch.stack([sample["node_features"] for sample in samples], dim=0).to(device),
        "frontier_distribution": torch.stack([sample["frontier_distribution"] for sample in samples], dim=0).to(device),
        "candidate_descriptor_features": torch.stack([sample["candidate_descriptor_features"] for sample in samples], dim=0).to(device),
        "agent_state": torch.stack([sample["agent_state"] for sample in samples], dim=0).to(device),
        "base_agent_feature": torch.stack([sample["base_agent_feature"] for sample in samples], dim=0).to(device),
        "valid_action_mask": torch.stack([sample["valid_action_mask"] for sample in samples], dim=0).to(device),
        "base_logits": torch.stack([sample["base_logits"] for sample in samples], dim=0).to(device),
        "official_actions": torch.stack([sample["official_actions"] for sample in samples], dim=0).to(device),
    }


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


def _bounds(grounding: dict[str, Any]) -> tuple[list[float], list[float]]:
    envelope = grounding.get("feasible_envelope")
    if isinstance(envelope, dict):
        return _clip_desc(envelope.get("minimum") or [0.0, 0.0, 0.0, 0.0]), _clip_desc(
            envelope.get("maximum") or [1.0, 1.0, 1.0, 1.0]
        )
    return [0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]


def _target_desc(grounding: dict[str, Any], delta: Sequence[float]) -> tuple[list[float], list[float]]:
    neutral = _clip_desc(grounding.get("neutral_desc") or [0.0, 0.0, 0.0, 0.0])
    lo, hi = _bounds(grounding)
    target = [max(lo[i], min(hi[i], neutral[i] + float(delta[i]))) for i in range(4)]
    return neutral, target


def _desc_like(desc: Any, values: Sequence[float]) -> Any:
    import torch

    out = torch.tensor(list(values)[:4], dtype=desc.dtype, device=desc.device).reshape(1, -1)
    while out.dim() < desc.dim():
        out = out.unsqueeze(0)
    return out.expand_as(desc).clamp(0.0, 1.0)


def _metrics(model: Any, samples: Sequence[dict[str, Any]], neutral_desc: Sequence[float], target_desc: Sequence[float], device: Any, batch_size: int, num_roles: int) -> dict[str, float]:
    import torch
    import torch.nn.functional as F

    if not samples:
        return {
            "sample_count": 0.0,
            "token_count": 0.0,
            "action_diff_rate": 1.0,
            "mask_violation_rate": 1.0,
            "mean_kl": 0.0,
            "mean_ce": 0.0,
            "role_entropy_norm": 0.0,
            "role_collapse_rate": 1.0,
            "desc_role_effect_l1": 0.0,
        }
    model.eval()
    diff = 0
    tokens = 0
    mask_violations = 0
    kl_sum = 0.0
    ce_sum = 0.0
    entropy_values: list[float] = []
    collapse_values: list[float] = []
    role_effect_values: list[float] = []
    with torch.no_grad():
        for start in range(0, len(samples), batch_size):
            batch = _batch(samples[start:start + batch_size], device)
            batch["desc_prime"] = _desc_like(batch["desc_prime"], neutral_desc)
            out = model(
                desc_prime=batch["desc_prime"],
                node_features=batch["node_features"],
                frontier_distribution=batch["frontier_distribution"],
                agent_state=batch["agent_state"],
                base_agent_feature=batch["base_agent_feature"],
                valid_action_mask=batch["valid_action_mask"],
                base_logits=batch["base_logits"],
            )
            valid = batch["valid_action_mask"]
            teacher_logp = batch["base_logits"].masked_fill(~valid, -1.0e8)
            teacher_prob = teacher_logp.exp().masked_fill(~valid, 0.0)
            flat_logp = out.logp.reshape(-1, out.logp.shape[-1])
            flat_targets = batch["official_actions"].reshape(-1)
            ce = F.nll_loss(flat_logp, flat_targets, reduction="sum")
            kl = (teacher_prob * (teacher_logp - out.logp)).masked_fill(~valid, 0.0).sum()
            pred = out.logp.argmax(dim=-1)
            diff += int((pred != batch["official_actions"]).sum().detach().cpu().item())
            tokens += int(batch["official_actions"].numel())
            mask_violations += int(out.mask_violation_count)
            ce_sum += float(ce.detach().cpu().item())
            kl_sum += float(kl.detach().cpu().item())
            entropy_values.append(float(out.role_entropy) / max(1.0e-9, math.log(max(2, num_roles))))
            collapse_values.append(float((out.role_weights.max(dim=-1).values > 0.95).float().mean().detach().cpu().item()))

            perturbed = model(
                desc_prime=_desc_like(batch["desc_prime"], target_desc),
                node_features=batch["node_features"],
                frontier_distribution=batch["frontier_distribution"],
                agent_state=batch["agent_state"],
                base_agent_feature=batch["base_agent_feature"],
                valid_action_mask=batch["valid_action_mask"],
                base_logits=batch["base_logits"],
            )
            role_effect_values.append(float((perturbed.role_weights - out.role_weights).abs().mean().detach().cpu().item()))
    total = max(1, tokens)
    denom = max(1, len(entropy_values))
    return {
        "sample_count": float(len(samples)),
        "token_count": float(tokens),
        "action_diff_rate": float(diff / total),
        "mask_violation_rate": float(mask_violations / total),
        "mean_kl": float(kl_sum / total),
        "mean_ce": float(ce_sum / total),
        "role_entropy_norm": float(sum(entropy_values) / denom),
        "role_collapse_rate": float(sum(collapse_values) / denom),
        "desc_role_effect_l1": float(sum(role_effect_values) / denom),
    }


def _init_descriptor_role_probe(model: Any, *, seed: int, desc_scale: float, role_scale: float) -> None:
    import torch

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    layer = model.desc_encoder.net[0]
    with torch.no_grad():
        layer.weight.copy_(torch.randn(layer.weight.shape, generator=generator, dtype=layer.weight.dtype) * float(desc_scale))
        layer.bias.zero_()
        model.role_allocator.role_prototypes.copy_(
            torch.randn(model.role_allocator.role_prototypes.shape, generator=generator, dtype=model.role_allocator.role_prototypes.dtype) * float(role_scale)
        )
    model.action_adapter.reset_identity()


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# MARVEL Q-Lite Role Retention",
        "",
        f"OK: `{report.get('ok')}`",
        f"training_started: `{report.get('training_started')}`",
        f"official_rollouts_started: `{report.get('official_rollouts_started')}`",
        f"samples: `{report.get('sample_count')}`",
        f"neutral_retention_pass: `{report.get('neutral_retention_pass')}`",
        f"role_interface_pass: `{report.get('role_interface_pass')}`",
        "",
        "## Validation Metrics",
        "",
    ]
    for key, value in sorted((report.get("final_val_metrics") or {}).items()):
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(
        [
            "",
            "Boundary: Q-lite neutral role interface only. No option duration, no SND/DiCo loss, no role-option SAC, and no realized descriptor-control claim.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    _add_project_path()
    from method.marvel_q_lite_role_adapter import MarvelQLiteRoleAdapter

    args = build_argparser().parse_args()
    tensor_cache = _resolve(args.tensor_cache)
    grounding = _load_grounding(_resolve(args.descriptor_grounding_dir))
    neutral_desc, target_desc = _target_desc(grounding, args.desc_delta)
    target_delta = [float(target_desc[i]) - float(neutral_desc[i]) for i in range(4)]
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
    samples = _build_samples(rows, max_actions=max_actions, torch=torch)
    if not samples:
        raise RuntimeError("No Q-lite step samples constructed")
    train_samples, val_samples = _split_samples(samples)
    agent_state_dim = int(samples[0]["agent_state"].shape[-1])
    model = MarvelQLiteRoleAdapter(
        node_dim=embedding_dim,
        frontier_dim=candidate_feature_dim,
        agent_state_dim=agent_state_dim,
        action_count=max_actions,
        embedding_dim=embedding_dim,
        num_roles=int(args.num_roles),
    ).to(device)
    _init_descriptor_role_probe(
        model,
        seed=int(args.seed),
        desc_scale=float(args.desc_init_scale),
        role_scale=float(args.role_prototype_scale),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.learning_rate), weight_decay=float(args.weight_decay))

    initial_train = _metrics(model, train_samples, neutral_desc, target_desc, device, int(args.batch_size), int(args.num_roles))
    initial_val = _metrics(model, val_samples, neutral_desc, target_desc, device, int(args.batch_size), int(args.num_roles))
    losses: list[float] = []
    for _epoch in range(int(args.epochs)):
        order = list(range(len(train_samples)))
        random.shuffle(order)
        model.train()
        for start in range(0, len(order), int(args.batch_size)):
            items = [train_samples[index] for index in order[start:start + int(args.batch_size)]]
            batch = _batch(items, device)
            batch["desc_prime"] = _desc_like(batch["desc_prime"], neutral_desc)
            out = model(
                desc_prime=batch["desc_prime"],
                node_features=batch["node_features"],
                frontier_distribution=batch["frontier_distribution"],
                agent_state=batch["agent_state"],
                base_agent_feature=batch["base_agent_feature"],
                valid_action_mask=batch["valid_action_mask"],
                base_logits=batch["base_logits"],
            )
            valid = batch["valid_action_mask"]
            teacher_logp = batch["base_logits"].masked_fill(~valid, -1.0e8)
            teacher_prob = teacher_logp.exp().masked_fill(~valid, 0.0)
            ce = F.nll_loss(out.logp.reshape(-1, max_actions), batch["official_actions"].reshape(-1))
            kl = (teacher_prob * (teacher_logp - out.logp)).masked_fill(~valid, 0.0).sum(dim=-1).mean()
            loss = float(args.ce_weight) * ce + float(args.kl_weight) * kl
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))

    final_train = _metrics(model, train_samples, neutral_desc, target_desc, device, int(args.batch_size), int(args.num_roles))
    final_val = _metrics(model, val_samples, neutral_desc, target_desc, device, int(args.batch_size), int(args.num_roles))
    neutral_retention_pass = bool(
        final_val.get("action_diff_rate", 1.0) <= float(args.max_neutral_action_diff)
        and final_val.get("mask_violation_rate", 1.0) == 0.0
        and final_val.get("mean_kl", 1.0) <= float(args.max_val_mean_kl)
    )
    role_interface_pass = bool(
        final_val.get("role_entropy_norm", 0.0) >= float(args.min_role_entropy_norm)
        and final_val.get("role_collapse_rate", 1.0) < 1.0
        and final_val.get("desc_role_effect_l1", 0.0) >= float(args.min_desc_role_effect)
    )
    report = {
        "schema": "md_qd_swarm_marvel_q_lite_role_retention_warmstart_v1",
        "purpose": "q_lite_neutral_role_interface_only",
        "tensor_cache": str(tensor_cache),
        "descriptor_grounding_dir": str(_resolve(args.descriptor_grounding_dir)),
        "output_dir": str(output_dir),
        "neutral_desc": neutral_desc,
        "target_desc": target_desc,
        "target_delta": target_delta,
        "training_started": True,
        "official_rollouts_started": False,
        "option_duration_started": False,
        "snd_dico_loss_started": False,
        "role_option_sac_started": False,
        "weak_gate_started": False,
        "paper_table_eligible": False,
        "device": str(device),
        "row_count": len(rows),
        "sample_count": len(samples),
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "max_actions": int(max_actions),
        "embedding_dim": int(embedding_dim),
        "candidate_feature_dim": int(candidate_feature_dim),
        "agent_state_dim": int(agent_state_dim),
        "num_roles": int(args.num_roles),
        "desc_init_scale": float(args.desc_init_scale),
        "role_prototype_scale": float(args.role_prototype_scale),
        "epochs": int(args.epochs),
        "losses": losses,
        "initial_train_metrics": initial_train,
        "initial_val_metrics": initial_val,
        "final_train_metrics": final_train,
        "final_val_metrics": final_val,
        "neutral_retention_pass": neutral_retention_pass,
        "role_interface_pass": role_interface_pass,
        "ok": bool(neutral_retention_pass and role_interface_pass),
        "claim_boundary": "Offline Q-lite neutral role interface only; no realized descriptor control and no official rollout policy evidence.",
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
        output_dir / "marvel_q_lite_role_retention.pt",
    )
    (output_dir / "marvel_q_lite_role_retention_report.json").write_text(
        json.dumps(_jsonable(report), indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_dir / "marvel_q_lite_role_retention_report.md", _jsonable(report))
    print(json.dumps({"output_dir": str(output_dir), "ok": report["ok"], "final_val_metrics": final_val}, indent=2, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
