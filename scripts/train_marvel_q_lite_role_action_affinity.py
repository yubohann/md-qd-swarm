"""Q-lite role-action affinity repair after redesigned causality failure.

This stays inside Q-lite: no option duration, no SND/DiCo loss, no role critic,
and no SAC.  It trains the existing RoleConditionedActionAdapter with
redesigned candidate-feature pseudo targets while retaining neutral official
behavior.
"""

from __future__ import annotations

import argparse
import json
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
    parser.add_argument("--descriptor-grounding-dir", default="paper_notes/marvel_opq_20260626_descriptor_redesign_controllability_audit")
    parser.add_argument("--base-q-checkpoint", default="paper_notes/marvel_opq_20260626_q_lite_role_retention_m3_redesign/marvel_q_lite_role_retention.pt")
    parser.add_argument("--output-dir", default="paper_notes/marvel_opq_20260626_q_lite_role_action_affinity_m3_redesign")
    parser.add_argument("--desc-delta", nargs=4, type=float, default=[0.0, 0.08, 0.08, -0.08])
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=1.5e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--neutral-kl-weight", type=float, default=1.0)
    parser.add_argument("--neutral-ce-weight", type=float, default=0.05)
    parser.add_argument("--nonneutral-ce-weight", type=float, default=0.15)
    parser.add_argument("--max-neutral-action-diff", type=float, default=0.05)
    parser.add_argument("--min-nonneutral-action-change", type=float, default=0.02)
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


def _pseudo_targets(candidate_features: Any, valid_masks: Any, feature_weights: Sequence[float]) -> Any:
    import torch

    weights = torch.tensor(
        list(feature_weights)[: int(candidate_features.shape[-1])],
        dtype=candidate_features.dtype,
        device=candidate_features.device,
    )
    if int(weights.numel()) < int(candidate_features.shape[-1]):
        weights = torch.cat(
            (
                weights,
                torch.zeros(int(candidate_features.shape[-1]) - int(weights.numel()), dtype=candidate_features.dtype, device=candidate_features.device),
            ),
            dim=0,
        )
    score = (candidate_features * weights.reshape(1, 1, 1, -1)).sum(dim=-1)
    score = score.masked_fill(~valid_masks, -1.0e8)
    return score.argmax(dim=-1).long()


def _metrics(
    model: Any,
    samples: Sequence[dict[str, Any]],
    batch_fn: Any,
    desc_like_fn: Any,
    neutral_desc: Sequence[float],
    target_desc: Sequence[float],
    feature_weights: Sequence[float],
    device: Any,
    batch_size: int,
) -> dict[str, float]:
    import torch
    import torch.nn.functional as F

    model.eval()
    neutral_diff = 0
    changed = 0
    pseudo_hit = 0
    pseudo_change = 0
    mask_violations = 0
    role_effect_sum = 0.0
    tokens = 0
    ce_sum = 0.0
    with torch.no_grad():
        for start in range(0, len(samples), batch_size):
            batch = batch_fn(samples[start:start + batch_size], device)
            batch["desc_prime"] = desc_like_fn(batch["desc_prime"], neutral_desc)
            neutral = model(
                desc_prime=batch["desc_prime"],
                node_features=batch["node_features"],
                frontier_distribution=batch["frontier_distribution"],
                agent_state=batch["agent_state"],
                base_agent_feature=batch["base_agent_feature"],
                valid_action_mask=batch["valid_action_mask"],
                base_logits=batch["base_logits"],
            )
            perturbed_batch = dict(batch)
            perturbed_batch["desc_prime"] = desc_like_fn(batch["desc_prime"], target_desc)
            directed = model(
                desc_prime=perturbed_batch["desc_prime"],
                node_features=batch["node_features"],
                frontier_distribution=batch["frontier_distribution"],
                agent_state=batch["agent_state"],
                base_agent_feature=batch["base_agent_feature"],
                valid_action_mask=batch["valid_action_mask"],
                base_logits=batch["base_logits"],
            )
            pseudo = _pseudo_targets(batch["candidate_descriptor_features"], batch["valid_action_mask"], feature_weights)
            neutral_action = neutral.logp.argmax(dim=-1)
            directed_action = directed.logp.argmax(dim=-1)
            neutral_diff += int((neutral_action != batch["official_actions"]).sum().detach().cpu().item())
            changed += int((neutral_action != directed_action).sum().detach().cpu().item())
            pseudo_hit += int((directed_action == pseudo).sum().detach().cpu().item())
            pseudo_change += int((pseudo != batch["official_actions"]).sum().detach().cpu().item())
            mask_violations += int(neutral.mask_violation_count + directed.mask_violation_count)
            ce_sum += float(F.nll_loss(neutral.logp.reshape(-1, neutral.logp.shape[-1]), batch["official_actions"].reshape(-1), reduction="sum").detach().cpu().item())
            role_effect_sum += float((directed.role_weights - neutral.role_weights).abs().mean().detach().cpu().item())
            tokens += int(batch["official_actions"].numel())
    denom = max(1, tokens)
    batches = max(1, (len(samples) + batch_size - 1) // batch_size)
    return {
        "token_count": float(tokens),
        "neutral_action_diff_rate": float(neutral_diff / denom),
        "nonneutral_action_change_rate": float(changed / denom),
        "nonneutral_pseudo_hit_rate": float(pseudo_hit / denom),
        "pseudo_target_diff_vs_official_rate": float(pseudo_change / denom),
        "mask_violation_rate": float(mask_violations / max(1, 2 * tokens)),
        "mean_neutral_ce": float(ce_sum / denom),
        "desc_role_effect_l1": float(role_effect_sum / batches),
    }


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# MARVEL Q-Lite Role-Action Affinity",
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
            "Boundary: offline Q-lite role-action affinity only. No option duration, no SND/DiCo, no role critic, no SAC, and no official rollout.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    _add_project_path()
    from method.marvel_descriptor_redesign import candidate_feature_weights_from_grounding_report, descriptor_axes_from_grounding_report
    from method.marvel_q_lite_role_adapter import MarvelQLiteRoleAdapter
    from scripts.train_marvel_q_lite_role_retention import (
        _batch,
        _build_samples,
        _desc_like,
        _load_grounding,
        _split_samples,
        _target_desc,
    )

    args = build_argparser().parse_args()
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

    tensor_cache = _resolve(args.tensor_cache)
    cache = torch.load(tensor_cache, map_location="cpu")
    rows = list(cache.get("rows", []))
    if not rows:
        raise RuntimeError(f"No tensor rows in {tensor_cache}")

    grounding = _load_grounding(_resolve(args.descriptor_grounding_dir))
    neutral_desc, target_desc = _target_desc(grounding, args.desc_delta)
    target_delta = [float(target_desc[i]) - float(neutral_desc[i]) for i in range(4)]
    feature_weights = candidate_feature_weights_from_grounding_report(grounding, target_delta, feature_dim=9)
    descriptor_axes = descriptor_axes_from_grounding_report(grounding)

    base_payload = torch.load(_resolve(args.base_q_checkpoint), map_location="cpu")
    base_report = base_payload["report"]
    max_actions = int(base_report["max_actions"])
    samples = _build_samples(rows, max_actions=max_actions, torch=torch)
    if not samples:
        raise RuntimeError("No Q-lite samples constructed")
    train_samples, val_samples = _split_samples(samples)
    model = MarvelQLiteRoleAdapter(
        node_dim=int(base_report["embedding_dim"]),
        frontier_dim=int(base_report["candidate_feature_dim"]),
        agent_state_dim=int(base_report["agent_state_dim"]),
        action_count=int(base_report["max_actions"]),
        embedding_dim=int(base_report["embedding_dim"]),
        num_roles=int(base_report["num_roles"]),
    ).to(device)
    model.load_state_dict(base_payload["model_state_dict"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.learning_rate), weight_decay=float(args.weight_decay))

    initial_train = _metrics(model, train_samples, _batch, _desc_like, neutral_desc, target_desc, feature_weights, device, int(args.batch_size))
    initial_val = _metrics(model, val_samples, _batch, _desc_like, neutral_desc, target_desc, feature_weights, device, int(args.batch_size))
    losses: list[float] = []
    for _epoch in range(int(args.epochs)):
        order = list(range(len(train_samples)))
        random.shuffle(order)
        model.train()
        for start in range(0, len(order), int(args.batch_size)):
            items = [train_samples[index] for index in order[start:start + int(args.batch_size)]]
            batch = _batch(items, device)
            batch["desc_prime"] = _desc_like(batch["desc_prime"], neutral_desc)
            neutral = model(
                desc_prime=batch["desc_prime"],
                node_features=batch["node_features"],
                frontier_distribution=batch["frontier_distribution"],
                agent_state=batch["agent_state"],
                base_agent_feature=batch["base_agent_feature"],
                valid_action_mask=batch["valid_action_mask"],
                base_logits=batch["base_logits"],
            )
            directed_desc = _desc_like(batch["desc_prime"], target_desc)
            directed = model(
                desc_prime=directed_desc,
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
            neutral_kl = (teacher_prob * (teacher_logp - neutral.logp)).masked_fill(~valid, 0.0).sum(dim=-1).mean()
            neutral_ce = F.nll_loss(neutral.logp.reshape(-1, neutral.logp.shape[-1]), batch["official_actions"].reshape(-1))
            pseudo = _pseudo_targets(batch["candidate_descriptor_features"], batch["valid_action_mask"], feature_weights)
            nonneutral_ce = F.nll_loss(directed.logp.reshape(-1, directed.logp.shape[-1]), pseudo.reshape(-1))
            loss = (
                float(args.neutral_kl_weight) * neutral_kl
                + float(args.neutral_ce_weight) * neutral_ce
                + float(args.nonneutral_ce_weight) * nonneutral_ce
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))

    final_train = _metrics(model, train_samples, _batch, _desc_like, neutral_desc, target_desc, feature_weights, device, int(args.batch_size))
    final_val = _metrics(model, val_samples, _batch, _desc_like, neutral_desc, target_desc, feature_weights, device, int(args.batch_size))
    role_action_affinity_pass = bool(
        final_val.get("neutral_action_diff_rate", 1.0) <= float(args.max_neutral_action_diff)
        and final_val.get("nonneutral_action_change_rate", 0.0) >= float(args.min_nonneutral_action_change)
        and final_val.get("mask_violation_rate", 1.0) == 0.0
    )
    report = {
        "schema": "md_qd_swarm_marvel_q_lite_role_action_affinity_repair_v1",
        "purpose": "q_lite_role_action_affinity_after_redesigned_causality_failure",
        "tensor_cache": str(tensor_cache),
        "descriptor_grounding_dir": str(_resolve(args.descriptor_grounding_dir)),
        "base_q_checkpoint": str(_resolve(args.base_q_checkpoint)),
        "output_dir": str(output_dir),
        "training_started": True,
        "official_rollouts_started": False,
        "option_duration_started": False,
        "snd_dico_loss_started": False,
        "role_critic_started": False,
        "role_option_sac_started": False,
        "weak_gate_started": False,
        "paper_table_eligible": False,
        "neutral_desc": neutral_desc,
        "target_desc": target_desc,
        "target_delta": target_delta,
        "descriptor_axes": descriptor_axes,
        "candidate_feature_weights": feature_weights,
        "row_count": len(rows),
        "sample_count": len(samples),
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "max_actions": int(base_report["max_actions"]),
        "embedding_dim": int(base_report["embedding_dim"]),
        "candidate_feature_dim": int(base_report["candidate_feature_dim"]),
        "agent_state_dim": int(base_report["agent_state_dim"]),
        "num_roles": int(base_report["num_roles"]),
        "epochs": int(args.epochs),
        "losses": losses,
        "initial_train_metrics": initial_train,
        "initial_val_metrics": initial_val,
        "final_train_metrics": final_train,
        "final_val_metrics": final_val,
        "role_action_affinity_pass": role_action_affinity_pass,
        "ok": role_action_affinity_pass,
        "claim_boundary": "Offline Q-lite role-action affinity only; no official rollout and no paper evidence.",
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
        output_dir / "marvel_q_lite_role_action_affinity.pt",
    )
    (output_dir / "marvel_q_lite_role_action_affinity_report.json").write_text(
        json.dumps(_jsonable(report), indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_dir / "marvel_q_lite_role_action_affinity_report.md", _jsonable(report))
    print(json.dumps({"output_dir": str(output_dir), "ok": report["ok"], "final_val_metrics": final_val}, indent=2, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
