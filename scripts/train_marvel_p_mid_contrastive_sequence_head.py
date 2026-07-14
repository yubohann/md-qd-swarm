"""P-mid contrastive descriptor sequence head.

This is the minimum P-mid repair after P-lite descriptor affinity was
descriptor-inert. It keeps the same masked GRU sequence head, adds no diffusion
and no free generation, and trains descriptor-specific controls:

neutral/shuffled/zero -> official sequence retention
nonneutral -> redesigned candidate-feature pseudo target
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
    parser.add_argument("--base-p-checkpoint", default="paper_notes/marvel_opq_20260626_p_lite_sequence_recovery_m3/marvel_p_lite_sequence_recovery.pt")
    parser.add_argument("--output-dir", default="paper_notes/marvel_opq_20260627_p_mid_contrastive_sequence_head_m3")
    parser.add_argument("--desc-delta", nargs=4, type=float, default=[0.0, 0.08, 0.08, -0.08])
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2.5e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--train-scope", choices=["all", "affinity_only"], default="affinity_only")
    parser.add_argument("--neutral-ce-weight", type=float, default=1.0)
    parser.add_argument("--control-ce-weight", type=float, default=0.5)
    parser.add_argument("--nonneutral-ce-weight", type=float, default=0.45)
    parser.add_argument("--max-neutral-action-diff", type=float, default=0.70)
    parser.add_argument("--min-nonneutral-action-change", type=float, default=0.02)
    parser.add_argument("--min-specificity-margin", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=20260627)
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


def _desc_variants(grounding: Mapping[str, Any], delta: Sequence[float]) -> dict[str, list[float]]:
    neutral = _clip_desc(grounding.get("neutral_desc") or [0.0, 0.0, 0.0, 0.0])
    lo, hi = _bounds(grounding)
    nonneutral = [max(lo[i], min(hi[i], neutral[i] + float(delta[i]))) for i in range(4)]
    shuffled = [nonneutral[0], nonneutral[3], nonneutral[1], nonneutral[2]]
    return {
        "neutral": neutral,
        "nonneutral": nonneutral,
        "shuffled": _clip_desc(shuffled),
        "zero": [0.0, 0.0, 0.0, 0.0],
    }


def _desc_like(desc: Any, values: Sequence[float]) -> Any:
    import torch

    out = torch.tensor(list(values)[:4], dtype=desc.dtype, device=desc.device).reshape(1, -1)
    while out.dim() < desc.dim():
        out = out.unsqueeze(0)
    return out.expand_as(desc).clamp(0.0, 1.0)


def _feature_weights(grounding: Mapping[str, Any], target_delta: Sequence[float]) -> list[float]:
    from method.marvel_descriptor_redesign import candidate_feature_weights_from_grounding_report

    return candidate_feature_weights_from_grounding_report(grounding, target_delta, feature_dim=9)


def _pseudo_targets(candidate_features: Any, valid_masks: Any, weights: Sequence[float]) -> Any:
    import torch

    score = torch.zeros(candidate_features.shape[:3], dtype=candidate_features.dtype, device=candidate_features.device)
    for idx, weight in enumerate(weights[: int(candidate_features.shape[-1])]):
        if abs(float(weight)) > 0:
            score = score + float(weight) * candidate_features[:, :, :, idx]
    score = score.masked_fill(~valid_masks, -1.0e8)
    return score.argmax(dim=-1).long()


def _metrics(
    model: Any,
    samples: Sequence[dict[str, Any]],
    batch_fn: Any,
    desc_variants: Mapping[str, Sequence[float]],
    weights: Sequence[float],
    device: Any,
    batch_size: int,
) -> dict[str, float]:
    import torch
    import torch.nn.functional as F

    model.eval()
    neutral_diff = 0
    nonneutral_change = 0
    shuffled_change = 0
    zero_change = 0
    pseudo_hit = 0
    pseudo_change = 0
    mask_violations = 0
    ce_sum = 0.0
    tokens = 0
    with torch.no_grad():
        for start in range(0, len(samples), batch_size):
            batch = batch_fn(samples[start:start + batch_size], device)
            base_desc = batch["desc_prime"]
            neutral_batch = dict(batch)
            neutral_batch["desc_prime"] = _desc_like(base_desc, desc_variants["neutral"])
            nonneutral_batch = dict(batch)
            nonneutral_batch["desc_prime"] = _desc_like(base_desc, desc_variants["nonneutral"])
            shuffled_batch = dict(batch)
            shuffled_batch["desc_prime"] = _desc_like(base_desc, desc_variants["shuffled"])
            zero_batch = dict(batch)
            zero_batch["desc_prime"] = _desc_like(base_desc, desc_variants["zero"])
            neutral = model(**neutral_batch)
            nonneutral = model(**nonneutral_batch)
            shuffled = model(**shuffled_batch)
            zero = model(**zero_batch)
            pseudo = _pseudo_targets(batch["candidate_descriptor_features"], batch["valid_action_masks"], weights)
            official = batch["official_actions"]
            neutral_action = neutral.logp.argmax(dim=-1)
            nonneutral_action = nonneutral.logp.argmax(dim=-1)
            shuffled_action = shuffled.logp.argmax(dim=-1)
            zero_action = zero.logp.argmax(dim=-1)
            neutral_diff += int((neutral_action != official).sum().detach().cpu().item())
            nonneutral_change += int((nonneutral_action != neutral_action).sum().detach().cpu().item())
            shuffled_change += int((shuffled_action != neutral_action).sum().detach().cpu().item())
            zero_change += int((zero_action != neutral_action).sum().detach().cpu().item())
            pseudo_hit += int((nonneutral_action == pseudo).sum().detach().cpu().item())
            pseudo_change += int((pseudo != official).sum().detach().cpu().item())
            mask_violations += int(neutral.mask_violation_count + nonneutral.mask_violation_count + shuffled.mask_violation_count + zero.mask_violation_count)
            ce_sum += float(F.nll_loss(neutral.logp.reshape(-1, neutral.logp.shape[-1]), official.reshape(-1), reduction="sum").detach().cpu().item())
            tokens += int(official.numel())
    denom = max(1, tokens)
    return {
        "token_count": float(tokens),
        "neutral_action_diff_rate": float(neutral_diff / denom),
        "nonneutral_action_change_rate": float(nonneutral_change / denom),
        "shuffled_action_change_rate": float(shuffled_change / denom),
        "zero_action_change_rate": float(zero_change / denom),
        "specificity_action_margin": float(nonneutral_change / denom - max(shuffled_change / denom, zero_change / denom)),
        "nonneutral_pseudo_hit_rate": float(pseudo_hit / denom),
        "pseudo_target_diff_vs_official_rate": float(pseudo_change / denom),
        "mask_violation_rate": float(mask_violations / max(1, 4 * tokens)),
        "mean_neutral_ce": float(ce_sum / denom),
    }


def _write_markdown(path: Path, report: Mapping[str, Any]) -> None:
    lines = [
        "# MARVEL P-Mid Contrastive Sequence Head",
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
            "Boundary: offline P-mid contrastive sequence-head repair only. No diffusion, no free generation, no official rollout, no weak gate.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    _add_project_path()
    from method.marvel_p_lite_sequence_recovery import MarvelPLiteSequenceRecovery
    from scripts.train_marvel_p_lite_sequence_recovery import _batch, _build_samples, _split_samples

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

    cache = torch.load(_resolve(args.tensor_cache), map_location="cpu")
    rows = list(cache.get("rows", []))
    if not rows:
        raise RuntimeError("No tensor rows")
    base_payload = torch.load(_resolve(args.base_p_checkpoint), map_location="cpu")
    base_report = base_payload["report"]
    grounding = _load_grounding(_resolve(args.descriptor_grounding_dir))
    desc_variants = _desc_variants(grounding, args.desc_delta)
    target_delta = [float(desc_variants["nonneutral"][i]) - float(desc_variants["neutral"][i]) for i in range(4)]
    weights = _feature_weights(grounding, target_delta)
    samples = _build_samples(rows, horizon=int(base_report["horizon"]), max_actions=int(base_report["max_actions"]), torch=torch)
    train_samples, val_samples = _split_samples(samples)
    model = MarvelPLiteSequenceRecovery(
        embedding_dim=int(base_report["embedding_dim"]),
        action_count=int(base_report["max_actions"]),
        horizon=int(base_report["horizon"]),
        candidate_feature_dim=int(base_report["candidate_feature_dim"]),
        hidden_dim=int(base_report.get("hidden_dim", 192)),
    ).to(device)
    load_result = model.load_state_dict(base_payload["model_state_dict"], strict=False)
    if args.train_scope == "affinity_only":
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for parameter in model.desc_candidate_affinity.parameters():
            parameter.requires_grad_(True)
    trainable_parameters = [parameter for parameter in model.parameters() if bool(parameter.requires_grad)]
    optimizer = torch.optim.AdamW(trainable_parameters, lr=float(args.learning_rate), weight_decay=float(args.weight_decay))

    initial_train = _metrics(model, train_samples, _batch, desc_variants, weights, device, int(args.batch_size))
    initial_val = _metrics(model, val_samples, _batch, desc_variants, weights, device, int(args.batch_size))
    losses: list[float] = []
    for _epoch in range(int(args.epochs)):
        order = list(range(len(train_samples)))
        random.shuffle(order)
        model.train()
        for start in range(0, len(order), int(args.batch_size)):
            items = [train_samples[index] for index in order[start:start + int(args.batch_size)]]
            batch = _batch(items, device)
            base_desc = batch["desc_prime"]
            neutral_batch = dict(batch)
            neutral_batch["desc_prime"] = _desc_like(base_desc, desc_variants["neutral"])
            nonneutral_batch = dict(batch)
            nonneutral_batch["desc_prime"] = _desc_like(base_desc, desc_variants["nonneutral"])
            shuffled_batch = dict(batch)
            shuffled_batch["desc_prime"] = _desc_like(base_desc, desc_variants["shuffled"])
            zero_batch = dict(batch)
            zero_batch["desc_prime"] = _desc_like(base_desc, desc_variants["zero"])
            neutral = model(**neutral_batch)
            nonneutral = model(**nonneutral_batch)
            shuffled = model(**shuffled_batch)
            zero = model(**zero_batch)
            official = batch["official_actions"]
            pseudo = _pseudo_targets(batch["candidate_descriptor_features"], batch["valid_action_masks"], weights)
            neutral_ce = F.nll_loss(neutral.logp.reshape(-1, neutral.logp.shape[-1]), official.reshape(-1))
            nonneutral_ce = F.nll_loss(nonneutral.logp.reshape(-1, nonneutral.logp.shape[-1]), pseudo.reshape(-1))
            shuffled_ce = F.nll_loss(shuffled.logp.reshape(-1, shuffled.logp.shape[-1]), official.reshape(-1))
            zero_ce = F.nll_loss(zero.logp.reshape(-1, zero.logp.shape[-1]), official.reshape(-1))
            loss = (
                float(args.neutral_ce_weight) * neutral_ce
                + float(args.nonneutral_ce_weight) * nonneutral_ce
                + float(args.control_ce_weight) * (shuffled_ce + zero_ce)
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))

    final_train = _metrics(model, train_samples, _batch, desc_variants, weights, device, int(args.batch_size))
    final_val = _metrics(model, val_samples, _batch, desc_variants, weights, device, int(args.batch_size))
    contrastive_pass = bool(
        final_val.get("neutral_action_diff_rate", 1.0) <= float(args.max_neutral_action_diff)
        and final_val.get("mask_violation_rate", 1.0) == 0.0
        and final_val.get("nonneutral_action_change_rate", 0.0) >= float(args.min_nonneutral_action_change)
        and final_val.get("specificity_action_margin", -1.0) >= float(args.min_specificity_margin)
    )
    report = {
        "schema": "md_qd_swarm_marvel_p_mid_contrastive_sequence_head_v1",
        "purpose": "p_mid_descriptor_specific_sequence_control_after_lite_failure",
        "training_started": True,
        "official_rollouts_started": False,
        "diffusion_started": False,
        "free_generation_started": False,
        "weak_gate_started": False,
        "paper_table_eligible": False,
        "tensor_cache": str(_resolve(args.tensor_cache)),
        "descriptor_grounding_dir": str(_resolve(args.descriptor_grounding_dir)),
        "base_p_checkpoint": str(_resolve(args.base_p_checkpoint)),
        "output_dir": str(output_dir),
        "desc_variants": desc_variants,
        "target_delta": target_delta,
        "candidate_feature_weights": weights,
        "sample_count": len(samples),
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "base_checkpoint_missing_keys": list(load_result.missing_keys),
        "base_checkpoint_unexpected_keys": list(load_result.unexpected_keys),
        "epochs": int(args.epochs),
        "train_scope": str(args.train_scope),
        "trainable_parameter_count": int(sum(parameter.numel() for parameter in trainable_parameters)),
        "losses": losses,
        "initial_train_metrics": initial_train,
        "initial_val_metrics": initial_val,
        "final_train_metrics": final_train,
        "final_val_metrics": final_val,
        "contrastive_sequence_pass": contrastive_pass,
        "ok": contrastive_pass,
        "claim_boundary": "Offline P-mid contrastive sequence-head repair only; no official rollout and no paper evidence.",
        "cache_metadata": {
            "schema": cache.get("schema"),
            "checkpoint_hash": cache.get("checkpoint_hash"),
            "config_hash": cache.get("config_hash"),
            "candidate_feature_order": cache.get("candidate_feature_order"),
            "accepted_descriptor_dimensions": cache.get("accepted_descriptor_dimensions"),
            "diagnostic_descriptor_dimensions": cache.get("diagnostic_descriptor_dimensions"),
        },
        "model_config": {
            "embedding_dim": int(base_report["embedding_dim"]),
            "max_actions": int(base_report["max_actions"]),
            "horizon": int(base_report["horizon"]),
            "candidate_feature_dim": int(base_report["candidate_feature_dim"]),
            "hidden_dim": int(base_report.get("hidden_dim", 192)),
        },
    }
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "report": report,
            "cache_metadata": report["cache_metadata"],
        },
        output_dir / "marvel_p_mid_contrastive_sequence_head.pt",
    )
    (output_dir / "marvel_p_mid_contrastive_sequence_head_report.json").write_text(
        json.dumps(_jsonable(report), indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_dir / "marvel_p_mid_contrastive_sequence_head_report.md", _jsonable(report))
    print(json.dumps({"output_dir": str(output_dir), "ok": report["ok"], "final_val_metrics": final_val}, indent=2, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
