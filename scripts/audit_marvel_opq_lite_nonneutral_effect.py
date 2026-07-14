"""Audit non-neutral descriptor effect for trained MARVEL O/P/Q-lite models.

This is an offline ablation audit. It does not run official TestWorker and does
not start a weak gate. The goal is to check whether trained lite checkpoints
react to non-neutral descriptor perturbations before any rollout scale-up.
"""

from __future__ import annotations

import argparse
import json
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
    parser.add_argument("--o-checkpoint", default="paper_notes/marvel_opq_20260626_o_lite_neutral_retention_m3/marvel_o_lite_neutral_retention_adapter.pt")
    parser.add_argument("--p-checkpoint", default="paper_notes/marvel_opq_20260626_p_lite_sequence_recovery_m3/marvel_p_lite_sequence_recovery.pt")
    parser.add_argument("--q-checkpoint", default="paper_notes/marvel_opq_20260626_q_lite_role_retention_m3/marvel_q_lite_role_retention.pt")
    parser.add_argument("--output-dir", default="paper_notes/marvel_opq_20260626_lite_nonneutral_effect_m3")
    parser.add_argument("--min-action-change-rate", type=float, default=0.01)
    parser.add_argument("--min-role-effect", type=float, default=1.0e-5)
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


def _perturb_desc(desc: Any) -> Any:
    import torch

    delta = torch.tensor([0.12, 0.0, 0.12, 0.12], dtype=desc.dtype, device=desc.device)
    while delta.dim() < desc.dim():
        delta = delta.unsqueeze(0)
    return (desc + delta).clamp(0.0, 1.0)


def _pad_1d(torch: Any, value: Any, width: int, *, pad_value: float = -1.0e8) -> Any:
    if int(value.shape[0]) >= width:
        return value[:width]
    pad = torch.full((width - int(value.shape[0]),), float(pad_value), dtype=value.dtype)
    return torch.cat((value, pad), dim=0)


def _pad_2d(torch: Any, value: Any, width: int) -> Any:
    value = value.float()
    if int(value.shape[0]) >= width:
        return value[:width]
    pad = torch.zeros(width - int(value.shape[0]), int(value.shape[1]), dtype=value.dtype)
    return torch.cat((value, pad), dim=0)


def _audit_o(model: Any, rows: Sequence[dict[str, Any]], device: Any) -> dict[str, float]:
    import torch

    changed = 0
    teacher_diff = 0
    mask_violations = 0
    total = 0
    abs_delta_sum = 0.0
    with torch.no_grad():
        for row in rows:
            current = row["base_current_state"].reshape(1, 1, -1).to(device)
            keys = row["base_candidate_keys"].unsqueeze(0).to(device)
            features = row["candidate_descriptor_features"].unsqueeze(0).to(device)
            mask = row["valid_action_mask"].reshape(1, -1).to(device)
            base_logits = row["base_logits"].reshape(1, -1).to(device)
            desc = row["desc_prime"].reshape(1, -1).to(device)
            neutral = model(current, keys, desc, features, mask, base_logits)
            perturbed = model(current, keys, _perturb_desc(desc), features, mask, base_logits)
            neutral_action = int(neutral.logp.argmax(dim=-1).item())
            perturbed_action = int(perturbed.logp.argmax(dim=-1).item())
            teacher_action = int(row["official_action"].item())
            changed += int(neutral_action != perturbed_action)
            teacher_diff += int(perturbed_action != teacher_action)
            mask_violations += int(neutral.mask_violation_count + perturbed.mask_violation_count)
            delta = (perturbed.logp - neutral.logp).masked_select(mask)
            abs_delta_sum += float(delta.abs().mean().detach().cpu().item()) if delta.numel() else 0.0
            total += 1
    denom = max(1, total)
    return {
        "row_count": float(total),
        "descriptor_action_change_rate": float(changed / denom),
        "perturbed_action_diff_vs_teacher": float(teacher_diff / denom),
        "mask_violation_rate": float(mask_violations / max(1, 2 * total)),
        "mean_abs_logp_delta": float(abs_delta_sum / denom),
    }


def _audit_p(model: Any, samples: Sequence[dict[str, Any]], device: Any, batch_fn: Any, batch_size: int = 32) -> dict[str, float]:
    import torch

    changed = 0
    teacher_diff = 0
    mask_violations = 0
    tokens = 0
    with torch.no_grad():
        for start in range(0, len(samples), batch_size):
            batch = batch_fn(samples[start:start + batch_size], device)
            neutral = model(**batch)
            perturbed_batch = dict(batch)
            perturbed_batch["desc_prime"] = _perturb_desc(batch["desc_prime"])
            perturbed = model(**perturbed_batch)
            neutral_action = neutral.logp.argmax(dim=-1)
            perturbed_action = perturbed.logp.argmax(dim=-1)
            changed += int((neutral_action != perturbed_action).sum().detach().cpu().item())
            teacher_diff += int((perturbed_action != batch["official_actions"]).sum().detach().cpu().item())
            mask_violations += int(neutral.mask_violation_count + perturbed.mask_violation_count)
            tokens += int(batch["official_actions"].numel())
    denom = max(1, tokens)
    return {
        "token_count": float(tokens),
        "descriptor_action_change_rate": float(changed / denom),
        "perturbed_action_diff_vs_teacher": float(teacher_diff / denom),
        "mask_violation_rate": float(mask_violations / max(1, 2 * tokens)),
    }


def _audit_q(model: Any, samples: Sequence[dict[str, Any]], device: Any, batch_fn: Any, batch_size: int = 12) -> dict[str, float]:
    import torch

    changed = 0
    teacher_diff = 0
    mask_violations = 0
    tokens = 0
    role_effect_sum = 0.0
    role_entropy_sum = 0.0
    batches = 0
    with torch.no_grad():
        for start in range(0, len(samples), batch_size):
            batch = batch_fn(samples[start:start + batch_size], device)
            kwargs = {
                "desc_prime": batch["desc_prime"],
                "node_features": batch["node_features"],
                "frontier_distribution": batch["frontier_distribution"],
                "agent_state": batch["agent_state"],
                "base_agent_feature": batch["base_agent_feature"],
                "valid_action_mask": batch["valid_action_mask"],
                "base_logits": batch["base_logits"],
            }
            neutral = model(**kwargs)
            kwargs["desc_prime"] = _perturb_desc(batch["desc_prime"])
            perturbed = model(**kwargs)
            neutral_action = neutral.logp.argmax(dim=-1)
            perturbed_action = perturbed.logp.argmax(dim=-1)
            changed += int((neutral_action != perturbed_action).sum().detach().cpu().item())
            teacher_diff += int((perturbed_action != batch["official_actions"]).sum().detach().cpu().item())
            mask_violations += int(neutral.mask_violation_count + perturbed.mask_violation_count)
            tokens += int(batch["official_actions"].numel())
            role_effect_sum += float((perturbed.role_weights - neutral.role_weights).abs().mean().detach().cpu().item())
            role_entropy_sum += float(neutral.role_entropy)
            batches += 1
    denom = max(1, tokens)
    return {
        "token_count": float(tokens),
        "descriptor_action_change_rate": float(changed / denom),
        "perturbed_action_diff_vs_teacher": float(teacher_diff / denom),
        "mask_violation_rate": float(mask_violations / max(1, 2 * tokens)),
        "desc_role_effect_l1": float(role_effect_sum / max(1, batches)),
        "role_entropy": float(role_entropy_sum / max(1, batches)),
    }


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# MARVEL OPQ-Lite Non-Neutral Descriptor Effect Audit",
        "",
        f"OK for weak gate: `{report.get('ok_for_weak_gate')}`",
        f"official_rollouts_started: `{report.get('official_rollouts_started')}`",
        f"training_started: `{report.get('training_started')}`",
        "",
        "| Route | Action effect | Mask violation | Route ready |",
        "|---|---:|---:|---:|",
    ]
    for route in ("O", "P", "Q"):
        row = report.get("routes", {}).get(route, {})
        effect_key = "desc_role_effect_l1" if route == "Q" else "descriptor_action_change_rate"
        lines.append(
            f"| `{route}` | `{row.get(effect_key)}` | `{row.get('mask_violation_rate')}` | `{row.get('route_ready_for_nonneutral_rollout')}` |"
        )
    lines.extend(["", "## Boundary", "", str(report.get("claim_boundary"))])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    _add_project_path()
    from method.marvel_o_lite_pointer_adapter import MarvelOLitePointerAdapter
    from method.marvel_p_lite_sequence_recovery import MarvelPLiteSequenceRecovery
    from method.marvel_q_lite_role_adapter import MarvelQLiteRoleAdapter
    from scripts.train_marvel_p_lite_sequence_recovery import _batch as p_batch
    from scripts.train_marvel_p_lite_sequence_recovery import _build_samples as p_build_samples
    from scripts.train_marvel_q_lite_role_retention import _batch as q_batch
    from scripts.train_marvel_q_lite_role_retention import _build_samples as q_build_samples

    args = build_argparser().parse_args()
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but torch.cuda.is_available() is false")
    device = torch.device(args.device)
    cache = torch.load(_resolve(args.tensor_cache), map_location="cpu")
    rows = list(cache.get("rows", []))
    if not rows:
        raise RuntimeError("tensor cache has no rows")
    max_actions = max(int(row["action_count"]) for row in rows)
    embedding_dim = int(rows[0]["base_candidate_keys"].shape[-1])
    candidate_feature_dim = int(rows[0]["candidate_descriptor_features"].shape[-1])

    o_payload = torch.load(_resolve(args.o_checkpoint), map_location="cpu")
    o_model = MarvelOLitePointerAdapter(embedding_dim=embedding_dim, candidate_feature_dim=candidate_feature_dim).to(device)
    o_model.load_state_dict(o_payload["adapter_state_dict"])
    o_model.eval()

    p_payload = torch.load(_resolve(args.p_checkpoint), map_location="cpu")
    p_report = p_payload["report"]
    if "embedding_dim" not in p_report and p_report.get("base_p_checkpoint"):
        base_p_payload = torch.load(Path(str(p_report["base_p_checkpoint"])), map_location="cpu")
        merged = dict(base_p_payload.get("report", {}))
        merged.update(p_report)
        p_report = merged
    p_model = MarvelPLiteSequenceRecovery(
        embedding_dim=int(p_report["embedding_dim"]),
        action_count=int(p_report["max_actions"]),
        horizon=int(p_report["horizon"]),
        candidate_feature_dim=int(p_report["candidate_feature_dim"]),
        hidden_dim=int(p_report.get("hidden_dim", 192)),
    ).to(device)
    p_model.load_state_dict(p_payload["model_state_dict"], strict=False)
    p_model.eval()
    p_samples = p_build_samples(rows, horizon=int(p_report["horizon"]), max_actions=int(p_report["max_actions"]), torch=torch)

    q_payload = torch.load(_resolve(args.q_checkpoint), map_location="cpu")
    q_report = q_payload["report"]
    q_model = MarvelQLiteRoleAdapter(
        node_dim=int(q_report["embedding_dim"]),
        frontier_dim=int(q_report["candidate_feature_dim"]),
        agent_state_dim=int(q_report["agent_state_dim"]),
        action_count=int(q_report["max_actions"]),
        embedding_dim=int(q_report["embedding_dim"]),
        num_roles=int(q_report["num_roles"]),
    ).to(device)
    q_model.load_state_dict(q_payload["model_state_dict"])
    q_model.eval()
    q_samples = q_build_samples(rows, max_actions=int(q_report["max_actions"]), torch=torch)

    routes = {
        "O": _audit_o(o_model, rows, device),
        "P": _audit_p(p_model, p_samples, device, p_batch),
        "Q": _audit_q(q_model, q_samples, device, q_batch),
    }
    routes["O"]["route_ready_for_nonneutral_rollout"] = bool(
        routes["O"]["descriptor_action_change_rate"] >= float(args.min_action_change_rate)
        and routes["O"]["mask_violation_rate"] == 0.0
    )
    routes["P"]["route_ready_for_nonneutral_rollout"] = bool(
        routes["P"]["descriptor_action_change_rate"] >= float(args.min_action_change_rate)
        and routes["P"]["mask_violation_rate"] == 0.0
    )
    routes["Q"]["route_ready_for_nonneutral_rollout"] = bool(
        (
            routes["Q"]["descriptor_action_change_rate"] >= float(args.min_action_change_rate)
            or routes["Q"]["desc_role_effect_l1"] >= float(args.min_role_effect)
        )
        and routes["Q"]["mask_violation_rate"] == 0.0
    )
    ok_for_weak_gate = all(bool(row.get("route_ready_for_nonneutral_rollout", False)) for row in routes.values())
    report = {
        "schema": "md_qd_swarm_marvel_opq_lite_nonneutral_effect_audit_v1",
        "purpose": "offline_nonneutral_descriptor_effect_audit_only",
        "training_started": False,
        "official_rollouts_started": False,
        "weak_gate_started": False,
        "paper_table_eligible": False,
        "tensor_cache": str(_resolve(args.tensor_cache)),
        "routes": routes,
        "ok_for_weak_gate": bool(ok_for_weak_gate),
        "next_action": (
            "eligible_for_minimum_nonneutral_no_degrade_rollout"
            if ok_for_weak_gate
            else "write route-specific lite nonneutral failure audit or add one minimal descriptor-effect mechanism before rollout"
        ),
        "claim_boundary": "Offline descriptor-effect audit only; no official rollout, no weak gate, no route winner, no paper evidence.",
    }
    (output_dir / "marvel_opq_lite_nonneutral_effect_audit.json").write_text(
        json.dumps(_jsonable(report), indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_dir / "marvel_opq_lite_nonneutral_effect_audit.md", _jsonable(report))
    print(json.dumps({"output_dir": str(output_dir), "ok_for_weak_gate": ok_for_weak_gate, "routes": routes}, indent=2, ensure_ascii=False))
    return 0 if ok_for_weak_gate else 1


if __name__ == "__main__":
    raise SystemExit(main())
