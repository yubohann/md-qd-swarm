"""A13 descriptor-conditioned MARVEL fine-tune interface gate.

This runner checks only the A13-0 contract:

* official PolicyNet checkpoint loads;
* desc_prime is a live tensor input to the actor wrapper;
* desc_prime/cost fields are live tensor inputs to the critic wrapper;
* the replay schema can record the descriptor-conditioned actor path.

It does not run SAC updates, does not run b80/b120/b160, and does not claim
official MARVEL benchmark success.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from method.marvel_a13_descriptor_finetune import (
    A13_DESCRIPTOR_MODULE_SCHEMA,
    DescriptorConditionedPolicyNet,
    DescriptorConditionedQNet,
    a13_replay_schema_probe,
    set_base_trainable,
)
from method.marvel_a13_finetune_contract import a13_manifest
from method.marvel_descriptor_replay import build_transition_record, validate_transition_record


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_marvel_a13_interface_gate_v1"


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--marvel-root", default=str(ROOT / "external" / "public_benchmarks" / "MARVEL"))
    parser.add_argument(
        "--checkpoint",
        default=str(ROOT / "external" / "public_benchmarks" / "MARVEL" / "load_model" / "MARVEL" / "checkpoint.pth"),
    )
    parser.add_argument("--output-dir", default=str(ROOT / "paper_notes" / "abc_exec_20260626_a13_interface_gate"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--node-count", type=int, default=64)
    parser.add_argument("--residual-scale", type=float, default=1.0e-3)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--sensitivity-eps", type=float, default=1.0e-9)
    parser.add_argument("--max-initial-actor-delta", type=float, default=1.0e-2)
    parser.add_argument("--max-initial-critic-delta", type=float, default=1.0e-2)
    parser.add_argument(
        "--load-official-q",
        action="store_true",
        help="Load q_net1_model from the official checkpoint. Off by default to match the A13 conservative config.",
    )
    return parser


@contextlib.contextmanager
def official_marvel_context(marvel_root: Path):
    old_cwd = Path.cwd()
    old_path = list(sys.path)
    os.chdir(marvel_root)
    sys.path.insert(0, str(marvel_root))
    try:
        yield
    finally:
        os.chdir(old_cwd)
        sys.path[:] = old_path


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            return str(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), indent=2, sort_keys=True), encoding="utf-8")


def _sha1_file(path: Path) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_device(torch: Any, requested: str) -> Any:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    return torch.device(requested)


def _dummy_policy_observation(torch: Any, tp: Any, *, batch_size: int, node_count: int, device: Any) -> tuple[Any, ...]:
    dtype = torch.float32
    node_count = max(int(node_count), int(tp.K_SIZE) + 2)
    node_inputs = torch.randn(batch_size, node_count, int(tp.NODE_INPUT_DIM), device=device, dtype=dtype) * 0.05
    node_inputs[:, 0, :] = 0.0
    node_padding_mask = torch.zeros(batch_size, node_count, device=device, dtype=torch.bool)
    edge_mask = torch.zeros(batch_size, node_count, node_count, device=device, dtype=torch.bool)
    current_index = torch.zeros(batch_size, 1, 1, device=device, dtype=torch.long)
    edge_values = (torch.arange(int(tp.K_SIZE), device=device, dtype=torch.long) + 1).clamp(max=node_count - 1)
    current_edge = edge_values.reshape(1, int(tp.K_SIZE), 1).expand(batch_size, int(tp.K_SIZE), 1).contiguous()
    edge_padding_mask = torch.zeros(batch_size, 1, int(tp.K_SIZE), device=device, dtype=torch.bool)
    frontier_distribution = torch.rand(batch_size, node_count, int(tp.NUM_ANGLES_BIN), device=device, dtype=dtype)
    headings_visited = torch.zeros(batch_size, node_count, int(tp.NUM_ANGLES_BIN), device=device, dtype=dtype)
    neighbor_best_headings = torch.zeros(
        batch_size,
        int(tp.K_SIZE),
        int(tp.NUM_HEADING_CANDIDATES),
        int(tp.NUM_ANGLES_BIN),
        device=device,
        dtype=dtype,
    )
    for edge_idx in range(int(tp.K_SIZE)):
        for heading_rank in range(int(tp.NUM_HEADING_CANDIDATES)):
            bin_index = (edge_idx * 3 + heading_rank * 5) % int(tp.NUM_ANGLES_BIN)
            neighbor_best_headings[:, edge_idx, heading_rank, bin_index] = 1.0
    return (
        node_inputs,
        node_padding_mask,
        edge_mask,
        current_index,
        current_edge,
        edge_padding_mask,
        frontier_distribution,
        headings_visited,
        neighbor_best_headings,
    )


def _dummy_q_state(torch: Any, policy_obs: tuple[Any, ...], train_algo: int) -> tuple[Any, ...]:
    (
        node_inputs,
        node_padding_mask,
        edge_mask,
        current_index,
        current_edge,
        edge_padding_mask,
        frontier_distribution,
        headings_visited,
        neighbor_best_headings,
    ) = policy_obs
    if int(train_algo) in (2, 3):
        utility_channel = torch.zeros(*node_inputs.shape[:-1], 1, device=node_inputs.device, dtype=node_inputs.dtype)
        q_node_inputs = torch.cat([node_inputs, utility_channel], dim=-1)
    else:
        q_node_inputs = node_inputs
    if int(train_algo) in (1, 3):
        batch_size = int(node_inputs.shape[0])
        agent_count = 4
        all_agent_indices = torch.arange(agent_count, device=node_inputs.device, dtype=torch.long).reshape(1, agent_count, 1)
        all_agent_indices = all_agent_indices.expand(batch_size, agent_count, 1).contiguous()
        all_agent_next_indices = (all_agent_indices + 1).clamp(max=int(node_inputs.shape[1]) - 1)
        return (
            q_node_inputs,
            node_padding_mask,
            edge_mask,
            current_index,
            current_edge,
            edge_padding_mask,
            frontier_distribution,
            headings_visited,
            neighbor_best_headings,
            all_agent_indices,
            all_agent_next_indices,
        )
    return (
        q_node_inputs,
        node_padding_mask,
        edge_mask,
        current_index,
        current_edge,
        edge_padding_mask,
        frontier_distribution,
        headings_visited,
        neighbor_best_headings,
    )


def _load_incompatible_keys(load_result: Any) -> dict[str, list[str]]:
    return {
        "missing_keys": [str(item) for item in getattr(load_result, "missing_keys", [])],
        "unexpected_keys": [str(item) for item in getattr(load_result, "unexpected_keys", [])],
    }


def _grad_norm(tensor: Any) -> float:
    grad = getattr(tensor, "grad", None)
    if grad is None:
        return 0.0
    return float(grad.detach().norm().item())


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    checks = payload.get("checks", {})
    sens = payload.get("sensitivity", {})
    lines = [
        "# MARVEL A13 Interface Gate",
        "",
        f"OK: `{payload.get('ok')}`",
        f"Decision: `{payload.get('decision')}`",
        f"Device: `{payload.get('device')}`",
        f"Official scale-up allowed: `{payload.get('official_scaleup_allowed')}`",
        "",
        "## Checks",
        "",
        "| Check | Pass |",
        "|---|---:|",
    ]
    for key, value in checks.items():
        lines.append(f"| `{key}` | `{value}` |")
    lines.extend(
        [
            "",
            "## Sensitivity",
            "",
            "```text",
            f"actor_output_max_abs_delta = {sens.get('actor_output_max_abs_delta')}",
            f"actor_desc_grad_norm = {sens.get('actor_desc_grad_norm')}",
            f"critic_output_max_abs_delta = {sens.get('critic_output_max_abs_delta')}",
            f"critic_desc_grad_norm = {sens.get('critic_desc_grad_norm')}",
            f"actor_initial_delta_vs_official = {sens.get('actor_initial_delta_vs_official')}",
            f"critic_initial_delta_vs_official = {sens.get('critic_initial_delta_vs_official')}",
            "```",
            "",
            "## Boundary",
            "",
            "This is A13-0 only: descriptor-conditioned wrapper and schema proof. It does not authorize SAC scale-up, b80/b120/b160, or official benchmark claims.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    marvel_root = Path(args.marvel_root).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    with official_marvel_context(marvel_root):
        import torch
        import parameter as train_params
        import test_parameter as tp
        from utils.model import PolicyNet, QNet

        device = _resolve_device(torch, args.device)
        checkpoint = torch.load(checkpoint_path, map_location=device)

        official_policy = PolicyNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN).to(device)
        policy_load = official_policy.load_state_dict(checkpoint["policy_model"])
        actor = DescriptorConditionedPolicyNet(
            official_policy,
            hidden_dim=int(args.hidden_dim),
            residual_scale=float(args.residual_scale),
        ).to(device)
        set_base_trainable(actor.base_policy, False)

        train_algo = int(getattr(train_params, "TRAIN_ALGO", 3))
        official_q = QNet(tp.NODE_INPUT_DIM, tp.EMBEDDING_DIM, tp.NUM_ANGLES_BIN, train_algo).to(device)
        q_load = None
        q_checkpoint_loaded = False
        if args.load_official_q and "q_net1_model" in checkpoint:
            q_load = official_q.load_state_dict(checkpoint["q_net1_model"], strict=False)
            q_checkpoint_loaded = True
        critic = DescriptorConditionedQNet(
            official_q,
            hidden_dim=int(args.hidden_dim),
            residual_scale=float(args.residual_scale),
        ).to(device)
        set_base_trainable(critic.base_q, False)

        actor.eval()
        critic.eval()

        policy_obs = _dummy_policy_observation(
            torch,
            tp,
            batch_size=int(args.batch_size),
            node_count=int(args.node_count),
            device=device,
        )
        q_state = _dummy_q_state(torch, policy_obs, train_algo)

        desc_lo = torch.tensor([[0.10, 0.20, 0.30, 0.40]] * int(args.batch_size), device=device, dtype=torch.float32)
        desc_hi = torch.tensor([[0.85, 0.70, 0.25, 0.95]] * int(args.batch_size), device=device, dtype=torch.float32)
        realized = torch.tensor([[0.20, 0.30, 0.40, 0.50]] * int(args.batch_size), device=device, dtype=torch.float32)

        with torch.no_grad():
            official_logp = official_policy(*policy_obs)
            actor_lo = actor(*policy_obs, desc_prime=desc_lo, z_budget=0.40)
            actor_hi = actor(*policy_obs, desc_prime=desc_hi, z_budget=0.80)
            base_q = official_q(*q_state)
            critic_lo = critic(
                *q_state,
                desc_prime=desc_lo,
                realized_descriptor=realized,
                landing_error=0.10,
                safety_or_overlap_cost=0.02,
            )
            critic_hi = critic(
                *q_state,
                desc_prime=desc_hi,
                realized_descriptor=realized,
                landing_error=0.40,
                safety_or_overlap_cost=0.12,
            )

        actor_desc_for_grad = desc_lo.clone().detach().requires_grad_(True)
        actor_grad_output = actor(*policy_obs, desc_prime=actor_desc_for_grad, z_budget=0.50)
        actor_grad_loss = actor_grad_output[:, : min(8, actor_grad_output.shape[1])].sum()
        actor.zero_grad(set_to_none=True)
        actor_grad_loss.backward()
        actor_desc_grad_norm = _grad_norm(actor_desc_for_grad)

        critic_desc_for_grad = desc_lo.clone().detach().requires_grad_(True)
        critic_grad_output = critic(
            *q_state,
            desc_prime=critic_desc_for_grad,
            realized_descriptor=realized,
            landing_error=0.20,
            safety_or_overlap_cost=0.05,
        )
        critic_grad_loss = critic_grad_output[:, : min(8, critic_grad_output.shape[1]), :].sum()
        critic.zero_grad(set_to_none=True)
        critic_grad_loss.backward()
        critic_desc_grad_norm = _grad_norm(critic_desc_for_grad)

        actor_delta = (actor_hi - actor_lo).abs()
        critic_delta = (critic_hi - critic_lo).abs()
        actor_initial_delta = float((actor_lo - official_logp).abs().max().item())
        critic_initial_delta = float((critic_lo - base_q).abs().max().item())

        transition = build_transition_record(
            route="A13_0_interface",
            policy_id="a13_descriptor_conditioned_policy_wrapper",
            candidate_id="a13_interface_dummy",
            map_index=0,
            map_file="dummy_interface_map",
            map_metadata={"source": "synthetic_official_shape_tensor"},
            seed=260626,
            call_index=0,
            n_agent=4,
            descriptor_prime=[0.10, 0.20, 0.30, 0.40],
            descriptor_prime_source="a13_interface_probe",
            observation=policy_obs,
            official_logp=official_logp,
            residual_logp=actor_lo,
            executed_logp=actor_lo,
            executed_action_source="a13_descriptor_conditioned_actor",
            reward_components={
                "z_budget": 0.40,
                "landing_error": 0.10,
                "safety_or_overlap_cost": 0.02,
            },
        )
        replay_errors = validate_transition_record(transition)

        sensitivity = {
            "schema": A13_DESCRIPTOR_MODULE_SCHEMA,
            "actor_output_max_abs_delta": float(actor_delta.max().item()),
            "actor_output_mean_abs_delta": float(actor_delta.mean().item()),
            "actor_desc_grad_norm": float(actor_desc_grad_norm),
            "critic_output_max_abs_delta": float(critic_delta.max().item()),
            "critic_output_mean_abs_delta": float(critic_delta.mean().item()),
            "critic_desc_grad_norm": float(critic_desc_grad_norm),
            "actor_initial_delta_vs_official": float(actor_initial_delta),
            "critic_initial_delta_vs_official": float(critic_initial_delta),
        }
        checks = {
            "checkpoint_loaded": bool(not getattr(policy_load, "missing_keys", []) and not getattr(policy_load, "unexpected_keys", [])),
            "desc_prime_in_actor": (
                sensitivity["actor_output_max_abs_delta"] > float(args.sensitivity_eps)
                and sensitivity["actor_desc_grad_norm"] > float(args.sensitivity_eps)
            ),
            "desc_prime_in_critic": (
                sensitivity["critic_output_max_abs_delta"] > float(args.sensitivity_eps)
                and sensitivity["critic_desc_grad_norm"] > float(args.sensitivity_eps)
            ),
            "actor_initial_retention": sensitivity["actor_initial_delta_vs_official"] <= float(args.max_initial_actor_delta),
            "critic_initial_retention": sensitivity["critic_initial_delta_vs_official"] <= float(args.max_initial_critic_delta),
            "replay_schema_valid": not replay_errors,
            "no_scaleup": True,
        }
        ok = bool(all(checks.values()))
        payload = {
            "schema": SCHEMA,
            "ok": ok,
            "decision": "a13_0_interface_passed_no_scaleup" if ok else "a13_0_interface_failed_stop",
            "official_scaleup_allowed": False,
            "b80_b120_b160_allowed": False,
            "device": str(device),
            "torch_cuda_available": bool(torch.cuda.is_available()),
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_sha1": _sha1_file(checkpoint_path),
            "policy_load": _load_incompatible_keys(policy_load),
            "q_checkpoint_loaded": q_checkpoint_loaded,
            "q_load": None if q_load is None else _load_incompatible_keys(q_load),
            "checks": checks,
            "sensitivity": sensitivity,
            "replay_errors": replay_errors,
            "transition_probe": transition,
            "replay_schema_probe": a13_replay_schema_probe(),
            "a13_manifest": a13_manifest(),
            "boundary": (
                "A13-0 proves descriptor-conditioned tensor wiring only. "
                "It does not run MARVEL rollouts, SAC updates, b80/b120/b160, "
                "or official benchmark claims."
            ),
        }

    _write_json(output_dir / "marvel_a13_interface_gate.json", payload)
    _write_markdown(output_dir / "MARVEL_A13_INTERFACE_GATE.md", payload)
    print(json.dumps({"ok": payload["ok"], "decision": payload["decision"], "output_dir": str(output_dir)}, indent=2))
    return 0 if payload["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
