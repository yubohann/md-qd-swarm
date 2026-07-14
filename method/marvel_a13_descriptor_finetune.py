"""A13 descriptor-conditioned MARVEL actor/critic wrappers.

These modules are intentionally small adapters around the official MARVEL
PolicyNet/QNet.  They keep the official graph/action architecture intact while
adding trainable descriptor-conditioned heads.  A13 starts from the official
checkpoint and then fine-tunes; it is not a from-scratch MARVEL reproduction.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


A13_DESCRIPTOR_MODULE_SCHEMA = "md_qd_swarm_marvel_a13_descriptor_modules_v1"


def _batch_condition(
    value: torch.Tensor | list[float] | tuple[float, ...] | None,
    *,
    batch_size: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
    default: float = 0.0,
) -> torch.Tensor:
    if value is None:
        return torch.full((batch_size, width), float(default), device=device, dtype=dtype)
    if not torch.is_tensor(value):
        value = torch.tensor(value, device=device, dtype=dtype)
    value = value.to(device=device, dtype=dtype)
    if value.ndim == 0:
        value = value.reshape(1, 1).expand(batch_size, width)
    elif value.ndim == 1:
        if value.numel() == width:
            value = value.reshape(1, width).expand(batch_size, width)
        elif value.numel() == batch_size:
            value = value.reshape(batch_size, 1).expand(batch_size, width)
        else:
            value = value.reshape(1, -1)
    if value.ndim > 2:
        value = value.reshape(value.shape[0], -1)
    if value.shape[0] == 1 and batch_size != 1:
        value = value.expand(batch_size, value.shape[1])
    if value.shape[0] != batch_size:
        value = value.reshape(1, -1).expand(batch_size, -1)
    if value.shape[1] < width:
        pad = torch.full((batch_size, width - value.shape[1]), float(default), device=device, dtype=dtype)
        value = torch.cat([value, pad], dim=1)
    return value[:, :width]


def _batch_scalar(
    value: torch.Tensor | float | int | None,
    *,
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    default: float,
) -> torch.Tensor:
    if value is None:
        return torch.full((batch_size, 1), float(default), device=device, dtype=dtype)
    if not torch.is_tensor(value):
        value = torch.tensor(value, device=device, dtype=dtype)
    value = value.to(device=device, dtype=dtype)
    if value.ndim == 0:
        value = value.reshape(1, 1).expand(batch_size, 1)
    elif value.ndim == 1:
        if value.numel() == batch_size:
            value = value.reshape(batch_size, 1)
        else:
            value = value.reshape(1, -1)[:, :1].expand(batch_size, 1)
    else:
        value = value.reshape(value.shape[0], -1)[:, :1]
    if value.shape[0] == 1 and batch_size != 1:
        value = value.expand(batch_size, 1)
    return value


def _action_index_feature(action_count: int, *, batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    denom = max(1, int(action_count) - 1)
    values = torch.arange(int(action_count), device=device, dtype=dtype) / float(denom)
    return values.reshape(1, action_count, 1).expand(batch_size, action_count, 1)


def _mask_preserving_log_softmax(base_logp: torch.Tensor, residual_logits: torch.Tensor) -> torch.Tensor:
    valid = base_logp > -1.0e7
    logits = base_logp + residual_logits
    logits = logits.masked_fill(~valid, -1.0e8)
    return F.log_softmax(logits, dim=-1)


@dataclass(frozen=True)
class A13SensitivityReport:
    schema: str
    actor_output_max_abs_delta: float
    actor_output_mean_abs_delta: float
    actor_desc_grad_norm: float
    critic_output_max_abs_delta: float
    critic_output_mean_abs_delta: float
    critic_desc_grad_norm: float
    actor_initial_delta_vs_official: float
    critic_initial_delta_vs_official: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DescriptorConditionedPolicyNet(nn.Module):
    """Descriptor-conditioned adapter around the official MARVEL PolicyNet."""

    def __init__(
        self,
        base_policy: nn.Module,
        *,
        desc_dim: int = 4,
        hidden_dim: int = 128,
        residual_scale: float = 1.0e-3,
        default_z_budget: float = 0.5,
    ) -> None:
        super().__init__()
        self.base_policy = base_policy
        self.desc_dim = int(desc_dim)
        self.residual_scale = float(residual_scale)
        self.default_z_budget = float(default_z_budget)
        self.condition_encoder = nn.Sequential(
            nn.Linear(self.desc_dim + 1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.action_residual = nn.Sequential(
            nn.Linear(hidden_dim + 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        node_inputs: torch.Tensor,
        node_padding_mask: torch.Tensor,
        edge_mask: torch.Tensor,
        current_index: torch.Tensor,
        current_edge: torch.Tensor,
        edge_padding_mask: torch.Tensor,
        frontier_distribution: torch.Tensor,
        headings_visited: torch.Tensor,
        neighbor_best_headings: torch.Tensor,
        *,
        desc_prime: torch.Tensor | list[float] | tuple[float, ...],
        z_budget: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        base_logp = self.base_policy(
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
        batch_size, action_count = base_logp.shape
        desc = _batch_condition(
            desc_prime,
            batch_size=batch_size,
            width=self.desc_dim,
            device=base_logp.device,
            dtype=base_logp.dtype,
            default=0.5,
        )
        z = _batch_scalar(
            z_budget,
            batch_size=batch_size,
            device=base_logp.device,
            dtype=base_logp.dtype,
            default=self.default_z_budget,
        )
        condition = self.condition_encoder(torch.cat([desc, z], dim=-1))
        condition = condition.unsqueeze(1).expand(batch_size, action_count, condition.shape[-1])
        action_features = torch.cat(
            [
                condition,
                base_logp.clamp(min=-30.0, max=0.0).unsqueeze(-1),
                _action_index_feature(action_count, batch_size=batch_size, device=base_logp.device, dtype=base_logp.dtype),
            ],
            dim=-1,
        )
        residual = self.residual_scale * self.action_residual(action_features).squeeze(-1)
        return _mask_preserving_log_softmax(base_logp, residual)


class DescriptorConditionedQNet(nn.Module):
    """Descriptor-conditioned adapter around the official MARVEL QNet."""

    def __init__(
        self,
        base_q: nn.Module,
        *,
        desc_dim: int = 4,
        hidden_dim: int = 128,
        residual_scale: float = 1.0e-3,
    ) -> None:
        super().__init__()
        self.base_q = base_q
        self.desc_dim = int(desc_dim)
        self.residual_scale = float(residual_scale)
        condition_width = self.desc_dim * 2 + 2
        self.condition_encoder = nn.Sequential(
            nn.Linear(condition_width, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.q_residual = nn.Sequential(
            nn.Linear(hidden_dim + 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        node_inputs: torch.Tensor,
        node_padding_mask: torch.Tensor,
        edge_mask: torch.Tensor,
        current_index: torch.Tensor,
        current_edge: torch.Tensor,
        edge_padding_mask: torch.Tensor,
        frontier_distribution: torch.Tensor,
        headings_visited: torch.Tensor,
        neighbor_best_headings: torch.Tensor,
        all_agent_indices: torch.Tensor | None = None,
        all_agent_next_indices: torch.Tensor | None = None,
        *,
        desc_prime: torch.Tensor | list[float] | tuple[float, ...],
        realized_descriptor: torch.Tensor | list[float] | tuple[float, ...] | None = None,
        landing_error: torch.Tensor | float | None = None,
        safety_or_overlap_cost: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        base_q = self.base_q(
            node_inputs,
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
        squeeze_last = False
        if base_q.ndim == 2:
            base_q = base_q.unsqueeze(-1)
            squeeze_last = True
        batch_size, action_count, _ = base_q.shape
        desc = _batch_condition(
            desc_prime,
            batch_size=batch_size,
            width=self.desc_dim,
            device=base_q.device,
            dtype=base_q.dtype,
            default=0.5,
        )
        realized = _batch_condition(
            realized_descriptor,
            batch_size=batch_size,
            width=self.desc_dim,
            device=base_q.device,
            dtype=base_q.dtype,
            default=0.0,
        )
        landing = _batch_scalar(
            landing_error,
            batch_size=batch_size,
            device=base_q.device,
            dtype=base_q.dtype,
            default=0.0,
        )
        safety = _batch_scalar(
            safety_or_overlap_cost,
            batch_size=batch_size,
            device=base_q.device,
            dtype=base_q.dtype,
            default=0.0,
        )
        condition = self.condition_encoder(torch.cat([desc, realized, landing, safety], dim=-1))
        condition = condition.unsqueeze(1).expand(batch_size, action_count, condition.shape[-1])
        q_features = torch.cat(
            [
                condition,
                base_q.clamp(min=-100.0, max=100.0),
                _action_index_feature(action_count, batch_size=batch_size, device=base_q.device, dtype=base_q.dtype),
            ],
            dim=-1,
        )
        residual = self.residual_scale * self.q_residual(q_features)
        q_values = base_q + residual
        return q_values.squeeze(-1) if squeeze_last else q_values


def set_base_trainable(module: nn.Module, trainable: bool) -> None:
    """Freeze/unfreeze the wrapped official base module."""

    for parameter in module.parameters():
        parameter.requires_grad = bool(trainable)


def a13_replay_schema_probe() -> dict[str, Any]:
    """Return the minimum extra transition fields A13 requires."""

    return {
        "schema": "md_qd_swarm_marvel_a13_replay_probe_v1",
        "required_transition_fields": [
            "official_graph_observation",
            "action",
            "reward_components",
            "desc_prime",
            "realized_descriptor_step",
            "realized_descriptor_episode",
            "archive_cell",
            "landing_error",
            "safety_or_overlap_cost",
            "official_metrics",
            "checkpoint_hash",
            "config_hash",
        ],
        "actor_contract": "desc_prime and z_budget are direct tensor inputs to DescriptorConditionedPolicyNet.forward",
        "critic_contract": "desc_prime, realized_descriptor, landing_error, and safety_or_overlap_cost are direct tensor inputs to DescriptorConditionedQNet.forward",
    }
