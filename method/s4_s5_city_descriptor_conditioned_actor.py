"""Descriptor-conditioned actor-critic contract for the E8 city route.

This module is intentionally small.  It is the trainable interface that E8E
audits before any long IsaacLab RL run: the QD descriptor/gene enters the actor
and centralized critic directly, and the critic exposes a successor-descriptor
head for descriptor landing losses.  It is not yet a full MAPPO learner.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import torch
import torch.nn as nn


CITY_DESCRIPTOR_ACTOR_SCHEMA = "md_qd_swarm_s4_s5_city_descriptor_conditioned_actor_v1"


@dataclass(frozen=True)
class CityDescriptorActorConfig:
    obs_dim: int = 64
    desc_dim: int = 8
    central_obs_dim: int = 96
    hidden_dim: int = 128
    num_frontier_slots: int = 12
    num_roles: int = 4
    command_limit_mps: float = 1.5
    descriptor_axes: tuple[str, ...] = (
        "agent_spread_ratio",
        "altitude_layer_entropy",
        "frontier_allocation_entropy",
        "revisit_overlap_ratio",
        "risk_clearance_style",
        "communication_density",
        "scout_confirm_role_ratio",
        "frontier_cluster_visit_order_pattern",
    )


def _mlp(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, output_dim),
    )


class DescriptorFiLM(nn.Module):
    """Feature-wise affine conditioning from the descriptor token."""

    def __init__(self, desc_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(desc_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim * 2),
        )

    def forward(self, features: torch.Tensor, desc_token: torch.Tensor) -> torch.Tensor:
        gamma_beta = self.net(desc_token)
        gamma, beta = torch.chunk(gamma_beta, 2, dim=-1)
        return features * (1.0 + torch.tanh(gamma)) + beta


class CityDescriptorConditionedActorCritic(nn.Module):
    """Actor/critic whose behavior is mechanically conditioned on desc_prime."""

    def __init__(self, config: CityDescriptorActorConfig | None = None) -> None:
        super().__init__()
        self.config = config or CityDescriptorActorConfig()
        cfg = self.config
        if cfg.desc_dim != len(cfg.descriptor_axes):
            raise ValueError("desc_dim must match descriptor_axes length")
        self.obs_encoder = _mlp(cfg.obs_dim, cfg.hidden_dim, cfg.hidden_dim)
        self.actor_film = DescriptorFiLM(cfg.desc_dim, cfg.hidden_dim)
        self.frontier_head = nn.Linear(cfg.hidden_dim, cfg.num_frontier_slots)
        self.role_head = nn.Linear(cfg.hidden_dim, cfg.num_roles)
        self.command_head = nn.Linear(cfg.hidden_dim, 3)
        self.stop_backoff_head = nn.Linear(cfg.hidden_dim, 1)

        self.critic_encoder = _mlp(cfg.central_obs_dim + cfg.desc_dim, cfg.hidden_dim, cfg.hidden_dim)
        self.value_quality_head = nn.Linear(cfg.hidden_dim, 1)
        self.value_safety_cost_head = nn.Linear(cfg.hidden_dim, 1)
        self.successor_descriptor_head = nn.Linear(cfg.hidden_dim, cfg.desc_dim)

    def forward_actor(self, obs: torch.Tensor, desc_token: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.obs_encoder(obs)
        conditioned = self.actor_film(features, desc_token)
        command = torch.tanh(self.command_head(conditioned)) * float(self.config.command_limit_mps)
        return {
            "frontier_logits": self.frontier_head(conditioned),
            "role_logits": self.role_head(conditioned),
            "local_3d_command_mps": command,
            "stop_backoff_logit": self.stop_backoff_head(conditioned),
        }

    def forward_critic(self, central_obs: torch.Tensor, desc_token: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.critic_encoder(torch.cat([central_obs, desc_token], dim=-1))
        return {
            "V_quality": self.value_quality_head(features).squeeze(-1),
            "V_safety_cost": self.value_safety_cost_head(features).squeeze(-1),
            "Psi_successor_descriptor": self.successor_descriptor_head(features),
        }

    def forward(
        self,
        obs: torch.Tensor,
        central_obs: torch.Tensor,
        desc_token: torch.Tensor,
    ) -> dict[str, dict[str, torch.Tensor]]:
        return {
            "actor": self.forward_actor(obs, desc_token),
            "critic": self.forward_critic(central_obs, desc_token),
        }

    def contract(self) -> dict[str, Any]:
        return {
            "schema": CITY_DESCRIPTOR_ACTOR_SCHEMA,
            "config": asdict(self.config),
            "desc_prime_in_actor_observation": True,
            "actor_conditioning": "FiLM(desc_token) applied before frontier/role/3d-command heads",
            "desc_prime_in_critic_or_successor_descriptor_head": True,
            "critic_conditioning": "central_obs concatenated with desc_token",
            "successor_descriptor_head": True,
            "actor_outputs": [
                "frontier_id_logits",
                "role_logits",
                "bounded_local_3d_command_residual",
                "stop_backoff_probability",
            ],
            "forbidden_policy_inputs": [
                "hidden target coordinates",
                "reference route",
                "full USD-derived occupancy map",
                "raw simulator root state as privileged global truth",
            ],
            "goal_residual_only": False,
            "frontier_target_only": False,
            "policy_input_target_coordinates": False,
            "claim_boundary": (
                "This module proves descriptor-conditioned actor/critic plumbing. "
                "It is not by itself a trained MAPPO/QDAC policy."
            ),
        }


def make_default_city_descriptor_actor() -> CityDescriptorConditionedActorCritic:
    return CityDescriptorConditionedActorCritic(CityDescriptorActorConfig())

