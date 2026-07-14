"""Q-lite prototype-attention role adapter for MARVEL.

Q-lite does not implement option duration, a hand-written role library, SND
loss, or full role-option SAC.  It maps desc_prime plus graph and per-agent
context to attention weights over learnable role prototypes, then applies a
small valid-action-ranking adapter.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


NEG_INF = -1.0e8


@dataclass(frozen=True)
class QLiteRoleOutput:
    logp: torch.Tensor
    logits: torch.Tensor
    role_weights: torch.Tensor
    role_tokens: torch.Tensor
    role_entropy: float
    role_delta_norm: float
    mask_violation_count: int


class DescEncoder(nn.Module):
    def __init__(self, desc_dim: int = 4, embedding_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(desc_dim, embedding_dim), nn.Tanh())
        self.reset_neutral()

    def reset_neutral(self) -> None:
        layer = self.net[0]
        if isinstance(layer, nn.Linear):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, desc_prime: torch.Tensor) -> torch.Tensor:
        return self.net(desc_prime)


class GlobalGraphSummaryPool(nn.Module):
    def __init__(self, node_dim: int, frontier_dim: int, embedding_dim: int = 128) -> None:
        super().__init__()
        self.node_proj = nn.Linear(node_dim, embedding_dim)
        self.frontier_proj = nn.Linear(frontier_dim, embedding_dim)
        self.out = nn.Sequential(nn.ReLU(), nn.Linear(embedding_dim * 2, embedding_dim), nn.Tanh())

    def forward(self, node_features: torch.Tensor, frontier_distribution: torch.Tensor) -> torch.Tensor:
        node_token = self.node_proj(node_features).mean(dim=1)
        if frontier_distribution.dim() == 3:
            frontier_token = self.frontier_proj(frontier_distribution).mean(dim=1)
        else:
            frontier_token = self.frontier_proj(frontier_distribution)
        return self.out(torch.cat((node_token, frontier_token), dim=-1))


class AgentStateEncoder(nn.Module):
    def __init__(self, agent_state_dim: int, embedding_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(agent_state_dim, embedding_dim), nn.ReLU(), nn.Linear(embedding_dim, embedding_dim), nn.Tanh())

    def forward(self, agent_state: torch.Tensor) -> torch.Tensor:
        batch, agents, feat = agent_state.shape
        return self.net(agent_state.reshape(batch * agents, feat)).reshape(batch, agents, -1)


class RolePrototypeAllocator(nn.Module):
    def __init__(self, num_roles: int = 8, embedding_dim: int = 128) -> None:
        super().__init__()
        self.role_prototypes = nn.Parameter(torch.empty(num_roles, embedding_dim))
        nn.init.normal_(self.role_prototypes, mean=0.0, std=0.01)

    def forward(self) -> torch.Tensor:
        return self.role_prototypes


class AgentRoleAttention(nn.Module):
    def __init__(self, embedding_dim: int = 128, hidden_dim: int = 128) -> None:
        super().__init__()
        self.query = nn.Sequential(nn.Linear(embedding_dim * 3, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, embedding_dim))
        self.key = nn.Sequential(nn.Linear(embedding_dim * 2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, embedding_dim))
        self.scale = embedding_dim ** -0.5

    def forward(
        self,
        agent_tokens: torch.Tensor,
        desc_token: torch.Tensor,
        global_token: torch.Tensor,
        role_prototypes: torch.Tensor,
        role_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, agents, emb = agent_tokens.shape
        roles = role_prototypes.shape[0]
        desc = desc_token.unsqueeze(1).expand(batch, agents, emb)
        glob_agent = global_token.unsqueeze(1).expand(batch, agents, emb)
        q = self.query(torch.cat((agent_tokens, desc, glob_agent), dim=-1))
        glob_role = global_token.unsqueeze(1).expand(batch, roles, emb)
        proto = role_prototypes.unsqueeze(0).expand(batch, roles, emb)
        k = self.key(torch.cat((proto, glob_role), dim=-1))
        logits = torch.matmul(q, k.transpose(1, 2)) * self.scale
        if role_mask is not None:
            logits = logits.masked_fill(~role_mask.unsqueeze(1), NEG_INF)
        weights = torch.softmax(logits, dim=-1)
        tokens = torch.matmul(weights, role_prototypes)
        return tokens, weights


class RoleConditionedActionAdapter(nn.Module):
    def __init__(self, embedding_dim: int = 128, action_count: int = 40, alpha_role: float = 1.0) -> None:
        super().__init__()
        self.alpha_role = float(alpha_role)
        self.role_delta = nn.Linear(embedding_dim, embedding_dim)
        self.scorer = nn.Linear(embedding_dim, action_count)
        self.reset_identity()

    def reset_identity(self) -> None:
        nn.init.zeros_(self.role_delta.weight)
        nn.init.zeros_(self.role_delta.bias)
        nn.init.zeros_(self.scorer.weight)
        nn.init.zeros_(self.scorer.bias)

    def forward(
        self,
        base_agent_feature: torch.Tensor,
        role_tokens: torch.Tensor,
        valid_action_mask: torch.Tensor,
        base_logits: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if valid_action_mask.dtype != torch.bool:
            valid_action_mask = valid_action_mask > 0
        delta = self.role_delta(role_tokens)
        feature = base_agent_feature + self.alpha_role * delta
        logits_delta = self.scorer(feature)
        logits = logits_delta if base_logits is None else base_logits + logits_delta
        logits = logits.masked_fill(~valid_action_mask, NEG_INF)
        return logits, feature, delta


class MarvelQLiteRoleAdapter(nn.Module):
    def __init__(
        self,
        node_dim: int,
        frontier_dim: int,
        agent_state_dim: int,
        action_count: int,
        embedding_dim: int = 128,
        num_roles: int = 8,
    ) -> None:
        super().__init__()
        self.desc_encoder = DescEncoder(4, embedding_dim)
        self.global_pool = GlobalGraphSummaryPool(node_dim, frontier_dim, embedding_dim)
        self.agent_encoder = AgentStateEncoder(agent_state_dim, embedding_dim)
        self.role_allocator = RolePrototypeAllocator(num_roles, embedding_dim)
        self.role_attention = AgentRoleAttention(embedding_dim)
        self.action_adapter = RoleConditionedActionAdapter(embedding_dim, action_count)

    def make_probe_copy(self, scale: float = 0.02) -> "MarvelQLiteRoleAdapter":
        """Return a deterministic non-identity copy for interface-capacity audits."""

        probe = copy.deepcopy(self)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(20260626)
        for name, module in probe.named_modules():
            if isinstance(module, nn.Linear):
                with torch.no_grad():
                    values = torch.randn(module.weight.shape, generator=generator, dtype=module.weight.dtype)
                    module.weight.copy_(values.to(module.weight.device) * scale)
                    module.bias.zero_()
        # Keep the action adapter identity; the probe tests role-assignment capacity.
        probe.action_adapter.reset_identity()
        return probe

    def forward(
        self,
        desc_prime: torch.Tensor,
        node_features: torch.Tensor,
        frontier_distribution: torch.Tensor,
        agent_state: torch.Tensor,
        base_agent_feature: torch.Tensor,
        valid_action_mask: torch.Tensor,
        base_logits: torch.Tensor | None = None,
        role_mask: torch.Tensor | None = None,
    ) -> QLiteRoleOutput:
        desc_token = self.desc_encoder(desc_prime)
        global_token = self.global_pool(node_features, frontier_distribution)
        agent_tokens = self.agent_encoder(agent_state)
        role_tokens, role_weights = self.role_attention(
            agent_tokens,
            desc_token,
            global_token,
            self.role_allocator(),
            role_mask,
        )
        logits, _feature, role_delta = self.action_adapter(base_agent_feature, role_tokens, valid_action_mask, base_logits)
        logp = F.log_softmax(logits, dim=-1)
        invalid_argmax = (~valid_action_mask).gather(2, logp.argmax(dim=-1, keepdim=True)).sum().item()
        entropy = -(role_weights * (role_weights.clamp_min(1e-12).log())).sum(dim=-1).mean()
        return QLiteRoleOutput(
            logp=logp,
            logits=logits,
            role_weights=role_weights,
            role_tokens=role_tokens,
            role_entropy=float(entropy.detach().cpu().item()),
            role_delta_norm=float(role_delta.detach().norm().cpu().item()),
            mask_violation_count=int(invalid_argmax),
        )


def smoke_inputs(
    batch_size: int = 2,
    agent_count: int = 3,
    node_count: int = 10,
    action_count: int = 12,
    node_dim: int = 7,
    frontier_dim: int = 8,
    agent_state_dim: int = 6,
    embedding_dim: int = 128,
) -> dict[str, torch.Tensor]:
    torch.manual_seed(20260626)
    valid = torch.ones(batch_size, agent_count, action_count, dtype=torch.bool)
    valid[:, :, -2:] = False
    return {
        "desc_prime": torch.zeros(batch_size, 4),
        "node_features": torch.randn(batch_size, node_count, node_dim),
        "frontier_distribution": torch.randn(batch_size, node_count, frontier_dim),
        "agent_state": torch.randn(batch_size, agent_count, agent_state_dim),
        "base_agent_feature": torch.randn(batch_size, agent_count, embedding_dim),
        "valid_action_mask": valid,
        "base_logits": torch.randn(batch_size, agent_count, action_count).masked_fill(~valid, NEG_INF),
    }
