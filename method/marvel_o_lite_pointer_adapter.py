"""O-lite descriptor-conditioned pointer/query adapter for MARVEL.

The adapter is identity-preserving by default: all descriptor deltas are zero
at initialization, so upstream official logits can be reproduced exactly.  A
separate deterministic probe copy is provided for interface audits that need to
verify non-zero descriptor capacity without claiming a trained policy.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


NEG_INF = -1.0e8


@dataclass(frozen=True)
class OLiteAdapterOutput:
    logp: torch.Tensor
    logits: torch.Tensor
    query_delta_norm: float
    candidate_delta_norm: float
    mask_violation_count: int


class DescriptorTokenEncoder(nn.Module):
    def __init__(self, desc_dim: int = 4, embedding_dim: int = 128, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(desc_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim),
            nn.Tanh(),
        )
        self.reset_identity()

    def reset_identity(self) -> None:
        last = self.net[-2]
        if isinstance(last, nn.Linear):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(self, desc_prime: torch.Tensor) -> torch.Tensor:
        return self.net(desc_prime)


class CandidateDescriptorGrounding(nn.Module):
    def __init__(self, candidate_feature_dim: int, embedding_dim: int = 128, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(candidate_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim),
            nn.Tanh(),
        )
        self.reset_identity()

    def reset_identity(self) -> None:
        last = self.net[-2]
        if isinstance(last, nn.Linear):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(self, candidate_descriptor_features: torch.Tensor) -> torch.Tensor:
        batch, actions, feat = candidate_descriptor_features.shape
        flat = candidate_descriptor_features.reshape(batch * actions, feat)
        return self.net(flat).reshape(batch, actions, -1)


class MarvelOLitePointerAdapter(nn.Module):
    """Descriptor-action affinity adapter operating before final action logits."""

    def __init__(
        self,
        embedding_dim: int = 128,
        desc_dim: int = 4,
        candidate_feature_dim: int = 9,
        hidden_dim: int = 128,
        alpha_q: float = 1.0,
        alpha_a: float = 1.0,
    ) -> None:
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.alpha_q = float(alpha_q)
        self.alpha_a = float(alpha_a)
        self.desc_encoder = DescriptorTokenEncoder(desc_dim, embedding_dim, hidden_dim)
        self.grounding_encoder = CandidateDescriptorGrounding(candidate_feature_dim, embedding_dim, hidden_dim)
        self.query_delta = nn.Linear(embedding_dim, embedding_dim)
        self.candidate_delta = nn.Sequential(
            nn.Linear(embedding_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim),
        )
        self.scorer_delta = nn.Linear(embedding_dim, 1)
        self.reset_identity()

    def reset_identity(self) -> None:
        nn.init.zeros_(self.query_delta.weight)
        nn.init.zeros_(self.query_delta.bias)
        # candidate_delta is zero at init, so a tiny nonzero scorer weight still
        # gives exact identity output while keeping the base-logit path trainable.
        nn.init.xavier_uniform_(self.scorer_delta.weight, gain=0.01)
        nn.init.zeros_(self.scorer_delta.bias)
        last = self.candidate_delta[-1]
        if isinstance(last, nn.Linear):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def make_probe_copy(self, scale: float = 0.02) -> "MarvelOLitePointerAdapter":
        probe = copy.deepcopy(self)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(20260626)
        for module in probe.modules():
            if isinstance(module, nn.Linear):
                with torch.no_grad():
                    values = torch.randn(module.weight.shape, generator=generator, dtype=module.weight.dtype)
                    module.weight.copy_(values.to(module.weight.device) * scale)
                    module.bias.zero_()
        return probe

    def forward(
        self,
        base_current_state: torch.Tensor,
        base_candidate_keys: torch.Tensor,
        desc_prime: torch.Tensor,
        candidate_descriptor_features: torch.Tensor,
        valid_action_mask: torch.Tensor,
        base_logits: torch.Tensor | None = None,
    ) -> OLiteAdapterOutput:
        if base_current_state.dim() == 2:
            base_current_state = base_current_state.unsqueeze(1)
        if valid_action_mask.dtype != torch.bool:
            valid_action_mask = valid_action_mask > 0
        desc_token = self.desc_encoder(desc_prime)
        grounded = self.grounding_encoder(candidate_descriptor_features)
        query_delta = self.query_delta(desc_token).unsqueeze(1)
        desc_per_action = desc_token.unsqueeze(1).expand_as(base_candidate_keys)
        candidate_input = torch.cat((desc_per_action, grounded, base_candidate_keys), dim=-1)
        candidate_delta = self.candidate_delta(candidate_input)
        current_state = base_current_state + self.alpha_q * query_delta
        candidate_keys = base_candidate_keys + self.alpha_a * candidate_delta
        if base_logits is None:
            logits = torch.matmul(current_state, candidate_keys.transpose(1, 2)).squeeze(1)
            logits = logits / max(1.0, self.embedding_dim ** 0.5)
        else:
            logits = base_logits + self.scorer_delta(candidate_delta).squeeze(-1)
        logits = logits.masked_fill(~valid_action_mask, NEG_INF)
        logp = F.log_softmax(logits, dim=-1)
        invalid_argmax = (~valid_action_mask).gather(1, logp.argmax(dim=-1, keepdim=True)).sum().item()
        return OLiteAdapterOutput(
            logp=logp,
            logits=logits,
            query_delta_norm=float(query_delta.detach().norm().cpu().item()),
            candidate_delta_norm=float(candidate_delta.detach().norm().cpu().item()),
            mask_violation_count=int(invalid_argmax),
        )


def smoke_inputs(
    batch_size: int = 3,
    action_count: int = 12,
    embedding_dim: int = 128,
    candidate_feature_dim: int = 9,
) -> dict[str, torch.Tensor]:
    torch.manual_seed(20260626)
    valid = torch.ones(batch_size, action_count, dtype=torch.bool)
    valid[:, -2:] = False
    return {
        "base_current_state": torch.randn(batch_size, 1, embedding_dim),
        "base_candidate_keys": torch.randn(batch_size, action_count, embedding_dim),
        "desc_prime": torch.zeros(batch_size, 4),
        "candidate_descriptor_features": torch.randn(batch_size, action_count, candidate_feature_dim),
        "valid_action_mask": valid,
        "base_logits": torch.randn(batch_size, action_count).masked_fill(~valid, NEG_INF),
    }
