"""P-lite masked official sequence recovery head for MARVEL.

P-lite is not diffusion and not a free generator.  It verifies that a small
graph-conditioned sequence head can consume official embeddings, preserve
valid waypoint-heading masks, and recover official action tokens.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


NEG_INF = -1.0e8


@dataclass(frozen=True)
class PLiteSequenceOutput:
    logp: torch.Tensor
    logits: torch.Tensor
    mask_violation_count: int
    action_diff_rate_vs_official: float | None = None


class MarvelPLiteSequenceRecovery(nn.Module):
    def __init__(
        self,
        embedding_dim: int = 128,
        action_count: int = 40,
        horizon: int = 4,
        desc_dim: int = 4,
        candidate_feature_dim: int = 9,
        hidden_dim: int = 128,
        num_layers: int = 1,
    ) -> None:
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.action_count = int(action_count)
        self.horizon = int(horizon)
        self.action_embedding = nn.Embedding(action_count + 1, embedding_dim)
        self.desc_encoder = nn.Sequential(nn.Linear(desc_dim, embedding_dim), nn.Tanh())
        self.candidate_encoder = nn.Sequential(
            nn.Linear(candidate_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim),
        )
        self.candidate_key_proj = nn.Linear(embedding_dim, embedding_dim)
        self.desc_candidate_affinity = nn.Sequential(
            nn.Linear(desc_dim + candidate_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.gru = nn.GRU(
            input_size=embedding_dim * 3,
            hidden_size=embedding_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.output = nn.Linear(embedding_dim, action_count)
        self.reset_neutral_desc()
        self.reset_descriptor_affinity_identity()

    def reset_neutral_desc(self) -> None:
        first = self.desc_encoder[0]
        if isinstance(first, nn.Linear):
            nn.init.zeros_(first.weight)
            nn.init.zeros_(first.bias)

    def reset_descriptor_affinity_identity(self) -> None:
        last = self.desc_candidate_affinity[-1]
        if isinstance(last, nn.Linear):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(
        self,
        graph_context: torch.Tensor,
        previous_actions: torch.Tensor,
        desc_prime: torch.Tensor,
        valid_action_masks: torch.Tensor,
        candidate_descriptor_features: torch.Tensor,
        candidate_action_embeddings: torch.Tensor | None = None,
        official_actions: torch.Tensor | None = None,
    ) -> PLiteSequenceOutput:
        if valid_action_masks.dtype != torch.bool:
            valid_action_masks = valid_action_masks > 0
        batch, horizon, actions = valid_action_masks.shape
        if actions != self.action_count:
            raise ValueError(f"valid_action_masks action dim {actions} != configured {self.action_count}")
        if previous_actions.shape[:2] != (batch, horizon):
            raise ValueError("previous_actions must have shape [batch, horizon]")

        graph_token = graph_context
        if graph_token.dim() == 3:
            graph_token = graph_token.mean(dim=1)
        graph_seq = graph_token.unsqueeze(1).expand(batch, horizon, self.embedding_dim)
        desc_seq = self.desc_encoder(desc_prime).unsqueeze(1).expand_as(graph_seq)
        prev = previous_actions.clamp(min=0, max=self.action_count)
        prev_seq = self.action_embedding(prev)
        candidate_context = self.candidate_encoder(candidate_descriptor_features).mean(dim=2)
        recurrent_input = torch.cat((graph_seq + candidate_context, prev_seq, desc_seq), dim=-1)
        hidden, _ = self.gru(recurrent_input)
        logits = self.output(hidden)
        if candidate_action_embeddings is not None:
            if candidate_action_embeddings.shape[:3] != (batch, horizon, actions):
                raise ValueError("candidate_action_embeddings must have shape [batch, horizon, actions, embedding_dim]")
            projected_keys = self.candidate_key_proj(candidate_action_embeddings)
            key_scores = torch.einsum("bhe,bhae->bha", hidden, projected_keys)
            key_scores = key_scores / max(1.0, self.embedding_dim ** 0.5)
            logits = logits + key_scores
        desc_for_actions = desc_prime.unsqueeze(1).unsqueeze(2).expand(batch, horizon, actions, desc_prime.shape[-1])
        affinity_input = torch.cat((desc_for_actions, candidate_descriptor_features), dim=-1)
        logits = logits + self.desc_candidate_affinity(affinity_input).squeeze(-1)
        logits = logits.masked_fill(~valid_action_masks, NEG_INF)
        logp = F.log_softmax(logits, dim=-1)
        invalid_argmax = (~valid_action_masks).gather(2, logp.argmax(dim=-1, keepdim=True)).sum().item()
        diff_rate = None
        if official_actions is not None:
            pred = logp.argmax(dim=-1)
            diff_rate = float((pred != official_actions).float().mean().detach().cpu().item())
        return PLiteSequenceOutput(
            logp=logp,
            logits=logits,
            mask_violation_count=int(invalid_argmax),
            action_diff_rate_vs_official=diff_rate,
        )


def smoke_inputs(
    batch_size: int = 3,
    horizon: int = 4,
    action_count: int = 12,
    embedding_dim: int = 128,
    candidate_feature_dim: int = 9,
) -> dict[str, torch.Tensor]:
    torch.manual_seed(20260626)
    masks = torch.ones(batch_size, horizon, action_count, dtype=torch.bool)
    masks[:, :, -2:] = False
    official = torch.randint(0, action_count - 2, (batch_size, horizon))
    return {
        "graph_context": torch.randn(batch_size, embedding_dim),
        "previous_actions": torch.zeros(batch_size, horizon, dtype=torch.long),
        "desc_prime": torch.zeros(batch_size, 4),
        "valid_action_masks": masks,
        "candidate_descriptor_features": torch.randn(batch_size, horizon, action_count, candidate_feature_dim),
        "candidate_action_embeddings": torch.randn(batch_size, horizon, action_count, embedding_dim),
        "official_actions": official,
    }
