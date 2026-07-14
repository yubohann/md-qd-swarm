"""Descriptor-internal actor scaffold for QDax/Brax interface audits.

This module is intentionally lightweight.  It proves the paper-facing contract
that desc_prime/archive-cell information enters the actor before the continuous
action is produced.  Training, MAP-Elites emitters, and paper-scale QD tables
belong in later gates.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class QDaxDescriptorActorConfig:
    obs_dim: int
    action_dim: int
    desc_dim: int = 2
    archive_cell_dim: int = 4
    hidden_dim: int = 32
    desc_token_dim: int = 16
    behavior_mode_count: int = 4
    action_limit: float = 1.0
    seed: int = 20260627

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(int(seed))


def _as_batch(array: np.ndarray, width: int, *, name: str) -> np.ndarray:
    value = np.asarray(array, dtype=np.float64)
    if value.ndim == 1:
        value = value[None, :]
    if value.ndim != 2 or value.shape[1] != width:
        raise ValueError(f"{name} must have shape [batch,{width}], got {value.shape}.")
    return value


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.maximum(np.sum(exp, axis=-1, keepdims=True), 1.0e-12)


class QDaxDescEncoder:
    """Encodes desc_prime/archive context into actor FiLM and behavior tokens."""

    def __init__(self, config: QDaxDescriptorActorConfig):
        self.config = config
        random = _rng(config.seed + 17)
        input_dim = config.desc_dim + config.archive_cell_dim + 1 + config.desc_dim + 1
        self.w_token = random.normal(0.0, 0.35, size=(input_dim, config.desc_token_dim))
        self.b_token = random.normal(0.0, 0.03, size=(config.desc_token_dim,))
        self.w_scale = random.normal(0.0, 0.18, size=(config.desc_token_dim, config.hidden_dim))
        self.w_bias = random.normal(0.0, 0.18, size=(config.desc_token_dim, config.hidden_dim))
        self.w_modes = random.normal(0.0, 0.25, size=(config.desc_token_dim, config.behavior_mode_count))
        self.mode_table = random.normal(0.0, 0.25, size=(config.behavior_mode_count, config.desc_token_dim))

    def encode(
        self,
        desc_prime: np.ndarray,
        archive_cell_embedding: np.ndarray | None = None,
        z_budget: np.ndarray | float | None = None,
        previous_realized_descriptor: np.ndarray | None = None,
        remaining_episode_fraction: np.ndarray | float | None = None,
    ) -> dict[str, np.ndarray]:
        desc = _as_batch(desc_prime, self.config.desc_dim, name="desc_prime")
        batch = desc.shape[0]
        if archive_cell_embedding is None:
            archive = np.zeros((batch, self.config.archive_cell_dim), dtype=np.float64)
        else:
            archive = _as_batch(archive_cell_embedding, self.config.archive_cell_dim, name="archive_cell_embedding")
        if z_budget is None:
            z = np.zeros((batch, 1), dtype=np.float64)
        else:
            z_value = np.asarray(z_budget, dtype=np.float64)
            z = np.full((batch, 1), float(z_value), dtype=np.float64) if z_value.ndim == 0 else _as_batch(z_value, 1, name="z_budget")
        if previous_realized_descriptor is None:
            prev = np.zeros((batch, self.config.desc_dim), dtype=np.float64)
        else:
            prev = _as_batch(previous_realized_descriptor, self.config.desc_dim, name="previous_realized_descriptor")
        if remaining_episode_fraction is None:
            rem = np.ones((batch, 1), dtype=np.float64)
        else:
            rem_value = np.asarray(remaining_episode_fraction, dtype=np.float64)
            rem = np.full((batch, 1), float(rem_value), dtype=np.float64) if rem_value.ndim == 0 else _as_batch(rem_value, 1, name="remaining_episode_fraction")

        context = np.concatenate([desc, archive, z, prev, rem], axis=-1)
        token = np.tanh(context @ self.w_token + self.b_token)
        film_scale = 1.0 + 0.25 * np.tanh(token @ self.w_scale)
        film_bias = 0.25 * np.tanh(token @ self.w_bias)
        mode_weights = _softmax(token @ self.w_modes)
        mode_token = mode_weights @ self.mode_table
        return {
            "desc_token": token,
            "actor_film_scale": film_scale,
            "actor_film_bias": film_bias,
            "behavior_mode_weights": mode_weights,
            "behavior_mode_token": mode_token,
            "context": context,
        }


class QDaxDescriptorInternalActor:
    """Small continuous-control actor with descriptor token inside action path."""

    def __init__(self, config: QDaxDescriptorActorConfig):
        self.config = config
        self.desc_encoder = QDaxDescEncoder(config)
        random = _rng(config.seed)
        self.w_obs = random.normal(0.0, 0.20, size=(config.obs_dim, config.hidden_dim))
        self.b_obs = random.normal(0.0, 0.03, size=(config.hidden_dim,))
        joined_dim = config.hidden_dim + config.desc_token_dim + config.desc_token_dim
        self.w_hidden = random.normal(0.0, 0.18, size=(joined_dim, config.hidden_dim))
        self.b_hidden = random.normal(0.0, 0.03, size=(config.hidden_dim,))
        self.w_action = random.normal(0.0, 0.16, size=(config.hidden_dim, config.action_dim))
        self.b_action = random.normal(0.0, 0.02, size=(config.action_dim,))
        self.w_desc_action = random.normal(0.0, 0.22, size=(config.desc_token_dim, config.action_dim))

    def act(
        self,
        obs: np.ndarray,
        desc_prime: np.ndarray,
        archive_cell_embedding: np.ndarray | None = None,
        z_budget: np.ndarray | float | None = None,
        previous_realized_descriptor: np.ndarray | None = None,
        remaining_episode_fraction: np.ndarray | float | None = None,
    ) -> dict[str, np.ndarray]:
        obs_batch = _as_batch(obs, self.config.obs_dim, name="obs")
        encoded = self.desc_encoder.encode(
            desc_prime=desc_prime,
            archive_cell_embedding=archive_cell_embedding,
            z_budget=z_budget,
            previous_realized_descriptor=previous_realized_descriptor,
            remaining_episode_fraction=remaining_episode_fraction,
        )
        desc = _as_batch(desc_prime, self.config.desc_dim, name="desc_prime")
        hidden = np.tanh(obs_batch @ self.w_obs + self.b_obs)
        hidden = hidden * encoded["actor_film_scale"] + encoded["actor_film_bias"]
        joined = np.concatenate([hidden, encoded["desc_token"], encoded["behavior_mode_token"]], axis=-1)
        core = np.tanh(joined @ self.w_hidden + self.b_hidden)
        raw_action = core @ self.w_action + self.b_action

        obs_desc = obs_batch[:, : self.config.desc_dim]
        desc_alignment = np.sum(obs_desc * desc, axis=-1, keepdims=True) / max(1, self.config.desc_dim)
        alignment_gate = 1.0 / (1.0 + np.exp(-4.0 * desc_alignment))
        desc_action = encoded["desc_token"] @ self.w_desc_action
        action = np.tanh(raw_action + 0.35 * alignment_gate * desc_action)
        action = np.clip(action, -self.config.action_limit, self.config.action_limit)
        return {
            "action": action,
            "raw_action": raw_action,
            "alignment_gate": alignment_gate,
            **encoded,
        }

    def proxy_rollout(
        self,
        obs: np.ndarray,
        desc_prime: np.ndarray,
        *,
        steps: int = 4,
    ) -> dict[str, np.ndarray]:
        state = _as_batch(obs, self.config.obs_dim, name="obs").copy()
        actions = []
        for step in range(max(1, int(steps))):
            remaining = 1.0 - float(step) / max(1, int(steps))
            out = self.act(state, desc_prime, remaining_episode_fraction=remaining)
            action = out["action"]
            actions.append(action)
            padded = np.zeros_like(state)
            width = min(self.config.action_dim, self.config.obs_dim)
            padded[:, :width] = action[:, :width]
            state = 0.97 * state + 0.05 * padded
        action_stack = np.stack(actions, axis=1)
        return {
            "final_obs": state,
            "actions": action_stack,
            "finite": np.asarray(np.isfinite(state).all() and np.isfinite(action_stack).all()),
        }


def build_actor(obs_dim: int, action_dim: int, desc_dim: int = 2, seed: int = 20260627) -> QDaxDescriptorInternalActor:
    return QDaxDescriptorInternalActor(
        QDaxDescriptorActorConfig(obs_dim=int(obs_dim), action_dim=int(action_dim), desc_dim=int(desc_dim), seed=int(seed))
    )
