"""QDax/Brax descriptor-landing repair utilities.

The Q2 failure showed that the first actor was only an interface scaffold: the
descriptor reached the action path, but no mechanism selected or trained actor
parameters for descriptor landing.  This module adds the smallest repair used
by the Q2R falsification gate: descriptor targets are part of the policy input,
and a tiny emitter/search step selects policy parameters by a descriptor-landing
objective before raw reevaluation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable

import brax.envs
import flax.linen as nn
import jax
import jax.numpy as jnp

from qdax.core.neuroevolution.buffers.buffer import QDTransition
from qdax.core.neuroevolution.networks.networks import MLP
from qdax.custom_types import EnvState, Params, RNGKey


@dataclass(frozen=True)
class DescriptorLandingRepairConfig:
    env_name: str = "walker2d_uni"
    desc_dim: int = 2
    policy_hidden_layer_sizes: tuple[int, ...] = (8,)
    candidate_count_per_target: int = 16
    training_episode_length: int = 50
    evaluation_episode_length: int = 50
    landing_loss_weight: float = 1.0
    quality_tie_break_weight: float = 0.01

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["policy_hidden_layer_sizes"] = list(self.policy_hidden_layer_sizes)
        return payload


def build_descriptor_conditioned_policy(
    *,
    action_size: int,
    hidden_layer_sizes: tuple[int, ...] = (8,),
) -> nn.Module:
    """Build a small MLP whose observation is `[brax_obs, desc_prime]`."""

    return MLP(
        layer_sizes=tuple(hidden_layer_sizes) + (int(action_size),),
        kernel_init=jax.nn.initializers.lecun_uniform(),
        final_activation=jnp.tanh,
    )


def make_descriptor_conditioned_play_step_fn(
    *,
    env: brax.envs.Env,
    policy_network: nn.Module,
) -> Callable[[EnvState, Params, RNGKey], tuple[EnvState, Params, RNGKey, QDTransition]]:
    """Create a QDax play-step where desc_prime is inside the actor input."""

    def play_step_fn(
        env_state: EnvState,
        policy_params: Params,
        key: RNGKey,
    ) -> tuple[EnvState, Params, RNGKey, QDTransition]:
        desc_prime = policy_params["desc_prime"]
        actor_obs = jnp.concatenate([env_state.obs, desc_prime], axis=-1)
        actions = policy_network.apply(policy_params["net"], actor_obs)
        state_desc = env_state.info["state_descriptor"]
        next_env_state = env.step(env_state, actions)
        transition = QDTransition(
            obs=env_state.obs,
            next_obs=next_env_state.obs,
            rewards=next_env_state.reward,
            dones=next_env_state.done,
            actions=actions,
            truncations=next_env_state.info["truncation"],
            state_desc=state_desc,
            next_state_desc=next_env_state.info["state_descriptor"],
        )
        return next_env_state, policy_params, key, transition

    return play_step_fn


def descriptor_landing_objective(
    *,
    fitnesses: jax.Array,
    descriptors: jax.Array,
    target_descriptors: jax.Array,
    landing_loss_weight: float = 1.0,
    quality_tie_break_weight: float = 0.01,
) -> jax.Array:
    """Minimize landing error, using positive fitness only as a tie-break."""

    landing_error = jnp.linalg.norm(descriptors - target_descriptors, axis=-1)
    positive_fitness = jnp.maximum(fitnesses, 0.0)
    return landing_loss_weight * landing_error - quality_tie_break_weight * positive_fitness
