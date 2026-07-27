"""Receipt-grounded successor-feature constrained discrete SAC.

This module implements the R5 candidate-level learning core.  It never emits
motor commands and never receives target coordinates, target IDs, N2 routes,
or evaluator witness maps.  Every replay transition must carry hashes for the
applied ActionToken, native receipt, and realised-descriptor evidence.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _is_sha256(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def _finite_tuple(values: Sequence[float], name: str, expected: int) -> tuple[float, ...]:
    resolved = tuple(float(value) for value in values)
    if len(resolved) != expected or any(not math.isfinite(value) for value in resolved):
        raise ValueError(f"{name} must contain {expected} finite values")
    return resolved


def _require_finite_tensor(value: Tensor, name: str) -> None:
    if not bool(torch.isfinite(value).all().item()):
        raise FloatingPointError(f"RB-SF-SAC {name} became non-finite")


@dataclass(frozen=True, slots=True)
class RBSFSACConfig:
    context_dim: int
    candidate_dim: int
    behavior_dim: int
    cost_dim: int
    hidden_dim: int = 64
    gamma: float = 0.99
    duration_unit_s: float = 1.0
    tau: float = 0.01
    learning_rate: float = 3e-4
    alpha_learning_rate: float = 3e-4
    dual_learning_rate: float = 1e-3
    initial_alpha: float = 0.2
    target_entropy_fraction: float = 0.90
    gradient_clip_norm: float = 10.0
    uncertainty_weight: float = 0.05
    policy_projection_weight: float = 0.25
    receipt_reward_projection_scale: float = 0.05
    behavior_preferences: tuple[float, ...] = ()
    cost_budgets: tuple[float, ...] = ()
    device: str = "cpu"

    def __post_init__(self) -> None:
        for name in ("context_dim", "candidate_dim", "behavior_dim", "cost_dim", "hidden_dim"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in (
            "gamma",
            "duration_unit_s",
            "tau",
            "learning_rate",
            "alpha_learning_rate",
            "dual_learning_rate",
            "initial_alpha",
            "target_entropy_fraction",
            "gradient_clip_norm",
            "uncertainty_weight",
            "policy_projection_weight",
            "receipt_reward_projection_scale",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and non-negative")
        if not 0.0 < self.gamma <= 1.0 or not 0.0 < self.tau <= 1.0:
            raise ValueError("gamma and tau must be in (0, 1]")
        if self.duration_unit_s <= 0.0:
            raise ValueError("duration_unit_s must be positive")
        if self.initial_alpha <= 0.0:
            raise ValueError("initial_alpha must be positive")
        if self.receipt_reward_projection_scale <= 0.0:
            raise ValueError("receipt_reward_projection_scale must be positive")
        if not 0.0 < self.target_entropy_fraction <= 1.0:
            raise ValueError("target_entropy_fraction must be in (0, 1]")
        preferences = self.behavior_preferences or (0.0,) * self.behavior_dim
        budgets = self.cost_budgets or (0.0,) * self.cost_dim
        object.__setattr__(
            self,
            "behavior_preferences",
            _finite_tuple(preferences, "behavior_preferences", self.behavior_dim),
        )
        object.__setattr__(
            self,
            "cost_budgets",
            _finite_tuple(budgets, "cost_budgets", self.cost_dim),
        )


@dataclass(frozen=True, slots=True)
class RBSFTransition:
    context: tuple[float, ...]
    candidates: tuple[tuple[float, ...], ...]
    action_mask: tuple[bool, ...]
    action_index: int
    reward: float
    realized_behavior: tuple[float, ...]
    costs: tuple[float, ...]
    duration_s: float
    next_context: tuple[float, ...]
    next_candidates: tuple[tuple[float, ...], ...]
    next_action_mask: tuple[bool, ...]
    terminal: bool
    action_token_sha256: str
    receipt_sha256: str
    realized_descriptor_sha256: str

    def validate(self, config: RBSFSACConfig) -> None:
        _finite_tuple(self.context, "context", config.context_dim)
        _finite_tuple(self.next_context, "next_context", config.context_dim)
        if not self.candidates or len(self.candidates) != len(self.action_mask):
            raise ValueError("candidate rows and action mask must be non-empty and aligned")
        if not self.next_candidates or len(self.next_candidates) != len(self.next_action_mask):
            raise ValueError("next candidate rows and mask must be non-empty and aligned")
        for row in (*self.candidates, *self.next_candidates):
            _finite_tuple(row, "candidate", config.candidate_dim)
        if not any(self.action_mask) or not any(self.next_action_mask):
            raise ValueError("each transition requires at least one legal action")
        if (
            not isinstance(self.action_index, int)
            or isinstance(self.action_index, bool)
            or not 0 <= self.action_index < len(self.candidates)
            or not self.action_mask[self.action_index]
        ):
            raise ValueError("action_index must identify a legal candidate")
        _finite_tuple(self.realized_behavior, "realized_behavior", config.behavior_dim)
        _finite_tuple(self.costs, "costs", config.cost_dim)
        if not math.isfinite(float(self.reward)):
            raise ValueError("reward must be finite")
        if not math.isfinite(float(self.duration_s)) or self.duration_s <= 0.0:
            raise ValueError("duration_s must be finite and positive")
        if not isinstance(self.terminal, bool):
            raise ValueError("terminal must be boolean")
        for name in (
            "action_token_sha256",
            "receipt_sha256",
            "realized_descriptor_sha256",
        ):
            if not _is_sha256(str(getattr(self, name))):
                raise ValueError(f"{name} must be a lowercase SHA-256 digest")


class _CandidateSetNetwork(nn.Module):
    """Permutation-equivariant scorer conditioned on the current legal portfolio."""

    def __init__(
        self,
        context_dim: int,
        candidate_dim: int,
        hidden_dim: int,
        output_dim: int,
    ) -> None:
        super().__init__()
        self.context_encoder = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.candidate_encoder = nn.Sequential(
            nn.Linear(candidate_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, context: Tensor, candidates: Tensor, mask: Tensor) -> Tensor:
        encoded_candidates = self.candidate_encoder(candidates)
        legal_weights = mask.to(dtype=encoded_candidates.dtype).unsqueeze(-1)
        legal_pool = (encoded_candidates * legal_weights).sum(dim=0) / legal_weights.sum().clamp(
            min=1.0
        )
        count = candidates.shape[0]
        encoded_context = self.context_encoder(context).reshape(1, -1).expand(count, -1)
        repeated_pool = legal_pool.reshape(1, -1).expand(count, -1)
        return self.head(
            torch.cat((encoded_context, encoded_candidates, repeated_pool), dim=-1)
        )


class RBSFSAC:
    """Masked discrete SAC with separate task, behavior-SF, and cost critics."""

    def __init__(self, config: RBSFSACConfig, *, seed: int = 0) -> None:
        self.config = config
        self.device = torch.device(config.device)
        self._random = random.Random(seed)
        network = lambda output: _CandidateSetNetwork(  # noqa: E731
            config.context_dim,
            config.candidate_dim,
            config.hidden_dim,
            output,
        ).to(self.device)
        cuda_devices = (
            [self.device.index if self.device.index is not None else torch.cuda.current_device()]
            if self.device.type == "cuda"
            else []
        )
        # Constructors must not reset another policy seed's process-global RNG.
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(seed)
            if self.device.type == "cuda":
                torch.cuda.manual_seed(seed)
            self.actor = network(1)
            self.task_critics = nn.ModuleList((network(1), network(1)))
            self.task_targets = nn.ModuleList((network(1), network(1)))
            self.sf_critics = nn.ModuleList(
                (network(config.behavior_dim), network(config.behavior_dim))
            )
            self.sf_targets = nn.ModuleList(
                (network(config.behavior_dim), network(config.behavior_dim))
            )
            self.cost_critics = nn.ModuleList(
                (network(config.cost_dim), network(config.cost_dim))
            )
            self.cost_targets = nn.ModuleList(
                (network(config.cost_dim), network(config.cost_dim))
            )
        self._copy_targets(hard=True)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.learning_rate)
        critic_parameters = (
            *self.task_critics.parameters(),
            *self.sf_critics.parameters(),
            *self.cost_critics.parameters(),
        )
        self.critic_optimizer = torch.optim.Adam(critic_parameters, lr=config.learning_rate)
        self.log_alpha = nn.Parameter(
            torch.tensor(math.log(config.initial_alpha), dtype=torch.float32, device=self.device)
        )
        self.alpha_optimizer = torch.optim.Adam((self.log_alpha,), lr=config.alpha_learning_rate)
        self.dual = torch.zeros(config.cost_dim, dtype=torch.float32, device=self.device)
        self.behavior_preferences = torch.tensor(
            config.behavior_preferences, dtype=torch.float32, device=self.device
        )
        self.cost_budgets = torch.tensor(
            config.cost_budgets, dtype=torch.float32, device=self.device
        )
        self.update_count = 0

    @property
    def alpha(self) -> Tensor:
        return self.log_alpha.exp().clamp(1e-6, 100.0)

    def _copy_targets(self, *, hard: bool = False) -> None:
        amount = 1.0 if hard else self.config.tau
        groups = (
            (self.task_critics, self.task_targets),
            (self.sf_critics, self.sf_targets),
            (self.cost_critics, self.cost_targets),
        )
        with torch.no_grad():
            for online, target in groups:
                for source_net, target_net in zip(online, target, strict=True):
                    for source, destination in zip(
                        source_net.parameters(), target_net.parameters(), strict=True
                    ):
                        destination.mul_(1.0 - amount).add_(source, alpha=amount)

    def _tensors(
        self,
        context: Sequence[float],
        candidates: Sequence[Sequence[float]],
        mask: Sequence[bool],
    ) -> tuple[Tensor, Tensor, Tensor]:
        context_tensor = torch.tensor(context, dtype=torch.float32, device=self.device)
        candidate_tensor = torch.tensor(candidates, dtype=torch.float32, device=self.device)
        mask_tensor = torch.tensor(mask, dtype=torch.bool, device=self.device)
        if context_tensor.shape != (self.config.context_dim,):
            raise ValueError("RB-SF-SAC context tensor contradicts the configured dimension")
        if (
            candidate_tensor.ndim != 2
            or candidate_tensor.shape[1] != self.config.candidate_dim
            or mask_tensor.shape != (candidate_tensor.shape[0],)
            or not bool(mask_tensor.any().item())
        ):
            raise ValueError("RB-SF-SAC candidate set and legal mask are malformed")
        _require_finite_tensor(context_tensor, "context input")
        _require_finite_tensor(candidate_tensor, "candidate input")
        return context_tensor, candidate_tensor, mask_tensor

    def _policy(self, context: Tensor, candidates: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        logits = self.actor(context, candidates, mask).squeeze(-1)
        masked_logits = logits.masked_fill(~mask, -torch.inf)
        log_probabilities = F.log_softmax(masked_logits, dim=0)
        probabilities = log_probabilities.exp().masked_fill(~mask, 0.0)
        return probabilities, log_probabilities

    def action_probabilities(
        self,
        context: Sequence[float],
        candidates: Sequence[Sequence[float]],
        mask: Sequence[bool],
    ) -> tuple[float, ...]:
        context_tensor, candidate_tensor, mask_tensor = self._tensors(context, candidates, mask)
        with torch.no_grad():
            probabilities, _ = self._policy(context_tensor, candidate_tensor, mask_tensor)
        return tuple(float(value) for value in probabilities.cpu())

    def select_action(
        self,
        context: Sequence[float],
        candidates: Sequence[Sequence[float]],
        mask: Sequence[bool],
        *,
        deterministic: bool = False,
    ) -> tuple[int, tuple[float, ...]]:
        probabilities = self.action_probabilities(context, candidates, mask)
        if deterministic:
            action = max(range(len(probabilities)), key=probabilities.__getitem__)
        else:
            action = self._random.choices(
                range(len(probabilities)), weights=probabilities, k=1
            )[0]
        return action, probabilities

    @staticmethod
    def _twin_scalar(
        critics: nn.ModuleList, context: Tensor, candidates: Tensor, mask: Tensor
    ) -> tuple[Tensor, Tensor]:
        return tuple(  # type: ignore[return-value]
            net(context, candidates, mask).squeeze(-1) for net in critics
        )

    @staticmethod
    def _twin_vector(
        critics: nn.ModuleList, context: Tensor, candidates: Tensor, mask: Tensor
    ) -> tuple[Tensor, Tensor]:
        return tuple(  # type: ignore[return-value]
            net(context, candidates, mask) for net in critics
        )

    def update(self, transitions: Sequence[RBSFTransition]) -> dict[str, float]:
        if not transitions:
            raise ValueError("RB-SF-SAC update requires at least one transition")
        for transition in transitions:
            transition.validate(self.config)

        task_losses: list[Tensor] = []
        sf_losses: list[Tensor] = []
        cost_losses: list[Tensor] = []
        self.critic_optimizer.zero_grad(set_to_none=True)
        for transition in transitions:
            context, candidates, _mask = self._tensors(
                transition.context, transition.candidates, transition.action_mask
            )
            next_context, next_candidates, next_mask = self._tensors(
                transition.next_context,
                transition.next_candidates,
                transition.next_action_mask,
            )
            action = transition.action_index
            discount = self.config.gamma ** (
                float(transition.duration_s) / self.config.duration_unit_s
            )
            with torch.no_grad():
                next_probabilities, next_log_probabilities = self._policy(
                    next_context, next_candidates, next_mask
                )
                safe_next_log_probabilities = torch.where(
                    next_mask,
                    next_log_probabilities,
                    torch.zeros_like(next_log_probabilities),
                )
                next_task = self._twin_scalar(
                    self.task_targets, next_context, next_candidates, next_mask
                )
                next_task_value = torch.sum(
                    next_probabilities
                    * (
                        torch.minimum(*next_task)
                        - self.alpha.detach() * safe_next_log_probabilities
                    )
                )
                next_sf = self._twin_vector(
                    self.sf_targets, next_context, next_candidates, next_mask
                )
                next_sf_value = torch.sum(
                    next_probabilities.unsqueeze(-1) * torch.minimum(*next_sf), dim=0
                )
                next_cost = self._twin_vector(
                    self.cost_targets, next_context, next_candidates, next_mask
                )
                next_cost_value = torch.sum(
                    next_probabilities.unsqueeze(-1) * torch.maximum(*next_cost), dim=0
                )
                continuation = 0.0 if transition.terminal else discount
                task_target = torch.tensor(transition.reward, device=self.device) + (
                    continuation * next_task_value
                )
                sf_target = (
                    torch.tensor(transition.realized_behavior, device=self.device)
                    + continuation * next_sf_value
                )
                cost_target = torch.tensor(transition.costs, device=self.device) + (
                    continuation * next_cost_value
                )

            task_predictions = self._twin_scalar(
                self.task_critics, context, candidates, _mask
            )
            sf_predictions = self._twin_vector(self.sf_critics, context, candidates, _mask)
            cost_predictions = self._twin_vector(
                self.cost_critics, context, candidates, _mask
            )
            task_losses.extend(
                F.mse_loss(values[action], task_target) for values in task_predictions
            )
            sf_losses.extend(F.mse_loss(values[action], sf_target) for values in sf_predictions)
            cost_losses.extend(
                F.mse_loss(values[action], cost_target) for values in cost_predictions
            )

        task_loss = torch.stack(task_losses).mean()
        sf_loss = torch.stack(sf_losses).mean()
        cost_loss = torch.stack(cost_losses).mean()
        critic_loss = task_loss + sf_loss + cost_loss
        _require_finite_tensor(critic_loss, "critic loss")
        critic_loss.backward()
        critic_parameters = (
            *self.task_critics.parameters(),
            *self.sf_critics.parameters(),
            *self.cost_critics.parameters(),
        )
        critic_gradient = float(
            torch.nn.utils.clip_grad_norm_(
                critic_parameters,
                self.config.gradient_clip_norm,
                error_if_nonfinite=True,
            )
        )
        self.critic_optimizer.step()

        observed_cost = torch.tensor(
            [transition.costs for transition in transitions],
            dtype=torch.float32,
            device=self.device,
        ).mean(dim=0)
        next_dual = torch.clamp(
            self.dual + self.config.dual_learning_rate * (observed_cost - self.cost_budgets),
            min=0.0,
        )
        _require_finite_tensor(next_dual, "constraint multiplier")
        self.dual = next_dual

        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_losses: list[Tensor] = []
        entropies: list[Tensor] = []
        receipt_task_projections: list[Tensor] = []
        receipt_safety_projections: list[Tensor] = []
        for transition in transitions:
            context, candidates, mask = self._tensors(
                transition.context, transition.candidates, transition.action_mask
            )
            probabilities, log_probabilities = self._policy(context, candidates, mask)
            with torch.no_grad():
                task_twins = self._twin_scalar(
                    self.task_critics, context, candidates, mask
                )
                sf_twins = self._twin_vector(
                    self.sf_critics, context, candidates, mask
                )
                cost_twins = self._twin_vector(
                    self.cost_critics, context, candidates, mask
                )
                task_value = torch.minimum(*task_twins)
                behavior_value = torch.minimum(*sf_twins) @ self.behavior_preferences
                conservative_cost = torch.maximum(*cost_twins)
                constraint = (conservative_cost - self.cost_budgets) @ self.dual
                uncertainty = torch.abs(task_twins[0] - task_twins[1])
                utility = task_value + behavior_value - constraint
                improvement_logits = (
                    utility - self.config.uncertainty_weight * uncertainty
                ) / self.alpha.detach()
                improvement_policy = F.softmax(
                    improvement_logits.masked_fill(~mask, -torch.inf), dim=0
                )
            safe_log_probabilities = torch.where(
                mask, log_probabilities, torch.zeros_like(log_probabilities)
            )
            sac_loss = torch.sum(
                probabilities
                * (
                    self.alpha.detach() * safe_log_probabilities
                    - utility
                    + self.config.uncertainty_weight * uncertainty
                )
            )
            projection_loss = -torch.sum(improvement_policy * safe_log_probabilities)
            observed_cost_excess = torch.clamp(
                torch.tensor(transition.costs, device=self.device) - self.cost_budgets,
                min=0.0,
            )
            receipt_safety_weight = torch.clamp(
                observed_cost_excess @ (1.0 + self.dual.detach()),
                min=0.0,
                max=1.0,
            )
            # Minimizing a positive multiple of log pi(a|s) explicitly suppresses
            # the just-executed unsafe action.  This receipt-grounded projection
            # complements, rather than replaces, generalization by the cost critic.
            receipt_safety_projection = (
                receipt_safety_weight * safe_log_probabilities[transition.action_index]
            )
            receipt_task_projection = -torch.clamp(
                torch.tensor(transition.reward, device=self.device)
                / self.config.receipt_reward_projection_scale,
                min=-1.0,
                max=1.0,
            ) * safe_log_probabilities[transition.action_index]
            actor_losses.append(
                sac_loss
                + self.config.policy_projection_weight
                * (
                    projection_loss
                    + receipt_task_projection
                    + receipt_safety_projection
                )
            )
            receipt_task_projections.append(receipt_task_projection.detach())
            receipt_safety_projections.append(receipt_safety_projection.detach())
            entropies.append(-torch.sum(probabilities * safe_log_probabilities))
        actor_loss = torch.stack(actor_losses).mean()
        _require_finite_tensor(actor_loss, "actor loss")
        actor_loss.backward()
        actor_gradient = float(
            torch.nn.utils.clip_grad_norm_(
                self.actor.parameters(),
                self.config.gradient_clip_norm,
                error_if_nonfinite=True,
            )
        )
        self.actor_optimizer.step()

        mean_entropy = torch.stack(entropies).mean().detach()
        mean_valid_actions = sum(sum(transition.action_mask) for transition in transitions) / len(
            transitions
        )
        target_entropy = self.config.target_entropy_fraction * math.log(
            max(1.0, mean_valid_actions)
        )
        self.alpha_optimizer.zero_grad(set_to_none=True)
        alpha_loss = self.log_alpha * (mean_entropy - target_entropy)
        _require_finite_tensor(alpha_loss, "temperature loss")
        alpha_loss.backward()
        self.alpha_optimizer.step()

        self._copy_targets()
        self.update_count += 1
        diagnostics = {
            "task_critic_loss": float(task_loss.detach()),
            "sf_critic_loss": float(sf_loss.detach()),
            "cost_critic_loss": float(cost_loss.detach()),
            "actor_loss": float(actor_loss.detach()),
            "alpha_loss": float(alpha_loss.detach()),
            "alpha": float(self.alpha.detach()),
            "entropy": float(mean_entropy),
            "actor_gradient_norm": actor_gradient,
            "critic_gradient_norm": critic_gradient,
            "dual_max": float(self.dual.max()),
            "receipt_task_projection": float(
                torch.stack(receipt_task_projections).mean()
            ),
            "receipt_safety_projection": float(
                torch.stack(receipt_safety_projections).mean()
            ),
        }
        if any(not math.isfinite(value) for value in diagnostics.values()):
            raise FloatingPointError("RB-SF-SAC diagnostics became non-finite")
        return diagnostics

    def state_dict(self) -> dict[str, Any]:
        """Return all state required to continue the same training lineage."""
        return {
            "kind": "rb-sf-sac-training-state",
            "config": asdict(self.config),
            "actor": self.actor.state_dict(),
            "task_critics": self.task_critics.state_dict(),
            "task_targets": self.task_targets.state_dict(),
            "sf_critics": self.sf_critics.state_dict(),
            "sf_targets": self.sf_targets.state_dict(),
            "cost_critics": self.cost_critics.state_dict(),
            "cost_targets": self.cost_targets.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "dual": self.dual.detach().cpu(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "alpha_optimizer": self.alpha_optimizer.state_dict(),
            "random_state": self._random.getstate(),
            "update_count": self.update_count,
        }

    @staticmethod
    def _optimizer_to_device(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
        for parameter_state in optimizer.state.values():
            for name, value in tuple(parameter_state.items()):
                if isinstance(value, Tensor):
                    parameter_state[name] = value.to(device)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore a complete training state and reject incompatible checkpoints."""
        if state.get("kind") != "rb-sf-sac-training-state":
            raise ValueError("checkpoint is not an RB-SF-SAC training state")
        if state.get("config") != asdict(self.config):
            raise ValueError("checkpoint RB-SF-SAC configuration does not match")
        self.actor.load_state_dict(state["actor"])
        self.task_critics.load_state_dict(state["task_critics"])
        self.task_targets.load_state_dict(state["task_targets"])
        self.sf_critics.load_state_dict(state["sf_critics"])
        self.sf_targets.load_state_dict(state["sf_targets"])
        self.cost_critics.load_state_dict(state["cost_critics"])
        self.cost_targets.load_state_dict(state["cost_targets"])
        with torch.no_grad():
            self.log_alpha.copy_(torch.as_tensor(state["log_alpha"], device=self.device))
            dual = torch.as_tensor(state["dual"], device=self.device)
            if dual.shape != self.dual.shape or not torch.isfinite(dual).all():
                raise ValueError("checkpoint dual state is invalid")
            self.dual.copy_(dual)
        self.actor_optimizer.load_state_dict(state["actor_optimizer"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer"])
        self.alpha_optimizer.load_state_dict(state["alpha_optimizer"])
        self._optimizer_to_device(self.actor_optimizer, self.device)
        self._optimizer_to_device(self.critic_optimizer, self.device)
        self._optimizer_to_device(self.alpha_optimizer, self.device)
        update_count = state.get("update_count")
        if not isinstance(update_count, int) or isinstance(update_count, bool) or update_count < 0:
            raise ValueError("checkpoint update_count is invalid")
        self.update_count = update_count
        self._random.setstate(state["random_state"])
