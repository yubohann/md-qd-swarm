"""A13 descriptor-conditioned MARVEL fine-tune contract.

A13 is the post-A10d decision path: keep MARVEL's official graph/action
architecture, initialize from the official checkpoint, and make desc_prime a
train-time input to the actor and critic.  This module is a contract/config
layer, not a full SAC implementation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


A13_DECISION_CONTRACT = (
    "A13 adopts descriptor-conditioned fine-tuning as the next main A-route "
    "after frozen safe-set/risk guards failed calibration. It does not authorize "
    "from-scratch MARVEL training, b80/b120/b160, or paper-scale claims. "
    "The first gates must prove official no-degrade and descriptor landing."
)


@dataclass(frozen=True)
class A13FineTuneGate:
    """One A13 stage gate with explicit stop criteria."""

    tag: str
    description: str
    max_maps: int
    max_steps: int
    min_changed_rate: float
    min_safe_exec_rate: float
    min_aggregate_explored_delta: float
    min_per_map_explored_delta: float
    min_landing_improvement: float
    allow_scaleup: bool
    stop_rule: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class A13FineTuneConfig:
    """Conservative default hyper-parameters for the first A13 smoke."""

    checkpoint_init: str = "official_marvel_checkpoint"
    actor_conditioning: str = "desc_prime_plus_optional_z_budget"
    critic_conditioning: str = "obs_action_desc_prime_realized_descriptor_cost"
    base_policy_lr: float = 1.0e-6
    descriptor_head_lr: float = 3.0e-4
    critic_lr: float = 3.0e-4
    freeze_encoder_steps: int = 1_000
    kl_to_official_coef: float = 0.05
    behavior_bc_coef: float = 0.10
    descriptor_landing_coef: float = 0.25
    official_metric_coef: float = 1.00
    safety_cost_coef: float = 0.50
    qd_replay_rare_cell_weight: float = 1.50
    qd_replay_high_landing_error_weight: float = 1.25
    raw_reeval_repeats: int = 3

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def default_a13_gates() -> list[A13FineTuneGate]:
    """Return the pre-scale A13 gate ladder."""

    return [
        A13FineTuneGate(
            tag="A13-0_interface",
            description="Build descriptor-conditioned actor/critic wrapper and verify checkpoint load/forward/replay schema.",
            max_maps=1,
            max_steps=0,
            min_changed_rate=0.0,
            min_safe_exec_rate=0.0,
            min_aggregate_explored_delta=0.0,
            min_per_map_explored_delta=-1.0,
            min_landing_improvement=0.0,
            allow_scaleup=False,
            stop_rule="Stop if desc_prime is not consumed by actor and critic tensors.",
        ),
        A13FineTuneGate(
            tag="A13-1_supervised_retention_smoke",
            description="Small supervised/behavior-retention fine-tune with descriptor targets; no SAC updates yet.",
            max_maps=5,
            max_steps=2_000,
            min_changed_rate=0.10,
            min_safe_exec_rate=0.99,
            min_aggregate_explored_delta=-0.02,
            min_per_map_explored_delta=-0.05,
            min_landing_improvement=0.02,
            allow_scaleup=False,
            stop_rule="Stop if official explored_rate collapses or descriptor landing does not improve over official-only replay.",
        ),
        A13FineTuneGate(
            tag="A13-2_tiny_sac_gate",
            description="Tiny SAC-style actor/critic update using QD-aware replay and official metric retention.",
            max_maps=10,
            max_steps=10_000,
            min_changed_rate=0.15,
            min_safe_exec_rate=0.99,
            min_aggregate_explored_delta=0.00,
            min_per_map_explored_delta=-0.05,
            min_landing_improvement=0.04,
            allow_scaleup=False,
            stop_rule="Stop if no-degrade fails, Q overestimation appears, or landing/cell stability does not improve.",
        ),
    ]


def a13_manifest() -> dict[str, object]:
    """Return the auditable A13 decision/config manifest."""

    config = A13FineTuneConfig()
    return {
        "schema": "md_qd_swarm_marvel_a13_finetune_contract_v1",
        "decision_contract": A13_DECISION_CONTRACT,
        "default_config": config.to_dict(),
        "gates": [gate.to_dict() for gate in default_a13_gates()],
        "claim_boundary": (
            "A13 is an official-checkpoint-initialized descriptor-conditioned "
            "fine-tune route. It is not a from-scratch MARVEL reproduction and "
            "does not claim official benchmark success until held-out official "
            "TestWorker gates pass."
        ),
        "a10d_boundary": (
            "A10d remains an offline diagnostic/ablation line. A10d rank/logp/"
            "call risk scores do not authorize online fallback."
        ),
    }
