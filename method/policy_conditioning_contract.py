"""Behavior-authority contract for paper-facing QD claims.

The project can only claim a main QD method when the QD variable has behavior
generation authority.  A gene or descriptor target must condition the actor,
policy parameters, network structure, or learned executor.  If it only perturbs
goals, slots, waypoints, or a controller reference, the result is diagnostic
evidence rather than a paper-ready QD executor.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


SCHEMA = "md_qd_swarm_policy_conditioning_contract_v1"

DIRECT_GENE_CONDITIONED_POLICY = "direct_gene_conditioned_policy"
DESCRIPTOR_CONDITIONED_ACTOR = "descriptor_conditioned_actor"
DIRECT_POLICY_BASELINE_SUPPORT = "direct_policy_baseline_support"
GOAL_RESIDUAL_ONLY = "goal_residual_only"
SLOT_TARGET_ONLY = "slot_target_only"
EXTERNAL_CONTROLLER_DOMINATED = "external_controller_dominated"
STRONG_SAFETY_CONTROLLER_REFERENCE = "strong_safety_controller_reference"
UNKNOWN_OR_APPENDIX_ONLY = "unknown_or_appendix_only"


@dataclass(frozen=True)
class PolicyConditioningEvidence:
    """Machine-readable evidence about who owns behavior generation."""

    platform: str
    evidence_role: str
    qd_variable: str
    low_level_controller: str = ""
    external_controller_role: str = "unknown"
    gene_controls_policy_parameters: bool = False
    gene_in_actor_observation: bool = False
    desc_prime_in_actor_observation: bool = False
    actor_input_receives_layout_gene: bool = False
    policy_input_contains_descriptor_target: bool = False
    gene_controls_executor_structure: bool = False
    learned_executor_policy: bool = False
    qd_variable_only_changes_goal_or_slot: bool = False
    realized_archive_feedback: bool = False
    archive_updates_from_realized_descriptor: bool = False
    strong_safety_controller_reference: bool = False
    support_only: bool = False
    evidence_files: tuple[str, ...] = ()
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def direct_policy_authority(self) -> bool:
        return bool(
            self.gene_controls_policy_parameters
            or self.gene_in_actor_observation
            or self.desc_prime_in_actor_observation
            or self.actor_input_receives_layout_gene
            or self.policy_input_contains_descriptor_target
            or self.gene_controls_executor_structure
            or self.learned_executor_policy
        )

    @property
    def controller_dominates_behavior(self) -> bool:
        role = self.external_controller_role.lower().strip()
        controller = self.low_level_controller.lower().strip()
        if role in {"main_behavior_generator", "strong_safety_controller", "dominant_controller"}:
            return True
        return controller in {"hover_pd", "gcbf+", "gcbfplus", "pretrained_gcbfplus"} and not self.direct_policy_authority

    @property
    def safety_filter_only(self) -> bool:
        return self.external_controller_role.lower().strip() in {"safety_filter_only", "fallback_only"}

    @property
    def paper_ready_qd_executor(self) -> bool:
        if self.support_only or self.strong_safety_controller_reference:
            return False
        if self.qd_variable_only_changes_goal_or_slot:
            return False
        if not self.direct_policy_authority:
            return False
        if self.controller_dominates_behavior and not self.safety_filter_only:
            return False
        return True

    @property
    def abstraction_layer(self) -> str:
        if self.strong_safety_controller_reference:
            return STRONG_SAFETY_CONTROLLER_REFERENCE
        if self.support_only and self.direct_policy_authority:
            return DIRECT_POLICY_BASELINE_SUPPORT
        if self.paper_ready_qd_executor and (
            self.desc_prime_in_actor_observation or self.policy_input_contains_descriptor_target
        ):
            return DESCRIPTOR_CONDITIONED_ACTOR
        if self.paper_ready_qd_executor:
            return DIRECT_GENE_CONDITIONED_POLICY
        if self.qd_variable_only_changes_goal_or_slot and "slot" in self.qd_variable.lower():
            return SLOT_TARGET_ONLY
        if self.qd_variable_only_changes_goal_or_slot:
            return GOAL_RESIDUAL_ONLY
        if self.controller_dominates_behavior:
            return EXTERNAL_CONTROLLER_DOMINATED
        return UNKNOWN_OR_APPENDIX_ONLY

    @property
    def gate_status(self) -> str:
        return "PASS" if self.paper_ready_qd_executor else "BLOCKED"

    @property
    def allowed_claim_role(self) -> str:
        if self.paper_ready_qd_executor:
            return "main_qd_executor_evidence"
        if self.strong_safety_controller_reference:
            return "safety_reference_only"
        if self.support_only and self.direct_policy_authority:
            return "qd_library_support_only"
        return "diagnostic_or_appendix_only"

    @property
    def forbidden_claims(self) -> tuple[str, ...]:
        claims: list[str] = []
        if not self.paper_ready_qd_executor:
            claims.extend(
                [
                    "gene_directly_controls_policy_or_executor",
                    "main_qd_win_from_this_platform",
                    "unified_cross_platform_qd_executor_success",
                ]
            )
        if self.controller_dominates_behavior:
            claims.append("external_controller_is_only_a_safety_filter")
        if self.qd_variable_only_changes_goal_or_slot:
            claims.append("goal_or_slot_residual_is_descriptor_conditioned_actor")
        if self.strong_safety_controller_reference:
            claims.append("strong_safety_controller_is_weak_random_baseline")
        if self.support_only:
            claims.append("support_smoke_is_main_method_proof")
        return tuple(sorted(set(claims)))

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.update(
            {
                "direct_policy_authority": self.direct_policy_authority,
                "controller_dominates_behavior": self.controller_dominates_behavior,
                "paper_ready_qd_executor": self.paper_ready_qd_executor,
                "abstraction_layer": self.abstraction_layer,
                "gate_status": self.gate_status,
                "allowed_claim_role": self.allowed_claim_role,
                "forbidden_claims": list(self.forbidden_claims),
            }
        )
        return payload


def contract_manifest() -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "paper_ready_rule": (
            "A main QD claim requires gene or desc_prime to condition policy parameters, "
            "actor observations, network/executor structure, or a learned executor. "
            "Goal residuals, slot targets, waypoint offsets, and controller reference "
            "signals are not sufficient."
        ),
        "safety_rule": (
            "GCBF+/CBF/PD/MPSC components may be safety filters, fallback controllers, "
            "or low-level stabilization only. They may not be the dominant behavior "
            "generator for a main QD executor claim."
        ),
        "archive_rule": (
            "Archive updates must use descriptors extracted from realized rollout "
            "telemetry and must feed back into the next emitter/executor round."
        ),
        "passing_layers": [DIRECT_GENE_CONDITIONED_POLICY, DESCRIPTOR_CONDITIONED_ACTOR],
        "blocked_layers": [
            GOAL_RESIDUAL_ONLY,
            SLOT_TARGET_ONLY,
            EXTERNAL_CONTROLLER_DOMINATED,
            STRONG_SAFETY_CONTROLLER_REFERENCE,
            UNKNOWN_OR_APPENDIX_ONLY,
        ],
        "support_only_layers": [DIRECT_POLICY_BASELINE_SUPPORT],
    }
