"""June-theory contracts for the T32 QD+RL pipeline.

These helpers turn the June 2026 theory notes into mechanical checks.  They do
not prove live performance; they prevent old failure modes from being relabeled
as QD+RL success.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping, Sequence

from .contracts import hash_json


JUNE_THEORY_ASSET_SCHEMA = "md_qd_swarm_t32_june_theory_assets_v1"
THEORY_ADOPTION_GATE_SCHEMA = "md_qd_swarm_t32_theory_adoption_gate_v1"


@dataclass(frozen=True)
class TheoryAsset:
    name: str
    source_doc: str
    role: str
    adoption_status: str
    required_live_evidence: tuple[str, ...]
    blocked_claims_if_missing: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["required_live_evidence"] = list(self.required_live_evidence)
        data["blocked_claims_if_missing"] = list(self.blocked_claims_if_missing)
        return data


JUNE_THEORY_ASSETS: tuple[TheoryAsset, ...] = (
    TheoryAsset(
        name="patch347_abstraction_layer_contract",
        source_doc="ANALYSIS_2026-06-25_QD_SAFETY_ADAPTATION_ACTION_PLAN.md",
        role="Require desc_prime/gene to enter policy/executor, not only goal slots or waypoint residuals.",
        adoption_status="mandatory_gate",
        required_live_evidence=(
            "desc_prime_in_actor_conditioning",
            "desc_prime_in_critic_or_q_function",
            "actor_selected_high_level_candidate",
            "route_executed_from_actor_selected_candidate",
        ),
        blocked_claims_if_missing=(
            "descriptor_internal_executor",
            "main_qd_win",
            "rl_high_level_authority",
        ),
    ),
    TheoryAsset(
        name="ask_tell_qd_archive_loop",
        source_doc="ANALYSIS_2026-06-25_QD_SAFETY_ADAPTATION_ACTION_PLAN.md",
        role="Require emitter -> rollout -> realized_descriptor -> archive.tell -> next emitter.",
        adoption_status="mandatory_gate",
        required_live_evidence=(
            "emitter_sampled_desc_prime",
            "realized_descriptor_from_telemetry",
            "archive_update_before_next_sample",
            "next_desc_prime_depends_on_archive_or_exploration_policy",
        ),
        blocked_claims_if_missing=("online_qd_archive", "qd_rl_closure"),
    ),
    TheoryAsset(
        name="extract_qd_corrected_archive",
        source_doc="SWEVO_TEVC_PAPER_SOLUTION_ANALYSIS_2026-06-26.md",
        role="Keep search archive separate from repeated-eval corrected paper archive.",
        adoption_status="adopt_for_archive_robustness",
        required_live_evidence=(
            "archive_container_depth_ge_2",
            "repeat_eval_count_logged",
            "corrected_archive_summary_written",
            "corrected_archive_ready",
            "corrected_qd_score_formal_ready",
        ),
        blocked_claims_if_missing=("paper_grade_qd_archive", "archive_stability_claim"),
    ),
    TheoryAsset(
        name="dico_style_descriptor_authority_scaling",
        source_doc="SWEVO_TEVC_PAPER_SOLUTION_ANALYSIS_2026-06-26.md",
        role="Use dynamic descriptor authority on high-level candidate logits; avoid fixed residual alpha as main method.",
        adoption_status="allowed_module",
        required_live_evidence=(
            "descriptor_authority_alpha_logged",
            "candidate_logit_blend_logged",
            "fixed_low_level_residual_gain_not_main_path",
        ),
        blocked_claims_if_missing=("controlled_descriptor_authority",),
    ),
    TheoryAsset(
        name="def_marl_style_safety_budget",
        source_doc="SWEVO_TEVC_PAPER_SOLUTION_ANALYSIS_2026-06-26.md",
        role="Use continuous safety budget/risk budget as policy context; keep hard final trajectory guard.",
        adoption_status="optional_module_with_hard_guard",
        required_live_evidence=(
            "safety_budget_or_risk_budget_in_state",
            "safety_budget_logged",
            "hard_final_trajectory_guard_enabled",
        ),
        blocked_claims_if_missing=("continuous_safety_performance_tradeoff",),
    ),
    TheoryAsset(
        name="surrogate_topk_expensive_rollout_prescreen",
        source_doc="ANALYSIS_2026-06-25_QD_SAFETY_ADAPTATION_ACTION_PLAN.md",
        role="Use proxy/surrogate only to choose forced top-K candidates for expensive Isaac rollouts.",
        adoption_status="mandatory_efficiency_guard",
        required_live_evidence=(
            "topk_includes_heuristic_default",
            "topk_source_diversity_logged",
            "topk_exploration_candidate_logged",
            "forced_rollout_labels_not_proxy_teacher_only",
        ),
        blocked_claims_if_missing=("closed_loop_return_label_quality",),
    ),
)


def theory_assets_report() -> dict[str, Any]:
    return {
        "schema": JUNE_THEORY_ASSET_SCHEMA,
        "assets": [asset.to_dict() for asset in JUNE_THEORY_ASSETS],
        "claim_boundary": [
            "These assets are adopted as contracts and modules, not as live success evidence.",
            "A claim is allowed only when its required live evidence fields exist in artifacts.",
            "Old goal/slot/waypoint residual results remain diagnostics unless Patch347 passes.",
        ],
    }


def _truthy(raw: Mapping[str, Any], key: str) -> bool:
    value = raw.get(key, False)
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y", "pass", "passed"}


def validate_june_theory_adoption(evidence: Mapping[str, Any]) -> dict[str, Any]:
    """Validate whether a row/run can support June-theory-derived claims."""

    asset_results: list[dict[str, Any]] = []
    blocked_claims: set[str] = set()
    for asset in JUNE_THEORY_ASSETS:
        missing = [key for key in asset.required_live_evidence if not _truthy(evidence, key)]
        passed = not missing
        if missing:
            blocked_claims.update(asset.blocked_claims_if_missing)
        asset_results.append(
            {
                "name": asset.name,
                "adoption_status": asset.adoption_status,
                "passed": passed,
                "missing_live_evidence": missing,
                "blocked_claims_if_missing": list(asset.blocked_claims_if_missing),
            }
        )

    mandatory_names = {
        "patch347_abstraction_layer_contract",
        "ask_tell_qd_archive_loop",
        "surrogate_topk_expensive_rollout_prescreen",
    }
    mandatory_passed = all(
        item["passed"] for item in asset_results if item["name"] in mandatory_names
    )
    return {
        "schema": THEORY_ADOPTION_GATE_SCHEMA,
        "passed_mandatory_contracts": bool(mandatory_passed),
        "all_assets_passed": all(item["passed"] for item in asset_results),
        "asset_results": asset_results,
        "blocked_claims": sorted(blocked_claims),
        "gate_hash": hash_json(
            {
                "asset_results": asset_results,
                "blocked_claims": sorted(blocked_claims),
                "mandatory_passed": mandatory_passed,
            }
        ),
    }


@dataclass(frozen=True)
class DescriptorAuthorityBlend:
    final_logits: tuple[float, ...]
    alpha: float
    desc_strength: float
    current_diversity: float
    schema: str = "md_qd_swarm_t32_descriptor_authority_blend_v1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "final_logits": list(self.final_logits),
            "alpha": self.alpha,
            "desc_strength": self.desc_strength,
            "current_diversity": self.current_diversity,
            "blend_hash": hash_json(
                {
                    "final_logits": list(self.final_logits),
                    "alpha": self.alpha,
                    "desc_strength": self.desc_strength,
                    "current_diversity": self.current_diversity,
                }
            ),
        }


def descriptor_authority_alpha(
    *,
    desc_strength: float,
    current_diversity: float,
    min_alpha: float = 0.0,
    max_alpha: float = 2.0,
    epsilon: float = 1e-6,
) -> float:
    """DiCo-style authority scale adapted to high-level candidate logits."""

    if not math.isfinite(float(desc_strength)) or not math.isfinite(float(current_diversity)):
        raise ValueError("desc_strength and current_diversity must be finite")
    raw = float(desc_strength) / max(float(current_diversity), float(epsilon))
    return max(float(min_alpha), min(float(max_alpha), raw))


def blend_candidate_logits(
    *,
    heuristic_prior_logits: Sequence[float],
    actor_delta_logits: Sequence[float],
    desc_strength: float,
    current_diversity: float,
    min_alpha: float = 0.0,
    max_alpha: float = 2.0,
) -> DescriptorAuthorityBlend:
    """Blend heuristic priors with descriptor-conditioned actor deltas.

    This is not a low-level velocity residual.  It is intended for the Phase03
    high-level candidate selector, where the Actor chooses search/confirm/
    continue/retask candidates.
    """

    if len(heuristic_prior_logits) != len(actor_delta_logits):
        raise ValueError("heuristic_prior_logits and actor_delta_logits must have equal length")
    alpha = descriptor_authority_alpha(
        desc_strength=desc_strength,
        current_diversity=current_diversity,
        min_alpha=min_alpha,
        max_alpha=max_alpha,
    )
    final = tuple(
        float(base) + alpha * float(delta)
        for base, delta in zip(heuristic_prior_logits, actor_delta_logits)
    )
    return DescriptorAuthorityBlend(
        final_logits=final,
        alpha=alpha,
        desc_strength=float(desc_strength),
        current_diversity=float(current_diversity),
    )
