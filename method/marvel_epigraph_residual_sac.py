"""A5 epigraph-z residual configuration helpers for MARVEL.

This module is a contract/config layer, not a full SAC implementation.  It
keeps the sign convention for the Def-MARL-inspired z variable explicit and
provides a deterministic z sweep for diagnostic data collection.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


Z_SIGN_CONTRACT = (
    "z_budget is treated as a relaxed no-degrade/cost budget for MARVEL A5. "
    "Higher z_budget permits a stronger residual search; lower z_budget keeps "
    "the executor closer to the official policy. This is a MARVEL convention "
    "for diagnostics, not a claim that Def-MARL's original z always means "
    "aggressiveness."
)


@dataclass(frozen=True)
class EpigraphResidualSweepPoint:
    """One point in the A5 z-conditioned residual diagnostic sweep."""

    tag: str
    z_budget: float
    residual_alpha: float
    blend_alpha: float
    official_kl_coef: float
    residual_l2_coef: float
    safe_target_loss_weight: float
    snd_desired: float
    interpretation: str

    def to_dict(self) -> dict[str, float | str]:
        return asdict(self)


def default_a5_z_sweep() -> list[EpigraphResidualSweepPoint]:
    """Return the conservative/nominal/loose A5 smoke sweep."""

    return [
        EpigraphResidualSweepPoint(
            tag="z025_conservative",
            z_budget=0.25,
            residual_alpha=0.75,
            blend_alpha=0.12,
            official_kl_coef=0.12,
            residual_l2_coef=2.0e-4,
            safe_target_loss_weight=1.4,
            snd_desired=0.16,
            interpretation="tight no-degrade budget; residual should stay close to official",
        ),
        EpigraphResidualSweepPoint(
            tag="z050_nominal",
            z_budget=0.50,
            residual_alpha=1.05,
            blend_alpha=0.16,
            official_kl_coef=0.08,
            residual_l2_coef=1.0e-4,
            safe_target_loss_weight=1.0,
            snd_desired=0.28,
            interpretation="nominal budget; comparable to A401/A402 but with explicit z contract",
        ),
        EpigraphResidualSweepPoint(
            tag="z075_loose",
            z_budget=0.75,
            residual_alpha=1.35,
            blend_alpha=0.20,
            official_kl_coef=0.05,
            residual_l2_coef=7.5e-5,
            safe_target_loss_weight=0.8,
            snd_desired=0.42,
            interpretation="looser no-degrade budget; allowed only as diagnostic if official metrics do not collapse",
        ),
    ]


def z_sweep_manifest() -> dict[str, object]:
    return {
        "schema": "md_qd_swarm_marvel_a5_epigraph_z_sweep_manifest_v1",
        "z_sign_contract": Z_SIGN_CONTRACT,
        "points": [point.to_dict() for point in default_a5_z_sweep()],
        "claim_boundary": (
            "The residual smoke runner conditions its learned residual actor head "
            "on z_budget and desc_prime. This is true A5 conditioning for a smoke "
            "executor, but it is still not a full epigraph SAC/QNet result."
        ),
    }
