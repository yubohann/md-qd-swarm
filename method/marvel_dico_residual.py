"""Small DiCo-style residual scaling helpers for MARVEL diagnostics.

These helpers are intentionally lightweight.  They document and compute the
measured-diversity rescaling used by the A5 plan, without claiming that the
current residual smoke runner has implemented a full DiCo policy.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite, sqrt
from typing import Iterable, Sequence


@dataclass(frozen=True)
class DiCoResidualScale:
    """Result of scaling per-agent residuals toward a desired diversity."""

    desired_snd: float
    estimated_snd: float
    beta_snd: float
    beta_min: float
    beta_max: float
    clipped: bool

    def to_dict(self) -> dict[str, float | bool]:
        return asdict(self)


def _as_float_vector(values: Sequence[float] | Iterable[float]) -> list[float]:
    out: list[float] = []
    for value in values:
        try:
            item = float(value)
        except Exception:
            item = 0.0
        out.append(item if isfinite(item) else 0.0)
    return out


def estimate_pairwise_snd(vectors: Sequence[Sequence[float]]) -> float:
    """Estimate SND as mean pairwise Euclidean action/logit distance."""

    rows = [_as_float_vector(vector) for vector in vectors]
    if len(rows) < 2:
        return 0.0
    width = max(len(row) for row in rows)
    padded = [row + [0.0] * (width - len(row)) for row in rows]
    distances: list[float] = []
    for i, left in enumerate(padded):
        for right in padded[i + 1 :]:
            distances.append(sqrt(sum((a - b) ** 2 for a, b in zip(left, right)) / max(1, width)))
    return sum(distances) / max(1, len(distances))


def desired_snd_from_descriptor(
    desc_prime: Sequence[float],
    *,
    min_snd: float = 0.05,
    max_snd: float = 0.65,
) -> float:
    """Map MARVEL desc_prime to a desired policy-diversity level.

    The mapping is deliberately conservative: dispersion and communication
    targets raise desired role diversity, while compactness lowers it.
    """

    desc = _as_float_vector(desc_prime)
    while len(desc) < 4:
        desc.append(0.5)
    compactness = max(0.0, min(1.0, desc[0]))
    dispersion = max(0.0, min(1.0, desc[1]))
    communication = max(0.0, min(1.0, desc[2]))
    raw = 0.15 + 0.45 * dispersion + 0.20 * communication - 0.25 * compactness
    return max(float(min_snd), min(float(max_snd), raw))


def dico_residual_scale(
    *,
    desired_snd: float,
    estimated_snd: float,
    beta_min: float = 0.35,
    beta_max: float = 1.75,
    eps: float = 1.0e-6,
) -> DiCoResidualScale:
    """Compute clipped DiCo-style residual scale."""

    desired = max(0.0, float(desired_snd))
    estimated = max(0.0, float(estimated_snd))
    raw = desired / max(float(eps), estimated)
    beta = max(float(beta_min), min(float(beta_max), raw))
    return DiCoResidualScale(
        desired_snd=desired,
        estimated_snd=estimated,
        beta_snd=beta,
        beta_min=float(beta_min),
        beta_max=float(beta_max),
        clipped=bool(abs(beta - raw) > 1.0e-9),
    )
