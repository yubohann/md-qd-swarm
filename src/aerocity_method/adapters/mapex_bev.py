"""Fixed-altitude BEV counterfactual controls informed by the MapEx protocol.

This is deliberately *not* an implementation or reproduction of MapEx.  The
upstream ICRA 2025 repository combines a KTH-specific global-map prediction
model, a two-dimensional simulator, and several controls.  Reusing its KTH
weights in HM3D would be an unregistered domain transfer, while querying the
HM3D mesh would invalidate the 2D counterfactual.

Instead, this module implements the two controls that are useful under the
project's common-protocol experiment: a nearest-path selector and an
UPEN-style selector that ranks a path by the sum of occupancy-prediction
variance along that path.  Both consume evidence produced from a fixed-altitude
public BEV only.  The Isaac runtime must construct that BEV from the same
sensor receipts made available to every other method.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from aerocity_method.contracts.io import finite_number, require_identifier, require_sha256
from aerocity_method.contracts.models import CandidateFragmentManifest
from aerocity_method.contracts.privacy import walk_public_payload

MAPEX_BEV_COUNTERFACTUAL_SCHEMA_VERSION = "hm3d-mapex-bev-counterfactual-v1"
MAPEX_BEV_STRATEGIES = frozenset({"nearest", "upen"})
_PREDICTION_SOURCES = frozenset({"public_bev_prediction_ensemble"})


@dataclass(frozen=True, slots=True)
class BEVCandidateEvidence:
    """One candidate's evidence from an already fixed-altitude public BEV.

    ``predicted_path_occupancy_variance`` is the sum of ensemble occupancy
    variance sampled along the path.  This follows the objective in MapEx's
    bundled ``upen_baseline.py``.  It is a predictor output, not a truth-map
    score, and is deliberately tied to the candidate context hash.
    """

    candidate_id: str
    context_hash: str
    planar_path_length_m: float
    predicted_path_occupancy_variance: float
    evidence_source: str = "public_bev_prediction_ensemble"
    schema_version: str = MAPEX_BEV_COUNTERFACTUAL_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != MAPEX_BEV_COUNTERFACTUAL_SCHEMA_VERSION:
            raise ValueError("MapEx BEV evidence schema version mismatch")
        require_identifier(self.candidate_id, "candidate_id")
        require_sha256(self.context_hash, "context_hash")
        if self.evidence_source not in _PREDICTION_SOURCES:
            raise ValueError("BEV evidence must come from a public prediction ensemble")
        length = finite_number(self.planar_path_length_m, "planar_path_length_m")
        variance = finite_number(
            self.predicted_path_occupancy_variance,
            "predicted_path_occupancy_variance",
        )
        if length < 0.0 or variance < 0.0:
            raise ValueError("BEV path length and prediction variance must be non-negative")
        object.__setattr__(self, "planar_path_length_m", length)
        object.__setattr__(self, "predicted_path_occupancy_variance", variance)
        walk_public_payload(self.to_dict())

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "candidate_id": self.candidate_id,
            "context_hash": self.context_hash,
            "planar_path_length_m": self.planar_path_length_m,
            "predicted_path_occupancy_variance": self.predicted_path_occupancy_variance,
            "evidence_source": self.evidence_source,
        }


@dataclass(frozen=True, slots=True)
class MapExBEVSelection:
    """Auditable choice from the shared candidate pool by a 2D control."""

    strategy: str
    selected_candidate_id: str
    selected_manifest_hash: str
    scores: tuple[tuple[str, float], ...]
    schema_version: str = MAPEX_BEV_COUNTERFACTUAL_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != MAPEX_BEV_COUNTERFACTUAL_SCHEMA_VERSION:
            raise ValueError("MapEx BEV selection schema version mismatch")
        if self.strategy not in MAPEX_BEV_STRATEGIES:
            raise ValueError("unsupported MapEx BEV strategy")
        require_identifier(self.selected_candidate_id, "selected_candidate_id")
        require_sha256(self.selected_manifest_hash, "selected_manifest_hash")
        scores = tuple(sorted(self.scores))
        if not scores or len({candidate_id for candidate_id, _ in scores}) != len(scores):
            raise ValueError("BEV selection requires one score per candidate")
        for candidate_id, score in scores:
            require_identifier(candidate_id, "score candidate_id")
            finite_number(score, "BEV score")
        object.__setattr__(self, "scores", scores)
        walk_public_payload(self.to_dict())

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "strategy": self.strategy,
            "selected_candidate_id": self.selected_candidate_id,
            "selected_manifest_hash": self.selected_manifest_hash,
            "scores": list(self.scores),
        }


def _validate_common_denominator(
    pool: Sequence[CandidateFragmentManifest], evidence: Sequence[BEVCandidateEvidence]
) -> tuple[tuple[CandidateFragmentManifest, ...], dict[str, BEVCandidateEvidence]]:
    rows = tuple(pool)
    if not rows:
        raise ValueError("candidate pool cannot be empty")
    candidate_ids = tuple(row.candidate_id for row in rows)
    if len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError("candidate pool contains duplicate candidate IDs")
    evidence_rows = tuple(evidence)
    by_candidate = {row.candidate_id: row for row in evidence_rows}
    if len(by_candidate) != len(evidence_rows) or set(by_candidate) != set(candidate_ids):
        raise ValueError("BEV evidence must cover exactly the common candidate denominator")
    for manifest in rows:
        if by_candidate[manifest.candidate_id].context_hash != manifest.context_hash:
            raise ValueError("BEV evidence context does not match its candidate manifest")
    return rows, by_candidate


def select_mapex_style_bev_candidate(
    strategy: str,
    pool: Sequence[CandidateFragmentManifest],
    evidence: Sequence[BEVCandidateEvidence],
) -> tuple[CandidateFragmentManifest, MapExBEVSelection]:
    """Select a legal common-pool candidate without reading 3D or truth state.

    ``nearest`` minimizes the public planar path length.  ``upen`` maximizes
    the public predictor's summed occupancy variance along the path, matching
    the selection direction in the upstream control.  In both cases rejected
    candidates remain in the score ledger but cannot be selected.
    """

    if strategy not in MAPEX_BEV_STRATEGIES:
        raise ValueError(f"unsupported MapEx BEV strategy {strategy!r}")
    rows, by_candidate = _validate_common_denominator(pool, evidence)
    legal = tuple(row for row in rows if row.feasible)
    if not legal:
        raise ValueError("candidate pool has no legal candidate")
    if strategy == "nearest":
        values = {
            row.candidate_id: -by_candidate[row.candidate_id].planar_path_length_m for row in rows
        }
    else:
        values = {
            row.candidate_id: by_candidate[row.candidate_id].predicted_path_occupancy_variance
            for row in rows
        }
    selected = min(legal, key=lambda row: (-values[row.candidate_id], row.candidate_id))
    selection = MapExBEVSelection(
        strategy=strategy,
        selected_candidate_id=selected.candidate_id,
        selected_manifest_hash=selected.manifest_hash,
        scores=tuple(values.items()),
    )
    return selected, selection


__all__ = [
    "MAPEX_BEV_COUNTERFACTUAL_SCHEMA_VERSION",
    "MAPEX_BEV_STRATEGIES",
    "BEVCandidateEvidence",
    "MapExBEVSelection",
    "select_mapex_style_bev_candidate",
]
