"""Public-only high-level QD+RL contracts for the final City-Lite protocol.

This module intentionally owns only high-level route selection state.  It does
not own targets, sensing, low-level control, or Isaac execution.  Those
boundaries keep hidden evaluation data out of the QD/RL decision path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any, Callable, Mapping, Sequence


CORE_SCHEMA = "md_qd_swarm_high_level_qdr_core_v2"
REAL_ROLLOUT_SOURCE = "city_lite_final_real_execution_v1"
MACRO_DECISION_BOUNDARIES = (0, 34, 67)


class QDRCoreError(ValueError):
    """Raised when a high-level QD+RL contract would be violated."""


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256(payload: Any) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _require_sha256(value: str, *, field_name: str, allow_empty: bool = False) -> None:
    if allow_empty and value == "":
        return
    if len(value) != 64 or any(char not in "0123456789abcdef" for char in value.lower()):
        raise QDRCoreError(f"{field_name} must be a lowercase SHA-256")


def _unit_interval(value: float, *, field_name: str) -> float:
    normalized = float(value)
    if not math.isfinite(normalized) or normalized < 0.0 or normalized > 1.0:
        raise QDRCoreError(f"{field_name} must be finite and within [0, 1]")
    return normalized


_FORBIDDEN_PUBLIC_TERMS = (
    "hidden",
    "target",
    "manifest",
    "seed",
    "discovery",
    "confirmation",
    "outcome",
    "return",
    "reward",
    "evaluator",
    "runtime",
    "wall_time",
    "gpu",
)


def _assert_public_name(name: str, *, field_name: str) -> str:
    normalized = str(name).strip()
    if not normalized:
        raise QDRCoreError(f"{field_name} cannot be empty")
    lowered = normalized.lower()
    if any(term in lowered for term in _FORBIDDEN_PUBLIC_TERMS):
        raise QDRCoreError(f"{field_name} is not public: {normalized}")
    return normalized


@dataclass(frozen=True)
class PublicFeatureABI:
    """Exact public feature allowlist used by context and candidate records."""

    context_feature_names: tuple[str, ...]
    action_feature_names: tuple[str, ...]
    abi_sha256: str

    @classmethod
    def freeze(
        cls,
        *,
        context_feature_names: tuple[str, ...],
        action_feature_names: tuple[str, ...],
    ) -> "PublicFeatureABI":
        context = tuple(
            _assert_public_name(name, field_name="context feature")
            for name in context_feature_names
        )
        action = tuple(
            _assert_public_name(name, field_name="action feature")
            for name in action_feature_names
        )
        if not context or not action:
            raise QDRCoreError("public feature ABI requires context and action features")
        if len(set(context)) != len(context) or len(set(action)) != len(action):
            raise QDRCoreError("public feature ABI contains duplicate feature names")
        payload = {
            "schema": CORE_SCHEMA,
            "context_feature_names": list(context),
            "action_feature_names": list(action),
        }
        return cls(context_feature_names=context, action_feature_names=action, abi_sha256=_sha256(payload))

    def validate_context_features(self, features: Mapping[str, float]) -> None:
        self._validate_features(features, expected=self.context_feature_names, field_name="context")

    def validate_action_features(self, features: Mapping[str, float]) -> None:
        self._validate_features(features, expected=self.action_feature_names, field_name="action")

    @staticmethod
    def _validate_features(
        features: Mapping[str, float],
        *,
        expected: tuple[str, ...],
        field_name: str,
    ) -> None:
        actual = tuple(str(name) for name in features)
        if set(actual) != set(expected):
            raise QDRCoreError(
                f"{field_name} features differ from frozen ABI: expected {expected}, got {actual}"
            )
        for name, value in features.items():
            _assert_public_name(str(name), field_name=f"{field_name} feature")
            if not math.isfinite(float(value)):
                raise QDRCoreError(f"{field_name} feature {name} must be finite")


@dataclass(frozen=True)
class ResourceContract:
    """Shared resource budget for every factorial method and macro action."""

    team_size: int = 8
    update_horizon: int = 100
    macro_decision_boundaries: tuple[int, int, int] = MACRO_DECISION_BOUNDARIES
    semantic_depth_frames: int = 3

    def __post_init__(self) -> None:
        if int(self.team_size) != 8:
            raise QDRCoreError("the final protocol requires exactly eight agents")
        if int(self.update_horizon) != 100:
            raise QDRCoreError("the final protocol requires U100")
        if tuple(int(value) for value in self.macro_decision_boundaries) != MACRO_DECISION_BOUNDARIES:
            raise QDRCoreError("macro decision boundaries must be U0/U34/U67")
        if int(self.semantic_depth_frames) != 3:
            raise QDRCoreError("the final protocol requires three semantic/depth frames")

    @property
    def contract_sha256(self) -> str:
        return _sha256(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": CORE_SCHEMA,
            "team_size": int(self.team_size),
            "update_horizon": int(self.update_horizon),
            "macro_decision_boundaries": list(self.macro_decision_boundaries),
            "semantic_depth_frames": int(self.semantic_depth_frames),
        }


@dataclass(frozen=True)
class PublicContext:
    """Target-independent public state at one of the three macro decisions."""

    context_id: str
    source_sha256: str
    features: Mapping[str, float]
    decision_phase: int = 0

    def __post_init__(self) -> None:
        if not str(self.context_id).strip():
            raise QDRCoreError("context_id cannot be empty")
        _require_sha256(self.source_sha256, field_name="context source_sha256")
        if int(self.decision_phase) not in range(len(MACRO_DECISION_BOUNDARIES)):
            raise QDRCoreError("decision_phase must be 0, 1, or 2")
        for name, value in self.features.items():
            _assert_public_name(str(name), field_name="context feature")
            if not math.isfinite(float(value)):
                raise QDRCoreError(f"context feature {name} must be finite")


@dataclass(frozen=True)
class RouteCandidate:
    """A public, safety-repaired eight-agent route candidate.

    ``public_route_tokens`` are ViewPose or segment identifiers only.  The
    source adapter owns their concrete geometry and must bind it through the
    route and safety-proof hashes.
    """

    action_id: str
    route_sha256: str
    descriptor: tuple[float, float]
    descriptor_components: Mapping[str, float]
    public_action_features: Mapping[str, float]
    public_route_tokens: tuple[str, ...] = ()
    safe_route_proof_sha256: str = ""
    emitter_kind: str = "static_catalogue"
    parent_route_sha256: str = ""
    emission_request_sha256: str = ""

    def __post_init__(self) -> None:
        if not str(self.action_id).strip():
            raise QDRCoreError("action_id cannot be empty")
        _require_sha256(self.route_sha256, field_name="route_sha256")
        if len(self.descriptor) != 2:
            raise QDRCoreError("descriptor must have exactly two axes")
        for index, value in enumerate(self.descriptor):
            _unit_interval(value, field_name=f"descriptor[{index}]")
        expected_components = {
            "altitude_coverage",
            "spatial_dispersion",
            "team_nonoverlap",
            "workload_balance",
            "route_time_efficiency",
        }
        if set(self.descriptor_components) != expected_components:
            raise QDRCoreError("descriptor components differ from the frozen two-axis definition")
        components = {
            name: _unit_interval(value, field_name=f"descriptor component {name}")
            for name, value in self.descriptor_components.items()
        }
        intended = (
            0.5 * (components["altitude_coverage"] + components["spatial_dispersion"]),
            (
                components["team_nonoverlap"]
                + components["workload_balance"]
                + components["route_time_efficiency"]
            )
            / 3.0,
        )
        if any(not math.isclose(float(got), expected, abs_tol=1e-12) for got, expected in zip(self.descriptor, intended)):
            raise QDRCoreError("descriptor does not match its frozen public components")
        for name, value in self.public_action_features.items():
            _assert_public_name(str(name), field_name="action feature")
            if not math.isfinite(float(value)):
                raise QDRCoreError(f"action feature {name} must be finite")
        if self.emitter_kind not in {"static_catalogue", "archive_mutation"}:
            raise QDRCoreError("emitter_kind must be static_catalogue or archive_mutation")
        _require_sha256(self.safe_route_proof_sha256, field_name="safe_route_proof_sha256", allow_empty=True)
        if self.emitter_kind == "archive_mutation":
            if not self.public_route_tokens:
                raise QDRCoreError("archive mutation requires public route tokens")
            _require_sha256(self.safe_route_proof_sha256, field_name="safe_route_proof_sha256")
            _require_sha256(self.parent_route_sha256, field_name="parent_route_sha256")
            _require_sha256(self.emission_request_sha256, field_name="emission_request_sha256")
        elif self.parent_route_sha256 or self.emission_request_sha256:
            raise QDRCoreError("static catalogue routes cannot carry mutation provenance")

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "route_sha256": self.route_sha256,
            "descriptor": list(self.descriptor),
            "descriptor_components": dict(self.descriptor_components),
            "public_action_features": dict(self.public_action_features),
            "public_route_tokens": list(self.public_route_tokens),
            "safe_route_proof_sha256": self.safe_route_proof_sha256,
            "emitter_kind": self.emitter_kind,
            "parent_route_sha256": self.parent_route_sha256,
            "emission_request_sha256": self.emission_request_sha256,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "RouteCandidate":
        return cls(
            action_id=str(payload["action_id"]),
            route_sha256=str(payload["route_sha256"]),
            descriptor=tuple(float(value) for value in payload["descriptor"]),  # type: ignore[arg-type]
            descriptor_components={
                str(name): float(value)
                for name, value in dict(payload["descriptor_components"]).items()
            },
            public_action_features={
                str(name): float(value)
                for name, value in dict(payload["public_action_features"]).items()
            },
            public_route_tokens=tuple(str(value) for value in payload.get("public_route_tokens", ())),
            safe_route_proof_sha256=str(payload.get("safe_route_proof_sha256", "")),
            emitter_kind=str(payload.get("emitter_kind", "static_catalogue")),
            parent_route_sha256=str(payload.get("parent_route_sha256", "")),
            emission_request_sha256=str(payload.get("emission_request_sha256", "")),
        )


@dataclass(frozen=True)
class QDRVariant:
    """Orthogonal manipulation of candidate mechanism and selector."""

    variant_id: str
    qd_enabled: bool
    rl_enabled: bool

    @classmethod
    def factorial(cls) -> tuple["QDRVariant", ...]:
        return (
            cls("Q0R0", qd_enabled=False, rl_enabled=False),
            cls("Q1R0", qd_enabled=True, rl_enabled=False),
            cls("Q0R1", qd_enabled=False, rl_enabled=True),
            cls("Q1R1", qd_enabled=True, rl_enabled=True),
        )


def _descriptor_cell(descriptor: tuple[float, float], *, bins_per_axis: int) -> tuple[int, int]:
    if int(bins_per_axis) <= 1:
        raise QDRCoreError("bins_per_axis must exceed one")
    return tuple(
        min(int(bins_per_axis) - 1, int(float(value) * int(bins_per_axis)))
        for value in descriptor
    )  # type: ignore[return-value]


@dataclass(frozen=True)
class ArchiveElite:
    """One phase-specific archive elite and its historical realized quality."""

    decision_phase: int
    cell: tuple[int, int]
    candidate: RouteCandidate
    quality: float
    evidence_sha256: str
    update_count: int = 1

    def __post_init__(self) -> None:
        if int(self.decision_phase) not in range(len(MACRO_DECISION_BOUNDARIES)):
            raise QDRCoreError("archive elite decision_phase must be 0, 1, or 2")
        if len(self.cell) != 2 or any(int(value) < 0 for value in self.cell):
            raise QDRCoreError("archive elite cell is invalid")
        if not math.isfinite(float(self.quality)):
            raise QDRCoreError("archive elite quality must be finite")
        _require_sha256(self.evidence_sha256, field_name="archive elite evidence_sha256")
        if int(self.update_count) <= 0:
            raise QDRCoreError("archive elite update_count must be positive")

    @property
    def key(self) -> str:
        return f"phase{self.decision_phase}:cell{self.cell[0]}:{self.cell[1]}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "decision_phase": int(self.decision_phase),
            "cell": list(self.cell),
            "action_id": self.candidate.action_id,
            "route_sha256": self.candidate.route_sha256,
            "candidate": self.candidate.to_dict(),
            "quality": float(self.quality),
            "evidence_sha256": self.evidence_sha256,
            "update_count": int(self.update_count),
        }


class PhaseStratifiedArchive:
    """Small 2D MAP-Elites archive isolated by the public macro phase."""

    def __init__(self, *, bins_per_axis: int = 6) -> None:
        if int(bins_per_axis) != 6:
            raise QDRCoreError("the final protocol freezes a 6 x 6 archive")
        self.bins_per_axis = int(bins_per_axis)
        self._elites: dict[str, ArchiveElite] = {}

    @property
    def archive_sha256(self) -> str:
        return _sha256(
            {
                "schema": CORE_SCHEMA,
                "bins_per_axis": self.bins_per_axis,
                "elites": [self._elites[key].to_dict() for key in sorted(self._elites)],
            }
        )

    def tell(
        self,
        *,
        decision_phase: int,
        candidate: RouteCandidate,
        quality: float,
        evidence_sha256: str,
    ) -> tuple[bool, ArchiveElite]:
        cell = _descriptor_cell(candidate.descriptor, bins_per_axis=self.bins_per_axis)
        incoming = ArchiveElite(
            decision_phase=int(decision_phase),
            cell=cell,
            candidate=candidate,
            quality=float(quality),
            evidence_sha256=evidence_sha256,
        )
        current = self._elites.get(incoming.key)
        if current is not None and float(current.quality) > float(incoming.quality):
            return False, current
        if current is not None and math.isclose(float(current.quality), float(incoming.quality), abs_tol=1e-12):
            if current.candidate.route_sha256 <= incoming.candidate.route_sha256:
                return False, current
        update_count = 1 if current is None else current.update_count + 1
        stored = ArchiveElite(
            decision_phase=incoming.decision_phase,
            cell=incoming.cell,
            candidate=incoming.candidate,
            quality=incoming.quality,
            evidence_sha256=incoming.evidence_sha256,
            update_count=update_count,
        )
        self._elites[stored.key] = stored
        return True, stored

    def elites_for_phase(self, decision_phase: int) -> tuple[ArchiveElite, ...]:
        phase = int(decision_phase)
        return tuple(
            sorted(
                (elite for elite in self._elites.values() if elite.decision_phase == phase),
                key=lambda elite: (-elite.quality, elite.candidate.route_sha256),
            )
        )

    def known_route_hashes(self) -> frozenset[str]:
        return frozenset(elite.candidate.route_sha256 for elite in self._elites.values())

    def export_state(self) -> list[dict[str, Any]]:
        return [self._elites[key].to_dict() for key in sorted(self._elites)]

    @classmethod
    def from_state(
        cls,
        *,
        bins_per_axis: int,
        payload: Sequence[Mapping[str, Any]],
    ) -> "PhaseStratifiedArchive":
        archive = cls(bins_per_axis=bins_per_axis)
        for row in payload:
            elite = ArchiveElite(
                decision_phase=int(row["decision_phase"]),
                cell=tuple(int(value) for value in row["cell"]),  # type: ignore[arg-type]
                candidate=RouteCandidate.from_dict(dict(row["candidate"])),
                quality=float(row["quality"]),
                evidence_sha256=str(row["evidence_sha256"]),
                update_count=int(row["update_count"]),
            )
            if elite.cell != _descriptor_cell(
                elite.candidate.descriptor, bins_per_axis=archive.bins_per_axis
            ):
                raise QDRCoreError("checkpoint archive cell does not match elite descriptor")
            if elite.key in archive._elites:
                raise QDRCoreError("checkpoint archive contains duplicate phase/cell elite")
            archive._elites[elite.key] = elite
        return archive


@dataclass(frozen=True)
class RouteEmissionRequest:
    """Public mutation request submitted to the external safety-repair adapter."""

    decision_phase: int
    parent_route_sha256: str
    parent_route_tokens: tuple[str, ...]
    mutation_kind: str
    mutation_index: int
    request_sha256: str

    @classmethod
    def create(
        cls,
        *,
        decision_phase: int,
        parent: RouteCandidate,
        mutation_kind: str,
        mutation_index: int,
    ) -> "RouteEmissionRequest":
        if parent.emitter_kind not in {"static_catalogue", "archive_mutation"}:
            raise QDRCoreError("route emitter parent has invalid provenance")
        if not parent.public_route_tokens:
            raise QDRCoreError("route emitter parent lacks public ViewPose tokens")
        phase = int(decision_phase)
        if phase not in range(len(MACRO_DECISION_BOUNDARIES)):
            raise QDRCoreError("route emission phase must be 0, 1, or 2")
        if mutation_kind not in {"swap_viewposes", "replace_viewpose"}:
            raise QDRCoreError("route emission mutation kind is not public or supported")
        payload = {
            "schema": CORE_SCHEMA,
            "decision_phase": phase,
            "parent_route_sha256": parent.route_sha256,
            "parent_route_tokens": list(parent.public_route_tokens),
            "mutation_kind": mutation_kind,
            "mutation_index": int(mutation_index),
        }
        return cls(
            decision_phase=phase,
            parent_route_sha256=parent.route_sha256,
            parent_route_tokens=parent.public_route_tokens,
            mutation_kind=mutation_kind,
            mutation_index=int(mutation_index),
            request_sha256=_sha256(payload),
        )


SafetyRepairCallback = Callable[[RouteEmissionRequest], RouteCandidate]


class PublicRouteEmitter:
    """Archive-driven route mutation with caller-owned public safety repair.

    The emitter cannot invent geometry, execute a route, or inspect an
    evaluator.  It only derives a public token mutation request from an elite.
    The adapter must repair the request against frozen geometry and U100 before
    returning an executable candidate.
    """

    def __init__(self, archive: PhaseStratifiedArchive) -> None:
        self.archive = archive
        self._request_counter = 0

    def request(self, *, decision_phase: int) -> RouteEmissionRequest:
        elites = self.archive.elites_for_phase(decision_phase)
        if not elites:
            raise QDRCoreError("cannot emit a route without a phase-specific archive elite")
        parent = elites[self._request_counter % len(elites)].candidate
        mutation_kind = "swap_viewposes" if len(parent.public_route_tokens) > 1 else "replace_viewpose"
        request = RouteEmissionRequest.create(
            decision_phase=decision_phase,
            parent=parent,
            mutation_kind=mutation_kind,
            mutation_index=self._request_counter,
        )
        self._request_counter += 1
        return request

    def emit(
        self,
        *,
        request: RouteEmissionRequest,
        repair_callback: SafetyRepairCallback,
        known_route_hashes: Sequence[str],
    ) -> RouteCandidate:
        candidate = repair_callback(request)
        if candidate.emitter_kind != "archive_mutation":
            raise QDRCoreError("safety repair must identify archive_mutation provenance")
        if candidate.parent_route_sha256 != request.parent_route_sha256:
            raise QDRCoreError("emitted route parent provenance does not match request")
        if candidate.emission_request_sha256 != request.request_sha256:
            raise QDRCoreError("emitted route request provenance does not match request")
        if candidate.route_sha256 in set(known_route_hashes):
            raise QDRCoreError("emitted route hash is not novel")
        return candidate


@dataclass(frozen=True)
class AskDecision:
    """One high-level selection at U0, U34, or U67."""

    decision_id: str
    generation: int
    variant_id: str
    decision_phase: int
    selected_action_id: str
    selected_route_sha256: str
    slate_action_ids: tuple[str, ...]
    slate_route_sha256s: tuple[str, ...]
    slate_sha256: str
    action_probabilities: Mapping[str, float]
    archive_sha256_before: str
    resource_contract_sha256: str
    emitted_route_required: bool


@dataclass(frozen=True)
class RealRolloutEvidence:
    """One realized macro segment, accepted only after real execution closes."""

    decision_id: str
    decision_phase: int
    action_id: str
    selected_route_sha256: str
    executed_route_sha256: str
    route_lineage_sha256: str
    artifact_sha256: str
    source_contract: str
    execution_segment_complete: bool
    execution_valid: bool
    scientific_eligibility: bool
    incremental_normalized_confirmed_auc: float
    realized_descriptor: tuple[float, float]
    realized_descriptor_trace_sha256: str
    admission_sha256: str

    def __post_init__(self) -> None:
        if int(self.decision_phase) not in range(len(MACRO_DECISION_BOUNDARIES)):
            raise QDRCoreError("rollout evidence decision_phase must be 0, 1, or 2")
        if not str(self.decision_id).strip() or not str(self.action_id).strip():
            raise QDRCoreError("rollout evidence must bind a decision and action")
        for field_name, value in (
            ("selected_route_sha256", self.selected_route_sha256),
            ("executed_route_sha256", self.executed_route_sha256),
            ("route_lineage_sha256", self.route_lineage_sha256),
            ("artifact_sha256", self.artifact_sha256),
            ("realized_descriptor_trace_sha256", self.realized_descriptor_trace_sha256),
            ("admission_sha256", self.admission_sha256),
        ):
            _require_sha256(value, field_name=field_name)
        if len(self.realized_descriptor) != 2:
            raise QDRCoreError("realized descriptor must have exactly two axes")
        for index, value in enumerate(self.realized_descriptor):
            _unit_interval(value, field_name=f"realized_descriptor[{index}]")
        if not math.isfinite(float(self.incremental_normalized_confirmed_auc)):
            raise QDRCoreError("incremental normalized confirmed AUC must be finite")


@dataclass(frozen=True)
class TellReceipt:
    decision_id: str
    actor_updated: bool
    critic_updated: bool
    archive_updated: bool
    generation_after: int
    actor_sha256_before: str
    actor_sha256_after: str
    archive_sha256_before: str
    archive_sha256_after: str
    advantage: float | None


@dataclass(frozen=True)
class _PendingDecision:
    decision: AskDecision
    variant: QDRVariant
    context: PublicContext
    selected_candidate: RouteCandidate
    slate: tuple[RouteCandidate, ...]


class CoupledQDRCore:
    """Small, persistent high-level QD+RL loop over public route candidates.

    The value baseline is deliberately named *team-level public* rather than
    centralized: it consumes only the caller's public fleet-state summary.
    """

    def __init__(
        self,
        *,
        feature_abi: PublicFeatureABI,
        resource_contract: ResourceContract,
        bins_per_axis: int = 6,
        slate_size: int = 4,
        seed: int = 0,
        actor_learning_rate: float = 0.08,
        critic_learning_rate: float = 0.10,
    ) -> None:
        if int(slate_size) < 2:
            raise QDRCoreError("slate_size must be at least two for a route choice")
        if float(actor_learning_rate) <= 0.0 or float(critic_learning_rate) <= 0.0:
            raise QDRCoreError("actor and critic learning rates must be positive")
        self.feature_abi = feature_abi
        self.resource_contract = resource_contract
        self.archive = PhaseStratifiedArchive(bins_per_axis=bins_per_axis)
        self.emitter = PublicRouteEmitter(self.archive)
        self.slate_size = int(slate_size)
        self.seed = int(seed)
        self.actor_learning_rate = float(actor_learning_rate)
        self.critic_learning_rate = float(critic_learning_rate)
        self._rng = random.Random(self.seed)
        self._actor_weights: dict[str, float] = {}
        self._critic_weights: dict[str, float] = {}
        self._critic_bias = 0.0
        self._decision_counter = 0
        self.generation = 0
        self.pending: dict[str, _PendingDecision] = {}
        self._emitted_by_phase: dict[int, list[RouteCandidate]] = {
            phase: [] for phase in range(len(MACRO_DECISION_BOUNDARIES))
        }

    @property
    def actor_sha256(self) -> str:
        return _sha256({"schema": CORE_SCHEMA, "weights": self._actor_weights})

    @property
    def critic_sha256(self) -> str:
        return _sha256(
            {
                "schema": CORE_SCHEMA,
                "weights": self._critic_weights,
                "bias": self._critic_bias,
            }
        )

    @property
    def archive_sha256(self) -> str:
        return self.archive.archive_sha256

    def _validate_candidates(self, candidates: Sequence[RouteCandidate]) -> tuple[RouteCandidate, ...]:
        rows = tuple(candidates)
        if len(rows) < self.slate_size:
            raise QDRCoreError("candidate catalogue is smaller than the frozen slate size")
        if len({candidate.action_id for candidate in rows}) != len(rows):
            raise QDRCoreError("candidate catalogue has duplicate action IDs")
        if len({candidate.route_sha256 for candidate in rows}) != len(rows):
            raise QDRCoreError("candidate catalogue has duplicate route hashes")
        for candidate in rows:
            self.feature_abi.validate_action_features(candidate.public_action_features)
        return rows

    def _public_scorer(self, candidate: RouteCandidate) -> float:
        action_mean = sum(float(value) for value in candidate.public_action_features.values())
        action_mean /= float(len(candidate.public_action_features))
        return action_mean + 0.1 * sum(float(value) for value in candidate.descriptor)

    def _static_slate(self, candidates: Sequence[RouteCandidate]) -> tuple[RouteCandidate, ...]:
        return tuple(sorted(candidates, key=lambda row: (row.action_id, row.route_sha256))[: self.slate_size])

    def _qd_slate(
        self,
        *,
        context: PublicContext,
        candidates: Sequence[RouteCandidate],
    ) -> tuple[RouteCandidate, ...]:
        by_route: dict[str, RouteCandidate] = {candidate.route_sha256: candidate for candidate in candidates}
        phase_elites = self.archive.elites_for_phase(context.decision_phase)
        for elite in phase_elites:
            by_route[elite.candidate.route_sha256] = elite.candidate
        for candidate in self._emitted_by_phase[context.decision_phase]:
            by_route[candidate.route_sha256] = candidate
        quality_by_route = {
            elite.candidate.route_sha256: elite.quality for elite in phase_elites
        }
        ranked = sorted(
            by_route.values(),
            key=lambda candidate: (
                -quality_by_route.get(candidate.route_sha256, float("-inf")),
                -self._public_scorer(candidate),
                candidate.route_sha256,
            ),
        )
        return tuple(ranked[: self.slate_size])

    def _actor_features(
        self,
        *,
        context: PublicContext,
        candidate: RouteCandidate,
    ) -> dict[str, float]:
        features = {
            **{f"context:{name}": float(context.features[name]) for name in self.feature_abi.context_feature_names},
            **{
                f"action:{name}": float(candidate.public_action_features[name])
                for name in self.feature_abi.action_feature_names
            },
            "descriptor:spatial_3d_coverage": float(candidate.descriptor[0]),
            "descriptor:team_efficiency": float(candidate.descriptor[1]),
            "context:decision_phase": float(context.decision_phase) / 2.0,
        }
        return features

    @staticmethod
    def _softmax(scores: Sequence[float]) -> tuple[float, ...]:
        pivot = max(scores)
        weights = [math.exp(value - pivot) for value in scores]
        total = sum(weights)
        return tuple(value / total for value in weights)

    def _actor_distribution(
        self,
        *,
        context: PublicContext,
        slate: Sequence[RouteCandidate],
    ) -> tuple[float, ...]:
        scores = []
        for candidate in slate:
            features = self._actor_features(context=context, candidate=candidate)
            learned = sum(self._actor_weights.get(name, 0.0) * value for name, value in features.items())
            scores.append(learned + 0.001 * self._public_scorer(candidate))
        return self._softmax(scores)

    def ask(
        self,
        *,
        context: PublicContext,
        candidates: Sequence[RouteCandidate],
        variant: QDRVariant,
        fixed_action_id: str | None = None,
        deterministic: bool = False,
        require_emitted_execution: bool = False,
    ) -> AskDecision:
        self.feature_abi.validate_context_features(context.features)
        rows = self._validate_candidates(candidates)
        if fixed_action_id is not None and fixed_action_id not in {row.action_id for row in rows}:
            raise QDRCoreError("fixed_action_id is absent from the public catalogue")
        slate = self._qd_slate(context=context, candidates=rows) if variant.qd_enabled else self._static_slate(rows)
        if require_emitted_execution:
            if not variant.qd_enabled:
                raise QDRCoreError("only QD-enabled variants can require emitted-route execution")
            slate = tuple(
                sorted(
                    self._emitted_by_phase[context.decision_phase],
                    key=lambda row: (row.action_id, row.route_sha256),
                )[: self.slate_size]
            )
            if not slate:
                raise QDRCoreError("no public emitted route is available for required execution")
        if variant.rl_enabled:
            probabilities = self._actor_distribution(context=context, slate=slate)
            if deterministic:
                selected_index = max(
                    range(len(slate)),
                    key=lambda index: (probabilities[index], slate[index].route_sha256),
                )
            else:
                draw = self._rng.random()
                selected_index = 0
                cumulative = 0.0
                for index, probability in enumerate(probabilities):
                    cumulative += probability
                    if draw <= cumulative:
                        selected_index = index
                        break
        else:
            selected_index = max(
                range(len(slate)),
                key=lambda index: (self._public_scorer(slate[index]), slate[index].route_sha256),
            )
            probabilities = tuple(
                1.0 if index == selected_index else 0.0 for index in range(len(slate))
            )
        selected = slate[selected_index]
        slate_sha256 = _sha256(
            {
                "decision_phase": context.decision_phase,
                "routes": [row.route_sha256 for row in slate],
            }
        )
        decision_id = _sha256(
            {
                "generation": self.generation,
                "counter": self._decision_counter,
                "context_id": context.context_id,
                "phase": context.decision_phase,
                "variant": variant.variant_id,
                "slate_sha256": slate_sha256,
            }
        )
        self._decision_counter += 1
        decision = AskDecision(
            decision_id=decision_id,
            generation=self.generation,
            variant_id=variant.variant_id,
            decision_phase=context.decision_phase,
            selected_action_id=selected.action_id,
            selected_route_sha256=selected.route_sha256,
            slate_action_ids=tuple(row.action_id for row in slate),
            slate_route_sha256s=tuple(row.route_sha256 for row in slate),
            slate_sha256=slate_sha256,
            action_probabilities={row.action_id: probability for row, probability in zip(slate, probabilities)},
            archive_sha256_before=self.archive_sha256,
            resource_contract_sha256=self.resource_contract.contract_sha256,
            emitted_route_required=bool(require_emitted_execution),
        )
        self.pending[decision_id] = _PendingDecision(
            decision=decision,
            variant=variant,
            context=context,
            selected_candidate=selected,
            slate=slate,
        )
        return decision

    def _public_value(self, context: PublicContext) -> float:
        features = {f"context:{name}": float(context.features[name]) for name in self.feature_abi.context_feature_names}
        features["context:decision_phase"] = float(context.decision_phase) / 2.0
        return self._critic_bias + sum(
            self._critic_weights.get(name, 0.0) * value for name, value in features.items()
        )

    def _update_actor_critic(self, pending: _PendingDecision, reward: float) -> float:
        context = pending.context
        value_before = self._public_value(context)
        advantage = float(reward) - value_before
        critic_features = {
            f"context:{name}": float(context.features[name])
            for name in self.feature_abi.context_feature_names
        }
        critic_features["context:decision_phase"] = float(context.decision_phase) / 2.0
        for name, feature_value in critic_features.items():
            self._critic_weights[name] = self._critic_weights.get(name, 0.0) + (
                self.critic_learning_rate * advantage * feature_value
            )
        self._critic_bias += self.critic_learning_rate * advantage
        probabilities = self._actor_distribution(context=context, slate=pending.slate)
        expected: dict[str, float] = {}
        for candidate, probability in zip(pending.slate, probabilities):
            for name, feature_value in self._actor_features(context=context, candidate=candidate).items():
                expected[name] = expected.get(name, 0.0) + probability * feature_value
        selected = self._actor_features(context=context, candidate=pending.selected_candidate)
        for name in set(expected) | set(selected):
            gradient = selected.get(name, 0.0) - expected.get(name, 0.0)
            self._actor_weights[name] = self._actor_weights.get(name, 0.0) + (
                self.actor_learning_rate * advantage * gradient
            )
        return advantage

    def tell(self, evidence: RealRolloutEvidence) -> TellReceipt:
        pending = self.pending.get(evidence.decision_id)
        if pending is None:
            raise QDRCoreError("rollout evidence is not bound to an outstanding ask")
        decision = pending.decision
        if evidence.source_contract != REAL_ROLLOUT_SOURCE:
            raise QDRCoreError("rollout evidence source is not the final real-execution contract")
        if not (
            evidence.execution_segment_complete
            and evidence.execution_valid
            and evidence.scientific_eligibility
        ):
            raise QDRCoreError("rollout evidence is not execution-valid scientific evidence")
        if evidence.decision_phase != decision.decision_phase:
            raise QDRCoreError("rollout evidence phase does not match its ask")
        if evidence.action_id != decision.selected_action_id:
            raise QDRCoreError("rollout evidence action does not match its ask")
        if evidence.selected_route_sha256 != decision.selected_route_sha256:
            raise QDRCoreError("rollout evidence selected route does not match its ask")
        if evidence.executed_route_sha256 != decision.selected_route_sha256:
            raise QDRCoreError("executed route differs from the selected route")
        if decision.emitted_route_required and pending.selected_candidate.emitter_kind != "archive_mutation":
            raise QDRCoreError("required emitted-route decision did not retain emitted provenance")
        actor_before = self.actor_sha256
        archive_before = self.archive_sha256
        actor_updated = False
        critic_updated = False
        archive_updated = False
        advantage: float | None = None
        reward = float(evidence.incremental_normalized_confirmed_auc)
        if pending.variant.rl_enabled:
            advantage = self._update_actor_critic(pending, reward)
            actor_updated = self.actor_sha256 != actor_before
            critic_updated = True
        if pending.variant.qd_enabled:
            archive_updated, _elite = self.archive.tell(
                decision_phase=decision.decision_phase,
                candidate=pending.selected_candidate,
                quality=reward,
                evidence_sha256=evidence.artifact_sha256,
            )
            self.generation += 1
        del self.pending[evidence.decision_id]
        return TellReceipt(
            decision_id=evidence.decision_id,
            actor_updated=actor_updated,
            critic_updated=critic_updated,
            archive_updated=archive_updated,
            generation_after=self.generation,
            actor_sha256_before=actor_before,
            actor_sha256_after=self.actor_sha256,
            archive_sha256_before=archive_before,
            archive_sha256_after=self.archive_sha256,
            advantage=advantage,
        )

    def emit_from_archive(
        self,
        *,
        decision_phase: int,
        repair_callback: SafetyRepairCallback,
        known_route_hashes: Sequence[str],
    ) -> RouteCandidate:
        known = set(known_route_hashes)
        known.update(self.archive.known_route_hashes())
        known.update(
            candidate.route_sha256
            for rows in self._emitted_by_phase.values()
            for candidate in rows
        )
        request = self.emitter.request(decision_phase=decision_phase)
        candidate = self.emitter.emit(
            request=request,
            repair_callback=repair_callback,
            known_route_hashes=tuple(sorted(known)),
        )
        self.feature_abi.validate_action_features(candidate.public_action_features)
        self._emitted_by_phase[int(decision_phase)].append(candidate)
        return candidate

    def save_checkpoint(self, path: Path) -> Path:
        if self.pending:
            raise QDRCoreError("checkpoint requires no outstanding ask")
        payload = {
            "schema": CORE_SCHEMA,
            "feature_abi": {
                "context_feature_names": list(self.feature_abi.context_feature_names),
                "action_feature_names": list(self.feature_abi.action_feature_names),
                "abi_sha256": self.feature_abi.abi_sha256,
            },
            "resource_contract": self.resource_contract.to_dict(),
            "bins_per_axis": self.archive.bins_per_axis,
            "slate_size": self.slate_size,
            "seed": self.seed,
            "actor_learning_rate": self.actor_learning_rate,
            "critic_learning_rate": self.critic_learning_rate,
            "actor_weights": self._actor_weights,
            "critic_weights": self._critic_weights,
            "critic_bias": self._critic_bias,
            "decision_counter": self._decision_counter,
            "generation": self.generation,
            "archive": self.archive.export_state(),
            "emitted_by_phase": {
                str(phase): [candidate.to_dict() for candidate in rows]
                for phase, rows in self._emitted_by_phase.items()
            },
            "emitter_request_counter": self.emitter._request_counter,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load_checkpoint(cls, path: Path) -> "CoupledQDRCore":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema") != CORE_SCHEMA:
            raise QDRCoreError("checkpoint schema does not match the final core")
        abi_payload = dict(payload["feature_abi"])
        abi = PublicFeatureABI.freeze(
            context_feature_names=tuple(abi_payload["context_feature_names"]),
            action_feature_names=tuple(abi_payload["action_feature_names"]),
        )
        if abi.abi_sha256 != abi_payload.get("abi_sha256"):
            raise QDRCoreError("checkpoint public feature ABI hash is invalid")
        resource_payload = dict(payload["resource_contract"])
        resource = ResourceContract(
            team_size=int(resource_payload["team_size"]),
            update_horizon=int(resource_payload["update_horizon"]),
            macro_decision_boundaries=tuple(resource_payload["macro_decision_boundaries"]),
            semantic_depth_frames=int(resource_payload["semantic_depth_frames"]),
        )
        core = cls(
            feature_abi=abi,
            resource_contract=resource,
            bins_per_axis=int(payload["bins_per_axis"]),
            slate_size=int(payload["slate_size"]),
            seed=int(payload["seed"]),
            actor_learning_rate=float(payload["actor_learning_rate"]),
            critic_learning_rate=float(payload["critic_learning_rate"]),
        )
        core._actor_weights = {str(name): float(value) for name, value in dict(payload["actor_weights"]).items()}
        core._critic_weights = {str(name): float(value) for name, value in dict(payload["critic_weights"]).items()}
        core._critic_bias = float(payload["critic_bias"])
        core._decision_counter = int(payload["decision_counter"])
        core.generation = int(payload["generation"])
        core.archive = PhaseStratifiedArchive.from_state(
            bins_per_axis=int(payload["bins_per_axis"]),
            payload=tuple(dict(row) for row in payload["archive"]),
        )
        core.emitter = PublicRouteEmitter(core.archive)
        core.emitter._request_counter = int(payload.get("emitter_request_counter", 0))
        for phase_text, rows in dict(payload["emitted_by_phase"]).items():
            phase = int(phase_text)
            if phase not in core._emitted_by_phase:
                raise QDRCoreError("checkpoint emitted route phase is invalid")
            core._emitted_by_phase[phase] = [
                RouteCandidate.from_dict(dict(row)) for row in rows
            ]
        return core


@dataclass(frozen=True)
class DescriptorCatalogueAudit:
    candidate_count: int
    axis_spans: tuple[float, float]
    occupied_cells: tuple[tuple[int, int], ...]
    pearson_correlation: float
    high_correlation: bool
    passed: bool


def audit_route_descriptor_catalogue(
    candidates: Sequence[RouteCandidate],
    *,
    bins_per_axis: int = 6,
    correlation_limit: float = 0.85,
) -> DescriptorCatalogueAudit:
    """Audit the compact two-axis descriptor before any physical training."""

    rows = tuple(candidates)
    if not 12 <= len(rows) <= 24:
        raise QDRCoreError("descriptor audit requires 12-24 public routes")
    if not 0.0 < float(correlation_limit) < 1.0:
        raise QDRCoreError("descriptor correlation limit must be within (0, 1)")
    axis_x = [float(candidate.descriptor[0]) for candidate in rows]
    axis_y = [float(candidate.descriptor[1]) for candidate in rows]
    mean_x = sum(axis_x) / len(axis_x)
    mean_y = sum(axis_y) / len(axis_y)
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in zip(axis_x, axis_y))
    denom_x = math.sqrt(sum((x - mean_x) ** 2 for x in axis_x))
    denom_y = math.sqrt(sum((y - mean_y) ** 2 for y in axis_y))
    correlation = 1.0 if denom_x == 0.0 or denom_y == 0.0 else numerator / (denom_x * denom_y)
    occupied = tuple(
        sorted({_descriptor_cell(candidate.descriptor, bins_per_axis=bins_per_axis) for candidate in rows})
    )
    spans = (max(axis_x) - min(axis_x), max(axis_y) - min(axis_y))
    high_correlation = abs(correlation) > float(correlation_limit)
    passed = bool(
        spans[0] > 0.0
        and spans[1] > 0.0
        and len(occupied) >= 4
        and not high_correlation
    )
    return DescriptorCatalogueAudit(
        candidate_count=len(rows),
        axis_spans=spans,
        occupied_cells=occupied,
        pearson_correlation=correlation,
        high_correlation=high_correlation,
        passed=passed,
    )


@dataclass(frozen=True)
class DescriptorExecutionRecord:
    """Short-run evidence that route behavior survived planner/guard execution."""

    route_sha256: str
    executed_route_sha256: str
    realized_descriptor: tuple[float, float]
    realized_descriptor_trace_sha256: str
    planner_guard_trace_sha256: str
    execution_valid: bool

    def __post_init__(self) -> None:
        for field_name, value in (
            ("route_sha256", self.route_sha256),
            ("executed_route_sha256", self.executed_route_sha256),
            ("realized_descriptor_trace_sha256", self.realized_descriptor_trace_sha256),
            ("planner_guard_trace_sha256", self.planner_guard_trace_sha256),
        ):
            _require_sha256(value, field_name=field_name)
        if len(self.realized_descriptor) != 2:
            raise QDRCoreError("descriptor execution record must contain two realized axes")
        for index, value in enumerate(self.realized_descriptor):
            _unit_interval(value, field_name=f"realized descriptor[{index}]")


@dataclass(frozen=True)
class DescriptorExecutionAudit:
    record_count: int
    distinct_realized_descriptor_traces: int
    passed: bool


def audit_descriptor_execution(
    *,
    candidates: Sequence[RouteCandidate],
    records: Sequence[DescriptorExecutionRecord],
) -> DescriptorExecutionAudit:
    """Require intended descriptor -> route -> executed route continuity."""

    catalogue = {candidate.route_sha256: candidate for candidate in candidates}
    rows = tuple(records)
    if len(rows) < 4:
        raise QDRCoreError("descriptor execution audit requires four cross-cell records")
    seen_cells: set[tuple[int, int]] = set()
    trace_hashes: set[str] = set()
    for record in rows:
        candidate = catalogue.get(record.route_sha256)
        if candidate is None:
            raise QDRCoreError("descriptor execution route is absent from the audited catalogue")
        if not record.execution_valid:
            raise QDRCoreError("descriptor execution record is not execution-valid")
        if record.executed_route_sha256 != record.route_sha256:
            raise QDRCoreError("planner or guard flattened a descriptor route into another route")
        seen_cells.add(_descriptor_cell(candidate.descriptor, bins_per_axis=6))
        trace_hashes.add(record.realized_descriptor_trace_sha256)
    passed = len(seen_cells) >= 4 and len(trace_hashes) >= 4
    return DescriptorExecutionAudit(
        record_count=len(rows),
        distinct_realized_descriptor_traces=len(trace_hashes),
        passed=passed,
    )


@dataclass(frozen=True)
class CandidateHeadroomRecord:
    """Real retired-manifest pilot record used only to decide whether to train."""

    action_id: str
    route_sha256: str
    executed_route_sha256: str
    route_lineage_sha256: str
    artifact_sha256: str
    artifact_class: str
    source_contract: str
    execution_valid: bool
    candidate_return: float
    deterministic_public_scorer_return: float

    def __post_init__(self) -> None:
        if self.artifact_class not in {"headroom_pilot_real", "formal_training_real"}:
            raise QDRCoreError("headroom record is not a real pilot or formal-training artifact")
        if self.source_contract != REAL_ROLLOUT_SOURCE:
            raise QDRCoreError("headroom record source is not the final real-execution contract")
        for field_name, value in (
            ("route_sha256", self.route_sha256),
            ("executed_route_sha256", self.executed_route_sha256),
            ("route_lineage_sha256", self.route_lineage_sha256),
            ("artifact_sha256", self.artifact_sha256),
        ):
            _require_sha256(value, field_name=field_name)
        if not math.isfinite(float(self.candidate_return)) or not math.isfinite(
            float(self.deterministic_public_scorer_return)
        ):
            raise QDRCoreError("headroom returns must be finite")


@dataclass(frozen=True)
class CandidateHeadroomAdmission:
    record_count: int
    distinct_nonzero_returns: int
    candidate_beats_scorer: bool
    distinct_route_lineages: int
    passed: bool


def admit_candidate_headroom(
    records: Sequence[CandidateHeadroomRecord],
) -> CandidateHeadroomAdmission:
    """Admit training only when real pilots show CandidateSet headroom."""

    rows = tuple(records)
    if not 4 <= len(rows) <= 6:
        raise QDRCoreError("candidate headroom gate requires four to six real pilot records")
    if any(not record.execution_valid for record in rows):
        raise QDRCoreError("candidate headroom gate received an execution-invalid record")
    if any(record.executed_route_sha256 != record.route_sha256 for record in rows):
        raise QDRCoreError("candidate headroom gate received a route-substituted record")
    nonzero = {round(float(record.candidate_return), 12) for record in rows if float(record.candidate_return) != 0.0}
    beats_scorer = any(
        float(record.candidate_return) > float(record.deterministic_public_scorer_return)
        for record in rows
    )
    lineages = {record.route_lineage_sha256 for record in rows}
    passed = len(nonzero) >= 2 and beats_scorer and len(lineages) >= 2
    return CandidateHeadroomAdmission(
        record_count=len(rows),
        distinct_nonzero_returns=len(nonzero),
        candidate_beats_scorer=beats_scorer,
        distinct_route_lineages=len(lineages),
        passed=passed,
    )
