"""Evidence-gated benchmark qualification and two-of-three selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from aerocity_method.contracts.io import finite_number, require_identifier

QUALIFICATION_SCHEMA_VERSION = "benchmark-qualification-v4"
REPRODUCTION_STATES = frozenset({"passed", "failed", "not_run", "not_deployed"})
ADAPTER_STATES = frozenset({"passed", "partial", "not_run", "not_deployed"})
LEAKAGE_STATES = frozenset({"passed", "failed", "not_run"})
LICENSE_STATES = frozenset({"clear", "restricted", "unresolved"})


@dataclass(frozen=True, slots=True)
class QualificationCriterion:
    name: str
    weight: float

    def __post_init__(self) -> None:
        require_identifier(self.name, "criterion name")
        weight = finite_number(self.weight, f"weight.{self.name}")
        if weight <= 0.0:
            raise ValueError("qualification criterion weight must be positive")
        object.__setattr__(self, "weight", weight)


@dataclass(frozen=True, slots=True)
class BenchmarkQualificationProtocol:
    criteria: tuple[QualificationCriterion, ...]
    required_spatial_dimension: int = 3
    expected_candidates: int = 3
    selection_count: int = 2
    minimum_scenarios: int = 2
    minimum_score: float = 0.0
    maximum_score: float = 5.0
    schema_version: str = QUALIFICATION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != QUALIFICATION_SCHEMA_VERSION:
            raise ValueError("benchmark qualification schema version mismatch")
        names = [criterion.name for criterion in self.criteria]
        if not names or len(names) != len(set(names)):
            raise ValueError("qualification criteria must be non-empty and unique")
        if self.expected_candidates < 2:
            raise ValueError("expected_candidates must be at least two")
        if not 1 <= self.selection_count < self.expected_candidates:
            raise ValueError("selection_count must be smaller than expected_candidates")
        if self.minimum_scenarios < 1:
            raise ValueError("minimum_scenarios must be positive")
        if self.required_spatial_dimension != 3:
            raise ValueError("final benchmark qualification is restricted to native 3D tasks")
        score_min = finite_number(self.minimum_score, "minimum_score")
        score_max = finite_number(self.maximum_score, "maximum_score")
        if score_max <= score_min:
            raise ValueError("maximum_score must exceed minimum_score")
        object.__setattr__(self, "minimum_score", score_min)
        object.__setattr__(self, "maximum_score", score_max)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> BenchmarkQualificationProtocol:
        return cls(
            criteria=tuple(
                QualificationCriterion(str(row["name"]), float(row["weight"]))
                for row in payload.get("criteria", ())
            ),
            required_spatial_dimension=int(payload.get("required_spatial_dimension", 0)),
            expected_candidates=int(payload.get("expected_candidates", 3)),
            selection_count=int(payload.get("selection_count", 2)),
            minimum_scenarios=int(payload.get("minimum_scenarios", 2)),
            minimum_score=float(payload.get("minimum_score", 0.0)),
            maximum_score=float(payload.get("maximum_score", 5.0)),
            schema_version=str(payload.get("schema_version", "")),
        )


@dataclass(frozen=True, slots=True)
class BenchmarkCandidateEvidence:
    benchmark_id: str
    spatial_dimension: int
    scores: tuple[tuple[str, float], ...]
    score_justifications: tuple[tuple[str, str], ...]
    source_locked: bool
    license_status: str
    license_audit_attempted: bool
    reproduction_status: str
    reproduction_attempted: bool
    adapter_status: str
    anti_leakage_status: str
    scenario_count: int
    evidence_artifacts: tuple[str, ...]
    claim_limit: str

    def __post_init__(self) -> None:
        require_identifier(self.benchmark_id, "benchmark_id")
        if self.spatial_dimension not in (2, 3):
            raise ValueError("benchmark spatial_dimension must be two or three")
        if self.license_status not in LICENSE_STATES:
            raise ValueError("invalid license status")
        if self.reproduction_status not in REPRODUCTION_STATES:
            raise ValueError("invalid reproduction status")
        if self.adapter_status not in ADAPTER_STATES:
            raise ValueError("invalid adapter status")
        if self.anti_leakage_status not in LEAKAGE_STATES:
            raise ValueError("invalid anti-leakage status")
        for name in ("source_locked", "license_audit_attempted", "reproduction_attempted"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be boolean")
        if (
            self.reproduction_status not in {"not_run", "not_deployed"}
            and not self.reproduction_attempted
        ):
            raise ValueError("a reproduction result requires an attempted run")
        if not isinstance(self.scenario_count, int) or self.scenario_count < 0:
            raise ValueError("scenario_count must be a non-negative integer")
        names: set[str] = set()
        normalized: list[tuple[str, float]] = []
        for name, raw_score in self.scores:
            require_identifier(name, "score criterion")
            if name in names:
                raise ValueError("candidate score criteria must be unique")
            names.add(name)
            normalized.append((name, finite_number(raw_score, f"score.{name}")))
        object.__setattr__(self, "scores", tuple(sorted(normalized)))
        justifications: list[tuple[str, str]] = []
        justification_names: set[str] = set()
        for name, raw_text in self.score_justifications:
            require_identifier(name, "score justification criterion")
            text = raw_text.strip()
            if name in justification_names or not text:
                raise ValueError("score justifications must be unique and non-empty")
            justification_names.add(name)
            justifications.append((name, text))
        if justification_names != names:
            raise ValueError("score justification criteria must exactly match scores")
        object.__setattr__(self, "score_justifications", tuple(sorted(justifications)))
        artifacts = tuple(sorted(set(self.evidence_artifacts)))
        if any(not path.strip() for path in artifacts):
            raise ValueError("evidence artifact paths must be non-empty")
        object.__setattr__(self, "evidence_artifacts", artifacts)
        if not self.claim_limit.strip():
            raise ValueError("claim_limit must be explicit")

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> BenchmarkCandidateEvidence:
        return cls(
            benchmark_id=str(payload["benchmark_id"]),
            spatial_dimension=int(payload["spatial_dimension"]),
            scores=tuple((str(name), float(value)) for name, value in payload["scores"].items()),
            score_justifications=tuple(
                (str(name), str(value)) for name, value in payload["score_justifications"].items()
            ),
            source_locked=bool(payload["source_locked"]),
            license_status=str(payload["license_status"]),
            license_audit_attempted=bool(payload["license_audit_attempted"]),
            reproduction_status=str(payload["reproduction_status"]),
            reproduction_attempted=bool(payload["reproduction_attempted"]),
            adapter_status=str(payload["adapter_status"]),
            anti_leakage_status=str(payload["anti_leakage_status"]),
            scenario_count=int(payload["scenario_count"]),
            evidence_artifacts=tuple(str(path) for path in payload.get("evidence_artifacts", ())),
            claim_limit=str(payload["claim_limit"]),
        )


def _evaluate_candidate(
    candidate: BenchmarkCandidateEvidence,
    protocol: BenchmarkQualificationProtocol,
) -> dict[str, Any]:
    expected = {criterion.name for criterion in protocol.criteria}
    actual = {name for name, _ in candidate.scores}
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(f"candidate criteria mismatch: missing={missing}, extra={extra}")
    weights = {criterion.name: criterion.weight for criterion in protocol.criteria}
    weighted_sum = 0.0
    for name, score in candidate.scores:
        if not protocol.minimum_score <= score <= protocol.maximum_score:
            raise ValueError(f"score {name!r} is outside the protocol range")
        weighted_sum += weights[name] * score
    total_weight = sum(weights.values())
    normalized = 100.0 * (
        (weighted_sum / total_weight - protocol.minimum_score)
        / (protocol.maximum_score - protocol.minimum_score)
    )

    hard_failures: list[str] = []
    pending: list[str] = []
    if candidate.spatial_dimension != protocol.required_spatial_dimension:
        hard_failures.append("DIMENSIONALITY_MISMATCH")
    if not candidate.source_locked:
        hard_failures.append("SOURCE_NOT_LOCKED")
    if candidate.license_status == "unresolved":
        hard_failures.append("LICENSE_UNRESOLVED")
    if candidate.scenario_count < protocol.minimum_scenarios:
        hard_failures.append("SCENARIO_COUNT_INSUFFICIENT")
    if not candidate.evidence_artifacts:
        hard_failures.append("EVIDENCE_ARTIFACTS_MISSING")
    if candidate.reproduction_status == "failed":
        hard_failures.append("REPRODUCTION_FAILED")
    elif candidate.reproduction_status in {"not_run", "not_deployed"}:
        pending.append("REPRODUCTION_NOT_RUN")
    if candidate.anti_leakage_status == "failed":
        hard_failures.append("ANTI_LEAKAGE_FAILED")
    elif candidate.anti_leakage_status == "not_run":
        pending.append("ANTI_LEAKAGE_NOT_RUN")
    if candidate.adapter_status != "passed":
        pending.append("ADAPTER_NOT_READY")

    # A terminal hard failure is sufficient to screen a candidate out. Requiring
    # an adapter or leakage experiment after a failed build/license audit would
    # waste the fixed qualification budget without changing eligibility.
    terminal_failure_codes = {
        "SOURCE_NOT_LOCKED",
        "LICENSE_UNRESOLVED",
        "REPRODUCTION_FAILED",
        "ANTI_LEAKAGE_FAILED",
        "DIMENSIONALITY_MISMATCH",
    }
    license_terminal_failure = (
        candidate.license_audit_attempted and candidate.license_status == "unresolved"
    )
    runtime_terminal_failure = candidate.reproduction_attempted and bool(
        terminal_failure_codes.intersection(hard_failures)
    )
    terminally_screened_out = license_terminal_failure or runtime_terminal_failure
    measurement_complete = terminally_screened_out or (candidate.reproduction_attempted and (
        not pending or terminally_screened_out
    ))
    eligible = measurement_complete and not hard_failures
    return {
        "benchmark_id": candidate.benchmark_id,
        "spatial_dimension": candidate.spatial_dimension,
        "normalized_score": round(normalized, 6),
        "license_audit_attempted": candidate.license_audit_attempted,
        "eligible": eligible,
        "measurement_complete": measurement_complete,
        "terminally_screened_out": terminally_screened_out,
        "hard_failures": hard_failures,
        "pending": pending,
        "reproduction_status": candidate.reproduction_status,
        "adapter_status": candidate.adapter_status,
        "anti_leakage_status": candidate.anti_leakage_status,
        "claim_limit": candidate.claim_limit,
        "score_justifications": dict(candidate.score_justifications),
        "evidence_artifacts": list(candidate.evidence_artifacts),
    }


def qualify_benchmarks(
    candidates: tuple[BenchmarkCandidateEvidence, ...],
    protocol: BenchmarkQualificationProtocol,
) -> dict[str, Any]:
    if len(candidates) != protocol.expected_candidates:
        raise ValueError("candidate count does not match the frozen protocol")
    identifiers = [candidate.benchmark_id for candidate in candidates]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("benchmark candidate identifiers must be unique")
    rows = [_evaluate_candidate(candidate, protocol) for candidate in candidates]
    ranking = sorted(rows, key=lambda row: (-row["normalized_score"], row["benchmark_id"]))
    all_measured = all(row["measurement_complete"] for row in rows)
    eligible = [row for row in ranking if row["eligible"]]
    if not all_measured or len(eligible) < protocol.selection_count:
        status = "QUALIFICATION_NOT_READY"
        selected: list[str] = []
        eliminated: list[str] = []
    else:
        status = "QUALIFIED"
        selected = [row["benchmark_id"] for row in eligible[: protocol.selection_count]]
        eliminated = [row["benchmark_id"] for row in ranking if row["benchmark_id"] not in selected]
    return {
        "schema_version": protocol.schema_version,
        "status": status,
        "selected": selected,
        "eliminated": eliminated,
        "all_measurements_complete": all_measured,
        "ranking": ranking,
    }
