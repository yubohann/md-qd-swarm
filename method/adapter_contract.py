"""Paper-facing adapter contracts for MD-QD-Swarm.

The contract keeps the paper method stable while allowing each platform to
provide its own low-level controller and environment adapter.  Descriptors must
come from realized rollout telemetry, not from the candidate gene itself.
Paper-ready QD executor claims additionally require the gene or descriptor
target to condition the policy/executor itself, not only a goal, slot, waypoint,
or external controller reference.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence, runtime_checkable


SCHEMA = "md_qd_swarm_adapter_contract_v1"


@dataclass(frozen=True)
class BudgetSpec:
    """Evaluation budget shared across adapters."""

    qd_round: int
    ask_count: int
    rollout_top_k: int
    seed: int
    repeated_eval_count: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CandidateRecord:
    """A platform-independent candidate emitted by the QD layer."""

    candidate_id: str
    family: str
    gene_values: tuple[float, ...]
    slot_values: tuple[float, ...] = ()
    source: str = ""
    generation_metadata: dict[str, Any] = field(default_factory=dict)
    registry_index: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DescriptorTarget:
    """Archive cell target used by descriptor-conditioned emitters/executors."""

    target_id: str
    descriptor_id: str
    axes: tuple[str, ...]
    values: tuple[float, ...]
    cell_id: str
    source: str
    policy_input_contains_descriptor_target: bool = False
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.values) != len(self.axes):
            raise ValueError("target descriptor values and axes must have the same length")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SafetyReport:
    """Final feasibility and repair/correction accounting."""

    feasible: bool
    min_separation_m: float | None = None
    max_xy_error_m: float | None = None
    max_z_error_m: float | None = None
    correction_norm_mean: float = 0.0
    correction_norm_max: float = 0.0
    fallback_used: bool = False
    hard_gate_pass: bool = False
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DescriptorResult:
    """Realized archive descriptor extracted from rollout telemetry."""

    descriptor_id: str
    values: tuple[float, ...]
    axes: tuple[str, ...]
    cell_id: str
    extractor: str
    from_realized_telemetry: bool
    source_path: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.from_realized_telemetry:
            raise ValueError("archive descriptor must be extracted from realized telemetry")
        if len(self.values) != len(self.axes):
            raise ValueError("descriptor values and axes must have the same length")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RolloutResult:
    """Common rollout output consumed by descriptor extraction and archive update."""

    candidate: CandidateRecord
    ok: bool
    status: str
    telemetry_path: str = ""
    report_path: str = ""
    run_dir: str = ""
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ArchiveUpdate:
    """Result of a tell/update call."""

    accepted: bool
    cell_id: str
    quality: float
    replaced_candidate_id: str | None = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@runtime_checkable
class QDEmitter(Protocol):
    """Emitter that reads the realized archive before proposing candidates."""

    def ask(
        self,
        *,
        archive: "RealizedArchive",
        budget: BudgetSpec,
        rng_seed: int,
    ) -> Sequence[CandidateRecord]:
        ...


@runtime_checkable
class EnvAdapter(Protocol):
    """Platform-specific rollout adapter."""

    def evaluate(self, candidate: CandidateRecord, budget: BudgetSpec) -> RolloutResult:
        ...


@runtime_checkable
class TargetAwareExecutorAdapter(Protocol):
    """Executor adapter that can receive an archive target side channel.

    The target side channel is allowed for goal-residual planning, candidate
    ranking, or DCRL-style actor injection.  Whether the low-level policy itself
    consumes the target must be logged explicitly through
    policy_input_contains_descriptor_target.
    """

    def bind_descriptor_target(
        self,
        *,
        candidate: CandidateRecord,
        target: DescriptorTarget,
        budget: BudgetSpec,
    ) -> CandidateRecord:
        ...


@runtime_checkable
class SafetyFilter(Protocol):
    """Safety certification/repair adapter.

    Implementations may be a true CBF/MPSC filter, a learned shield, or a
    platform diagnostic wrapper.  They must expose correction and fallback
    accounting even when no repair is applied.
    """

    def certify_action(self, state: Any, uncertified_action: Any) -> tuple[Any, SafetyReport]:
        ...


@runtime_checkable
class DescriptorExtractor(Protocol):
    """Extract realized descriptors from rollout telemetry."""

    def extract_descriptor(self, rollout: RolloutResult) -> DescriptorResult:
        ...


@runtime_checkable
class RealizedArchive(Protocol):
    """Archive updated only with realized descriptors."""

    def tell(
        self,
        *,
        candidate: CandidateRecord,
        descriptor: DescriptorResult,
        quality: float,
        safety: SafetyReport,
        uncertainty: dict[str, Any] | None = None,
    ) -> ArchiveUpdate:
        ...

    def to_dict(self) -> dict[str, Any]:
        ...


def contract_manifest() -> dict[str, Any]:
    """Return a machine-readable summary of the paper-facing contract."""

    return {
        "schema": SCHEMA,
        "invariant_components": [
            "QDEmitter.ask",
            "EnvAdapter.evaluate",
            "TargetAwareExecutorAdapter.bind_descriptor_target",
            "SafetyFilter.certify_action",
            "DescriptorExtractor.extract_descriptor",
            "RealizedArchive.tell",
        ],
        "descriptor_rule": "DescriptorResult.from_realized_telemetry must be true.",
        "allowed_platform_variation": [
            "low_level_controller",
            "environment_adapter",
            "descriptor_scale_calibration",
            "runtime_parser",
            "task_quality_scoring_adapter",
            "descriptor_target_side_channel",
        ],
        "descriptor_target_rule": (
            "DescriptorTarget/desc_prime may guide emitter or executor adapters, "
            "but policy_input_contains_descriptor_target must be logged. Archive "
            "updates still require DescriptorResult.from_realized_telemetry."
        ),
        "policy_conditioning_rule": (
            "Main QD executor claims require direct gene/desc_prime conditioning "
            "of policy parameters, actor observations, learned executor structure, "
            "or network inputs. Goal residuals, slot targets, waypoint offsets, "
            "and external controller references are diagnostic only."
        ),
        "forbidden_archive_axes": [
            "target_coverage_rate",
            "target_proximity_score",
            "boundary_inside_ratio",
            "task_quality_score",
            "success_rate",
        ],
    }


def write_contract_manifest(path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    import json

    target.write_text(json.dumps(contract_manifest(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
