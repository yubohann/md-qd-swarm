"""Fail-closed admission for the HM3D-indoor plus outdoor-validation plan.

This is an evidence gate, not a simulator.  Passing its unit tests proves that
invalid or incomplete evidence is rejected; it does not prove that HM3D or an
outdoor benchmark has been run.  ``READY`` is only emitted after hashed,
non-synthetic runtime/source-audit artifacts satisfy the frozen protocol.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aerocity_method.contracts import FORMAL_FLEET_SIZE
from aerocity_method.contracts.io import (
    canonical_sha256,
    finite_number,
    read_json_object,
    require_identifier,
    require_sha256,
)

DOMAIN_RISK_SCHEMA_VERSION = "indoor-outdoor-risk-protocol-v2"
RISK_EVIDENCE_SCHEMA_VERSION = "indoor-outdoor-risk-evidence-v1"
ARTIFACT_SCHEMA_VERSION = "risk-evidence-artifact-v1"
RISK_IDS = tuple(
    [f"H{index:02d}" for index in range(1, 16)]
    + [f"D{index:02d}" for index in range(1, 10)]
)
TRAINING_MODES = frozenset({"within_domain", "limited_fine_tuning", "joint", "zero_shot"})
EVIDENCE_ORIGINS = frozenset({"real_runtime", "source_license_audit", "protocol_audit"})
PRIMARY_METRIC = "Explored-Free-Flight-Volume-AUC_time"


@dataclass(frozen=True, slots=True)
class EvidenceRequirement:
    risk_id: str
    kind: str
    allowed_origins: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.risk_id not in RISK_IDS:
            raise ValueError("unknown indoor/outdoor risk ID")
        require_identifier(self.kind, "evidence kind")
        origins = tuple(sorted(set(self.allowed_origins)))
        if not origins or any(origin not in EVIDENCE_ORIGINS for origin in origins):
            raise ValueError("evidence requirement has invalid allowed origins")
        object.__setattr__(self, "allowed_origins", origins)


@dataclass(frozen=True, slots=True)
class IndoorOutdoorRiskProtocol:
    contract_controls: tuple[tuple[str, tuple[str, ...]], ...]
    runtime_requirements: tuple[EvidenceRequirement, ...]
    primary_metric: str
    fleet_sizes: tuple[int, ...]
    training_modes: tuple[str, ...]
    method_core: str
    aerocity_bench_mode: str
    schema_version: str = DOMAIN_RISK_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != DOMAIN_RISK_SCHEMA_VERSION:
            raise ValueError("indoor/outdoor risk protocol schema mismatch")
        if self.primary_metric != PRIMARY_METRIC:
            raise ValueError("HM3D exploration must use the free-flight-volume time AUC")
        if self.fleet_sizes != (FORMAL_FLEET_SIZE,):
            raise ValueError(f"risk protocol fleet size must remain N={FORMAL_FLEET_SIZE}")
        if set(self.training_modes) != TRAINING_MODES:
            raise ValueError("risk protocol must explicitly distinguish all training modes")
        require_identifier(self.method_core, "method_core")
        if self.aerocity_bench_mode != "read_only":
            raise ValueError("AeroCityBench must remain read_only without user authorization")

        controls = dict(self.contract_controls)
        if set(controls) != set(RISK_IDS):
            raise ValueError("every registered risk needs at least one preventive contract")
        if any(not rows or any(not row.strip() for row in rows) for rows in controls.values()):
            raise ValueError("risk preventive contracts must be explicit and non-empty")
        requirements = tuple(self.runtime_requirements)
        requirement_ids = [row.risk_id for row in requirements]
        if len(requirement_ids) != len(set(requirement_ids)):
            raise ValueError("runtime risk requirements must be unique by risk ID")
        # D09 is closed by the zero-access/read-only invariant.  Every other risk
        # needs measured evidence before the combined experiment can be READY.
        if set(requirement_ids) != set(RISK_IDS) - {"D09"}:
            raise ValueError("all risks except read-only D09 need runtime/source evidence")

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> IndoorOutdoorRiskProtocol:
        expected = {
            "schema_version",
            "contract_controls",
            "runtime_requirements",
            "primary_metric",
            "fleet_sizes",
            "training_modes",
            "method_core",
            "aerocity_bench_mode",
        }
        if set(payload) != expected:
            raise ValueError("indoor/outdoor risk protocol fields mismatch")
        raw_controls = payload["contract_controls"]
        raw_requirements = payload["runtime_requirements"]
        if not isinstance(raw_controls, dict) or not isinstance(raw_requirements, list):
            raise ValueError("risk controls/requirements have invalid container types")
        return cls(
            schema_version=str(payload["schema_version"]),
            contract_controls=tuple(
                (str(risk_id), tuple(str(value) for value in values))
                for risk_id, values in sorted(raw_controls.items())
            ),
            runtime_requirements=tuple(
                EvidenceRequirement(
                    risk_id=str(row["risk_id"]),
                    kind=str(row["kind"]),
                    allowed_origins=tuple(str(value) for value in row["allowed_origins"]),
                )
                for row in raw_requirements
            ),
            primary_metric=str(payload["primary_metric"]),
            fleet_sizes=tuple(int(value) for value in payload["fleet_sizes"]),
            training_modes=tuple(str(value) for value in payload["training_modes"]),
            method_core=str(payload["method_core"]),
            aerocity_bench_mode=str(payload["aerocity_bench_mode"]),
        )

    @property
    def protocol_hash(self) -> str:
        return canonical_sha256(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "contract_controls": {
                risk_id: list(controls) for risk_id, controls in self.contract_controls
            },
            "runtime_requirements": [
                {
                    "risk_id": row.risk_id,
                    "kind": row.kind,
                    "allowed_origins": list(row.allowed_origins),
                }
                for row in self.runtime_requirements
            ],
            "primary_metric": self.primary_metric,
            "fleet_sizes": list(self.fleet_sizes),
            "training_modes": list(self.training_modes),
            "method_core": self.method_core,
            "aerocity_bench_mode": self.aerocity_bench_mode,
        }


@dataclass(frozen=True, slots=True)
class RiskEvidenceArtifact:
    risk_id: str
    kind: str
    path: str
    sha256: str
    origin: str

    def __post_init__(self) -> None:
        if self.risk_id not in RISK_IDS:
            raise ValueError("risk artifact references an unknown risk")
        require_identifier(self.kind, "artifact kind")
        require_identifier(self.path, "artifact path")
        require_sha256(self.sha256, "artifact sha256")
        if self.origin not in EVIDENCE_ORIGINS:
            raise ValueError("synthetic/mock evidence cannot close a runtime risk")


@dataclass(frozen=True, slots=True)
class RuntimeRiskEvidence:
    protocol_hash: str
    dataset_id: str
    dataset_version: str
    run_partition: str
    training_mode: str
    primary_metric: str
    fleet_sizes: tuple[int, ...]
    indoor_stage: str
    outdoor_stage: str
    outdoor_benchmark_id: str | None
    indoor_method_core_hash: str
    outdoor_method_core_hash: str | None
    aerocity_bench_accesses: tuple[str, ...]
    artifacts: tuple[RiskEvidenceArtifact, ...]
    schema_version: str = RISK_EVIDENCE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != RISK_EVIDENCE_SCHEMA_VERSION:
            raise ValueError("runtime risk evidence schema mismatch")
        require_sha256(self.protocol_hash, "protocol_hash")
        require_identifier(self.dataset_id, "dataset_id")
        require_identifier(self.dataset_version, "dataset_version")
        if self.run_partition not in {"development", "holdout"}:
            raise ValueError("run_partition must be development or holdout")
        if self.training_mode not in TRAINING_MODES:
            raise ValueError("runtime evidence has an ambiguous training mode")
        if self.primary_metric != PRIMARY_METRIC:
            raise ValueError("runtime evidence primary metric mismatch")
        if self.fleet_sizes != (FORMAL_FLEET_SIZE,):
            raise ValueError(f"runtime evidence must cover N={FORMAL_FLEET_SIZE}")
        if self.indoor_stage not in {"runtime_not_ready", "development", "frozen"}:
            raise ValueError("invalid indoor stage")
        if self.outdoor_stage not in {"not_selected", "admission", "validation"}:
            raise ValueError("invalid outdoor stage")
        if self.outdoor_stage == "not_selected":
            if self.outdoor_benchmark_id is not None or self.outdoor_method_core_hash is not None:
                raise ValueError("an unselected outdoor branch cannot claim a benchmark or method")
        else:
            if self.outdoor_benchmark_id is None or self.outdoor_method_core_hash is None:
                raise ValueError("an active outdoor branch needs benchmark and method hashes")
            require_identifier(self.outdoor_benchmark_id, "outdoor_benchmark_id")
            require_sha256(self.outdoor_method_core_hash, "outdoor_method_core_hash")
            if self.outdoor_benchmark_id.casefold() in {"aerocitybench", "aerocity-bench"}:
                raise ValueError("AeroCityBench cannot be selected without user authorization")
        require_sha256(self.indoor_method_core_hash, "indoor_method_core_hash")
        accesses = tuple(self.aerocity_bench_accesses)
        if accesses:
            raise ValueError("AeroCityBench access list must remain empty")
        artifacts = tuple(self.artifacts)
        ids = [row.risk_id for row in artifacts]
        if len(ids) != len(set(ids)):
            raise ValueError("runtime risk evidence must have at most one artifact per risk")
        object.__setattr__(self, "artifacts", artifacts)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RuntimeRiskEvidence:
        expected = {
            "schema_version",
            "protocol_hash",
            "dataset_id",
            "dataset_version",
            "run_partition",
            "training_mode",
            "primary_metric",
            "fleet_sizes",
            "indoor_stage",
            "outdoor_stage",
            "outdoor_benchmark_id",
            "indoor_method_core_hash",
            "outdoor_method_core_hash",
            "aerocity_bench_accesses",
            "artifacts",
        }
        if set(payload) != expected:
            raise ValueError("runtime risk evidence fields mismatch")
        return cls(
            schema_version=str(payload["schema_version"]),
            protocol_hash=str(payload["protocol_hash"]),
            dataset_id=str(payload["dataset_id"]),
            dataset_version=str(payload["dataset_version"]),
            run_partition=str(payload["run_partition"]),
            training_mode=str(payload["training_mode"]),
            primary_metric=str(payload["primary_metric"]),
            fleet_sizes=tuple(int(value) for value in payload["fleet_sizes"]),
            indoor_stage=str(payload["indoor_stage"]),
            outdoor_stage=str(payload["outdoor_stage"]),
            outdoor_benchmark_id=(
                None
                if payload["outdoor_benchmark_id"] is None
                else str(payload["outdoor_benchmark_id"])
            ),
            indoor_method_core_hash=str(payload["indoor_method_core_hash"]),
            outdoor_method_core_hash=(
                None
                if payload["outdoor_method_core_hash"] is None
                else str(payload["outdoor_method_core_hash"])
            ),
            aerocity_bench_accesses=tuple(
                str(value) for value in payload["aerocity_bench_accesses"]
            ),
            artifacts=tuple(RiskEvidenceArtifact(**row) for row in payload["artifacts"]),
        )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _positive_int(payload: dict[str, Any], name: str) -> int:
    value = payload.get(name)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _validate_specialized_payload(kind: str, payload: dict[str, Any]) -> None:
    """Reject common ways of turning a document placeholder into empirical evidence."""

    if payload.get("passed") is not True:
        raise ValueError("risk artifact payload must explicitly pass")
    if kind in {"hm3d_3d_suitability", "outdoor_3d_suitability"}:
        if payload.get("dimension") != 3 or payload.get("fixed_altitude_control_run") is not True:
            raise ValueError("3D suitability needs dimension=3 and a fixed-altitude control")
        _positive_int(payload, "measured_scene_count")
        if finite_number(payload.get("vertical_span_m", 0.0), "vertical_span_m") <= 0.0:
            raise ValueError("3D suitability needs measured vertical span")
    elif kind == "hm3d_flight_space":
        if payload.get("dimension") != 3 or payload.get("representation") not in {
            "voxel_esdf_3d",
            "mesh_distance_field_3d",
        }:
            raise ValueError("flight-space evidence cannot be a 2D navmesh")
        if payload.get("collision_replay_passed") is not True:
            raise ValueError("flight-space evidence needs collision replay")
    elif kind == "aerial_integrity":
        _positive_int(payload, "aerial_view_count")
        if payload.get("mesh_collision_consistent") is not True:
            raise ValueError("aerial integrity needs mesh/collision agreement")
    elif kind == "public_belief_receipt_loop":
        _positive_int(payload, "public_observations_total")
        _positive_int(payload, "belief_updates_total")
        if payload.get("execution_receipt_binding") is not True:
            raise ValueError("exploration updates require execution receipt binding")
        if payload.get("private_truth_used") is not False:
            raise ValueError("the public exploration loop cannot use evaluator truth")
    elif kind == "scene_split_isolation":
        if payload.get("overlap_scene_count") != 0:
            raise ValueError("scene-level train/test overlap is forbidden")
        _positive_int(payload, "scene_count")
    elif kind == "qd_mechanism_comparison":
        _positive_int(payload, "paired_independent_units")
        qd_auc = finite_number(payload.get("qd_auc"), "qd_auc")
        no_qd_auc = finite_number(payload.get("no_qd_auc"), "no_qd_auc")
        gain = finite_number(payload.get("selection_gain"), "selection_gain")
        regret = finite_number(payload.get("selection_regret"), "selection_regret")
        if not (0.0 <= qd_auc <= 1.0 and 0.0 <= no_qd_auc <= 1.0):
            raise ValueError("QD comparison AUC values must be in [0, 1]")
        if qd_auc <= no_qd_auc or gain <= 0.0 or regret < 0.0:
            raise ValueError("QD risk remains open without paired online benefit")
        if (
            payload.get("equal_budget") is not True
            or payload.get("denominator_complete") is not True
        ):
            raise ValueError("QD comparison needs equal budgets and a complete denominator")
    elif kind == "rfg_transfer_comparison":
        _positive_int(payload, "paired_independent_units")
        rate = finite_number(payload.get("negative_transfer_rate"), "negative_transfer_rate")
        limit = finite_number(payload.get("preregistered_limit"), "preregistered_limit")
        if not 0.0 <= rate <= limit <= 1.0:
            raise ValueError("RFG negative-transfer rate exceeds its preregistered limit")
        if payload.get("receipt_only_supervision") is not True:
            raise ValueError("RFG supervision must remain receipt grounded")
    elif kind == "variable_fleet_permutation":
        if payload.get("fleet_sizes") != [FORMAL_FLEET_SIZE]:
            raise ValueError(f"fleet evidence must cover formal N={FORMAL_FLEET_SIZE}")
        if payload.get("agent_permutation_equivariant") is not True:
            raise ValueError("pad+mask does not replace agent permutation evidence")
        if payload.get("communication_graph_variation_passed") is not True:
            raise ValueError("variable-fleet evidence needs communication graph variation")
    elif kind == "reward_metric_alignment":
        if payload.get("primary_metric") != PRIMARY_METRIC:
            raise ValueError("reward alignment is bound to free-flight-volume AUC")
        if (
            payload.get("metric_monotonic") is not True
            or payload.get("episode_metric_recomputed") is not True
        ):
            raise ValueError("reward/metric evidence needs monotonicity and a recomputed episode metric")
    elif kind == "asset_license":
        for field in ("dataset_version", "license_id", "source_url"):
            require_identifier(str(payload.get(field, "")), field)
        if payload.get("raw_assets_redistributed") is not False:
            raise ValueError("HM3D raw/converted assets may not be redistributed by default")
    elif kind == "sensor_throughput_pilot":
        if payload.get("status") != "PASS" or payload.get("required_rows") != 15:
            raise ValueError("H15 needs the full five-mode x three-fleet pilot")
        if payload.get("source_observation_binding") is not True:
            raise ValueError("event-driven sensing cannot bypass observation receipts")
    elif kind == "training_mode_declaration":
        if payload.get("training_mode") not in TRAINING_MODES:
            raise ValueError("cross-domain results need an explicit training mode")


def _validate_artifact(
    artifact: RiskEvidenceArtifact,
    requirement: EvidenceRequirement,
    evidence_root: Path,
) -> list[str]:
    errors: list[str] = []
    if artifact.kind != requirement.kind:
        return ["EVIDENCE_KIND_MISMATCH"]
    if artifact.origin not in requirement.allowed_origins:
        return ["EVIDENCE_ORIGIN_NOT_ALLOWED"]
    path = Path(artifact.path)
    if not path.is_absolute():
        path = (evidence_root / path).resolve()
    path_text = str(path).replace("\\", "/").casefold()
    if "aerocity-bench" in path_text:
        return ["AEROCITY_BENCH_EVIDENCE_FORBIDDEN"]
    if not path.is_file():
        return ["EVIDENCE_FILE_MISSING"]
    if _file_sha256(path) != artifact.sha256:
        return ["EVIDENCE_HASH_MISMATCH"]
    try:
        payload = read_json_object(path)
        expected = {
            "schema_version",
            "risk_id",
            "kind",
            "evidence_origin",
            "measured",
            "denominator_complete",
            "payload",
        }
        if set(payload) != expected:
            raise ValueError("risk artifact fields mismatch")
        if payload["schema_version"] != ARTIFACT_SCHEMA_VERSION:
            raise ValueError("risk artifact schema mismatch")
        if payload["risk_id"] != artifact.risk_id or payload["kind"] != artifact.kind:
            raise ValueError("risk artifact identity mismatch")
        if payload["evidence_origin"] != artifact.origin:
            raise ValueError("risk artifact origin mismatch")
        if payload["measured"] is not True or payload["denominator_complete"] is not True:
            raise ValueError("risk artifact must be measured with a complete denominator")
        if not isinstance(payload["payload"], dict):
            raise ValueError("risk artifact payload must be an object")
        _validate_specialized_payload(artifact.kind, payload["payload"])
    except (KeyError, TypeError, ValueError) as exc:
        errors.append(f"EVIDENCE_CONTENT_INVALID:{exc}")
    return errors


def audit_contract(protocol: IndoorOutdoorRiskProtocol) -> dict[str, Any]:
    """Report preventive code/plan coverage without claiming runtime closure."""

    return {
        "schema_version": DOMAIN_RISK_SCHEMA_VERSION,
        "status": "CONTRACT_PASS",
        "protocol_hash": protocol.protocol_hash,
        "risk_count": len(RISK_IDS),
        "controls": {risk_id: list(rows) for risk_id, rows in protocol.contract_controls},
        "claim_limit": "Preventive contracts only; no HM3D/outdoor runtime result is claimed.",
    }


def audit_runtime_risks(
    protocol: IndoorOutdoorRiskProtocol,
    evidence: RuntimeRiskEvidence | None,
    *,
    evidence_root: str | Path,
) -> dict[str, Any]:
    """Return READY only when every frozen runtime/source requirement is valid."""

    requirements = {row.risk_id: row for row in protocol.runtime_requirements}
    controls = dict(protocol.contract_controls)
    artifacts = {} if evidence is None else {row.risk_id: row for row in evidence.artifacts}
    global_reasons: list[str] = []
    if evidence is None:
        global_reasons.append("RUNTIME_EVIDENCE_MANIFEST_MISSING")
    else:
        if evidence.protocol_hash != protocol.protocol_hash:
            global_reasons.append("PROTOCOL_HASH_MISMATCH")
        if evidence.primary_metric != protocol.primary_metric:
            global_reasons.append("PRIMARY_METRIC_MISMATCH")
        if evidence.fleet_sizes != protocol.fleet_sizes:
            global_reasons.append("FLEET_SIZE_MATRIX_MISMATCH")
        if evidence.outdoor_stage in {"admission", "validation"}:
            if evidence.indoor_stage != "frozen":
                global_reasons.append("OUTDOOR_STARTED_BEFORE_INDOOR_FREEZE")
            if evidence.outdoor_method_core_hash != evidence.indoor_method_core_hash:
                global_reasons.append("INDOOR_OUTDOOR_METHOD_CORE_MISMATCH")
        if evidence.outdoor_stage == "not_selected":
            global_reasons.append("OUTDOOR_BENCHMARK_NOT_SELECTED")

    rows: list[dict[str, Any]] = []
    invalid_risks: list[str] = []
    missing_risks: list[str] = []
    root = Path(evidence_root).resolve()
    for risk_id in RISK_IDS:
        requirement = requirements.get(risk_id)
        artifact = artifacts.get(risk_id)
        reasons: list[str] = []
        if requirement is not None:
            if artifact is None:
                reasons.append("RUNTIME_EVIDENCE_MISSING")
                missing_risks.append(risk_id)
            else:
                reasons.extend(_validate_artifact(artifact, requirement, root))
                if reasons:
                    invalid_risks.append(risk_id)
        elif risk_id == "D09" and evidence is not None and evidence.aerocity_bench_accesses:
            reasons.append("AEROCITY_BENCH_ACCESS_DETECTED")
            invalid_risks.append(risk_id)
        if reasons:
            state = "RUNTIME_NOT_READY"
        elif requirement is None:
            state = "CONTRACT_PASS"
        else:
            state = "READY"
        rows.append(
            {
                "risk_id": risk_id,
                "status": state,
                "required_kind": None if requirement is None else requirement.kind,
                "contract_controls": list(controls[risk_id]),
                "reasons": reasons,
            }
        )

    ready = evidence is not None and not global_reasons and not missing_risks and not invalid_risks
    return {
        "schema_version": DOMAIN_RISK_SCHEMA_VERSION,
        "status": "READY" if ready else "RUNTIME_NOT_READY",
        "protocol_hash": protocol.protocol_hash,
        "global_reasons": global_reasons,
        "missing_risks": sorted(set(missing_risks)),
        "invalid_risks": sorted(set(invalid_risks)),
        "risks": rows,
        "formal_training_authorized": ready,
        "claim_limit": (
            "All frozen admission evidence is present."
            if ready
            else "No long training, formal main table, or cross-domain claim is authorized."
        ),
    }


def failure_attribution_status(report: dict[str, Any]) -> str:
    """Apply the documented attribution order instead of blaming QD/RL first."""

    global_reasons = set(report.get("global_reasons", ()))
    if "RUNTIME_EVIDENCE_MANIFEST_MISSING" in global_reasons:
        return "ATTRIBUTION_UNRESOLVED"
    unresolved = set(report.get("missing_risks", ())) | set(report.get("invalid_risks", ()))
    if unresolved & {"H01", "H02", "H03", "H07", "H09", "H14", "D02", "D08"}:
        return "SCENE_INVALID"
    if unresolved & {"H04"}:
        return "TASK_INVALID_OR_UNCALIBRATED"
    if unresolved & {"H06", "H08", "H15", "D04", "D05", "D06"}:
        return "TASK_INVALID_OR_UNCALIBRATED"
    if unresolved & {"H05", "H12", "H13", "D01", "D03", "D07", "D09"}:
        return "METRIC_OR_PROTOCOL_INVALID"
    if unresolved & {"H10", "H11"}:
        return "MECHANISM_ADJUSTMENT_REQUIRED"
    return "ATTRIBUTION_UNRESOLVED"


def load_risk_protocol(path: str | Path) -> IndoorOutdoorRiskProtocol:
    return IndoorOutdoorRiskProtocol.from_dict(read_json_object(path))


def load_runtime_evidence(path: str | Path) -> RuntimeRiskEvidence:
    return RuntimeRiskEvidence.from_dict(read_json_object(path))


__all__ = [
    "ARTIFACT_SCHEMA_VERSION",
    "DOMAIN_RISK_SCHEMA_VERSION",
    "PRIMARY_METRIC",
    "RISK_EVIDENCE_SCHEMA_VERSION",
    "RISK_IDS",
    "EvidenceRequirement",
    "IndoorOutdoorRiskProtocol",
    "RiskEvidenceArtifact",
    "RuntimeRiskEvidence",
    "audit_contract",
    "audit_runtime_risks",
    "failure_attribution_status",
    "load_risk_protocol",
    "load_runtime_evidence",
]
