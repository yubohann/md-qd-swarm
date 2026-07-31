"""Evaluator-only binding of C² native SDF LOS verdicts to runtime observations.

The previous C² runtime opportunity audit used a frozen PCD ray-march.  It is
useful for diagnosis but cannot close the task-validity gate because the native
planner and collision checker operate on a live ``SDFMap``.  This module only
accepts verdicts emitted from that native map at the same cloud callback as the
public source observation.  It intentionally has no method-facing serializer.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from aerocity_method.contracts.io import finite_number, require_identifier, require_sha256
from aerocity_method.evaluation.target_search import (
    ObservationWitness,
    OpportunityAudit,
    PrivateSearchTask,
    compile_opportunities_with_sample_checker,
    sample_legality_reasons,
)

C2_NATIVE_SDF_LOS_SCHEMA_VERSION = "c2-native-sdf-los-evidence-v1"
C2_NATIVE_SDF_GEOMETRY_SOURCE = "c2-native-live-sdf-map"
_SOURCE_ID_RE = re.compile(
    r"^c2-cloud-a[1-9][0-9]*-[0-9]+-[0-9]+-[0-9]+(?:-[1-9][0-9]*)?$"
)
_VERDICT_STATUSES = frozenset({"CLEAR", "OCCUPIED", "UNKNOWN", "OUT_OF_MAP", "MAP_UNAVAILABLE"})


def c2_cloud_source_key(source_observation_id: str) -> str:
    """Return the stable C² cloud header key, stripping recorder-only ordinal.

    Runtime recorders add a final ordinal so local duplicate headers fail
    closed.  The native C++ callback identifies the same observation by its
    agent and ROS header tuple, which is the prefix returned here.
    """

    require_identifier(source_observation_id, "source_observation_id")
    if _SOURCE_ID_RE.fullmatch(source_observation_id) is None:
        raise ValueError("C2 source observation ID does not have the expected cloud-header form")
    # ``c2-cloud-a<agent>-<sec>-<nsec>-<header-seq>`` is C++'s direct key.
    # The Python recorder appends ``-<local-ordinal>`` only to distinguish a
    # malformed duplicate ROS header.  A valid ordinal is necessarily the
    # seventh dash-separated component.
    pieces = source_observation_id.split("-")
    return "-".join(pieces[:6])


@dataclass(frozen=True, slots=True)
class C2NativeSdfLosVerdict:
    """One evaluator-private native-map query for one target and cloud witness."""

    target_id: str
    source_observation_key: str
    status: str

    def __post_init__(self) -> None:
        require_identifier(self.target_id, "target_id")
        c2_cloud_source_key(self.source_observation_key)
        if self.status not in _VERDICT_STATUSES:
            raise ValueError("native SDF LOS verdict status is unsupported")


@dataclass(frozen=True, slots=True)
class C2NativeSdfLosEvidence:
    """Private native SDF query ledger for a single task and runtime window."""

    scene_id: str
    evaluator_manifest_hash: str
    native_geometry_source: str
    native_map_resolution_m: float
    query_timestamp_semantics: str
    verdicts: tuple[C2NativeSdfLosVerdict, ...] = field(repr=False)
    input_errors: tuple[str, ...] = ()
    schema_version: str = C2_NATIVE_SDF_LOS_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != C2_NATIVE_SDF_LOS_SCHEMA_VERSION:
            raise ValueError("native SDF LOS evidence schema mismatch")
        require_identifier(self.scene_id, "scene_id")
        require_sha256(self.evaluator_manifest_hash, "evaluator_manifest_hash")
        if self.native_geometry_source != C2_NATIVE_SDF_GEOMETRY_SOURCE:
            raise ValueError("native SDF geometry source is not the admitted C2 live map")
        resolution = finite_number(self.native_map_resolution_m, "native_map_resolution_m")
        if resolution <= 0.0:
            raise ValueError("native_map_resolution_m must be positive")
        if self.query_timestamp_semantics != "same_cloud_callback_as_source_observation":
            raise ValueError("native SDF LOS query timestamp semantics mismatch")
        verdicts = tuple(self.verdicts)
        keys = [(row.target_id, row.source_observation_key) for row in verdicts]
        if len(keys) != len(set(keys)):
            raise ValueError("native SDF LOS verdict pairs must be unique")
        object.__setattr__(self, "native_map_resolution_m", resolution)
        object.__setattr__(
            self,
            "verdicts",
            tuple(sorted(verdicts, key=lambda row: (row.target_id, row.source_observation_key))),
        )
        object.__setattr__(self, "input_errors", tuple(sorted(set(self.input_errors))))

    @property
    def status(self) -> str:
        return "PASS" if not self.input_errors else "NOT_READY"

    def to_evaluator_aggregate(self) -> dict[str, Any]:
        """Report only counts; target IDs and observation lineage remain private."""

        statuses = Counter(row.status for row in self.verdicts)
        return {
            "schema_version": self.schema_version,
            "scene_id": self.scene_id,
            "evaluator_manifest_hash": self.evaluator_manifest_hash,
            "native_geometry_source": self.native_geometry_source,
            "native_map_resolution_m": self.native_map_resolution_m,
            "query_timestamp_semantics": self.query_timestamp_semantics,
            "query_count": len(self.verdicts),
            "verdict_status_counts": dict(sorted(statuses.items())),
            "input_errors": list(self.input_errors),
            "status": self.status,
            "claim_limit": (
                "Evaluator-side native C2 SDF LOS aggregate only. It exposes no target, "
                "pose or source-observation identifier and proves no detector, planner or "
                "method performance."
            ),
        }


def evidence_from_evaluator_private_dict(payload: dict[str, Any]) -> C2NativeSdfLosEvidence:
    expected = {
        "schema_version",
        "benchmark_id",
        "scene_id",
        "evaluator_manifest_hash",
        "native_geometry_source",
        "native_map_resolution_m",
        "query_timestamp_semantics",
        "verdicts",
        "input_errors",
    }
    if set(payload) != expected:
        raise ValueError("native SDF LOS private artifact fields mismatch")
    if payload["benchmark_id"] != "C2-Explorer-MARSIM":
        raise ValueError("native SDF LOS benchmark mismatch")
    raw_verdicts = payload["verdicts"]
    if not isinstance(raw_verdicts, list):
        raise ValueError("native SDF LOS verdicts must be a list")
    verdicts: list[C2NativeSdfLosVerdict] = []
    for raw in raw_verdicts:
        if not isinstance(raw, dict) or set(raw) != {
            "target_id", "source_observation_key", "status"
        }:
            raise ValueError("native SDF LOS verdict fields mismatch")
        verdicts.append(
            C2NativeSdfLosVerdict(
                target_id=str(raw["target_id"]),
                source_observation_key=str(raw["source_observation_key"]),
                status=str(raw["status"]),
            )
        )
    errors = payload["input_errors"]
    if not isinstance(errors, list) or any(not isinstance(row, str) for row in errors):
        raise ValueError("native SDF LOS input_errors must be a string list")
    return C2NativeSdfLosEvidence(
        scene_id=str(payload["scene_id"]),
        evaluator_manifest_hash=str(payload["evaluator_manifest_hash"]),
        native_geometry_source=str(payload["native_geometry_source"]),
        native_map_resolution_m=payload["native_map_resolution_m"],
        query_timestamp_semantics=str(payload["query_timestamp_semantics"]),
        verdicts=tuple(verdicts),
        input_errors=tuple(errors),
    )


def compile_native_sdf_opportunities(
    task: PrivateSearchTask,
    witnesses: tuple[ObservationWitness, ...],
    evidence: C2NativeSdfLosEvidence,
) -> OpportunityAudit:
    """Compile opportunities only when the native SDF ledger covers every sample."""

    errors: list[str] = []
    if evidence.scene_id != task.scene_id:
        errors.append("NATIVE_SDF_SCENE_MISMATCH")
    if evidence.evaluator_manifest_hash != task.evaluator_manifest_hash:
        errors.append("NATIVE_SDF_MANIFEST_MISMATCH")
    if evidence.input_errors:
        errors.append("NATIVE_SDF_RUNTIME_INPUT_ERROR")
    try:
        keys_by_source = {
            witness.source_observation_id: c2_cloud_source_key(witness.source_observation_id)
            for witness in witnesses
        }
    except ValueError:
        keys_by_source = {}
        errors.append("NATIVE_SDF_SOURCE_IDENTIFIER_INVALID")
    if len(set(keys_by_source.values())) != len(keys_by_source):
        errors.append("NATIVE_SDF_SOURCE_KEY_COLLISION")
    expected = {
        (target.target_id, source_key)
        for target in task.targets
        for source_key in keys_by_source.values()
    }
    verdict_by_pair = {
        (row.target_id, row.source_observation_key): row.status for row in evidence.verdicts
    }
    if set(verdict_by_pair) != expected:
        errors.append("NATIVE_SDF_EVIDENCE_COVERAGE_INCOMPLETE")
    if errors:
        return OpportunityAudit(
            status="NOT_READY",
            evaluator_manifest_hash=task.evaluator_manifest_hash,
            structurally_legal_targets=len(task.targets),
            observable_targets=0,
            input_errors=tuple(errors),
        )

    def reasons(target, witness):
        base = list(
            sample_legality_reasons(
                target, witness, task.sensor_contract, lambda _sensor, _target: True
            )
        )
        status = verdict_by_pair[(target.target_id, keys_by_source[witness.source_observation_id])]
        if status == "CLEAR":
            return tuple(base)
        base.append("NATIVE_SDF_LOS_" + status)
        return tuple(base)

    return compile_opportunities_with_sample_checker(task, witnesses, reasons)
