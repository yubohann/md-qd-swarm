"""Evidence gate for evaluator-private C2 runtime observation witnesses.

The gate intentionally validates only the public-sensor half of C2b: both
UAVs must emit timestamp-synchronised LiDAR pose/cloud witnesses in every
official C2 scene.  It neither loads target geometry nor evaluates target
confirmation, so a passing result cannot be used to claim task validity or
method performance.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aerocity_method.adapters.c2 import C2Protocol
from aerocity_method.adapters.c2_runtime_observation import (
    C2_RUNTIME_OBSERVATION_SCHEMA_VERSION,
    artifact_from_evaluator_private_dict,
)
from aerocity_method.contracts.io import read_json_object, require_identifier

C2_RUNTIME_OBSERVATION_GATE_SCHEMA_VERSION = "c2-runtime-observation-gate-v1"
_TIMESTAMP_SEMANTICS = "seconds_since_post_warmup_window_start"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class C2RuntimeObservationGateCase:
    case_id: str
    scene: str
    agents: int
    private_witness_path: str
    case_summary_path: str

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> C2RuntimeObservationGateCase:
        expected = {
            "case_id",
            "scene",
            "agents",
            "private_witness_path",
            "case_summary_path",
        }
        if set(payload) != expected:
            raise ValueError("C2 runtime-observation gate case fields mismatch")
        return cls(
            case_id=str(payload["case_id"]),
            scene=str(payload["scene"]),
            agents=int(payload["agents"]),
            private_witness_path=str(payload["private_witness_path"]),
            case_summary_path=str(payload["case_summary_path"]),
        )

    def validate(self) -> list[str]:
        errors: list[str] = []
        for value, name in (
            (self.case_id, "case_id"),
            (self.scene, "scene"),
            (self.private_witness_path, "private_witness_path"),
            (self.case_summary_path, "case_summary_path"),
        ):
            try:
                require_identifier(value, f"C2 runtime-observation {name}")
            except ValueError:
                errors.append(f"{name.upper()}_INVALID")
        if self.agents < 2:
            errors.append("AGENT_COUNT_TOO_SMALL")
        return errors


def _load_case(
    root: Path,
    case: C2RuntimeObservationGateCase,
    *,
    max_sync_delta_seconds: float,
    warmup_seconds: float,
    observe_seconds: float,
) -> dict[str, Any]:
    errors = case.validate()
    witness_path = root / case.private_witness_path
    summary_path = root / case.case_summary_path
    witness = read_json_object(witness_path) if witness_path.is_file() else {}
    summary = read_json_object(summary_path) if summary_path.is_file() else {}
    if not witness_path.is_file():
        errors.append("PRIVATE_WITNESS_MISSING")
    if not summary_path.is_file():
        errors.append("CASE_SUMMARY_MISSING")

    artifact = None
    if witness:
        try:
            artifact = artifact_from_evaluator_private_dict(witness)
        except (TypeError, ValueError):
            errors.append("PRIVATE_WITNESS_SCHEMA_INVALID")
    if artifact is not None:
        expected_witness = {
            "schema_version": C2_RUNTIME_OBSERVATION_SCHEMA_VERSION,
            "case_id": case.case_id,
            "map": case.scene,
            "evaluation_timestamp_semantics": _TIMESTAMP_SEMANTICS,
            "native_planner_triggered": True,
        }
        for name, expected in expected_witness.items():
            if witness.get(name) != expected:
                errors.append(f"WITNESS_{name.upper()}_MISMATCH")
        if artifact.status != "PASS":
            errors.append("WITNESS_NOT_PASS")
        if artifact.expected_agent_ids != tuple(range(1, case.agents + 1)):
            errors.append("WITNESS_AGENT_SET_MISMATCH")
        if artifact.max_sync_delta_seconds != max_sync_delta_seconds:
            errors.append("WITNESS_SYNC_TOLERANCE_MISMATCH")
        if any(count < 2 for count in artifact.per_agent_witness_counts.values()):
            errors.append("WITNESS_PER_AGENT_COUNT_TOO_SMALL")
        if artifact.rejection_counts:
            errors.append("WITNESS_REJECTIONS_PRESENT")
        if artifact.input_errors:
            errors.append("WITNESS_INPUT_ERRORS_PRESENT")
    if summary:
        expected_summary = {
            "schema_version": "c2-qualification-case-v4",
            "case_id": case.case_id,
            "map": case.scene,
            "agents": case.agents,
            "probe_mode": "TargetSearchObservation",
            "planner_source_modified": False,
            "controller_equations_modified": False,
            "dynamics_equations_modified": False,
            "launch_alive_after_probe": True,
            "oom_killed": False,
            "runtime_artifact": "target-search-observations.private.json",
            "runtime_artifact_exists": True,
            "status": "PASS",
        }
        for name, expected in expected_summary.items():
            if summary.get(name) != expected:
                errors.append(f"SUMMARY_{name.upper()}_MISMATCH")
        if summary.get("probe_exit_code") != 0:
            errors.append("SUMMARY_PROBE_EXIT_CODE_MISMATCH")
        runtime_gate = summary.get("runtime_gate")
        if (
            not isinstance(runtime_gate, dict)
            or runtime_gate.get("warmup_seconds") != warmup_seconds
        ):
            errors.append("SUMMARY_WARMUP_MISMATCH")
        if (
            not isinstance(runtime_gate, dict)
            or runtime_gate.get("observe_seconds") != observe_seconds
        ):
            errors.append("SUMMARY_OBSERVE_DURATION_MISMATCH")

    aggregate = artifact.to_evaluator_aggregate() if artifact is not None else {}
    return {
        "case_id": case.case_id,
        "scene": case.scene,
        "agents": case.agents,
        "status": "PASS" if not errors else "NOT_READY",
        "errors": sorted(set(errors)),
        "runtime_observation": aggregate,
        "private_witness_sha256": _sha256(witness_path) if witness_path.is_file() else None,
        "case_summary_sha256": _sha256(summary_path) if summary_path.is_file() else None,
    }


def audit_c2_runtime_observation_gate(root: Path, config_path: Path) -> dict[str, Any]:
    """Audit evaluator-private witnesses and emit a target-free public aggregate."""

    root = root.resolve()
    config = read_json_object(config_path)
    errors: list[str] = []
    if config.get("schema_version") != C2_RUNTIME_OBSERVATION_GATE_SCHEMA_VERSION:
        errors.append("SCHEMA_VERSION_MISMATCH")
    if config.get("benchmark_id") != "C2-Explorer-MARSIM":
        errors.append("BENCHMARK_ID_MISMATCH")
    try:
        protocol = C2Protocol.load(root / str(config.get("protocol_path", "")))
    except (OSError, ValueError):
        protocol = None
        errors.append("PROTOCOL_LOAD_FAILED")
    cases = tuple(
        C2RuntimeObservationGateCase.from_dict(row) for row in config.get("cases", ())
    )
    if not cases:
        errors.append("CASES_EMPTY")
    identifiers = [case.case_id for case in cases]
    if len(identifiers) != len(set(identifiers)):
        errors.append("DUPLICATE_CASE_ID")
    if protocol is not None:
        expected_scenes = {scene for _, scenes in protocol.scene_splits for scene in scenes}
        if {case.scene for case in cases} != expected_scenes:
            errors.append("SCENE_COVERAGE_MISMATCH")
    expected_sync = float(config.get("max_sync_delta_seconds", 0.0))
    warmup_seconds = float(config.get("warmup_seconds", 0.0))
    observe_seconds = float(config.get("observe_seconds", 0.0))
    if expected_sync <= 0.0 or warmup_seconds <= 0.0 or observe_seconds <= 0.0:
        errors.append("TIMING_CONTRACT_INVALID")

    rows = [
        _load_case(
            root,
            case,
            max_sync_delta_seconds=expected_sync,
            warmup_seconds=warmup_seconds,
            observe_seconds=observe_seconds,
        )
        for case in cases
    ]
    for row in rows:
        errors.extend(f"{row['case_id']}:{error}" for error in row["errors"])

    return {
        "schema_version": C2_RUNTIME_OBSERVATION_GATE_SCHEMA_VERSION,
        "benchmark_id": "C2-Explorer-MARSIM",
        "status": "PASS" if not errors else "NOT_READY",
        "case_count": len(rows),
        "cases": rows,
        "errors": sorted(set(errors)),
        "claim_limit": (
            "C2b public-sensor runtime evidence only. The report contains no target truth, "
            "sensor pose, source-observation ID, legal opportunity, target-confirmation score, "
            "candidate, route, overlay or method result."
        ),
    }
