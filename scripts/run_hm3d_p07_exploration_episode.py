"""Run one real, target-free, multi-round HM3D P07 exploration episode.

This is the only P07 entry point that emits the target-free exploration worker
schema accepted by ``hm3d_p07_matrix``.  It keeps the CF2X
fleet alive across decisions, derives its public map solely from real sparse
range receipts, and uses the P03 ESDF only after execution to score the frozen
free-flight-volume denominator.
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import os
import random
import sys
import time
import traceback
import uuid
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, NamedTuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from aerocity_method.adapters.hm3d_baselines import (
    ConservativeTransitTimingModel,
    PublicAgentPose,
    PublicFrontier,
    PublicSearchState,
    build_public_candidate_pool,
    public_candidate_pool_hash,
    receipt_calibrated_path_length_budget_m,
    select_public_baseline,
)
from aerocity_method.adapters.hm3d_execution import execute_hm3d_manifest
from aerocity_method.adapters.hm3d_external_baselines import select_gvp_mrep_port
from aerocity_method.adapters.hm3d_marl_ipp import (
    build_marl_ipp_training_transition,
    select_marl_ipp_port,
)
from aerocity_method.adapters.hm3d_marvel import (
    build_marvel_training_transition,
    select_marvel_port,
)
from aerocity_method.adapters.hm3d_runtime import build_enclosed_esdf
from aerocity_method.adapters.hm3d_single_rl import (
    build_single_rl_training_transition,
    select_single_rl,
)
from aerocity_method.archives.qd import Elite, QDArchive
from aerocity_method.contracts import FORMAL_FLEET_SIZE
from aerocity_method.contracts.io import canonical_sha256, write_json_atomic
from aerocity_method.contracts.models import (
    CandidateFragmentManifest,
    FragmentInstance,
    FragmentTypeSignature,
    PublicMethodContext,
)
from aerocity_method.evaluation.hm3d_communication_contract import HM3DCommunicationContract
from aerocity_method.evaluation.hm3d_evidence_classification import (
    build_current_evidence_integrity_contract,
    require_p07_evidence_field,
)
from aerocity_method.evaluation.hm3d_exploration_metrics import (
    ExplorationMetricSample,
    score_exploration_episode,
)
from aerocity_method.evaluation.hm3d_safety import (
    TimedPolyline,
    TimedStationary,
    assess_synchronized_separation,
)
from aerocity_method.runtime import hm3d_cf2x_execution as cf2x
from aerocity_method.runtime.hm3d_belief import (
    PublicRangeRayReceipt,
    SparseVoxelBelief,
    public_free_voxel_transition,
)
from aerocity_method.runtime.hm3d_frontiers import (
    FrontierExtractionConfig,
    extract_frontier_clusters,
)
from aerocity_method.runtime.hm3d_realised_qd import (
    HM3D_QD_CALIBRATION_INTENT_MODES,
    HM3D_REALISED_QD_ARCHIVE_SPEC,
    HM3D_REALISED_QD_SCHEMA_VERSION,
    MINIMUM_REALISED_QD_RECEIPTS_FOR_ADMISSION,
    PlannedQDSelector,
    PublicExplorationNeed,
    RealisedQDDescriptor,
    ReceiptGroundedQDSelector,
    ReceiptQDFeatureVector,
    audit_intent_realised_alignment,
    audit_pre_registered_qd_descriptor_families,
    audit_public_candidate_intent_richness,
    audit_realised_qd_calibration_mode_contrasts,
    audit_realised_qd_footprint_separation,
    audit_realised_qd_reproducibility,
    audit_realised_qd_richness,
    audit_value_protected_candidate_diversity,
    public_exploration_need_from_public_belief,
    public_observation_workload_balance_from_range_receipts,
    qd_selector_backbone_sha256,
    realised_descriptor_from_public_receipts,
    receipt_qd_feature_vector_from_public_receipts,
)
from aerocity_method.runtime.hm3d_start_resets import P07_START_RESET_SCHEMA_VERSION
from aerocity_method.runtime.hm3d_team_collaboration import (
    audit_translation_invariant_team_trajectories,
)
from aerocity_method.runtime.physx_query_cache import MemoizedRaycastClosestQuery
from aerocity_method.runtime.sensors import SensorProfile
from aerocity_method.runtime.tokens import authorize_manifest


class CandidateRouteGuardError(RuntimeError):
    """Carry evaluator-only route evidence into an immutable failure artifact."""

    def __init__(self, message: str, diagnostics: dict[str, object]) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics


def _route_guard_record(
    *,
    agent_id: str,
    requested_path_m: tuple[tuple[float, float, float], ...],
    guarded: Any,
    events: list[dict[str, object]],
) -> dict[str, object]:
    hit_classes = Counter(str(event["hit_class"]) for event in events)
    hit_prims = Counter(str(event["hit_prim_path"]) for event in events)
    return {
        "agent_id": agent_id,
        "requested_path_m": requested_path_m,
        "legal": bool(guarded.legal),
        "reason": guarded.reason,
        "guarded_path_m": guarded.path_m,
        "blocked_segment_count": len(events),
        "hit_class_counts": dict(sorted(hit_classes.items())),
        "hit_prim_path_counts": dict(sorted(hit_prims.items())),
        "first_blocking_hit": events[0] if events else None,
        "representative_blocking_hits": events[:32],
        "omitted_blocking_hit_count": max(0, len(events) - 32),
    }


def _route_geometry_summary(path: Any) -> dict[str, object]:
    """Summarize commanded 3-D motion without retaining a simulated trace."""

    if not isinstance(path, (list, tuple)) or len(path) < 2:
        raise ValueError("calibration command path must contain at least two points")
    points = [tuple(float(value) for value in point) for point in path]
    if any(len(point) != 3 or not all(math.isfinite(value) for value in point) for point in points):
        raise ValueError("calibration command path contains an invalid point")
    segments = [
        tuple(right[axis] - left[axis] for axis in range(3))
        for left, right in zip(points[:-1], points[1:], strict=True)
    ]
    lengths = [math.sqrt(sum(value * value for value in segment)) for segment in segments]
    horizontal_m = sum(math.hypot(segment[0], segment[1]) for segment in segments)
    vertical_m = sum(abs(segment[2]) for segment in segments)
    turn_angles_deg: list[float] = []
    moving_segments = [
        (segment, length)
        for segment, length in zip(segments, lengths, strict=True)
        if length > 1.0e-9
    ]
    for (left, left_length), (right, right_length) in zip(
        moving_segments[:-1], moving_segments[1:], strict=True
    ):
        cosine = sum(a * b for a, b in zip(left, right, strict=True)) / (
            left_length * right_length
        )
        turn_angles_deg.append(math.degrees(math.acos(max(-1.0, min(1.0, cosine)))))
    classes: list[str] = []
    if horizontal_m > 0.05:
        classes.append("horizontal")
    if vertical_m > 0.05:
        classes.append("vertical")
    if any(angle > 15.0 for angle in turn_angles_deg):
        classes.append("turn")
    if sum(lengths) <= 0.05:
        classes.append("stationary")
    return {
        "command_path_length_m": sum(lengths),
        "horizontal_path_length_m": horizontal_m,
        "vertical_path_length_m": vertical_m,
        "waypoint_segment_count": len(segments),
        "turn_count_over_15deg": sum(angle > 15.0 for angle in turn_angles_deg),
        "maximum_turn_angle_deg": max(turn_angles_deg, default=0.0),
        "route_classes": classes,
    }


def _decision_execution_calibration_summary(
    backend: Any, *, decision_id: str
) -> dict[str, object]:
    """Keep only the physical evidence needed to recalibrate candidate timing."""

    diagnostics = backend.engineering_diagnostics
    if not isinstance(diagnostics, dict):
        raise RuntimeError("CF2X backend omitted engineering diagnostics")
    tracking = diagnostics.get("controller_tracking")
    clearance = diagnostics.get("static_trace_clearance")
    agents = diagnostics.get("agents")
    if not isinstance(tracking, dict) or not isinstance(clearance, dict):
        backend_error = diagnostics.get("backend_exception")
        raise RuntimeError(
            "CF2X backend omitted timing or clearance evidence: "
            f"{backend_error if backend_error is not None else 'no backend exception recorded'}"
        )
    if not isinstance(agents, list) or not agents:
        raise RuntimeError("CF2X backend omitted per-agent timing evidence")
    agent_fields = (
        "agent_id",
        "command_path_m",
        "transit_completed",
        "transit_completed_at_s",
        "transit_attempted",
        "transit_attempt_actual_end_s",
        "transit_execution_deadline_s",
        "transit_failure_reason",
        "transit_collision",
        "transit_out_of_bounds",
        "observation_collision",
        "observation_out_of_bounds",
        "minimum_static_mesh_clearance_m",
        "static_clearance_contract_required_m",
        "static_clearance_contract_violation",
        "waypoint_settle_speed_mps",
        "waypoint_transitions",
        "maximum_linear_speed_mps",
        "maximum_linear_acceleration_mps2",
        "controller_tracking_telemetry_hz",
        "controller_tracking_samples",
        "realized_transit_path_length_m",
        "next_unreached_waypoint_index",
    )
    selected_agents: list[dict[str, object]] = []
    for agent in agents:
        if not isinstance(agent, dict):
            raise RuntimeError("CF2X agent timing evidence is malformed")
        selected = {key: agent.get(key) for key in agent_fields}
        selected["route_geometry"] = _route_geometry_summary(agent.get("command_path_m"))
        selected_agents.append(selected)
    selected_clearance = {
        key: clearance.get(key)
        for key in (
            "method",
            "scope",
            "static_clearance_contract_required_m",
            "static_clearance_contract_passed",
        )
    }
    summary = {
        "schema_version": "hm3d-cf2x-decision-execution-calibration-v1",
        "decision_id": decision_id,
        "backend_id": backend.backend_id,
        "evidence_class": backend.evidence_class,
        "token_authorization_duration_s": diagnostics.get("token_authorization_duration_s"),
        "execution_deadline_s": diagnostics.get("execution_deadline_s"),
        "calibration_only_timeout_probe": diagnostics.get("calibration_only_timeout_probe"),
        "controller_tracking": tracking,
        "static_trace_clearance": selected_clearance,
        "agents": selected_agents,
    }
    summary["summary_sha256"] = canonical_sha256(summary)
    return summary


RUNNER_VERSION = "hm3d-p07-target-free-online-exploration-v4"
MINIMUM_ACTION_BUDGET_UTILIZATION = 0.95
QD_UTILITY_SLACK = 0.10
_LATTICE_DIRECTIONS = (
    (1.0, 0.0, 0.0),
    (-1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, -1.0, 0.0),
    (0.0, 0.0, 1.0),
    (0.0, 0.0, -1.0),
)
QDHistoryRow = tuple[
    tuple[float, float, float],
    RealisedQDDescriptor,
    float,
    float,
    str,
    str,
    str,
    tuple[tuple[int, int, int], ...],
    str,
]


def _read_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON object required: {path}")
    return payload


def _artifact_payload(artifact: dict[str, Any], label: str) -> dict[str, Any]:
    """Accept a phase envelope or its signed payload without weakening checks."""

    payload = artifact.get("payload")
    if payload is None:
        return artifact
    if not isinstance(payload, dict):
        raise ValueError(f"{label} artifact payload must be an object")
    return payload


def _load_train_qd_history(
    paths: tuple[Path, ...],
    *,
    split_manifest_sha256: str,
) -> tuple[tuple[QDHistoryRow, ...], dict[str, Any]]:
    """Load only prior *train* execution receipts for a QD mechanism run.

    The history contains descriptors and public scalar receipts, never a prior
    trajectory.  Validation and test artifacts are rejected so a selector
    cannot learn from the evaluation partition before its own episode starts.
    """

    if not paths:
        raise ValueError("QD history requires at least one train execution record")
    if not isinstance(split_manifest_sha256, str) or len(split_manifest_sha256) != 64:
        raise ValueError("QD history requires a valid frozen split manifest hash")
    int(split_manifest_sha256, 16)
    rows: list[QDHistoryRow] = []
    candidate_descriptor_features: list[ReceiptQDFeatureVector] = []
    candidate_descriptor_feature_scenes: list[str] = []
    calibration_samples: list[tuple[str, RealisedQDDescriptor, str]] = []
    source_runtime_record_hashes: list[str] = []
    for path in paths:
        payload = _read_object(path)
        require_p07_evidence_field(payload, "realised_qd_descriptor")
        if payload.get("schema_version") != "hm3d-p07-exploration-execution-v1":
            raise ValueError("QD history must be a P07 real-execution record")
        if (
            payload.get("status") != "P07_EXECUTION_SMOKE_COMPLETE"
            or payload.get("synthetic") is not False
        ):
            raise ValueError("QD history must be a completed non-synthetic execution")
        if payload.get("selection_partition") != "train":
            raise ValueError("QD history may only use train-scene execution receipts")
        if payload.get("calibration_only_timeout_probe") is True:
            raise ValueError("calibration-only timeout probes cannot enter QD history")
        if payload.get("split_manifest_sha256") != split_manifest_sha256:
            raise ValueError("QD history record does not belong to the frozen train split")
        if payload.get("fleet_size") != FORMAL_FLEET_SIZE:
            raise ValueError("QD history does not match the formal four-CF2X contract")
        recorded_hash = payload.get("runtime_record_sha256")
        unsigned = dict(payload)
        unsigned.pop("runtime_record_sha256", None)
        if not isinstance(recorded_hash, str) or canonical_sha256(unsigned) != recorded_hash:
            raise ValueError("QD history runtime record hash is invalid")
        source_runtime_record_hashes.append(recorded_hash)
        scene_id = payload.get("scene_id")
        if not isinstance(scene_id, str) or not scene_id:
            raise ValueError("QD history scene ID is invalid")
        calibration_mode = payload.get("qd_calibration_mode")
        if (
            calibration_mode is not None
            and calibration_mode not in HM3D_QD_CALIBRATION_INTENT_MODES
        ):
            raise ValueError("QD history calibration mode is invalid")
        if payload.get("strategy") == "qd_calibration" and calibration_mode is None:
            raise ValueError("QD calibration history record lacks its public intent mode")
        qd = payload.get("realised_qd")
        if not isinstance(qd, dict) or not isinstance(qd.get("admissions"), list):
            raise ValueError("QD history lacks realised receipt admissions")
        for index, row in enumerate(qd["admissions"]):
            if not isinstance(row, dict) or row.get("feasible") is not True:
                continue
            if row.get("executed") is not True:
                raise ValueError("QD history admission must be an executed candidate")
            intent = _point(row.get("public_candidate_intent"), f"QD history intent {index}")
            raw_descriptor = row.get("descriptor")
            if not isinstance(raw_descriptor, dict):
                raise ValueError("QD history descriptor is missing")
            raw_candidate_features = row.get("candidate_descriptor_features")
            if not isinstance(raw_candidate_features, dict):
                raise ValueError("QD history lacks pre-registered descriptor-family features")
            descriptor = RealisedQDDescriptor(
                vertical_motion_ratio=float(raw_descriptor.get("vertical_motion_ratio")),
                team_spatial_dispersion=float(raw_descriptor.get("team_spatial_dispersion")),
                public_observation_complementarity=float(
                    raw_descriptor.get("public_observation_complementarity")
                ),
                schema_version=str(raw_descriptor.get("schema_version")),
            )
            public_quality = float(row.get("public_new_free_volume_m3"))
            public_cost = float(row.get("cost_energy_j"))
            candidate_id = row.get("candidate_id")
            manifest_hash = row.get("candidate_manifest_sha256")
            receipt_hash = row.get("execution_receipt_sha256")
            raw_footprint = row.get("public_new_free_voxel_keys")
            if not isinstance(candidate_id, str) or not candidate_id:
                raise ValueError("QD history candidate ID is invalid")
            for value, label in (
                (manifest_hash, "QD history candidate manifest hash"),
                (receipt_hash, "QD history execution receipt hash"),
            ):
                if not isinstance(value, str) or len(value) != 64:
                    raise ValueError(f"{label} is invalid")
                int(value, 16)
            if not math.isfinite(public_quality) or public_quality < 0.0:
                raise ValueError("QD history public quality is invalid")
            if not math.isfinite(public_cost) or public_cost < 0.0:
                raise ValueError("QD history public cost is invalid")
            if not isinstance(raw_footprint, list) or not raw_footprint:
                raise ValueError("QD history lacks a non-empty public execution footprint")
            footprint: list[tuple[int, int, int]] = []
            for key_index, raw_key in enumerate(raw_footprint):
                if (
                    not isinstance(raw_key, list)
                    or len(raw_key) != 3
                    or any(
                        not isinstance(value, int) or isinstance(value, bool) for value in raw_key
                    )
                ):
                    raise ValueError(
                        f"QD history public execution footprint key {key_index} is invalid"
                    )
                footprint.append((raw_key[0], raw_key[1], raw_key[2]))
            rows.append(
                (
                    intent,
                    descriptor,
                    public_quality,
                    public_cost,
                    candidate_id,
                    manifest_hash,
                    receipt_hash,
                    tuple(footprint),
                    scene_id,
                )
            )
            candidate_descriptor_features.append(
                ReceiptQDFeatureVector.from_dict(raw_candidate_features)
            )
            candidate_descriptor_feature_scenes.append(scene_id)
            if calibration_mode is not None:
                calibration_samples.append((calibration_mode, descriptor, scene_id))
    if len(rows) < MINIMUM_REALISED_QD_RECEIPTS_FOR_ADMISSION:
        raise ValueError(
            "QD history needs at least "
            f"{MINIMUM_REALISED_QD_RECEIPTS_FOR_ADMISSION} feasible train execution receipts"
        )
    if len({row[8] for row in rows}) < 2:
        raise ValueError("QD history needs receipts from at least two train scenes")
    descriptors = tuple(row[1] for row in rows)
    intents = tuple(row[0] for row in rows)
    footprints = tuple(row[7] for row in rows)
    richness = audit_realised_qd_richness(descriptors)
    alignment = audit_intent_realised_alignment(
        intents,
        descriptors,
        scene_ids=tuple(row[8] for row in rows),
    )
    footprint_separation = audit_realised_qd_footprint_separation(descriptors, footprints)
    descriptor_family_screen = audit_pre_registered_qd_descriptor_families(
        candidate_descriptor_features,
        footprints,
        candidate_descriptor_feature_scenes,
    )
    descriptors_by_manifest: dict[str, list[RealisedQDDescriptor]] = {}
    for row in rows:
        descriptors_by_manifest.setdefault(row[5], []).append(row[1])
    reproducibility = audit_realised_qd_reproducibility(descriptors_by_manifest)
    mode_contrast = audit_realised_qd_calibration_mode_contrasts(
        tuple(row[0] for row in calibration_samples),
        tuple(row[1] for row in calibration_samples),
        tuple(row[2] for row in calibration_samples),
    )
    if richness.status != "QD_DESCRIPTOR_ADMITTED":
        raise ValueError(f"QD history descriptor richness is not admitted: {richness.reasons}")
    if footprint_separation.status != "QD_FOOTPRINT_SEPARATION_ADMITTED":
        raise ValueError(
            "QD history footprints do not validate the descriptor semantics: "
            f"{footprint_separation.reasons}"
        )
    admission: dict[str, Any] = {
        "status": "QD_TRAIN_DESCRIPTOR_ADMITTED",
        "descriptor_schema_version": HM3D_REALISED_QD_SCHEMA_VERSION,
        "archive_spec_sha256": HM3D_REALISED_QD_ARCHIVE_SPEC.digest,
        "receipt_count": len(rows),
        "scene_ids": sorted({row[8] for row in rows}),
        "split_manifest_sha256": split_manifest_sha256,
        "source_runtime_record_sha256s": sorted(source_runtime_record_hashes),
        "richness_audit": richness.to_dict(),
        "intent_receipt_alignment": alignment.to_dict(),
        "footprint_separation_audit": footprint_separation.to_dict(),
        "descriptor_family_screen": descriptor_family_screen.to_dict(),
        "reproducibility_audit": reproducibility.to_dict(),
        "calibration_mode_contrast_audit": mode_contrast.to_dict(),
    }
    admission["train_descriptor_admission_sha256"] = canonical_sha256(admission)
    return tuple(rows), admission


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_transit_timing_contract(
    path: Path,
    *,
    expected_execution_profile: dict[str, object] | None = None,
) -> tuple[ConservativeTransitTimingModel, float]:
    payload = _read_object(path)
    if (
        payload.get("schema_version") != "hm3d-cf2x-transit-timing-calibration-v1"
        or payload.get("status") != "CALIBRATION_PASS"
        or not isinstance(payload.get("time_model"), dict)
    ):
        raise ValueError("transit time-model evidence is not a passed calibration artifact")
    observation_dwell_s = payload.get("observation_dwell_s")
    if (
        not isinstance(observation_dwell_s, (int, float))
        or isinstance(observation_dwell_s, bool)
        or not math.isfinite(float(observation_dwell_s))
        or float(observation_dwell_s) <= 0.0
    ):
        raise ValueError("transit calibration omits a positive observation dwell")
    execution_profile = payload.get("execution_profile")
    execution_profile_sha256 = payload.get("execution_profile_sha256")
    if expected_execution_profile is not None:
        if not isinstance(execution_profile, dict):
            raise ValueError("transit calibration omits its execution profile")
        if execution_profile_sha256 != canonical_sha256(execution_profile):
            raise ValueError("transit calibration execution-profile hash is invalid")
        if execution_profile != expected_execution_profile:
            mismatches = sorted(
                key
                for key in set(execution_profile) | set(expected_execution_profile)
                if execution_profile.get(key) != expected_execution_profile.get(key)
            )
            raise ValueError(
                "transit calibration execution profile does not match the current P07 "
                "runtime: "
                + ", ".join(mismatches)
            )
    return (
        ConservativeTransitTimingModel.from_dict(payload["time_model"]),
        float(observation_dwell_s),
    )


def _load_transit_timing_model(path: Path) -> ConservativeTransitTimingModel:
    """Compatibility helper for callers that only inspect the fitted model."""

    return _load_transit_timing_contract(path)[0]


def _current_transit_execution_profile(
    *,
    cf2x_usd_path: Path,
    fleet_size: int,
    physics_dt_s: float,
    arrival_tolerance_m: float,
    receipt_time_tolerance_s: float,
) -> dict[str, object]:
    return {
        "cf2x_usd_sha256": _sha256(cf2x_usd_path),
        "fleet_size": fleet_size,
        "physics_dt_s": physics_dt_s,
        "arrival_tolerance_m": arrival_tolerance_m,
        "receipt_time_tolerance_s": receipt_time_tolerance_s,
        "backend_id": cf2x.CF2X_EXECUTION_BACKEND_ID,
        "evidence_class": cf2x.CF2X_EXECUTION_EVIDENCE_CLASS,
        "controller_tracking": cf2x._controller_tracking_profile(),
    }


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite runtime evidence: {path}")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _progress_path(output: Path) -> Path:
    return output.with_name(f".{output.name}.progress.json")


def _write_decision_progress(
    output: Path,
    *,
    scene_id: str,
    strategy: str,
    action_budget_s: float,
    elapsed_physics_s: float,
    decisions: list[dict[str, Any]],
    samples: list[ExplorationMetricSample],
) -> None:
    """Preserve completed PhysX decisions before final episode assembly."""

    payload = {
        "schema_version": "hm3d-p07-decision-progress-v1",
        "status": "P07_DECISION_PROGRESS",
        "formal_result": False,
        "trainable": False,
        "claim_limit": (
            "Crash-recovery engineering evidence only; final metrics, next-state "
            "transitions and formal eligibility require the completed P07 receipt."
        ),
        "scene_id": scene_id,
        "strategy": strategy,
        "action_budget_s": action_budget_s,
        "elapsed_physics_s": elapsed_physics_s,
        "decision_count": len(decisions),
        "decisions": decisions,
        "metric_samples": [
            {
                "timestamp_s": sample.timestamp_s,
                "explored_free_volume_m3": sample.explored_free_volume_m3,
                "true_free_volume_m3": sample.true_free_volume_m3,
                "predicted_free_volume_m3": sample.predicted_free_volume_m3,
                "hallucinated_free_volume_m3": sample.hallucinated_free_volume_m3,
                "coverage_fraction": sample.coverage_fraction,
            }
            for sample in samples
        ],
    }
    payload["progress_record_sha256"] = canonical_sha256(payload)
    write_json_atomic(_progress_path(output), payload)


def _point(raw: Any, label: str) -> tuple[float, float, float]:
    if not isinstance(raw, (list, tuple)) or len(raw) != 3:
        raise ValueError(f"{label} must contain three coordinates")
    point = tuple(float(value) for value in raw)
    if not all(math.isfinite(value) for value in point):
        raise ValueError(f"{label} must be finite")
    return point


def _paths(args: argparse.Namespace) -> dict[str, Path]:
    paths = {
        "collision": args.collision_usd.expanduser().resolve(),
        "start_resets": args.start_reset_json.expanduser().resolve(),
        "flight": args.flight_space_audit.expanduser().resolve(),
        "p03": args.p03_artifact.expanduser().resolve(),
        "p04": args.p04_artifact.expanduser().resolve(),
        "p05": args.p05_artifact.expanduser().resolve(),
        "p06": args.p06_artifact.expanduser().resolve(),
        "timing": args.transit_time_model_json.expanduser().resolve(),
        "communication": args.communication_contract_json.expanduser().resolve(),
        "cf2x": args.cf2x_usd.expanduser().resolve(),
        "output": args.output.expanduser().resolve(),
    }
    for name, path in paths.items():
        if name != "output" and not path.is_file():
            raise FileNotFoundError(f"missing {name}: {path}")
    if paths["output"].exists():
        raise FileExistsError(f"refusing to overwrite runtime evidence: {paths['output']}")
    return paths


def _p03_row(p03: dict[str, Any], scene_id: str) -> dict[str, Any]:
    payload = _artifact_payload(p03, "P03")
    scenes = payload.get("scenes")
    if not isinstance(scenes, list):
        raise ValueError("P03 artifact lacks scene rows")
    rows = [row for row in scenes if isinstance(row, dict) and row.get("scene_id") == scene_id]
    if len(rows) != 1:
        raise ValueError("P03 artifact does not contain exactly one matching scene")
    row = rows[0]
    if (
        row.get("free_flight_validated") is not True
        or row.get("collision_replay_passed") is not True
    ):
        raise ValueError("P03 scene has not passed real free-flight and collision replay")
    return row


def _contract_hashes(
    *, p04: dict[str, Any], p06: dict[str, Any], p03_row: dict[str, Any], scene_id: str
) -> tuple[str, str, SensorProfile]:
    p04_payload = _artifact_payload(p04, "P04")
    p06_payload = _artifact_payload(p06, "P06")
    public_hash = p04_payload.get("public_contract_sha256")
    denominator_hash = p04_payload.get("evaluation_denominator_sha256")
    if not isinstance(public_hash, str) or not isinstance(denominator_hash, str):
        raise ValueError("P04 hashes are missing")
    int(public_hash, 16)
    int(denominator_hash, 16)
    episodes = p04_payload.get("episodes")
    if not isinstance(episodes, list) or not any(
        isinstance(row, dict)
        and row.get("scene_id") == scene_id
        and row.get("source_observation_binding") is True
        for row in episodes
    ):
        raise ValueError("P04 has no source-bound public observation row for this scene")
    selected = p06_payload.get("selected_profile")
    if not isinstance(selected, dict):
        raise ValueError("P06 selected profile is missing")
    profile = SensorProfile.from_dict(selected)
    if profile.mode != "sparse_range_3d":
        raise ValueError("P07 formal exploration requires the P06 sparse-range selection")
    if p03_row.get("resolution_m") != 0.25 or p03_row.get("vehicle_clearance_m") != 0.3:
        raise ValueError("P03 formal scene uses an unexpected scoring geometry contract")
    return public_hash, denominator_hash, profile


def _frozen_split_manifest_hash(p05: dict[str, Any], *, scene_id: str, split: str) -> str:
    """Bind each worker and QD history row to the immutable P05 scene split."""

    payload = _artifact_payload(p05, "P05")
    assignments = payload.get("scene_assignments")
    declared_hash = payload.get("split_manifest_sha256")
    if not isinstance(assignments, list) or not isinstance(declared_hash, str):
        raise ValueError("P05 scene split artifact is incomplete")
    rows: list[dict[str, str]] = []
    for assignment in assignments:
        if not isinstance(assignment, dict):
            raise ValueError("P05 scene assignment is malformed")
        row = {field: assignment.get(field) for field in ("scene_id", "split", "asset_sha256")}
        if any(not isinstance(value, str) or not value for value in row.values()):
            raise ValueError("P05 scene assignment fields are malformed")
        if len(row["asset_sha256"]) != 64:
            raise ValueError("P05 scene assignment asset hash is malformed")
        int(row["asset_sha256"], 16)
        rows.append(row)
    if canonical_sha256(sorted(rows, key=lambda row: row["scene_id"])) != declared_hash:
        raise ValueError("P05 split manifest hash does not match its scene assignments")
    matching = [row for row in rows if row["scene_id"] == scene_id]
    if len(matching) != 1 or matching[0]["split"] != split:
        raise ValueError("P07 scene and requested partition disagree with P05 freeze")
    return declared_hash


def _initial_position_candidates(
    source: dict[str, Any],
    *,
    p03_row: dict[str, Any],
    collision_usd_sha256: str,
) -> tuple[tuple[float, float, float], ...]:
    """Load only a dedicated P07 environment reset manifest.

    P04 positions calibrate sparse range receipts and are evaluator-side.  They
    must never double as P07 starts: their count and spatial design differ,
    and that would couple environment initialization to sensor calibration.
    """

    if source.get("schema_version") != P07_START_RESET_SCHEMA_VERSION:
        raise ValueError(
            "P07 requires a dedicated start-reset manifest, never P04 calibration views"
        )
    if source.get("status") != "P07_START_RESET_CANDIDATES_READY":
        raise ValueError("P07 start-reset manifest is not ready")
    if source.get("synthetic") is not False or source.get("formal_result") is not False:
        raise ValueError("P07 start-reset manifest is not admissible environment evidence")
    if source.get("evidence_class") != "environment_reset_pre_registration":
        raise ValueError("P07 start-reset manifest has the wrong evidence class")
    if source.get("method_visible") is not False:
        raise ValueError("P07 start-reset generator details must remain method-invisible")
    if source.get("source_glb_sha256") != p03_row.get("source_geometry_sha256"):
        raise ValueError("P07 start-reset source geometry differs from P03")
    if source.get("collision_usd_sha256") != collision_usd_sha256:
        raise ValueError("P07 start-reset collision geometry differs from P03 runtime")
    if source.get("flight_space_manifest_hash") != p03_row.get("flight_space_manifest_hash"):
        raise ValueError("P07 start-reset flight-space geometry differs from P03")
    recorded_hash = source.get("start_reset_sha256")
    unsigned = dict(source)
    unsigned.pop("start_reset_sha256", None)
    if not isinstance(recorded_hash, str) or canonical_sha256(unsigned) != recorded_hash:
        raise ValueError("P07 start-reset manifest hash is invalid")
    candidates = source.get("candidates")
    if not isinstance(candidates, list) or source.get("candidate_count") != len(candidates):
        raise ValueError("P07 start-reset candidates are malformed")
    points: list[tuple[float, float, float]] = []
    candidate_ids: set[str] = set()
    for row in candidates:
        if not isinstance(row, dict) or not isinstance(row.get("candidate_id"), str):
            raise ValueError("P07 start-reset candidate is malformed")
        candidate_id = row["candidate_id"]
        if candidate_id in candidate_ids:
            raise ValueError("P07 start-reset candidates are duplicated")
        candidate_ids.add(candidate_id)
        points.append(_point(row.get("position_w_m"), "P07 start-reset position_w_m"))
    separation = float(source.get("minimum_pairwise_separation_m", 0.0))
    if separation <= 0.0:
        raise ValueError("P07 start-reset separation is invalid")
    if any(
        math.dist(left, right) < separation - 1.0e-9
        for index, left in enumerate(points)
        for right in points[index + 1 :]
    ):
        raise ValueError("P07 start-reset candidates violate their declared separation")
    if len(points) < FORMAL_FLEET_SIZE * 2:
        raise ValueError("P07 start-reset manifest is too small for the formal fleet")
    return tuple(points)


def _select_connected_initial_positions(
    candidates: tuple[tuple[float, float, float], ...],
    graph_for_positions: Any,
) -> tuple[tuple[float, float, float], ...]:
    """Choose a pre-audited, separated and relay-connected common reset.

    The only query here is the same real range/LOS communication telemetry
    later recorded by the executor.  It reads neither the evaluator ESDF nor
    any target truth, and is run once before all methods face an identical
    reset.  A greedy connected expansion keeps the formal four-CF2X admission
    bounded rather than enumerating every view combination.
    """

    if len(candidates) < FORMAL_FLEET_SIZE * 2:
        raise ValueError("initial position candidates do not satisfy the frozen fleet contract")
    for seed_index, seed in enumerate(candidates):
        selected = [seed]
        remaining = [
            point
            for index, point in enumerate(candidates)
            if index != seed_index and math.dist(point, seed) >= 0.75
        ]
        while len(selected) < FORMAL_FLEET_SIZE:
            next_point = next(
                (
                    point
                    for point in remaining
                    if all(math.dist(point, existing) >= 0.75 for existing in selected)
                    and graph_for_positions(tuple((*selected, point))).fully_relay_connected
                ),
                None,
            )
            if next_point is None:
                break
            selected.append(next_point)
            remaining.remove(next_point)
        if len(selected) == FORMAL_FLEET_SIZE:
            return tuple(selected)
    raise ValueError("public initial-position source has no relay-connected fleet reset")


def _bootstrap_manifest(
    context: PublicMethodContext,
    positions: tuple[tuple[float, float, float], ...],
    transit_timing: Any,
    *,
    observe_dwell_s: float,
) -> CandidateFragmentManifest:
    """Build the shared physical sensing action before any selector ranks.

    A cold-start map cannot honestly authorize a directional frontier.  The
    protocol therefore gives every method the same short hover-and-measure
    action and charges it to the episode clock.  The two equal path points are
    an explicit hold command for the CF2X executor, not an unrecorded reset or
    a geometry query.
    """

    fragments: list[FragmentInstance] = []
    total_cost = 0.0
    for index, position in enumerate(positions):
        agent_id = f"uav{index}"
        transit_duration = transit_timing.estimate_seconds((position, position))
        observation_end = transit_duration + observe_dwell_s
        total_cost += transit_duration
        fragments.extend(
            (
                FragmentInstance(
                    instance_fragment_id=f"bootstrap-{agent_id}-hold",
                    type_signature=FragmentTypeSignature("transit", (("bootstrap", 1.0),)),
                    episode_id=context.episode_id,
                    decision_id=context.decision_id,
                    agent_id=agent_id,
                    planned_start=0.0,
                    planned_end=transit_duration,
                    path=(position, position),
                    pose_mode="guarded_waypoint",
                    context_bucket="hm3d-public-bootstrap",
                ),
                FragmentInstance(
                    instance_fragment_id=f"bootstrap-{agent_id}-observe",
                    type_signature=FragmentTypeSignature("observation", (("bootstrap", 1.0),)),
                    episode_id=context.episode_id,
                    decision_id=context.decision_id,
                    agent_id=agent_id,
                    planned_start=transit_duration,
                    planned_end=observation_end,
                    path=(position,),
                    pose_mode="dwell",
                    context_bucket="hm3d-public-bootstrap",
                ),
            )
        )
    return CandidateFragmentManifest(
        candidate_id="hm3d-public-bootstrap",
        context_hash=context.digest,
        fragments=tuple(fragments),
        planned_descriptor=(0.0, 1.0, 0.0),
        feasible=True,
        quality_hint=0.0,
        cost_hint=total_cost,
        source="hm3d-public-bootstrap-v1",
        admission_reasons=(),
    )


def _public_frontiers_from_belief(
    positions: tuple[tuple[float, float, float], ...],
    belief: SparseVoxelBelief,
    *,
    decision_index: int,
    maximum_step_m: float,
    maximum_frontiers_per_agent: int = 8,
) -> tuple[PublicFrontier, ...]:
    """Build a bounded receding-horizon view set from public 3D frontiers.

    FUEL-style exploration clusters the free/unknown boundary before sampling
    viewpoints.  Treating every delivered range ray as an independent frontier
    made the guard solve hundreds of nearly identical routes per decision and
    gave the candidate limit no control over planning cost.  Here every target
    still comes only from the shared sparse belief.  The short endpoint is a
    receding-horizon step towards a known-free frontier viewpoint; the common
    runtime guard remains the sole static-geometry authority.
    """

    if maximum_frontiers_per_agent < 1:
        raise ValueError("maximum_frontiers_per_agent must be positive")
    clusters = extract_frontier_clusters(
        belief,
        config=FrontierExtractionConfig(
            min_cluster_voxels=1,
            max_viewpoints_per_cluster=8,
            height_band_m=1.0,
        ),
    )
    if not clusters:
        raise ValueError("public sparse belief exposes no free/unknown frontier cluster")

    maximum_gain_m3 = max(cluster.expected_gain_m3 for cluster in clusters)
    rows: list[PublicFrontier] = []
    for agent_index, position in enumerate(positions):
        agent_id = f"uav{agent_index}"
        candidates: dict[
            tuple[int, int, int],
            tuple[
                float,
                tuple[float, float, float],
                float,
                float,
                tuple[float, float, float],
            ],
        ] = {}
        for cluster in clusters:
            gain = cluster.expected_gain_m3 / maximum_gain_m3
            for viewpoint in cluster.viewpoint_candidates_m:
                direction = tuple(viewpoint[axis] - position[axis] for axis in range(3))
                distance = math.sqrt(sum(value * value for value in direction))
                if distance < 0.25:
                    continue
                unit = tuple(value / distance for value in direction)
                travel = min(maximum_step_m, distance)
                endpoint = tuple(position[axis] + unit[axis] * travel for axis in range(3))
                endpoint_key = tuple(int(round(value / 0.05)) for value in endpoint)
                utility = gain / (1.0 + distance)
                risk = 0.12 if abs(unit[2]) > 0.5 else 0.08
                previous = candidates.get(endpoint_key)
                # The grid key only deduplicates nearby intentions. Replacing
                # the endpoint with the key centre can lengthen a route beyond
                # the receipt-calibrated decision budget at the exact boundary.
                row = (utility, unit, gain, risk, endpoint)
                if previous is None or row[0] > previous[0]:
                    candidates[endpoint_key] = row

        if not candidates:
            raise ValueError(f"public frontier clusters expose no short movement for {agent_id}")
        remaining = sorted(
            candidates.items(),
            key=lambda item: (-item[1][0], item[0]),
        )
        selected: list[
            tuple[
                tuple[int, int, int],
                tuple[
                    float,
                    tuple[float, float, float],
                    float,
                    float,
                    tuple[float, float, float],
                ],
            ]
        ] = []
        while remaining and len(selected) < maximum_frontiers_per_agent:
            if not selected:
                chosen = remaining[0]
            else:
                chosen = max(
                    remaining,
                    key=lambda item: (
                        min(
                            1.0
                            - sum(
                                item[1][1][axis] * prior[1][1][axis] for axis in range(3)
                            )
                            for prior in selected
                        ),
                        item[1][0],
                        tuple(-value for value in item[0]),
                    ),
                )
            selected.append(chosen)
            remaining.remove(chosen)

        for rank, (_endpoint_key, (_, _unit, gain, risk, endpoint)) in enumerate(selected):
            if math.dist(position, endpoint) > maximum_step_m + 1.0e-9:
                raise RuntimeError("deduplicated public frontier exceeds its reachable step")
            rows.append(
                PublicFrontier(
                    frontier_id=f"d{decision_index:02d}-{agent_id}-r{rank:02d}",
                    position_m=endpoint,
                    information_gain=gain,
                    traversal_risk=risk,
                    source_agent_id=agent_id,
                )
            )
    if len(rows) < len(positions):
        raise ValueError(
            "public sparse belief exposes too few bounded team frontiers: "
            f"observed={len(rows)}, required={len(positions)}"
        )
    return tuple(rows)


def _aggregate_communication(
    round_rows: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not round_rows:
        raise ValueError("online episode has no communication rounds")
    telemetry_rates = {
        float(row["communication"]["telemetry_update_hz"]) for row in round_rows
    }
    if len(telemetry_rates) != 1:
        raise ValueError("online episode communication telemetry rate changed between decisions")
    total = sum(
        int(row["communication"]["relay_telemetry_sample_count"]) for row in round_rows
    )
    connected = sum(
        int(row["communication"]["relay_connected_telemetry_sample_count"])
        for row in round_rows
    )
    delivery_counts = {
        status: sum(
            int(row["message_delivery"]["outcome_counts_after_close"][status]) for row in round_rows
        )
        for status in ("DELIVERED", "DROPPED", "EXPIRED")
    }
    expected = sum(
        int(row["message_delivery"]["expected_recipient_outcomes"]) for row in round_rows
    )
    resolved = sum(
        int(row["message_delivery"]["resolved_recipient_outcomes"]) for row in round_rows
    )
    if total < 1 or expected < 1:
        raise ValueError("online episode has no actual communication denominator")
    communication = {
        "telemetry_update_hz": telemetry_rates.pop(),
        "relay_telemetry_sample_count": total,
        "relay_connected_telemetry_sample_count": connected,
        "relay_connected_telemetry_sample_fraction": connected / total,
        "longest_sampled_disconnected_duration_s": max(
            float(row["communication"]["longest_sampled_disconnected_duration_s"])
            for row in round_rows
        ),
        "final_graph": round_rows[-1]["communication"]["final_graph"],
        "delivered_count": delivery_counts["DELIVERED"],
        "dropped_count": delivery_counts["DROPPED"],
        "expired_count": delivery_counts["EXPIRED"],
        "outcome_count": resolved,
    }
    delivery = {
        "outcome_counts_after_close": delivery_counts,
        "expected_recipient_outcomes": expected,
        "resolved_recipient_outcomes": resolved,
        "maximum_delivery_age_s": max(
            float(row["message_delivery"]["maximum_delivery_age_s"]) for row in round_rows
        ),
    }
    return communication, delivery


class EvaluatorFreeOverlap(NamedTuple):
    public_voxel_count: int
    public_volume_m3: float
    consistent_volume_m3: float
    inconsistent_volume_m3: float
    touched_evaluator_voxel_count: int
    touched_free_evaluator_voxel_count: int
    overlap_piece_count: int
    grid_phase_offset_fraction: tuple[float, float, float]

    @property
    def conservation_error_m3(self) -> float:
        return abs(
            self.public_volume_m3 - self.consistent_volume_m3 - self.inconsistent_volume_m3
        )


def _evaluator_consistent_public_free(
    *,
    component: Any,
    grid_origin: Any,
    resolution_m: float,
    team_belief: SparseVoxelBelief,
) -> EvaluatorFreeOverlap:
    """Intersect public free-voxel cubes with the frozen evaluator volume.

    The method never sees this result.  It is evaluator-only scoring that
    distinguishes genuinely explored free volume from public free volume
    outside the frozen component.  Public and evaluator grids have independent
    origins.  A nearest-centre lookup is therefore invalid: in HM3D scene
    00626 the grids are exactly half a voxel out of phase and Python's banker
    rounding merged adjacent public voxels.  Exact axis-aligned overlap keeps
    the numerator invariant to grid phase and conserves all predicted volume.
    """

    shape = tuple(int(value) for value in component.shape)
    evaluator_resolution = float(resolution_m)
    public_resolution = float(team_belief.resolution_m)
    evaluator_boundary_origin = tuple(
        float(grid_origin[axis]) - 0.5 * evaluator_resolution for axis in range(3)
    )
    consistent_volume_m3 = 0.0
    inconsistent_volume_m3 = 0.0
    touched: set[tuple[int, int, int]] = set()
    touched_free: set[tuple[int, int, int]] = set()
    overlap_piece_count = 0
    for key in team_belief.free_keys():
        center = team_belief.voxel_center(key)
        axis_overlaps: list[list[tuple[int, float]]] = []
        for axis in range(3):
            public_lower = center[axis] - 0.5 * public_resolution
            public_upper = center[axis] + 0.5 * public_resolution
            first_index = math.floor(
                (public_lower - evaluator_boundary_origin[axis]) / evaluator_resolution
            )
            last_index = math.floor(
                (public_upper - evaluator_boundary_origin[axis]) / evaluator_resolution
            )
            overlaps: list[tuple[int, float]] = []
            for index in range(first_index, last_index + 1):
                evaluator_lower = (
                    evaluator_boundary_origin[axis] + index * evaluator_resolution
                )
                width = max(
                    0.0,
                    min(public_upper, evaluator_lower + evaluator_resolution)
                    - max(public_lower, evaluator_lower),
                )
                if width > 1.0e-12:
                    overlaps.append((index, width))
            if not overlaps:
                raise RuntimeError("public/evaluator voxel overlap vanished on one axis")
            axis_overlaps.append(overlaps)

        for x_index, x_width in axis_overlaps[0]:
            for y_index, y_width in axis_overlaps[1]:
                for z_index, z_width in axis_overlaps[2]:
                    index = (x_index, y_index, z_index)
                    overlap_volume_m3 = x_width * y_width * z_width
                    overlap_piece_count += 1
                    touched.add(index)
                    if all(0 <= index[axis] < shape[axis] for axis in range(3)) and bool(
                        component[index]
                    ):
                        consistent_volume_m3 += overlap_volume_m3
                        touched_free.add(index)
                    else:
                        inconsistent_volume_m3 += overlap_volume_m3

    public_voxel_count = team_belief.observed_free_count
    public_volume_m3 = public_voxel_count * public_resolution**3
    conservation_error_m3 = abs(
        public_volume_m3 - consistent_volume_m3 - inconsistent_volume_m3
    )
    if conservation_error_m3 > max(1.0e-10, public_volume_m3 * 1.0e-9):
        raise RuntimeError(
            "public/evaluator free-volume overlap does not conserve volume: "
            f"public={public_volume_m3}, consistent={consistent_volume_m3}, "
            f"inconsistent={inconsistent_volume_m3}"
        )
    phase = tuple(
        (
            (
                team_belief.origin_m[axis]
                + 0.5 * public_resolution
                - float(grid_origin[axis])
            )
            / evaluator_resolution
        )
        % 1.0
        for axis in range(3)
    )
    return EvaluatorFreeOverlap(
        public_voxel_count=public_voxel_count,
        public_volume_m3=public_volume_m3,
        consistent_volume_m3=consistent_volume_m3,
        inconsistent_volume_m3=inconsistent_volume_m3,
        touched_evaluator_voxel_count=len(touched),
        touched_free_evaluator_voxel_count=len(touched_free),
        overlap_piece_count=overlap_piece_count,
        grid_phase_offset_fraction=phase,
    )


def _metric_sample(
    *,
    timestamp_s: float,
    component: Any,
    grid_origin: Any,
    resolution_m: float,
    denominator_volume_m3: float,
    team_belief: SparseVoxelBelief,
) -> ExplorationMetricSample:
    overlap = _evaluator_consistent_public_free(
        component=component,
        grid_origin=grid_origin,
        resolution_m=resolution_m,
        team_belief=team_belief,
    )
    return ExplorationMetricSample(
        timestamp_s=timestamp_s,
        explored_free_volume_m3=overlap.consistent_volume_m3,
        true_free_volume_m3=denominator_volume_m3,
        predicted_free_volume_m3=overlap.public_volume_m3,
        hallucinated_free_volume_m3=overlap.inconsistent_volume_m3,
    )


def _select(
    strategy: str,
    state: PublicSearchState,
    pool: tuple[CandidateFragmentManifest, ...],
    *,
    random_key: int,
    single_rl_checkpoint: Path | None,
    marvel_checkpoint: Path | None,
    marl_ipp_checkpoint: Path | None,
    marl_ipp_source_root: Path,
    split_manifest_sha256: str,
    planned_qd_selector: PlannedQDSelector | None = None,
    realised_qd_selector: ReceiptGroundedQDSelector | None = None,
    public_exploration_need: PublicExplorationNeed | None = None,
    qd_calibration_mode: str | None = None,
) -> tuple[CandidateFragmentManifest, dict[str, Any]]:
    if strategy == "qd_calibration":
        if qd_calibration_mode not in HM3D_QD_CALIBRATION_INTENT_MODES:
            raise ValueError("QD calibration requires one declared public intent mode")
        legal = tuple(candidate for candidate in pool if candidate.feasible)
        if not legal:
            raise ValueError("QD calibration requires a feasible public candidate")
        axis, direction = {
            "vertical_low": (0, -1.0),
            "vertical_high": (0, 1.0),
            "dispersion_low": (1, -1.0),
            "dispersion_high": (1, 1.0),
            "complementarity_low": (2, -1.0),
            "complementarity_high": (2, 1.0),
        }[qd_calibration_mode]
        selected = min(
            legal,
            key=lambda candidate: (
                -direction * candidate.planned_descriptor[axis],
                candidate.manifest_hash,
            ),
        )
        return selected, {
            "selector": "train_only_qd_replay_calibration",
            "calibration_only": True,
            "public_intent_mode": qd_calibration_mode,
            "public_intent_axis": axis,
            "selected_candidate_id": selected.candidate_id,
            "selected_manifest_hash": selected.manifest_hash,
        }
    if strategy == "no_qd":
        legal = tuple(candidate for candidate in pool if candidate.feasible)
        if not legal:
            raise ValueError("no-QD selector requires a feasible public candidate")
        ranked = sorted(
            legal,
            key=lambda candidate: (
                -candidate.quality_hint / max(1.0e-9, candidate.cost_hint),
                candidate.manifest_hash,
            ),
        )
        selected = ranked[0]
        return selected, {
            "selector": "no_qd_public_quality_cost",
            "selected_candidate_id": selected.candidate_id,
            "selected_manifest_hash": selected.manifest_hash,
        }
    if strategy == "planned_qd":
        if planned_qd_selector is None:
            raise ValueError("planned-QD selector is not initialized")
        selected, selection = planned_qd_selector.select(pool)
        return selected, selection.to_dict()
    if strategy == "realised_qd":
        if realised_qd_selector is None:
            raise ValueError("realised-QD selector is not initialized")
        if public_exploration_need is None:
            raise ValueError("realised-QD selection requires current public exploration need")
        selected, selection = realised_qd_selector.select(
            pool,
            public_exploration_need=public_exploration_need,
        )
        return selected, selection.to_dict()
    if strategy == "single_rl":
        if single_rl_checkpoint is None:
            raise ValueError("single_rl requires a train-provenanced checkpoint")
        selected, selection = select_single_rl(
            state,
            pool,
            checkpoint_path=single_rl_checkpoint,
            expected_split_manifest_sha256=split_manifest_sha256,
        )
    elif strategy == "marvel_port":
        if marvel_checkpoint is None:
            raise ValueError("marvel_port requires a train-provenanced checkpoint")
        selected, selection = select_marvel_port(
            state,
            pool,
            checkpoint_path=marvel_checkpoint,
            expected_split_manifest_sha256=split_manifest_sha256,
        )
    elif strategy == "marl_ipp_port":
        if marl_ipp_checkpoint is None:
            raise ValueError("marl_ipp_port requires a train-provenanced checkpoint")
        selected, selection = select_marl_ipp_port(
            state,
            pool,
            checkpoint_path=marl_ipp_checkpoint,
            source_root=marl_ipp_source_root,
            expected_split_manifest_sha256=split_manifest_sha256,
        )
    elif strategy == "gvp_mrep_port":
        selected, selection = select_gvp_mrep_port(state, pool)
    else:
        selected, selection = select_public_baseline(strategy, pool, random_key=random_key)
    return selected, selection.to_dict()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    parser.add_argument("--collision-usd", required=True, type=Path)
    parser.add_argument("--start-reset-json", required=True, type=Path)
    parser.add_argument("--flight-space-audit", required=True, type=Path)
    parser.add_argument("--p03-artifact", required=True, type=Path)
    parser.add_argument("--p04-artifact", required=True, type=Path)
    parser.add_argument("--p05-artifact", required=True, type=Path)
    parser.add_argument("--p06-artifact", required=True, type=Path)
    parser.add_argument("--transit-time-model-json", required=True, type=Path)
    parser.add_argument(
        "--communication-contract-json",
        type=Path,
        default=ROOT / "configs" / "external" / "hm3d_p07_communication_contract.json",
    )
    parser.add_argument("--cf2x-usd", type=Path, default=cf2x.DRONE_USD)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--strategy",
        choices=(
            "random",
            "frontier_3d",
            "auction",
            "gvp_mrep_port",
            "single_rl",
            "marvel_port",
            "marl_ipp_port",
            "no_qd",
            "planned_qd",
            "realised_qd",
            "qd_calibration",
        ),
        required=True,
    )
    parser.add_argument("--single-rl-checkpoint", type=Path, default=None)
    parser.add_argument("--marvel-checkpoint", type=Path, default=None)
    parser.add_argument("--marl-ipp-checkpoint", type=Path, default=None)
    parser.add_argument(
        "--marl-ipp-source-root",
        type=Path,
        default=Path(
            os.environ.get(
                "AEROCITY_MARL_IPP_ROOT",
                str(ROOT / "external" / "marl_ipp"),
            )
        ),
    )
    parser.add_argument(
        "--qd-history",
        type=Path,
        action="append",
        default=None,
        help=(
            "One completed train-partition P07 receipt record. Repeat this option until the "
            "same-fleet history has at least twelve executed receipts across two scenes."
        ),
    )
    parser.add_argument(
        "--qd-calibration-mode",
        choices=HM3D_QD_CALIBRATION_INTENT_MODES,
        default=None,
        help=(
            "Train-only public replay mode used to calibrate realised-QD descriptor "
            "richness and repeatability. It is never a ranked baseline or a P07 result."
        ),
    )
    parser.add_argument("--candidate-limit", type=int, default=8)
    parser.add_argument("--decision-count", type=int, default=8)
    parser.add_argument("--action-budget-s", type=float, default=40.0)
    parser.add_argument("--lattice-step-m", type=float, default=1.0)
    parser.add_argument("--receipt-time-tolerance-s", type=float, default=0.25)
    parser.add_argument("--arrival-tolerance-m", type=float, default=0.10)
    parser.add_argument("--physics-dt-s", type=float, default=1.0 / 120.0)
    parser.add_argument(
        "--calibration-timeout-probe-s",
        type=float,
        default=None,
        help=(
            "Stop each decision executor at this shorter real deadline. This train-only "
            "engineering probe emits no RL transition and cannot enter QD history."
        ),
    )
    parser.add_argument("--random-key", type=int, default=20260802)
    # A persistent collector owns the single Isaac application and passes an
    # explicit worker argv. AppLauncher inspects process-global sys.argv while
    # registering its flags, so only let the standalone entry point add them.
    if argv is None:
        AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args(argv)


@functools.lru_cache(maxsize=8)
def _static_scene_artifacts(collision_usd: str) -> tuple[Any, dict[str, Any], dict[str, Any], Any]:
    """Cache immutable collision and evaluator geometry across batched episodes."""

    collision_path = Path(collision_usd)
    mesh = cf2x._load_collision_triangle_mesh(collision_path)
    arrays, rebuilt = build_enclosed_esdf(
        mesh,
        resolution_m=0.25,
        vehicle_clearance_m=0.3,
    )
    _, clearance, _ = cf2x._build_conservative_clearance_field(collision_path)
    return mesh, arrays, rebuilt, clearance


def main(args: argparse.Namespace, simulation_app: Any) -> int:
    import numpy as np
    import omni.physx
    import omni.usd
    import torch
    from isaaclab.sensors import ContactSensor, ContactSensorCfg
    from isaaclab.sim import PhysxCfg, SimulationCfg, SimulationContext
    from isaaclab_contrib.assets import Multirotor
    from pxr import Gf, UsdGeom

    runtime_wall_started = time.perf_counter()
    fleet_size = FORMAL_FLEET_SIZE
    if (
        args.candidate_limit < fleet_size
        or args.decision_count < 2
        or args.action_budget_s <= 0.0
        or args.lattice_step_m <= 0.0
        or args.physics_dt_s <= 0.0
        or args.arrival_tolerance_m <= 0.0
        or args.receipt_time_tolerance_s < 0.0
    ):
        raise ValueError("invalid P07 online exploration budget or controller argument")
    # The multirotor actuator samples its physical response constants from
    # configured ranges. Bind every simulator-side random source before asset
    # creation so a paired method comparison starts from the same dynamics.
    random.seed(args.random_key)
    np.random.seed(args.random_key % (2**32))
    torch.manual_seed(args.random_key)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.random_key)
    qd_strategy = args.strategy in {"planned_qd", "realised_qd"}
    qd_calibration = args.strategy == "qd_calibration"
    timeout_probe = args.calibration_timeout_probe_s is not None
    if timeout_probe and (
        args.split != "train"
        or args.strategy not in {"random", "frontier_3d", "auction", "gvp_mrep_port"}
        or not math.isfinite(args.calibration_timeout_probe_s)
        or args.calibration_timeout_probe_s <= 0.0
    ):
        raise ValueError(
            "calibration timeout probes require a positive deadline, train split and a "
            "non-learning baseline"
        )
    if qd_calibration and args.split != "train":
        raise ValueError("QD replay calibration may only run on the train partition")
    if qd_calibration and args.qd_calibration_mode is None:
        raise ValueError("QD replay calibration requires --qd-calibration-mode")
    if not qd_calibration and args.qd_calibration_mode is not None:
        raise ValueError("--qd-calibration-mode is only valid with qd_calibration")
    if (qd_strategy or qd_calibration) and args.candidate_limit < 6:
        raise ValueError("QD mechanism runs require at least six public candidates per decision")
    if qd_strategy and args.qd_history is None:
        raise ValueError("planned/realised-QD requires a completed train receipt history")
    paths = _paths(args)
    p03_row = _p03_row(_read_object(paths["p03"]), args.scene_id)
    public_contract_sha256, denominator_sha256, profile = _contract_hashes(
        p04=_read_object(paths["p04"]),
        p06=_read_object(paths["p06"]),
        p03_row=p03_row,
        scene_id=args.scene_id,
    )
    split_manifest_sha256 = _frozen_split_manifest_hash(
        _read_object(paths["p05"]),
        scene_id=args.scene_id,
        split=args.split,
    )
    flight = _read_object(paths["flight"])
    if flight.get("scene_id") != args.scene_id:
        raise ValueError("flight-space audit scene mismatch")
    flight_space = flight.get("flight_space")
    if not isinstance(flight_space, dict):
        raise ValueError("flight-space audit lacks flight-space payload")
    if flight.get("flight_space_manifest_hash") != p03_row.get("flight_space_manifest_hash"):
        raise ValueError("P03 and runtime flight-space manifests differ")
    if flight.get("collision_usd_sha256") != _sha256(paths["collision"]):
        raise ValueError("collision USD differs from P03 flight-space evidence")
    source = _read_object(paths["start_resets"])
    if source.get("scene_id") != args.scene_id:
        raise ValueError("P07 start-reset evidence scene mismatch")
    start_candidates = _initial_position_candidates(
        source,
        p03_row=p03_row,
        collision_usd_sha256=_sha256(paths["collision"]),
    )
    bounds_min = _point(flight_space.get("free_bounds_min_m"), "free_bounds_min_m")
    bounds_max = _point(flight_space.get("free_bounds_max_m"), "free_bounds_max_m")
    communication_contract = HM3DCommunicationContract.from_path(paths["communication"])
    transit_timing, observation_dwell_s = _load_transit_timing_contract(
        paths["timing"],
        expected_execution_profile=_current_transit_execution_profile(
            cf2x_usd_path=paths["cf2x"],
            fleet_size=fleet_size,
            physics_dt_s=args.physics_dt_s,
            arrival_tolerance_m=args.arrival_tolerance_m,
            receipt_time_tolerance_s=args.receipt_time_tolerance_s,
        ),
    )

    mesh, arrays, rebuilt, clearance = _static_scene_artifacts(str(paths["collision"]))
    if rebuilt["flight_space_manifest_hash"] != flight_space.get("flight_space_manifest_hash"):
        raise ValueError("rebuilt evaluator ESDF differs from frozen P03 flight space")
    free_mask = np.asarray(arrays["free_mask"], dtype=bool)
    denominator_volume_m3 = float(free_mask.sum()) * 0.25**3
    if not math.isclose(
        denominator_volume_m3,
        float(p03_row["free_flight_volume_m3"]),
        rel_tol=0.0,
        abs_tol=1.0e-9,
    ):
        raise ValueError("evaluator denominator does not match the P03 formal artifact")
    grid_origin = np.asarray(arrays["origin_center_m"], dtype=np.float64)
    clearance_oracle = cf2x._EvaluatorStaticClearance(clearance, mesh)

    context = omni.usd.get_context()
    context.new_stage()
    stage = context.get_stage()
    if stage is None:
        raise RuntimeError("Isaac Sim did not create a USD stage")
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    collision_root = UsdGeom.Xform.Define(stage, "/World/HM3DCollision")
    collision_root.GetPrim().GetReferences().AddReference(str(paths["collision"]))
    UsdGeom.Xform.Define(stage, "/World/P07Agents")
    for _ in range(12):
        simulation_app.update()
    sim = SimulationContext(
        SimulationCfg(
            dt=args.physics_dt_s,
            device=args.device,
            enable_scene_query_support=True,
            physx=PhysxCfg(enable_enhanced_determinism=True),
        )
    )
    sim.reset()
    scene_query = MemoizedRaycastClosestQuery(omni.physx.get_physx_scene_query_interface())
    starts = _select_connected_initial_positions(
        start_candidates,
        lambda positions: cf2x._initial_relay_graph(scene_query, positions),
    )
    initial_start_graph = cf2x._initial_relay_graph(scene_query, starts)
    if not initial_start_graph.fully_relay_connected:
        raise RuntimeError("selected public initial positions are not relay connected")

    for index, position in enumerate(starts):
        environment = UsdGeom.Xform.Define(stage, f"/World/P07Agents/Env_{index}")
        environment.AddTranslateOp().Set(Gf.Vec3d(*position))
    robot = Multirotor(cf2x._multirotor_cfg(paths["cf2x"], args.physics_dt_s))
    contact = ContactSensor(
        ContactSensorCfg(
            prim_path="/World/P07Agents/Env_.*/Robot/.*",
            track_pose=False,
            track_air_time=True,
            force_threshold=cf2x.CONTACT_HARD_FAIL_N,
            history_length=1,
            debug_vis=False,
        )
    )
    sim.reset()
    robot.update(float(sim.cfg.dt))
    root_pose = torch.tensor(
        [[*position, 1.0, 0.0, 0.0, 0.0] for position in starts],
        device=robot.device,
        dtype=torch.float32,
    )
    robot.reset()
    robot.write_root_pose_to_sim(root_pose)
    robot.write_root_velocity_to_sim(torch.zeros((fleet_size, 6), device=robot.device))
    robot.set_thrust_target(
        torch.full(
            (fleet_size, int(robot.num_thrusters)),
            cf2x.HOVER_THRUST_PER_ROTOR_N,
            device=robot.device,
        )
    )
    robot.write_data_to_sim()
    sim.forward()
    robot.update(float(sim.cfg.dt))
    contact.update(float(sim.cfg.dt), force_recompute=True)
    observed_start_positions = tuple(
        tuple(float(value) for value in row)
        for row in robot.data.root_pos_w.detach().cpu().tolist()
    )
    observed_start_speeds = tuple(
        float(value)
        for value in torch.linalg.norm(robot.data.root_lin_vel_w, dim=1).detach().cpu().tolist()
    )
    reset_position_errors = tuple(
        math.dist(expected, observed)
        for expected, observed in zip(starts, observed_start_positions, strict=True)
    )
    if max(reset_position_errors, default=math.inf) > 1.0e-4:
        raise RuntimeError("P07 CF2X reset does not match the pre-registered shared start poses")
    if max(observed_start_speeds, default=math.inf) > 1.0e-5:
        raise RuntimeError("P07 CF2X reset has non-zero initial linear velocity")
    initial_start_reset_witness = {
        "start_reset_manifest_sha256": _sha256(paths["start_resets"]),
        "selected_start_positions_m": [list(position) for position in starts],
        "observed_root_positions_m": [list(position) for position in observed_start_positions],
        "position_errors_m": list(reset_position_errors),
        "linear_speeds_mps": list(observed_start_speeds),
        "position_tolerance_m": 1.0e-4,
        "speed_tolerance_mps": 1.0e-5,
        "passed": True,
    }

    def new_backend(*, execution_deadline_s: float | None = None) -> Any:
        return cf2x.IsaacCF2XExecutionBackend(
            sim=sim,
            robot=robot,
            contact=contact,
            scene_query=scene_query,
            static_clearance_oracle=clearance_oracle,
            agent_order=tuple(f"uav{index}" for index in range(fleet_size)),
            bounds_min_m=bounds_min,
            bounds_max_m=bounds_max,
            arrival_tolerance_m=args.arrival_tolerance_m,
            execution_deadline_s=execution_deadline_s,
            communication_max_range_m=float(communication_contract.network["maximum_range_m"]),
            communication_base_latency_s=float(communication_contract.network["base_latency_s"]),
            communication_per_hop_latency_s=float(
                communication_contract.network["per_hop_latency_s"]
            ),
            communication_loss_probability=float(
                communication_contract.network["loss_probability"]
            ),
            communication_update_hz=float(
                communication_contract.network["telemetry_update_hz"]
            ),
            sparse_range_update_hz=profile.update_hz,
            communication_message_ttl_s=float(
                communication_contract.message_policy["time_to_live_s"]
            ),
            minimum_observation_dwell_s=observation_dwell_s,
        )

    root_context = PublicMethodContext(
        context_id=f"p07-online-{args.scene_id}-n{fleet_size}",
        episode_id=f"p07-online-{args.scene_id}-seed{args.random_key}-n{fleet_size}",
        decision_id="decision0",
        agent_features=tuple((f"uav{index}", (1.0, 1.0)) for index in range(fleet_size)),
        public_features=(("sparse_range_schedule_hz", profile.update_hz),),
        budget=(("time_remaining_s", args.action_budget_s),),
    )
    team_belief = SparseVoxelBelief(args.scene_id, "team", 0.25)
    agent_beliefs = {
        f"uav{index}": SparseVoxelBelief(args.scene_id, f"uav{index}", 0.25)
        for index in range(fleet_size)
    }
    samples = [
        _metric_sample(
            timestamp_s=0.0,
            component=free_mask,
            grid_origin=grid_origin,
            resolution_m=0.25,
            denominator_volume_m3=denominator_volume_m3,
            team_belief=team_belief,
        )
    ]
    current_positions = starts
    elapsed_s = 0.0
    round_duration_s = args.action_budget_s / args.decision_count
    round_debug: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    decision_wall_rows: list[dict[str, float | str]] = []
    pool_hashes: list[str] = []
    total_energy_j = 0.0
    total_collision_count = 0
    total_oob_count = 0
    total_failed_fragments = 0
    total_executed_fragments = 0
    receipt_hashes: list[str] = []
    realised_qd_archive = QDArchive(HM3D_REALISED_QD_ARCHIVE_SPEC)
    realised_qd_descriptors: list[RealisedQDDescriptor] = []
    realised_qd_intents: list[tuple[float, float, float]] = []
    realised_qd_footprints: list[tuple[tuple[int, int, int], ...]] = []
    realised_qd_admissions: list[dict[str, Any]] = []
    candidate_intent_audits: list[dict[str, Any]] = []
    value_protected_candidate_diversity_audits: list[dict[str, Any]] = []
    team_trajectory_diversity_audits: list[dict[str, Any]] = []
    planned_qd_selector: PlannedQDSelector | None = None
    realised_qd_selector: ReceiptGroundedQDSelector | None = None
    qd_history_summary: dict[str, Any] = {"mode": "none", "receipt_count": 0}
    # Every selected candidate becomes one receipt-bound training transition.
    # The same real transition may be replayed for multiple gradient updates;
    # no gradient step is allowed to manufacture a new PhysX interaction.
    decision_training_rows: list[dict[str, Any]] = []
    if qd_strategy:
        assert args.qd_history is not None
        history_paths = tuple(path.expanduser().resolve() for path in args.qd_history)
        history, train_descriptor_admission = _load_train_qd_history(
            history_paths,
            split_manifest_sha256=split_manifest_sha256,
        )
        qd_history_summary = {
            "mode": "planned_intent" if args.strategy == "planned_qd" else "receipt_grounded",
            "paths": [str(path) for path in history_paths],
            "sha256s": [_sha256(path) for path in history_paths],
            "receipt_count": len(history),
            "source_partition": "train",
            "source_scene_count": len({row[8] for row in history}),
            "train_descriptor_admission": train_descriptor_admission,
        }
        if args.strategy == "planned_qd":
            planned_qd_selector = PlannedQDSelector(
                QDArchive(HM3D_REALISED_QD_ARCHIVE_SPEC),
                utility_slack=QD_UTILITY_SLACK,
            )
            for history_index, (intent, _, quality, cost, *_) in enumerate(history):
                planned_qd_selector.observe_intent(
                    intent,
                    public_quality=quality,
                    public_cost=cost,
                    source_id=f"trainhistory{history_index}",
                )
        else:
            realised_qd_selector = ReceiptGroundedQDSelector(
                realised_qd_archive,
                utility_slack=QD_UTILITY_SLACK,
            )
            for history_index, (
                intent,
                descriptor,
                quality,
                cost,
                candidate_id,
                manifest_hash,
                receipt_hash,
                _footprint,
                _,
            ) in enumerate(history):
                realised_qd_archive.add_or_update(
                    Elite(
                        candidate_id=f"trainhistory{history_index}-{candidate_id}",
                        manifest_hash=manifest_hash,
                        behavior_hash=receipt_hash,
                        realised_descriptor=descriptor.values,
                        quality=quality,
                        cost=cost,
                        feasible=True,
                        source="hm3d-train-receipt-history",
                    )
                )
                realised_qd_selector.observe_intent(
                    intent,
                    descriptor,
                    public_quality=quality,
                    public_cost=cost,
                    execution_receipt_sha256=receipt_hash,
                )
    terminal_outcome = "budget_exhausted"

    def absorb_receipts(
        backend: Any,
        *,
        stage_id: str,
        timestamp_offset_s: float,
        communication_audit: dict[str, Any],
    ) -> tuple[PublicRangeRayReceipt, ...]:
        nonlocal team_belief
        if communication_audit.get("passed") is not True:
            raise RuntimeError("undelivered range-map updates cannot enter the shared belief")
        delivery = backend.engineering_diagnostics.get("message_delivery")
        if not isinstance(delivery, dict):
            raise RuntimeError("CF2X backend omitted decision-boundary map-delivery evidence")
        sender_ids = delivery.get("public_map_sender_ids")
        if (
            not isinstance(sender_ids, list)
            or any(
                not isinstance(agent_id, str) or agent_id not in agent_beliefs
                for agent_id in sender_ids
            )
        ):
            raise RuntimeError("CF2X map-delivery evidence has invalid public senders")
        delivered_sender_ids = frozenset(sender_ids)
        stage_receipts: list[PublicRangeRayReceipt] = []
        for raw_receipt in backend.public_range_receipts:
            if raw_receipt.agent_id not in delivered_sender_ids:
                continue
            # Each isolated executor starts its local frame clock at zero.  The
            # stage prefix makes the physical observation identity unique in
            # the episode-level public belief without changing its content.
            shifted = PublicRangeRayReceipt(
                observation_id=f"{stage_id}-{raw_receipt.observation_id}",
                agent_id=raw_receipt.agent_id,
                timestamp_s=timestamp_offset_s + raw_receipt.timestamp_s,
                origin_m=raw_receipt.origin_m,
                endpoint_m=raw_receipt.endpoint_m,
                hit_occupied=raw_receipt.hit_occupied,
            )
            stage_receipts.append(shifted)
            agent_beliefs[shifted.agent_id].integrate_ray(shifted)
        team_belief = SparseVoxelBelief(args.scene_id, "team", 0.25)
        for belief in agent_beliefs.values():
            team_belief.merge_public(belief)
        if not stage_receipts:
            # A dropped segment delta is a valid communication outcome.  The
            # next decision receives no new map evidence, rather than silently
            # receiving raw rays that never entered the public fusion state.
            return ()
        return tuple(stage_receipts)

    setup_wall_s = time.perf_counter() - runtime_wall_started
    bootstrap_wall_started = time.perf_counter()
    bootstrap_context = replace(root_context, decision_id="bootstrap")
    bootstrap_manifest = _bootstrap_manifest(
        bootstrap_context,
        starts,
        transit_timing,
        observe_dwell_s=observation_dwell_s,
    )
    bootstrap_duration_s = max(fragment.planned_end for fragment in bootstrap_manifest.fragments)
    if bootstrap_duration_s >= args.action_budget_s:
        raise ValueError("P07 action budget cannot accommodate the public sensing bootstrap")
    bootstrap_token = authorize_manifest(
        bootstrap_context,
        (bootstrap_manifest,),
        (True,),
        0,
        token_id=f"p07-online-bootstrap-token-{uuid.uuid4().hex}",
        issued_at=0.0,
        duration=bootstrap_duration_s,
    )
    bootstrap_backend = new_backend()
    bootstrap_ledger = execute_hm3d_manifest(
        bootstrap_manifest,
        bootstrap_token,
        bootstrap_backend,
        time_tolerance_s=args.receipt_time_tolerance_s,
        command_path_tolerance_m=0.25,
    )
    bootstrap_communication = bootstrap_backend.engineering_diagnostics["communication"]
    bootstrap_delivery = bootstrap_backend.engineering_diagnostics["message_delivery"]
    if not isinstance(bootstrap_communication, dict) or not isinstance(bootstrap_delivery, dict):
        raise RuntimeError("CF2X bootstrap omitted communication denominators")
    bootstrap_communication_audit = communication_contract.audit_worker_evidence(
        bootstrap_communication, bootstrap_delivery
    )
    if bootstrap_communication_audit["passed"] is not True:
        raise RuntimeError(
            "public sparse-range bootstrap violates the frozen communication contract: "
            f"{json.dumps(bootstrap_communication_audit, sort_keys=True)}"
        )
    latest_public_receipts = absorb_receipts(
        bootstrap_backend,
        stage_id="bootstrap",
        timestamp_offset_s=0.0,
        communication_audit=bootstrap_communication_audit,
    )
    bootstrap_elapsed_s = max(
        (receipt.actual_end for receipt in bootstrap_ledger.receipts if receipt.executed),
        default=bootstrap_duration_s,
    )
    if (
        bootstrap_ledger.failed_fragment_count
        or bootstrap_ledger.collision_count
        or bootstrap_ledger.out_of_bounds_count
        or bootstrap_ledger.static_clearance_contract_violation_count
        or bootstrap_elapsed_s <= 0.0
    ):
        raise RuntimeError("public sparse-range bootstrap did not complete physically")
    elapsed_s = bootstrap_elapsed_s
    current_positions = bootstrap_backend.final_root_positions_m
    if len(current_positions) != fleet_size:
        raise RuntimeError("CF2X bootstrap omitted final physical positions")
    round_debug.append(
        {"communication": bootstrap_communication, "message_delivery": bootstrap_delivery}
    )
    total_energy_j += bootstrap_ledger.total_energy_used_j
    total_collision_count += bootstrap_ledger.collision_count
    total_oob_count += bootstrap_ledger.out_of_bounds_count
    total_failed_fragments += bootstrap_ledger.failed_fragment_count
    total_executed_fragments += bootstrap_ledger.executed_fragment_count
    receipt_hashes.extend(receipt.digest for receipt in bootstrap_ledger.receipts)
    samples.append(
        _metric_sample(
            timestamp_s=elapsed_s,
            component=free_mask,
            grid_origin=grid_origin,
            resolution_m=0.25,
            denominator_volume_m3=denominator_volume_m3,
            team_belief=team_belief,
        )
    )
    bootstrap = {
        "manifest_hash": bootstrap_manifest.manifest_hash,
        "public_observation_frame_count": len(bootstrap_backend.public_range_frames),
        "public_range_ray_count": len(latest_public_receipts),
        "elapsed_physics_s": elapsed_s,
        "execution": bootstrap_ledger.to_public_dict(),
    }
    bootstrap_wall_s = time.perf_counter() - bootstrap_wall_started
    bootstrap_auc_contribution = 0.0
    for previous, current in zip(samples, samples[1:], strict=False):
        bootstrap_auc_contribution += (
            0.5
            * (current.timestamp_s - previous.timestamp_s)
            * (previous.coverage_fraction + current.coverage_fraction)
            / args.action_budget_s
        )
    round_duration_s = (args.action_budget_s - elapsed_s) / args.decision_count

    for decision_index in range(args.decision_count):
        if elapsed_s >= args.action_budget_s - 1.0e-9:
            break
        decision_wall_started = time.perf_counter()
        planning_wall_started = decision_wall_started
        # Fragment timestamps are local to one action token.  The episode
        # clock is retained in the public remaining-budget field and in the
        # worker record; passing its non-zero value into the executor would
        # compare a local PhysX receipt against a previous round's timestamp.
        decision_context = replace(
            root_context,
            decision_id=f"decision{decision_index}",
            budget=(("time_remaining_s", args.action_budget_s - elapsed_s),),
        )
        belief_before_hash = team_belief.content_sha256
        initial_graph_wall_started = time.perf_counter()
        initial_graph = cf2x._initial_relay_graph(scene_query, current_positions)
        initial_graph_wall_s = time.perf_counter() - initial_graph_wall_started
        decision_duration_s = min(round_duration_s, args.action_budget_s - elapsed_s)
        reachable_path_length_m = receipt_calibrated_path_length_budget_m(
            decision_duration_s=decision_duration_s,
            observe_dwell_s=observation_dwell_s,
            transit_timing_model=transit_timing,
        )
        effective_frontier_step_m = min(args.lattice_step_m, reachable_path_length_m)
        if effective_frontier_step_m < 0.25:
            raise RuntimeError(
                "receipt-calibrated decision window cannot support the minimum public "
                "frontier step: "
                f"decision_duration_s={decision_duration_s:.6f}, "
                f"reachable_path_length_m={reachable_path_length_m:.6f}"
            )
        frontier_wall_started = time.perf_counter()
        public_frontiers = _public_frontiers_from_belief(
            current_positions,
            team_belief,
            decision_index=decision_index,
            maximum_step_m=effective_frontier_step_m,
        )
        frontier_wall_s = time.perf_counter() - frontier_wall_started
        state = PublicSearchState(
            context=decision_context,
            agents=tuple(
                PublicAgentPose(
                    f"uav{index}",
                    current_positions[index],
                    1.0,
                    sum(initial_graph.adjacency[index]),
                )
                for index in range(fleet_size)
            ),
            frontiers=public_frontiers,
            decision_start_s=0.0,
            decision_duration_s=decision_duration_s,
            transit_timing_model=transit_timing,
            observe_dwell_s=observation_dwell_s,
            communication_range_m=float(communication_contract.network["maximum_range_m"]),
        )
        route_cache: dict[
            tuple[str, tuple[tuple[float, float, float], ...]],
            tuple[Any, dict[str, object]],
        ] = {}
        route_guard_records: list[dict[str, object]] = []
        route_guard_timing = {"unique_wall_s": 0.0, "unique_query_count": 0}
        joint_guard_timing = {"wall_s": 0.0, "call_count": 0}
        joint_guard_records: list[dict[str, object]] = []
        public_route_nodes = tuple(frontier.position_m for frontier in state.frontiers)

        def route_guard(
            agent_id: str,
            path: tuple[tuple[float, float, float], ...],
            *,
            cached_paths: dict[
                tuple[str, tuple[tuple[float, float, float], ...]],
                tuple[Any, dict[str, object]],
            ] = route_cache,
            public_nodes: tuple[tuple[float, float, float], ...] = public_route_nodes,
            records: list[dict[str, object]] = route_guard_records,
            timing: dict[str, float | int] = route_guard_timing,
        ) -> Any:
            cache_key = (agent_id, path)
            cached = cached_paths.get(cache_key)
            if cached is None:
                hit_events: list[dict[str, object]] = []
                query_wall_started = time.perf_counter()
                try:
                    guarded = cf2x._routed_guard(
                        scene_query,
                        clearance_oracle,
                        public_nodes,
                        agent_id,
                        path,
                        bounds_min,
                        bounds_max,
                        hit_events.append,
                        allow_public_reroute=False,
                    )
                finally:
                    timing["unique_wall_s"] += time.perf_counter() - query_wall_started
                    timing["unique_query_count"] += 1
                base_record = _route_guard_record(
                    agent_id=agent_id,
                    requested_path_m=path,
                    guarded=guarded,
                    events=hit_events,
                )
                cached_paths[cache_key] = (guarded, base_record)
                cache_hit = False
            else:
                guarded, base_record = cached
                cache_hit = True
            records.append(
                {
                    **base_record,
                    "request_index": len(records),
                    "cache_hit": cache_hit,
                }
            )
            return guarded

        def _joint_guard(
            manifest: CandidateFragmentManifest,
            *,
            records: list[dict[str, object]] = joint_guard_records,
        ) -> str | None:
            transit_fragments = tuple(
                fragment
                for fragment in manifest.fragments
                if fragment.type_signature.fragment_type == "transit"
            )
            endpoint_by_agent = {
                fragment.agent_id: tuple(fragment.path[-1])
                for fragment in transit_fragments
            }
            expected_agent_ids = tuple(f"uav{index}" for index in range(fleet_size))
            if tuple(sorted(endpoint_by_agent)) != expected_agent_ids:
                records.append(
                    {
                        "candidate_id": manifest.candidate_id,
                        "candidate_manifest_sha256": manifest.manifest_hash,
                        "endpoint_by_agent": endpoint_by_agent,
                        "reason": "incomplete_fleet_transit_endpoints",
                    }
                )
                return "incomplete_fleet_transit_endpoints"
            planned_team_diversity = audit_translation_invariant_team_trajectories(
                {fragment.agent_id: fragment.path for fragment in transit_fragments},
                roles_by_agent={
                    fragment.agent_id: str(
                        dict(fragment.type_signature.public_features).get(
                            "assignment_role", "explore"
                        )
                    )
                    for fragment in transit_fragments
                },
                scope="planned_guarded",
            )
            if planned_team_diversity.has_translated_duplicate:
                records.append(
                    {
                        "candidate_id": manifest.candidate_id,
                        "candidate_manifest_sha256": manifest.manifest_hash,
                        "endpoint_by_agent": endpoint_by_agent,
                        "team_trajectory_diversity": planned_team_diversity.to_dict(),
                        "reason": "translated_explorer_trajectory_copy",
                    }
                )
                return "translated_explorer_trajectory_copy"
            endpoint_graph = cf2x._initial_relay_graph(
                scene_query,
                tuple(endpoint_by_agent[f"uav{index}"] for index in range(fleet_size)),
            )
            if not endpoint_graph.fully_relay_connected:
                records.append(
                    {
                        "candidate_id": manifest.candidate_id,
                        "candidate_manifest_sha256": manifest.manifest_hash,
                        "endpoint_by_agent": endpoint_by_agent,
                        "final_relay_graph": endpoint_graph.to_dict(),
                        "reason": "final_relay_disconnected",
                    }
                )
                return "final_relay_disconnected"
            transit_routes = tuple(
                (
                    TimedStationary(
                        fragment.agent_id,
                        tuple(fragment.path[0]),
                        fragment.planned_start,
                        fragment.planned_end,
                    )
                    if dict(fragment.type_signature.public_features).get("assignment_role")
                    == "hold"
                    else TimedPolyline(
                        fragment.agent_id,
                        tuple(fragment.path),
                        fragment.planned_start,
                        fragment.planned_end,
                    )
                )
                for fragment in manifest.fragments
                if fragment.type_signature.fragment_type == "transit"
            )
            assessment = assess_synchronized_separation(
                transit_routes,
                minimum_separation_m=cf2x.CF2X_MIN_INTER_AGENT_SEPARATION_M,
            )
            reason = None if assessment.admitted else "synchronized_fleet_separation"
            records.append(
                {
                    "candidate_id": manifest.candidate_id,
                    "candidate_manifest_sha256": manifest.manifest_hash,
                    "endpoint_by_agent": endpoint_by_agent,
                    "final_relay_graph": endpoint_graph.to_dict(),
                    "separation_admitted": assessment.admitted,
                    "team_trajectory_diversity": planned_team_diversity.to_dict(),
                    "reason": reason,
                }
            )
            return reason

        def joint_guard(
            manifest: CandidateFragmentManifest,
            *,
            timing: dict[str, float | int] = joint_guard_timing,
        ) -> str | None:
            joint_wall_started = time.perf_counter()
            timing["call_count"] += 1
            try:
                return _joint_guard(manifest)
            finally:
                timing["wall_s"] += time.perf_counter() - joint_wall_started

        candidate_pool_wall_started = time.perf_counter()
        try:
            pool = tuple(
                build_public_candidate_pool(
                    state,
                    route_guard,
                    candidate_limit=args.candidate_limit,
                    joint_guard=joint_guard,
                    minimum_feasible_candidates=(
                        cf2x.P07_MINIMUM_EXECUTABLE_CANDIDATES
                    ),
                )
            )
        except ValueError as error:
            public_frontier_debug = [frontier.to_dict() for frontier in state.frontiers]
            first_hits = [
                record["first_blocking_hit"]
                for record in route_guard_records
                if record["first_blocking_hit"] is not None
            ]
            hit_classes = Counter(str(hit["hit_class"]) for hit in first_hits)
            hit_prims = Counter(str(hit["hit_prim_path"]) for hit in first_hits)
            raise CandidateRouteGuardError(
                str(error),
                {
                    "schema_version": "hm3d-p07-route-guard-failure-v1",
                    "decision_index": decision_index,
                    "public_frontiers": public_frontier_debug,
                    "route_request_count": len(route_guard_records),
                    "unique_route_count": len(route_cache),
                    "joint_guard_records": joint_guard_records,
                    "completed_decision_count": len(decisions),
                    "completed_decisions": decisions,
                    "completed_metric_samples": [
                        {
                            "timestamp_s": sample.timestamp_s,
                            "explored_free_volume_m3": sample.explored_free_volume_m3,
                            "true_free_volume_m3": sample.true_free_volume_m3,
                            "predicted_free_volume_m3": sample.predicted_free_volume_m3,
                            "hallucinated_free_volume_m3": sample.hallucinated_free_volume_m3,
                            "coverage_fraction": sample.coverage_fraction,
                        }
                        for sample in samples
                    ],
                    "elapsed_physics_s": elapsed_s,
                    "current_positions_m": current_positions,
                    "completed_decision_wall_rows": decision_wall_rows,
                    "failed_stage_wall_timing": {
                        "initial_communication_graph_wall_s": initial_graph_wall_s,
                        "frontier_extraction_wall_s": frontier_wall_s,
                        "candidate_pool_wall_s": time.perf_counter()
                        - candidate_pool_wall_started,
                        "route_guard_unique_wall_s": route_guard_timing["unique_wall_s"],
                        "joint_guard_wall_s": joint_guard_timing["wall_s"],
                        "joint_guard_call_count": joint_guard_timing["call_count"],
                    },
                    "first_hit_class_counts": dict(sorted(hit_classes.items())),
                    "first_hit_prim_path_counts": dict(sorted(hit_prims.items())),
                    "route_records": route_guard_records,
                },
            ) from error
        candidate_pool_wall_s = time.perf_counter() - candidate_pool_wall_started
        pool_digest = public_candidate_pool_hash(pool)
        pool_hashes.append(pool_digest)
        candidate_intent_audit = audit_public_candidate_intent_richness(pool)
        candidate_intent_audits.append(
            {
                "decision_id": decision_context.decision_id,
                "public_candidate_pool_hash": pool_digest,
                **candidate_intent_audit.to_dict(),
            }
        )
        value_protected_diversity_audit = audit_value_protected_candidate_diversity(
            pool,
            utility_slack=QD_UTILITY_SLACK,
        )
        value_protected_candidate_diversity_audits.append(
            {
                "decision_id": decision_context.decision_id,
                "public_candidate_pool_hash": pool_digest,
                **value_protected_diversity_audit.to_dict(),
            }
        )
        if (
            qd_strategy or qd_calibration
        ) and candidate_intent_audit.status != "QD_CANDIDATE_INTENT_ADMITTED":
            raise RuntimeError(
                "QD candidate repertoire is not admitted for this decision: "
                f"{json.dumps(candidate_intent_audit.to_dict(), sort_keys=True)}"
            )
        public_exploration_need = public_exploration_need_from_public_belief(
            team_belief,
            agent_free_voxel_keys={
                agent_id: belief.free_keys() for agent_id, belief in agent_beliefs.items()
            },
            agent_ids=tuple(agent_beliefs),
            spatial_reference_m=float(communication_contract.network["maximum_range_m"]),
            height_band_m=1.0,
        )
        planning_wall_s = time.perf_counter() - planning_wall_started
        selection_wall_started = time.perf_counter()
        selected, selection = _select(
            args.strategy,
            state,
            pool,
            random_key=args.random_key + decision_index,
            single_rl_checkpoint=(
                None if args.single_rl_checkpoint is None else args.single_rl_checkpoint.resolve()
            ),
            marvel_checkpoint=(
                None if args.marvel_checkpoint is None else args.marvel_checkpoint.resolve()
            ),
            marl_ipp_checkpoint=(
                None if args.marl_ipp_checkpoint is None else args.marl_ipp_checkpoint.resolve()
            ),
            marl_ipp_source_root=args.marl_ipp_source_root.expanduser().resolve(),
            split_manifest_sha256=split_manifest_sha256,
            planned_qd_selector=planned_qd_selector,
            realised_qd_selector=realised_qd_selector,
            public_exploration_need=public_exploration_need,
            qd_calibration_mode=args.qd_calibration_mode,
        )
        selection_wall_s = time.perf_counter() - selection_wall_started
        token = authorize_manifest(
            decision_context,
            pool,
            tuple(manifest.feasible for manifest in pool),
            tuple(manifest.manifest_hash for manifest in pool).index(selected.manifest_hash),
            token_id=f"p07-online-token-{uuid.uuid4().hex}",
            issued_at=0.0,
            duration=state.decision_duration_s,
        )
        if timeout_probe and args.calibration_timeout_probe_s >= state.decision_duration_s:
            raise ValueError(
                "calibration timeout deadline must be shorter than the decision token duration"
            )
        execution_wall_started = time.perf_counter()
        backend = new_backend(execution_deadline_s=args.calibration_timeout_probe_s)
        metric_sample_before = samples[-1]
        ledger = execute_hm3d_manifest(
            selected,
            token,
            backend,
            time_tolerance_s=args.receipt_time_tolerance_s,
            command_path_tolerance_m=0.25,
        )
        execution_wall_s = time.perf_counter() - execution_wall_started
        post_execution_wall_started = time.perf_counter()
        execution_calibration = _decision_execution_calibration_summary(
            backend, decision_id=decision_context.decision_id
        )
        realised_team_diversity = backend.engineering_diagnostics.get(
            "team_trajectory_diversity"
        )
        if not isinstance(realised_team_diversity, dict):
            raise RuntimeError("CF2X backend omitted realised team-trajectory diversity")
        duplicate_pair_count = realised_team_diversity.get("duplicate_pair_count")
        moving_explorer_count = realised_team_diversity.get("moving_explorer_count")
        if (
            not isinstance(duplicate_pair_count, int)
            or isinstance(duplicate_pair_count, bool)
            or duplicate_pair_count < 0
            or not isinstance(moving_explorer_count, int)
            or isinstance(moving_explorer_count, bool)
            or moving_explorer_count < 0
        ):
            raise RuntimeError("CF2X team-trajectory diversity denominators are malformed")
        decision_team_diversity = {
            "decision_id": decision_context.decision_id,
            **realised_team_diversity,
        }
        team_trajectory_diversity_audits.append(decision_team_diversity)
        communication = backend.engineering_diagnostics.get("communication")
        delivery = backend.engineering_diagnostics.get("message_delivery")
        if not isinstance(communication, dict) or not isinstance(delivery, dict):
            backend_error = backend.engineering_diagnostics.get("backend_exception")
            raise RuntimeError(
                "CF2X backend omitted communication denominators: "
                f"{backend_error if backend_error is not None else 'no backend exception recorded'}"
            )
        round_communication_audit = communication_contract.audit_worker_evidence(
            communication, delivery
        )
        if round_communication_audit["passed"] is not True:
            raise RuntimeError(
                "decision communication violates the frozen contract: "
                f"{json.dumps(round_communication_audit, sort_keys=True)}"
            )
        round_start_s = elapsed_s
        public_free_before = team_belief.observed_free_count
        public_free_keys_before = frozenset(team_belief.free_keys())
        latest_public_receipts = absorb_receipts(
            backend,
            stage_id=f"decision{decision_index}",
            timestamp_offset_s=round_start_s,
            communication_audit=round_communication_audit,
        )
        applied_paths: dict[str, list[tuple[float, float, float]]] = {
            f"uav{index}": [current_positions[index]] for index in range(fleet_size)
        }
        for receipt in ledger.receipts:
            applied = receipt.applied_fragment
            if not receipt.executed or applied is None:
                continue
            applied_paths[receipt.agent_id].extend(tuple(point) for point in applied.path)
        candidate_descriptor_features = receipt_qd_feature_vector_from_public_receipts(
            scene_id=args.scene_id,
            agent_ids=tuple(applied_paths),
            applied_paths_by_agent=applied_paths,
            range_receipts=latest_public_receipts,
            resolution_m=0.25,
            spatial_reference_m=float(communication_contract.network["maximum_range_m"]),
        )
        # v4 remains the currently proposed family.  The full pre-registered
        # feature vector is also bound into each receipt so train-only
        # calibration can reject v4 if a less redundant three-axis family is
        # stronger.  Validation never chooses this family.
        descriptor = realised_descriptor_from_public_receipts(
            scene_id=args.scene_id,
            agent_ids=tuple(applied_paths),
            applied_paths_by_agent=applied_paths,
            range_receipts=latest_public_receipts,
            resolution_m=0.25,
            spatial_reference_m=float(communication_contract.network["maximum_range_m"]),
        )
        workload_balance = public_observation_workload_balance_from_range_receipts(
            scene_id=args.scene_id,
            agent_ids=tuple(applied_paths),
            range_receipts=latest_public_receipts,
            resolution_m=0.25,
        )
        # FREE is intentionally revisable: a later occupied observation wins
        # over an earlier free ray.  Compare the fused public maps at the
        # decision boundary so raw segment rays cannot manufacture QD quality.
        public_new_free_footprint, public_revised_free_footprint = (
            public_free_voxel_transition(public_free_keys_before, team_belief.free_keys())
        )
        public_free_delta_m3 = len(public_new_free_footprint) * 0.25**3
        if team_belief.observed_free_count - public_free_before != (
            len(public_new_free_footprint) - len(public_revised_free_footprint)
        ):
            raise RuntimeError("public free-voxel delta is inconsistent with its decision snapshot")
        execution_complete = not (
            ledger.failed_fragment_count
            or ledger.collision_count
            or ledger.out_of_bounds_count
            or ledger.static_clearance_contract_violation_count
        )
        qd_feasible = (
            not timeout_probe
            and execution_complete
            and bool(public_new_free_footprint)
            and duplicate_pair_count == 0
        )
        qd_exclusion_reasons = (
            ["CALIBRATION_TIMEOUT_PROBE"]
            if timeout_probe
            else (
                []
                if qd_feasible
                else (
                    []
                    if not execution_complete
                    else (
                        ["TRANSLATED_EXPLORER_TRAJECTORY_COPY"]
                        if duplicate_pair_count
                        else ["NO_NEW_PUBLIC_FREE_VOXELS"]
                    )
                )
            )
        )
        behavior_hash = canonical_sha256(
            {
                "selected_manifest_hash": selected.manifest_hash,
                "receipt_hashes": [receipt.digest for receipt in ledger.receipts],
                "descriptor": descriptor.to_dict(),
                "candidate_descriptor_features": candidate_descriptor_features.to_dict(),
                "public_new_free_footprint": sorted(public_new_free_footprint),
            }
        )
        if args.strategy == "realised_qd":
            # This is evaluated after the flight, against the exact public
            # deficit available before selection.  It proves that an online
            # QD intervention did not merely predict a useful mode and then
            # execute an unrelated one under the CF2X/PhysX safety chain.
            predicted_descriptor = selection.get("selected_predicted_descriptor")
            if not isinstance(predicted_descriptor, list) or len(predicted_descriptor) != 3:
                raise RuntimeError("realised-QD selection omitted its predicted descriptor")
            predicted_alignment = public_exploration_need.alignment(predicted_descriptor)
            selected_alignment = selection.get("selected_need_alignment")
            if not isinstance(selected_alignment, (int, float)) or isinstance(
                selected_alignment, bool
            ):
                raise RuntimeError("realised-QD selection omitted its predicted need alignment")
            if abs(float(selected_alignment) - predicted_alignment) > 1.0e-9:
                raise RuntimeError("realised-QD predicted need alignment is inconsistent")
            realised_alignment = public_exploration_need.alignment(descriptor.values)
            selection["realised_descriptor"] = descriptor.to_dict()
            selection["realised_need_alignment"] = realised_alignment
            selection["need_alignment_prediction_error"] = abs(
                realised_alignment - predicted_alignment
            )
        if realised_qd_selector is not None:
            # The realised-QD selector owns the online archive update.  Keeping
            # this in one method prevents a predictor-only history from being
            # mistaken for a populated receipt-grounded repertoire.
            admission = realised_qd_selector.observe(
                selected,
                descriptor,
                public_quality=public_free_delta_m3,
                public_cost=ledger.total_energy_used_j,
                execution_receipt_sha256=behavior_hash,
                execution_feasible=qd_feasible,
            )
        else:
            # Non-QD branches still emit comparable receipt diagnostics, but
            # they never consult this archive to choose an action.
            admission = realised_qd_archive.add_or_update(
                Elite(
                    candidate_id=selected.candidate_id,
                    manifest_hash=selected.manifest_hash,
                    behavior_hash=behavior_hash,
                    realised_descriptor=descriptor.values,
                    quality=public_free_delta_m3,
                    cost=ledger.total_energy_used_j,
                    feasible=qd_feasible,
                    source=HM3D_REALISED_QD_SCHEMA_VERSION,
                )
            )
        realised_qd_record = {
            "candidate_id": selected.candidate_id,
            "candidate_manifest_sha256": selected.manifest_hash,
            "execution_receipt_sha256": behavior_hash,
            "executed": execution_complete,
            "public_candidate_intent": list(selected.planned_descriptor),
            "descriptor": descriptor.to_dict(),
            "candidate_descriptor_features": candidate_descriptor_features.to_dict(),
            "process_diagnostics": {
                "public_observation_workload_balance": workload_balance,
                "note": "diagnostic_only_not_a_qd_archive_axis",
            },
            "public_new_free_voxel_keys": [list(key) for key in sorted(public_new_free_footprint)],
            "public_revised_free_voxel_keys": [
                list(key) for key in sorted(public_revised_free_footprint)
            ],
            "public_revised_free_voxel_count": len(public_revised_free_footprint),
            "public_new_free_footprint_sha256": canonical_sha256(
                [list(key) for key in sorted(public_new_free_footprint)]
            ),
            "public_new_free_volume_m3": public_free_delta_m3,
            "quality_source": "public_sparse_range_receipts",
            "cost_energy_j": ledger.total_energy_used_j,
            "feasible": qd_feasible,
            "archive_exclusion_reasons": qd_exclusion_reasons,
            "archive_admission": {
                "admitted": admission.admitted,
                "reason": admission.reason,
                "cell": admission.cell,
                "replaced_manifest_hash": admission.replaced_manifest_hash,
                "revision": admission.revision,
            },
        }
        realised_qd_admissions.append(realised_qd_record)
        if qd_feasible:
            realised_qd_descriptors.append(descriptor)
            realised_qd_intents.append(tuple(selected.planned_descriptor))
            realised_qd_footprints.append(tuple(sorted(public_new_free_footprint)))
        round_elapsed_s = max((receipt.actual_end for receipt in ledger.receipts), default=0.0)
        if round_elapsed_s <= 0.0:
            raise RuntimeError("CF2X round has no positive physical duration")
        elapsed_s = min(args.action_budget_s, round_start_s + round_elapsed_s)
        samples.append(
            _metric_sample(
                timestamp_s=elapsed_s,
                component=free_mask,
                grid_origin=grid_origin,
                resolution_m=0.25,
                denominator_volume_m3=denominator_volume_m3,
                team_belief=team_belief,
            )
        )
        metric_sample_after = samples[-1]
        segment_duration_s = metric_sample_after.timestamp_s - metric_sample_before.timestamp_s
        if segment_duration_s <= 0.0:
            raise RuntimeError("decision-level metric interval has non-positive duration")
        segment_auc_contribution = (
            0.5
            * segment_duration_s
            * (
                metric_sample_before.coverage_fraction
                + metric_sample_after.coverage_fraction
            )
            / args.action_budget_s
        )
        if decision_index == 0:
            segment_auc_contribution += bootstrap_auc_contribution
        execution = ledger.to_public_dict()
        decision_training_rows.append(
            {
                "state": state,
                "pool": pool,
                "selected": selected,
                "execution": execution,
                "execution_calibration": execution_calibration,
                "team_trajectory_diversity": decision_team_diversity,
                "duration_s": segment_duration_s,
                "auc_contribution": segment_auc_contribution,
            }
        )
        post_execution_wall_s = time.perf_counter() - post_execution_wall_started
        decision_wall_s = time.perf_counter() - decision_wall_started
        decision_wall_timing = {
            "decision_id": decision_context.decision_id,
            "planning_wall_s": planning_wall_s,
            "initial_communication_graph_wall_s": initial_graph_wall_s,
            "frontier_extraction_wall_s": frontier_wall_s,
            "candidate_pool_wall_s": candidate_pool_wall_s,
            "route_guard_unique_wall_s": route_guard_timing["unique_wall_s"],
            "joint_guard_wall_s": joint_guard_timing["wall_s"],
            "candidate_assignment_and_manifest_wall_s": max(
                0.0,
                candidate_pool_wall_s
                - route_guard_timing["unique_wall_s"]
                - joint_guard_timing["wall_s"],
            ),
            "selection_wall_s": selection_wall_s,
            "execution_wall_s": execution_wall_s,
            "post_execution_wall_s": post_execution_wall_s,
            "total_wall_s": decision_wall_s,
        }
        decision_wall_rows.append(decision_wall_timing)
        decisions.append(
            {
                "decision_id": decision_context.decision_id,
                "public_context_hash": state.context.digest,
                "public_belief_sha256_before": belief_before_hash,
                "public_candidate_pool_hash": pool_digest,
                "selected_manifest_hash": selected.manifest_hash,
                "selected_public_candidate_intent": list(selected.planned_descriptor),
                "candidate_reachability": {
                    "requested_lattice_step_m": args.lattice_step_m,
                    "effective_frontier_step_m": effective_frontier_step_m,
                    "reachable_path_length_m": reachable_path_length_m,
                    "decision_duration_s": decision_duration_s,
                    "observation_dwell_s": observation_dwell_s,
                    "effective_speed_mps": transit_timing.effective_speed_mps,
                    "tracking_margin_s": transit_timing.tracking_margin_s,
                    "public_frontier_count": len(state.frontiers),
                    "feasible_candidate_count": sum(
                        candidate.feasible for candidate in pool
                    ),
                    "strategy_headroom_available": (
                        sum(candidate.feasible for candidate in pool) >= 2
                    ),
                    "route_guard_request_count": len(route_guard_records),
                    "route_guard_unique_query_count": route_guard_timing[
                        "unique_query_count"
                    ],
                    "route_guard_cache_hit_count": sum(
                        bool(record["cache_hit"]) for record in route_guard_records
                    ),
                    "joint_guard_call_count": joint_guard_timing["call_count"],
                    "route_guard_reason_counts": dict(
                        sorted(
                            Counter(
                                str(record["reason"] or "admitted")
                                for record in route_guard_records
                            ).items()
                        )
                    ),
                    "joint_guard_reason_counts": dict(
                        sorted(
                            Counter(
                                str(record["reason"] or "admitted")
                                for record in joint_guard_records
                            ).items()
                        )
                    ),
                },
                "selection": selection,
                "execution": execution,
                "execution_calibration": execution_calibration,
                "team_trajectory_diversity": decision_team_diversity,
                "source_observation_frame_count": len(backend.public_range_frames),
                "source_range_ray_count": len(backend.public_range_receipts),
                "realised_qd": realised_qd_record,
                "public_belief_sha256_after": team_belief.content_sha256,
                "reward_explored_free_flight_volume_auc_time_contribution": (
                    segment_auc_contribution
                ),
                "duration_s": segment_duration_s,
                "elapsed_physics_s": elapsed_s,
                "wall_timing": decision_wall_timing,
            }
        )
        # Validate and checkpoint at the decision boundary. A malformed
        # diagnostic must fail after one decision, not after a full episode.
        canonical_sha256(decisions[-1])
        _write_decision_progress(
            paths["output"],
            scene_id=args.scene_id,
            strategy=args.strategy,
            action_budget_s=args.action_budget_s,
            elapsed_physics_s=elapsed_s,
            decisions=decisions,
            samples=samples,
        )
        print(
            json.dumps(
                {
                    "status": "P07_DECISION_COMPLETE",
                    "decision_id": decision_context.decision_id,
                    "strategy": args.strategy,
                    "feasible_candidate_count": sum(candidate.feasible for candidate in pool),
                    "elapsed_physics_s": elapsed_s,
                    "decision_wall_s": decision_wall_s,
                },
                sort_keys=True,
            ),
            flush=True,
        )
        round_debug.append({"communication": communication, "message_delivery": delivery})
        total_energy_j += ledger.total_energy_used_j
        total_collision_count += ledger.collision_count
        total_oob_count += ledger.out_of_bounds_count
        total_failed_fragments += ledger.failed_fragment_count
        total_executed_fragments += ledger.executed_fragment_count
        receipt_hashes.extend(receipt.digest for receipt in ledger.receipts)
        if not execution_complete:
            # A receipt-backed safety failure remains a scored episode.  The
            # metric keeps its observed volume constant through the frozen T.
            terminal_outcome = "executed_terminal_safety_failure"
            break
        if len(backend.final_root_positions_m) != fleet_size:
            raise RuntimeError("CF2X backend omitted final physical positions")
        current_positions = backend.final_root_positions_m

    if terminal_outcome == "budget_exhausted" and len(decisions) != args.decision_count:
        raise RuntimeError("online P07 episode did not finish every frozen decision round")
    if terminal_outcome != "budget_exhausted" and not decisions:
        raise RuntimeError("P07 terminal outcome has no executed decision receipt")
    action_budget_utilization = elapsed_s / args.action_budget_s
    if (
        terminal_outcome == "budget_exhausted"
        and action_budget_utilization < MINIMUM_ACTION_BUDGET_UTILIZATION
    ):
        raise RuntimeError(
            "online P07 episode ended before the required physical-time budget was used: "
            f"elapsed={elapsed_s:.6f}s budget={args.action_budget_s:.6f}s "
            f"utilization={action_budget_utilization:.6f}"
        )
    communication, delivery = _aggregate_communication(round_debug)
    communication_audit = communication_contract.audit_worker_evidence(communication, delivery)
    if communication_audit["passed"] is not True:
        raise RuntimeError(
            "aggregate communication evidence violates the frozen contract: "
            f"{json.dumps(communication_audit, sort_keys=True)}"
        )
    metric = score_exploration_episode(
        episode_id=root_context.episode_id,
        samples=tuple(samples),
        horizon_s=args.action_budget_s,
        collision_count=total_collision_count,
        energy_j=total_energy_j,
        delivered_messages=int(delivery["outcome_counts_after_close"]["DELIVERED"]),
        attempted_messages=int(delivery["expected_recipient_outcomes"]),
    )
    if not decision_training_rows:
        raise RuntimeError("completed P07 episode produced no decision-level training transition")
    # An early physical failure keeps the final observed coverage through the
    # frozen horizon.  Bind that scored tail to the terminal transition.  The
    # mandatory bootstrap contribution was attached to the first transition.
    terminal_tail_auc = (
        max(0.0, args.action_budget_s - samples[-1].timestamp_s)
        * samples[-1].coverage_fraction
        / args.action_budget_s
    )
    decision_training_rows[-1]["auc_contribution"] = float(
        decision_training_rows[-1]["auc_contribution"]
    ) + terminal_tail_auc
    decisions[-1]["reward_explored_free_flight_volume_auc_time_contribution"] = float(
        decision_training_rows[-1]["auc_contribution"]
    )
    if not math.isclose(
        sum(float(row["auc_contribution"]) for row in decision_training_rows),
        metric.explored_free_flight_volume_auc_time,
        rel_tol=0.0,
        abs_tol=1.0e-9,
    ):
        raise RuntimeError("decision rewards do not add up to the frozen episode AUC")
    realised_qd_audit = audit_realised_qd_richness(realised_qd_descriptors)
    intent_receipt_alignment = audit_intent_realised_alignment(
        realised_qd_intents,
        realised_qd_descriptors,
    )
    footprint_separation = audit_realised_qd_footprint_separation(
        realised_qd_descriptors,
        realised_qd_footprints,
    )
    trajectory_duplicate_decision_count = sum(
        int(row["duplicate_pair_count"]) > 0 for row in team_trajectory_diversity_audits
    )
    trajectory_observable_decision_count = sum(
        int(row["moving_explorer_count"]) >= 2
        for row in team_trajectory_diversity_audits
    )
    moving_explorer_agent_ids = sorted(
        {
            str(agent_id)
            for row in team_trajectory_diversity_audits
            for agent_id in row["moving_explorer_agent_ids"]
        }
    )
    team_collaboration_reasons: list[str] = []
    if trajectory_duplicate_decision_count:
        team_collaboration_reasons.append("TRANSLATED_EXPLORER_TRAJECTORY_COPY")
    if trajectory_observable_decision_count == 0:
        team_collaboration_reasons.append("NO_DECISION_WITH_TWO_MOVING_EXPLORERS")
    if len(moving_explorer_agent_ids) < 2:
        team_collaboration_reasons.append("FEWER_THAN_TWO_EPISODE_EXPLORERS")
    team_collaboration_audit = {
        "schema_version": "hm3d-episode-team-collaboration-v1",
        "decision_count": len(team_trajectory_diversity_audits),
        "trajectory_diversity_observable_decision_count": (
            trajectory_observable_decision_count
        ),
        "translated_duplicate_decision_count": trajectory_duplicate_decision_count,
        "moving_explorer_agent_ids": moving_explorer_agent_ids,
        "moving_explorer_agent_count": len(moving_explorer_agent_ids),
        "fleet_size": fleet_size,
        "status": (
            "EPISODE_TEAM_COLLABORATION_ADMITTED"
            if not team_collaboration_reasons
            else "EPISODE_TEAM_COLLABORATION_NOT_ADMITTED"
        ),
        "reasons": team_collaboration_reasons,
        "decision_audits": team_trajectory_diversity_audits,
        "claim_limit": (
            "Rejects translated explorer-path copies and one-vehicle-only episodes; "
            "task-level superiority still requires paired coverage and cost metrics."
        ),
    }
    initial_pool_hash = pool_hashes[0]
    execution = {
        "collision_count": total_collision_count,
        "out_of_bounds_count": total_oob_count,
        "failed_fragment_count": total_failed_fragments,
        "executed_fragment_count": total_executed_fragments,
        "planned_fragment_count": fleet_size * 2 * (len(decisions) + 1),
        "terminal_outcome": terminal_outcome,
        "receipt_count": len(receipt_hashes),
        "receipt_hashes": receipt_hashes,
        "total_energy_used_j": total_energy_j,
    }
    training_transitions: dict[str, Any] = {}
    if not qd_calibration and not timeout_probe:
        single_rl_rows: list[dict[str, object]] = []
        marvel_rows: list[dict[str, object]] = []
        marl_ipp_rows: list[dict[str, object]] = []
        for index, transition_row in enumerate(decision_training_rows):
            next_transition_row = decision_training_rows[
                min(index + 1, len(decision_training_rows) - 1)
            ]
            done = index == len(decision_training_rows) - 1
            common = {
                "next_state": next_transition_row["state"],
                "next_pool": next_transition_row["pool"],
                "scene_id": args.scene_id,
                "execution": transition_row["execution"],
                "explored_free_flight_volume_auc_time_contribution": transition_row[
                    "auc_contribution"
                ],
                "duration_s": transition_row["duration_s"],
                "done": done,
            }
            single_rl_rows.append(
                build_single_rl_training_transition(
                    transition_row["state"],
                    transition_row["pool"],
                    transition_row["selected"],
                    **common,
                )
            )
            marvel_rows.append(
                build_marvel_training_transition(
                    transition_row["state"],
                    transition_row["pool"],
                    transition_row["selected"],
                    **common,
                )
            )
            marl_ipp_rows.append(
                build_marl_ipp_training_transition(
                    transition_row["state"],
                    transition_row["pool"],
                    transition_row["selected"],
                    **common,
                )
            )
        training_transitions["single_rl_training_transitions"] = single_rl_rows
        training_transitions["marvel_training_transitions"] = marvel_rows
        training_transitions["marl_ipp_training_transitions"] = marl_ipp_rows
    evaluator_free_overlap = _evaluator_consistent_public_free(
        component=free_mask,
        grid_origin=grid_origin,
        resolution_m=0.25,
        team_belief=team_belief,
    )
    runtime_wall_elapsed_s = time.perf_counter() - runtime_wall_started
    decision_execution_wall_s = sum(
        float(row["execution_wall_s"]) for row in decision_wall_rows
    )
    payload = {
        "schema_version": "hm3d-p07-exploration-execution-v1",
        "status": "P07_EXECUTION_SMOKE_COMPLETE",
        "synthetic": False,
        "formal_result": False,
        "p07_task_validity_closed": False,
        "evidence_integrity_contract": build_current_evidence_integrity_contract(
            runner_source_sha256=_sha256(Path(__file__).resolve()),
            execution_source_sha256=_sha256(Path(cf2x.__file__).resolve()),
        ),
        "calibration_only_timeout_probe": timeout_probe,
        "claim_limit": (
            "Train-only QD replay calibration only; it validates public-receipt descriptor "
            "richness and repeatability and is not a P07 baseline or formal result."
            if qd_calibration
            else (
                "Train-only physical timeout-censoring evidence. It emits no replay transition, "
                "cannot enter QD history and is not a baseline result."
                if timeout_probe
                else
                "Real target-free development episode only. It validates the online public-receipt "
                "loop and does not close P07 or establish a formal baseline ranking."
            )
        ),
        "runner_version": RUNNER_VERSION,
        "scene_id": args.scene_id,
        "selection_partition": args.split,
        "split_manifest_sha256": split_manifest_sha256,
        "strategy": args.strategy,
        "qd_calibration_mode": args.qd_calibration_mode,
        "random_key": args.random_key,
        "reproducibility": {
            "episode_random_seed": args.random_key,
            "python_random_seeded": True,
            "numpy_random_seeded": True,
            "torch_random_seeded": True,
            "cuda_random_seeded": torch.cuda.is_available(),
            "physx_enhanced_determinism": True,
        },
        "selector_backbone_sha256": qd_selector_backbone_sha256(utility_slack=QD_UTILITY_SLACK),
        "public_context": root_context.to_dict(),
        "public_context_hash": root_context.digest,
        "public_episode_id": root_context.episode_id,
        "fleet_size": fleet_size,
        "candidate_limit": args.candidate_limit,
        "decision_count": len(decisions),
        "candidate_headroom_diagnostics": {
            "physical_minimum_executable_candidates": (
                cf2x.P07_MINIMUM_EXECUTABLE_CANDIDATES
            ),
            "decisions_with_strategy_headroom": sum(
                bool(row["candidate_reachability"]["strategy_headroom_available"])
                for row in decisions
            ),
            "strategy_headroom_fraction": (
                sum(
                    bool(
                        row["candidate_reachability"][
                            "strategy_headroom_available"
                        ]
                    )
                    for row in decisions
                )
                / len(decisions)
                if decisions
                else 0.0
            ),
        },
        "action_budget_s": args.action_budget_s,
        "elapsed_physics_s": elapsed_s,
        "action_budget_utilization": action_budget_utilization,
        "terminal_outcome": terminal_outcome,
        "bootstrap": bootstrap,
        "physics_dt_s": args.physics_dt_s,
        "arrival_tolerance_m": args.arrival_tolerance_m,
        "receipt_time_tolerance_s": args.receipt_time_tolerance_s,
        "sensor_profile_sha256": profile.entitlement_hash,
        "public_contract_sha256": public_contract_sha256,
        "evaluation_denominator_sha256": denominator_sha256,
        "communication_contract": communication_contract.to_dict(),
        "communication_contract_sha256": communication_contract.digest,
        "communication": communication,
        "communication_contract_audit": communication_audit,
        "collision_usd_sha256": _sha256(paths["collision"]),
        "cf2x_usd_sha256": _sha256(paths["cf2x"]),
        "initial_public_relay_graph": initial_start_graph.to_dict(),
        "initial_start_reset": initial_start_reset_witness,
        "initial_position_source_sha256": _sha256(paths["start_resets"]),
        "transit_time_model_sha256": _sha256(paths["timing"]),
        "public_candidate_pool_hash": initial_pool_hash,
        "public_candidate_pool_sequence_hash": canonical_sha256(pool_hashes),
        "metric_report": metric.to_dict(),
        "realised_qd": {
            "claim_limit": (
                "Receipt-grounded archive diagnostics only. This worker does not claim a "
                "realised-QD selection gain until the paired planned-QD/no-QD matrix is run."
            ),
            "archive_spec": realised_qd_archive.spec.to_dict(),
            "archive_spec_sha256": realised_qd_archive.spec.digest,
            "archive_metrics": realised_qd_archive.metrics(),
            "richness_audit": realised_qd_audit.to_dict(),
            "footprint_separation_audit": footprint_separation.to_dict(),
            "candidate_intent_audits": candidate_intent_audits,
            "value_protected_candidate_diversity_audits": (
                value_protected_candidate_diversity_audits
            ),
            "intent_receipt_alignment": intent_receipt_alignment.to_dict(),
            "selection_mode": args.strategy,
            "selector_backbone_sha256": qd_selector_backbone_sha256(utility_slack=QD_UTILITY_SLACK),
            "utility_slack": QD_UTILITY_SLACK,
            "history": qd_history_summary,
            "admissions": realised_qd_admissions,
        },
        "team_collaboration_audit": team_collaboration_audit,
        "execution": execution,
        "decisions": decisions,
        "public_observation_summary": {
            "source_observation_binding": True,
            "public_team_belief_sha256": team_belief.content_sha256,
            "public_observed_free_voxel_count": team_belief.observed_free_count,
            "public_predicted_free_volume_m3": evaluator_free_overlap.public_volume_m3,
            "evaluator_consistent_public_free_volume_m3": (
                evaluator_free_overlap.consistent_volume_m3
            ),
            "evaluator_inconsistent_public_free_volume_m3": (
                evaluator_free_overlap.inconsistent_volume_m3
            ),
            "touched_evaluator_voxel_count": (
                evaluator_free_overlap.touched_evaluator_voxel_count
            ),
            "touched_free_evaluator_voxel_count": (
                evaluator_free_overlap.touched_free_evaluator_voxel_count
            ),
            "overlap_piece_count": evaluator_free_overlap.overlap_piece_count,
            "grid_phase_offset_fraction": list(
                evaluator_free_overlap.grid_phase_offset_fraction
            ),
            "volume_conservation_error_m3": evaluator_free_overlap.conservation_error_m3,
        },
        "runtime_performance": {
            "schema_version": "hm3d-p07-wall-timing-v1",
            "measured_scope": "main_after_app_launch_before_json_serialization",
            "setup_wall_s": setup_wall_s,
            "bootstrap_wall_s": bootstrap_wall_s,
            "decision_wall_rows": decision_wall_rows,
            "decision_execution_wall_s": decision_execution_wall_s,
            "total_wall_s": runtime_wall_elapsed_s,
            "wall_to_physics_ratio": runtime_wall_elapsed_s / max(elapsed_s, 1.0e-9),
        },
        "engineering_debug": {
            "execution": {"communication": communication, "message_delivery": delivery},
            "bootstrap_communication": bootstrap_communication,
        },
        **training_transitions,
    }
    payload["runtime_record_sha256"] = canonical_sha256(payload)
    _write_new(paths["output"], payload)
    _progress_path(paths["output"]).unlink(missing_ok=True)
    print(
        json.dumps(
            {
                "status": payload["status"],
                "output": str(paths["output"]),
                "decision_count": len(decisions),
                "final_coverage": metric.final_coverage_at_budget,
                "auc": metric.explored_free_flight_volume_auc_time,
            },
            sort_keys=True,
        )
    )
    return 0


def _write_failure(args: argparse.Namespace, error: BaseException) -> None:
    output = args.output.expanduser().resolve()
    if output.exists():
        return
    payload = {
        "schema_version": "hm3d-p07-exploration-execution-v1",
        "status": "P07_EXECUTION_SMOKE_FAILED",
        "synthetic": False,
        "formal_result": False,
        "p07_task_validity_closed": False,
        "scene_id": args.scene_id,
        "selection_partition": args.split,
        "strategy": args.strategy,
        "failure_denominator": {"planned": 1, "executed": 0, "failed": 1},
        "failure": {"type": type(error).__name__, "message": str(error)},
    }
    if isinstance(error, CandidateRouteGuardError):
        payload["route_guard_diagnostics"] = error.diagnostics
        completed_decisions = error.diagnostics.get("completed_decisions")
        if isinstance(completed_decisions, list) and completed_decisions:
            payload["decisions"] = completed_decisions
            payload["decision_count"] = len(completed_decisions)
            payload["elapsed_physics_s"] = error.diagnostics.get("elapsed_physics_s")
            payload["action_budget_s"] = args.action_budget_s
            payload["partial_metric_samples"] = error.diagnostics.get(
                "completed_metric_samples", []
            )
            payload["claim_limit"] = (
                "Completed PhysX decisions remain engineering and dynamics evidence. "
                "The interrupted episode is not formal performance evidence, a trainable RL "
                "trajectory, or a QD mechanism result."
            )
            payload["partial_evidence_qualification"] = {
                "formal_performance_evidence": {
                    "eligible": False,
                    "reasons": ["EPISODE_INTERRUPTED_BEFORE_FROZEN_BUDGET"],
                },
                "trainable_real_receipt": {
                    "eligible": False,
                    "reasons": ["INCOMPLETE_DECISION_SEQUENCE"],
                },
                "dynamics_calibration_evidence": {"eligible": True, "reasons": []},
                "engineering_diagnostic_evidence": {"eligible": True, "reasons": []},
            }
    payload["runtime_record_sha256"] = canonical_sha256(payload)
    _write_new(output, payload)


def _entrypoint() -> int:
    from isaaclab.app import AppLauncher

    args = parse_args()
    app = AppLauncher(args)
    try:
        exit_code = main(args, app.app)
    except BaseException as error:
        try:
            _write_failure(args, error)
        except BaseException:
            traceback.print_exc()
        traceback.print_exc()
        exit_code = 2
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)


if __name__ == "__main__":
    raise SystemExit(_entrypoint())
