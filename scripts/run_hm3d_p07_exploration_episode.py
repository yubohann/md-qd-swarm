"""Run one real, target-free, multi-round HM3D P07 exploration episode.

The existing ``run_hm3d_p07_execution_smoke.py`` remains an engineering and
legacy-task worker.  This is the only P07 entry point that emits the target-free
exploration worker schema accepted by ``hm3d_p07_matrix``.  It keeps the CF2X
fleet alive across decisions, derives its public map solely from real sparse
range receipts, and uses the P03 ESDF only after execution to score the frozen
free-flight-volume denominator.
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import traceback
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from aerocity_method.adapters.hm3d_baselines import (
    PublicAgentPose,
    PublicSearchState,
    build_public_candidate_pool,
    public_candidate_pool_hash,
    select_public_baseline,
)
from aerocity_method.adapters.hm3d_execution import execute_hm3d_manifest
from aerocity_method.adapters.hm3d_runtime import load_or_build_enclosed_esdf_cache
from aerocity_method.archives.qd import Elite, QDArchive
from aerocity_method.contracts.io import canonical_sha256
from aerocity_method.contracts.models import (
    CandidateFragmentManifest,
    FragmentInstance,
    FragmentTypeSignature,
    PublicMethodContext,
)
from aerocity_method.evaluation.hm3d_communication_contract import HM3DCommunicationContract
from aerocity_method.evaluation.hm3d_exploration_geometry import (
    evaluator_free_indices_from_range_ray,
)
from aerocity_method.evaluation.hm3d_exploration_metrics import (
    ExplorationMetricSample,
    score_exploration_episode,
)
from aerocity_method.evaluation.hm3d_safety import TimedPolyline, assess_synchronized_separation
from aerocity_method.runtime import hm3d_cf2x_backend as cf2x
from aerocity_method.runtime.hm3d_belief import (
    PublicRangeRayReceipt,
    SparseVoxelBelief,
    free_voxel_set_delta,
)
from aerocity_method.runtime.hm3d_public_frontiers import (
    all_frontiers_have_public_provenance,
    emit_public_sparse_range_frontiers,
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
from aerocity_method.runtime.hm3d_team_collaboration import (
    audit_translation_invariant_team_trajectories,
)
from aerocity_method.runtime.physx_query_cache import MemoizedRaycastClosestQuery
from aerocity_method.runtime.sensors import SensorProfile
from aerocity_method.runtime.tokens import authorize_manifest

RUNNER_VERSION = "hm3d-p07-target-free-online-exploration-v2"
MINIMUM_ACTION_BUDGET_UTILIZATION = 0.99
QD_UTILITY_SLACK = 0.10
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
    fleet_size: int,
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
        if payload.get("schema_version") != "hm3d-p07-exploration-execution-v1":
            raise ValueError("QD history must be a P07 real-execution record")
        if (
            payload.get("status") != "P07_EXECUTION_SMOKE_COMPLETE"
            or payload.get("synthetic") is not False
        ):
            raise ValueError("QD history must be a completed non-synthetic execution")
        if payload.get("selection_partition") != "train":
            raise ValueError("QD history may only use train-scene execution receipts")
        if payload.get("split_manifest_sha256") != split_manifest_sha256:
            raise ValueError("QD history record does not belong to the frozen train split")
        if payload.get("fleet_size") != fleet_size:
            raise ValueError("QD history fleet size must match the selected validation worker")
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
                        not isinstance(value, int) or isinstance(value, bool)
                        for value in raw_key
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
    if alignment.status != "QD_INTENT_RECEIPT_ALIGNMENT_ADMITTED":
        raise ValueError(
            "QD history intent-receipt alignment is not admitted: "
            f"{alignment.reasons}"
        )
    if footprint_separation.status != "QD_FOOTPRINT_SEPARATION_ADMITTED":
        raise ValueError(
            "QD history footprints do not validate the descriptor semantics: "
            f"{footprint_separation.reasons}"
        )
    if descriptor_family_screen.status != "QD_DESCRIPTOR_FAMILY_CURRENT_ADMITTED":
        raise ValueError(
            "QD history current descriptor family is not admitted: "
            f"{descriptor_family_screen.reasons}"
        )
    if reproducibility.status != "QD_DESCRIPTOR_REPRODUCIBILITY_ADMITTED":
        raise ValueError(
            "QD history descriptors are not reproducible under public replay: "
            f"{reproducibility.reasons}"
        )
    if mode_contrast.status != "QD_CALIBRATION_MODE_CONTRAST_ADMITTED":
        raise ValueError(
            "QD history calibration intents do not control their realised axes: "
            f"{mode_contrast.reasons}"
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


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite runtime evidence: {path}")
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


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
        "poses": args.initial_positions_json.expanduser().resolve(),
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
    *,
    p03: dict[str, Any],
    p04: dict[str, Any],
    p05: dict[str, Any],
    p06: dict[str, Any],
    p03_row: dict[str, Any],
    scene_id: str,
) -> tuple[str, str, SensorProfile]:
    """Validate the immutable target-free contract chain before simulation.

    These checks deliberately recompute the hashes instead of trusting fields
    supplied by a caller.  A worker with a stale P04/P05 file must fail before
    it creates a runtime record.
    """

    p03_payload = _artifact_payload(p03, "P03")
    p04_payload = _artifact_payload(p04, "P04")
    p05_payload = _artifact_payload(p05, "P05")
    p06_payload = _artifact_payload(p06, "P06")
    if p03_payload.get("schema_version") != "hm3d-target-free-flight-space-admission-v1":
        raise ValueError("P03 schema is not the target-free flight-space artifact")
    if p03_payload.get("status") != "P03_TARGET_FREE_FLIGHT_SPACE_ADMITTED":
        raise ValueError("P03 is not admitted")
    p03_hash = p03_payload.get("p03_artifact_sha256")
    p03_unsigned = dict(p03_payload)
    p03_unsigned.pop("p03_artifact_sha256", None)
    if not isinstance(p03_hash, str) or canonical_sha256(p03_unsigned) != p03_hash:
        raise ValueError("P03 artifact hash is invalid")
    rows = p03_payload.get("scenes")
    if not isinstance(rows, list) or canonical_sha256(rows) != p04_payload.get(
        "evaluation_denominator_sha256"
    ):
        raise ValueError("P04 denominator is not bound to the complete P03 scene rows")
    if p04_payload.get("p03_artifact_sha256") != p03_hash:
        raise ValueError("P04 is bound to a different P03 artifact")
    if p04_payload.get("schema_version") != "hm3d-exploration-public-contract-v1":
        raise ValueError("P04 schema is not the target-free public contract")
    p04_hash = p04_payload.get("public_contract_sha256")
    p04_unsigned = dict(p04_payload)
    p04_unsigned.pop("public_contract_sha256", None)
    if not isinstance(p04_hash, str) or canonical_sha256(p04_unsigned) != p04_hash:
        raise ValueError("P04 public contract hash is invalid")
    if p05_payload.get("p04_contract_sha256") != canonical_sha256(p04_payload):
        raise ValueError("P05 is not bound to the current P04 contract")
    if p05_payload.get("p03_artifact_sha256") != p03_hash:
        raise ValueError("P05 is bound to a different P03 artifact")
    if p05_payload.get("evaluation_denominator_sha256") != p04_payload.get(
        "evaluation_denominator_sha256"
    ):
        raise ValueError("P05 denominator does not match P04")
    public_hash = p04_payload.get("public_contract_sha256")
    denominator_hash = p04_payload.get("evaluation_denominator_sha256")
    if not isinstance(public_hash, str) or not isinstance(denominator_hash, str):
        raise ValueError("P04 hashes are missing")
    int(public_hash, 16)
    int(denominator_hash, 16)
    scene_rows = [
        row for row in rows if isinstance(row, dict) and row.get("scene_id") == scene_id
    ]
    if len(scene_rows) != 1:
        raise ValueError("P03 has no unique source-bound row for this scene")
    if scene_rows[0] != p03_row:
        raise ValueError("selected P03 scene row is not bound to the contract chain")
    selected = p06_payload.get("selected_profile")
    if not isinstance(selected, dict):
        raise ValueError("P06 selected profile is missing")
    profile = SensorProfile.from_dict(selected)
    if profile.mode != "sparse_range_3d":
        raise ValueError("P07 formal exploration requires the P06 sparse-range selection")
    if p03_row.get("resolution_m") != 0.25 or p03_row.get("vehicle_clearance_m") != 0.3:
        raise ValueError("P03 formal scene uses an unexpected scoring geometry contract")
    return public_hash, denominator_hash, profile


def _frozen_split_manifest_hash(
    p05: dict[str, Any], *, scene_id: str, split: str
) -> str:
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
        row = {
            field: assignment.get(field)
            for field in ("scene_id", "split", "asset_sha256")
        }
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
    source: dict[str, Any], fleet_size: int
) -> tuple[tuple[float, float, float], ...]:
    candidates = source.get("candidates")
    if not isinstance(candidates, list):
        raise ValueError("initial-position source lacks target-free candidates")
    points = [_point(row, "initial_position_candidate") for row in candidates]
    if len(points) < fleet_size * 2:
        raise ValueError("frozen public initial-position source is too small for the fleet")
    return tuple(points)


def _select_connected_initial_positions(
    candidates: tuple[tuple[float, float, float], ...],
    fleet_size: int,
    graph_for_positions: Any,
) -> tuple[tuple[float, float, float], ...]:
    """Choose a pre-audited, separated and relay-connected common reset.

    The only query here is the same real range/LOS communication telemetry
    later recorded by the executor.  It reads neither the evaluator ESDF nor
    any target truth, and is run once before all methods face an identical
    reset. A greedy connected expansion keeps the frozen N=4 admission
    bounded rather than enumerating every view combination.
    """

    if fleet_size < 1 or len(candidates) < fleet_size * 2:
        raise ValueError("initial position candidates do not satisfy the frozen fleet contract")
    for seed_index, seed in enumerate(candidates):
        selected = [seed]
        remaining = [
            point
            for index, point in enumerate(candidates)
            if index != seed_index and math.dist(point, seed) >= 0.75
        ]
        while len(selected) < fleet_size:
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
        if len(selected) == fleet_size:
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


def _aggregate_communication(
    round_rows: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not round_rows:
        raise ValueError("online episode has no communication rounds")
    total = sum(int(row["communication"]["relay_total_step_count"]) for row in round_rows)
    connected = sum(int(row["communication"]["relay_connected_step_count"]) for row in round_rows)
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
        "relay_total_step_count": total,
        "relay_connected_step_count": connected,
        "relay_connected_step_fraction": connected / total,
        "longest_disconnected_duration_s": max(
            float(row["communication"]["longest_disconnected_duration_s"]) for row in round_rows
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


def _metric_sample(
    *,
    timestamp_s: float,
    component: Any,
    grid_origin: Any,
    resolution_m: float,
    denominator_volume_m3: float,
    team_belief: SparseVoxelBelief,
    confirmed: set[tuple[int, int, int]],
) -> ExplorationMetricSample:
    predicted = team_belief.observed_free_count * resolution_m**3
    explored = len(confirmed) * resolution_m**3
    return ExplorationMetricSample(
        timestamp_s=timestamp_s,
        explored_free_volume_m3=explored,
        true_free_volume_m3=denominator_volume_m3,
        predicted_free_volume_m3=predicted,
        hallucinated_free_volume_m3=max(0.0, predicted - explored),
    )


def _select(
    strategy: str,
    state: PublicSearchState,
    pool: tuple[CandidateFragmentManifest, ...],
    *,
    random_key: int,
    single_rl_checkpoint: Path | None,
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
        # The legacy adapter was target-conditioned and was retired with the
        # old task.  Keep this optional baseline out of non-RL startup paths;
        # a target-free checkpoint adapter will replace this branch before the
        # formal matrix admits `single_rl`.
        try:
            from aerocity_method.adapters.hm3d_single_rl import select_single_rl
        except ModuleNotFoundError as error:
            raise RuntimeError(
                "single_rl is unavailable: the active target-free adapter has not been "
                "implemented, so this branch cannot use the archived target-conditioned one"
            ) from error
        selected, selection = select_single_rl(state, pool, checkpoint_path=single_rl_checkpoint)
    else:
        selected, selection = select_public_baseline(
            strategy,
            pool,
            random_key=random_key,
            state=state,
        )
    return selected, selection.to_dict()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    parser.add_argument("--collision-usd", required=True, type=Path)
    parser.add_argument(
        "--initial-positions-json",
        "--camera-positions-json",
        dest="initial_positions_json",
        required=True,
        type=Path,
        help="Target-free initial-position candidate artifact (legacy camera alias rejected by schema).",
    )
    parser.add_argument("--flight-space-audit", required=True, type=Path)
    parser.add_argument("--p03-artifact", required=True, type=Path)
    parser.add_argument("--p04-artifact", required=True, type=Path)
    parser.add_argument("--p05-artifact", required=True, type=Path)
    parser.add_argument("--p06-artifact", required=True, type=Path)
    parser.add_argument("--transit-time-model-json", required=True, type=Path)
    parser.add_argument(
        "--communication-contract-json",
        type=Path,
        default=ROOT / "configs" / "hm3d" / "hm3d_p07_communication_contract.json",
    )
    parser.add_argument("--cf2x-usd", type=Path, default=cf2x.DRONE_USD)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--strategy",
        choices=(
            "random",
            "frontier_3d",
            "auction",
            "single_rl",
            "no_qd",
            "planned_qd",
            "realised_qd",
            "qd_calibration",
        ),
        required=True,
    )
    parser.add_argument("--single-rl-checkpoint", type=Path, default=None)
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
    parser.add_argument("--fleet-size", choices=(4,), type=int, default=4)
    parser.add_argument("--candidate-limit", type=int, default=8)
    parser.add_argument("--decision-count", type=int, default=2)
    parser.add_argument("--action-budget-s", type=float, default=40.0)
    parser.add_argument("--lattice-step-m", type=float, default=1.0)
    parser.add_argument("--receipt-time-tolerance-s", type=float, default=0.25)
    parser.add_argument("--arrival-tolerance-m", type=float, default=0.10)
    parser.add_argument("--physics-dt-s", type=float, default=1.0 / 120.0)
    parser.add_argument("--random-key", type=int, default=20260802)
    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args()


def main(args: argparse.Namespace, simulation_app: Any) -> int:
    import numpy as np
    import omni.physx
    import omni.usd
    import torch
    from isaaclab.sensors import ContactSensor, ContactSensorCfg
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab_contrib.assets import Multirotor
    from pxr import Gf, UsdGeom

    runner_wall_started = time.perf_counter()
    runner_phase_seconds: dict[str, float] = {}
    runner_phase_started: dict[str, float] = {}

    def _phase_started(name: str) -> None:
        runner_phase_started[name] = time.perf_counter()
        print(
            json.dumps(
                {
                    "event": "started",
                    "p07_runner_phase": name,
                    "runner_elapsed_wall_s": round(
                        runner_phase_started[name] - runner_wall_started, 6
                    ),
                },
                sort_keys=True,
            ),
            flush=True,
        )

    def _phase_finished(name: str) -> None:
        started = runner_phase_started.pop(name, None)
        if started is None:
            raise RuntimeError(f"P07 phase was never started: {name}")
        duration = time.perf_counter() - started
        runner_phase_seconds[name] = duration
        print(
            json.dumps(
                {
                    "event": "finished",
                    "p07_runner_phase": name,
                    "phase_wall_s": round(duration, 6),
                    "runner_elapsed_wall_s": round(time.perf_counter() - runner_wall_started, 6),
                },
                sort_keys=True,
            ),
            flush=True,
        )

    _phase_started("artifact_validation_and_evaluator_setup")
    if (
        args.candidate_limit < args.fleet_size
        or args.decision_count < 2
        or args.action_budget_s <= 0.0
        or args.lattice_step_m <= 0.0
        or args.physics_dt_s <= 0.0
        or args.arrival_tolerance_m <= 0.0
        or args.receipt_time_tolerance_s < 0.0
    ):
        raise ValueError("invalid P07 online exploration budget or controller argument")
    qd_strategy = args.strategy in {"planned_qd", "realised_qd"}
    qd_calibration = args.strategy == "qd_calibration"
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
    p03 = _read_object(paths["p03"])
    p04 = _read_object(paths["p04"])
    p05 = _read_object(paths["p05"])
    p06 = _read_object(paths["p06"])
    p03_row = _p03_row(p03, args.scene_id)
    public_contract_sha256, denominator_sha256, profile = _contract_hashes(
        p03=p03,
        p04=p04,
        p05=p05,
        p06=p06,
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
    collision_usd_sha256 = _sha256(paths["collision"])
    if flight.get("collision_usd_sha256") != collision_usd_sha256:
        raise ValueError("collision USD differs from P03 flight-space evidence")
    source = _read_object(paths["poses"])
    if source.get("schema_version") != "hm3d-target-free-initial-position-candidates-v1":
        raise ValueError("initial-position source is not the target-free artifact schema")
    if source.get("scene_id") != args.scene_id:
        raise ValueError("initial-position evidence scene mismatch")
    initial_selection = source.get("selection")
    if (
        not isinstance(initial_selection, dict)
        or not math.isclose(
            float(initial_selection.get("continuous_reset_clearance_m", float("nan"))),
            cf2x.PLANNED_CONTINUOUS_CLEARANCE_M,
            rel_tol=0.0,
            abs_tol=1.0e-9,
        )
        or not math.isclose(
            float(initial_selection.get("terminal_reset_clearance_m", float("nan"))),
            cf2x.PLANNED_CONTINUOUS_CLEARANCE_M
            + cf2x.TERMINAL_SETTLE_CLEARANCE_MARGIN_M,
            rel_tol=0.0,
            abs_tol=1.0e-9,
        )
    ):
        raise ValueError("initial-position artifact is not admitted for continuous CF2X tracking")
    start_candidates = _initial_position_candidates(source, args.fleet_size)
    bounds_min = _point(flight_space.get("free_bounds_min_m"), "free_bounds_min_m")
    bounds_max = _point(flight_space.get("free_bounds_max_m"), "free_bounds_max_m")
    communication_contract = HM3DCommunicationContract.from_path(paths["communication"])
    transit_timing = cf2x._load_transit_timing_model(paths["timing"])

    mesh = cf2x._load_collision_triangle_mesh(paths["collision"])
    arrays, rebuilt, evaluator_esdf_cache = load_or_build_enclosed_esdf_cache(
        mesh,
        collision_usd=paths["collision"],
        collision_usd_sha256=collision_usd_sha256,
        resolution_m=0.25,
        vehicle_clearance_m=0.3,
        expected_flight_space_manifest_hash=flight_space.get("flight_space_manifest_hash"),
    )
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
    _, clearance, clearance_field_metadata = cf2x._build_conservative_clearance_field(
        paths["collision"],
        mesh=mesh,
        collision_usd_sha256=collision_usd_sha256,
    )
    clearance_oracle = cf2x._EvaluatorStaticClearance(clearance, mesh)
    _phase_finished("artifact_validation_and_evaluator_setup")

    _phase_started("isaac_stage_and_fleet_setup")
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
        SimulationCfg(dt=args.physics_dt_s, device=args.device, enable_scene_query_support=True)
    )
    sim.reset()
    scene_query = MemoizedRaycastClosestQuery(omni.physx.get_physx_scene_query_interface())
    starts = _select_connected_initial_positions(
        start_candidates,
        args.fleet_size,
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
    robot.write_root_velocity_to_sim(torch.zeros((args.fleet_size, 6), device=robot.device))
    robot.set_thrust_target(
        torch.full(
            (args.fleet_size, int(robot.num_thrusters)),
            cf2x.HOVER_THRUST_PER_ROTOR_N,
            device=robot.device,
        )
    )
    robot.write_data_to_sim()
    sim.forward()
    robot.update(float(sim.cfg.dt))
    contact.update(float(sim.cfg.dt), force_recompute=True)
    _phase_finished("isaac_stage_and_fleet_setup")

    def new_backend() -> Any:
        return cf2x.IsaacCF2XExecutionBackend(
            sim=sim,
            robot=robot,
            contact=contact,
            scene_query=scene_query,
            static_clearance_oracle=clearance_oracle,
            agent_order=tuple(f"uav{index}" for index in range(args.fleet_size)),
            bounds_min_m=bounds_min,
            bounds_max_m=bounds_max,
            arrival_tolerance_m=args.arrival_tolerance_m,
            communication_max_range_m=float(communication_contract.network["maximum_range_m"]),
            communication_base_latency_s=float(communication_contract.network["base_latency_s"]),
            communication_per_hop_latency_s=float(
                communication_contract.network["per_hop_latency_s"]
            ),
            communication_loss_probability=float(
                communication_contract.network["loss_probability"]
            ),
            sparse_range_update_hz=profile.update_hz,
            communication_message_ttl_s=float(
                communication_contract.message_policy["time_to_live_s"]
            ),
        )

    root_context = PublicMethodContext(
        context_id=f"p07-online-{args.scene_id}-n{args.fleet_size}",
        episode_id=f"p07-online-{args.scene_id}-seed{args.random_key}-n{args.fleet_size}",
        decision_id="decision0",
        agent_features=tuple((f"uav{index}", (1.0, 1.0)) for index in range(args.fleet_size)),
        public_features=(("sparse_range_schedule_hz", profile.update_hz),),
        budget=(("time_remaining_s", args.action_budget_s),),
    )
    team_belief = SparseVoxelBelief(args.scene_id, "team", 0.25)
    agent_beliefs = {
        f"uav{index}": SparseVoxelBelief(args.scene_id, f"uav{index}", 0.25)
        for index in range(args.fleet_size)
    }
    confirmed: set[tuple[int, int, int]] = set()
    samples = [
        _metric_sample(
            timestamp_s=0.0,
            component=free_mask,
            grid_origin=grid_origin,
            resolution_m=0.25,
            denominator_volume_m3=denominator_volume_m3,
            team_belief=team_belief,
            confirmed=confirmed,
        )
    ]
    current_positions = starts
    elapsed_s = 0.0
    round_duration_s = args.action_budget_s / args.decision_count
    round_debug: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    frontier_emissions: list[dict[str, Any]] = []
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
    team_trajectory_audits: list[dict[str, Any]] = []
    planned_qd_selector: PlannedQDSelector | None = None
    realised_qd_selector: ReceiptGroundedQDSelector | None = None
    qd_history_summary: dict[str, Any] = {"mode": "none", "receipt_count": 0}
    if qd_strategy:
        assert args.qd_history is not None
        history_paths = tuple(path.expanduser().resolve() for path in args.qd_history)
        history, train_descriptor_admission = _load_train_qd_history(
            history_paths,
            fleet_size=args.fleet_size,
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
        stage_receipts: list[PublicRangeRayReceipt] = []
        for raw_receipt in backend.public_range_receipts:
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
            if shifted.hit_occupied:
                direction = np.asarray(shifted.endpoint_m, dtype=np.float64) - np.asarray(
                    shifted.origin_m, dtype=np.float64
                )
                distance = float(np.linalg.norm(direction))
                if distance > 0.02:
                    confirmed.update(
                        evaluator_free_indices_from_range_ray(
                            origin_m=shifted.origin_m,
                            direction=direction / distance,
                            hit_distance_m=distance,
                            free_component=free_mask,
                            grid_origin_m=grid_origin,
                            resolution_m=0.25,
                        )
                    )
        team_belief = SparseVoxelBelief(args.scene_id, "team", 0.25)
        for belief in agent_beliefs.values():
            team_belief.merge_public(belief)
        if not stage_receipts:
            raise RuntimeError("CF2X round omitted the required public sparse-range receipts")
        return tuple(stage_receipts)

    bootstrap_context = replace(root_context, decision_id="bootstrap")
    bootstrap_manifest = _bootstrap_manifest(
        bootstrap_context,
        starts,
        transit_timing,
        observe_dwell_s=cf2x.MINIMUM_OBSERVATION_DWELL_S,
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
    _phase_started("bootstrap_physx_execution")
    bootstrap_ledger = execute_hm3d_manifest(
        bootstrap_manifest,
        bootstrap_token,
        bootstrap_backend,
        time_tolerance_s=args.receipt_time_tolerance_s,
        command_path_tolerance_m=0.25,
    )
    _phase_finished("bootstrap_physx_execution")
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
    if bootstrap_ledger.failed_fragment_count or bootstrap_elapsed_s <= 0.0:
        raise RuntimeError("public sparse-range bootstrap did not complete physically")
    elapsed_s = bootstrap_elapsed_s
    current_positions = bootstrap_backend.final_root_positions_m
    if len(current_positions) != args.fleet_size:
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
            confirmed=confirmed,
        )
    )
    bootstrap = {
        "manifest_hash": bootstrap_manifest.manifest_hash,
        "public_observation_frame_count": len(bootstrap_backend.evaluator_observation_witnesses),
        "public_range_ray_count": len(latest_public_receipts),
        "elapsed_physics_s": elapsed_s,
        "execution": bootstrap_ledger.to_public_dict(),
        "execution_wall_clock_timing_s": bootstrap_backend.engineering_diagnostics.get(
            "wall_clock_timing_s"
        ),
    }
    round_duration_s = (args.action_budget_s - elapsed_s) / args.decision_count

    for decision_index in range(args.decision_count):
        if elapsed_s >= args.action_budget_s - 1.0e-9:
            break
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
        candidate_phase = f"decision{decision_index}_public_candidate_generation"
        _phase_started(candidate_phase)
        candidate_graph_phase = f"decision{decision_index}_initial_relay_graph"
        _phase_started(candidate_graph_phase)
        initial_graph = cf2x._initial_relay_graph(scene_query, current_positions)
        _phase_finished(candidate_graph_phase)
        candidate_frontier_phase = f"decision{decision_index}_public_frontier_emission"
        _phase_started(candidate_frontier_phase)
        frontier_emission = emit_public_sparse_range_frontiers(
            team_belief,
            range_receipts=latest_public_receipts,
            maximum_frontiers=max(args.candidate_limit * args.fleet_size * 2, args.fleet_size * 4),
        )
        _phase_finished(candidate_frontier_phase)
        if len(frontier_emission.frontiers) < args.fleet_size:
            raise RuntimeError(
                "public frontier information structure lacks one receipt-provenanced view per "
                f"CF2X; emission={json.dumps(frontier_emission.to_dict(), sort_keys=True)}"
            )
        if not all_frontiers_have_public_provenance(frontier_emission.frontiers):
            raise RuntimeError("public frontier information structure lost range-receipt provenance")
        frontier_emissions.append(
            {"decision_id": decision_context.decision_id, **frontier_emission.to_dict()}
        )
        state = PublicSearchState(
            context=decision_context,
            agents=tuple(
                PublicAgentPose(
                    f"uav{index}",
                    current_positions[index],
                    1.0,
                    sum(initial_graph.adjacency[index]),
                )
                for index in range(args.fleet_size)
            ),
            frontiers=frontier_emission.frontiers,
            decision_start_s=0.0,
            decision_duration_s=min(round_duration_s, args.action_budget_s - elapsed_s),
            transit_timing_model=transit_timing,
            observe_dwell_s=cf2x.MINIMUM_OBSERVATION_DWELL_S,
        )
        route_cache: dict[tuple[str, tuple[tuple[float, float, float], ...]], Any] = {}
        route_guard_events: list[dict[str, Any]] = []
        public_route_nodes = tuple(frontier.position_m for frontier in state.frontiers)

        def route_guard(
            agent_id: str,
            path: tuple[tuple[float, float, float], ...],
            *,
            cached_paths: dict[
                tuple[str, tuple[tuple[float, float, float], ...]], Any
            ] = route_cache,
            public_nodes: tuple[tuple[float, float, float], ...] = public_route_nodes,
            guard_events: list[dict[str, Any]] = route_guard_events,
        ) -> Any:
            key = (agent_id, path)
            cached = cached_paths.get(key)
            if cached is None:
                cached = cf2x._routed_guard(
                    scene_query,
                    clearance_oracle,
                    public_nodes,
                    agent_id,
                    path,
                )
                cached_paths[key] = cached
                guard_events.append(
                    {
                        "agent_id": agent_id,
                        "requested_path_m": path,
                        "guard": cached.to_dict(),
                    }
                )
            return cached

        def joint_guard(manifest: CandidateFragmentManifest) -> str | None:
            endpoint_by_agent = {
                fragment.agent_id: tuple(fragment.path[-1])
                for fragment in manifest.fragments
                if fragment.type_signature.fragment_type == "transit"
            }
            expected_agent_ids = tuple(f"uav{index}" for index in range(args.fleet_size))
            if tuple(sorted(endpoint_by_agent)) != expected_agent_ids:
                return "incomplete_fleet_transit_endpoints"
            endpoint_graph = cf2x._initial_relay_graph(
                scene_query,
                tuple(endpoint_by_agent[f"uav{index}"] for index in range(args.fleet_size)),
            )
            if not endpoint_graph.fully_relay_connected:
                return "final_relay_disconnected"
            transit_routes = tuple(
                TimedPolyline(
                    fragment.agent_id,
                    tuple(fragment.path),
                    fragment.planned_start,
                    fragment.planned_end,
                )
                for fragment in manifest.fragments
                if fragment.type_signature.fragment_type == "transit"
            )
            assessment = assess_synchronized_separation(
                transit_routes,
                minimum_separation_m=cf2x.CF2X_MIN_INTER_AGENT_SEPARATION_M,
            )
            if not assessment.admitted:
                return "synchronized_fleet_separation"
            planned_team_audit = audit_translation_invariant_team_trajectories(
                {
                    fragment.agent_id: tuple(fragment.path)
                    for fragment in manifest.fragments
                    if fragment.type_signature.fragment_type == "transit"
                },
                scope="planned_candidate",
            )
            if planned_team_audit.has_translated_duplicate:
                return "translated_explorer_trajectory_copy"
            return None

        candidate_guard_phase = f"decision{decision_index}_guarded_pool_build"
        _phase_started(candidate_guard_phase)
        try:
            pool = tuple(
                build_public_candidate_pool(
                    state,
                    route_guard,
                    candidate_limit=args.candidate_limit,
                    joint_guard=joint_guard,
                    minimum_feasible_candidates=cf2x.P07_MINIMUM_FEASIBLE_CANDIDATES,
                )
            )
        except ValueError as error:
            raise RuntimeError(
                f"{error}; frontier_emission={json.dumps(frontier_emission.to_dict(), sort_keys=True)}; "
                f"guard_events={json.dumps(route_guard_events, sort_keys=True)}"
            ) from error
        _phase_finished(candidate_guard_phase)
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
        candidate_guard_diagnostics = {
            "route_guard_event_count": len(route_guard_events),
            "scene_query": {
                "physics_raycast_calls": scene_query.stats.physics_raycast_calls,
                "raycast_cache_hits": scene_query.stats.raycast_cache_hits,
                "cached_unique_rays": scene_query.stats.cached_unique_rays,
            },
            "static_clearance": clearance_oracle.to_public_dict(),
        }
        _phase_finished(candidate_phase)
        if (
            (qd_strategy or qd_calibration)
            and candidate_intent_audit.status != "QD_CANDIDATE_INTENT_ADMITTED"
        ):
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
        selection_phase = f"decision{decision_index}_selection_and_authorization"
        _phase_started(selection_phase)
        selected, selection = _select(
            args.strategy,
            state,
            pool,
            random_key=args.random_key + decision_index,
            single_rl_checkpoint=(
                None if args.single_rl_checkpoint is None else args.single_rl_checkpoint.resolve()
            ),
            planned_qd_selector=planned_qd_selector,
            realised_qd_selector=realised_qd_selector,
            public_exploration_need=public_exploration_need,
            qd_calibration_mode=args.qd_calibration_mode,
        )
        token = authorize_manifest(
            decision_context,
            pool,
            tuple(manifest.feasible for manifest in pool),
            tuple(manifest.manifest_hash for manifest in pool).index(selected.manifest_hash),
            token_id=f"p07-online-token-{uuid.uuid4().hex}",
            issued_at=0.0,
            duration=state.decision_duration_s,
        )
        _phase_finished(selection_phase)
        backend = new_backend()
        execution_phase = f"decision{decision_index}_physx_execution"
        _phase_started(execution_phase)
        ledger = execute_hm3d_manifest(
            selected,
            token,
            backend,
            time_tolerance_s=args.receipt_time_tolerance_s,
            command_path_tolerance_m=0.25,
        )
        _phase_finished(execution_phase)
        engineering = backend.engineering_diagnostics
        communication = engineering.get("communication")
        delivery = engineering.get("message_delivery")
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
        realised_team_trajectory_audit = engineering.get("team_trajectory_diversity")
        if not isinstance(realised_team_trajectory_audit, dict):
            raise RuntimeError("CF2X backend omitted realised team-trajectory evidence")
        team_trajectory_audits.append(
            {
                "decision_id": decision_context.decision_id,
                **realised_team_trajectory_audit,
            }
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
        agents = engineering.get("agents")
        if not isinstance(agents, list):
            raise RuntimeError("CF2X execution diagnostics omit per-agent records")
        applied_paths: dict[str, list[tuple[float, float, float]]] = {}
        for agent in agents:
            if not isinstance(agent, dict) or not isinstance(agent.get("agent_id"), str):
                raise RuntimeError("CF2X execution contains a malformed agent diagnostic")
            raw_path = agent.get("actual_transit_path_m")
            if not isinstance(raw_path, list) or not raw_path:
                raise RuntimeError("CF2X execution omitted an actual transit trace")
            applied_paths[str(agent["agent_id"])] = [
                tuple(float(value) for value in point)
                for point in raw_path
                if isinstance(point, (list, tuple)) and len(point) == 3
            ]
            if len(applied_paths[str(agent["agent_id"])]) != len(raw_path):
                raise RuntimeError("CF2X actual transit trace contains a malformed point")
        expected_agent_ids = {f"uav{index}" for index in range(args.fleet_size)}
        if set(applied_paths) != expected_agent_ids:
            raise RuntimeError("CF2X actual transit traces do not cover the full team")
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
        # A later ray may correct a previously free tentative cell to occupied.
        # The post-merge public belief is therefore the sole authority for a
        # decision's new footprint.  Using the union of ray-local free cells
        # here would double-count such corrections and desynchronise QD from
        # the exploration metric.
        public_new_free_footprint, public_retracted_free_footprint = free_voxel_set_delta(
            public_free_keys_before,
            frozenset(team_belief.free_keys()),
        )
        public_free_delta_m3 = len(public_new_free_footprint) * 0.25**3
        expected_public_free_net_delta = (
            len(public_new_free_footprint) - len(public_retracted_free_footprint)
        )
        if team_belief.observed_free_count - public_free_before != expected_public_free_net_delta:
            raise RuntimeError("public free-voxel delta is inconsistent with its decision snapshot")
        execution_complete = not (
            ledger.failed_fragment_count
            or ledger.collision_count
            or ledger.out_of_bounds_count
            or ledger.static_clearance_contract_violation_count
        )
        qd_exclusion_reasons: list[str] = []
        if not execution_complete:
            qd_exclusion_reasons.append("EXECUTION_INCOMPLETE")
        if not public_new_free_footprint:
            qd_exclusion_reasons.append("NO_NEW_PUBLIC_FREE_VOXELS")
        if realised_team_trajectory_audit.get("status") != (
            "TEAM_TRAJECTORY_DIVERSITY_ADMITTED"
        ):
            qd_exclusion_reasons.extend(
                str(reason)
                for reason in realised_team_trajectory_audit.get("reasons", [])
            )
        qd_exclusion_reasons = sorted(set(qd_exclusion_reasons))
        qd_feasible = not qd_exclusion_reasons
        behavior_hash = canonical_sha256(
            {
                "selected_manifest_hash": selected.manifest_hash,
                "receipt_hashes": [receipt.digest for receipt in ledger.receipts],
                "descriptor": descriptor.to_dict(),
                "candidate_descriptor_features": candidate_descriptor_features.to_dict(),
                "public_new_free_footprint": sorted(public_new_free_footprint),
                "team_trajectory_diversity": realised_team_trajectory_audit,
            }
        )
        if args.strategy == "realised_qd":
            # Bind a QD intervention to what the executor actually did, using
            # only the public deficit available before this decision.
            predicted_descriptor = selection.get("selected_predicted_descriptor")
            if (
                not isinstance(predicted_descriptor, list)
                or len(predicted_descriptor) != 3
            ):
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
                "team_trajectory_diversity": realised_team_trajectory_audit,
                "note": "diagnostic_only_not_a_qd_archive_axis",
            },
            "public_new_free_voxel_keys": [
                list(key) for key in sorted(public_new_free_footprint)
            ],
            "public_new_free_footprint_sha256": canonical_sha256(
                [list(key) for key in sorted(public_new_free_footprint)]
            ),
            "public_new_free_volume_m3": public_free_delta_m3,
            "public_retracted_free_voxel_count": len(public_retracted_free_footprint),
            "public_retracted_free_footprint_sha256": canonical_sha256(
                [list(key) for key in sorted(public_retracted_free_footprint)]
            ),
            "public_free_net_voxel_delta": expected_public_free_net_delta,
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
                confirmed=confirmed,
            )
        )
        execution = ledger.to_public_dict()
        # Keep the immutable fragment receipts and the execution-chain facts
        # that explain a timeout.  These are post-action audit evidence only;
        # selectors never read them before choosing the common candidate pool.
        execution["fragment_receipts"] = [receipt.to_dict() for receipt in ledger.receipts]
        execution["execution_chain_diagnostics"] = {
            "execution_deadline_s": engineering.get("execution_deadline_s"),
            "token_authorization_duration_s": engineering.get(
                "token_authorization_duration_s"
            ),
            "wall_clock_timing_s": engineering.get("wall_clock_timing_s"),
            "team_trajectory_diversity": realised_team_trajectory_audit,
            "agents": [
                {
                    key: agent.get(key)
                    for key in (
                        "agent_id",
                        "transit_completed",
                        "transit_completed_at_s",
                        "transit_attempt_actual_end_s",
                        "transit_execution_deadline_s",
                        "transit_failure_reason",
                        "observation_started_at_s",
                        "observation_completed_at_s",
                        "next_unreached_waypoint_index",
                        "realized_transit_path_length_m",
                        "transit_collision",
                        "transit_out_of_bounds",
                        "minimum_static_mesh_clearance_m",
                    )
                }
                for agent in agents
                if isinstance(agent, dict)
            ],
        }
        decisions.append(
            {
                "decision_id": decision_context.decision_id,
                "public_belief_sha256_before": belief_before_hash,
                "public_candidate_pool_hash": pool_digest,
                "selected_manifest_hash": selected.manifest_hash,
                "selected_public_candidate_intent": list(selected.planned_descriptor),
                "selection": selection,
                "execution": execution,
                "source_observation_frame_count": len(backend.evaluator_observation_witnesses),
                "source_range_ray_count": len(backend.public_range_receipts),
                "frontier_emission": frontier_emission.to_dict(),
                "route_guard_events": route_guard_events,
                "candidate_guard_diagnostics": candidate_guard_diagnostics,
                "realised_qd": realised_qd_record,
                "public_belief_sha256_after": team_belief.content_sha256,
                "elapsed_physics_s": elapsed_s,
            }
        )
        round_debug.append({"communication": communication, "message_delivery": delivery})
        total_energy_j += ledger.total_energy_used_j
        total_collision_count += ledger.collision_count
        total_oob_count += ledger.out_of_bounds_count
        total_failed_fragments += ledger.failed_fragment_count
        total_executed_fragments += ledger.executed_fragment_count
        receipt_hashes.extend(receipt.digest for receipt in ledger.receipts)
        if ledger.failed_fragment_count:
            # A receipt-backed flight failure remains a scored episode.  The
            # metric keeps its observed volume constant through the frozen T.
            terminal_outcome = "executed_terminal_fragment_failure"
            break
        if len(backend.final_root_positions_m) != args.fleet_size:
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
    _phase_started("final_metric_and_receipt_audits")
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
    realised_qd_audit = audit_realised_qd_richness(realised_qd_descriptors)
    intent_receipt_alignment = audit_intent_realised_alignment(
        realised_qd_intents,
        realised_qd_descriptors,
    )
    footprint_separation = audit_realised_qd_footprint_separation(
        realised_qd_descriptors,
        realised_qd_footprints,
    )
    initial_pool_hash = pool_hashes[0]
    _phase_finished("final_metric_and_receipt_audits")
    execution = {
        "collision_count": total_collision_count,
        "out_of_bounds_count": total_oob_count,
        "failed_fragment_count": total_failed_fragments,
        "executed_fragment_count": total_executed_fragments,
        "planned_fragment_count": args.fleet_size * 2 * (len(decisions) + 1),
        "terminal_outcome": terminal_outcome,
        "receipt_count": len(receipt_hashes),
        "receipt_hashes": receipt_hashes,
        "total_energy_used_j": total_energy_j,
    }
    payload = {
        "schema_version": "hm3d-p07-exploration-execution-v1",
        "status": "P07_EXECUTION_SMOKE_COMPLETE",
        "synthetic": False,
        "formal_result": False,
        "p07_task_validity_closed": False,
        "claim_limit": (
            "Train-only QD replay calibration only; it validates public-receipt descriptor "
            "richness and repeatability and is not a P07 baseline or formal result."
            if qd_calibration
            else (
                "Real target-free development episode only. It validates the online public-receipt "
                "loop and does not close P07 or establish a formal baseline ranking."
            )
        ),
        "runner_version": RUNNER_VERSION,
        "runner_wall_clock_timing_s": {
            "schema_version": "hm3d-p07-runner-wall-clock-v1",
            "phase_seconds": runner_phase_seconds,
            "total_before_record_write_s": time.perf_counter() - runner_wall_started,
        },
        "scene_id": args.scene_id,
        "selection_partition": args.split,
        "split_manifest_sha256": split_manifest_sha256,
        "strategy": args.strategy,
        "qd_calibration_mode": args.qd_calibration_mode,
        "random_key": args.random_key,
        "selector_backbone_sha256": qd_selector_backbone_sha256(
            utility_slack=QD_UTILITY_SLACK
        ),
        "public_context": root_context.to_dict(),
        "public_context_hash": root_context.digest,
        "public_episode_id": root_context.episode_id,
        "fleet_size": args.fleet_size,
        "candidate_limit": args.candidate_limit,
        "decision_count": len(decisions),
        "action_budget_s": args.action_budget_s,
        "elapsed_physics_s": elapsed_s,
        "action_budget_utilization": action_budget_utilization,
        "terminal_outcome": terminal_outcome,
        "bootstrap": bootstrap,
        "physics_dt_s": args.physics_dt_s,
        "receipt_time_tolerance_s": args.receipt_time_tolerance_s,
        "sensor_profile_sha256": profile.entitlement_hash,
        "public_contract_sha256": public_contract_sha256,
        "evaluation_denominator_sha256": denominator_sha256,
        "communication_contract": communication_contract.to_dict(),
        "communication_contract_sha256": communication_contract.digest,
        "communication": communication,
        "communication_contract_audit": communication_audit,
        "collision_usd_sha256": collision_usd_sha256,
        "cf2x_usd_sha256": _sha256(paths["cf2x"]),
        "initial_public_relay_graph": initial_start_graph.to_dict(),
        "initial_position_source_sha256": _sha256(paths["poses"]),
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
            "selector_backbone_sha256": qd_selector_backbone_sha256(
                utility_slack=QD_UTILITY_SLACK
            ),
            "utility_slack": QD_UTILITY_SLACK,
            "history": qd_history_summary,
            "admissions": realised_qd_admissions,
        },
        "team_collaboration_audit": {
            "schema_version": "hm3d-team-collaboration-episode-v1",
            "decision_audits": team_trajectory_audits,
            "observable_decision_count": sum(
                bool(row.get("observable")) for row in team_trajectory_audits
            ),
            "translated_duplicate_decision_count": sum(
                bool(row.get("duplicate_pair_count")) for row in team_trajectory_audits
            ),
            "passed": bool(team_trajectory_audits)
            and any(bool(row.get("observable")) for row in team_trajectory_audits)
            and not any(
                bool(row.get("duplicate_pair_count")) for row in team_trajectory_audits
            ),
        },
        "execution": execution,
        "decisions": decisions,
        "public_observation_summary": {
            "source_observation_binding": True,
            "public_team_belief_sha256": team_belief.content_sha256,
            "public_observed_free_voxel_count": team_belief.observed_free_count,
            "evaluator_confirmed_free_voxel_count": len(confirmed),
        },
        "frontier_emissions": frontier_emissions,
        "engineering_debug": {
            "execution": {"communication": communication, "message_delivery": delivery},
            "bootstrap_communication": bootstrap_communication,
            "evaluator_esdf_cache": {
                "flight_space": evaluator_esdf_cache,
                "guard_clearance": clearance_field_metadata.get("evaluator_esdf_cache"),
            },
        },
    }
    payload["runtime_record_sha256"] = canonical_sha256(payload)
    _write_new(paths["output"], payload)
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
    payload["runtime_record_sha256"] = canonical_sha256(payload)
    _write_new(output, payload)


def _entrypoint() -> int:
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
