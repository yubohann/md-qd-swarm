"""Build immutable P08 QD selections from public plans and real train receipts.

The Isaac runner executes exactly one already-selected team route.  Keeping QD
selection here makes that boundary auditable: a runner may consume a selection
artifact, but it cannot invent an archive, silently change a candidate pool, or
turn an incomplete execution into a QD history row.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from aerocity_method.adapters.hm3d_baselines import candidate_intent_from_public_paths
from aerocity_method.contracts.io import (
    canonical_sha256,
    finite_number,
    require_identifier,
    require_sha256,
)
from aerocity_method.contracts.models import (
    CandidateFragmentManifest,
    FragmentInstance,
    FragmentTypeSignature,
    PublicMethodContext,
)
from aerocity_method.evaluation.hm3d_asset_provenance import (
    verify_hm3d_asset_provenance,
)
from aerocity_method.evaluation.hm3d_exploration_plan import (
    PublicExplorationExecutionPlan,
    PublicTeamCandidatePlan,
)
from aerocity_method.runtime.hm3d_realised_qd import (
    HM3D_CANDIDATE_INTENT_SPEC,
    HM3D_REALISED_QD_ARCHIVE_SPEC,
    HM3D_REALISED_QD_SCHEMA_VERSION,
    PlannedQDSelector,
    QDArchive,
    RealisedQDDescriptor,
    ReceiptGroundedQDSelector,
    audit_cross_scene_intent_realised_alignment,
    audit_intent_realised_alignment,
    audit_public_candidate_intent_richness,
    audit_realised_qd_footprint_separation,
    audit_realised_qd_richness,
    qd_selector_backbone_sha256,
)

# A candidate pool can look diverse before physics, while the executed modes
# collapse after clearance protection and low-level tracking. These rows are a
# train-only calibration cohort, not merely the six archive entries needed to
# begin QD selection. Twenty-four distinct candidates give the 4x4x4
# descriptor enough broad samples and within-cell comparisons to falsify
# pseudo-diversity without requiring a full experimental matrix.
TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_SAMPLES = 24
TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_UNIQUE_CANDIDATES = 24
# A single building can establish that a descriptor has a meaningful local
# footprint, but it cannot establish that intent-to-receipt prediction carries
# over to a new HM3D building.  The dense scene supplies within-scene footprint
# pairs; the two additional scenes make the predictor's transfer falsifiable.
TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_SCENES = 3
TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_RECEIPTS_PER_SCENE = 6
TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_DENSE_SCENE_RECEIPTS = 24

P08_QD_PAIR_CONTRACT_SCHEMA_VERSION = "hm3d-p08-qd-pair-contract-v1"
P08_QD_SELECTION_SCHEMA_VERSION = "hm3d-p08-qd-selection-v2"
P07_EXECUTION_SCHEMA_VERSION = "hm3d-p07-camera-free-exploration-execution-v1"
_P08_STRATEGIES = frozenset({"no_qd", "planned_qd", "realised_qd"})
_P08_PARTITIONS = frozenset({"train", "validation"})
_UTILITY_SLACK = 0.10
_PHYSICS_DT_S = 1.0 / 120.0
_RECEIPT_TIME_TOLERANCE_S = 0.25


def _sha(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a SHA-256 digest")
    require_sha256(value, label)
    return value


def _number(value: object, label: str) -> float:
    return finite_number(value, label)


def _descriptor(payload: object, label: str) -> RealisedQDDescriptor:
    if not isinstance(payload, Mapping):
        raise ValueError(f"{label} must be an object")
    return RealisedQDDescriptor(
        vertical_motion_ratio=_number(payload.get("vertical_motion_ratio"), f"{label}.vertical"),
        team_spatial_dispersion=_number(payload.get("team_spatial_dispersion"), f"{label}.dispersion"),
        workload_balance=_number(payload.get("workload_balance"), f"{label}.balance"),
        schema_version=str(payload.get("schema_version")),
    )


class _WarmupHistoryRow(Protocol):
    candidate_id: str
    intent: tuple[float, float, float]


def _intent_cell_key(values: Sequence[float]) -> tuple[int, int, int]:
    """Return the frozen public intent cell used only to balance warm-up runs.

    This is deliberately not an archive insertion.  Before enough real
    receipts exist, planned intent is useful solely for scheduling a diverse
    *calibration* set of safe executions.  The realised descriptor and its
    footprint audit remain the authority for enabling QD.
    """

    return HM3D_CANDIDATE_INTENT_SPEC.cell(tuple(float(value) for value in values))


def _coverage_balanced_warmup_candidate(
    candidates: Sequence[CandidateFragmentManifest],
    history: Sequence[_WarmupHistoryRow],
) -> tuple[CandidateFragmentManifest, dict[str, object]]:
    """Pick a legal public candidate from the least-covered intent mode.

    The routine has no task-quality claim and does not read a QD archive.  It
    merely avoids spending the expensive real-physics calibration budget on a
    single, high-utility planned mode.  Once a mode is selected, public
    utility breaks ties; repeated selection of the same manifest is postponed
    until every manifest in that mode has been observed.
    """

    legal = tuple(candidate for candidate in candidates if candidate.feasible)
    if not legal:
        raise ValueError("QD warmup needs at least one legal public candidate")
    grouped: dict[tuple[int, int, int], list[CandidateFragmentManifest]] = {}
    for candidate in legal:
        grouped.setdefault(_intent_cell_key(candidate.planned_descriptor), []).append(candidate)
    counts = Counter(_intent_cell_key(row.intent) for row in history)
    selected_ids = Counter(row.candidate_id for row in history)
    minimum_count = min(counts.get(cell, 0) for cell in grouped)
    target_cells = tuple(sorted(cell for cell in grouped if counts.get(cell, 0) == minimum_count))

    def rank(candidate: CandidateFragmentManifest) -> tuple[float, float, str]:
        # Fewer visits to the exact manifest first, then retain the same public
        # quality-per-cost convention shared with no-QD.
        return (
            -float(selected_ids.get(candidate.candidate_id, 0)),
            candidate.quality_hint / max(1.0, candidate.cost_hint),
            candidate.manifest_hash,
        )

    target_candidates = tuple(
        candidate for cell in target_cells for candidate in grouped[cell]
    )
    selected = max(target_candidates, key=rank)
    return selected, {
        "mode": "intent_cell_coverage_calibration_v1",
        "selected_intent_cell": list(_intent_cell_key(selected.planned_descriptor)),
        "selected_intent_cell_prior_count": counts.get(
            _intent_cell_key(selected.planned_descriptor), 0
        ),
        "least_covered_intent_cells": [list(cell) for cell in target_cells],
        "legal_intent_cell_count": len(grouped),
        "history_receipt_count": len(history),
        "claim_limit": (
            "Train-only receipt-coverage scheduling; planned intent is not a realised-QD "
            "archive coordinate and does not establish a QD effect."
        ),
    }


@dataclass(frozen=True, slots=True)
class P08QDPairContract:
    """Fields that must be byte-identical across one P08 three-way pair."""

    selection_partition: str
    scene_id: str
    fleet_size: int
    random_key: int
    public_episode_id: str
    public_context_hash: str
    public_candidate_pool_hash: str
    sensor_profile_sha256: str
    public_contract_sha256: str
    evaluation_denominator_sha256: str
    communication_contract_sha256: str
    action_budget_s: float
    candidate_limit: int
    physics_dt_s: float
    receipt_time_tolerance_s: float
    selector_backbone_sha256: str
    schema_version: str = P08_QD_PAIR_CONTRACT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != P08_QD_PAIR_CONTRACT_SCHEMA_VERSION:
            raise ValueError("P08 pair contract schema mismatch")
        if self.selection_partition not in _P08_PARTITIONS:
            raise ValueError("P08 selection partition is invalid")
        require_identifier(self.scene_id, "P08 scene_id")
        require_identifier(self.public_episode_id, "P08 public_episode_id")
        if self.fleet_size not in {2, 4, 6}:
            raise ValueError("P08 needs a fleet size in {2, 4, 6}")
        if not isinstance(self.random_key, int) or isinstance(self.random_key, bool):
            raise ValueError("P08 random_key must be an integer")
        if self.candidate_limit < 2:
            raise ValueError("P08 candidate_limit must be at least two")
        for name in (
            "public_context_hash",
            "public_candidate_pool_hash",
            "sensor_profile_sha256",
            "public_contract_sha256",
            "evaluation_denominator_sha256",
            "communication_contract_sha256",
            "selector_backbone_sha256",
        ):
            _sha(getattr(self, name), name)
        for name in ("action_budget_s", "physics_dt_s", "receipt_time_tolerance_s"):
            if _number(getattr(self, name), name) <= 0.0:
                raise ValueError(f"{name} must be positive")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "selection_partition": self.selection_partition,
            "scene_id": self.scene_id,
            "fleet_size": self.fleet_size,
            "random_key": self.random_key,
            "public_episode_id": self.public_episode_id,
            "public_context_hash": self.public_context_hash,
            "public_candidate_pool_hash": self.public_candidate_pool_hash,
            "sensor_profile_sha256": self.sensor_profile_sha256,
            "public_contract_sha256": self.public_contract_sha256,
            "evaluation_denominator_sha256": self.evaluation_denominator_sha256,
            "communication_contract_sha256": self.communication_contract_sha256,
            "action_budget_s": self.action_budget_s,
            "candidate_limit": self.candidate_limit,
            "physics_dt_s": self.physics_dt_s,
            "receipt_time_tolerance_s": self.receipt_time_tolerance_s,
            "selector_backbone_sha256": self.selector_backbone_sha256,
        }


def pair_contract_for_plan(
    plan: PublicExplorationExecutionPlan,
    *,
    selection_partition: str,
    random_key: int,
) -> P08QDPairContract:
    """Freeze the common public contract before any branch is selected."""

    context = _public_context(plan)
    profile = {
        "mode": "sparse_range_3d",
        "rgb_enabled": False,
        "depth_enabled": False,
        "range_enabled": True,
        "update_hz": 10.0,
        "source_observation_id": True,
    }
    return P08QDPairContract(
        selection_partition=selection_partition,
        scene_id=plan.scene_id,
        fleet_size=len(plan.agent_ids),
        random_key=random_key,
        public_episode_id=plan.episode_id,
        public_context_hash=context.digest,
        public_candidate_pool_hash=plan.digest,
        sensor_profile_sha256=canonical_sha256(profile),
        public_contract_sha256=canonical_sha256(
            {
                "task": "hm3d-target-free-public-sparse-range-exploration-v1",
                "plan_schema": plan.schema_version,
                "qd_descriptor_schema": HM3D_REALISED_QD_SCHEMA_VERSION,
            }
        ),
        evaluation_denominator_sha256=canonical_sha256(
            {
                "metric": "Explored-Free-Flight-Volume-AUC_time",
                "denominator": "frozen-evaluator-free-flight-volume",
                "horizon_s": plan.decision_duration_s,
            }
        ),
        communication_contract_sha256=canonical_sha256(
            {"mode": "range_los_relay", "max_range_m": 10.0, "message_ttl_s": 0.5}
        ),
        action_budget_s=plan.decision_duration_s,
        candidate_limit=len(plan.candidates),
        physics_dt_s=_PHYSICS_DT_S,
        receipt_time_tolerance_s=_RECEIPT_TIME_TOLERANCE_S,
        selector_backbone_sha256=qd_selector_backbone_sha256(utility_slack=_UTILITY_SLACK),
    )


def _public_context(plan: PublicExplorationExecutionPlan) -> PublicMethodContext:
    return PublicMethodContext(
        context_id=f"{plan.episode_id}-public-context",
        episode_id=plan.episode_id,
        decision_id=f"{plan.episode_id}-decision-0",
        agent_features=tuple(
            (agent_id, tuple(position))
            for agent_id, position in zip(plan.agent_ids, plan.initial_positions_m, strict=True)
        ),
        public_features=(
            ("sensor_profile", "sparse_range_3d"),
            ("decision_duration_s", plan.decision_duration_s),
        ),
        budget=(("planner_calls_remaining", 1.0),),
    )


def _manifest(plan: PublicExplorationExecutionPlan, candidate: PublicTeamCandidatePlan) -> CandidateFragmentManifest:
    context = _public_context(plan)
    fragments = tuple(
        FragmentInstance(
            instance_fragment_id=f"{plan.episode_id}-{candidate.candidate_id}-{route.agent_id}-transit",
            type_signature=FragmentTypeSignature(
                "transit", (("mode", "geometry-search"), ("sensor_profile", "sparse_range_3d"))
            ),
            episode_id=plan.episode_id,
            decision_id=context.decision_id,
            agent_id=route.agent_id,
            planned_start=0.0,
            planned_end=plan.decision_duration_s,
            path=route.route_m,
            pose_mode="transit",
            context_bucket="hm3d-sparse-range",
        )
        for route in candidate.routes
    )
    return CandidateFragmentManifest(
        candidate_id=candidate.candidate_id,
        context_hash=context.digest,
        fragments=fragments,
        planned_descriptor=candidate_intent_from_public_paths(
            tuple(route.route_m for route in candidate.routes)
        ),
        feasible=not candidate.fixed_altitude_control,
        quality_hint=candidate.expected_free_gain_m3,
        # Use exactly the public cost semantics of the no-QD selector.
        cost_hint=candidate.energy_hint_j + candidate.route_length_m,
        source="hm3d-p08-public-plan-candidate",
    )


def manifests_for_plan(plan: PublicExplorationExecutionPlan) -> tuple[CandidateFragmentManifest, ...]:
    return tuple(_manifest(plan, candidate) for candidate in plan.candidates if not candidate.fixed_altitude_control)


@dataclass(frozen=True, slots=True)
class ReceiptHistoryRow:
    scene_id: str
    candidate_id: str
    candidate_manifest_hash: str
    intent: tuple[float, float, float]
    realised: RealisedQDDescriptor
    public_quality: float
    public_cost: float
    execution_receipt_sha256: str
    public_new_free_voxel_keys: tuple[tuple[int, int, int], ...]
    source_record_sha256: str


def receipt_history_from_p07(payload: Mapping[str, Any]) -> ReceiptHistoryRow:
    """Decode only a complete v3 train receipt; invalid history fails closed."""

    if payload.get("schema_version") != P07_EXECUTION_SCHEMA_VERSION:
        raise ValueError("QD history requires the current camera-free P07 execution schema")
    if payload.get("status") != "P07_EXPLORATION_EXECUTION_COMPLETE":
        raise ValueError("QD history requires a completed P07 execution")
    if payload.get("synthetic") is not False or payload.get("formal_result") is not False:
        raise ValueError("QD history must be a non-synthetic development execution")
    if payload.get("selection_partition") != "train":
        raise ValueError("QD history may contain only train receipts")
    scene_id = require_identifier(payload.get("scene_id"), "QD history scene_id")
    verify_hm3d_asset_provenance(
        payload.get("asset_provenance"),
        scene_id=scene_id,
        expected_split="train",
    )
    unsigned = dict(payload)
    record_sha = _sha(unsigned.pop("runtime_record_sha256", None), "P07 runtime record hash")
    if canonical_sha256(unsigned) != record_sha:
        raise ValueError("P07 history record hash does not match its content")
    receipt = payload.get("execution_receipt")
    if not isinstance(receipt, Mapping) or receipt.get("unrecoverable_failure") is not False:
        raise ValueError("QD history requires a safe completed execution receipt")
    qd = payload.get("realised_qd_receipt")
    if not isinstance(qd, Mapping):
        raise ValueError("P07 history lacks a realised-QD receipt")
    if qd.get("descriptor_schema_version") != HM3D_REALISED_QD_SCHEMA_VERSION:
        raise ValueError("QD history receipt does not use the frozen v3 descriptor")
    if qd.get("executed") is not True:
        raise ValueError("QD history candidate was not actually executed")
    intent_raw = qd.get("public_candidate_intent")
    if not isinstance(intent_raw, Sequence) or isinstance(intent_raw, (str, bytes)) or len(intent_raw) != 3:
        raise ValueError("QD history candidate intent is malformed")
    intent = tuple(_number(value, "QD history candidate intent") for value in intent_raw)
    if any(value < 0.0 or value > 1.0 for value in intent):
        raise ValueError("QD history candidate intent lies outside [0, 1]")
    footprint = qd.get("public_new_free_voxel_keys")
    if not isinstance(footprint, list) or not footprint:
        raise ValueError("QD history requires a non-empty public execution footprint")
    for key in footprint:
        if not isinstance(key, list) or len(key) != 3 or any(
            not isinstance(value, int) or isinstance(value, bool) for value in key
        ):
            raise ValueError("QD history footprint key is invalid")
    if canonical_sha256(footprint) != _sha(
        qd.get("public_new_free_footprint_sha256"), "QD history footprint hash"
    ):
        raise ValueError("QD history footprint hash does not match its keys")
    outcomes = receipt.get("agent_outcomes")
    if not isinstance(outcomes, list) or not outcomes:
        raise ValueError("QD history receipt lacks agent outcomes")
    public_cost = sum(_number(row.get("energy_j"), "QD history energy") for row in outcomes if isinstance(row, Mapping))
    if public_cost < 0.0 or len(outcomes) != sum(isinstance(row, Mapping) for row in outcomes):
        raise ValueError("QD history agent outcomes are malformed")
    candidate_id = qd.get("selected_candidate_id")
    if not isinstance(candidate_id, str) or not candidate_id:
        raise ValueError("QD history selected candidate ID is invalid")
    return ReceiptHistoryRow(
        scene_id=scene_id,
        candidate_id=candidate_id,
        candidate_manifest_hash=_sha(qd.get("selected_candidate_sha256"), "QD history candidate hash"),
        intent=intent,  # type: ignore[arg-type]
        realised=_descriptor(qd.get("descriptor"), "QD history descriptor"),
        public_quality=float(len(footprint)),
        public_cost=public_cost,
        execution_receipt_sha256=_sha(
            qd.get("execution_receipt_sha256"), "QD history execution receipt hash"
        ),
        public_new_free_voxel_keys=tuple(
            (key[0], key[1], key[2]) for key in footprint
        ),
        source_record_sha256=record_sha,
    )


def _scene_admission(history: Sequence[ReceiptHistoryRow]) -> dict[str, object]:
    """Keep local footprint semantics and cross-scene transfer separate.

    Voxel keys are local to an HM3D scene.  Comparing their Jaccard overlap
    across buildings would manufacture dissimilarity, so footprint validation
    is intentionally restricted to one sufficiently sampled calibration
    building.  Generalisation is checked separately by holding whole scenes
    out of the intent-to-receipt predictor.
    """

    by_scene: dict[str, list[ReceiptHistoryRow]] = {}
    for row in history:
        by_scene.setdefault(row.scene_id, []).append(row)
    counts = {scene_id: len(rows) for scene_id, rows in by_scene.items()}
    calibration_scene_id = (
        min(counts, key=lambda scene_id: (-counts[scene_id], scene_id)) if counts else None
    )
    calibration_rows = () if calibration_scene_id is None else tuple(by_scene[calibration_scene_id])
    footprint_audit = audit_realised_qd_footprint_separation(
        tuple(row.realised for row in calibration_rows),
        tuple(row.public_new_free_voxel_keys for row in calibration_rows),
    )
    cross_scene_alignment = audit_cross_scene_intent_realised_alignment(
        tuple(row.intent for row in history),
        tuple(row.realised for row in history),
        tuple(row.scene_id for row in history),
        minimum_scenes=TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_SCENES,
        minimum_samples_per_scene=TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_RECEIPTS_PER_SCENE,
    )
    reasons: list[str] = []
    if len(counts) < TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_SCENES:
        reasons.append("QD_TRAIN_SCENE_DIVERSITY_NOT_ADMITTED")
    if any(
        count < TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_RECEIPTS_PER_SCENE
        for count in counts.values()
    ):
        reasons.append("QD_TRAIN_SCENE_RECEIPT_FLOOR_NOT_MET")
    if len(calibration_rows) < TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_DENSE_SCENE_RECEIPTS:
        reasons.append("QD_DENSE_FOOTPRINT_CALIBRATION_SCENE_MISSING")
    if footprint_audit.status != "QD_FOOTPRINT_SEPARATION_ADMITTED":
        reasons.append("QD_FOOTPRINT_SEPARATION_NOT_ADMITTED")
    if cross_scene_alignment.status != "QD_CROSS_SCENE_ALIGNMENT_ADMITTED":
        reasons.append("QD_CROSS_SCENE_ALIGNMENT_NOT_ADMITTED")
    return {
        "status": "QD_TRAIN_SCENE_ADMITTED" if not reasons else "QD_TRAIN_SCENE_NOT_ADMITTED",
        "scene_count": len(counts),
        "minimum_scene_count": TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_SCENES,
        "minimum_receipts_per_scene": TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_RECEIPTS_PER_SCENE,
        "minimum_dense_scene_receipts": TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_DENSE_SCENE_RECEIPTS,
        "scene_receipt_counts": [
            {"scene_id": scene_id, "receipt_count": counts[scene_id]}
            for scene_id in sorted(counts)
        ],
        "footprint_calibration_scene_id": calibration_scene_id,
        "footprint_calibration_receipt_count": len(calibration_rows),
        "footprint_separation": footprint_audit.to_dict(),
        "cross_scene_intent_receipt_alignment": cross_scene_alignment.to_dict(),
        "reasons": reasons,
    }


def _realised_history_admission(history: Sequence[ReceiptHistoryRow]) -> dict[str, object]:
    """Gate QD selection on realised, not merely archived, behavioural evidence.

    ``len(archive) >= 6`` only says that six bins happened to be occupied.  It
    cannot tell whether the execution modes are balanced, distinguish public
    space, or can be predicted from a candidate's public intent.  Those three
    properties are prerequisites for selection, not just post-hoc P08
    diagnostics.
    """

    descriptors = tuple(row.realised for row in history)
    descriptor_audit = audit_realised_qd_richness(
        descriptors,
        minimum_samples=TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_SAMPLES,
    )
    scene_admission = _scene_admission(history)
    alignment_audit = audit_intent_realised_alignment(
        tuple(row.intent for row in history),
        descriptors,
        minimum_samples=TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_SAMPLES,
    )
    unique_candidate_ids = len({row.candidate_id for row in history})
    unique_candidate_manifests = len({row.candidate_manifest_hash for row in history})
    reasons: list[str] = []
    if (
        unique_candidate_ids < TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_UNIQUE_CANDIDATES
        or unique_candidate_manifests < TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_UNIQUE_CANDIDATES
    ):
        reasons.append("QD_TRAIN_RECEIPTS_NOT_INDEPENDENT")
    if descriptor_audit.status != "QD_DESCRIPTOR_ADMITTED":
        reasons.append("QD_DESCRIPTOR_NOT_ADMITTED")
    if scene_admission["status"] != "QD_TRAIN_SCENE_ADMITTED":
        reasons.extend(scene_admission["reasons"])
    if alignment_audit.status != "QD_INTENT_RECEIPT_ALIGNMENT_ADMITTED":
        reasons.append("QD_INTENT_RECEIPT_ALIGNMENT_NOT_ADMITTED")
    return {
        "status": "QD_RECEIPT_HISTORY_ADMITTED" if not reasons else "QD_RECEIPT_HISTORY_NOT_ADMITTED",
        "reasons": reasons,
        "realised_descriptor": descriptor_audit.to_dict(),
        "scene_admission": scene_admission,
        "intent_receipt_alignment": alignment_audit.to_dict(),
        "candidate_independence": {
            "sample_count": len(history),
            "unique_candidate_id_count": unique_candidate_ids,
            "unique_candidate_manifest_count": unique_candidate_manifests,
            "minimum_unique_candidate_count": TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_UNIQUE_CANDIDATES,
            "status": (
                "QD_TRAIN_CANDIDATES_INDEPENDENT"
                if (
                    unique_candidate_ids
                    >= TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_UNIQUE_CANDIDATES
                    and unique_candidate_manifests
                    >= TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_UNIQUE_CANDIDATES
                )
                else "QD_TRAIN_CANDIDATES_NOT_INDEPENDENT"
            ),
        },
    }


@dataclass(frozen=True, slots=True)
class P08QDSelectionArtifact:
    strategy: str
    pair_contract: P08QDPairContract
    public_plan_sha256: str
    selected_candidate_id: str
    selected_candidate_sha256: str
    selection: Mapping[str, object]
    candidate_intent_audit: Mapping[str, object]
    realised_history_admission: Mapping[str, object]
    history_source_record_sha256: tuple[str, ...]
    warmup_only: bool
    status: str
    schema_version: str = P08_QD_SELECTION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != P08_QD_SELECTION_SCHEMA_VERSION:
            raise ValueError("P08 QD selection schema mismatch")
        if self.strategy not in _P08_STRATEGIES:
            raise ValueError("P08 QD selection strategy is invalid")
        _sha(self.public_plan_sha256, "P08 public plan hash")
        require_identifier(self.selected_candidate_id, "P08 selected candidate")
        _sha(self.selected_candidate_sha256, "P08 selected candidate hash")
        if self.status not in {"QD_SELECTION_READY", "QD_SELECTION_ABSTAINED"}:
            raise ValueError("P08 QD selection status is invalid")
        if not isinstance(self.warmup_only, bool):
            raise ValueError("P08 warmup_only must be boolean")
        if self.warmup_only and (
            self.strategy != "no_qd" or self.pair_contract.selection_partition != "train"
        ):
            raise ValueError("QD warmup selection is restricted to train no-QD")
        if (
            not isinstance(self.selection, Mapping)
            or not isinstance(self.candidate_intent_audit, Mapping)
            or not isinstance(self.realised_history_admission, Mapping)
        ):
            raise ValueError("P08 QD selection audit is malformed")
        for value in self.history_source_record_sha256:
            _sha(value, "P08 QD history source record hash")

    def to_dict(self) -> dict[str, object]:
        payload = {
            "schema_version": self.schema_version,
            "status": self.status,
            "strategy": self.strategy,
            "pair_contract": self.pair_contract.to_dict(),
            "public_plan_sha256": self.public_plan_sha256,
            "selected_candidate_id": self.selected_candidate_id,
            "selected_candidate_sha256": self.selected_candidate_sha256,
            "selection": dict(self.selection),
            "candidate_intent_audit": dict(self.candidate_intent_audit),
            "realised_history_admission": dict(self.realised_history_admission),
            "history_source_record_sha256": list(self.history_source_record_sha256),
            "warmup_only": self.warmup_only,
            "synthetic": False,
            "formal_result": False,
        }
        return {**payload, "selection_artifact_sha256": canonical_sha256(payload)}


def compile_p08_qd_selection(
    plan: PublicExplorationExecutionPlan,
    *,
    strategy: str,
    pair_contract: P08QDPairContract,
    history_records: Sequence[Mapping[str, Any]] = (),
    warmup_candidate_id: str | None = None,
    warmup_coverage: bool = False,
) -> P08QDSelectionArtifact:
    """Create a selection artifact; realised-QD abstains rather than guesses."""

    if strategy not in _P08_STRATEGIES:
        raise ValueError("unsupported P08 QD strategy")
    if pair_contract.scene_id != plan.scene_id or pair_contract.public_episode_id != plan.episode_id:
        raise ValueError("P08 pair contract does not match public plan identity")
    if pair_contract.public_candidate_pool_hash != plan.digest:
        raise ValueError("P08 pair contract does not match the public candidate pool")
    if warmup_candidate_id is not None and warmup_coverage:
        raise ValueError("QD warmup may use either an explicit candidate or coverage scheduling")
    if warmup_candidate_id is not None or warmup_coverage:
        if warmup_candidate_id is not None:
            require_identifier(warmup_candidate_id, "QD warmup candidate")
        if strategy != "no_qd" or pair_contract.selection_partition != "train":
            raise ValueError("QD warmup selection is restricted to train no-QD")
    candidates = manifests_for_plan(plan)
    intent_audit = audit_public_candidate_intent_richness(candidates)
    if not candidates:
        raise ValueError("P08 QD selection needs public free-height candidates")
    utilities = {
        candidate.candidate_id: candidate.quality_hint / max(1.0, candidate.cost_hint)
        for candidate in candidates
    }
    base_selected = min(
        candidates, key=lambda candidate: (-utilities[candidate.candidate_id], candidate.manifest_hash)
    )
    history = tuple(receipt_history_from_p07(row) for row in history_records)
    if strategy == "realised_qd":
        history_admission = _realised_history_admission(history)
    else:
        history_admission = {
            "status": "QD_RECEIPT_HISTORY_NOT_REQUIRED",
            "reasons": [],
        }
    if strategy == "no_qd":
        warmup_schedule: dict[str, object] | None = None
        if warmup_candidate_id is not None:
            selected = next(
                (candidate for candidate in candidates if candidate.candidate_id == warmup_candidate_id),
                None,
            )
            warmup_schedule = {"mode": "explicit_candidate_calibration_v1"}
        elif warmup_coverage:
            selected, warmup_schedule = _coverage_balanced_warmup_candidate(candidates, history)
        else:
            selected = base_selected
        if selected is None:
            raise ValueError("QD warmup candidate is not in the legal free-height pool")
        selection: dict[str, object] = {
            "strategy": strategy,
            "selected_candidate_id": selected.candidate_id,
            "selected_manifest_hash": selected.manifest_hash,
            "base_best_candidate_id": base_selected.candidate_id,
            "diversity_changed_selection": False,
            "qd_abstained": True,
            "archive_entry_count": 0,
            "archive_revision": 0,
            "candidate_scores": sorted(utilities.items()),
            "warmup_only": warmup_candidate_id is not None or warmup_coverage,
        }
        if warmup_schedule is not None:
            selection["warmup_schedule"] = warmup_schedule
        status = "QD_SELECTION_READY"
    elif strategy == "planned_qd":
        archive = QDArchive(HM3D_REALISED_QD_ARCHIVE_SPEC)
        selector = PlannedQDSelector(archive, utility_slack=_UTILITY_SLACK)
        for index, row in enumerate(history):
            selector.observe_intent(
                row.intent,
                public_quality=row.public_quality,
                public_cost=row.public_cost,
                source_id=f"train-receipt-{index}",
            )
        selected, planned = selector.select(candidates, base_utilities=utilities)
        selection = {"strategy": strategy, **planned.to_dict(), "qd_abstained": False, "archive_revision": archive.revision}
        status = "QD_SELECTION_READY"
    else:
        archive = QDArchive(HM3D_REALISED_QD_ARCHIVE_SPEC)
        selector = ReceiptGroundedQDSelector(
            archive,
            minimum_evidence=12,
            neighbours=3,
            utility_slack=_UTILITY_SLACK,
        )
        for row in history:
            selector.observe_receipt(
                candidate_id=row.candidate_id,
                candidate_manifest_hash=row.candidate_manifest_hash,
                intent=row.intent,
                realised=row.realised,
                public_quality=row.public_quality,
                public_cost=row.public_cost,
                execution_receipt_sha256=row.execution_receipt_sha256,
            )
        if (
            intent_audit.status != "QD_CANDIDATE_INTENT_ADMITTED"
            or not selector.qualified
            or history_admission["status"] != "QD_RECEIPT_HISTORY_ADMITTED"
        ):
            selected = base_selected
            selection = {
                "strategy": strategy,
                "selected_candidate_id": selected.candidate_id,
                "selected_manifest_hash": selected.manifest_hash,
                "base_best_candidate_id": selected.candidate_id,
                "diversity_changed_selection": False,
                "qd_abstained": True,
                "archive_entry_count": len(archive),
                "archive_revision": archive.revision,
                "evidence_count": selector.evidence_count,
                "abstention_reason": (
                    "QD_CANDIDATE_INTENT_NOT_ADMITTED"
                    if intent_audit.status != "QD_CANDIDATE_INTENT_ADMITTED"
                    else (
                        "QD_RECEIPT_ARCHIVE_NOT_QUALIFIED"
                        if not selector.qualified
                        else "QD_RECEIPT_HISTORY_NOT_ADMITTED"
                    )
                ),
            }
            status = "QD_SELECTION_ABSTAINED"
        else:
            selected, realised = selector.select(candidates, base_utilities=utilities)
            selection = {"strategy": strategy, **realised.to_dict()}
            status = "QD_SELECTION_READY"
    selected_candidate = next(candidate for candidate in plan.candidates if candidate.candidate_id == selected.candidate_id)
    return P08QDSelectionArtifact(
        strategy=strategy,
        pair_contract=pair_contract,
        public_plan_sha256=plan.digest,
        selected_candidate_id=selected.candidate_id,
        selected_candidate_sha256=selected_candidate.digest,
        selection=selection,
        candidate_intent_audit=intent_audit.to_dict(),
        realised_history_admission=history_admission,
        history_source_record_sha256=tuple(row.source_record_sha256 for row in history),
        warmup_only=warmup_candidate_id is not None or warmup_coverage,
        status=status,
    )


def selection_artifact_from_dict(
    payload: Mapping[str, Any],
    *,
    plan: PublicExplorationExecutionPlan,
    strategy: str,
) -> P08QDSelectionArtifact:
    """Verify an artifact before the Isaac runner is allowed to execute it."""

    unsigned = dict(payload)
    recorded = _sha(unsigned.pop("selection_artifact_sha256", None), "P08 selection artifact hash")
    if canonical_sha256(unsigned) != recorded:
        raise ValueError("P08 selection artifact hash does not match its content")
    raw_contract = payload.get("pair_contract")
    if not isinstance(raw_contract, Mapping):
        raise ValueError("P08 selection artifact lacks a pair contract")
    contract = P08QDPairContract(**dict(raw_contract))
    artifact = P08QDSelectionArtifact(
        strategy=str(payload.get("strategy")),
        pair_contract=contract,
        public_plan_sha256=str(payload.get("public_plan_sha256")),
        selected_candidate_id=str(payload.get("selected_candidate_id")),
        selected_candidate_sha256=str(payload.get("selected_candidate_sha256")),
        selection=dict(payload.get("selection", {})),
        candidate_intent_audit=dict(payload.get("candidate_intent_audit", {})),
        realised_history_admission=dict(payload.get("realised_history_admission", {})),
        history_source_record_sha256=tuple(payload.get("history_source_record_sha256", ())),
        warmup_only=payload.get("warmup_only"),
        status=str(payload.get("status")),
        schema_version=str(payload.get("schema_version")),
    )
    if artifact.strategy != strategy:
        raise ValueError("P08 selection artifact branch does not match runner strategy")
    if artifact.public_plan_sha256 != plan.digest:
        raise ValueError("P08 selection artifact does not match public plan")
    selected = next((row for row in plan.candidates if row.candidate_id == artifact.selected_candidate_id), None)
    if selected is None or selected.fixed_altitude_control or selected.digest != artifact.selected_candidate_sha256:
        raise ValueError("P08 selection artifact selected candidate is not in the legal free-height pool")
    if artifact.pair_contract.scene_id != plan.scene_id or artifact.pair_contract.public_episode_id != plan.episode_id:
        raise ValueError("P08 selection artifact pair contract does not match public plan")
    if artifact.pair_contract.public_candidate_pool_hash != plan.digest:
        raise ValueError("P08 selection artifact candidate pool hash does not match public plan")
    return artifact


__all__ = [
    "P07_EXECUTION_SCHEMA_VERSION",
    "P08_QD_PAIR_CONTRACT_SCHEMA_VERSION",
    "P08_QD_SELECTION_SCHEMA_VERSION",
    "TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_SAMPLES",
    "TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_UNIQUE_CANDIDATES",
    "TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_SCENES",
    "TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_RECEIPTS_PER_SCENE",
    "TRAIN_QD_RECEIPT_ADMISSION_MINIMUM_DENSE_SCENE_RECEIPTS",
    "P08QDPairContract",
    "P08QDSelectionArtifact",
    "ReceiptHistoryRow",
    "compile_p08_qd_selection",
    "manifests_for_plan",
    "pair_contract_for_plan",
    "receipt_history_from_p07",
    "selection_artifact_from_dict",
]
