"""Fail-closed training ingestion for the ordinary P07 single-RL baseline.

This module intentionally trains only the archive-free, fragment-free weak
baseline.  It consumes a terminal transition emitted after an actual CF2X
rollout, rather than a planner score or a fabricated target label.  The actor
still receives only target-free public candidate features.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from aerocity_method.adapters.hm3d_single_rl import (
    SINGLE_RL_FEATURE_SCHEMA_VERSION,
    SINGLE_RL_TRAINING_TRANSITION_SCHEMA_VERSION,
    build_single_rl_checkpoint_payload,
)
from aerocity_method.contracts.io import canonical_sha256, finite_number, require_identifier
from aerocity_method.evaluation.hm3d_p07_matrix import P07ProbeRecord
from aerocity_method.learning.rb_sf_sac import RBSFSAC, RBSFSACConfig
from aerocity_method.learning.replay import CandidateTransition

SINGLE_RL_TRAINING_PROVENANCE_SCHEMA_VERSION = "hm3d-p07-single-rl-training-v1"
_CONTEXT_DIM = 4
_CANDIDATE_DIM = 5


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return value


def _sha(value: Any, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{name} must be a SHA-256 digest")
    int(value, 16)
    return value


def _finite_vector(value: Any, name: str, *, width: int) -> tuple[float, ...]:
    if not isinstance(value, list) or len(value) != width:
        raise ValueError(f"{name} must contain exactly {width} numeric features")
    return tuple(finite_number(item, f"{name}[{index}]") for index, item in enumerate(value))


def _candidate_matrix(value: Any) -> tuple[tuple[float, ...], ...]:
    if not isinstance(value, list) or not value:
        raise ValueError("candidate_features must be a non-empty list")
    return tuple(
        _finite_vector(row, f"candidate_features[{index}]", width=_CANDIDATE_DIM)
        for index, row in enumerate(value)
    )


@dataclass(frozen=True, slots=True)
class SingleRLTrainingSample:
    """One real, terminal training sample with no evaluator geometry."""

    raw_record_sha256: str
    scene_id: str
    public_episode_id: str
    transition: CandidateTransition

    def __post_init__(self) -> None:
        _sha(self.raw_record_sha256, "raw_record_sha256")
        require_identifier(self.scene_id, "scene_id")
        require_identifier(self.public_episode_id, "public_episode_id")
        if not isinstance(self.transition, CandidateTransition):
            raise TypeError("transition must be a CandidateTransition")


def training_scene_ids_from_split_manifest(payload: Mapping[str, Any]) -> tuple[str, ...]:
    """Return the immutable P05 train-scene set and reject malformed manifests."""

    root = _mapping(payload, "split manifest")
    if "payload" in root:
        root = _mapping(root["payload"], "split manifest payload")
    assignments = root.get("scene_assignments")
    if not isinstance(assignments, list) or not assignments:
        raise ValueError("P05 split manifest lacks scene_assignments")
    expected_hash = _sha(root.get("split_manifest_sha256"), "split_manifest_sha256")
    normalized: list[dict[str, str]] = []
    train_ids: list[str] = []
    for index, item in enumerate(assignments):
        row = _mapping(item, f"scene_assignments[{index}]")
        scene_id = require_identifier(row.get("scene_id"), "scene_id")
        split = row.get("split")
        asset_sha256 = _sha(row.get("asset_sha256"), "asset_sha256")
        if split not in {"train", "validation", "test"}:
            raise ValueError("scene assignment has an unknown partition")
        normalized.append(
            {"scene_id": scene_id, "split": split, "asset_sha256": asset_sha256}
        )
        if split == "train":
            train_ids.append(scene_id)
    if canonical_sha256(sorted(normalized, key=lambda row: row["scene_id"])) != expected_hash:
        raise ValueError("P05 split_manifest_sha256 does not match scene_assignments")
    if not train_ids:
        raise ValueError("P05 split manifest contains no train scenes")
    return tuple(sorted(train_ids))


def sample_from_p07_training_record(
    payload: Mapping[str, Any], *, allowed_train_scene_ids: Sequence[str]
) -> SingleRLTrainingSample:
    """Validate one worker record and reconstruct its terminal SAC transition."""

    probe = P07ProbeRecord.from_raw(str(payload.get("strategy")), payload)
    if probe.partition != "train":
        raise ValueError("single-RL training accepts only train-partition worker records")
    if probe.method_id == "evaluator_oracle":
        raise ValueError("evaluator_oracle data must never train the public single-RL baseline")
    if probe.scene_id not in set(allowed_train_scene_ids):
        raise ValueError("worker scene is absent from the frozen P05 train split")
    raw = _mapping(payload, "worker record")
    emitted = _mapping(raw.get("single_rl_training_transition"), "single_rl_training_transition")
    if emitted.get("schema_version") != SINGLE_RL_TRAINING_TRANSITION_SCHEMA_VERSION:
        raise ValueError("single-RL training transition schema mismatch")
    supplied_transition_hash = _sha(emitted.get("transition_sha256"), "transition_sha256")
    unsigned_transition = dict(emitted)
    unsigned_transition.pop("transition_sha256", None)
    if canonical_sha256(unsigned_transition) != supplied_transition_hash:
        raise ValueError("single-RL training transition content hash mismatch")
    if emitted.get("scene_id") != probe.scene_id:
        raise ValueError("training transition scene differs from worker scene")
    transition_context_hash = _sha(
        emitted.get("public_context_hash"), "transition public_context_hash"
    )
    if transition_context_hash != probe.public_context_hash:
        raise ValueError("training transition public context differs from worker context")
    if (
        _sha(emitted.get("public_candidate_pool_hash"), "transition public_candidate_pool_hash")
        != probe.public_candidate_pool_hash
    ):
        raise ValueError("training transition candidate pool differs from worker pool")
    selection = _mapping(raw.get("selection"), "selection")
    if emitted.get("selected_candidate_id") != selection.get("selected_candidate_id"):
        raise ValueError("training transition selected candidate differs from worker selection")
    if emitted.get("selected_manifest_hash") != selection.get("selected_manifest_hash"):
        raise ValueError("training transition selected manifest differs from worker selection")
    context = _finite_vector(
        emitted.get("context_features"), "context_features", width=_CONTEXT_DIM
    )
    candidates = _candidate_matrix(emitted.get("candidate_features"))
    legal_raw = emitted.get("legal_mask")
    if not isinstance(legal_raw, list) or len(legal_raw) != len(candidates):
        raise ValueError("legal_mask must match candidate_features")
    legal = tuple(legal_raw)
    if any(not isinstance(item, bool) for item in legal) or not any(legal):
        raise ValueError("legal_mask must contain at least one boolean legal candidate")
    action = emitted.get("selected_action_index")
    if not isinstance(action, int) or isinstance(action, bool) or not 0 <= action < len(candidates):
        raise ValueError("selected_action_index is outside the public candidate pool")
    if not legal[action]:
        raise ValueError("training transition selects an illegal candidate")
    private = _mapping(raw.get("evaluator_private_task_probe"), "evaluator_private_task_probe")
    score = _mapping(private.get("score"), "evaluator_private_task_probe.score")
    reward = finite_number(emitted.get("reward_confirmed_recall_auc_time"), "transition reward")
    expected_reward = finite_number(score.get("confirmed_recall_auc_time"), "actual score")
    if not 0.0 <= reward <= 1.0 or reward != expected_reward:
        raise ValueError("training reward must exactly equal the selected actual receipt score")
    execution = _mapping(raw.get("execution"), "execution")
    cost = finite_number(emitted.get("cost_energy_j"), "transition cost")
    expected_cost = finite_number(execution.get("total_energy_used_j"), "actual energy")
    if cost < 0.0 or cost != expected_cost:
        raise ValueError("training cost must exactly equal the selected actual energy")
    receipt_hash = _sha(emitted.get("receipt_hash"), "transition receipt_hash")
    expected_receipt_hash = canonical_sha256(
        {
            "manifest_hash": selection.get("selected_manifest_hash"),
            "receipt_hashes": execution.get("receipt_hashes"),
        }
    )
    if receipt_hash != expected_receipt_hash:
        raise ValueError("training receipt identity differs from the actual selected execution")
    duration = finite_number(emitted.get("duration_s"), "duration_s")
    if duration != probe.action_budget_s:
        raise ValueError("training transition duration differs from the frozen action budget")
    if emitted.get("done") is not True:
        raise ValueError("P07 one-decision single-RL transitions must be terminal")
    return SingleRLTrainingSample(
        raw_record_sha256=probe.raw_record_sha256,
        scene_id=probe.scene_id,
        public_episode_id=probe.public_episode_id,
        transition=CandidateTransition(
            context=context,
            candidates=candidates,
            legal_mask=legal,
            action=action,
            reward=reward,
            cost=cost,
            preference=(),
            behavior_features=(),
            next_context=context,
            next_candidates=candidates,
            next_legal_mask=legal,
            next_preference=(),
            done=True,
            duration=duration,
            receipt_hash=receipt_hash,
        ),
    )


def train_single_rl_baseline(
    samples: Sequence[SingleRLTrainingSample],
    *,
    split_manifest_sha256: str,
    updates: int,
    hidden_dim: int,
    seed: int,
    minimum_rollouts: int,
    minimum_scenes: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Perform real RB-SF-SAC updates and return checkpoint plus public provenance."""

    if not isinstance(updates, int) or isinstance(updates, bool) or updates < 1:
        raise ValueError("updates must be a positive integer")
    if not isinstance(minimum_rollouts, int) or minimum_rollouts < 1:
        raise ValueError("minimum_rollouts must be positive")
    if not isinstance(minimum_scenes, int) or minimum_scenes < 1:
        raise ValueError("minimum_scenes must be positive")
    ordered = tuple(sorted(samples, key=lambda sample: sample.raw_record_sha256))
    if len(ordered) < minimum_rollouts:
        raise ValueError("not enough real P07 rollout records for single-RL training")
    if len({sample.raw_record_sha256 for sample in ordered}) != len(ordered):
        raise ValueError("duplicate raw P07 rollout record supplied to single-RL training")
    action_keys = {
        (sample.scene_id, sample.public_episode_id, sample.transition.action) for sample in ordered
    }
    if len(action_keys) != len(ordered):
        raise ValueError("duplicate scene/episode/action rollout supplied to single-RL training")
    scenes = tuple(sorted({sample.scene_id for sample in ordered}))
    if len(scenes) < minimum_scenes:
        raise ValueError("single-RL training requires the requested number of train scenes")
    model = RBSFSAC(
        RBSFSACConfig(
            context_dim=_CONTEXT_DIM,
            candidate_dim=_CANDIDATE_DIM,
            preference_dim=0,
            sf_dim=0,
            hidden_dim=hidden_dim,
        ),
        seed=seed,
    )
    transitions = tuple(sample.transition for sample in ordered)
    diagnostics: dict[str, float] = {}
    for _ in range(updates):
        diagnostics = model.update(transitions)
    provenance = {
        "schema_version": SINGLE_RL_TRAINING_PROVENANCE_SCHEMA_VERSION,
        "claim_limit": (
            "Train-only ordinary candidate-level RB-SF-SAC baseline. No realised-QD archive, "
            "receipt fragment reuse, evaluator geometry, target coordinates, or oracle actions "
            "are used as policy inputs."
        ),
        "training_partition": "train",
        "split_manifest_sha256": _sha(split_manifest_sha256, "split_manifest_sha256"),
        "feature_schema_version": SINGLE_RL_FEATURE_SCHEMA_VERSION,
        "training_scene_ids": list(scenes),
        "rollout_count": len(ordered),
        "rollout_record_sha256": [sample.raw_record_sha256 for sample in ordered],
        "updates": updates,
        "seed": seed,
        "model": {"hidden_dim": hidden_dim, "sf_dim": 0, "archive": False, "rfg": False},
        "aggregate_training_diagnostics": diagnostics,
    }
    checkpoint = build_single_rl_checkpoint_payload(
        model,
        training_scene_ids=scenes,
        training_updates=updates,
        training_provenance=provenance,
    )
    return checkpoint, provenance


__all__ = [
    "SINGLE_RL_TRAINING_PROVENANCE_SCHEMA_VERSION",
    "SingleRLTrainingSample",
    "sample_from_p07_training_record",
    "train_single_rl_baseline",
    "training_scene_ids_from_split_manifest",
]
