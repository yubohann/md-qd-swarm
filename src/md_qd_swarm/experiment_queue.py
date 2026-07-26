"""Build a deterministic, deduplicated queue from the five-day freeze."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from typing import Any

from .experiment_freeze import (
    TARGET_GENERATION_FIELDS,
    normalized_target_generation,
    validate_experiment_freeze,
    validate_private_test_seeds,
)


@dataclass(frozen=True, slots=True)
class ExperimentJob:
    job_id: str
    analysis_blocks: tuple[str, ...]
    split: str
    scenario_seed: int
    physics_seed: int
    condition: tuple[tuple[str, Any], ...]
    method_id: str
    factor_arm: str | None
    episode_index: int
    load_checkpoint: bool
    checkpoint_source: str
    online_update_after_receipt: bool
    depends_on_job_ids: tuple[str, ...] = ()
    admission_requirements: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        row = asdict(self)
        row["condition"] = dict(self.condition)
        return row


def _condition_key(condition: Mapping[str, Any]) -> tuple[tuple[str, Any], ...]:
    return tuple(sorted(condition.items()))


def _job_id(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()[:20]


def _admission_requirements(
    split: str, scenario_seed: int, condition: Mapping[str, Any], catalogue_hash: str
) -> tuple[str, ...]:
    scenario_fields = (
        "target_count",
        "spatial_pattern",
        "vertical_profile",
        "occlusion",
        *TARGET_GENERATION_FIELDS,
    )
    episode_fields = (
        "fleet_size",
        "recognition_range_m",
        "camera_pitch_deg",
        "camera_horizontal_fov_deg",
        "camera_vertical_fov_deg",
        "time_budget_s",
        "communication",
        "confirmation_frames",
    )
    scenario = {field: condition[field] for field in scenario_fields}
    episode = {field: condition[field] for field in (*scenario_fields, *episode_fields)}

    def key(kind: str, payload: Mapping[str, Any]) -> str:
        identity = {
            "kind": kind,
            "split": split,
            "scenario_seed": scenario_seed,
            **payload,
        }
        return f"{kind}:{_job_id(identity)}"

    requirements = [
        key("n0", {"catalogue_hash": catalogue_hash, **scenario}),
        key("n1", episode),
        key("n2", episode),
    ]
    if condition.get("visibility_profile") != "clear":
        requirements.append("gate:native-visual-limited-calibration")
    # Blind-test work is not executable merely because its own geometry is
    # admitted.  The validation set must first establish that the benchmark is
    # useful and that Q1R1 beats every preregistered comparator.
    if split == "test":
        requirements.extend(
            ("gate:validation-benchmark-usefulness", "gate:validation-method-usefulness")
        )
    return tuple(requirements)


def _normalize_condition(
    freeze: Mapping[str, Any], condition: Mapping[str, Any]
) -> dict[str, Any]:
    resolved = dict(condition)
    resolved.update(
        normalized_target_generation(
            freeze["design"], str(resolved["spatial_pattern"]), int(resolved["target_count"])
        )
    )
    return resolved


def _center(freeze: Mapping[str, Any]) -> dict[str, Any]:
    return _normalize_condition(freeze, freeze["design"]["center_candidate"])


def _single_factor_conditions(
    freeze: Mapping[str, Any], center: Mapping[str, Any]
) -> tuple[dict[str, Any], ...]:
    alternatives = {
        "fleet_size": (1, 2, 8),
        "target_count": (8, 16, 24, 48, 64),
        "spatial_pattern": ("dispersed", "clustered"),
        "vertical_profile": ("low-heavy", "high-access"),
        "occlusion": ("low", "high"),
        "communication": ("full", "limited"),
        "visibility_profile": ("clear", "smoke"),
        "recognition_range_m": (6, 14),
        "camera_pitch_deg": (0, 30),
        "time_budget_s": (120, 600),
        "confirmation_frames": (1, 5),
    }
    conditions = [dict(center)]
    for field, values in alternatives.items():
        for value in values:
            conditions.append(_normalize_condition(freeze, {**center, field: value}))
    return tuple(conditions)


def _interaction_conditions(
    freeze: Mapping[str, Any], center: Mapping[str, Any]
) -> tuple[dict[str, Any], ...]:
    conditions: list[dict[str, Any]] = []
    for fleet, targets in (
        (1, 32),
        (2, 32),
        (4, 32),
        (8, 32),
        (1, 8),
        (2, 16),
        (4, 32),
        (8, 64),
    ):
        conditions.append(
            _normalize_condition(
                freeze, {**center, "fleet_size": fleet, "target_count": targets}
            )
        )
    for occlusion in ("low", "medium", "high"):
        for recognition_range_m, camera_pitch_deg in ((6, 30), (10, 15), (14, 0)):
            conditions.append(
                _normalize_condition(
                    freeze,
                    {
                        **center,
                        "occlusion": occlusion,
                        "recognition_range_m": recognition_range_m,
                        "camera_pitch_deg": camera_pitch_deg,
                    },
                )
            )
    for fleet in (1, 2, 4, 8):
        for communication in ("full", "delayed", "limited"):
            conditions.append(
                _normalize_condition(
                    freeze,
                    {**center, "fleet_size": fleet, "communication": communication},
                )
            )
    unique = {_condition_key(condition): condition for condition in conditions}
    return tuple(unique[key] for key in sorted(unique, key=repr))


def _add_job(
    jobs: dict[tuple[Any, ...], ExperimentJob],
    *,
    block: str,
    split: str,
    scenario_seed: int,
    repeat: int,
    condition: Mapping[str, Any],
    catalogue_hash: str,
    method_id: str,
    factor_arm: str | None,
    episode_index: int = 1,
    checkpoint_source: str = "frozen",
    online_update_after_receipt: bool = False,
) -> None:
    if checkpoint_source not in ("none", "fresh", "frozen", "pair-previous"):
        raise ValueError("unsupported checkpoint source")
    load_checkpoint = checkpoint_source in ("frozen", "pair-previous")
    physics_seed = scenario_seed * 100 + repeat
    condition_key = _condition_key(condition)
    identity = (
        split,
        scenario_seed,
        physics_seed,
        condition_key,
        method_id,
        factor_arm,
        episode_index,
        checkpoint_source,
    )
    existing = jobs.get(identity)
    if existing is not None:
        blocks = tuple(sorted(set(existing.analysis_blocks) | {block}))
        jobs[identity] = replace(
            existing,
            analysis_blocks=blocks,
            online_update_after_receipt=(
                existing.online_update_after_receipt or online_update_after_receipt
            ),
        )
        return
    id_payload = {
        "split": split,
        "scenario_seed": scenario_seed,
        "physics_seed": physics_seed,
        "condition": dict(condition_key),
        "method_id": method_id,
        "factor_arm": factor_arm,
        "episode_index": episode_index,
        "checkpoint_source": checkpoint_source,
    }
    job_id = f"{split}-{_job_id(id_payload)}"
    jobs[identity] = ExperimentJob(
        job_id,
        (block,),
        split,
        scenario_seed,
        physics_seed,
        condition_key,
        method_id,
        factor_arm,
        episode_index,
        load_checkpoint,
        checkpoint_source,
        online_update_after_receipt,
        (),
        _admission_requirements(split, scenario_seed, condition, catalogue_hash),
    )


def _pair_dependencies(jobs: tuple[ExperimentJob, ...]) -> tuple[ExperimentJob, ...]:
    episode_one: dict[tuple[Any, ...], str] = {}
    for job in jobs:
        if job.episode_index != 1:
            continue
        pair_key = (
            job.split,
            job.scenario_seed,
            job.physics_seed,
            job.condition,
            job.method_id,
            job.factor_arm,
        )
        episode_one[pair_key] = job.job_id

    resolved: list[ExperimentJob] = []
    for job in jobs:
        if job.episode_index == 1:
            resolved.append(job)
            continue
        pair_key = (
            job.split,
            job.scenario_seed,
            job.physics_seed,
            job.condition,
            job.method_id,
            job.factor_arm,
        )
        predecessor = episode_one.get(pair_key)
        if predecessor is None:
            raise ValueError(f"episode-2 job has no episode-1 predecessor: {job.job_id}")
        resolved.append(replace(job, depends_on_job_ids=(predecessor,)))
    return tuple(resolved)


def build_experiment_queue(
    freeze: Mapping[str, Any],
    *,
    private_test_seeds: Mapping[str, Any] | None = None,
) -> tuple[ExperimentJob, ...]:
    """Return physical episode jobs; exact duplicates serve multiple analyses."""
    validate_experiment_freeze(freeze)
    catalogue_hash = str(freeze["authority"]["catalogue_hash"])
    split = freeze["splits"]
    center = _center(freeze)
    jobs: dict[tuple[Any, ...], ExperimentJob] = {}
    method_id = str(freeze["methods"]["method_id"])

    for scenario_seed in split["train_scenario_seeds"]:
        for repeat in (1, 2):
            for arm in ("Q1R1", "Q1R0", "Q0R1"):
                for episode_index in (1, 2):
                    _add_job(
                        jobs,
                        catalogue_hash=catalogue_hash,
                        block="training",
                        split="train",
                        scenario_seed=scenario_seed,
                        repeat=repeat,
                        condition=center,
                        method_id=method_id,
                        factor_arm=arm,
                        episode_index=episode_index,
                        checkpoint_source=("fresh" if episode_index == 1 else "pair-previous"),
                        online_update_after_receipt=True,
                    )

    for scenario_seed in split["validation_scenario_seeds"]:
        for repeat in (1, 2):
            for condition in _single_factor_conditions(freeze, center):
                _add_job(
                    jobs,
                    catalogue_hash=catalogue_hash,
                    block="single-factor",
                    split="validation",
                    scenario_seed=scenario_seed,
                    repeat=repeat,
                    condition=condition,
                    method_id=method_id,
                    factor_arm="Q1R1",
                    checkpoint_source="frozen",
                )
            for condition in _interaction_conditions(freeze, center):
                _add_job(
                    jobs,
                    catalogue_hash=catalogue_hash,
                    block="critical-interactions",
                    split="validation",
                    scenario_seed=scenario_seed,
                    repeat=repeat,
                    condition=condition,
                    method_id=method_id,
                    factor_arm="Q1R1",
                    checkpoint_source="frozen",
                )
            for baseline in freeze["baselines"]:
                if baseline == "evaluator-private-bounded-oracle-reference":
                    continue
                _add_job(
                    jobs,
                    catalogue_hash=catalogue_hash,
                    block="validation-screening",
                    split="validation",
                    scenario_seed=scenario_seed,
                    repeat=repeat,
                    condition=center,
                    method_id=str(baseline),
                    factor_arm=None,
                    checkpoint_source="none",
                )
            for arm in ("Q1R1", "Q1R0", "Q0R1", "Q0R0"):
                _add_job(
                    jobs,
                    catalogue_hash=catalogue_hash,
                    block="validation-screening",
                    split="validation",
                    scenario_seed=scenario_seed,
                    repeat=repeat,
                    condition=center,
                    method_id=method_id,
                    factor_arm=arm,
                    checkpoint_source="none" if arm == "Q0R0" else "frozen",
                )

    if private_test_seeds is not None:
        test_seeds = validate_private_test_seeds(freeze, private_test_seeds)
        fleet_scaling = tuple(
            _normalize_condition(freeze, {**center, "fleet_size": fleet})
            for fleet in (1, 2, 4, 8)
        )
        workload_scaling = tuple(
            _normalize_condition(
                freeze, {**center, "fleet_size": fleet, "target_count": count}
            )
            for fleet, count in ((1, 8), (2, 16), (4, 32), (8, 64))
        )
        baselines = tuple(
            item
            for item in freeze["baselines"]
            if item != "evaluator-private-bounded-oracle-reference"
        )
        for scenario_seed in test_seeds:
            for repeat in (1, 2):
                for condition in fleet_scaling:
                    _add_job(
                        jobs,
                        catalogue_hash=catalogue_hash,
                        block="fleet-scaling",
                        split="test",
                        scenario_seed=scenario_seed,
                        repeat=repeat,
                        condition=condition,
                        method_id=method_id,
                        factor_arm="Q1R1",
                        checkpoint_source="frozen",
                    )
                for condition in workload_scaling:
                    _add_job(
                        jobs,
                        catalogue_hash=catalogue_hash,
                        block="fixed-workload-scaling",
                        split="test",
                        scenario_seed=scenario_seed,
                        repeat=repeat,
                        condition=condition,
                        method_id=method_id,
                        factor_arm="Q1R1",
                        checkpoint_source="frozen",
                    )
                for baseline in baselines:
                    _add_job(
                        jobs,
                        catalogue_hash=catalogue_hash,
                        block="baselines",
                        split="test",
                        scenario_seed=scenario_seed,
                        repeat=repeat,
                        condition=center,
                        method_id=str(baseline),
                        factor_arm=None,
                        checkpoint_source="none",
                    )
                for arm in ("Q1R1", "Q1R0", "Q0R1", "Q0R0"):
                    for episode_index in (1, 2):
                        _add_job(
                            jobs,
                            catalogue_hash=catalogue_hash,
                            block="four-arm-causal",
                            split="test",
                            scenario_seed=scenario_seed,
                            repeat=repeat,
                            condition=center,
                            method_id=method_id,
                            factor_arm=arm,
                            episode_index=episode_index,
                            checkpoint_source=(
                                "none"
                                if arm == "Q0R0"
                                else "frozen"
                                if episode_index == 1
                                else "pair-previous"
                            ),
                            online_update_after_receipt=(
                                arm != "Q0R0" and episode_index == 1
                            ),
                        )
                        _add_job(
                            jobs,
                            catalogue_hash=catalogue_hash,
                            block="online-two-episode",
                            split="test",
                            scenario_seed=scenario_seed,
                            repeat=repeat,
                            condition=center,
                            method_id=method_id,
                            factor_arm=arm,
                            episode_index=episode_index,
                            checkpoint_source=(
                                "none"
                                if arm == "Q0R0"
                                else "frozen"
                                if episode_index == 1
                                else "pair-previous"
                            ),
                            online_update_after_receipt=(
                                arm != "Q0R0" and episode_index == 1
                            ),
                        )
    with_dependencies = _pair_dependencies(tuple(jobs.values()))
    split_order = {"train": 0, "validation": 1, "test": 2}
    return tuple(
        sorted(
            with_dependencies,
            key=lambda job: (
                split_order[job.split],
                job.scenario_seed,
                job.physics_seed,
                repr(job.condition),
                job.method_id,
                job.factor_arm or "",
                job.episode_index,
                job.job_id,
            ),
        )
    )
