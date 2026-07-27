"""Fail-closed validation screening before a blind test can start."""

from __future__ import annotations

import hashlib
import json
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .experiment_coordinator import validate_native_result
from .experiment_freeze import (
    canonical_freeze_sha256,
    normalized_target_generation,
    validate_experiment_freeze,
)
from .experiment_runtime import ResultQualityGate, canonical_sha256
from .runtime.baselines import BASELINES, strong_baseline_ids

BENCHMARK_GATE = "gate:validation-benchmark-usefulness"
METHOD_GATE = "gate:validation-method-usefulness"
_FACTOR_ARMS = ("Q1R1", "Q1R0", "Q0R1", "Q0R0")
_NATIVE_DESCRIPTOR_SOURCE = "native-applied-pose-v1"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _screening_jobs(queue: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
    if queue.get("schema") != "md-qd-swarm.experiment-queue":
        raise ValueError("experiment queue schema mismatch")
    jobs = queue.get("jobs")
    if not isinstance(jobs, list) or any(not isinstance(job, Mapping) for job in jobs):
        raise ValueError("experiment queue jobs must be an array of objects")
    if queue.get("queue_sha256") != canonical_sha256(jobs):
        raise ValueError("experiment queue hash mismatch")
    selected = tuple(
        dict(job)
        for job in jobs
        if "validation-screening" in job.get("analysis_blocks", ())
    )
    if not selected:
        raise ValueError("queue contains no validation-screening jobs")
    if any(job.get("split") != "validation" for job in selected):
        raise ValueError("validation-screening contains a non-validation job")
    return selected


def _job_group(job: Mapping[str, Any]) -> tuple[str, str, str]:
    condition = job.get("condition")
    if not isinstance(condition, Mapping):
        raise ValueError("validation job condition must be an object")
    return (
        str(job.get("scenario_seed")),
        str(job.get("physics_seed")),
        canonical_sha256(condition),
    )


def _job_comparator(job: Mapping[str, Any], method_id: str) -> str:
    job_method = str(job.get("method_id", ""))
    if job_method == method_id:
        arm = job.get("factor_arm")
        if arm not in _FACTOR_ARMS:
            raise ValueError("method validation job has an invalid factor arm")
        return str(arm)
    if job.get("factor_arm") is not None:
        raise ValueError("baseline validation job must not have a factor arm")
    return job_method


def _funnel(result: Mapping[str, Any]) -> Mapping[str, Any]:
    evidence = result.get("evidence")
    if not isinstance(evidence, Mapping):
        raise ValueError("native result evidence must be an object")
    funnel = evidence.get("n0_n5_retained_and_loss_ids")
    if not isinstance(funnel, Mapping):
        raise ValueError("native result lacks N0-N5 evidence")
    return funnel


def _retained_prefix(result: Mapping[str, Any]) -> tuple[frozenset[str], ...]:
    retained = _funnel(result).get("retained")
    if not isinstance(retained, Mapping):
        raise ValueError("native result retained evidence must be an object")
    return tuple(frozenset(retained[level]) for level in ("N0", "N1", "N2"))


def _counts(result: Mapping[str, Any]) -> Mapping[str, int]:
    counts = _funnel(result).get("counts")
    if not isinstance(counts, Mapping):
        raise ValueError("native result counts must be an object")
    return counts  # validated by validate_native_result


def _descriptor_source(result: Mapping[str, Any]) -> str:
    evidence = result.get("evidence")
    receipt = evidence.get("native_action_receipt") if isinstance(evidence, Mapping) else None
    if not isinstance(receipt, Mapping):
        return "missing"
    return str(receipt.get("realized_descriptor_source", "missing"))


def _mean(values: Sequence[float]) -> float:
    return float(statistics.fmean(values)) if values else 0.0


def evaluate_validation_screening(
    queue: Mapping[str, Any],
    freeze: Mapping[str, Any],
    results_dir: str | Path,
) -> dict[str, Any]:
    """Evaluate every frozen screening result, including failed episodes.

    Failed native episodes contribute zero N5 against their paired task's N2.
    Missing or malformed artifacts are different: they make the screening
    incomplete and can never unlock a blind test.
    """

    jobs = _screening_jobs(queue)
    validate_experiment_freeze(freeze)
    if queue.get("freeze_sha256") != canonical_freeze_sha256(freeze):
        raise ValueError("validation queue freeze hash mismatch")
    method_id = str(freeze.get("methods", {}).get("method_id", ""))
    if not method_id:
        raise ValueError("experiment freeze is missing methods.method_id")
    gate = ResultQualityGate.from_freeze(freeze)
    unknown_baselines = set(freeze.get("baselines", ())) - set(BASELINES)
    if unknown_baselines:
        raise ValueError("experiment freeze contains unknown baselines")
    public_baselines = tuple(
        item
        for item in freeze.get("baselines", ())
        if item in BASELINES and not BASELINES[item].evaluator_private
    )
    expected_comparators = frozenset((*_FACTOR_ARMS, *public_baselines))
    if len(expected_comparators) != 8:
        raise ValueError("validation screening requires four factor arms and four baselines")

    groups: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    structure_errors: list[str] = []
    center = dict(freeze.get("design", {}).get("center_candidate", {}))
    if not center:
        raise ValueError("experiment freeze is missing the center candidate")
    center.update(
        normalized_target_generation(
            freeze["design"],
            str(center["spatial_pattern"]),
            int(center["target_count"]),
        )
    )
    for job in jobs:
        if dict(job.get("condition", {})) != center:
            structure_errors.append(f"screening_not_frozen_center:{job['job_id']}")
        group = _job_group(job)
        comparator = _job_comparator(job, method_id)
        if comparator in groups[group]:
            structure_errors.append(f"duplicate_comparator:{job['job_id']}:{comparator}")
        groups[group][comparator] = job
    for group, comparators in groups.items():
        missing = expected_comparators - set(comparators)
        extra = set(comparators) - expected_comparators
        if missing:
            structure_errors.append(f"group_missing_comparators:{group}:{','.join(sorted(missing))}")
        if extra:
            structure_errors.append(f"group_unknown_comparators:{group}:{','.join(sorted(extra))}")
    expected_group_count = len(freeze.get("splits", {}).get("validation_scenario_seeds", ())) * int(
        freeze.get("splits", {}).get("physics_repeats_per_scenario", 0)
    )
    if len(groups) != expected_group_count:
        structure_errors.append(
            f"screening_group_count:{len(groups)}:expected:{expected_group_count}"
        )

    root = Path(results_dir)
    loaded: dict[str, dict[str, Any]] = {}
    result_hashes: dict[str, str] = {}
    missing_results: list[str] = []
    invalid_results: dict[str, str] = {}
    failed_jobs: list[str] = []
    nonformal_jobs: list[str] = []
    for job in jobs:
        job_id = str(job["job_id"])
        path = root / f"{job_id}.json"
        if not path.is_file():
            missing_results.append(job_id)
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("result root must be an object")
            status = validate_native_result(
                payload,
                freeze_sha256=str(queue["freeze_sha256"]),
                queue_sha256=str(queue["queue_sha256"]),
                job=job,
            )
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            invalid_results[job_id] = f"{type(exc).__name__}:{exc}"
            continue
        loaded[job_id] = payload
        result_hashes[job_id] = _sha256_file(path)
        if status == "failed":
            failed_jobs.append(job_id)
        elif _funnel(payload).get("formal_benchmark_admission") is not True:
            nonformal_jobs.append(job_id)

    complete = not (structure_errors or missing_results or invalid_results)
    benchmark_reasons: list[str] = []
    method_reasons: list[str] = []
    if structure_errors:
        benchmark_reasons.append("validation_screening_structure_invalid")
        method_reasons.append("validation_screening_structure_invalid")
    if missing_results or invalid_results:
        benchmark_reasons.append("validation_screening_results_incomplete")
        method_reasons.append("validation_screening_results_incomplete")
    if nonformal_jobs:
        benchmark_reasons.append("validation_screening_contains_nonformal_success")
        method_reasons.append("validation_screening_contains_nonformal_success")

    group_anchors: dict[tuple[str, str, str], tuple[frozenset[str], ...]] = {}
    prefix_mismatches: list[str] = []
    for group, comparators in groups.items():
        successful = [
            loaded[str(job["job_id"])]
            for job in comparators.values()
            if str(job["job_id"]) in loaded
            and loaded[str(job["job_id"])].get("status") == "succeeded"
        ]
        if not successful:
            benchmark_reasons.append("validation_group_has_no_successful_funnel")
            continue
        anchor = _retained_prefix(successful[0])
        group_anchors[group] = anchor
        for result in successful[1:]:
            if _retained_prefix(result) != anchor:
                prefix_mismatches.append(str(result["job_id"]))
    if prefix_mismatches:
        benchmark_reasons.append("n0_n2_changed_across_paired_methods")
        method_reasons.append("n0_n2_changed_across_paired_methods")

    n1_over_n0: list[float] = []
    n2_over_n1: list[float] = []
    for n0_ids, n1_ids, n2_ids in group_anchors.values():
        n1_over_n0.append(len(n1_ids) / len(n0_ids) if n0_ids else 0.0)
        n2_over_n1.append(len(n2_ids) / len(n1_ids) if n1_ids else 0.0)

    comparator_scores: dict[str, list[float]] = {
        comparator: [] for comparator in sorted(expected_comparators)
    }
    for group, comparators in groups.items():
        anchor = group_anchors.get(group)
        if anchor is None:
            continue
        n2 = len(anchor[2])
        for comparator, job in comparators.items():
            result = loaded.get(str(job["job_id"]))
            n5 = 0
            if result is not None and result.get("status") == "succeeded":
                n5 = int(_counts(result)["N5"])
            comparator_scores[comparator].append(n5 / n2 if n2 else 0.0)
    mean_scores = {name: _mean(values) for name, values in comparator_scores.items()}

    strong = tuple(name for name in strong_baseline_ids() if name in public_baselines)
    if not strong:
        benchmark_reasons.append("no_native_strong_baseline_registered")
        method_reasons.append("no_native_strong_baseline_registered")
        best_strong_score = 0.0
    else:
        best_strong_score = max(mean_scores[name] for name in strong)

    if group_anchors and strong:
        benchmark_reasons.extend(
            gate.benchmark_ratio_reasons(
                n1_over_n0=_mean(n1_over_n0),
                n2_over_n1=_mean(n2_over_n1),
                best_baseline_n5_over_n2=best_strong_score,
            )
        )
    elif not group_anchors:
        benchmark_reasons.append("validation_has_no_formal_task_anchor")

    qd_bad_sources: list[str] = []
    for group in groups.values():
        for arm in ("Q1R1", "Q1R0"):
            job = group.get(arm)
            if job is None:
                continue
            result = loaded.get(str(job["job_id"]))
            if result is not None and result.get("status") == "succeeded" and (
                _descriptor_source(result) != _NATIVE_DESCRIPTOR_SOURCE
            ):
                qd_bad_sources.append(str(job["job_id"]))
    if qd_bad_sources:
        method_reasons.append("qd_descriptor_not_native_applied_pose")

    required_scores = set(_FACTOR_ARMS)
    if group_anchors and required_scores.issubset(mean_scores):
        best_ablation = max(mean_scores[arm] for arm in ("Q1R0", "Q0R1", "Q0R0"))
        method_reasons.extend(
            gate.method_reasons(
                q1r1_n5_over_n2=mean_scores["Q1R1"],
                best_baseline_n5_over_n2=best_strong_score,
                best_ablation_n5_over_n2=best_ablation,
            )
        )
        method_reasons.extend(
            gate.rl_admission_reasons(
                q1r1_n5_over_n2=mean_scores["Q1R1"],
                q1r0_n5_over_n2=mean_scores["Q1R0"],
                q0r1_n5_over_n2=mean_scores["Q0R1"],
                q0r0_n5_over_n2=mean_scores["Q0R0"],
            )
        )
    else:
        method_reasons.append("validation_method_scores_unavailable")

    if benchmark_reasons:
        method_reasons.append("validation_benchmark_gate_not_admitted")

    benchmark_reasons = sorted(set(benchmark_reasons))
    method_reasons = sorted(set(method_reasons))
    return {
        "schema": "md-qd-swarm.validation-admission.v1",
        "queue_sha256": queue["queue_sha256"],
        "screening": {
            "expected_job_count": len(jobs),
            "group_count": len(groups),
            "expected_comparators_per_group": sorted(expected_comparators),
            "complete": complete,
            "missing_job_ids": sorted(missing_results),
            "invalid_results": dict(sorted(invalid_results.items())),
            "failed_job_ids": sorted(failed_jobs),
            "nonformal_job_ids": sorted(nonformal_jobs),
            "result_sha256": dict(sorted(result_hashes.items())),
        },
        "metrics": {
            "mean_n1_over_n0": _mean(n1_over_n0),
            "mean_n2_over_n1": _mean(n2_over_n1),
            "mean_n5_over_n2_by_comparator": mean_scores,
            "strong_baseline_ids": list(strong),
            "best_strong_baseline_n5_over_n2": best_strong_score,
        },
        "provenance": {
            "qd_non_native_job_ids": sorted(qd_bad_sources),
            "n0_n2_mismatch_job_ids": sorted(prefix_mismatches),
        },
        "gates": {
            BENCHMARK_GATE: {
                "admitted": complete and not benchmark_reasons,
                "reasons": benchmark_reasons,
            },
            METHOD_GATE: {
                "admitted": complete and not method_reasons,
                "reasons": method_reasons,
            },
        },
    }


def build_admissions_payload(
    report: Mapping[str, Any], base_admissions: Mapping[str, bool] | None = None
) -> dict[str, Any]:
    values = dict(base_admissions or {})
    gates = report.get("gates")
    if not isinstance(gates, Mapping):
        raise ValueError("validation report is missing gates")
    for key in (BENCHMARK_GATE, METHOD_GATE):
        row = gates.get(key)
        if not isinstance(row, Mapping) or not isinstance(row.get("admitted"), bool):
            raise ValueError(f"validation report gate is invalid: {key}")
        values[key] = bool(row["admitted"])
    return {
        "schema": "md-qd-swarm.admissions",
        "admissions": dict(sorted(values.items())),
        "validation_admission": dict(report),
    }
