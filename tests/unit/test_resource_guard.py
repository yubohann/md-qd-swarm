from __future__ import annotations

from aerocity_method.adapters.runner import run_step
from aerocity_method.runtime.resource_guard import (
    RESOURCE_FAILURE_CLASS,
    ResourceLimits,
    ResourceRequest,
    ResourceSnapshot,
    classify_process_start_failure,
    evaluate_resource_admission,
)


def test_admission_rejects_before_memory_or_heavy_job_overrun():
    decision = evaluate_resource_admission(
        ResourceSnapshot(available_memory_bytes=3_000, process_count=10, active_heavy_jobs=1),
        ResourceRequest(memory_bytes=2_000, heavy_jobs=1),
        ResourceLimits(memory_reserve_bytes=2_000, maximum_processes=20, maximum_heavy_jobs=1),
    )
    assert not decision.admitted
    assert decision.reasons == (
        "MEMORY_RESERVE_WOULD_BE_VIOLATED",
        "HEAVY_JOB_LIMIT_WOULD_BE_VIOLATED",
    )


def test_windows_1344_is_non_retryable_resource_admission_failure():
    error = OSError("No more memory is available for security information updates")
    error.winerror = 1344
    receipt = classify_process_start_failure(error)
    assert receipt["failure_class"] == RESOURCE_FAILURE_CLASS
    assert not receipt["retry_allowed"]


def test_external_runner_fails_closed_without_starting_process(tmp_path):
    result = run_step(
        "must-not-start",
        ("missing-command",),
        tmp_path,
        1.0,
        resource_request=ResourceRequest(memory_bytes=10_000),
        resource_limits=ResourceLimits(
            memory_reserve_bytes=5_000, maximum_processes=100, maximum_heavy_jobs=1
        ),
        resource_snapshot=ResourceSnapshot(available_memory_bytes=12_000, process_count=1),
    )
    assert result["status"] == RESOURCE_FAILURE_CLASS
    assert result["failure_receipt"]["retry_allowed"] is False
