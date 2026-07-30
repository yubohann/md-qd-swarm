"""Subprocess runner used by isolated external-baseline smoke tests."""

from __future__ import annotations

import hashlib
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path

from aerocity_method.runtime.resource_guard import (
    RESOURCE_FAILURE_CLASS,
    ResourceLimits,
    ResourceRequest,
    ResourceSnapshot,
    classify_process_start_failure,
    evaluate_resource_admission,
    sample_local_resources,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_step(
    name: str,
    command: Sequence[str],
    cwd: Path,
    timeout_seconds: float,
    *,
    resource_request: ResourceRequest | None = None,
    resource_limits: ResourceLimits | None = None,
    resource_snapshot: ResourceSnapshot | None = None,
) -> dict[str, object]:
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    if not command:
        raise ValueError("external command cannot be empty")
    started = time.perf_counter()
    request = resource_request or ResourceRequest(memory_bytes=256 * 1024**2)
    try:
        snapshot = resource_snapshot or sample_local_resources()
        admission = evaluate_resource_admission(snapshot, request, resource_limits)
    except OSError as exc:
        elapsed = time.perf_counter() - started
        receipt = classify_process_start_failure(exc)
        receipt["failure_class"] = RESOURCE_FAILURE_CLASS
        receipt["probe_failed"] = True
        return {
            "name": name,
            "status": RESOURCE_FAILURE_CLASS,
            "command": [str(item) for item in command],
            "cwd": str(cwd),
            "timeout_seconds": timeout_seconds,
            "elapsed_seconds": elapsed,
            "exit_code": None,
            "stdout": "",
            "stderr": str(exc),
            "stdout_sha256": hashlib.sha256(b"").hexdigest(),
            "stderr_sha256": hashlib.sha256(str(exc).encode()).hexdigest(),
            "failure_receipt": receipt,
        }
    if not admission.admitted:
        elapsed = time.perf_counter() - started
        return {
            "name": name,
            "status": RESOURCE_FAILURE_CLASS,
            "command": [str(item) for item in command],
            "cwd": str(cwd),
            "timeout_seconds": timeout_seconds,
            "elapsed_seconds": elapsed,
            "exit_code": None,
            "stdout": "",
            "stderr": ";".join(admission.reasons),
            "stdout_sha256": hashlib.sha256(b"").hexdigest(),
            "stderr_sha256": hashlib.sha256(";".join(admission.reasons).encode()).hexdigest(),
            "failure_receipt": {
                "failure_class": RESOURCE_FAILURE_CLASS,
                "retry_allowed": False,
                "admission": admission.to_dict(),
            },
        }
    try:
        completed = subprocess.run(
            tuple(str(item) for item in command),
            cwd=cwd,
            check=False,
            capture_output=True,
            timeout=timeout_seconds,
        )
        elapsed = time.perf_counter() - started
        stdout = completed.stdout.decode("utf-8", errors="replace")
        stderr = completed.stderr.decode("utf-8", errors="replace")
        return {
            "name": name,
            "status": "PASS" if completed.returncode == 0 else "FAIL",
            "command": [str(item) for item in command],
            "cwd": str(cwd),
            "timeout_seconds": timeout_seconds,
            "elapsed_seconds": elapsed,
            "exit_code": completed.returncode,
            "stdout": stdout[-20000:],
            "stderr": stderr[-20000:],
            "stdout_sha256": hashlib.sha256(completed.stdout).hexdigest(),
            "stderr_sha256": hashlib.sha256(completed.stderr).hexdigest(),
        }
    except subprocess.TimeoutExpired as exc:
        elapsed = time.perf_counter() - started
        stdout_bytes = exc.stdout or b""
        stderr_bytes = exc.stderr or b""
        if isinstance(stdout_bytes, str):
            stdout_bytes = stdout_bytes.encode("utf-8", errors="replace")
        if isinstance(stderr_bytes, str):
            stderr_bytes = stderr_bytes.encode("utf-8", errors="replace")
        return {
            "name": name,
            "status": "TIMEOUT",
            "command": [str(item) for item in command],
            "cwd": str(cwd),
            "timeout_seconds": timeout_seconds,
            "elapsed_seconds": elapsed,
            "exit_code": None,
            "stdout": stdout_bytes.decode("utf-8", errors="replace")[-20000:],
            "stderr": stderr_bytes.decode("utf-8", errors="replace")[-20000:],
            "stdout_sha256": hashlib.sha256(stdout_bytes).hexdigest(),
            "stderr_sha256": hashlib.sha256(stderr_bytes).hexdigest(),
        }
    except OSError as exc:
        elapsed = time.perf_counter() - started
        receipt = classify_process_start_failure(exc)
        return {
            "name": name,
            "status": receipt["failure_class"],
            "command": [str(item) for item in command],
            "cwd": str(cwd),
            "timeout_seconds": timeout_seconds,
            "elapsed_seconds": elapsed,
            "exit_code": None,
            "stdout": "",
            "stderr": str(exc),
            "stdout_sha256": hashlib.sha256(b"").hexdigest(),
            "stderr_sha256": hashlib.sha256(str(exc).encode()).hexdigest(),
            "failure_receipt": receipt,
        }


def artifact_records(root: Path, paths: Sequence[Path]) -> list[dict[str, object]]:
    root = root.resolve()
    rows = []
    for raw in sorted({path.resolve() for path in paths}):
        if root != raw and root not in raw.parents:
            raise ValueError("external smoke artifact escaped project root")
        rows.append(
            {
                "path": raw.relative_to(root).as_posix(),
                "exists": raw.is_file(),
                "bytes": raw.stat().st_size if raw.is_file() else None,
                "sha256": sha256_file(raw) if raw.is_file() else None,
            }
        )
    return rows
