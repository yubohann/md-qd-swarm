from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from aerocity_method.adapters.external import (
    ExternalBaselineEntry,
    ExternalBaselineRegistry,
    audit_external_baselines,
)
from aerocity_method.adapters.runner import artifact_records, run_step


def entry(**overrides):
    payload = {
        "baseline_id": "sample",
        "display_name": "Sample",
        "kind": "algorithm",
        "role": "diagnostic",
        "upstream_url": "https://example.invalid/sample.git",
        "local_path": "external/baselines/sample",
        "commit": "a" * 40,
        "license_id": "MIT",
        "reuse_policy": "core_reuse_allowed",
        "environment": "python-3-11",
        "source_status": "locked",
        "build_status": "not_required",
        "smoke_status": "passed",
        "admission_status": "admitted",
        "required_source_artifacts": ["LICENSE"],
        "required_smoke_artifacts": ["reports/sample.json"],
        "notes": "test",
    }
    payload.update(overrides)
    return payload


def registry(payload):
    return ExternalBaselineRegistry(
        {"schema_version": "external-baseline-deployments-v1", "entries": [payload]}
    )


def test_full_commit_is_required_for_locked_source():
    with pytest.raises(ValueError, match="40-character"):
        ExternalBaselineEntry.from_dict(entry(commit="abc1234"))


def test_unresolved_license_is_run_only():
    with pytest.raises(ValueError, match="unresolved license"):
        ExternalBaselineEntry.from_dict(entry(license_id="UNRESOLVED"))


def test_passed_smoke_requires_artifact():
    with pytest.raises(ValueError, match="evidence artifact"):
        ExternalBaselineEntry.from_dict(entry(required_smoke_artifacts=[]))


def test_pending_or_smoke_only_is_not_matrix_eligible():
    row = ExternalBaselineEntry.from_dict(
        entry(admission_status="smoke_passed_not_integrated")
    )
    assert row.executable
    assert not row.matrix_eligible


def test_declared_missing_checkout_is_honest_but_not_an_integrity_failure(tmp_path):
    payload = entry(
        source_status="missing",
        build_status="blocked",
        smoke_status="blocked",
        admission_status="blocked",
    )
    report = audit_external_baselines(
        tmp_path,
        ExternalBaselineRegistry(
            {"schema_version": "external-baseline-deployments-v1", "entries": [payload]}
        ),
    )
    assert report["status"] == "PASS_WITH_BLOCKED_ENTRIES"
    deployed = report["entries"][0]
    assert deployed["deployment_status"] == "NOT_DEPLOYED"
    assert deployed["integrity_status"] == "NOT_DEPLOYED"
    assert not deployed["executable"]
    assert not deployed["matrix_eligible"]


def test_missing_source_requires_blocked_lifecycle_states():
    with pytest.raises(ValueError, match="missing source"):
        ExternalBaselineEntry.from_dict(entry(source_status="missing"))


def test_path_traversal_is_rejected():
    with pytest.raises(ValueError, match="safe repository-relative"):
        ExternalBaselineEntry.from_dict(entry(local_path="../outside"))


def _git(path: Path, *args: str) -> None:
    subprocess.run(("git", "-C", str(path), *args), check=True, capture_output=True)


def test_audit_detects_dirty_checkout_and_missing_smoke(tmp_path):
    checkout = tmp_path / "external" / "baselines" / "sample"
    checkout.mkdir(parents=True)
    _git(checkout, "init")
    _git(checkout, "config", "user.email", "test@example.invalid")
    _git(checkout, "config", "user.name", "Test")
    (checkout / "LICENSE").write_text("MIT\n", encoding="utf-8")
    _git(checkout, "add", "LICENSE")
    _git(checkout, "commit", "-m", "fixture")
    _git(checkout, "remote", "add", "origin", "https://example.invalid/sample.git")
    commit = subprocess.run(
        ("git", "-C", str(checkout), "rev-parse", "HEAD"),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    payload = entry(commit=commit)
    (checkout / "dirty.txt").write_text("dirty\n", encoding="utf-8")
    report = audit_external_baselines(tmp_path, registry(payload))
    assert report["status"] == "FAIL"
    errors = report["entries"][0]["errors"]
    assert "DIRTY_CHECKOUT" in errors
    assert any(value.startswith("SMOKE_ARTIFACT_MISSING") for value in errors)


def test_manifest_file_is_json_compatible_yaml(tmp_path):
    path = tmp_path / "manifest.yaml"
    path.write_text(
        json.dumps(
            {
                "schema_version": "external-baseline-deployments-v1",
                "entries": [entry()],
            }
        ),
        encoding="utf-8",
    )
    assert ExternalBaselineRegistry.load(path).get("sample").display_name == "Sample"


def test_runner_records_exit_code_and_hash(tmp_path):
    result = run_step(
        "hello",
        (sys.executable, "-c", "print('hello')"),
        tmp_path,
        5,
    )
    assert result["status"] == "PASS"
    assert result["exit_code"] == 0
    assert len(result["stdout_sha256"]) == 64


def test_runner_timeout_is_fail_closed(tmp_path):
    result = run_step(
        "timeout",
        (sys.executable, "-c", "import time; time.sleep(2)"),
        tmp_path,
        0.05,
    )
    assert result["status"] == "TIMEOUT"
    assert result["exit_code"] is None


def test_artifact_must_remain_inside_root(tmp_path):
    outside = tmp_path.parent / "outside.txt"
    outside.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="escaped"):
        artifact_records(tmp_path, (outside,))
