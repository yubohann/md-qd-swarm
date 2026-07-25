from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from md_qd_swarm.experiment_coordinator import (
    REQUIRED_SUCCESS_EVIDENCE,
    load_admissions,
    run_ready_jobs,
)
from md_qd_swarm.experiment_runtime import canonical_sha256, write_json_atomic


def _queue() -> dict:
    jobs = [
        {
            "job_id": "job-a",
            "split": "train",
            "depends_on_job_ids": [],
            "admission_requirements": ["n0:a", "n1:a", "n2:a"],
        }
    ]
    return {
        "schema": "md-qd-swarm.experiment-queue",
        "queue_sha256": canonical_sha256(jobs),
        "jobs": jobs,
    }


def _successful_result(queue: dict) -> dict:
    retained = {
        "N0": ["target-0", "target-1"],
        "N1": ["target-0", "target-1"],
        "N2": ["target-0", "target-1"],
        "N3": ["target-0", "target-1"],
        "N4": ["target-0", "target-1"],
        "N5": ["target-0"],
    }
    loss_sets = {
        "N0->N1": [],
        "N1->N2": [],
        "N2->N3": [],
        "N3->N4": [],
        "N4->N5": ["target-1"],
    }
    evidence = {key: {"present": True} for key in REQUIRED_SUCCESS_EVIDENCE}
    evidence["n0_n5_retained_and_loss_ids"] = {
        "counts": {level: len(ids) for level, ids in retained.items()},
        "retained": retained,
        "loss_sets": loss_sets,
        "formal_benchmark_admission": False,
    }
    return {
        "schema": "md-qd-swarm.native-job-result",
        "queue_sha256": queue["queue_sha256"],
        "job_id": "job-a",
        "status": "succeeded",
        "evidence": evidence,
    }


def test_existing_valid_success_is_adopted_without_invoking_backend(tmp_path: Path) -> None:
    queue = _queue()
    result = tmp_path / "artifacts" / "results" / "job-a.json"
    write_json_atomic(result, _successful_result(queue))
    summary = run_ready_jobs(
        queue,
        state_path=tmp_path / "state.json",
        admissions={"n0:a": True, "n1:a": True, "n2:a": True},
        artifact_dir=tmp_path / "artifacts",
        backend_command=[str(tmp_path / "backend-that-must-not-run")],
        max_jobs=1,
    )
    assert summary["succeeded"] == 1
    state = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert state["jobs"]["job-a"]["attempts"] == 0
    assert state["jobs"]["job-a"]["reason"] == "adopted_existing_valid_result"


def test_missing_admission_leaves_job_pending(tmp_path: Path) -> None:
    summary = run_ready_jobs(
        _queue(),
        state_path=tmp_path / "state.json",
        admissions={"n0:a": True},
        artifact_dir=tmp_path / "artifacts",
        backend_command=[sys.executable, "missing-backend.py"],
        max_jobs=1,
    )
    assert summary["pending"] == 1
    assert not (tmp_path / "artifacts").exists()


def test_admissions_loader_rejects_non_boolean_values(tmp_path: Path) -> None:
    path = tmp_path / "admissions.json"
    write_json_atomic(
        path,
        {"schema": "md-qd-swarm.admissions", "admissions": {"n0:a": "yes"}},
    )
    try:
        load_admissions(path)
    except ValueError as error:
        assert "booleans" in str(error)
    else:  # pragma: no cover
        raise AssertionError("non-boolean admission was accepted")


def test_empty_success_evidence_is_not_adopted(tmp_path: Path) -> None:
    queue = _queue()
    result = tmp_path / "artifacts" / "results" / "job-a.json"
    payload = _successful_result(queue)
    payload["evidence"]["native_action_receipt"] = {}
    write_json_atomic(result, payload)
    summary = run_ready_jobs(
        queue,
        state_path=tmp_path / "state.json",
        admissions={"n0:a": True, "n1:a": True, "n2:a": True},
        artifact_dir=tmp_path / "artifacts",
        backend_command=[str(tmp_path / "backend-that-must-not-run")],
        max_jobs=1,
    )
    assert summary["failed"] == 1
    state = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert state["jobs"]["job-a"]["reason"] == "invalid_existing_result"


def test_batch_protocol_invokes_backend_once_for_all_ready_jobs(
    tmp_path: Path, monkeypatch
) -> None:
    queue = _queue()
    second = dict(queue["jobs"][0], job_id="job-b")
    queue["jobs"].append(second)
    queue["queue_sha256"] = canonical_sha256(queue["jobs"])
    calls: list[list[str]] = []

    def fake_run(command, **_kwargs):
        calls.append(command)
        batch_path = Path(command[-1])
        batch = json.loads(batch_path.read_text(encoding="utf-8"))
        for row in batch["jobs"]:
            payload = _successful_result(queue)
            payload["job_id"] = row["job_id"]
            write_json_atomic(row["result_json"], payload)
        return subprocess.CompletedProcess(command, 0, b"ok", b"")

    monkeypatch.setattr(subprocess, "run", fake_run)
    summary = run_ready_jobs(
        queue,
        state_path=tmp_path / "state.json",
        admissions={"n0:a": True, "n1:a": True, "n2:a": True},
        artifact_dir=tmp_path / "artifacts",
        backend_command=["native-backend"],
        max_jobs=2,
    )
    assert summary["succeeded"] == 2
    assert len(calls) == 1
    assert "--batch-json" in calls[0]
