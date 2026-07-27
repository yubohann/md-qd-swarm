from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from md_qd_swarm.experiment_coordinator import build_native_job_request
from md_qd_swarm.experiment_runtime import canonical_sha256, write_json_atomic
from md_qd_swarm.method.process_boundary import (
    build_public_update_request,
    run_public_method_process,
    run_public_update_process,
)
from md_qd_swarm.native_artifacts import (
    ARTIFACT_ASSIGNMENT_SCHEMA,
    METHOD_UPDATE_EVIDENCE_SCHEMA,
    NativeArtifactAssignmentResolver,
    validate_native_artifact_files,
)
from tests.native_artifact_support import (
    attach_execution_artifacts,
    materialize_execution_artifacts,
)
from tests.test_method_process_boundary import _outcome, _request

FREEZE = "f" * 64
QUEUE = "e" * 64


def _logical_job(*, pair_previous: bool = False) -> dict:
    return {
        "job_id": "episode-2" if pair_previous else "job-a",
        "split": "train",
        "scenario_seed": 17,
        "physics_seed": 1701,
        "condition": {"visibility_profile": "smoke", "fleet_size": 2},
        "method_id": "rb-sf-sac",
        "factor_arm": "Q1R1",
        "episode_index": 2 if pair_previous else 1,
        "load_checkpoint": pair_previous,
        "checkpoint_source": "pair-previous" if pair_previous else "fresh",
        "online_update_after_receipt": True,
        "depends_on_job_ids": ["episode-1"] if pair_previous else [],
    }


def _assignment(tmp_path: Path, job: dict, *, include_checkpoint: bool) -> dict:
    full = attach_execution_artifacts(job)
    source_request = tmp_path / "source-layout" / "requests" / f"{job['job_id']}.json"
    materialize_execution_artifacts(source_request, full)
    source_root = tmp_path / "source-layout" / "inputs" / job["job_id"]
    rows = []
    for reference in full["execution_artifacts"]:
        if reference["artifact_kind"] == "checkpoint" and not include_checkpoint:
            continue
        rows.append(
            {
                **reference,
                "source_path": str(source_root / reference["public_filename"]),
            }
        )
    base = {
        "schema": ARTIFACT_ASSIGNMENT_SCHEMA,
        "freeze_sha256": FREEZE,
        "queue_sha256": QUEUE,
        "jobs": {job["job_id"]: rows},
    }
    return {**base, "assignment_sha256": canonical_sha256(base)}


def _native_success_result(
    predecessor_job: dict,
    *,
    method_update: dict,
    proposal_sha256: str,
    action_token_sha256: str,
    receipt_sha256: str,
    outcome_sha256: str,
) -> dict:
    request = build_native_job_request(
        freeze_sha256=FREEZE,
        queue_sha256=QUEUE,
        job=predecessor_job,
    )
    previous = request["semantic_identity"]["semantic_chain_sha256"]
    payloads = {}
    hashes = {}
    runtime_values = {
        "action_proposal_sha256": {"proposal_sha256": proposal_sha256},
        "action_token_sha256": {"action_token_sha256": action_token_sha256},
        "receipt_sha256": {
            "action_receipt_sha256": receipt_sha256,
            "public_outcome_sha256": outcome_sha256,
        },
    }
    for field in (
        "candidate_bundle_sha256",
        "action_proposal_sha256",
        "action_token_sha256",
        "applied_route_sha256",
        "perception_frame_bundle_sha256",
        "communication_trace_sha256",
        "metrics_sha256",
        "receipt_sha256",
    ):
        payload = {
            "kind": field,
            "parent_sha256": previous,
            **runtime_values.get(field, {}),
        }
        digest = canonical_sha256(payload)
        payloads[field] = payload
        hashes[field] = digest
        previous = digest
    retained = {level: ["target-0"] for level in ("N0", "N1", "N2", "N3", "N4", "N5")}
    return {
        "schema": "md-qd-swarm.native-job-result",
        "freeze_sha256": FREEZE,
        "queue_sha256": QUEUE,
        "job_id": "episode-1",
        "job_identity_sha256": request["job_identity_sha256"],
        "request_sha256": request["request_sha256"],
        "semantic_identity": request["semantic_identity"],
        "status": "succeeded",
        "evidence": {
            "scenario_episode_method_hashes": request["semantic_identity"],
            "n0_n5_retained_and_loss_ids": {
                "counts": {level: 1 for level in retained},
                "retained": retained,
                "loss_sets": {
                    "N0->N1": [],
                    "N1->N2": [],
                    "N2->N3": [],
                    "N3->N4": [],
                    "N4->N5": [],
                },
                "formal_benchmark_admission": False,
            },
            "native_action_receipt": {
                "runtime_payloads": payloads,
                "runtime_hashes": hashes,
            },
            "camera_rgb_depth_semantic_timestamps": {
                "frame_bundle_sha256": hashes["perception_frame_bundle_sha256"]
            },
            "communication_trace": {
                "trace_sha256": hashes["communication_trace_sha256"]
            },
            "path_energy_collision_guard_return_timeout_metrics": {
                "metrics_sha256": hashes["metrics_sha256"]
            },
            "failure_record": {"occurred": False},
            "method_update": method_update,
        },
    }


def _materialize_predecessor_chain(artifact_root: Path) -> tuple[Path, Path]:
    predecessor_job = attach_execution_artifacts(
        {**_logical_job(), "job_id": "episode-1"}
    )
    predecessor_request_path = artifact_root / "requests" / "episode-1.json"
    write_json_atomic(
        predecessor_request_path,
        build_native_job_request(
            freeze_sha256=FREEZE,
            queue_sha256=QUEUE,
            job=predecessor_job,
        ),
    )
    materialize_execution_artifacts(predecessor_request_path, predecessor_job)

    selection_request = _request()
    selection_workspace = artifact_root / "method-ipc" / "episode-1-select"
    selection = run_public_method_process(
        selection_request,
        workspace=selection_workspace,
    )
    outcome = _outcome(selection.proposal)
    update_request = build_public_update_request(
        selection_request=selection_request,
        proposal=selection.proposal,
        outcome=outcome,
        child_checkpoint_filename="child-checkpoint.pt",
    )
    update_workspace = artifact_root / "method-ipc" / "episode-1-update"
    checkpoint = artifact_root / "checkpoints" / "episode-1-child.pt"
    update = run_public_update_process(
        update_request,
        workspace=update_workspace,
        child_checkpoint_destination=checkpoint,
    )
    selection_result_path = selection_workspace / "method-result.json"
    update_request_path = update_workspace / "method-update-request.json"
    update_result_path = update_workspace / "method-update-result.json"

    def relative(path: Path) -> str:
        return path.relative_to(artifact_root).as_posix()

    method_update = {
        "schema": METHOD_UPDATE_EVIDENCE_SCHEMA,
        "selection_result_relative_path": relative(selection_result_path),
        "selection_result_file_sha256": hashlib.sha256(
            selection_result_path.read_bytes()
        ).hexdigest(),
        "selection_result_sha256": selection.result_sha256,
        "update_request_relative_path": relative(update_request_path),
        "update_request_file_sha256": hashlib.sha256(
            update_request_path.read_bytes()
        ).hexdigest(),
        "update_request_sha256": update.request_sha256,
        "update_result_relative_path": relative(update_result_path),
        "update_result_file_sha256": hashlib.sha256(
            update_result_path.read_bytes()
        ).hexdigest(),
        "update_result_sha256": update.result_sha256,
        "child_checkpoint": asdict(update.child_checkpoint),
        "data_manifest_sha256": update.child_checkpoint.data_manifest_sha256,
        "checkpoint_relative_path": relative(checkpoint),
    }
    result = _native_success_result(
        predecessor_job,
        method_update=method_update,
        proposal_sha256=selection.proposal.digest(),
        action_token_sha256=outcome.action_token_sha256,
        receipt_sha256=outcome.receipt_sha256,
        outcome_sha256=update_request["data_manifest"]["outcome_sha256"],
    )
    result_path = artifact_root / "results" / "episode-1.json"
    write_json_atomic(result_path, result)
    return checkpoint, result_path


def test_static_assignment_materializes_request_without_source_path_leak(
    tmp_path: Path,
) -> None:
    logical = _logical_job()
    assignment = _assignment(tmp_path, logical, include_checkpoint=False)
    resolver = NativeArtifactAssignmentResolver(
        assignment,
        freeze_sha256=FREEZE,
        queue_sha256=QUEUE,
    )
    execution = resolver(logical, tmp_path / "artifacts")
    request = build_native_job_request(
        freeze_sha256=FREEZE,
        queue_sha256=QUEUE,
        job=execution,
    )
    serialized = json.dumps(request, sort_keys=True)
    assert "source-layout" not in serialized
    assert len(execution["execution_artifacts"]) == 11
    assert execution["artifact_assignment_sha256"] == assignment["assignment_sha256"]

    first_source = Path(next(iter(assignment["jobs"].values()))[0]["source_path"])
    first_source.write_bytes(first_source.read_bytes() + b"replacement")
    with pytest.raises(ValueError, match="source digest mismatch"):
        resolver(logical, tmp_path / "other-artifacts")


def test_robot_asset_dependency_is_staged_and_fail_closed(tmp_path: Path) -> None:
    logical = _logical_job()
    assignment = _assignment(tmp_path, logical, include_checkpoint=False)
    resolver = NativeArtifactAssignmentResolver(
        assignment,
        freeze_sha256=FREEZE,
        queue_sha256=QUEUE,
    )
    execution = resolver(logical, tmp_path / "artifacts")
    robot = next(
        row for row in execution["execution_artifacts"] if row["artifact_kind"] == "robot_asset"
    )
    dependency = "configuration/cf2x_robot_schema.usd"
    staged = tmp_path / "artifacts" / "inputs" / logical["job_id"] / dependency
    assert staged.is_file()
    assert hashlib.sha256(staged.read_bytes()).hexdigest() == robot["dependency_sha256"][dependency]

    staged.unlink()
    request = build_native_job_request(
        freeze_sha256=FREEZE,
        queue_sha256=QUEUE,
        job=execution,
    )
    request_path = tmp_path / "artifacts" / "requests" / f"{logical['job_id']}.json"
    write_json_atomic(request_path, request)
    with pytest.raises(FileNotFoundError, match="robot_asset dependency"):
        validate_native_artifact_files(request, request_path=request_path)


def test_pair_previous_resolves_child_without_mutating_logical_queue(tmp_path: Path) -> None:
    logical = _logical_job(pair_previous=True)
    assignment = _assignment(tmp_path, logical, include_checkpoint=False)
    resolver = NativeArtifactAssignmentResolver(
        assignment,
        freeze_sha256=FREEZE,
        queue_sha256=QUEUE,
    )
    artifact_root = tmp_path / "artifacts"
    checkpoint, result_path = _materialize_predecessor_chain(artifact_root)
    checkpoint_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

    execution = resolver(logical, artifact_root)
    assert "execution_artifacts" not in logical
    checkpoint_reference = next(
        row for row in execution["execution_artifacts"] if row["artifact_kind"] == "checkpoint"
    )
    assert checkpoint_reference["sha256"] == checkpoint_sha256
    assert len(checkpoint_reference["data_manifest_sha256"]) == 64
    assert execution["checkpoint_lineage"]["predecessor_result_sha256"] == (
        hashlib.sha256(result_path.read_bytes()).hexdigest()
    )
    identity = build_native_job_request(
        freeze_sha256=FREEZE,
        queue_sha256=QUEUE,
        job=execution,
    )["semantic_identity"]
    assert "checkpoint_lineage_sha256" in identity

    checkpoint.write_bytes(b"replaced-child\n")
    with pytest.raises(ValueError, match="checkpoint file digest mismatch"):
        resolver(logical, artifact_root)


def test_pair_previous_rejects_legacy_minimal_result(tmp_path: Path) -> None:
    logical = _logical_job(pair_previous=True)
    resolver = NativeArtifactAssignmentResolver(
        _assignment(tmp_path, logical, include_checkpoint=False),
        freeze_sha256=FREEZE,
        queue_sha256=QUEUE,
    )
    artifact_root = tmp_path / "artifacts"
    result_path = artifact_root / "results" / "episode-1.json"
    write_json_atomic(
        result_path,
        {
            "schema": "md-qd-swarm.native-job-result",
            "freeze_sha256": FREEZE,
            "queue_sha256": QUEUE,
            "job_id": "episode-1",
            "status": "succeeded",
            "evidence": {"method_update": {}},
        },
    )
    with pytest.raises(FileNotFoundError, match="request or result"):
        resolver(logical, artifact_root)


def test_pair_previous_rejects_replaced_update_request(tmp_path: Path) -> None:
    logical = _logical_job(pair_previous=True)
    resolver = NativeArtifactAssignmentResolver(
        _assignment(tmp_path, logical, include_checkpoint=False),
        freeze_sha256=FREEZE,
        queue_sha256=QUEUE,
    )
    artifact_root = tmp_path / "artifacts"
    _checkpoint, result_path = _materialize_predecessor_chain(artifact_root)
    predecessor = json.loads(result_path.read_text(encoding="utf-8"))
    update_path = artifact_root / predecessor["evidence"]["method_update"][
        "update_request_relative_path"
    ]
    update_path.write_bytes(update_path.read_bytes() + b"replacement")
    with pytest.raises(ValueError, match="update request file digest mismatch"):
        resolver(logical, artifact_root)


def test_pair_previous_rejects_replaced_predecessor_request(tmp_path: Path) -> None:
    logical = _logical_job(pair_previous=True)
    resolver = NativeArtifactAssignmentResolver(
        _assignment(tmp_path, logical, include_checkpoint=False),
        freeze_sha256=FREEZE,
        queue_sha256=QUEUE,
    )
    artifact_root = tmp_path / "artifacts"
    _materialize_predecessor_chain(artifact_root)
    request_path = artifact_root / "requests" / "episode-1.json"
    request = json.loads(request_path.read_text(encoding="utf-8"))
    request["job"]["physics_seed"] += 1
    write_json_atomic(request_path, request)

    with pytest.raises(ValueError, match="content or digest"):
        resolver(logical, artifact_root)


def test_pair_previous_rejects_replaced_predecessor_result(tmp_path: Path) -> None:
    logical = _logical_job(pair_previous=True)
    resolver = NativeArtifactAssignmentResolver(
        _assignment(tmp_path, logical, include_checkpoint=False),
        freeze_sha256=FREEZE,
        queue_sha256=QUEUE,
    )
    artifact_root = tmp_path / "artifacts"
    _checkpoint, result_path = _materialize_predecessor_chain(artifact_root)
    result = json.loads(result_path.read_text(encoding="utf-8"))
    result["request_sha256"] = "0" * 64
    write_json_atomic(result_path, result)

    with pytest.raises(ValueError, match="request identity"):
        resolver(logical, artifact_root)


def test_pair_previous_rejects_update_result_for_another_request(tmp_path: Path) -> None:
    logical = _logical_job(pair_previous=True)
    resolver = NativeArtifactAssignmentResolver(
        _assignment(tmp_path, logical, include_checkpoint=False),
        freeze_sha256=FREEZE,
        queue_sha256=QUEUE,
    )
    artifact_root = tmp_path / "artifacts"
    _checkpoint, result_path = _materialize_predecessor_chain(artifact_root)
    result = json.loads(result_path.read_text(encoding="utf-8"))
    update_evidence = result["evidence"]["method_update"]
    update_result_path = artifact_root / update_evidence["update_result_relative_path"]
    update_result = json.loads(update_result_path.read_text(encoding="utf-8"))
    update_result["request_sha256"] = "0" * 64
    update_result.pop("result_sha256")
    update_result["result_sha256"] = canonical_sha256(update_result)
    write_json_atomic(update_result_path, update_result)
    update_evidence["update_result_sha256"] = update_result["result_sha256"]
    update_evidence["update_result_file_sha256"] = hashlib.sha256(
        update_result_path.read_bytes()
    ).hexdigest()
    write_json_atomic(result_path, result)

    with pytest.raises(ValueError, match="belongs to another request"):
        resolver(logical, artifact_root)


def test_pair_previous_rejects_child_with_wrong_parent(tmp_path: Path) -> None:
    logical = _logical_job(pair_previous=True)
    resolver = NativeArtifactAssignmentResolver(
        _assignment(tmp_path, logical, include_checkpoint=False),
        freeze_sha256=FREEZE,
        queue_sha256=QUEUE,
    )
    artifact_root = tmp_path / "artifacts"
    _checkpoint, result_path = _materialize_predecessor_chain(artifact_root)
    result = json.loads(result_path.read_text(encoding="utf-8"))
    update_evidence = result["evidence"]["method_update"]
    update_result_path = artifact_root / update_evidence["update_result_relative_path"]
    update_result = json.loads(update_result_path.read_text(encoding="utf-8"))
    wrong_parent = "1" * 64
    update_result["child_checkpoint"]["parent_checkpoint_sha256"] = wrong_parent
    update_result.pop("result_sha256")
    update_result["result_sha256"] = canonical_sha256(update_result)
    write_json_atomic(update_result_path, update_result)
    update_evidence["child_checkpoint"]["parent_checkpoint_sha256"] = wrong_parent
    update_evidence["update_result_sha256"] = update_result["result_sha256"]
    update_evidence["update_result_file_sha256"] = hashlib.sha256(
        update_result_path.read_bytes()
    ).hexdigest()
    write_json_atomic(result_path, result)

    with pytest.raises(ValueError, match="parent lineage mismatch"):
        resolver(logical, artifact_root)


@pytest.mark.parametrize(
    "replacement",
    ("../episode-1-child.pt", "C:/outside/episode-1-child.pt"),
)
def test_pair_previous_rejects_checkpoint_path_escape(
    tmp_path: Path, replacement: str
) -> None:
    logical = _logical_job(pair_previous=True)
    resolver = NativeArtifactAssignmentResolver(
        _assignment(tmp_path, logical, include_checkpoint=False),
        freeze_sha256=FREEZE,
        queue_sha256=QUEUE,
    )
    artifact_root = tmp_path / "artifacts"
    _checkpoint, result_path = _materialize_predecessor_chain(artifact_root)
    result = json.loads(result_path.read_text(encoding="utf-8"))
    result["evidence"]["method_update"]["checkpoint_relative_path"] = replacement
    write_json_atomic(result_path, result)

    with pytest.raises(ValueError, match="artifact-relative path|escapes"):
        resolver(logical, artifact_root)
