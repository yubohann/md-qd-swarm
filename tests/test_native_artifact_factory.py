from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from md_qd_swarm.experiment_coordinator import build_native_job_request
from md_qd_swarm.native_artifact_factory import (
    _safe_start_poses,
    build_diagnostic_native_slice,
)
from md_qd_swarm.native_artifacts import (
    BASELINE_POLICY_ABI_SCHEMA,
    NativeArtifactAssignmentResolver,
    validate_native_artifact_files,
)
from md_qd_swarm.native_evidence import NativeBox, NativeGeometryScan
from md_qd_swarm.runtime.local_belief import ONLINE_CANDIDATE_GENERATOR_ID

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / "examples" / "citylite_native_adapter_v1.json"
ROBOT_ASSET = ROOT.parents[1] / "assets" / "new" / "cf2x.usd"
SCAN = ROOT / "debug" / "native_runs" / "geometry" / "geometry_scan_collision_0b1d4b8.json"
MANIFEST = (
    ROOT
    / "debug"
    / "native_runs"
    / "n0"
    / "collision_0b1d4b8"
    / "mixed32_seed2001.json"
)
N1 = (
    ROOT
    / "debug"
    / "native_runs"
    / "n1"
    / "n1_mixed32_native_7e33339_8_4_2_v4_8_16_b256_report.json"
)
QUEUE = ROOT / "debug" / "native_runs" / "five_day_queue.json"


def _json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(payload, dict)
    return payload


def _template_job() -> tuple[dict, str]:
    queue = _json(QUEUE)
    job = next(
        row
        for row in queue["jobs"]
        if row.get("factor_arm") == "Q1R1"
        and row.get("condition", {}).get("target_count") == 32
    )
    return copy.deepcopy(job), str(queue["freeze_sha256"])


def _build(destination: Path, **overrides: object) -> dict:
    job, freeze = _template_job()
    arguments = {
        "template_job": job,
        "freeze_sha256": freeze,
        "scene_adapter_path": ADAPTER,
        "robot_asset_path": ROBOT_ASSET,
        "geometry_scan_path": SCAN,
        "target_manifest_path": MANIFEST,
        "destination": destination,
        "map_prior_mode": "coarse-prior",
        "n1_evidence_path": N1,
    }
    arguments.update(overrides)
    return build_diagnostic_native_slice(**arguments)  # type: ignore[arg-type]


def test_diagnostic_slice_is_nonformal_bound_and_does_not_mutate_template(
    tmp_path: Path,
) -> None:
    template, freeze = _template_job()
    original = copy.deepcopy(template)
    destination = tmp_path / "slice"
    result = build_diagnostic_native_slice(
        template_job=template,
        freeze_sha256=freeze,
        scene_adapter_path=ADAPTER,
        robot_asset_path=ROBOT_ASSET,
        geometry_scan_path=SCAN,
        target_manifest_path=MANIFEST,
        destination=destination,
        map_prior_mode="coarse-prior",
        n1_evidence_path=N1,
    )
    assert template == original
    assert result["formal"] is False
    assert result["target_count"] == result["n1_count"] == 32
    queue = _json(destination / "queue.json")
    job = queue["jobs"][0]
    assert job["admission_requirements"] == []
    assert job["analysis_blocks"] == ["diagnostic-native-static-reset"]
    assert job["diagnostic_only"] is True
    assert job["online_update_after_receipt"] is False
    assert job["condition"]["minimum_local_occupancy"] == 0.02
    assert result["manifest_condition_differences"]["minimum_local_occupancy"] == {
        "template": 0.08,
        "native_manifest": 0.02,
    }
    assert _json(destination / "admissions.json") == {
        "schema": "md-qd-swarm.admissions",
        "admissions": {},
    }
    candidate_config = _json(
        destination / "sources" / job["job_id"] / "candidate_config.json"
    )
    assert candidate_config["online_candidate_config"]["waypoints_per_agent"] == 2
    assert (
        candidate_config["online_candidate_config"]["endpoint_mode"]
        == "rolling-frontier"
    )
    assert candidate_config["generator_id"] == ONLINE_CANDIDATE_GENERATOR_ID

    robot_reference = next(
        row
        for row in _json(destination / "assignment.json")["jobs"][job["job_id"]]
        if row["artifact_kind"] == "robot_asset"
    )
    dependency = "configuration/cf2x_robot_schema.usd"
    dependency_path = destination / "sources" / job["job_id"] / dependency
    assert dependency_path.is_file()
    assert robot_reference["dependency_sha256"] == {
        dependency: hashlib.sha256(dependency_path.read_bytes()).hexdigest()
    }

    assignment = _json(destination / "assignment.json")
    resolver = NativeArtifactAssignmentResolver(
        assignment,
        freeze_sha256=freeze,
        queue_sha256=result["queue_sha256"],
    )
    execution = resolver(job, tmp_path / "runtime")
    request_path = tmp_path / "runtime" / "requests" / f"{job['job_id']}.json"
    request = build_native_job_request(
        freeze_sha256=freeze,
        queue_sha256=result["queue_sha256"],
        job=execution,
    )
    resolved = validate_native_artifact_files(request, request_path=request_path)
    assert (resolved["robot_asset"].parent / dependency).is_file()
    n1 = _json(resolved["n1_admission"])
    n2 = _json(resolved["n2_admission"])
    assert n1["formal"] is n1["admitted"] is False
    assert n2["formal"] is n2["admitted"] is False


def test_diagnostic_slice_can_explicitly_request_receipt_grounded_update(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "online-update-slice"
    _build(destination, online_update_after_receipt=True)

    job = _json(destination / "queue.json")["jobs"][0]
    assert job["diagnostic_only"] is True
    assert job["online_update_after_receipt"] is True
    assert job["admission_requirements"] == []


def test_diagnostic_slice_never_overwrites_existing_destination(tmp_path: Path) -> None:
    destination = tmp_path / "slice"
    destination.mkdir()
    sentinel = destination / "keep.txt"
    sentinel.write_text("untouched", encoding="utf-8")
    with pytest.raises(ValueError, match="already exists"):
        _build(destination)
    assert sentinel.read_text(encoding="utf-8") == "untouched"


def test_coarse_prior_public_artifacts_do_not_leak_private_targets(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "slice"
    _build(destination)
    manifest = _json(MANIFEST)
    private_markers = {
        str(target["target_id"]) for target in manifest["targets"]
    } | {
        json.dumps(target["position_w_m"], separators=(",", ":"))
        for target in manifest["targets"]
    }
    assignment = _json(destination / "assignment.json")
    public_rows = [
        row
        for rows in assignment["jobs"].values()
        for row in rows
        if row["visibility"] == "method-public"
    ]
    public_bytes = b"\n".join(Path(row["source_path"]).read_bytes() for row in public_rows)
    target_id_markers = {str(target["target_id"]).encode() for target in manifest["targets"]}
    assert all(marker not in public_bytes for marker in target_id_markers)
    public_json_text = "\n".join(
        Path(row["source_path"]).read_text(encoding="utf-8")
        for row in public_rows
        if Path(row["source_path"]).suffix == ".json"
    )
    assert all(marker not in public_json_text for marker in private_markers)
    catalogue = next(row for row in public_rows if row["artifact_kind"] == "public_catalogue")
    catalogue_payload = _json(Path(catalogue["source_path"]))
    assert catalogue_payload["map_prior_mode"] == "coarse-prior"
    assert catalogue_payload["target_information_included"] is False


def test_diagnostic_evidence_from_another_scan_is_rejected(tmp_path: Path) -> None:
    evidence = _json(N1)
    evidence["source_scan_sha256"] = "0" * 64
    attack = tmp_path / "wrong-scan.json"
    attack.write_text(json.dumps(evidence), encoding="utf-8")
    with pytest.raises(ValueError, match="another native scan"):
        _build(tmp_path / "slice", n1_evidence_path=attack)


def test_diagnostic_evidence_with_different_n0_is_rejected(tmp_path: Path) -> None:
    evidence = _json(N1)
    evidence["n0_ids"] = evidence["n0_ids"][:-1]
    attack = tmp_path / "wrong-targets.json"
    attack.write_text(json.dumps(evidence), encoding="utf-8")
    with pytest.raises(ValueError, match="N0 IDs"):
        _build(tmp_path / "slice", n1_evidence_path=attack)


def test_insufficient_aabb_screened_starts_fail_closed() -> None:
    bounds = NativeBox((0.0, 0.0, 0.0), (2.0, 2.0, 2.0), "/bounds", "flight")
    blocker = NativeBox((-1.0, -1.0, -1.0), (3.0, 3.0, 3.0), "/wall", "wall")
    scan = NativeGeometryScan(
        "blocked",
        "a" * 64,
        "test",
        bounds,
        (blocker,),
        (),
        "b" * 64,
    )
    with pytest.raises(ValueError, match="insufficient collision-clear"):
        _safe_start_poses(scan, 1)


def test_baseline_and_rb_sf_sac_policy_abis_are_separate(tmp_path: Path) -> None:
    baseline, freeze = _template_job()
    baseline["method_id"] = "probabilistic-frontier-dpgmm"
    baseline["factor_arm"] = None
    destination = tmp_path / "baseline"
    build_diagnostic_native_slice(
        template_job=baseline,
        freeze_sha256=freeze,
        scene_adapter_path=ADAPTER,
        robot_asset_path=ROBOT_ASSET,
        geometry_scan_path=SCAN,
        target_manifest_path=MANIFEST,
        destination=destination,
    )
    assignment = _json(destination / "assignment.json")
    policy_row = next(
        row
        for rows in assignment["jobs"].values()
        for row in rows
        if row["artifact_kind"] == "policy_abi"
    )
    assert _json(Path(policy_row["source_path"]))["schema"] == BASELINE_POLICY_ABI_SCHEMA

    rb_destination = tmp_path / "rb"
    _build(rb_destination)
    rb_assignment = _json(rb_destination / "assignment.json")
    rb_policy_row = next(
        row
        for rows in rb_assignment["jobs"].values()
        for row in rows
        if row["artifact_kind"] == "policy_abi"
    )
    assert _json(Path(rb_policy_row["source_path"]))["schema"] != BASELINE_POLICY_ABI_SCHEMA
