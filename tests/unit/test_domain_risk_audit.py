from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import pytest

from aerocity_method.contracts.io import write_json_atomic
from aerocity_method.evaluation.domain_risks import (
    ARTIFACT_SCHEMA_VERSION,
    PRIMARY_METRIC,
    RISK_IDS,
    RiskEvidenceArtifact,
    RuntimeRiskEvidence,
    audit_contract,
    audit_runtime_risks,
    failure_attribution_status,
    load_risk_protocol,
)

_HASH = "a" * 64


def protocol():
    root = Path(__file__).resolve().parents[2]
    return load_risk_protocol(root / "configs" / "hm3d" / "indoor_outdoor_risk_protocol.json")


def payload_for(kind: str) -> dict[str, object]:
    payload: dict[str, object] = {"passed": True}
    if kind in {"hm3d_3d_suitability", "outdoor_3d_suitability"}:
        payload.update(
            dimension=3,
            fixed_altitude_control_run=True,
            measured_scene_count=2,
            vertical_span_m=3.0,
        )
    elif kind == "hm3d_flight_space":
        payload.update(
            dimension=3,
            representation="voxel_esdf_3d",
            collision_replay_passed=True,
        )
    elif kind == "aerial_integrity":
        payload.update(aerial_view_count=12, mesh_collision_consistent=True)
    elif kind == "public_belief_receipt_loop":
        payload.update(
            public_observations_total=20,
            belief_updates_total=8,
            execution_receipt_binding=True,
            private_truth_used=False,
        )
    elif kind == "scene_split_isolation":
        payload.update(scene_count=20, overlap_scene_count=0)
    elif kind == "qd_mechanism_comparison":
        payload.update(
            paired_independent_units=10,
            qd_auc=0.7,
            no_qd_auc=0.5,
            selection_gain=0.2,
            selection_regret=0.1,
            equal_budget=True,
            denominator_complete=True,
        )
    elif kind == "rfg_transfer_comparison":
        payload.update(
            paired_independent_units=10,
            negative_transfer_rate=0.05,
            preregistered_limit=0.1,
            receipt_only_supervision=True,
        )
    elif kind == "variable_fleet_permutation":
        payload.update(
            fleet_sizes=[2, 4, 6],
            agent_permutation_equivariant=True,
            communication_graph_variation_passed=True,
        )
    elif kind == "reward_metric_alignment":
        payload.update(
            primary_metric=PRIMARY_METRIC,
            metric_monotonic=True,
            episode_metric_recomputed=True,
        )
    elif kind == "asset_license":
        payload.update(
            dataset_version="hm3d-v0.2",
            license_id="HM3D-terms",
            source_url="official-download-portal",
            raw_assets_redistributed=False,
        )
    elif kind == "sensor_throughput_pilot":
        payload.update(
            status="PASS",
            required_rows=15,
            source_observation_binding=True,
        )
    elif kind == "training_mode_declaration":
        payload.update(training_mode="within_domain")
    return payload


def write_artifact(
    root: Path,
    risk_id: str,
    kind: str,
    origin: str,
    *,
    payload: dict[str, object] | None = None,
) -> RiskEvidenceArtifact:
    path = root / f"{risk_id}.json"
    write_json_atomic(
        path,
        {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "risk_id": risk_id,
            "kind": kind,
            "evidence_origin": origin,
            "measured": True,
            "denominator_complete": True,
            "payload": payload_for(kind) if payload is None else payload,
        },
    )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return RiskEvidenceArtifact(risk_id, kind, path.name, digest, origin)


def complete_evidence(tmp_path: Path) -> RuntimeRiskEvidence:
    frozen = protocol()
    artifacts = tuple(
        write_artifact(tmp_path, row.risk_id, row.kind, row.allowed_origins[0])
        for row in frozen.runtime_requirements
    )
    return RuntimeRiskEvidence(
        protocol_hash=frozen.protocol_hash,
        dataset_id="HM3D-plus-public-outdoor",
        dataset_version="frozen-v1",
        run_partition="development",
        training_mode="within_domain",
        primary_metric=PRIMARY_METRIC,
        fleet_sizes=(2, 4, 6),
        indoor_stage="frozen",
        outdoor_stage="validation",
        outdoor_benchmark_id="public-outdoor-3d",
        indoor_method_core_hash=_HASH,
        outdoor_method_core_hash=_HASH,
        aerocity_bench_accesses=(),
        artifacts=artifacts,
    )


def test_contract_covers_every_registered_risk_without_claiming_runtime():
    report = audit_contract(protocol())
    assert report["status"] == "CONTRACT_PASS"
    assert set(report["controls"]) == set(RISK_IDS)
    assert "no HM3D/outdoor runtime result" in report["claim_limit"]


def test_missing_runtime_evidence_fails_closed_and_does_not_blame_method():
    report = audit_runtime_risks(protocol(), None, evidence_root=Path.cwd())
    assert report["status"] == "RUNTIME_NOT_READY"
    assert not report["formal_training_authorized"]
    assert set(report["missing_risks"]) == set(RISK_IDS) - {"D09"}
    assert failure_attribution_status(report) == "ATTRIBUTION_UNRESOLVED"


def test_complete_hashed_non_synthetic_evidence_is_ready(tmp_path):
    report = audit_runtime_risks(protocol(), complete_evidence(tmp_path), evidence_root=tmp_path)
    assert report["status"] == "READY"
    assert report["formal_training_authorized"]
    assert not report["missing_risks"]
    assert not report["invalid_risks"]


def test_2d_flight_space_evidence_cannot_be_used_to_close_h02(tmp_path):
    evidence = complete_evidence(tmp_path)
    requirement = next(row for row in protocol().runtime_requirements if row.risk_id == "H02")
    invalid = payload_for(requirement.kind)
    invalid["dimension"] = 2
    replacement = write_artifact(
        tmp_path,
        "H02",
        requirement.kind,
        requirement.allowed_origins[0],
        payload=invalid,
    )
    evidence = replace(
        evidence,
        artifacts=tuple(replacement if row.risk_id == "H02" else row for row in evidence.artifacts),
    )
    report = audit_runtime_risks(protocol(), evidence, evidence_root=tmp_path)
    assert report["status"] == "RUNTIME_NOT_READY"
    assert report["invalid_risks"] == ["H02"]
    assert failure_attribution_status(report) == "SCENE_INVALID"


def test_hash_mismatch_is_not_treated_as_runtime_evidence(tmp_path):
    evidence = complete_evidence(tmp_path)
    first = evidence.artifacts[0]
    forged = replace(first, sha256="b" * 64)
    evidence = replace(evidence, artifacts=(forged, *evidence.artifacts[1:]))
    report = audit_runtime_risks(protocol(), evidence, evidence_root=tmp_path)
    assert first.risk_id in report["invalid_risks"]
    assert report["status"] == "RUNTIME_NOT_READY"


def test_synthetic_evidence_and_aerocity_bench_use_are_rejected():
    with pytest.raises(ValueError, match="synthetic/mock"):
        RiskEvidenceArtifact("H01", "hm3d_3d_suitability", "x.json", _HASH, "synthetic")
    with pytest.raises(ValueError, match="AeroCityBench"):
        RuntimeRiskEvidence(
            protocol_hash=_HASH,
            dataset_id="HM3D",
            dataset_version="v0.2",
            run_partition="development",
            training_mode="within_domain",
            primary_metric=PRIMARY_METRIC,
            fleet_sizes=(2, 4, 6),
            indoor_stage="runtime_not_ready",
            outdoor_stage="not_selected",
            outdoor_benchmark_id=None,
            indoor_method_core_hash=_HASH,
            outdoor_method_core_hash=None,
            aerocity_bench_accesses=("read-scene",),
            artifacts=(),
        )


def test_outdoor_validation_cannot_drift_from_the_indoor_method_core(tmp_path):
    evidence = replace(complete_evidence(tmp_path), outdoor_method_core_hash="b" * 64)
    report = audit_runtime_risks(protocol(), evidence, evidence_root=tmp_path)
    assert "INDOOR_OUTDOOR_METHOD_CORE_MISMATCH" in report["global_reasons"]
    assert report["status"] == "RUNTIME_NOT_READY"
