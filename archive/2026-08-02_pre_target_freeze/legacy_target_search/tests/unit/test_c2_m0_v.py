from __future__ import annotations

import json
from pathlib import Path

from aerocity_method.adapters.c2_m0_v import audit_c2_m0_v


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_c2_m0_v_repository_gate_is_not_ready_but_preconditions_pass():
    root = Path(__file__).resolve().parents[2]
    report = audit_c2_m0_v(
        root,
        root / "configs" / "external" / "c2_m0_v_validity_gate.json",
    )
    assert report["status"] == "VALIDITY_NOT_READY"
    assert report["precondition_status"] == "PASS"
    assert report["precondition_errors"] == []
    assert len(report["open_blockers"]) == 5
    assert report["passed_preconditions"]["scene_reset_audit_passed"] is True
    assert report["passed_preconditions"]["overlay_schema_gate_passed"] is True
    assert report["passed_preconditions"]["overlay_runtime_admission_passed"] is True
    assert report["passed_preconditions"]["overlay_candidate_diversity_audited"] is True
    assert report["passed_preconditions"]["runtime_observation_gate_passed"] is True
    validity = report["validity_report"]
    assert validity["status"] == "VALIDITY_NOT_READY"
    assert "NO_TARGETS" not in validity["reasons"]
    assert "NO_FEASIBLE_ORACLE_WITNESS" not in validity["reasons"]
    assert validity["aggregates"]["target_audit"]["targets_total"] == 8
    assert validity["aggregates"]["oracle_audit"]["feasible_instances"] == 1
    assert "method performance" in report["claim_limit"]
    blocker_ids = {row["blocker_id"] for row in report["open_blockers"]}
    assert "RUNTIME_CANDIDATE_DIVERSITY_MISSING" in blocker_ids
    assert "RUNTIME_TARGET_OPPORTUNITY_CLOSURE_MISSING" in blocker_ids
    assert "MULTI_SCENE_TARGET_VALIDITY_MISSING" in blocker_ids
    assert "OVERLAY_RUNTIME_ADMISSION_MISSING" not in blocker_ids


def test_c2_m0_v_fails_closed_when_protocol_audit_is_missing(tmp_path: Path):
    root = Path(__file__).resolve().parents[2]
    config = json.loads((root / "configs" / "external" / "c2_m0_v_validity_gate.json").read_text())
    config["protocol_path"] = str(root / "configs" / "external" / "c2_protocol.json")
    config["protocol_audit_path"] = "missing-audit.json"
    config["history_gate_path"] = str(
        root / "reports" / "benchmark-qualification" / "c2" / "m0-h-history-gate-v1.json"
    )
    config_path = tmp_path / "config.json"
    _write(config_path, config)
    report = audit_c2_m0_v(tmp_path, config_path)
    assert report["status"] == "VALIDITY_NOT_READY"
    assert report["precondition_status"] == "NOT_READY"
    assert "PROTOCOL_AUDIT_MISSING" in report["precondition_errors"]
    assert "PROTOCOL_AUDIT_NOT_PASS" in report["precondition_errors"]


def test_c2_m0_v_requires_all_explicit_blockers(tmp_path: Path):
    root = Path(__file__).resolve().parents[2]
    config = json.loads((root / "configs" / "external" / "c2_m0_v_validity_gate.json").read_text())
    config["required_open_blockers"] = config["required_open_blockers"][:-1]
    config_path = tmp_path / "config.json"
    _write(config_path, config)
    report = audit_c2_m0_v(root, config_path)
    assert report["status"] == "VALIDITY_NOT_READY"
    assert report["precondition_status"] == "NOT_READY"
    assert any(
        error.startswith("FORMAL_FAILURE_DENOMINATOR_MISSING")
        for error in report["precondition_errors"]
    )


def test_c2_m0_v_never_reports_pass_for_current_targetless_c2():
    root = Path(__file__).resolve().parents[2]
    report = audit_c2_m0_v(
        root,
        root / "configs" / "external" / "c2_m0_v_validity_gate.json",
    )
    assert report["validity_report"]["status"] != "PASS"
    assert report["passed_preconditions"]["task_progress_scene_count"] == 3
    assert (
        report["passed_preconditions"]["public_stream_rule"]
        == "/sdf_map/occupancy_all_<agent_id>"
    )


def test_c2_m0_v_fails_closed_when_runtime_observation_gate_is_missing(tmp_path: Path):
    root = Path(__file__).resolve().parents[2]
    config = json.loads((root / "configs" / "external" / "c2_m0_v_validity_gate.json").read_text())
    config["runtime_observation_gate_path"] = "missing-runtime-observation-gate.json"
    config_path = tmp_path / "config.json"
    _write(config_path, config)

    report = audit_c2_m0_v(root, config_path)

    assert report["precondition_status"] == "NOT_READY"
    assert "RUNTIME_OBSERVATION_GATE_MISSING" in report["precondition_errors"]
    assert "RUNTIME_OBSERVATION_GATE_NOT_PASS" in report["precondition_errors"]


def test_c2_m0_v_fails_closed_when_overlay_runtime_admission_is_missing(tmp_path: Path):
    root = Path(__file__).resolve().parents[2]
    config = json.loads((root / "configs" / "external" / "c2_m0_v_validity_gate.json").read_text())
    config["overlay_runtime_admission_path"] = "missing-overlay-runtime-admission.json"
    config_path = tmp_path / "config.json"
    _write(config_path, config)

    report = audit_c2_m0_v(root, config_path)

    assert report["precondition_status"] == "NOT_READY"
    assert "OVERLAY_RUNTIME_ADMISSION_MISSING" in report["precondition_errors"]
    assert "OVERLAY_RUNTIME_ADMISSION_NOT_PASS" in report["precondition_errors"]


def test_c2_m0_v_requires_a_public_candidate_diversity_audit(tmp_path: Path):
    root = Path(__file__).resolve().parents[2]
    config = json.loads((root / "configs" / "external" / "c2_m0_v_validity_gate.json").read_text())
    config["overlay_candidate_diversity_audit_path"] = "missing-candidate-diversity.json"
    config_path = tmp_path / "config.json"
    _write(config_path, config)

    report = audit_c2_m0_v(root, config_path)

    assert report["precondition_status"] == "NOT_READY"
    assert "OVERLAY_CANDIDATE_DIVERSITY_AUDIT_MISSING" in report["precondition_errors"]
    assert "OVERLAY_CANDIDATE_DIVERSITY_AUDIT_NOT_VALID" in report["precondition_errors"]
