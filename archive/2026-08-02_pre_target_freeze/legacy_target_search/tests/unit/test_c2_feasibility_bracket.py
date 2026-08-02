from __future__ import annotations

import json
from pathlib import Path

from aerocity_method.adapters.c2_feasibility_bracket import audit_c2_feasibility_bracket


def _config(root: Path) -> dict:
    return json.loads(
        (root / "configs" / "external" / "c2_feasibility_bracket.json").read_text(
            encoding="utf-8"
        )
    )


def _run(policy: dict, slot: dict, *, recall: float) -> dict:
    manifest = "a" * 64
    return {
        "schema_version": "c2-feasibility-run-v1",
        "benchmark_id": "C2-Explorer-MARSIM",
        "policy_id": policy["policy_id"],
        "run_id": slot["run_id"],
        "run_kind": slot["run_kind"],
        "target_visibility": slot["target_visibility"],
        "public_context": policy["public_context"],
        "runtime_observation": {"status": "PASS", "accepted_witness_count": 40},
        "opportunity_audit": {
            "status": "PASS",
            "evaluator_manifest_hash": manifest,
            "structurally_legal_targets": 8,
        },
        "confirmed_recall": {
            "evaluator_manifest_hash": manifest,
            "valid_target_count": 8,
            "final_confirmed_recall": recall,
            "confirmed_recall_auc": recall * 0.7,
            "evaluation_horizon_seconds": 30.0,
        },
        "status": "PASS",
        "claim_limit": "Aggregate-only evaluator result.",
    }


def _write_results(root: Path, config: dict, scores: tuple[float, float, float]) -> None:
    for slot, score in zip(config["run_slots"], scores, strict=True):
        path = root / slot["result_path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_run(config, slot, recall=score)), encoding="utf-8")


def test_feasibility_bracket_is_not_ready_without_all_pre_registered_runs(tmp_path: Path):
    source = Path(__file__).resolve().parents[2]
    config = _config(source)
    config["protocol_path"] = str(source / config["protocol_path"])
    config["observation_contract_path"] = str(source / config["observation_contract_path"])
    config_path = tmp_path / "bracket.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    report = audit_c2_feasibility_bracket(tmp_path, config_path)
    assert report["status"] == "NOT_READY"
    assert report["errors"] == [
        "RESULT_MISSING:evaluator-oracle",
        "RESULT_MISSING:native-frontier",
        "RESULT_MISSING:public-sweep",
    ]


def test_feasibility_bracket_passes_only_with_common_nonprivate_evidence(tmp_path: Path):
    source = Path(__file__).resolve().parents[2]
    config = _config(source)
    config["protocol_path"] = str(source / config["protocol_path"])
    config["observation_contract_path"] = str(source / config["observation_contract_path"])
    config_path = tmp_path / "bracket.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    _write_results(tmp_path, config, (0.25, 0.125, 0.625))

    report = audit_c2_feasibility_bracket(tmp_path, config_path)

    assert report["status"] == "PASS"
    assert report["errors"] == []
    assert len(report["run_results"]) == 3
    assert "target_truth" not in repr(report)


def test_feasibility_bracket_fails_closed_on_private_target_field(tmp_path: Path):
    source = Path(__file__).resolve().parents[2]
    config = _config(source)
    config["protocol_path"] = str(source / config["protocol_path"])
    config["observation_contract_path"] = str(source / config["observation_contract_path"])
    config_path = tmp_path / "bracket.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    _write_results(tmp_path, config, (0.25, 0.125, 0.625))
    bad_slot = config["run_slots"][0]
    bad_path = tmp_path / bad_slot["result_path"]
    payload = json.loads(bad_path.read_text(encoding="utf-8"))
    payload["confirmed_recall"]["target_truth"] = "leak"
    bad_path.write_text(json.dumps(payload), encoding="utf-8")

    report = audit_c2_feasibility_bracket(tmp_path, config_path)

    assert report["status"] == "NOT_READY"
    assert "RESULT_INVALID:native-frontier:ValueError" in report["errors"]


def test_feasibility_bracket_accepts_valid_zero_opportunity_baseline(tmp_path: Path):
    source = Path(__file__).resolve().parents[2]
    config = _config(source)
    config["protocol_path"] = str(source / config["protocol_path"])
    config["observation_contract_path"] = str(source / config["observation_contract_path"])
    config_path = tmp_path / "bracket.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    _write_results(tmp_path, config, (0.0, 0.125, 0.625))
    native_path = tmp_path / config["run_slots"][0]["result_path"]
    native_payload = json.loads(native_path.read_text(encoding="utf-8"))
    native_payload["opportunity_audit"]["status"] = "NOT_READY"
    native_payload["opportunity_audit"]["observable_targets"] = 0
    native_payload["opportunity_audit"]["opportunities_total"] = 0
    native_path.write_text(json.dumps(native_payload), encoding="utf-8")

    report = audit_c2_feasibility_bracket(tmp_path, config_path)

    assert report["status"] == "PASS"
    assert report["errors"] == []
