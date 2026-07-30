from __future__ import annotations

import importlib.util
import json
from pathlib import Path


def _load_builder():
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "c2_feasibility_run_builder",
        root / "scripts" / "build_c2_feasibility_run.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _aggregate() -> dict:
    manifest = "a" * 64
    return {
        "schema_version": "c2-runtime-opportunity-audit-v1",
        "benchmark_id": "C2-Explorer-MARSIM",
        "scene_id": "cubicle_office",
        "runtime_observation": {"status": "PASS", "accepted_witness_count": 40},
        "opportunity_audit": {
            "status": "NOT_READY",
            "input_errors": [],
            "evaluator_manifest_hash": manifest,
            "structurally_legal_targets": 8,
        },
        "confirmed_recall": {
            "evaluator_manifest_hash": manifest,
            "valid_target_count": 8,
            "final_confirmed_recall": 0.0,
            "confirmed_recall_auc": 0.0,
            "evaluation_horizon_seconds": 30.0,
        },
        "status": "PASS",
        "claim_limit": "Evaluator aggregate only.",
    }


def test_builder_binds_only_a_registered_slot(tmp_path: Path):
    root = Path(__file__).resolve().parents[2]
    config = json.loads(
        (root / "configs" / "external" / "c2_feasibility_bracket.json").read_text(
            encoding="utf-8"
        )
    )
    config["protocol_path"] = str(root / config["protocol_path"])
    config["observation_contract_path"] = str(root / config["observation_contract_path"])
    config_path = tmp_path / "bracket.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    aggregate_path = tmp_path / "aggregate.json"
    aggregate_path.write_text(json.dumps(_aggregate()), encoding="utf-8")

    result = _load_builder().build_run(
        tmp_path,
        config_path,
        aggregate_path,
        run_id="native-frontier",
    )

    assert result["run_kind"] == "native_frontier"
    assert result["target_visibility"] == "public_only"
    assert result["confirmed_recall"]["final_confirmed_recall"] == 0.0
    assert "target_truth" not in repr(result)
