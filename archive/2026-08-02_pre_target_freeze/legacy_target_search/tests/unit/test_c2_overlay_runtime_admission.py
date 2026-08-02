from __future__ import annotations

import json
from pathlib import Path

from aerocity_method.adapters.c2_overlay_runtime_admission import (
    audit_c2_overlay_runtime_admission,
)


def _snapshot(agent_id: int, candidates: list[str], legal_mask: list[bool]) -> dict[str, object]:
    return {
        "agent_id": agent_id,
        "decision_index": 1,
        "source_observation_ids": ["private-source-observation-1"],
        "candidate_ids": candidates,
        "legal_mask": legal_mask,
        "candidate_manifest_hash": "a" * 64,
        "public_state_hash": "b" * 64,
        "budget_seconds": 1.0,
    }


def _runtime_evidence() -> dict[str, object]:
    snapshots = {
        "snapshot-1": _snapshot(1, ["frontier_1", "frontier_2"], [True, False]),
        "snapshot-2": _snapshot(2, ["frontier_3"], [True]),
    }
    actions = {
        "snapshot-1": {
            "action_id": "action-1",
            "token_id": "token-1",
            "candidate_id": "frontier_1",
        },
        "snapshot-2": {
            "action_id": "action-2",
            "token_id": "token-2",
            "candidate_id": "frontier_3",
        },
    }
    return {
        "schema_version": "c2-overlay-runtime-selector-v1",
        "status": "PASS",
        "agents": [1, 2],
        "snapshots": snapshots,
        "actions": actions,
        "receipts": [
            {
                "snapshot_id": "snapshot-1",
                "action_id": "action-1",
                "token_id": "token-1",
                "candidate_id": "frontier_1",
                "candidate_manifest_hash": "a" * 64,
                "status": "APPLIED",
                "route_digest": "c" * 64,
            }
        ],
        "execution_evidence": {
            "1": {"odom_messages": 2, "position_command_messages": 2, "max_displacement_m": 1.2},
            "2": {"odom_messages": 2, "position_command_messages": 2, "max_displacement_m": 0.8},
        },
        "failures": [],
        "parse_errors": [],
    }


def test_overlay_runtime_admission_emits_no_private_route_or_sensor_data(tmp_path: Path):
    path = tmp_path / "selector-runtime.json"
    path.write_text(json.dumps(_runtime_evidence()), encoding="utf-8")

    report = audit_c2_overlay_runtime_admission(path)

    assert report["status"] == "PASS"
    assert report["decision_windows"] == 2
    assert report["legal_mask"]["masked_entries"] == 1
    assert report["receipts"]["applied"] == 1
    assert report["candidate_diversity_status"] == "NOT_READY"
    rendered = json.dumps(report)
    assert "private-source-observation-1" not in rendered
    assert "frontier_1" not in rendered
    assert "route_digest" not in rendered


def test_overlay_runtime_admission_fails_closed_on_unbound_receipt(tmp_path: Path):
    payload = _runtime_evidence()
    payload["receipts"][0]["candidate_id"] = "frontier_2"  # type: ignore[index]
    path = tmp_path / "selector-runtime.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    report = audit_c2_overlay_runtime_admission(path)

    assert report["status"] == "NOT_READY"
    assert "RECEIPT_BINDING_MISMATCH" in report["issues"]
