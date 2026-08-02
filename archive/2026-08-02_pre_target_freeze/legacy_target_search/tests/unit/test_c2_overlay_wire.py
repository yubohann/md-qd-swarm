from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


def _load_module():
    root = Path(__file__).resolve().parents[2]
    path = root / "scripts" / "external_smoke_helpers" / "c2_overlay_wire.py"
    spec = importlib.util.spec_from_file_location("c2_overlay_wire", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _snapshot_payload(module) -> str:
    candidate_ids = ["frontier_7", "frontier_9"]
    manifest = module._canonical_sha256(
        {"candidate_ids": candidate_ids, "candidate_kind": "frontier"}
    )
    return (
        "schema_version=c2-overlay-action-v1;snapshot_id=c2-run-a1-d1;case_id=c2-case;"
        "scene=cubicle_office;decision_index=1;source_observation_ids=c2-cloud-a1-1-2-3;"
        "candidate_ids=frontier_7,frontier_9;legal_mask=1,1;candidate_manifest_hash="
        + manifest
        + ";public_state_hash="
        + "a" * 64
        + ";budget_seconds=1.000000;trajectory_owner=c2-overlay"
    )


def test_wire_snapshot_round_trip_binds_candidate_and_legal_hashes():
    module = _load_module()
    snapshot = module.parse_snapshot(_snapshot_payload(module))
    action = module.encode_first_legal_action(
        snapshot, action_id="c2-action-1", token_id="c2-token-1", requested_at=2.5
    )

    assert "candidate_id=frontier_7" in action
    assert "candidate_manifest_hash=" + snapshot.candidate_manifest_hash in action
    assert "legal_mask_hash=" + snapshot.legal_mask_hash in action


def test_wire_snapshot_rejects_manifest_drift_and_unknown_fields():
    module = _load_module()
    with pytest.raises(ValueError, match="candidate_manifest_hash"):
        drifted = _snapshot_payload(module).replace(
            "candidate_ids=frontier_7,frontier_9", "candidate_ids=frontier_7,frontier_10"
        )
        module.parse_snapshot(drifted)
    with pytest.raises(ValueError, match="field names mismatch"):
        module.parse_snapshot(_snapshot_payload(module) + ";knots=forbidden")


def test_wire_receipts_require_digest_only_for_applied_and_reason_only_for_rejected():
    module = _load_module()
    common = (
        "schema_version=c2-overlay-action-v1;receipt_id=c2-r1;snapshot_id=c2-s1;"
        "action_id=c2-a1;token_id=c2-t1;candidate_id=frontier_7;candidate_manifest_hash="
        + "b" * 64
        + ";trajectory_id=3;trajectory_owner=c2-overlay"
    )
    applied = common + ";status=APPLIED;route_digest=" + "c" * 64 + ";rejection_reason="
    rejected = common + ";status=REJECTED;route_digest=;rejection_reason=NATIVE_PLANNER_REJECTED"

    assert module.parse_receipt(applied)["status"] == "APPLIED"
    assert module.parse_receipt(rejected)["status"] == "REJECTED"
    with pytest.raises(ValueError, match="applied receipt"):
        module.parse_receipt(common + ";status=APPLIED;route_digest=;rejection_reason=bad")
