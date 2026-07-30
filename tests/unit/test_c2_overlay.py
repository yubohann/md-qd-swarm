from __future__ import annotations

import json

import pytest

from aerocity_method.adapters.c2_overlay import (
    AppliedRouteReceipt,
    DecisionSnapshot,
    OverlayAction,
    issue_overlay_action,
    load_overlay_payload,
    validate_overlay_action,
    validate_route_receipt,
)

HASH_A = "a" * 64
HASH_B = "b" * 64
HASH_C = "c" * 64


def _snapshot() -> DecisionSnapshot:
    return DecisionSnapshot(
        snapshot_id="snapshot-1",
        case_id="case-1",
        scene="cubicle_office",
        decision_index=2,
        source_observation_ids=("obs-1", "obs-2"),
        candidate_ids=("candidate-legal", "candidate-illegal"),
        legal_mask=(True, False),
        candidate_manifest_hash=HASH_A,
        public_state_hash=HASH_B,
        budget_seconds=1.5,
    )


def _action(snapshot: DecisionSnapshot) -> OverlayAction:
    return issue_overlay_action(
        snapshot,
        action_id="action-1",
        candidate_id="candidate-legal",
        token_id="token-1",
        requested_at=3.0,
    )


def test_overlay_action_binds_existing_legal_candidate_and_receipt():
    snapshot = _snapshot()
    action = _action(snapshot)
    receipt = AppliedRouteReceipt(
        receipt_id="receipt-1",
        snapshot_id=snapshot.snapshot_id,
        action_id=action.action_id,
        token_id=action.token_id,
        candidate_id=action.candidate_id,
        candidate_manifest_hash=snapshot.candidate_manifest_hash,
        trajectory_id=7,
        status="APPLIED",
        route_digest=HASH_C,
    )

    validate_overlay_action(snapshot, action)
    validate_route_receipt(snapshot, action, receipt)
    assert action.to_dict()["action_kind"] == "select_existing_candidate"


def test_overlay_rejects_unknown_and_illegal_candidates():
    snapshot = _snapshot()
    with pytest.raises(ValueError, match="not present"):
        issue_overlay_action(
            snapshot,
            action_id="action-unknown",
            candidate_id="candidate-missing",
            token_id="token-1",
            requested_at=0.0,
        )
    with pytest.raises(ValueError, match="masked illegal"):
        issue_overlay_action(
            snapshot,
            action_id="action-illegal",
            candidate_id="candidate-illegal",
            token_id="token-1",
            requested_at=0.0,
        )


def test_overlay_rejects_binding_mismatch_and_competing_owner():
    snapshot = _snapshot()
    action = _action(snapshot)
    bad_action = OverlayAction(
        action_id=action.action_id,
        snapshot_id=action.snapshot_id,
        candidate_id=action.candidate_id,
        candidate_manifest_hash=HASH_C,
        legal_mask_hash=action.legal_mask_hash,
        token_id=action.token_id,
        requested_at=action.requested_at,
    )
    with pytest.raises(ValueError, match="manifest binding"):
        validate_overlay_action(snapshot, bad_action)

    with pytest.raises(ValueError, match="trajectory owner"):
        AppliedRouteReceipt(
            receipt_id="receipt-bad-owner",
            snapshot_id=snapshot.snapshot_id,
            action_id=action.action_id,
            token_id=action.token_id,
            candidate_id=action.candidate_id,
            candidate_manifest_hash=snapshot.candidate_manifest_hash,
            trajectory_id=8,
            status="REJECTED",
            rejection_reason="owner_conflict",
            trajectory_owner="native-fsm",
        )


def test_overlay_rejects_receipt_reference_mismatch():
    snapshot = _snapshot()
    action = _action(snapshot)
    receipt = AppliedRouteReceipt(
        receipt_id="receipt-wrong-action",
        snapshot_id=snapshot.snapshot_id,
        action_id="action-other",
        token_id=action.token_id,
        candidate_id=action.candidate_id,
        candidate_manifest_hash=snapshot.candidate_manifest_hash,
        trajectory_id=7,
        status="REJECTED",
        rejection_reason="planner_rejected",
    )
    with pytest.raises(ValueError, match="action binding"):
        validate_route_receipt(snapshot, action, receipt)


def test_overlay_json_edge_rejects_arbitrary_bspline(tmp_path):
    path = tmp_path / "raw-action.json"
    path.write_text(
        json.dumps({"candidate_id": "candidate-legal", "pos_pts": []}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="raw trajectory"):
        load_overlay_payload(path)


def test_overlay_action_parser_is_exact_and_fail_closed():
    payload = _action(_snapshot()).to_dict()
    payload["pos_pts"] = []
    with pytest.raises(ValueError, match="fields mismatch"):
        OverlayAction.from_dict(payload)
