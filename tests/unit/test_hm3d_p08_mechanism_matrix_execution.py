from __future__ import annotations

from scripts.execute_hm3d_p08_mechanism_matrix import audit_p08_execution


def _pilot() -> dict[str, object]:
    return {
        "status": "P08_MECHANISM_PILOT_COMPLETE_NOT_FORMAL_RESULT",
        "formal_result": False,
        "sensor_profile": "sparse_range_3d_camera_free",
        "episode_count": 3,
        "selector": {
            "vanilla_masked_sac": {"last_diagnostics": {"sf_loss": 0.0}},
            "rb_sf_sac": {"last_diagnostics": {"sf_loss": 1.0}},
        },
        "qd": {"realised_descriptor_archive": {"coverage": 0.1}},
        "rfg": {"context_gate": {"proposal_allowed": True}},
    }


def _matrix(*branches: str) -> dict[str, object]:
    return {"status": "NOT_FORMAL_RESULT", "adjacent_ablation_chain": list(branches)}


def test_p08_matrix_audit_keeps_unimplemented_and_rfg_branches_open():
    report = audit_p08_execution(
        _pilot(),
        _matrix(
            "masked_discrete_sac",
            "rb_sf_sac_public_features",
            "rb_sf_sac_plus_realised_qd",
            "rb_sf_sac_plus_realised_qd_plus_receipt_gated_rfg",
        ),
    )

    assert report["status"] == "P08_MECHANISM_MATRIX_NOT_COMPLETE"
    statuses = {row["branch"]: row["status"] for row in report["branches"]}
    assert statuses["masked_discrete_sac"] == "PILOT_EVIDENCE_AVAILABLE"
    assert statuses["rb_sf_sac_plus_realised_qd"] == "PILOT_EVIDENCE_AVAILABLE"
    assert statuses["rb_sf_sac_plus_realised_qd_plus_receipt_gated_rfg"] == (
        "GATE_ONLY_NO_FRAGMENT_RECEIPT"
    )


def test_p08_matrix_audit_rejects_camera_or_formal_pilot():
    pilot = _pilot()
    pilot["sensor_profile"] = "depth_256"
    report = audit_p08_execution(pilot, _matrix("masked_discrete_sac"))
    assert report["status"] == "P08_MECHANISM_MATRIX_NOT_COMPLETE"
    assert "P08_PILOT_SENSOR_PROFILE_INVALID" in report["reasons"]

