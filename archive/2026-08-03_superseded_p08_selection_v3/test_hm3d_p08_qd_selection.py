from __future__ import annotations

from copy import deepcopy

import pytest

from aerocity_method.contracts.io import canonical_sha256
from aerocity_method.evaluation.hm3d_asset_provenance import (
    HM3D_ASSET_PROVENANCE_SCHEMA_VERSION,
)
from aerocity_method.evaluation.hm3d_exploration_plan import (
    PublicExplorationExecutionPlan,
    PublicRoutePlan,
    PublicTeamCandidatePlan,
)
from aerocity_method.evaluation.hm3d_p08_qd_selection import (
    compile_p08_qd_selection,
    manifests_for_plan,
    pair_contract_for_plan,
    receipt_history_from_p07,
    selection_artifact_from_dict,
)
from aerocity_method.runtime.hm3d_realised_qd import HM3D_REALISED_QD_SCHEMA_VERSION


def _plan() -> PublicExplorationExecutionPlan:
    start0 = (0.0, 0.0, 1.0)
    start1 = (0.0, 1.0, 1.0)
    candidates = []
    # The six routes deliberately span vertical use, endpoint separation, and
    # work balance.  They are public selection inputs, not evaluator geometry.
    for index, (rise, endpoint_y) in enumerate(
        ((0.0, 0.1), (0.3, 0.6), (0.7, 1.5), (1.5, 4.0), (3.0, 0.1), (5.0, 1.5))
    ):
        route0 = PublicRoutePlan(
            "uav0",
            (start0, (1.0, 0.0, 1.0 + rise)),
            expected_free_gain_m3=2.0 + index,
            energy_hint_j=1.0 + index,
        )
        route1 = PublicRoutePlan(
            "uav1",
            (start1, (1.0, endpoint_y, 1.0 + rise)),
            expected_free_gain_m3=2.0 + index,
            energy_hint_j=1.0 + index,
        )
        candidates.append(PublicTeamCandidatePlan(f"candidate{index}", (route0, route1)))
    candidates.append(
        PublicTeamCandidatePlan(
            "fixed-altitude-control",
            (
                PublicRoutePlan("uav0", (start0, (0.5, 0.0, 1.0)), 0.5, 1.0),
                PublicRoutePlan("uav1", (start1, (0.5, 1.0, 1.0)), 0.5, 1.0),
            ),
            fixed_altitude_control=True,
        )
    )
    return PublicExplorationExecutionPlan(
        plan_id="p08-plan",
        scene_id="scene1",
        episode_id="episode1",
        decision_duration_s=40.0,
        candidates=tuple(candidates),
    )


def _history_record(index: int, intent: tuple[float, float, float]) -> dict[str, object]:
    # Each repeated intended mode observes the same public region.  Different
    # modes observe distinct regions, so the realised history is genuinely
    # rich rather than merely twelve arbitrary descriptor rows.
    mode = index % 6
    footprint = [[100 * mode + voxel, mode, 0] for voxel in range(4)]
    realised = tuple(
        min(1.0, max(0.0, value + shift))
        for value, shift in zip(intent, (0.18, -0.18, 0.18), strict=True)
    )
    receipt_hash = f"{index + 1:064x}"
    scene_id = "scene0" if index < 24 else "scene1" if index < 30 else "scene2"
    provenance: dict[str, object] = {
        "schema_version": HM3D_ASSET_PROVENANCE_SCHEMA_VERSION,
        "scene_id": scene_id,
        "asset_split": "train",
        "source_glb_sha256": "1" * 64,
        "collision_conversion_manifest_sha256": "2" * 64,
        "collision_usd_sha256": "3" * 64,
        "collision_representation": "converted_collision_usd",
        "collision_derivative_manifest_sha256": None,
        "flight_space_audit_sha256": "4" * 64,
    }
    provenance["asset_provenance_sha256"] = canonical_sha256(provenance)
    payload: dict[str, object] = {
        "schema_version": "hm3d-p07-camera-free-exploration-execution-v1",
        "status": "P07_EXPLORATION_EXECUTION_COMPLETE",
        "synthetic": False,
        "formal_result": False,
        "selection_partition": "train",
        "scene_id": scene_id,
        "asset_provenance": provenance,
        "execution_receipt": {
            "unrecoverable_failure": False,
            "agent_outcomes": [{"energy_j": 1.0}, {"energy_j": 1.5}],
        },
        "realised_qd_receipt": {
            "descriptor_schema_version": HM3D_REALISED_QD_SCHEMA_VERSION,
            "executed": True,
            "selected_candidate_id": f"train-candidate-{index}",
            "selected_candidate_sha256": f"{index + 10:064x}",
            "public_candidate_intent": list(intent),
            "descriptor": {
                "schema_version": HM3D_REALISED_QD_SCHEMA_VERSION,
                "vertical_motion_ratio": realised[0],
                "team_spatial_dispersion": realised[1],
                "workload_balance": realised[2],
            },
            "execution_receipt_sha256": receipt_hash,
            "public_new_free_voxel_keys": footprint,
            "public_new_free_footprint_sha256": canonical_sha256(footprint),
        },
    }
    payload["runtime_record_sha256"] = canonical_sha256(payload)
    return payload


def test_realised_qd_selection_rebuilds_only_from_v3_train_receipts() -> None:
    plan = _plan()
    intents = [candidate.planned_descriptor for candidate in manifests_for_plan(plan)]
    history = tuple(_history_record(index, intents[index % len(intents)]) for index in range(36))
    contract = pair_contract_for_plan(plan, selection_partition="validation", random_key=7)

    artifact = compile_p08_qd_selection(
        plan,
        strategy="realised_qd",
        pair_contract=contract,
        history_records=history,
    )

    assert artifact.status == "QD_SELECTION_READY"
    assert artifact.selection["qd_abstained"] is False
    assert artifact.selection["archive_entry_count"] >= 6
    assert artifact.realised_history_admission["status"] == "QD_RECEIPT_HISTORY_ADMITTED"
    verified = selection_artifact_from_dict(artifact.to_dict(), plan=plan, strategy="realised_qd")
    assert verified.selected_candidate_id == artifact.selected_candidate_id


def test_realised_qd_abstains_when_the_real_receipt_archive_is_underfilled() -> None:
    plan = _plan()
    intents = [candidate.planned_descriptor for candidate in manifests_for_plan(plan)]
    history = tuple(_history_record(index, intents[index % len(intents)]) for index in range(5))

    artifact = compile_p08_qd_selection(
        plan,
        strategy="realised_qd",
        pair_contract=pair_contract_for_plan(plan, selection_partition="validation", random_key=7),
        history_records=history,
    )

    assert artifact.status == "QD_SELECTION_ABSTAINED"
    assert artifact.selection["qd_abstained"] is True
    assert artifact.selection["abstention_reason"] == "QD_RECEIPT_ARCHIVE_NOT_QUALIFIED"


def test_train_only_no_qd_warmup_may_cover_another_safe_public_mode() -> None:
    plan = _plan()
    candidates = manifests_for_plan(plan)
    selected = candidates[0]
    artifact = compile_p08_qd_selection(
        plan,
        strategy="no_qd",
        pair_contract=pair_contract_for_plan(plan, selection_partition="train", random_key=12),
        warmup_candidate_id=selected.candidate_id,
    )

    assert artifact.status == "QD_SELECTION_READY"
    assert artifact.warmup_only is True
    assert artifact.selected_candidate_id == selected.candidate_id
    assert artifact.selection["warmup_only"] is True
    assert selection_artifact_from_dict(artifact.to_dict(), plan=plan, strategy="no_qd").warmup_only


def test_train_only_coverage_warmup_cycles_through_least_covered_intent_cells() -> None:
    plan = _plan()
    contract = pair_contract_for_plan(plan, selection_partition="train", random_key=12)
    candidates = manifests_for_plan(plan)
    first = compile_p08_qd_selection(
        plan,
        strategy="no_qd",
        pair_contract=contract,
        warmup_coverage=True,
    )
    history = (_history_record(0, next(
        candidate.planned_descriptor
        for candidate in candidates
        if candidate.candidate_id == first.selected_candidate_id
    )),)
    second = compile_p08_qd_selection(
        plan,
        strategy="no_qd",
        pair_contract=contract,
        history_records=history,
        warmup_coverage=True,
    )

    assert first.warmup_only is True
    assert second.warmup_only is True
    assert first.selection["warmup_schedule"]["mode"] == "intent_cell_coverage_calibration_v1"
    assert second.selection["warmup_schedule"]["selected_intent_cell_prior_count"] == 0
    assert first.selected_candidate_id != second.selected_candidate_id


def test_warmup_is_rejected_for_validation_or_qd_branches() -> None:
    plan = _plan()
    candidate_id = manifests_for_plan(plan)[0].candidate_id

    with pytest.raises(ValueError, match="restricted to train no-QD"):
        compile_p08_qd_selection(
            plan,
            strategy="no_qd",
            pair_contract=pair_contract_for_plan(
                plan, selection_partition="validation", random_key=12
            ),
            warmup_candidate_id=candidate_id,
        )
    with pytest.raises(ValueError, match="restricted to train no-QD"):
        compile_p08_qd_selection(
            plan,
            strategy="planned_qd",
            pair_contract=pair_contract_for_plan(plan, selection_partition="train", random_key=12),
            warmup_coverage=True,
        )
    with pytest.raises(ValueError, match="restricted to train no-QD"):
        compile_p08_qd_selection(
            plan,
            strategy="realised_qd",
            pair_contract=pair_contract_for_plan(plan, selection_partition="train", random_key=12),
            warmup_candidate_id=candidate_id,
        )


def test_realised_qd_abstains_when_rich_cells_do_not_separate_public_footprints() -> None:
    plan = _plan()
    intents = [candidate.planned_descriptor for candidate in manifests_for_plan(plan)]
    history = tuple(_history_record(index, intents[index % len(intents)]) for index in range(24))
    for record in history:
        footprint = [[0, 0, voxel] for voxel in range(4)]
        record["realised_qd_receipt"]["public_new_free_voxel_keys"] = footprint
        record["realised_qd_receipt"]["public_new_free_footprint_sha256"] = canonical_sha256(footprint)
        record["runtime_record_sha256"] = canonical_sha256(
            {key: value for key, value in record.items() if key != "runtime_record_sha256"}
        )

    artifact = compile_p08_qd_selection(
        plan,
        strategy="realised_qd",
        pair_contract=pair_contract_for_plan(plan, selection_partition="validation", random_key=7),
        history_records=history,
    )

    assert artifact.status == "QD_SELECTION_ABSTAINED"
    assert artifact.selection["abstention_reason"] == "QD_RECEIPT_HISTORY_NOT_ADMITTED"
    assert artifact.realised_history_admission["status"] == "QD_RECEIPT_HISTORY_NOT_ADMITTED"
    assert (
        artifact.realised_history_admission["scene_admission"]["footprint_separation"]["status"]
        == "QD_FOOTPRINT_SEPARATION_NOT_ADMITTED"
    )


def test_realised_qd_abstains_when_train_receipts_replay_a_candidate() -> None:
    plan = _plan()
    intents = [candidate.planned_descriptor for candidate in manifests_for_plan(plan)]
    history = tuple(_history_record(index, intents[index % len(intents)]) for index in range(24))
    for record in history:
        qd = record["realised_qd_receipt"]
        assert isinstance(qd, dict)
        qd["selected_candidate_id"] = "replayed-candidate"
        qd["selected_candidate_sha256"] = f"{999:064x}"
        record["runtime_record_sha256"] = canonical_sha256(
            {key: value for key, value in record.items() if key != "runtime_record_sha256"}
        )

    artifact = compile_p08_qd_selection(
        plan,
        strategy="realised_qd",
        pair_contract=pair_contract_for_plan(plan, selection_partition="validation", random_key=7),
        history_records=history,
    )

    assert artifact.status == "QD_SELECTION_ABSTAINED"
    assert "QD_TRAIN_RECEIPTS_NOT_INDEPENDENT" in artifact.realised_history_admission["reasons"]


def test_qd_history_rejects_validation_and_tampered_receipts() -> None:
    record = _history_record(0, (0.1, 0.4, 0.7))
    record["selection_partition"] = "validation"
    record["runtime_record_sha256"] = canonical_sha256(
        {key: value for key, value in record.items() if key != "runtime_record_sha256"}
    )
    with pytest.raises(ValueError, match="train receipts"):
        receipt_history_from_p07(record)

    record = _history_record(0, (0.1, 0.4, 0.7))
    tampered = deepcopy(record)
    tampered["realised_qd_receipt"]["public_new_free_voxel_keys"][0][0] = 999
    tampered["runtime_record_sha256"] = canonical_sha256(
        {key: value for key, value in tampered.items() if key != "runtime_record_sha256"}
    )
    with pytest.raises(ValueError, match="footprint hash"):
        receipt_history_from_p07(tampered)
