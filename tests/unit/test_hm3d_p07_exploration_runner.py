"""Static contract tests for the isolated target-free P07 Isaac worker."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from aerocity_method.evaluation.hm3d_exploration_metrics import ExplorationMetricSample
from aerocity_method.runtime.hm3d_belief import FREE, PublicRangeRayReceipt, SparseVoxelBelief

RUNNER = Path(__file__).resolve().parents[2] / "scripts" / "run_hm3d_p07_exploration_episode.py"


def _load_runner_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("hm3d_p07_runner_test", RUNNER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_online_p07_loads_only_passed_transit_timing_calibration(tmp_path: Path) -> None:
    runner = _load_runner_module()
    path = tmp_path / "timing.json"
    path.write_text(
        '{"schema_version":"hm3d-cf2x-transit-timing-calibration-v1",'
        '"status":"CALIBRATION_PASS","time_model":{'
        '"schema_version":"hm3d-conservative-transit-timing-v1",'
        '"calibration_id":"unit","effective_speed_mps":0.5,"tracking_margin_s":0.2},'
        '"observation_dwell_s":1.0}',
        encoding="utf-8",
    )

    model = runner._load_transit_timing_model(path)

    assert model.calibration_id == "unit"
    assert model.effective_speed_mps == 0.5


def test_online_p07_freezes_eight_decisions_as_the_default() -> None:
    source = RUNNER.read_text(encoding="utf-8")

    assert 'parser.add_argument("--decision-count", type=int, default=8)' in source
    assert "def parse_args(argv: Sequence[str] | None = None)" in source
    assert "if argv is None:" in source
    assert "AppLauncher.add_app_launcher_args(parser)" in source
    assert "@functools.lru_cache(maxsize=8)" in source


def test_online_p07_seeds_actuator_randomization_and_enables_physx_determinism() -> None:
    source = RUNNER.read_text(encoding="utf-8")

    assert "random.seed(args.random_key)" in source
    assert "np.random.seed(args.random_key % (2**32))" in source
    assert "torch.manual_seed(args.random_key)" in source
    assert "torch.cuda.manual_seed_all(args.random_key)" in source
    assert "PhysxCfg(enable_enhanced_determinism=True)" in source
    assert '"physx_enhanced_determinism": True' in source


def test_sparse_range_skips_dynamic_airframes_for_paired_method_determinism() -> None:
    execution_source = (
        RUNNER.parents[1]
        / "src"
        / "aerocity_method"
        / "runtime"
        / "hm3d_cf2x_execution.py"
    ).read_text(encoding="utf-8")

    assert "hit = _first_static_scene_hit(" in execution_source
    assert "endpoint_margin_m=0.0" in execution_source
    assert (
        "hit = self.scene_query.raycast_closest(position, direction, 20.0)"
        not in execution_source
    )


def test_online_p07_loads_the_calibrated_observation_dwell(tmp_path: Path) -> None:
    runner = _load_runner_module()
    path = tmp_path / "timing.json"
    path.write_text(
        '{"schema_version":"hm3d-cf2x-transit-timing-calibration-v1",'
        '"status":"CALIBRATION_PASS","time_model":{'
        '"schema_version":"hm3d-conservative-transit-timing-v1",'
        '"calibration_id":"unit","effective_speed_mps":0.5,"tracking_margin_s":0.2},'
        '"observation_dwell_s":1.25}',
        encoding="utf-8",
    )

    _, observation_dwell_s = runner._load_transit_timing_contract(path)

    assert observation_dwell_s == 1.25


def test_online_p07_rejects_unpassed_transit_timing_calibration(tmp_path: Path) -> None:
    runner = _load_runner_module()
    path = tmp_path / "timing.json"
    path.write_text(
        '{"schema_version":"hm3d-cf2x-transit-timing-calibration-v1",'
        '"status":"CALIBRATION_FAILED","time_model":{}}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="not a passed calibration artifact"):
        runner._load_transit_timing_model(path)


def test_online_p07_rejects_a_timing_model_from_a_different_execution_profile(
    tmp_path: Path,
) -> None:
    runner = _load_runner_module()
    cf2x_path = tmp_path / "cf2x.usd"
    cf2x_path.write_text("unit-cf2x", encoding="utf-8")
    expected = runner._current_transit_execution_profile(
        cf2x_usd_path=cf2x_path,
        fleet_size=4,
        physics_dt_s=1.0 / 120.0,
        arrival_tolerance_m=0.1,
        receipt_time_tolerance_s=0.25,
    )
    calibrated = {**expected, "fleet_size": 2}
    path = tmp_path / "timing.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": "hm3d-cf2x-transit-timing-calibration-v1",
                "status": "CALIBRATION_PASS",
                "time_model": {
                    "schema_version": "hm3d-conservative-transit-timing-v1",
                    "calibration_id": "unit",
                    "effective_speed_mps": 0.5,
                    "tracking_margin_s": 0.2,
                },
                "observation_dwell_s": 1.0,
                "execution_profile": calibrated,
                "execution_profile_sha256": runner.canonical_sha256(calibrated),
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="fleet_size"):
        runner._load_transit_timing_contract(path, expected_execution_profile=expected)


def test_online_p07_uses_dedicated_connected_public_reset_and_final_relay_guard() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert "def _select_connected_initial_positions(" in source
    assert "public initial-position source has no relay-connected fleet reset" in source
    assert "initial_public_relay_graph" in source
    assert 'parser.add_argument("--start-reset-json", required=True, type=Path)' in source
    assert "P07 requires a dedicated start-reset manifest, never P04 calibration views" in source
    assert '"initial_start_reset": initial_start_reset_witness' in source
    assert "P07 CF2X reset does not match the pre-registered shared start poses" in source
    assert 'return "final_relay_disconnected"' in source
    assert '"joint_guard_records": joint_guard_records' in source
    assert '"completed_decision_count": len(decisions)' in source


def test_undelivered_range_updates_cannot_enter_the_shared_belief() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert "undelivered range-map updates cannot enter the shared belief" in source
    assert "communication_audit=bootstrap_communication_audit" in source
    assert "communication_audit=round_communication_audit" in source


def test_public_frontiers_are_team_shared_not_required_per_source_agent() -> None:
    source = RUNNER.read_text(encoding="utf-8")

    assert "too few bounded team frontiers" in source
    assert "no clearance-respecting frontier for" not in source
    assert "if len(rows) < len(positions):" in source
    assert "extract_frontier_clusters" in source


def test_public_frontier_view_set_is_bounded_per_agent() -> None:
    runner = _load_runner_module()
    belief = SparseVoxelBelief("scene0", "team", 0.25)
    for x_index in range(12):
        belief.set_state((x_index, 0, 0), FREE)
        belief.set_state((x_index, 1, 0), FREE)

    rows = runner._public_frontiers_from_belief(
        ((0.125, 0.125, 0.125), (2.125, 0.125, 0.125)),
        belief,
        decision_index=0,
        maximum_step_m=0.4,
        maximum_frontiers_per_agent=3,
    )

    assert 2 <= len(rows) <= 6
    assert {row.source_agent_id for row in rows} == {"uav0", "uav1"}
    starts = {"uav0": (0.125, 0.125, 0.125), "uav1": (2.125, 0.125, 0.125)}
    assert all(
        math.dist(row.position_m, starts[row.source_agent_id]) <= 0.4 + 1.0e-9
        for row in rows
    )


def test_public_frontier_deduplication_never_rounds_past_the_time_budget() -> None:
    runner = _load_runner_module()
    belief = SparseVoxelBelief("scene0", "team", 0.25)
    for x_index in range(12):
        belief.set_state((x_index, 0, 0), FREE)
        belief.set_state((x_index, 1, 0), FREE)
    start = (0.125, 0.125, 0.125)
    maximum_step_m = 0.3658

    rows = runner._public_frontiers_from_belief(
        (start,),
        belief,
        decision_index=6,
        maximum_step_m=maximum_step_m,
        maximum_frontiers_per_agent=3,
    )

    assert rows
    assert all(
        math.dist(start, row.position_m) <= maximum_step_m + 1.0e-9 for row in rows
    )


def test_online_p07_emits_receipt_grounded_qd_diagnostics() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert "realised_descriptor_from_public_receipts" in source
    assert "audit_realised_qd_richness" in source
    assert "audit_public_candidate_intent_richness" in source
    assert "audit_intent_realised_alignment" in source
    assert '"candidate_intent_audits"' in source
    assert '"quality_source": "public_sparse_range_receipts"' in source
    assert "realised-QD selection gain until the paired planned-QD/no-QD matrix is run" in source


def test_online_p07_emits_per_decision_cf2x_calibration_evidence() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert '"execution_calibration": execution_calibration' in source

    runner = _load_runner_module()
    summary = runner._route_geometry_summary(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.0, 1.0))
    )

    assert summary["route_classes"] == ["horizontal", "vertical", "turn"]
    assert summary["waypoint_segment_count"] == 2
    source = RUNNER.read_text(encoding="utf-8")
    assert '"execution_calibration": execution_calibration' in source
    assert '"arrival_tolerance_m": args.arrival_tolerance_m' in source


def test_metric_scores_no_hit_public_free_voxels_against_the_evaluator_grid() -> None:
    runner = _load_runner_module()
    belief = SparseVoxelBelief("scene0", "team", 0.25)
    belief.integrate_ray(
        PublicRangeRayReceipt(
            observation_id="ray0",
            agent_id="team",
            timestamp_s=1.0,
            origin_m=(0.01, 0.01, 0.01),
            endpoint_m=(0.49, 0.01, 0.01),
            hit_occupied=False,
        )
    )
    component = np.ones((2, 1, 1), dtype=bool)

    sample = runner._metric_sample(
        timestamp_s=1.0,
        component=component,
        grid_origin=np.asarray((0.125, 0.125, 0.125)),
        resolution_m=0.25,
        denominator_volume_m3=2 * 0.25**3,
        team_belief=belief,
    )

    assert sample.explored_free_volume_m3 == pytest.approx(2 * 0.25**3)
    assert sample.predicted_free_volume_m3 == pytest.approx(2 * 0.25**3)
    assert sample.hallucinated_free_volume_m3 == 0.0


def test_metric_counts_only_evaluator_inconsistent_public_voxels_as_hallucinated() -> None:
    runner = _load_runner_module()
    belief = SparseVoxelBelief("scene0", "team", 0.25)
    belief.integrate_ray(
        PublicRangeRayReceipt(
            observation_id="ray0",
            agent_id="team",
            timestamp_s=1.0,
            origin_m=(0.01, 0.01, 0.01),
            endpoint_m=(0.74, 0.01, 0.01),
            hit_occupied=False,
        )
    )
    component = np.asarray([True, True, False], dtype=bool).reshape((3, 1, 1))

    sample = runner._metric_sample(
        timestamp_s=1.0,
        component=component,
        grid_origin=np.asarray((0.125, 0.125, 0.125)),
        resolution_m=0.25,
        denominator_volume_m3=2 * 0.25**3,
        team_belief=belief,
    )

    assert sample.explored_free_volume_m3 == pytest.approx(2 * 0.25**3)
    assert sample.predicted_free_volume_m3 == pytest.approx(3 * 0.25**3)
    assert sample.hallucinated_free_volume_m3 == pytest.approx(0.25**3)


def test_metric_conserves_volume_when_public_and_evaluator_grids_are_half_voxel_shifted() -> None:
    runner = _load_runner_module()
    belief = SparseVoxelBelief("scene0", "team", 0.25)
    belief.set_state((0, 0, 0), FREE)
    belief.set_state((1, 0, 0), FREE)
    component = np.ones((4, 1, 1), dtype=bool)

    overlap = runner._evaluator_consistent_public_free(
        component=component,
        grid_origin=np.asarray((-0.25, 0.125, 0.125)),
        resolution_m=0.25,
        team_belief=belief,
    )

    assert overlap.grid_phase_offset_fraction == pytest.approx((0.5, 0.0, 0.0))
    assert overlap.touched_evaluator_voxel_count == 3
    assert overlap.consistent_volume_m3 == pytest.approx(2 * 0.25**3)
    assert overlap.inconsistent_volume_m3 == 0.0
    assert overlap.conservation_error_m3 == pytest.approx(0.0, abs=1.0e-12)


def test_online_p07_emits_wall_timing_for_throughput_root_cause_analysis() -> None:
    source = RUNNER.read_text(encoding="utf-8")

    assert '"runtime_performance"' in source
    assert '"decision_execution_wall_s"' in source
    assert '"wall_to_physics_ratio"' in source
    assert '"route_guard_unique_wall_s"' in source
    assert '"candidate_assignment_and_manifest_wall_s"' in source


def test_completed_decision_progress_is_atomic_non_trainable_recovery_evidence(
    tmp_path: Path,
) -> None:
    runner = _load_runner_module()
    output = tmp_path / "episode.json"
    sample = ExplorationMetricSample(
        timestamp_s=2.0,
        explored_free_volume_m3=1.0,
        true_free_volume_m3=10.0,
        predicted_free_volume_m3=1.2,
        hallucinated_free_volume_m3=0.2,
    )

    runner._write_decision_progress(
        output,
        scene_id="scene0",
        strategy="frontier_3d",
        action_budget_s=40.0,
        elapsed_physics_s=2.0,
        decisions=[{"decision_id": "decision0", "reason_counts": {"admitted": 1}}],
        samples=[sample],
    )

    progress = json.loads(runner._progress_path(output).read_text(encoding="utf-8"))
    supplied_hash = progress.pop("progress_record_sha256")
    assert runner.canonical_sha256(progress) == supplied_hash
    assert progress["formal_result"] is False
    assert progress["trainable"] is False
    assert progress["decision_count"] == 1


def test_calibration_timeout_probe_is_train_only_and_never_emits_replay() -> None:
    source = RUNNER.read_text(encoding="utf-8")

    assert 'parser.add_argument(\n        "--calibration-timeout-probe-s"' in source
    assert 'if not qd_calibration and not timeout_probe:' in source
    assert '"calibration_only_timeout_probe": timeout_probe' in source
    assert "calibration-only timeout probes cannot enter QD history" in source


def test_qd_strategies_require_train_receipts_and_fail_closed_candidate_variety() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert "def _load_train_qd_history(" in source
    assert 'payload.get("selection_partition") != "train"' in source
    assert 'payload.get("split_manifest_sha256") != split_manifest_sha256' in source
    assert '"split_manifest_sha256": split_manifest_sha256' in source
    assert "MINIMUM_REALISED_QD_RECEIPTS_FOR_ADMISSION" in source
    assert "feasible train execution receipts" in source
    assert "audit_pre_registered_qd_descriptor_families" in source
    assert '"descriptor_family_screen"' in source
    assert '"candidate_descriptor_features": candidate_descriptor_features.to_dict()' in source
    assert '"planned_qd"' in source
    assert '"realised_qd"' in source
    assert "QD candidate repertoire is not admitted for this decision" in source


def test_qd_replay_calibration_is_train_only_and_not_a_ranked_p07_strategy() -> None:
    source = RUNNER.read_text(encoding="utf-8")

    assert "QD_CALIBRATION_INTENT_MODES" in source
    assert '"qd_calibration"' in source
    assert "QD replay calibration may only run on the train partition" in source
    assert "train_only_qd_replay_calibration" in source
    assert "not a P07 baseline or formal result" in source


def test_online_p07_binds_the_worker_to_the_frozen_p05_scene_split() -> None:
    source = RUNNER.read_text(encoding="utf-8")

    assert 'parser.add_argument("--p05-artifact", required=True, type=Path)' in source
    assert "def _frozen_split_manifest_hash(" in source
    assert "P07 scene and requested partition disagree with P05 freeze" in source


def test_online_qd_archive_requires_safe_execution_receipts() -> None:
    source = RUNNER.read_text(encoding="utf-8")

    assert "execution_feasible=qd_feasible" in source
    assert '"executed": execution_complete' in source
    assert '"candidate_manifest_sha256": selected.manifest_hash' in source
    assert '"execution_receipt_sha256": behavior_hash' in source


def test_qd_archive_uses_only_publicly_new_voxels_not_a_repeat_scan() -> None:
    source = RUNNER.read_text(encoding="utf-8")

    assert "public_free_keys_before = frozenset(team_belief.free_keys())" in source
    assert (
        "public_free_voxel_transition(public_free_keys_before, team_belief.free_keys())" in source
    )
    assert '"public_revised_free_voxel_count"' in source
    assert '"NO_NEW_PUBLIC_FREE_VOXELS"' in source
    assert '"executed": execution_complete' in source
