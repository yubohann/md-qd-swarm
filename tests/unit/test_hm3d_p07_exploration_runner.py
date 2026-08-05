"""Static contract tests for the isolated target-free P07 Isaac worker."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from aerocity_method.evaluation.hm3d_exploration_metrics import ExplorationMetricSample
from aerocity_method.runtime.hm3d_belief import FREE, PublicRangeRayReceipt, SparseVoxelBelief
from aerocity_method.runtime.hm3d_cf2x_execution import (
    BITCRAZE_MELLINGER_CONTROLLER_ID,
    CF2X_DEFAULT_CONTROLLER_ID,
)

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
        '{"schema_version":"hm3d-cf2x-transit-timing-calibration-v4",'
        '"status":"CALIBRATION_PASS","time_model":{'
        '"schema_version":"hm3d-kinematic-transit-timing-v4",'
        '"calibration_id":"unit","cruise_speed_mps":0.5,'
        '"max_accel_mps2":0.4,"terminal_tracking_margin_s":0.2,'
        '"intermediate_waypoint_settle_margin_s":0.1,'
        '"calibrated_max_segment_count":2,"uncovered_segment_reserve_s":1.0},'
        '"calibrated_max_segment_count":2,"uncovered_segment_reserve_s":1.0,'
        '"observation_dwell_s":1.0}',
        encoding="utf-8",
    )

    model = runner._load_transit_timing_model(path)

    assert model.calibration_id == "unit"
    assert model.cruise_speed_mps == 0.5
    assert model.max_accel_mps2 == 0.4


def test_online_p07_rejects_v4_timing_artifact_without_long_route_reserve(tmp_path: Path) -> None:
    runner = _load_runner_module()
    path = tmp_path / "stale-timing.json"
    path.write_text(
        '{"schema_version":"hm3d-cf2x-transit-timing-calibration-v4",'
        '"status":"CALIBRATION_PASS","time_model":{'
        '"schema_version":"hm3d-kinematic-transit-timing-v4",'
        '"calibration_id":"stale","cruise_speed_mps":0.5,'
        '"max_accel_mps2":0.4,"terminal_tracking_margin_s":0.2,'
        '"intermediate_waypoint_settle_margin_s":0.1},'
        '"observation_dwell_s":1.0}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="required v4 fields"):
        runner._load_transit_timing_contract(path)


def test_online_p07_uses_a_physical_budget_not_fixed_decision_windows() -> None:
    source = RUNNER.read_text(encoding="utf-8")

    assert '"--max-decision-count"' in source
    assert "while elapsed_s < args.action_budget_s - 1.0e-9:" in source
    assert "round_duration_s" not in source
    assert "args.decision_count" not in source
    assert '"--maximum-frontier-step-m"' not in source
    assert "maximum_frontier_step_m" not in source
    assert "effective_frontier_step_m = reachable_path_length_m" in source
    assert '"--lattice-step-m"' not in source
    assert "def parse_args(argv: Sequence[str] | None = None)" in source
    assert "if argv is None:" in source
    assert "AppLauncher.add_app_launcher_args(parser)" in source
    assert "@functools.lru_cache(maxsize=8)" in source


def test_online_p07_frontier_horizon_is_derived_and_rejects_retired_manual_cap() -> None:
    runner = _load_runner_module()
    required = (
        "--scene-id",
        "scene0",
        "--split",
        "train",
        "--collision-usd",
        "collision.usd",
        "--start-reset-json",
        "starts.json",
        "--flight-space-audit",
        "flight-space.json",
        "--p03-artifact",
        "p03.json",
        "--p04-artifact",
        "p04.json",
        "--p05-artifact",
        "p05.json",
        "--p06-artifact",
        "p06.json",
        "--transit-time-model-json",
        "timing.json",
        "--output",
        "output.json",
        "--strategy",
        "frontier_3d",
    )

    parsed = runner.parse_args(required)
    assert not hasattr(parsed, "maximum_frontier_step_m")
    with pytest.raises(SystemExit):
        runner.parse_args((*required, "--maximum-frontier-step-m", "3"))


def test_explicit_p0_start_selection_keeps_the_requested_order_and_relay_contract() -> None:
    runner = _load_runner_module()
    candidates = (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (2.0, 0.0, 0.0),
        (3.0, 0.0, 0.0),
    )
    selected = runner._select_explicit_initial_positions(
        candidates,
        ("start-0", "start-1", "start-2", "start-3"),
        ("start-3", "start-1", "start-2", "start-0"),
        lambda _positions: type("Graph", (), {"fully_relay_connected": True})(),
    )

    assert selected == (candidates[3], candidates[1], candidates[2], candidates[0])
    with pytest.raises(ValueError, match="unknown candidate IDs"):
        runner._select_explicit_initial_positions(
            candidates,
            ("start-0", "start-1", "start-2", "start-3"),
            ("start-3", "start-1", "start-2", "missing"),
            lambda _positions: type("Graph", (), {"fully_relay_connected": True})(),
        )
    with pytest.raises(ValueError, match="not relay connected"):
        runner._select_explicit_initial_positions(
            candidates,
            ("start-0", "start-1", "start-2", "start-3"),
            ("start-3", "start-1", "start-2", "start-0"),
            lambda _positions: type("Graph", (), {"fully_relay_connected": False})(),
        )


def test_relay_connected_start_combination_audit_only_returns_admitted_quartets() -> None:
    runner = _load_runner_module()
    candidates = tuple((float(index), 0.0, 0.0) for index in range(5))
    candidate_ids = tuple(f"start-{index}" for index in range(5))

    admitted = runner._relay_connected_start_id_combinations(
        candidates,
        candidate_ids,
        lambda positions: type(
            "Graph",
            (),
            {"fully_relay_connected": positions[0] == candidates[0]},
        )(),
    )

    assert admitted == (
        ("start-0", "start-1", "start-2", "start-3"),
        ("start-0", "start-1", "start-2", "start-4"),
        ("start-0", "start-1", "start-3", "start-4"),
        ("start-0", "start-2", "start-3", "start-4"),
    )


def test_p0_full_qualification_requires_matching_all_active_audit_evidence() -> None:
    runner = _load_runner_module()
    payload = {
        "schema_version": "hm3d-p07-start-eligibility-audit-v1",
        "status": "P07_START_ELIGIBILITY_AUDIT_COMPLETE",
        "scene_id": "scene",
        "controller_id": "isaac-so3-feedback-v6",
        "transit_time_model_sha256": "t" * 64,
        "start_reset_manifest_sha256": "s" * 64,
        "initial_start_reset": {
            "selected_start_candidate_ids": ["start-0", "start-1", "start-2", "start-3"],
        },
        "first_pool": {"all_agents_active_candidate_exists": True},
    }
    payload["audit_record_sha256"] = runner.canonical_sha256(payload)

    selected = runner._validated_p0_start_eligibility_evidence(
        payload,
        scene_id="scene",
        start_reset_manifest_sha256="s" * 64,
        controller_id="isaac-so3-feedback-v6",
        transit_time_model_sha256="t" * 64,
        requested_candidate_ids=("start-0", "start-1", "start-2", "start-3"),
    )

    assert selected == ("start-0", "start-1", "start-2", "start-3")
    with pytest.raises(ValueError, match="all-active"):
        failing = dict(payload)
        failing["first_pool"] = {"all_agents_active_candidate_exists": False}
        failing.pop("audit_record_sha256")
        failing["audit_record_sha256"] = runner.canonical_sha256(failing)
        runner._validated_p0_start_eligibility_evidence(
            failing,
            scene_id="scene",
            start_reset_manifest_sha256="s" * 64,
            controller_id="isaac-so3-feedback-v6",
            transit_time_model_sha256="t" * 64,
            requested_candidate_ids=("start-0", "start-1", "start-2", "start-3"),
        )


def test_unrouteable_final_budget_uses_a_shared_physical_tail() -> None:
    runner = _load_runner_module()
    context = runner.PublicMethodContext(
        context_id="context",
        episode_id="episode",
        decision_id="budget_tail0",
        agent_features=tuple((f"uav{index}", (1.0, 1.0)) for index in range(4)),
        budget=(("time_remaining_s", 1.125),),
    )
    positions = tuple((float(index), 0.0, 1.0) for index in range(4))

    manifest = runner._budget_tail_manifest(
        context,
        positions,
        duration_s=1.125,
        observe_dwell_s=1.0,
    )

    assert manifest.candidate_id == "hm3d-public-budget-tail"
    assert manifest.source == "hm3d-public-budget-tail-v1"
    assert len(manifest.fragments) == 8
    for index in range(4):
        transit, observation = manifest.fragments[index * 2 : index * 2 + 2]
        assert transit.type_signature.fragment_type == "transit"
        assert transit.path == (positions[index], positions[index])
        assert transit.planned_end == pytest.approx(0.125)
        assert observation.type_signature.fragment_type == "observation"
        assert observation.path == (positions[index],)
        assert observation.planned_start == pytest.approx(0.125)
        assert observation.planned_end == pytest.approx(1.125)
    with pytest.raises(ValueError, match="frozen observation dwell"):
        runner._budget_tail_manifest(
            context,
            positions,
            duration_s=0.999,
            observe_dwell_s=1.0,
        )


def test_sub_dwell_final_budget_is_recorded_without_a_fake_receipt() -> None:
    runner = _load_runner_module()

    record = runner._unexecuted_budget_tail_record(
        duration_s=0.4833,
        observe_dwell_s=1.0,
    )

    assert record == {
        "manifest_hash": None,
        "elapsed_physics_s": 0.0,
        "unexecuted_remainder_s": pytest.approx(0.4833),
        "scheduled_completion_mode": "unexecuted_budget_remainder_below_observation_dwell",
        "execution": None,
    }
    with pytest.raises(ValueError, match="shorter than dwell"):
        runner._unexecuted_budget_tail_record(duration_s=1.0, observe_dwell_s=1.0)


def test_episode_mobility_summary_reports_realised_speed_distance_and_height_bands() -> None:
    runner = _load_runner_module()
    decisions = [
        {
            "candidate_reachability": {
                "vertical_opportunity": {
                    "exposed_upward_frontier_count": 2,
                    "exposed_downward_frontier_count": 1,
                    "selected_upward_agent_count": 1,
                    "selected_downward_agent_count": 0,
                    "completed_vertical_agent_count": 1,
                }
            },
            "execution_calibration": {
                "agents": [
                    {
                        "agent_id": "uav0",
                        "route_geometry": {"command_path_length_m": 2.0},
                        "realized_transit_path_length_m": 1.8,
                        "maximum_linear_speed_mps": 1.1,
                        "transit_attempted": True,
                        "transit_completed": True,
                        "controller_tracking_samples": [
                            {"post_step_position_m": [0.0, 0.0, 1.2]},
                            {"post_step_position_m": [0.0, 0.0, 2.2]},
                        ],
                    }
                ]
            },
        }
    ]

    summary = runner._episode_mobility_summary(decisions, ((0.0, 0.0, 1.0),))

    assert summary["realised_fleet_path_length_m"] == pytest.approx(1.8)
    assert summary["maximum_realised_speed_mps"] == pytest.approx(1.1)
    assert summary["transit_completion_fraction"] == pytest.approx(1.0)
    assert summary["exposed_vertical_frontier_count"] == 3
    assert summary["selected_vertical_agent_count"] == 1
    assert summary["completed_vertical_agent_count"] == 1
    assert summary["cross_height_band_agent_count"] == 1


def test_empty_public_observation_cooldown_blocks_only_the_immediate_retry() -> None:
    runner = _load_runner_module()
    cooldown = runner._PublicObservationCooldown()
    target = (3, -1, 5)

    cooldown.begin_decision(0)
    update = cooldown.observe_empty_targets(
        [target], decision_index=0, public_new_free_voxel_count=0
    )
    assert update["applied"] is True

    cooldown.begin_decision(1)
    assert cooldown.blocks(target, decision_index=1) is True
    audit = cooldown.audit(decision_index=1)
    assert audit["active_target_voxel_keys"] == [[3, -1, 5]]
    assert audit["filtered_viewpoint_count"] == 1

    cooldown.begin_decision(2)
    assert cooldown.blocks(target, decision_index=2) is False


def test_stationarity_supervision_rejects_a_completed_micro_exploration() -> None:
    runner = _load_runner_module()
    context = runner.PublicMethodContext(
        context_id="stationarity",
        episode_id="stationarity-episode",
        decision_id="stationarity-decision",
        agent_features=(("uav0", (1.0,)),),
    )
    fragment = runner.FragmentInstance(
        instance_fragment_id="stationarity-transit",
        type_signature=runner.FragmentTypeSignature(
            "transit", (("assignment_role", "explore"), ("hold_reason", ""))
        ),
        episode_id=context.episode_id,
        decision_id=context.decision_id,
        agent_id="uav0",
        planned_start=0.0,
        planned_end=1.0,
        path=((0.0, 0.0, 1.0), (0.5, 0.0, 1.0)),
        pose_mode="unit",
    )
    manifest = runner.CandidateFragmentManifest(
        candidate_id="stationarity-candidate",
        context_hash=context.digest,
        fragments=(fragment,),
        planned_descriptor=(0.0, 0.0, 0.0),
        feasible=True,
        quality_hint=1.0,
        cost_hint=1.0,
        source="unit",
    )
    audit = runner._decision_stationarity_supervision(
        manifest,
        {
            "execution_elapsed_physics_s": 2.0,
            "agents": [
                {
                    "agent_id": "uav0",
                    "route_geometry": {"command_path_length_m": 0.5},
                    "realized_transit_path_length_m": 0.02,
                    "transit_completed": True,
                    "transit_completed_at_s": 0.5,
                    "observation_started_at_s": 0.5,
                    "observation_completed_at_s": 1.5,
                }
            ],
        },
    )

    assert audit["status"] == "STATIONARITY_SUPERVISION_NOT_ADMITTED"
    assert audit["violations"] == ["uav0:subthreshold_realised_exploration"]
    assert audit["synchronization_wait_agent_seconds"] == pytest.approx(0.5)


def test_stationarity_supervision_accepts_a_completed_receipt_backtrack() -> None:
    runner = _load_runner_module()
    context = runner.PublicMethodContext(
        context_id="stationarity-backtrack",
        episode_id="stationarity-backtrack-episode",
        decision_id="stationarity-backtrack-decision",
        agent_features=(("uav1", (1.0,)),),
    )
    fragment = runner.FragmentInstance(
        instance_fragment_id="stationarity-backtrack-transit",
        type_signature=runner.FragmentTypeSignature(
            "transit", (("assignment_role", "backtrack"), ("hold_reason", ""))
        ),
        episode_id=context.episode_id,
        decision_id=context.decision_id,
        agent_id="uav1",
        planned_start=0.0,
        planned_end=1.0,
        path=((0.6, 0.0, 1.0), (0.0, 0.0, 1.0)),
        pose_mode="unit",
    )
    manifest = runner.CandidateFragmentManifest(
        candidate_id="stationarity-backtrack-candidate",
        context_hash=context.digest,
        fragments=(fragment,),
        planned_descriptor=(0.0, 0.0, 0.0),
        feasible=True,
        quality_hint=0.0,
        cost_hint=1.0,
        source="unit",
    )

    audit = runner._decision_stationarity_supervision(
        manifest,
        {
            "execution_elapsed_physics_s": 2.0,
            "agents": [
                {
                    "agent_id": "uav1",
                    "route_geometry": {"command_path_length_m": 0.6},
                    "realized_transit_path_length_m": 0.55,
                    "transit_completed": True,
                    "transit_completed_at_s": 0.8,
                    "observation_started_at_s": 0.8,
                    "observation_completed_at_s": 1.8,
                }
            ],
        },
    )

    assert audit["status"] == "STATIONARITY_SUPERVISION_ADMITTED"
    assert audit["violations"] == []
    assert audit["agents"][0]["meaningful_realised_backtrack"] is True


def test_relative_height_bands_ignore_small_controller_drift() -> None:
    runner = _load_runner_module()

    assert runner._relative_height_band(-0.04, 1.0) == 0
    assert runner._relative_height_band(0.49, 1.0) == 0
    assert runner._relative_height_band(0.51, 1.0) == 1
    assert runner._relative_height_band(-0.51, 1.0) == -1


def test_vertical_completion_uses_realised_not_only_commanded_displacement() -> None:
    runner = _load_runner_module()
    frontier = runner.PublicFrontier("frontier-up", (0.0, 0.0, 1.0), 1.0, 0.0, "uav0")
    execution = {
        "agents": [
            {
                "agent_id": "uav0",
                "command_path_m": [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
                "controller_tracking_samples": [
                    {"post_step_position_m": [0.0, 0.0, 0.0]},
                    {"post_step_position_m": [0.0, 0.0, 0.2]},
                ],
                "transit_completed": True,
            }
        ]
    }

    summary = runner._vertical_opportunity_summary([frontier], [(0.0, 0.0, 0.0)], execution)

    assert summary["selected_upward_agent_count"] == 1
    assert summary["completed_vertical_agent_count"] == 0
    assert summary["maximum_realised_upward_displacement_m"] == pytest.approx(0.2)


def test_candidate_role_summary_exposes_holds_in_the_shared_pool() -> None:
    runner = _load_runner_module()
    fragments = tuple(
        runner.FragmentInstance(
            instance_fragment_id=f"fragment-{agent_id}",
            type_signature=runner.FragmentTypeSignature(
                "transit",
                (
                    ("assignment_role", role),
                    ("viewpoint_kind", "observation" if role == "explore" else "hold"),
                    ("hold_reason", "" if role == "explore" else "no_reachable_viewpoint"),
                ),
            ),
            episode_id="episode",
            decision_id="decision",
            agent_id=agent_id,
            planned_start=0.0,
            planned_end=1.0,
            path=((0.0, 0.0, 0.0), (0.1, 0.0, 0.0)),
            pose_mode="unit",
        )
        for agent_id, role in (("uav0", "explore"), ("uav1", "hold"))
    )
    candidate = runner.CandidateFragmentManifest(
        candidate_id="candidate",
        context_hash="a" * 64,
        fragments=fragments,
        planned_descriptor=(0.0, 0.0, 0.0),
        feasible=True,
        quality_hint=2.0,
        cost_hint=1.0,
        source="unit",
    )

    rows = runner._candidate_role_summary(
        [candidate], selected_manifest_hash=candidate.manifest_hash
    )

    assert len(rows) == 1
    row = rows[0]
    assert {
        key: row[key]
        for key in (
            "candidate_id",
            "feasible",
            "selected",
            "moving_explorer_count",
            "backtrack_count",
            "backtrack_agent_ids",
            "moving_agent_count",
            "hold_count",
            "hold_agent_ids",
            "hold_reasons_by_agent",
            "viewpoint_kinds_by_agent",
            "quality_hint",
            "cost_hint",
        )
    } == {
        "candidate_id": "candidate",
        "feasible": True,
        "selected": True,
        "moving_explorer_count": 1,
        "backtrack_count": 0,
        "backtrack_agent_ids": [],
        "moving_agent_count": 1,
        "hold_count": 1,
        "hold_agent_ids": ["uav1"],
        "hold_reasons_by_agent": {"uav1": "no_reachable_viewpoint"},
        "viewpoint_kinds_by_agent": {"uav0": "observation", "uav1": "hold"},
        "quality_hint": 2.0,
        "cost_hint": 1.0,
    }
    assert row["planned_path_length_m_by_agent"] == {"uav0": 0.1, "uav1": 0.1}
    assert row["team_planned_path_length_m"] == pytest.approx(0.2)
    assert row["expected_public_gain_proxy_by_agent"] == {"uav0": 0.0, "uav1": 0.0}
    assert row["team_expected_public_gain_proxy"] == pytest.approx(0.0)
    assert row["task_reservation_match_by_agent"] == {"uav0": False, "uav1": False}
    assert row["task_reservation_heading_alignment_by_agent"] == {"uav0": 0.0, "uav1": 0.0}
    assert row["task_reservation_switch_cost_by_agent"] == {"uav0": 0.0, "uav1": 0.0}
    assert row["task_reservation_switch_cost_total"] == pytest.approx(0.0)
    assert row["predicted_physical_makespan_s"] == pytest.approx(0.0)


def test_joint_guard_rejects_team_separation_before_building_relay_graph() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    guard_start = source.index("        def _joint_guard(")
    guard_end = source.index("        def joint_guard(", guard_start)
    guard_source = source[guard_start:guard_end]

    assert guard_source.index("assess_synchronized_separation(") < guard_source.index(
        "cf2x._initial_relay_graph("
    )
    assert guard_source.index("assess_route_tube_separation(") < guard_source.index(
        "cf2x._initial_relay_graph("
    )
    assert 'return "synchronized_fleet_separation"' in guard_source
    assert 'return "route_tube_separation"' in guard_source
    assert '"separation_assessment": assessment.to_public_dict()' in guard_source
    assert '"route_tube_assessment": route_tube_assessment.to_public_dict()' in guard_source


def test_joint_guard_has_a_narrow_audited_collision_envelope_recovery_path() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    guard_start = source.index("        def _joint_guard(")
    guard_end = source.index("        def joint_guard(", guard_start)
    guard_source = source[guard_start:guard_end]

    assert "assess_collision_avoidance_recovery(" in guard_source
    assert "cf2x.PLANNED_INTER_AGENT_ENDPOINT_SEPARATION_M" in guard_source
    assert "cf2x.WAYPOINT_SETTLE_SPEED_MPS" in guard_source
    assert "current_boundary_linear_speeds_mps" in guard_source
    assert 'return "planned_endpoint_separation_margin"' in guard_source
    assert 'return "malformed_collision_avoidance_recovery_metadata"' in guard_source
    assert 'return "collision_avoidance_recovery_rejected"' in guard_source


def test_recovery_execution_is_excluded_from_exploration_belief_qd_and_fragment_reuse() -> None:
    source = RUNNER.read_text(encoding="utf-8")

    assert "replay_exclusion_reason=(" in source
    assert '"COLLISION_AVOIDANCE_RECOVERY"' in source
    assert "integrate_into_belief=not selected_is_collision_avoidance_recovery" in source
    assert "AdmissionDecision(" in source
    assert '"metric_auc_contribution"' in source
    assert "0.0 if selected_is_collision_avoidance_recovery" in source


def test_public_frontier_selection_uses_interior_viewpoints_and_public_free_paths() -> None:
    source = RUNNER.read_text(encoding="utf-8")

    assert "FRONTIER_OBSERVATION_STANDOFF_M = 1.5" in source
    assert "def _known_free_observation_points(" in source
    assert "def _public_free_space_path(" in source
    assert 'reason="no_public_free_path"' in source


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
        RUNNER.parents[1] / "src" / "aerocity_method" / "runtime" / "hm3d_cf2x_execution.py"
    ).read_text(encoding="utf-8")

    assert "hit = _first_static_scene_hit(" in execution_source
    assert "endpoint_margin_m=0.0" in execution_source
    assert (
        "hit = self.scene_query.raycast_closest(position, direction, 20.0)" not in execution_source
    )


def test_online_p07_loads_the_calibrated_observation_dwell(tmp_path: Path) -> None:
    runner = _load_runner_module()
    path = tmp_path / "timing.json"
    path.write_text(
        '{"schema_version":"hm3d-cf2x-transit-timing-calibration-v4",'
        '"status":"CALIBRATION_PASS","time_model":{'
        '"schema_version":"hm3d-kinematic-transit-timing-v4",'
        '"calibration_id":"unit","cruise_speed_mps":0.5,'
        '"max_accel_mps2":0.4,"terminal_tracking_margin_s":0.2,'
        '"intermediate_waypoint_settle_margin_s":0.1,'
        '"calibrated_max_segment_count":2,"uncovered_segment_reserve_s":1.0},'
        '"calibrated_max_segment_count":2,"uncovered_segment_reserve_s":1.0,'
        '"observation_dwell_s":1.25}',
        encoding="utf-8",
    )

    _, observation_dwell_s = runner._load_transit_timing_contract(path)

    assert observation_dwell_s == 1.25


def test_online_p07_rejects_unpassed_transit_timing_calibration(tmp_path: Path) -> None:
    runner = _load_runner_module()
    path = tmp_path / "timing.json"
    path.write_text(
        '{"schema_version":"hm3d-cf2x-transit-timing-calibration-v2",'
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
                "schema_version": "hm3d-cf2x-transit-timing-calibration-v4",
                "status": "CALIBRATION_PASS",
                "time_model": {
                    "schema_version": "hm3d-kinematic-transit-timing-v4",
                    "calibration_id": "unit",
                    "cruise_speed_mps": 0.5,
                    "max_accel_mps2": 0.4,
                    "terminal_tracking_margin_s": 0.2,
                    "intermediate_waypoint_settle_margin_s": 0.1,
                    "calibrated_max_segment_count": 2,
                    "uncovered_segment_reserve_s": 1.0,
                },
                "calibrated_max_segment_count": 2,
                "uncovered_segment_reserve_s": 1.0,
                "observation_dwell_s": 1.0,
                "execution_profile": calibrated,
                "execution_profile_sha256": runner.canonical_sha256(calibrated),
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="fleet_size"):
        runner._load_transit_timing_contract(path, expected_execution_profile=expected)


def test_online_p07_matches_calibration_abi_but_rejects_a_different_controller(
    tmp_path: Path,
) -> None:
    runner = _load_runner_module()
    cf2x_path = tmp_path / "cf2x.usd"
    cf2x_path.write_text("unit-cf2x", encoding="utf-8")
    mellinger_profile = runner._current_transit_execution_profile(
        cf2x_usd_path=cf2x_path,
        fleet_size=4,
        physics_dt_s=1.0 / 120.0,
        arrival_tolerance_m=0.1,
        receipt_time_tolerance_s=0.25,
        controller_id=BITCRAZE_MELLINGER_CONTROLLER_ID,
    )
    path = tmp_path / "mellinger-timing.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": "hm3d-cf2x-transit-timing-calibration-v4",
                "status": "CALIBRATION_PASS",
                "time_model": {
                    "schema_version": "hm3d-kinematic-transit-timing-v4",
                    "calibration_id": "unit-mellinger",
                    "cruise_speed_mps": 0.5,
                    "max_accel_mps2": 0.4,
                    "terminal_tracking_margin_s": 0.2,
                    "intermediate_waypoint_settle_margin_s": 0.1,
                    "calibrated_max_segment_count": 2,
                    "uncovered_segment_reserve_s": 1.0,
                },
                "calibrated_max_segment_count": 2,
                "uncovered_segment_reserve_s": 1.0,
                "observation_dwell_s": 1.0,
                "execution_profile": mellinger_profile,
                "execution_profile_sha256": runner.canonical_sha256(mellinger_profile),
            }
        ),
        encoding="utf-8",
    )

    runner._load_transit_timing_contract(path, expected_execution_profile=mellinger_profile)
    v6_profile = runner._current_transit_execution_profile(
        cf2x_usd_path=cf2x_path,
        fleet_size=4,
        physics_dt_s=1.0 / 120.0,
        arrival_tolerance_m=0.1,
        receipt_time_tolerance_s=0.25,
        controller_id=CF2X_DEFAULT_CONTROLLER_ID,
    )
    with pytest.raises(ValueError, match="controller_tracking"):
        runner._load_transit_timing_contract(path, expected_execution_profile=v6_profile)


def test_online_p07_uses_connected_reset_but_allows_audited_runtime_disconnection() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert "def _select_connected_initial_positions(" in source
    assert "public initial-position source has no relay-connected fleet reset" in source
    assert "initial_public_relay_graph" in source
    assert 'parser.add_argument("--start-reset-json", required=True, type=Path)' in source
    assert "P07 requires a dedicated start-reset manifest, never P04 calibration views" in source
    assert '"initial_start_reset": initial_start_reset_witness' in source
    assert "P07 CF2X reset does not match the pre-registered shared start poses" in source
    assert 'else "final_relay_disconnected"' in source
    assert 'return "final_relay_disconnected"' not in source
    assert '"communication_warning": (' in source
    assert '"joint_guard_records": joint_guard_records' in source
    assert '"selected_joint_safety": selected_joint_safety' in source
    assert '"completed_decision_count": len(decisions)' in source


def test_undelivered_range_updates_cannot_enter_the_shared_belief() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert "undelivered range-map updates cannot enter the shared belief" in source
    assert "communication_audit=bootstrap_communication_audit" in source
    assert "communication_audit=round_communication_audit" in source


def test_public_frontiers_are_team_shared_not_required_per_source_agent() -> None:
    source = RUNNER.read_text(encoding="utf-8")

    assert "too few reachable interior observation viewpoints" in source
    assert "no_public_free_path" in source
    assert "if len(candidates) < len(positions):" in source
    assert "extract_frontier_clusters" in source


def test_public_frontier_view_set_is_bounded_per_agent() -> None:
    runner = _load_runner_module()
    belief = SparseVoxelBelief("scene0", "uav0", 0.25)
    # The production generator requires multiple received-free voxels in a
    # 0.50 m support window. Build an actual 3-D interior rather than a sheet.
    for x_index in range(-2, 14):
        for y_index in range(-2, 4):
            for z_index in range(-10, 11):
                belief.set_state((x_index, y_index, z_index), FREE)

    rows = runner._public_frontiers_from_belief(
        ((0.125, 0.125, 0.125), (2.125, 0.125, 0.125)),
        belief,
        decision_index=0,
        maximum_step_m=3.0,
        maximum_frontiers_per_agent=3,
    )

    assert 2 <= len(rows) <= 6
    starts = {"uav0": (0.125, 0.125, 0.125), "uav1": (2.125, 0.125, 0.125)}
    assert all(
        runner._public_free_space_path(
            belief,
            starts[row.source_agent_id],
            row.position_m,
            maximum_path_length_m=3.0,
        )
        is not None
        for row in rows
    )


def test_public_frontier_deduplication_never_rounds_past_the_time_budget() -> None:
    runner = _load_runner_module()
    belief = SparseVoxelBelief("scene0", "team", 0.25)
    for x_index in range(-2, 14):
        for y_index in range(-2, 4):
            for z_index in range(-10, 11):
                belief.set_state((x_index, y_index, z_index), FREE)
    start = (0.125, 0.125, 0.125)
    maximum_step_m = 3.0

    rows = runner._public_frontiers_from_belief(
        (start,),
        belief,
        decision_index=6,
        maximum_step_m=maximum_step_m,
        maximum_frontiers_per_agent=3,
    )

    assert rows
    assert all(
        runner._public_free_space_path(
            belief,
            start,
            row.position_m,
            maximum_path_length_m=maximum_step_m,
        )
        is not None
        for row in rows
    )


def test_per_agent_edge_diagnostics_distinguish_time_path_and_anchor_failures() -> None:
    runner = _load_runner_module()
    context = runner.PublicMethodContext(
        context_id="edge-diagnostics",
        episode_id="edge-diagnostics-episode",
        decision_id="edge-diagnostics-decision",
        agent_features=(("uav0", (1.0,)), ("uav1", (1.0,))),
        budget=(("time_remaining_s", 10.0),),
    )
    state = runner.PublicSearchState(
        context=context,
        agents=(
            runner.PublicAgentPose("uav0", (0.125, 0.125, 0.125), 1.0, 1),
            runner.PublicAgentPose("uav1", (4.125, 0.125, 0.125), 1.0, 1),
        ),
        frontiers=(
            runner.PublicFrontier("near", (1.125, 0.125, 0.125), 1.0, 0.0),
            runner.PublicFrontier("far", (9.125, 0.125, 0.125), 1.0, 0.0),
        ),
        decision_start_s=0.0,
        decision_duration_s=3.0,
        transit_timing_model=runner.ConservativeTransitTimingModel("edge-test", 1.0, 10.0, 0.0),
        observe_dwell_s=0.5,
    )
    belief = SparseVoxelBelief("scene0", "team", 0.25)
    belief.set_state((0, 0, 0), FREE)
    records = [
        {
            "agent_id": "uav0",
            "cache_hit": False,
            "requested_path_m": ((0.125, 0.125, 0.125), (1.125, 0.125, 0.125)),
            "guarded_path_m": ((0.125, 0.125, 0.125), (1.125, 0.125, 0.125)),
            "legal": True,
            "reason": None,
        },
        {
            "agent_id": "uav1",
            "cache_hit": False,
            "requested_path_m": ((4.125, 0.125, 0.125), (1.125, 0.125, 0.125)),
            "guarded_path_m": ((4.125, 0.125, 0.125), (1.125, 0.125, 0.125)),
            "legal": False,
            "reason": "no_public_free_path",
        },
    ]

    rows = {
        row["agent_id"]: row
        for row in runner._per_agent_candidate_edge_diagnostics(state, belief, records)
    }

    assert rows["uav0"]["public_free_start_anchor_present"] is True
    assert rows["uav0"]["legal_frontier_edge_count"] == 1
    assert rows["uav0"]["guard_legal_frontier_edge_count"] == 1
    assert rows["uav0"]["meaningful_guard_legal_exploration_edge_count"] == 1
    assert rows["uav0"]["non_alias_guard_legal_exploration_edge_count"] == 1
    assert rows["uav0"]["endpoint_alias_rejected_edge_count"] == 0
    assert rows["uav0"]["legacy_subhalfmetre_guard_legal_exploration_edge_count"] == 0
    assert rows["uav0"]["nearest_legal_frontier_id"] == "near"
    assert rows["uav1"]["public_free_start_anchor_present"] is False
    assert rows["uav1"]["legal_frontier_edge_count"] == 0
    assert rows["uav1"]["route_guard_reason_counts"] == {"no_public_free_path": 1}
    assert rows["uav1"]["public_route_status_counts"] == {"not_applicable": 1}
    assert rows["uav1"]["time_lower_bound_rejected_edge_count"] == 2


def test_per_agent_edge_diagnostics_distinguish_short_non_alias_progress_from_endpoint_alias():
    runner = _load_runner_module()
    context = runner.PublicMethodContext(
        context_id="micro-edge-diagnostics",
        episode_id="micro-edge-episode",
        decision_id="micro-edge-decision",
        agent_features=(("uav0", (1.0,)),),
        budget=(("time_remaining_s", 10.0),),
    )
    state = runner.PublicSearchState(
        context=context,
        agents=(runner.PublicAgentPose("uav0", (0.125, 0.125, 0.125), 1.0, 1),),
        frontiers=(
            runner.PublicFrontier("micro", (0.375, 0.125, 0.125), 1.0, 0.0),
        ),
        decision_start_s=0.0,
        decision_duration_s=3.0,
        transit_timing_model=runner.ConservativeTransitTimingModel("micro-edge", 1.0, 10.0, 0.0),
        observe_dwell_s=0.5,
    )
    belief = SparseVoxelBelief("scene0", "team", 0.25)
    belief.set_state((0, 0, 0), FREE)
    records = [
        {
            "agent_id": "uav0",
            "cache_hit": False,
            "requested_path_m": ((0.125, 0.125, 0.125), (0.375, 0.125, 0.125)),
            "guarded_path_m": ((0.125, 0.125, 0.125), (0.375, 0.125, 0.125)),
            "legal": True,
            "reason": None,
        }
    ]

    row = runner._per_agent_candidate_edge_diagnostics(state, belief, records)[0]

    assert row["guard_legal_frontier_edge_count"] == 1
    assert row["meaningful_guard_legal_exploration_edge_count"] == 0
    assert row["non_alias_guard_legal_exploration_edge_count"] == 1
    assert row["endpoint_alias_rejected_edge_count"] == 0
    assert row["legacy_subhalfmetre_guard_legal_exploration_edge_count"] == 1
    assert row["nearest_guard_legal_path_length_m"] == pytest.approx(0.25)
    assert row["nearest_meaningful_guard_legal_frontier_id"] is None


def test_candidate_route_opportunity_catalog_reports_longest_nonreverse_without_selection():
    runner = _load_runner_module()
    context = runner.PublicMethodContext(
        context_id="route-catalog-context",
        episode_id="route-catalog-episode",
        decision_id="route-catalog-decision",
        agent_features=(("uav0", (1.0,)),),
        budget=(("time_remaining_s", 10.0),),
    )
    reservation = runner.PublicTaskReservation.from_completed_public_exploration_transit(
        agent_id="uav0",
        source_decision_id="prior-decision",
        source_manifest_hash="0" * 64,
        source_transit_receipt_sha256="1" * 64,
        public_path_m=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
    )
    state = runner.PublicSearchState(
        context=context,
        agents=(runner.PublicAgentPose("uav0", (1.0, 0.0, 0.0), 1.0, 1),),
        frontiers=(
            runner.PublicFrontier("forward", (1.75, 0.0, 0.0), 1.0, 0.0),
            runner.PublicFrontier("reverse", (-0.25, 0.0, 0.0), 1.0, 0.0),
        ),
        decision_start_s=0.0,
        decision_duration_s=10.0,
        transit_timing_model=runner.ConservativeTransitTimingModel(
            "route-catalog", 1.0, 10.0, 0.0
        ),
        observe_dwell_s=0.1,
        task_reservations=(reservation,),
    )
    records = [
        {
                "agent_id": "uav0",
                "cache_hit": True,
                "public_access_frontier_id": "forward",
                "requested_path_m": ((1.0, 0.0, 0.0), (1.75, 0.0, 0.0)),
                "guarded_path_m": ((1.0, 0.0, 0.0), (1.75, 0.0, 0.0)),
            "legal": True,
            "reason": "",
            "public_route_status": "revalidated_public_access_plan",
        },
        {
                "agent_id": "uav0",
                "cache_hit": False,
                "public_access_frontier_id": "reverse",
                "requested_path_m": ((1.0, 0.0, 0.0), (-0.25, 0.0, 0.0)),
                "guarded_path_m": ((1.0, 0.0, 0.0), (-0.25, 0.0, 0.0)),
            "legal": True,
            "reason": "",
            "public_route_status": "revalidated_public_access_plan",
        },
    ]

    catalog = runner._candidate_route_opportunity_catalog(state, records, ())

    summary = catalog["agents"][0]["summary"]
    assert summary["individual_exploration_edge_count"] == 2
    assert summary["individual_reserved_task_edge_count"] == 1
    assert summary["longest_individual_exploration_edge"]["frontier_id"] == "reverse"
    assert summary["longest_individual_reserved_task_edge"]["frontier_id"] == "forward"
    assert summary["selected_edge"] is None
    forward_row = next(
        row for row in catalog["agents"][0]["frontier_edges"]
        if row["frontier_id"] == "forward"
    )
    assert forward_row["route_guard_cache_hit"] is True
    assert len(catalog["catalog_sha256"]) == 64


def test_public_endpoint_alias_tolerance_matches_cf2x_settle_contract() -> None:
    runner = _load_runner_module()

    assert runner.PUBLIC_ENDPOINT_ALIAS_TOLERANCE_M == pytest.approx(
        runner.cf2x.WAYPOINT_SETTLE_POSITION_TOLERANCE_M
    )


def test_receipt_backtrack_frontier_preserves_only_a_completed_owned_route() -> None:
    runner = _load_runner_module()
    route = runner._ReceiptBacktrackRoute(
        route_id="decision0-uav1-0123456789ab",
        agent_id="uav1",
        source_decision_id="decision0",
        source_manifest_hash="a" * 64,
        source_transit_receipt_sha256="b" * 64,
        source_minimum_static_mesh_clearance_m=0.52,
        source_static_clearance_contract_required_m=0.40,
        path_m=((0.0, 0.0, 1.0), (0.6, 0.0, 1.0)),
    )

    result = runner._receipt_backtrack_frontier(
        current_position_m=(0.61, 0.0, 1.0),
        route=route,
        arrival_tolerance_m=0.1,
        occupied_endpoints_m=(),
    )

    assert result is not None
    frontier, reverse_path = result
    assert frontier.task_kind == "backtrack"
    assert frontier.exclusive_agent_id == "uav1"
    assert frontier.information_gain == 0.0
    assert reverse_path == ((0.61, 0.0, 1.0), (0.0, 0.0, 1.0))
    clearance = runner._receipt_backtrack_clearance_reuse_audit(
        current_position_m=(0.61, 0.0, 1.0),
        route=route,
        requested_path_m=reverse_path,
    )
    assert clearance["admitted"] is True
    assert clearance["source_clearance_slack_m"] == pytest.approx(0.12)
    insufficient_clearance = runner._receipt_backtrack_clearance_reuse_audit(
        current_position_m=(0.75, 0.0, 1.0),
        route=route,
        requested_path_m=((0.75, 0.0, 1.0), (0.0, 0.0, 1.0)),
    )
    assert insufficient_clearance["admitted"] is False
    assert insufficient_clearance["reason"] == "endpoint_offset_exceeds_source_clearance_slack"
    assert runner._receipt_backtrack_frontier(
        current_position_m=(0.3, 0.0, 1.0),
        route=route,
        arrival_tolerance_m=0.1,
        occupied_endpoints_m=(),
    ) is None
    assert runner._receipt_backtrack_frontier(
        current_position_m=(0.61, 0.0, 1.0),
        route=route,
        arrival_tolerance_m=0.1,
        occupied_endpoints_m=((0.0, 0.0, 1.0),),
    ) is None


def test_route_guard_record_retains_per_stage_exact_clearance_minima() -> None:
    runner = _load_runner_module()
    start = (0.0, 0.0, 0.0)
    end = (1.0, 0.0, 0.0)
    guarded = runner.GuardedPath(
        legal=False,
        path_m=(start, end),
        reason="insufficient_continuous_collision_clearance",
    )
    record = runner._route_guard_record(
        agent_id="uav3",
        requested_path_m=(start, end),
        guarded=guarded,
        events=[
            {
                "event_type": "static_clearance_rejection",
                "stage": "endpoint",
                "required_clearance_m": 0.4,
                "minimum_static_mesh_clearance_m": 0.36,
                "minimum_clearance_position_m": (1.0, 0.0, 0.0),
            },
            {
                "event_type": "static_clearance_rejection",
                "stage": "endpoint",
                "required_clearance_m": 0.4,
                "minimum_static_mesh_clearance_m": 0.31,
                "minimum_clearance_position_m": (0.8, 0.0, 0.0),
            },
            {
                "event_type": "static_clearance_rejection",
                "stage": "interior",
                "required_clearance_m": 0.45,
                "minimum_static_mesh_clearance_m": 0.28,
                "minimum_clearance_position_m": (0.5, 0.0, 0.0),
            },
        ],
    )

    assert record["clearance_rejection_stage_counts"] == {"endpoint": 2, "interior": 1}
    assert record["clearance_rejections_by_stage"] == {
        "endpoint": {
            "rejection_count": 2,
            "required_clearance_m": 0.4,
            "minimum_static_mesh_clearance_m": 0.31,
            "minimum_clearance_position_m": (0.8, 0.0, 0.0),
        },
        "interior": {
            "rejection_count": 1,
            "required_clearance_m": 0.45,
            "minimum_static_mesh_clearance_m": 0.28,
            "minimum_clearance_position_m": (0.5, 0.0, 0.0),
        },
    }


def test_public_free_path_result_distinguishes_horizon_from_disconnected_map() -> None:
    runner = _load_runner_module()
    belief = SparseVoxelBelief("scene0", "team", 0.25)
    for key in ((0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0), (8, 0, 0)):
        belief.set_state(key, FREE)

    bounded = runner._public_free_space_path_result(
        belief,
        (0.125, 0.125, 0.125),
        (0.875, 0.125, 0.125),
        maximum_path_length_m=0.5,
    )
    disconnected = runner._public_free_space_path_result(
        belief,
        (0.125, 0.125, 0.125),
        (2.125, 0.125, 0.125),
        maximum_path_length_m=4.0,
    )

    assert bounded.path_m is None
    assert bounded.status == "path_exceeds_step_budget"
    assert disconnected.path_m is None
    assert disconnected.status == "public_free_component_disconnected"


def test_public_free_reachability_cache_preserves_path_result_semantics() -> None:
    """The cache only avoids repeated diagnostic floods; route outcomes stay exact."""

    runner = _load_runner_module()

    def paired_result(
        belief: SparseVoxelBelief,
        start: tuple[float, float, float],
        goal: tuple[float, float, float],
        **kwargs: float,
    ) -> None:
        uncached = runner._public_free_space_path_result(belief, start, goal, **kwargs)
        cached = runner._public_free_space_path_result(
            belief,
            start,
            goal,
            reachability_cache=runner._PublicFreeReachabilityCache(belief),
            **kwargs,
        )
        assert cached == uncached

    start = (0.125, 0.125, 0.125)
    chain_belief = SparseVoxelBelief("scene0", "team", 0.25)
    for key in ((0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0)):
        chain_belief.set_state(key, FREE)
    paired_result(chain_belief, start, (0.875, 0.125, 0.125), maximum_path_length_m=2.0)
    paired_result(chain_belief, start, (0.875, 0.125, 0.125), maximum_path_length_m=0.5)

    disconnected_belief = SparseVoxelBelief("scene0", "team", 0.25)
    for key in ((0, 0, 0), (1, 0, 0), (8, 0, 0)):
        disconnected_belief.set_state(key, FREE)
    paired_result(
        disconnected_belief,
        start,
        (2.125, 0.125, 0.125),
        maximum_path_length_m=4.0,
    )

    unsupported_belief = SparseVoxelBelief("scene0", "team", 0.25)
    for key in ((0, 0, 0), (1, 0, 0)):
        unsupported_belief.set_state(key, FREE)
    paired_result(
        unsupported_belief,
        start,
        (0.375, 0.125, 0.125),
        maximum_path_length_m=1.0,
        minimum_received_free_support_m=0.25,
    )


def test_public_free_reachability_cache_avoids_repeated_component_floods(monkeypatch) -> None:
    """Many disconnected targets must not each rescan the same source component."""

    runner = _load_runner_module()
    belief = SparseVoxelBelief("scene0", "team", 0.25)
    for x_index in range(33):
        belief.set_state((x_index, 0, 0), FREE)
    belief.set_state((48, 0, 0), FREE)
    belief.set_state((58, 0, 0), FREE)
    cache = runner._PublicFreeReachabilityCache(belief)
    original_neighbors_26 = runner.neighbors_26
    neighbor_call_count = 0

    def counted_neighbors_26(key):
        nonlocal neighbor_call_count
        neighbor_call_count += 1
        return original_neighbors_26(key)

    monkeypatch.setattr(runner, "neighbors_26", counted_neighbors_26)
    start = (0.125, 0.125, 0.125)
    first = runner._public_free_space_path_result(
        belief,
        start,
        (12.125, 0.125, 0.125),
        maximum_path_length_m=0.25,
        reachability_cache=cache,
    )
    calls_after_first = neighbor_call_count
    second = runner._public_free_space_path_result(
        belief,
        start,
        (14.625, 0.125, 0.125),
        maximum_path_length_m=0.25,
        reachability_cache=cache,
    )

    assert first.status == "public_free_component_disconnected"
    assert second.status == "public_free_component_disconnected"
    assert neighbor_call_count - calls_after_first == 1
    assert cache.audit()["component_flood_count"] == 1
    assert cache.audit()["component_cache_free_voxel_count"] == 33
    assert cache.audit()["component_cached_disconnected_rejections"] == 1


def test_public_free_path_follows_a_diagonal_received_free_ray() -> None:
    """A received diagonal corridor must reach the common static route guard."""

    runner = _load_runner_module()
    belief = SparseVoxelBelief("scene0", "uav0", 0.25)
    start = (0.125, 0.125, 0.125)
    goal = (1.125, 1.125, 1.125)
    assert belief.integrate_ray(
        PublicRangeRayReceipt("diagonal-free", "uav0", 1.0, start, goal, False)
    )

    result = runner._public_free_space_path_result(
        belief,
        start,
        goal,
        maximum_path_length_m=2.0,
    )

    assert result.status == "admitted"
    assert result.path_m == (start, goal)


def test_public_free_path_requires_received_interior_support_when_requested() -> None:
    runner = _load_runner_module()
    belief = SparseVoxelBelief("scene0", "team", 0.25)
    start = (0.125, 0.125, 0.125)
    goal = (0.375, 0.125, 0.125)
    belief.set_state((0, 0, 0), FREE)
    belief.set_state((1, 0, 0), FREE)

    unsupported = runner._public_free_space_path_result(
        belief,
        start,
        goal,
        maximum_path_length_m=1.0,
        minimum_received_free_support_m=0.25,
    )

    assert unsupported.path_m is None
    assert unsupported.status == "public_free_interior_support_missing"

    for neighbor in ((1, 0, 0), (0, 0, 0), (2, 0, 0), (1, -1, 0), (1, 1, 0), (1, 0, -1), (1, 0, 1)):
        belief.set_state(neighbor, FREE)
    supported = runner._public_free_space_path_result(
        belief,
        start,
        goal,
        maximum_path_length_m=1.0,
        minimum_received_free_support_m=0.25,
    )

    assert supported.status == "admitted"
    assert supported.path_m == (start, goal)


def test_observation_viewpoints_prefer_multiaxis_received_free_support() -> None:
    runner = _load_runner_module()
    belief = SparseVoxelBelief("scene0", "team", 0.25)
    frontier_point = (10.125, 0.125, 0.125)
    weak_key = (34, 0, 0)
    robust_key = (34, 3, 0)

    # The nominal standoff is only supported along one received-free line.
    for key in ((33, 0, 0), weak_key, (35, 0, 0)):
        belief.set_state(key, FREE)
    # This alternative is farther from the nominal standoff but has free
    # evidence on both signs of all three axes.
    for key in (
        robust_key,
        (33, 3, 0),
        (35, 3, 0),
        (34, 2, 0),
        (34, 4, 0),
        (34, 3, -1),
        (34, 3, 1),
    ):
        belief.set_state(key, FREE)

    points = runner._known_free_observation_points(
        belief,
        frontier_point_m=frontier_point,
        outward_normal=(1.0, 0.0, 0.0),
        minimum_received_free_support_m=0.3,
    )

    assert points[0] == belief.voxel_center(robust_key)
    assert belief.voxel_center(weak_key) in points


def test_supported_public_route_prefixes_provide_nonterminal_progress_targets() -> None:
    runner = _load_runner_module()
    belief = SparseVoxelBelief("scene0", "team", 0.25)
    for x_index in range(11):
        belief.set_state((x_index, 0, 0), FREE)
    for x_index in range(3, 9):
        for key in (
            (x_index, -1, 0),
            (x_index, 1, 0),
            (x_index, 0, -1),
            (x_index, 0, 1),
        ):
            belief.set_state(key, FREE)
    path = (belief.voxel_center((0, 0, 0)), belief.voxel_center((10, 0, 0)))

    progress = runner._public_route_progress_points(
        belief,
        path,
        minimum_received_free_support_m=0.3,
    )

    assert progress
    assert all(point != path[-1] for point in progress)
    assert all(
        runner._received_free_support(
            belief,
            belief.world_to_voxel(point),
            radius_m=0.3,
        ).balanced_axis_count
        >= runner.PUBLIC_ROUTE_PROGRESS_MIN_BALANCED_AXES
        for point in progress
    )
    assert all(
        runner._polyline_prefix_distance_m(path, point)
        >= runner.PUBLIC_ROUTE_PROGRESS_MIN_ADVANCE_M
        for point in progress
    )


def test_route_progress_retention_preserves_efficient_long_and_vertical_alternatives() -> None:
    runner = _load_runner_module()
    source = (0.125, 0.125, 0.125)
    rows = (
        (
            (2, 0, 0),
            runner._PublicFrontierViewpoint(
                information_gain=3.0,
                traversal_risk=0.05,
                position_m=(0.625, 0.125, 0.125),
                source_agent_index=0,
                route_lengths_m=(0.5,),
                route_paths_m=(((0.125, 0.125, 0.125), (0.625, 0.125, 0.125)),),
                viewpoint_kind="route_progress",
            ),
        ),
        (
            (10, 0, 0),
            runner._PublicFrontierViewpoint(
                information_gain=1.0,
                traversal_risk=0.05,
                position_m=(2.625, 0.125, 0.125),
                source_agent_index=0,
                route_lengths_m=(2.5,),
                route_paths_m=(((0.125, 0.125, 0.125), (2.625, 0.125, 0.125)),),
                viewpoint_kind="route_progress",
            ),
        ),
        (
            (4, 0, 5),
            runner._PublicFrontierViewpoint(
                information_gain=0.4,
                traversal_risk=0.05,
                position_m=(1.125, 0.125, 1.375),
                source_agent_index=0,
                route_lengths_m=(1.6,),
                route_paths_m=(((0.125, 0.125, 0.125), (1.125, 0.125, 1.375)),),
                viewpoint_kind="route_progress",
            ),
        ),
        (
            (4, 6, 0),
            runner._PublicFrontierViewpoint(
                information_gain=0.4,
                traversal_risk=0.05,
                position_m=(1.125, 1.625, 0.125),
                source_agent_index=0,
                route_lengths_m=(1.6,),
                route_paths_m=(((0.125, 0.125, 0.125), (1.125, 1.625, 0.125)),),
                viewpoint_kind="route_progress",
            ),
        ),
    )

    retained = runner._retain_route_progress_viewpoints(
        rows,
        source_position_m=source,
        source_agent_index=0,
        maximum_count=3,
        resolution_m=0.25,
    )

    assert [key for key, _row in retained] == [(2, 0, 0), (10, 0, 0), (4, 0, 5)]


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
    summary = runner._route_geometry_summary(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.0, 1.0)))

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


def test_execution_status_rejects_receipt_backed_terminal_failure() -> None:
    runner = _load_runner_module()

    assert runner._classify_execution_status(
        terminal_outcome="budget_exhausted", failed_fragment_count=0
    ) == (runner.P07_EXECUTION_SMOKE_COMPLETE_STATUS, None)
    status, reason = runner._classify_execution_status(
        terminal_outcome="executed_terminal_safety_failure", failed_fragment_count=1
    )
    assert status == runner.P07_EXECUTION_SMOKE_FAILED_STATUS
    assert reason == (
        "terminal_outcome=executed_terminal_safety_failure;failed_fragment_count=1"
    )


def test_execution_status_does_not_call_budget_episode_complete_when_fragments_failed() -> None:
    runner = _load_runner_module()

    status, reason = runner._classify_execution_status(
        terminal_outcome="budget_exhausted", failed_fragment_count=1
    )

    assert status == runner.P07_EXECUTION_SMOKE_FAILED_STATUS
    assert reason == "terminal_outcome=budget_exhausted;failed_fragment_count=1"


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
    assert 'parser.add_argument(\n        "--record-purpose"' in source
    assert 'if args.record_purpose == "train_receipt":' in source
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
    assert "public_free_voxel_transition(" in source
    assert "public_free_keys_before, team_belief.free_keys()" in source
    assert '"public_revised_free_voxel_count"' in source
    assert '"NO_NEW_PUBLIC_FREE_VOXELS"' in source
    assert '"executed": execution_complete' in source
