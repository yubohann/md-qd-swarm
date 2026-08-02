"""Static guard for the isolated Isaac worker lifecycle.

The script cannot be imported in an ordinary pytest interpreter because its
module-level AppLauncher creates Kit.  This test protects the lifecycle
contract by inspecting only the source text.
"""

from __future__ import annotations

from pathlib import Path

RUNNER = Path(__file__).resolve().parents[2] / "scripts" / "run_hm3d_p07_execution_smoke.py"


def test_p07_worker_flushes_before_isolated_process_exit_without_kit_close() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    start = source.index("def _entrypoint() -> int:")
    entrypoint = source[start:]
    assert "traceback.print_exc()" in entrypoint
    assert "sys.stdout.flush()" in entrypoint
    assert "sys.stderr.flush()" in entrypoint
    assert "os._exit(exit_code)" in entrypoint
    assert "SIMULATION_APP.close()" not in entrypoint


def test_p07_builds_static_physx_before_route_admission() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    route_selection = source.index("starts, frontiers = _select_smoke_positions(")
    static_reset = source.rindex("sim.reset()", 0, route_selection)
    scene_query_line = "scene_query = MemoizedRaycastClosestQuery("
    scene_query = source.rindex(scene_query_line, 0, route_selection)
    assert static_reset < scene_query < route_selection


def test_p07_route_selection_uses_the_same_time_budget_as_candidate_construction() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    selector_start = source.index("def _select_smoke_positions(")
    selector_end = source.index("\ndef _parser()", selector_start)
    selector = source[selector_start:selector_end]
    assert "decision_duration_s" in selector
    assert "observe_dwell_s" in selector
    assert "transit_timing_model.estimate_seconds((start, frontier)) + observe_dwell_s" in selector
    assert "travel_s + observe_dwell_s > decision_duration_s + 1.0e-9" in selector
    assert "candidate_limit: int" in selector
    assert "minimum_feasible_candidates: int" in selector
    assert "_admitted_assignment(starts, next_assignment)" in selector
    assert "required P07 strategy headroom" in selector


def test_p07_refuses_a_single_legal_candidate_before_any_method_can_be_compared() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert "P07_MINIMUM_FEASIBLE_CANDIDATES = 2" in source
    assert "minimum_feasible_candidates=P07_MINIMUM_FEASIBLE_CANDIDATES" in source
    assert '"required_minimum_feasible": P07_MINIMUM_FEASIBLE_CANDIDATES' in source


def test_p07_requires_a_passed_receipt_calibrated_transit_time_model() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert '"--transit-time-model-json"' in source
    assert "_load_transit_timing_model" in source
    assert "CALIBRATION_PASS" in source


def test_p07_exposes_public_planner_and_actual_receipt_private_oracle() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert '"strong_planner"' in source
    assert '"evaluator_oracle"' in source
    assert "private_candidate_scores_serialized\": False" in source
    assert '"counterfactual_actual_receipts_v1"' in source
    task_freeze = source.index("private_target_generation = generate_private_surface_marker_task(")
    oracle_rollout = source.index("for candidate in pool:", task_freeze)
    assert task_freeze < oracle_rollout
    assert "candidate_backend.evaluator_observation_witnesses" in source


def test_p07_caches_exact_static_physx_queries_and_records_its_telemetry() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert "MemoizedRaycastClosestQuery" in source
    assert "scene_query = MemoizedRaycastClosestQuery(" in source
    assert '"static_raycast_cache"' in source
    assert "physics_raycast_calls" in source
    assert "raycast_cache_hits" in source


def test_p07_records_route_and_candidate_pool_timings_before_cf2x_execution() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert "route_admission_start = time.perf_counter()" in source
    assert "route_admission_elapsed_s" in source
    assert "candidate_pool_start = time.perf_counter()" in source
    assert "candidate_pool_elapsed_s" in source
    assert '"CF2X execution begins"' in source


def test_p07_plans_against_static_hm3d_before_spawning_dynamic_vehicles() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    pool_build = source.index("pool = build_public_candidate_pool(")
    robot_spawn = source.index("robot = Multirotor(")
    assert pool_build < robot_spawn


def test_p07_initializes_multirotor_before_reading_its_device_for_reset_pose() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    robot_spawn = source.index("robot = Multirotor(")
    rollout_reset = source.index("def execute_from_common_reset(", robot_spawn)
    initialization = source[robot_spawn:rollout_reset]
    assert "sim.reset()" in initialization
    assert "robot.update(float(sim.cfg.dt))" in initialization
    assert initialization.index("sim.reset()") < initialization.index("device=robot.device")


def test_p07_executes_each_guarded_waypoint_instead_of_cutting_to_the_endpoint() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert "transit_waypoint_index = [1 for _ in routes]" in source
    assert "transit.path[transit_waypoint_index[index]]" in source
    assert "transit_waypoint_index[index] += 1" in source


def test_p07_guard_checks_vehicle_clearance_along_each_segment() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    guard_start = source.index("def _line_guard(")
    guard_end = source.index("\ndef _routed_guard(", guard_start)
    guard = source[guard_start:guard_end]
    assert "ROUTE_CLEARANCE_SAMPLE_STEP_M" in guard
    assert "_EvaluatorStaticClearance" in guard
    assert "admits_many((start, end), terminal_sample_clearance_m)" in guard
    assert "clearance_oracle.admits_many(interior_samples, internal_sample_clearance_m)" in guard
    assert "TERMINAL_SETTLE_CLEARANCE_MARGIN_M" in guard
    assert "required_segment_sample_clearance_m(" in guard
    assert "internal_sample_clearance_m" in guard
    assert "terminal_sample_clearance_m" in guard
    assert 'reason="insufficient_continuous_collision_clearance"' in guard


def test_p07_reserves_tracking_clearance_and_records_trace_contract_violations() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert "TRACKING_CLEARANCE_MARGIN_M = 0.15" in source
    assert (
        "PLANNED_CONTINUOUS_CLEARANCE_M = FLIGHT_CLEARANCE_M + TRACKING_CLEARANCE_MARGIN_M"
        in source
    )
    guard_start = source.index("def _line_guard(")
    guard_end = source.index("\ndef _routed_guard(", guard_start)
    guard = source[guard_start:guard_end]
    assert "PLANNED_CONTINUOUS_CLEARANCE_M" in guard
    assert "tracking_clearance_margin_m" in source
    assert '"static_clearance_contract_violation": static_clearance_contract_violation' in source
    assert '"static_clearance_contract_passed": all(' in source


def test_p07_shortcuts_grid_routes_only_through_the_same_full_clearance_guard() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    shortcut_start = source.index("def _shortcut_guarded_polyline(")
    shortcut_end = source.index("\ndef _grid_route(", shortcut_start)
    shortcut = source[shortcut_start:shortcut_end]
    assert "_line_guard(" in shortcut
    assert "if candidate.legal:" in shortcut
    grid_start = source.index("def _grid_route(")
    grid_end = source.index("\ndef _select_smoke_positions(", grid_start)
    grid = source[grid_start:grid_end]
    assert (
        "return _shortcut_guarded_polyline(scene_query, clearance_oracle, agent_id, dense_route)"
        in grid
    )


def test_p07_adds_joint_time_aligned_multi_uav_separation_admission() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert "assess_synchronized_separation" in source
    assert "CF2X_MIN_INTER_AGENT_SEPARATION_M" in source
    assert "joint_guard=joint_fleet_guard" in source
    assert '"synchronized_fleet_separation"' in source


def test_p07_records_realized_timing_for_conservative_duration_calibration() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert '"transit_completed_at_s": transit_end[index]' in source
    assert '"observation_completed_at_s": observation_end[index]' in source


def test_p07_timeout_probe_keeps_a_real_attempt_but_cannot_become_replay() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert '"--execution-deadline-s"' in source
    assert '"--receipt-time-tolerance-s"' in source
    assert "execution_horizon_s < token.duration" in source
    assert '"transit_attempted": True' in source
    assert 'failure_reason="transit_timeout"' in source
    assert "actual_path_m=transit_trace" in source
    assert "time_tolerance_s=ARGS.receipt_time_tolerance_s" in source
    assert "calibration timeout probes cannot use evaluator-private targets" in source


def test_p07_densifies_legal_geometry_for_controller_tracking_without_relaxing_guard() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    densify_start = source.index("def _densify_for_physics_tracking(")
    densify_end = source.index("\ndef _with_trackable_waypoints(", densify_start)
    densify = source[densify_start:densify_end]
    assert "MAX_PHYSICS_WAYPOINT_SPAN_M" in densify
    assert "math.ceil(length / MAX_PHYSICS_WAYPOINT_SPAN_M)" in densify
    wrapped_start = source.index("def _with_trackable_waypoints(")
    wrapped_end = source.index("\ndef _grid_route(", wrapped_start)
    wrapped = source[wrapped_start:wrapped_end]
    assert "legal=True" in wrapped
    assert "rewritten=path.rewritten" in wrapped
    routed_start = source.index("def _routed_guard(")
    routed_end = source.index("\ndef _axis_samples(", routed_start)
    routed = source[routed_start:routed_end]
    assert routed.count("_admit_trackable_path(") >= 4


def test_p07_advances_waypoints_only_after_position_and_velocity_settle() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert "WAYPOINT_SETTLE_SPEED_MPS = 0.30" in source
    assert "speed_mps <= WAYPOINT_SETTLE_SPEED_MPS" in source
    assert '"waypoint_transitions": waypoint_transitions[index]' in source


def test_p07_uses_auditable_conservative_terminal_approach_speed() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert "WAYPOINT_HORIZONTAL_APPROACH_SPEED_GAIN_MPS_PER_M = 0.40" in source
    assert "WAYPOINT_HORIZONTAL_APPROACH_SPEED_GAIN_MPS_PER_M * horizontal_distance" in source
    assert '"horizontal_approach_speed_gain_mps_per_m"' in source
    assert "post-change transit calibration" in source


def test_p07_stops_sparse_range_frames_when_observation_dwell_is_complete() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    sensor_start = source.index("# Sparse range is a real")
    sensor_end = source.index("message_queue.advance", sensor_start)
    sensor = source[sensor_start:sensor_end]
    assert "observation_end[index] is not None" in sensor


def test_p07_rejects_routes_without_control_boundary_margin_before_execution() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert "FLIGHT_CONTROL_BOUNDARY_MARGIN_M = 0.40" in source
    bounds_start = source.index("def _within_control_bounds(")
    bounds_end = source.index("\ndef _admit_trackable_path(", bounds_start)
    bounds = source[bounds_start:bounds_end]
    assert "FLIGHT_CONTROL_BOUNDARY_MARGIN_M" in bounds
    admit_start = source.index("def _admit_trackable_path(")
    admit_end = source.index("\ndef _grid_route(", admit_start)
    admit = source[admit_start:admit_end]
    assert 'reason="insufficient_control_boundary_margin"' in admit
    routed_start = source.index("def _routed_guard(")
    routed_end = source.index("\ndef _axis_samples(", routed_start)
    routed = source[routed_start:routed_end]
    assert routed.count("_admit_trackable_path(") >= 4


def test_p07_uses_exact_same_mesh_fallback_and_bounded_terminal_tolerance() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert "class _EvaluatorStaticClearance:" in source
    assert "trimesh.proximity.closest_point" in source
    assert '"esdf_lower_bound_prefilter_then_exact_same_collision_mesh_v1"' in source
    assert 'parser.add_argument("--arrival-tolerance-m", type=float, default=0.10)' in source
    assert "arrival tolerance cannot exceed the reserved terminal clearance margin" in source


def test_p07_measures_actual_trace_clearance_against_static_mesh_not_dynamic_physx() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    backend_start = source.index("class IsaacCF2XExecutionBackend:")
    guard_start = source.index("def _line_guard(", backend_start)
    backend = source[backend_start:guard_start]
    assert "static_clearance_oracle: _EvaluatorStaticClearance" in backend
    assert "exact_static_distances_m(trace)" in backend
    assert '"vehicle_self_collider_excluded": True' in backend
    assert '"minimum_clearance_position_m": trace[minimum_index]' in backend
    assert '"static_trace_clearance": static_trace_clearance' in backend
    assert "_minimum_ray_clearance" not in backend


def test_p07_reuses_guarded_paths_and_places_the_proven_assignment_first() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert "route_guard_cache" in source
    assert "cached_routed_guard" in source
    selector_start = source.index("def _select_smoke_positions(")
    selector_end = source.index("\ndef _parser()", selector_start)
    selector = source[selector_start:selector_end]
    assert "ordered_frontiers = selected_frontier_indices" in selector
    assert "return starts, tuple(positions[index] for index in ordered_frontiers)" in selector
    assert "synchronized = assess_synchronized_separation(" in selector
    assert "if not synchronized.admitted:" in selector


def test_p07_records_a_calibration_only_public_position_enumeration_offset() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    selector_start = source.index("def _select_smoke_positions(")
    selector_end = source.index("\ndef _parser()", selector_start)
    selector = source[selector_start:selector_end]
    assert "position_order_offset: int = 0" in selector
    assert "normalized_offset = position_order_offset % len(indices)" in selector
    assert "indices = indices[normalized_offset:] + indices[:normalized_offset]" in selector
    assert '"--smoke-position-order-offset"' in source
    assert '"smoke_position_order_offset": ARGS.smoke_position_order_offset' in source
    assert "Formal comparable P07 episodes keep the frozen default of zero" in source


def test_p07_persists_an_immutable_failure_denominator() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert "def _write_failure_evidence(" in source
    assert '"status": "P07_EXECUTION_SMOKE_FAILED"' in source
    assert '"P07_CANDIDATE_HEADROOM_INVALID" if headroom_failure else "P07_RUNTIME_ERROR"' in source
    entrypoint = source[source.index("def _entrypoint() -> int:") :]
    assert "_write_failure_evidence(error)" in entrypoint
