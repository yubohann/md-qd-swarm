from __future__ import annotations

from dataclasses import asdict, replace

import pytest

from md_qd_swarm.contracts import EpisodeSpec, ScenarioSpec
from md_qd_swarm.method.qdr import RealizedArchiveFeedback
from md_qd_swarm.runtime.local_belief import (
    LocalVoxelMapConfig,
    OnlineCandidateBundle,
    OnlineCandidateConfig,
    OnlineViewPose,
    PublicAgentState,
    PublicDepthRay,
    PublicDepthRayBatch,
    PublicLocalMapState,
    _centre,
    _shape,
    assess_public_segment,
    audit_public_cell_evidence,
    build_public_local_map_state,
    conservative_route_duration_s,
    conservative_segment_duration_s,
    generate_online_candidate_bundle,
    rolling_terminal_clearance_m,
)
from md_qd_swarm.runtime.online_admission import (
    admit_online_candidate_bundle,
    build_public_route_features,
)
from md_qd_swarm.runtime.receipts import realized_descriptor_evidence_hash
from md_qd_swarm.runtime.richness import audit_online_candidate_diversity


def _episode(fleet_size: int = 1):
    scenario = ScenarioSpec(
        scene_id="online-local",
        layout_hash="layout",
        overlay_hash="overlay",
        catalogue_hash="a" * 64,
        seed=5,
        target_count=8,
        spatial_pattern="dispersed",
        occlusion="medium",
        vertical_profile="balanced-3d",
        cluster_count=0,
        cluster_radius_m=0.0,
        cluster_fraction=0.0,
    )
    return EpisodeSpec.from_scenario(
        scenario,
        fleet_size=fleet_size,
        recognition_range_m=10.0,
        camera_pitch_deg=15.0,
        time_budget_s=120.0,
        communication="limited",
        agent_start_pose_ids=tuple(f"start-{index}" for index in range(fleet_size)),
    ).public_spec


def _config() -> LocalVoxelMapConfig:
    return LocalVoxelMapConfig(
        bounds_min_w_m=(-1.0, -5.0, -5.0),
        bounds_max_w_m=(12.0, 6.0, 7.0),
        voxel_size_m=1.0,
        maximum_ray_range_m=10.0,
        minimum_viewpoint_clearance_m=1.0,
        maximum_viewpoints=128,
    )


def test_partial_edge_voxel_centres_are_inside_the_declared_bounds() -> None:
    config = LocalVoxelMapConfig(
        bounds_min_w_m=(-46.0, -48.0, 8.9),
        bounds_max_w_m=(46.0, 44.0, 15.0),
        voxel_size_m=1.0,
    )
    shape = _shape(config)
    centres = tuple(_centre((0, 0, index), config)[2] for index in range(shape[2]))
    assert shape[2] == 7
    assert all(config.bounds_min_w_m[2] <= value <= config.bounds_max_w_m[2] for value in centres)
    assert centres[-1] == pytest.approx(14.95)


def _batch(
    *,
    timestamp_ns: int = 1,
    reverse: bool = False,
    agent_index: int = 0,
    origin_y: float = 0.0,
) -> PublicDepthRayBatch:
    directions = [
        (1.0, 0.0, 0.0),
        (0.9805806756909202, 0.19611613513818404, 0.0),
        (0.9805806756909202, -0.19611613513818404, 0.0),
        (0.9805806756909202, 0.0, 0.19611613513818404),
        (0.9805806756909202, 0.0, -0.19611613513818404),
        (0.9622504486493763, 0.19245008972987526, 0.19245008972987526),
        (0.9622504486493763, -0.19245008972987526, -0.19245008972987526),
    ]
    rays = [PublicDepthRay(row, 8.0, index == 0) for index, row in enumerate(directions)]
    if reverse:
        rays.reverse()
    return PublicDepthRayBatch(
        agent_index=agent_index,
        timestamp_ns=timestamp_ns,
        origin_w_m=(0.0, origin_y, 0.0),
        frame_sha256=f"{timestamp_ns + 1000 * agent_index:064x}",
        rays=tuple(rays),
    )


def _fleet_state(origins_y: tuple[float, ...]):
    return build_public_local_map_state(
        tuple(
            _batch(agent_index=index, origin_y=origin_y) for index, origin_y in enumerate(origins_y)
        ),
        config=_config(),
    )


def test_depth_hit_marks_wall_but_does_not_reveal_cells_behind_it() -> None:
    state = build_public_local_map_state((_batch(),), config=_config())

    assert (9, 5, 5) in state.occupied_cells
    assert (10, 5, 5) not in state.free_cells
    assert (10, 5, 5) not in state.occupied_cells
    assert state.frontier_cells
    assert all(row.expected_information_gain > 0.0 for row in state.viewpoints)


def test_cell_evidence_audit_distinguishes_hit_endpoints_from_free_traversal() -> None:
    batch = PublicDepthRayBatch(
        agent_index=3,
        timestamp_ns=1,
        origin_w_m=(0.0, 0.0, 0.0),
        frame_sha256="b" * 64,
        rays=(
            PublicDepthRay((1.0, 0.0, 0.0), 8.0, True),
            PublicDepthRay((1.0, 0.0, 0.0), 9.0, False),
        ),
    )

    (row,) = audit_public_cell_evidence(
        (batch,),
        config=_config(),
        query_points_w_m=((8.25, 0.0, 0.0),),
    )

    assert row["cell"] == (9, 5, 5)
    assert row["hit_endpoint_count"] == 1
    assert row["free_traversal_count"] == 1
    assert row["hit_source_agent_indices"] == (3,)
    assert row["minimum_hit_endpoint_distance_to_query_m"] == pytest.approx(0.25)
    assert row["maximum_hit_endpoint_distance_to_query_m"] == pytest.approx(0.25)


def test_out_of_bounds_hit_does_not_poison_last_in_bounds_cell() -> None:
    config = LocalVoxelMapConfig(
        bounds_min_w_m=(0.0, 0.0, 0.0),
        bounds_max_w_m=(4.0, 4.0, 4.0),
        voxel_size_m=1.0,
        maximum_ray_range_m=10.0,
        minimum_viewpoint_clearance_m=0.5,
    )
    batch = PublicDepthRayBatch(
        agent_index=0,
        timestamp_ns=1,
        origin_w_m=(0.5, 1.5, 1.5),
        frame_sha256="c" * 64,
        rays=(PublicDepthRay((1.0, 0.0, 0.0), 5.0, True),),
    )

    state = build_public_local_map_state((batch,), config=config)

    assert state.occupied_cells == ()
    assert (3, 1, 1) in state.free_cells
    (row,) = audit_public_cell_evidence(
        (batch,),
        config=config,
        query_points_w_m=((3.5, 1.5, 1.5),),
    )
    assert row["hit_endpoint_count"] == 0
    assert row["free_traversal_count"] == 1


def test_log_odds_fusion_keeps_free_dominant_mixed_cell_traversable() -> None:
    batch = PublicDepthRayBatch(
        agent_index=0,
        timestamp_ns=1,
        origin_w_m=(0.0, 0.0, 0.0),
        frame_sha256="d" * 64,
        rays=(
            PublicDepthRay((1.0, 0.0, 0.0), 8.0, True),
            PublicDepthRay((1.0, 0.0, 0.0), 9.0, False),
            PublicDepthRay((1.0, 0.0, 0.0), 9.1, False),
            PublicDepthRay((1.0, 0.0, 0.0), 9.2, False),
        ),
    )

    state = build_public_local_map_state((batch,), config=_config())

    assert (9, 5, 5) in state.free_cells
    assert (9, 5, 5) not in state.occupied_cells


def test_map_fusion_is_order_invariant_and_content_addressed() -> None:
    first = _batch(timestamp_ns=1)
    second = _batch(timestamp_ns=2, reverse=True)

    forward = build_public_local_map_state((first, second), config=_config())
    reverse = build_public_local_map_state((second, first), config=_config())

    assert forward == reverse
    assert forward.digest == reverse.digest
    changed = build_public_local_map_state((_batch(timestamp_ns=3),), config=_config())
    assert changed.digest != forward.digest


def test_local_map_public_payload_has_no_private_truth_vocabulary() -> None:
    state = build_public_local_map_state((_batch(),), config=_config())
    payload = repr(asdict(state)).lower()

    for forbidden in ("target_id", "target_count", "witness", "n2", "oracle"):
        assert forbidden not in payload
    belief = state.as_frontier_belief()
    assert belief.map_state_sha256 == state.digest
    assert len(belief.viewpoints) == len(state.viewpoints)


def test_online_joint_candidates_are_fixed_budget_unique_and_map_bound() -> None:
    state = _fleet_state((-0.5, 0.5))
    episode = _episode(fleet_size=2)
    agents = (
        PublicAgentState(0, "start-0", (0.0, -0.5, 0.0)),
        PublicAgentState(1, "start-1", (0.0, 0.5, 0.0)),
    )
    bundle = generate_online_candidate_bundle(
        episode=episode,
        state=state,
        agents=agents,
        map_config=_config(),
        config=OnlineCandidateConfig(candidate_count=6, waypoints_per_agent=2),
    )

    assert len(bundle.candidates) == 6
    assert len({row.digest() for row in bundle.candidates}) == 6
    assert bundle.map_state_sha256 == state.digest
    known = {row.pose_id for row in bundle.pose_table}
    for candidate in bundle.candidates:
        assert len(candidate.agent_route_pose_ids) == 2
        assert all(len(route) >= 2 for route in candidate.agent_route_pose_ids)
        assert all(
            pose_id in known for route in candidate.agent_route_pose_ids for pose_id in route
        )
        assert candidate.expected_cost_s <= episode.time_budget_s


def test_candidate_generator_and_n3_share_segment_safety() -> None:
    state = _fleet_state((-1.5, -0.5, 0.5, 1.5))
    episode = _episode(fleet_size=4)
    agents = tuple(
        PublicAgentState(index, f"start-{index}", (0.0, float(index) - 1.5, 0.0))
        for index in range(4)
    )
    candidate_config = OnlineCandidateConfig(
        candidate_count=32,
        waypoints_per_agent=1,
        selection_window=24,
    )
    bundle = generate_online_candidate_bundle(
        episode=episode,
        state=state,
        agents=agents,
        map_config=_config(),
        config=candidate_config,
    )

    admission = admit_online_candidate_bundle(
        episode=episode,
        state=state,
        agents=agents,
        bundle=bundle,
        map_config=_config(),
        candidate_config=candidate_config,
        cooperation_required=True,
    )

    assert all(
        not reason.startswith(("segment_not_observed_free", "segment_obstacle_clearance"))
        for record in admission.records
        for reason in record.reasons
    )


def test_rolling_terminal_reserves_the_waypoint_arrival_tolerance() -> None:
    """A nominally safe endpoint must not strand the next rolling horizon."""

    state = _fleet_state((-1.5, 0.5))
    map_config = _config()
    episode = _episode(fleet_size=2)
    agents = (
        PublicAgentState(0, "start-0", (0.0, -0.5, 0.0)),
        PublicAgentState(1, "start-1", (0.0, 0.5, 0.0)),
    )
    candidate_config = OnlineCandidateConfig(
        candidate_count=6,
        waypoints_per_agent=2,
        endpoint_mode="rolling-frontier",
    )
    bundle = generate_online_candidate_bundle(
        episode=episode,
        state=state,
        agents=agents,
        map_config=map_config,
        config=candidate_config,
    )
    pose_by_id = {row.pose_id: row for row in bundle.pose_table}
    occupied_centres = tuple(_centre(cell, map_config) for cell in state.occupied_cells)
    required_clearance = rolling_terminal_clearance_m(map_config, candidate_config)

    for candidate in bundle.candidates:
        for route in candidate.agent_route_pose_ids:
            terminal = pose_by_id[route[-1]]
            assert terminal.viewpoint_kind == "frontier"
            assert assess_public_segment(
                terminal.position_w_m,
                terminal.position_w_m,
                known_free_cells=frozenset(state.free_cells),
                occupied_centres_w_m=occupied_centres,
                config=map_config,
                minimum_clearance_m=required_clearance,
            ).admitted

    # These two public frontier cells meet the former 1 m nominal threshold
    # exactly, but cannot tolerate a 0.35 m settled-pose error.
    marginal = next(
        row
        for row in state.viewpoints
        if row.pose_id.endswith("-8-3-5")
    )
    assert assess_public_segment(
        marginal.position_w_m,
        marginal.position_w_m,
        known_free_cells=frozenset(state.free_cells),
        occupied_centres_w_m=occupied_centres,
        config=map_config,
    ).admitted
    assert not assess_public_segment(
        marginal.position_w_m,
        marginal.position_w_m,
        known_free_cells=frozenset(state.free_cells),
        occupied_centres_w_m=occupied_centres,
        config=map_config,
        minimum_clearance_m=required_clearance,
    ).admitted

    first = bundle.candidates[0]
    forged = replace(
        first,
        agent_route_pose_ids=((marginal.pose_id,), first.agent_route_pose_ids[1]),
        agent_route_headings_deg=((marginal.heading_deg,), first.agent_route_headings_deg[1]),
        agent_communication_pose_ids=((marginal.pose_id,), first.agent_communication_pose_ids[1]),
    )
    forged_bundle = OnlineCandidateBundle(
        state.digest,
        candidate_config.digest,
        (forged,),
        bundle.pose_table,
    )
    forged_admission = admit_online_candidate_bundle(
        episode=episode,
        state=state,
        agents=agents,
        bundle=forged_bundle,
        map_config=map_config,
        candidate_config=candidate_config,
        cooperation_required=True,
    )

    assert forged_admission.legal_mask == (False,)
    assert "rolling_terminal_arrival_clearance:0" in forged_admission.records[0].reasons


def test_public_segment_assessment_checks_the_interior_not_only_endpoints() -> None:
    config = LocalVoxelMapConfig(
        bounds_min_w_m=(0.0, 0.0, 0.0),
        bounds_max_w_m=(4.0, 4.0, 2.0),
        voxel_size_m=1.0,
        minimum_viewpoint_clearance_m=1.0,
    )
    assessment = assess_public_segment(
        (0.5, 1.5, 0.5),
        (1.5, 0.5, 0.5),
        known_free_cells=frozenset({(0, 1, 0), (1, 0, 0)}),
        occupied_centres_w_m=((1.5, 1.5, 0.5),),
        config=config,
    )

    assert not assessment.admitted
    assert not assessment.observed_free
    assert assessment.minimum_obstacle_centre_clearance_m == pytest.approx(2**-0.5)
    assert not assessment.clearance_satisfied


def test_online_planned_descriptor_uses_the_receipt_coordinate_system() -> None:
    state = _fleet_state((-0.5, 0.5))
    config = _config()
    bundle = generate_online_candidate_bundle(
        episode=_episode(fleet_size=2),
        state=state,
        agents=(
            PublicAgentState(0, "start-0", (0.0, -0.5, 0.0)),
            PublicAgentState(1, "start-1", (0.0, 0.5, 0.0)),
        ),
        map_config=config,
        config=OnlineCandidateConfig(candidate_count=2, waypoints_per_agent=1),
    )
    pose_by_id = {row.pose_id: row for row in bundle.pose_table}
    candidate = bundle.candidates[0]
    positions = tuple(
        tuple(pose_by_id[pose_id].position_w_m for pose_id in route)
        for route in candidate.agent_route_pose_ids
    )
    events = sum(len(row) for row in candidate.agent_communication_pose_ids)
    realized, _ = realized_descriptor_evidence_hash(
        positions,
        bounds_min=config.bounds_min_w_m,
        bounds_max=config.bounds_max_w_m,
        successful_communication_events=events,
        commanded_communication_events=events,
    )

    assert realized == pytest.approx(candidate.descriptor)


def test_online_pool_covers_each_reachable_target_free_macro_branch_and_keeps_n3() -> None:
    """Directional QD candidates must be real public branches, not labels."""

    config = LocalVoxelMapConfig(
        bounds_min_w_m=(-6.0, -6.0, 0.0),
        bounds_max_w_m=(7.0, 7.0, 3.0),
        voxel_size_m=1.0,
        minimum_viewpoint_clearance_m=0.5,
    )
    centre = (0.5, 0.5, 0.5)
    root = (6, 6, 0)
    free_cells = {root}
    viewpoints: list[OnlineViewPose] = []
    branches = {
        "east": ((7, 6, 0), (8, 6, 0), (9, 6, 0), (10, 6, 0)),
        "west": ((5, 6, 0), (4, 6, 0), (3, 6, 0), (2, 6, 0)),
        "north": ((6, 7, 0), (6, 8, 0), (6, 9, 0), (6, 10, 0)),
        "south": ((6, 5, 0), (6, 4, 0), (6, 3, 0), (6, 2, 0)),
    }
    for name, cells in branches.items():
        free_cells.update(cells)
        for index, cell in enumerate(cells):
            position = _centre(cell, config)
            look_at = (
                position[0] + (0.25 if name == "east" else -0.25 if name == "west" else 0.0),
                position[1] + (0.25 if name == "north" else -0.25 if name == "south" else 0.0),
                position[2],
            )
            viewpoints.append(
                OnlineViewPose(
                    f"{name}-{index}",
                    position,
                    look_at,
                    0,
                    float(index + 1),
                    cell,
                )
            )
    state = PublicLocalMapState(
        config.digest,
        ("d" * 64,),
        1,
        tuple(sorted(free_cells)),
        (),
        tuple(sorted(row.source_frontier_cell for row in viewpoints)),
        tuple(viewpoints),
        "e" * 64,
    )
    episode = _episode(fleet_size=1)
    agents = (PublicAgentState(0, "start-0", centre),)
    candidate_config = OnlineCandidateConfig(
        candidate_count=12,
        waypoints_per_agent=1,
        selection_window=16,
        endpoint_mode="rolling-frontier",
    )

    bundle = generate_online_candidate_bundle(
        episode=episode,
        state=state,
        agents=agents,
        map_config=config,
        config=candidate_config,
    )
    pose_by_id = {row.pose_id: row for row in bundle.pose_table}
    macro_families = {
        candidate.agent_region_subtask_ids[0].split(":", 1)[0] for candidate in bundle.candidates
    }
    endpoint_directions = set()
    for candidate in bundle.candidates:
        endpoint = pose_by_id[candidate.agent_route_pose_ids[0][-1]].position_w_m
        dx = endpoint[0] - centre[0]
        dy = endpoint[1] - centre[1]
        endpoint_directions.add(
            "east"
            if dx > 0.0 and abs(dx) >= abs(dy)
            else "west"
            if dx < 0.0 and abs(dx) >= abs(dy)
            else "north"
            if dy > 0.0
            else "south"
        )

    assert {"east", "west", "north", "south"} <= macro_families
    assert {"east", "west", "north", "south"} <= endpoint_directions
    directional_descriptors = {
        direction: next(
            candidate.descriptor
            for candidate in bundle.candidates
            if candidate.agent_region_subtask_ids[0].split(":", 1)[0] == direction
        )
        for direction in ("east", "west", "north", "south")
    }
    assert directional_descriptors["east"][0] > directional_descriptors["west"][0]
    assert directional_descriptors["north"][1] > directional_descriptors["south"][1]
    admission = admit_online_candidate_bundle(
        episode=episode,
        state=state,
        agents=agents,
        bundle=bundle,
        map_config=config,
        candidate_config=candidate_config,
        cooperation_required=False,
    )
    assert admission.legal_mask == (True,) * len(bundle.candidates)

    # No target fixture is available to the generator.  A forged endpoint not
    # connected through observed-free public cells must still be rejected by N3.
    unsafe = OnlineViewPose(
        "unsafe-unobserved",
        (5.5, 5.5, 0.5),
        (5.75, 5.5, 0.5),
        0,
        1.0,
        (11, 11, 0),
    )
    first = bundle.candidates[0]
    forged = replace(
        first,
        agent_route_pose_ids=((unsafe.pose_id,),),
        agent_route_headings_deg=((unsafe.heading_deg,),),
        agent_communication_pose_ids=((unsafe.pose_id,),),
    )
    forged_bundle = OnlineCandidateBundle(
        state.digest,
        candidate_config.digest,
        (forged,),
        (*bundle.pose_table, unsafe),
    )
    forged_admission = admit_online_candidate_bundle(
        episode=episode,
        state=state,
        agents=agents,
        bundle=forged_bundle,
        map_config=config,
        candidate_config=candidate_config,
        cooperation_required=False,
    )
    assert forged_admission.legal_mask == (False,)
    assert any(
        reason.startswith("segment_not_observed_free")
        for reason in forged_admission.records[0].reasons
    )


def test_motion_deadline_accounts_for_acceleration_settle_and_dwell() -> None:
    config = OnlineCandidateConfig(
        cruise_speed_mps=1.0,
        acceleration_mps2=1.0,
        waypoint_settle_time_s=0.25,
        dwell_time_s=1.0,
    )
    assert conservative_segment_duration_s(1.0, config) == pytest.approx(2.25)
    assert conservative_segment_duration_s(4.0, config) == pytest.approx(5.25)
    route = (
        OnlineViewPose("goal", (1.0, 0.0, 0.0), (2.0, 0.0, 0.0), 0, 1.0, (1, 0, 0)),
        OnlineViewPose(
            "start",
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            0,
            0.0,
            (0, 0, 0),
            "start",
        ),
    )
    assert conservative_route_duration_s((0.0, 0.0, 0.0), route, config) == pytest.approx(5.5)


def test_motion_deadline_contract_rejects_unknown_models() -> None:
    with pytest.raises(ValueError, match="unsupported"):
        OnlineCandidateConfig(timing_model_id="constant-speed")


def test_online_pool_exceeds_selection_window_with_real_route_families() -> None:
    state = _fleet_state((-1.5, -0.5, 0.5, 1.5))
    episode = _episode(fleet_size=4)
    agents = tuple(
        PublicAgentState(index, f"start-{index}", (0.0, float(index) - 1.5, 0.0))
        for index in range(4)
    )
    bundle = generate_online_candidate_bundle(
        episode=episode,
        state=state,
        agents=agents,
        map_config=_config(),
        config=OnlineCandidateConfig(
            candidate_count=32,
            waypoints_per_agent=1,
            selection_window=24,
        ),
    )

    assert len(bundle.candidates) == 32
    route_geometries = {candidate.agent_route_pose_ids for candidate in bundle.candidates}
    assert len(route_geometries) == 32
    route_families = {
        subtask.split(":", 1)[0]
        for candidate in bundle.candidates
        for subtask in candidate.agent_region_subtask_ids
    }
    assert len(route_families) >= 6
    pose_by_id = {row.pose_id: row for row in bundle.pose_table}
    used_altitude_bands = {
        pose_by_id[pose_id].altitude_band
        for candidate in bundle.candidates
        for route in candidate.agent_route_pose_ids
        for pose_id in route
    }
    assert len(used_altitude_bands) >= 2
    assert len({candidate.descriptor for candidate in bundle.candidates}) >= 4
    for candidate in bundle.candidates:
        for agent, route, communication in zip(
            agents,
            candidate.agent_route_pose_ids,
            candidate.agent_communication_pose_ids,
            strict=True,
        ):
            final_pose = pose_by_id[route[-1]]
            assert final_pose.viewpoint_kind == "start"
            assert final_pose.position_w_m == agent.position_w_m
            assert communication
            assert set(communication) == {final_pose.pose_id}


def test_rolling_frontier_endpoint_advances_without_forced_horizon_return() -> None:
    state = _fleet_state((-0.5, 0.5))
    episode = _episode(fleet_size=2)
    agents = (
        PublicAgentState(0, "start-0", (0.0, -0.5, 0.0)),
        PublicAgentState(1, "start-1", (0.0, 0.5, 0.0)),
    )
    common = {
        "episode": episode,
        "state": state,
        "agents": agents,
        "map_config": _config(),
    }
    returning = generate_online_candidate_bundle(
        **common,
        config=OnlineCandidateConfig(
            candidate_count=6,
            waypoints_per_agent=1,
            endpoint_mode="return-to-horizon-start",
        ),
    )
    rolling = generate_online_candidate_bundle(
        **common,
        config=OnlineCandidateConfig(
            candidate_count=6,
            waypoints_per_agent=1,
            endpoint_mode="rolling-frontier",
        ),
    )
    rolling_pose_by_id = {row.pose_id: row for row in rolling.pose_table}

    assert max(row.expected_cost_s for row in rolling.candidates) < max(
        row.expected_cost_s for row in returning.candidates
    )
    for candidate in rolling.candidates:
        for agent, route, communication in zip(
            agents,
            candidate.agent_route_pose_ids,
            candidate.agent_communication_pose_ids,
            strict=True,
        ):
            final_pose = rolling_pose_by_id[route[-1]]
            assert final_pose.viewpoint_kind == "frontier"
            assert final_pose.position_w_m != agent.position_w_m
            assert communication
            assert set(communication) == {final_pose.pose_id}


def test_rolling_pool_holds_only_the_stranded_agent_while_peers_search() -> None:
    config = _config()
    isolated_cell = (1, 1, 5)
    search_cells = tuple((x, 5, 5) for x in range(1, 10))
    viewpoints = tuple(
        OnlineViewPose(
            f"reachable-{cell[0]}",
            _centre(cell, config),
            _centre((cell[0] + 1, cell[1], cell[2]), config),
            1,
            float(index + 1),
            cell,
        )
        for index, cell in enumerate(search_cells[1:-1])
    )
    state = PublicLocalMapState(
        config.digest,
        ("b" * 64,),
        1,
        tuple(sorted(search_cells)),
        (isolated_cell,),
        tuple(row.source_frontier_cell for row in viewpoints),
        viewpoints,
        "c" * 64,
    )
    episode = _episode(fleet_size=2)
    agents = (
        PublicAgentState(0, "start-0", (0.0, -4.0, 0.0)),
        PublicAgentState(1, "start-1", (0.0, 0.0, 0.0)),
    )
    candidate_config = OnlineCandidateConfig(
        candidate_count=6,
        waypoints_per_agent=1,
        endpoint_mode="rolling-frontier",
    )

    bundle = generate_online_candidate_bundle(
        episode=episode,
        state=state,
        agents=agents,
        map_config=config,
        config=candidate_config,
    )
    pose_by_id = {row.pose_id: row for row in bundle.pose_table}
    admission = admit_online_candidate_bundle(
        episode=episode,
        state=state,
        agents=agents,
        bundle=bundle,
        map_config=config,
        candidate_config=candidate_config,
        cooperation_required=True,
    )
    features = build_public_route_features(
        episode=episode,
        state=state,
        bundle=bundle,
        admission=admission,
        map_config=config,
    )

    assert admission.legal_mask == (True,) * 6
    assert all(row.hold_agent_fraction == 0.5 for row in features)
    assert all(len(row.vector()) == 83 for row in features)
    for candidate in bundle.candidates:
        stranded_route, search_route = candidate.agent_route_pose_ids
        assert tuple(pose_by_id[row].viewpoint_kind for row in stranded_route) == ("hold",)
        assert pose_by_id[stranded_route[0]].position_w_m == agents[0].position_w_m
        assert candidate.agent_region_subtask_ids[0] == "hold:stationary-safe-relay"
        assert pose_by_id[search_route[-1]].viewpoint_kind == "frontier"
        assert "hold" not in candidate.agent_region_subtask_ids[1].split(":", 1)[0]

    original = bundle.candidates[0]
    forged_route = original.agent_route_pose_ids[1]
    forged = replace(
        original,
        agent_route_pose_ids=(forged_route, original.agent_route_pose_ids[1]),
        agent_route_headings_deg=(
            original.agent_route_headings_deg[1],
            original.agent_route_headings_deg[1],
        ),
        agent_region_subtask_ids=(
            "information:forged-motion-from-occupied-cell",
            original.agent_region_subtask_ids[1],
        ),
        agent_communication_pose_ids=(
            (forged_route[-1],),
            original.agent_communication_pose_ids[1],
        ),
    )
    forged_bundle = OnlineCandidateBundle(
        state.digest,
        candidate_config.digest,
        (forged,),
        bundle.pose_table,
    )
    forged_admission = admit_online_candidate_bundle(
        episode=episode,
        state=state,
        agents=agents,
        bundle=forged_bundle,
        map_config=config,
        candidate_config=candidate_config,
        cooperation_required=True,
    )

    assert forged_admission.legal_mask == (False,)
    assert "segment_obstacle_clearance:0:0" in forged_admission.records[0].reasons


def test_rolling_pool_holds_agent_when_exact_state_cannot_safely_enter_cell_graph() -> None:
    config = _config()
    blocked_start_cell = (1, 1, 5)
    obstacle_cell = (2, 1, 5)
    search_cells = tuple((x, 5, 5) for x in range(1, 10))
    frontier_cells = (blocked_start_cell, *search_cells[1:-1])
    viewpoints = tuple(
        OnlineViewPose(
            f"exact-connector-{index}",
            _centre(cell, config),
            _centre((cell[0] + 1, cell[1], cell[2]), config),
            1,
            float(index + 1),
            cell,
        )
        for index, cell in enumerate(frontier_cells)
    )
    state = PublicLocalMapState(
        config.digest,
        ("d" * 64,),
        1,
        tuple(sorted((blocked_start_cell, *search_cells))),
        (obstacle_cell,),
        tuple(sorted(frontier_cells)),
        viewpoints,
        "e" * 64,
    )
    episode = _episode(fleet_size=2)
    blocked_centre = _centre(blocked_start_cell, config)
    agents = (
        PublicAgentState(
            0,
            "start-0",
            (blocked_centre[0] + 0.0037, blocked_centre[1], blocked_centre[2]),
        ),
        PublicAgentState(1, "start-1", _centre(search_cells[0], config)),
    )
    candidate_config = OnlineCandidateConfig(
        candidate_count=6,
        waypoints_per_agent=1,
        endpoint_mode="rolling-frontier",
    )

    exact_connector = assess_public_segment(
        agents[0].position_w_m,
        blocked_centre,
        known_free_cells=frozenset(state.free_cells),
        occupied_centres_w_m=(_centre(obstacle_cell, config),),
        config=config,
    )
    assert exact_connector.observed_free is True
    assert exact_connector.clearance_satisfied is False
    assert exact_connector.minimum_obstacle_centre_clearance_m == pytest.approx(0.9963)

    bundle = generate_online_candidate_bundle(
        episode=episode,
        state=state,
        agents=agents,
        map_config=config,
        config=candidate_config,
    )
    pose_by_id = {row.pose_id: row for row in bundle.pose_table}
    admission = admit_online_candidate_bundle(
        episode=episode,
        state=state,
        agents=agents,
        bundle=bundle,
        map_config=config,
        candidate_config=candidate_config,
        cooperation_required=True,
    )

    assert admission.legal_mask == (True,) * candidate_config.candidate_count
    for candidate in bundle.candidates:
        blocked_route, search_route = candidate.agent_route_pose_ids
        assert tuple(pose_by_id[row].viewpoint_kind for row in blocked_route) == ("hold",)
        assert candidate.agent_region_subtask_ids[0] == "hold:stationary-safe-relay"
        assert pose_by_id[search_route[-1]].viewpoint_kind == "frontier"


def test_online_diversity_audit_requires_executable_communication_variety() -> None:
    state = _fleet_state((-1.5, -0.5, 0.5, 1.5))
    episode = _episode(fleet_size=4)
    agents = tuple(
        PublicAgentState(index, f"start-{index}", (0.0, float(index) - 1.5, 0.0))
        for index in range(4)
    )
    bundle = generate_online_candidate_bundle(
        episode=episode,
        state=state,
        agents=agents,
        map_config=_config(),
        config=OnlineCandidateConfig(
            candidate_count=32,
            waypoints_per_agent=1,
            selection_window=24,
        ),
    )

    audit = audit_online_candidate_diversity(bundle, (True,) * len(bundle.candidates))

    assert audit.legal_candidate_count == 32
    assert audit.legal_role_signature_count >= 6
    assert audit.legal_communication_signature_count >= 3
    assert audit.planned_diversity_admitted


def test_receipt_grounded_feedback_changes_emitter_family_schedule_without_reusing_poses() -> None:
    state = _fleet_state((-1.5, -0.5, 0.5, 1.5))
    episode = _episode(fleet_size=2)
    agents = (
        PublicAgentState(0, "start-0", (0.0, -0.5, 0.0)),
        PublicAgentState(1, "start-1", (0.0, 0.5, 0.0)),
    )
    config = OnlineCandidateConfig(
        candidate_count=6,
        waypoints_per_agent=1,
        selection_window=24,
    )
    baseline = generate_online_candidate_bundle(
        episode=episode,
        state=state,
        agents=agents,
        map_config=_config(),
        config=config,
    )
    feedback = (
        RealizedArchiveFeedback(
            family="high",
            mode="exploit",
            quality_lcb=0.8,
            support_count=3,
            age_steps=0,
            realized_descriptor=(0.5, 0.5, 0.8),
        ),
    )
    conditioned = generate_online_candidate_bundle(
        episode=episode,
        state=state,
        agents=agents,
        map_config=_config(),
        config=config,
        archive_feedback=feedback,
    )

    assert baseline.archive_feedback_sha256 is None
    assert conditioned.archive_feedback_sha256 is not None
    assert conditioned.family_schedule != baseline.family_schedule
    assert conditioned.family_schedule.count("high") > baseline.family_schedule.count("high")
    # Every route is re-instantiated from the current state and its temporary
    # ViewPose identity remains bound to this current bundle.
    conditioned_pose_ids = {pose.pose_id for pose in conditioned.pose_table}
    assert all(
        pose_id in conditioned_pose_ids
        for candidate in conditioned.candidates
        for route in candidate.agent_route_pose_ids
        for pose_id in route
    )


def test_local_map_and_candidates_fail_closed_on_invalid_evidence_or_capacity() -> None:
    with pytest.raises(ValueError, match="unit length"):
        PublicDepthRay((2.0, 0.0, 0.0), 3.0, True)
    with pytest.raises(ValueError, match="duplicate depth evidence"):
        batch = _batch()
        build_public_local_map_state((batch, batch), config=_config())

    state = build_public_local_map_state((_batch(),), config=_config())
    with pytest.raises(ValueError, match="too few frontiers"):
        generate_online_candidate_bundle(
            episode=_episode(fleet_size=8),
            state=state,
            agents=tuple(
                PublicAgentState(index, f"start-{index}", (0.0, float(index), 0.0))
                for index in range(8)
            ),
            map_config=_config(),
            config=OnlineCandidateConfig(candidate_count=2, waypoints_per_agent=100),
        )
