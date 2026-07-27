from __future__ import annotations

from dataclasses import replace

from md_qd_swarm.contracts import EpisodeSpec, ScenarioSpec
from md_qd_swarm.method.qdr import RouteCandidate
from md_qd_swarm.runtime.episode_progress import PublicSearchProgress
from md_qd_swarm.runtime.local_belief import (
    LocalVoxelMapConfig,
    OnlineCandidateBundle,
    OnlineCandidateConfig,
    OnlineViewPose,
    PublicAgentState,
    PublicLocalMapState,
)
from md_qd_swarm.runtime.online_admission import (
    admit_online_candidate_bundle,
    build_public_route_features,
    online_admission_evidence,
)


def _episode():
    scenario = ScenarioSpec(
        scene_id="citylite",
        layout_hash="layout",
        overlay_hash="overlay",
        catalogue_hash="a" * 64,
        seed=1,
        target_count=8,
        spatial_pattern="mixed",
        occlusion="medium",
        vertical_profile="balanced-3d",
        cluster_count=2,
        cluster_radius_m=2.0,
        cluster_fraction=0.5,
    )
    return EpisodeSpec.from_scenario(
        scenario,
        fleet_size=2,
        agent_start_pose_ids=("start-0", "start-1"),
        recognition_range_m=10.0,
        camera_pitch_deg=15.0,
        time_budget_s=120.0,
        communication="delayed",
    ).public_spec


def _fixture(*, blocked: bool = False, collision: bool = False):
    config = LocalVoxelMapConfig(
        bounds_min_w_m=(0.0, 0.0, 0.0),
        bounds_max_w_m=(8.0, 8.0, 4.0),
        voxel_size_m=1.0,
        maximum_ray_range_m=10.0,
        minimum_viewpoint_clearance_m=0.5,
    )
    free = tuple(
        sorted(
            {(x, y, 1) for x in range(7) for y in range(7)}
            - ({(3, 1, 1)} if blocked else set())
        )
    )
    occupied = ((3, 1, 1),) if blocked else ()
    poses = (
        OnlineViewPose("goal-0", (5.5, 1.5, 1.5), (6.5, 1.5, 1.5), 1, 4.0, (5, 1, 1)),
        OnlineViewPose(
            "goal-1",
            (5.5, 1.5 if collision else 5.5, 1.5),
            (6.5, 1.5 if collision else 5.5, 1.5),
            1,
            4.0,
            (5, 1 if collision else 5, 1),
        ),
        OnlineViewPose(
            "start-0-exact",
            (1.5, 1.5, 1.5),
            (2.5, 1.5, 1.5),
            1,
            0.0,
            (1, 1, 1),
            "start",
        ),
        OnlineViewPose(
            "start-1-exact",
            (1.5, 1.5 if collision else 5.5, 1.5),
            (2.5, 1.5 if collision else 5.5, 1.5),
            1,
            0.0,
            (1, 1 if collision else 5, 1),
            "start",
        ),
    )
    state = PublicLocalMapState(
        config.digest,
        ("b" * 64,),
        0,
        free,
        occupied,
        tuple(sorted({pose.source_frontier_cell for pose in poses})),
        poses,
        "c" * 64,
    )
    candidate = RouteCandidate(
        "candidate",
        30.0,
        (0.5, 0.5, 0.0),
        (("goal-0", "start-0-exact"), ("goal-1", "start-1-exact")),
        ((0.0, 0.0), (0.0, 0.0)),
        ("region-0", "region-1"),
        (("start-0-exact",), ("start-1-exact",)),
    )
    bundle = OnlineCandidateBundle(state.digest, "d" * 64, (candidate,), poses)
    agents = (
        PublicAgentState(0, "start-0", (1.5, 1.5, 1.5)),
        PublicAgentState(1, "start-1", (1.5, 5.5, 1.5)),
    )
    return config, state, bundle, agents


def _admit(*, blocked: bool = False, collision: bool = False):
    config, state, bundle, agents = _fixture(blocked=blocked, collision=collision)
    candidate_config = OnlineCandidateConfig()
    bundle = OnlineCandidateBundle(
        bundle.map_state_sha256,
        candidate_config.digest,
        bundle.candidates,
        bundle.pose_table,
    )
    return admit_online_candidate_bundle(
        episode=_episode(),
        state=state,
        agents=agents,
        bundle=bundle,
        map_config=config,
        candidate_config=candidate_config,
        cooperation_required=True,
    )


def test_online_admission_accepts_observed_free_safe_routes() -> None:
    admission = _admit()
    assert admission.legal_mask == (True,)
    assert admission.records[0].communication_graph_connected


def test_public_route_features_bind_target_free_geometry_and_n3_facts() -> None:
    config, state, bundle, _agents = _fixture()
    candidate_config = OnlineCandidateConfig()
    bundle = OnlineCandidateBundle(
        bundle.map_state_sha256,
        candidate_config.digest,
        bundle.candidates,
        bundle.pose_table,
    )
    admission = _admit()

    features = build_public_route_features(
        episode=_episode(),
        state=state,
        bundle=bundle,
        admission=admission,
        map_config=config,
    )

    assert len(features) == 1
    assert features[0].candidate_sha256 == bundle.candidates[0].digest()
    assert features[0].geometry_available
    assert sum(features[0].route_spatial_histogram) == 1.0
    assert sum(features[0].route_altitude_histogram) == 1.0
    assert features[0].communication_graph_connected
    assert len(features[0].vector()) == 83
    assert features[0].hold_agent_fraction == 0.0
    assert features[0].spatial_novelty_fraction == 1.0
    assert features[0].altitude_novelty_fraction == 1.0
    assert features[0].revisit_fraction == 0.0


def test_public_route_novelty_falls_after_bins_are_visited() -> None:
    config, state, bundle, _agents = _fixture()
    candidate_config = OnlineCandidateConfig()
    bundle = OnlineCandidateBundle(
        bundle.map_state_sha256,
        candidate_config.digest,
        bundle.candidates,
        bundle.pose_table,
    )
    admission = _admit()
    initial = build_public_route_features(
        episode=_episode(),
        state=state,
        bundle=bundle,
        admission=admission,
        map_config=config,
    )[0]
    visited = PublicSearchProgress(
        visited_spatial_histogram=tuple(
            float(value > 0.0) for value in initial.route_spatial_histogram
        ),
        visited_altitude_histogram=tuple(
            float(value > 0.0) for value in initial.route_altitude_histogram
        ),
    )
    repeated = build_public_route_features(
        episode=_episode(),
        state=state,
        bundle=bundle,
        admission=admission,
        map_config=config,
        search_progress=visited,
    )[0]

    assert repeated.spatial_novelty_fraction == 0.0
    assert repeated.altitude_novelty_fraction == 0.0
    assert repeated.revisit_fraction == 1.0


def test_public_route_novelty_stays_bounded_across_many_bins() -> None:
    config, state, bundle, _agents = _fixture()
    original = bundle.candidates[0]
    pose_table = tuple(
        replace(
            bundle.pose_table[index % len(bundle.pose_table)],
            pose_id=f"novelty-{index}",
            position_w_m=(
                config.bounds_min_w_m[0] + 1.0 + 2.0 * index,
                config.bounds_min_w_m[1] + 1.0 + 3.0 * index,
                config.bounds_min_w_m[2] + 1.0 + index,
            ),
            altitude_band=index % 4,
        )
        for index in range(7)
    )
    candidate = replace(
        original,
        agent_route_pose_ids=(
            tuple(pose.pose_id for pose in pose_table[:4]),
            tuple(pose.pose_id for pose in pose_table[4:]),
        ),
        agent_route_headings_deg=((0.0,) * 4, (0.0,) * 3),
        agent_communication_pose_ids=(),
    )
    candidate_config = OnlineCandidateConfig()
    many_bin_bundle = OnlineCandidateBundle(
        bundle.map_state_sha256,
        candidate_config.digest,
        (candidate,),
        pose_table,
    )
    admission = replace(
        _admit(),
        candidate_bundle_sha256=many_bin_bundle.digest,
        records=(
            replace(
                _admit().records[0],
                candidate_digest=candidate.digest(),
            ),
        ),
    )

    features = build_public_route_features(
        episode=_episode(),
        state=state,
        bundle=many_bin_bundle,
        admission=admission,
        map_config=config,
    )[0]

    assert features.spatial_novelty_fraction == 1.0
    assert features.altitude_novelty_fraction == 1.0
    assert features.revisit_fraction == 0.0


def test_online_admission_rejects_unknown_or_occupied_segment() -> None:
    admission = _admit(blocked=True)
    assert admission.legal_mask == (False,)
    assert "segment_not_observed_free:0:0" in admission.records[0].reasons


def test_online_admission_rejects_inter_agent_collision() -> None:
    config, state, bundle, agents = _fixture(collision=True)
    agents = (agents[0], replace(agents[1], position_w_m=(1.5, 1.5, 1.5)))
    candidate_config = OnlineCandidateConfig()
    bundle = OnlineCandidateBundle(
        bundle.map_state_sha256,
        candidate_config.digest,
        bundle.candidates,
        bundle.pose_table,
    )
    admission = admit_online_candidate_bundle(
        episode=_episode(),
        state=state,
        agents=agents,
        bundle=bundle,
        map_config=config,
        candidate_config=candidate_config,
        cooperation_required=True,
    )
    assert admission.legal_mask == (False,)
    assert "inter_agent_collision_risk:0-1" in admission.records[0].reasons


def test_online_admission_rejects_understated_candidate_cost() -> None:
    config, state, bundle, agents = _fixture()
    candidate_config = OnlineCandidateConfig()
    candidate = replace(bundle.candidates[0], expected_cost_s=1.0)
    bundle = OnlineCandidateBundle(
        state.digest, candidate_config.digest, (candidate,), bundle.pose_table
    )
    admission = admit_online_candidate_bundle(
        episode=_episode(),
        state=state,
        agents=agents,
        bundle=bundle,
        map_config=config,
        candidate_config=candidate_config,
        cooperation_required=True,
    )
    assert admission.legal_mask == (False,)
    assert "candidate_cost_understated" in admission.records[0].reasons


def test_online_admission_rejects_an_implicit_straight_line_return() -> None:
    config, state, bundle, agents = _fixture()
    candidate_config = OnlineCandidateConfig()
    original = bundle.candidates[0]
    candidate = replace(
        original,
        agent_route_pose_ids=(("goal-0",), ("goal-1",)),
        agent_route_headings_deg=((0.0,), (0.0,)),
        agent_communication_pose_ids=((), ()),
    )
    bundle = OnlineCandidateBundle(
        state.digest, candidate_config.digest, (candidate,), bundle.pose_table
    )

    admission = admit_online_candidate_bundle(
        episode=_episode(),
        state=state,
        agents=agents,
        bundle=bundle,
        map_config=config,
        candidate_config=candidate_config,
        cooperation_required=True,
    )

    assert admission.legal_mask == (False,)
    assert "route_missing_explicit_final_start:0" in admission.records[0].reasons
    assert "route_missing_explicit_final_start:1" in admission.records[0].reasons


def test_online_admission_accepts_safe_connected_rolling_frontier_endpoints() -> None:
    config, state, bundle, agents = _fixture()
    candidate_config = OnlineCandidateConfig(endpoint_mode="rolling-frontier")
    original = bundle.candidates[0]
    candidate = replace(
        original,
        agent_route_pose_ids=(("goal-0",), ("goal-1",)),
        agent_route_headings_deg=((0.0,), (0.0,)),
        agent_communication_pose_ids=(("goal-0",), ("goal-1",)),
    )
    rolling_bundle = OnlineCandidateBundle(
        state.digest,
        candidate_config.digest,
        (candidate,),
        bundle.pose_table,
    )

    admission = admit_online_candidate_bundle(
        episode=_episode(),
        state=state,
        agents=agents,
        bundle=rolling_bundle,
        map_config=config,
        candidate_config=candidate_config,
        cooperation_required=True,
    )

    assert admission.legal_mask == (True,)
    assert admission.records[0].communication_graph_connected
    assert admission.records[0].reasons == ()


def test_online_admission_rejects_all_hold_and_moving_hold_routes() -> None:
    config, state, bundle, agents = _fixture()
    candidate_config = OnlineCandidateConfig(endpoint_mode="rolling-frontier")
    hold_0 = OnlineViewPose(
        "hold-0",
        agents[0].position_w_m,
        (agents[0].position_w_m[0] + 1.0, *agents[0].position_w_m[1:]),
        1,
        0.0,
        (1, 1, 1),
        "hold",
    )
    hold_1 = OnlineViewPose(
        "hold-1",
        agents[1].position_w_m,
        (agents[1].position_w_m[0] + 1.0, *agents[1].position_w_m[1:]),
        1,
        0.0,
        (1, 5, 1),
        "hold",
    )
    original = bundle.candidates[0]
    all_hold = replace(
        original,
        agent_route_pose_ids=((hold_0.pose_id,), (hold_1.pose_id,)),
        agent_route_headings_deg=((hold_0.heading_deg,), (hold_1.heading_deg,)),
        agent_region_subtask_ids=(
            "hold:stationary-safe-relay",
            "hold:stationary-safe-relay",
        ),
        agent_communication_pose_ids=((hold_0.pose_id,), (hold_1.pose_id,)),
    )
    moving_hold = replace(
        original,
        agent_route_pose_ids=(("goal-0",), ("goal-1",)),
        agent_route_headings_deg=((0.0,), (0.0,)),
        agent_region_subtask_ids=("hold:undeclared-motion", "information:online-alt-1"),
        agent_communication_pose_ids=(("goal-0",), ("goal-1",)),
    )
    moving_hold_pose = replace(
        bundle.pose_table[0],
        pose_id="goal-0",
        viewpoint_kind="hold",
        expected_information_gain=0.0,
    )
    pose_table = (
        moving_hold_pose,
        *tuple(row for row in bundle.pose_table if row.pose_id != "goal-0"),
        hold_0,
        hold_1,
    )
    rolling_bundle = OnlineCandidateBundle(
        state.digest,
        candidate_config.digest,
        (all_hold, moving_hold),
        pose_table,
    )

    admission = admit_online_candidate_bundle(
        episode=_episode(),
        state=state,
        agents=agents,
        bundle=rolling_bundle,
        map_config=config,
        candidate_config=candidate_config,
        cooperation_required=True,
    )

    assert admission.legal_mask == (False, False)
    assert "joint_route_has_no_frontier_search" in admission.records[0].reasons
    assert "rolling_hold_not_stationary:0" in admission.records[1].reasons


def test_online_admission_evidence_preserves_raw_and_effective_decisions() -> None:
    admission = _admit()

    evidence = online_admission_evidence(
        admission,
        effective_legal_mask=(False,),
    )

    assert evidence["raw_legal_mask"] == [True]
    assert evidence["effective_legal_mask"] == [False]
    assert evidence["raw_admitted_candidate_count"] == 1
    assert evidence["effective_admitted_candidate_count"] == 0
    assert evidence["post_admission_filtered_candidate_count"] == 1
    assert evidence["records"][0]["minimum_obstacle_centre_clearance_m"] is None
    assert evidence["records"][0]["minimum_inter_agent_clearance_m"] is not None
    assert evidence["records"][0]["communication_graph_connected"] is True


def test_online_admission_evidence_counts_rejection_kinds() -> None:
    admission = _admit(blocked=True)

    evidence = online_admission_evidence(admission)

    assert evidence["reason_counts"]["segment_not_observed_free"] >= 1
    assert evidence["reason_counts"]["segment_obstacle_clearance"] >= 1


def test_online_admission_evidence_cannot_re_admit_a_rejected_route() -> None:
    admission = _admit(blocked=True)

    try:
        online_admission_evidence(admission, effective_legal_mask=(True,))
    except ValueError as error:
        assert "cannot admit a rejected route" in str(error)
    else:
        raise AssertionError("post-admission evidence re-admitted a rejected route")
