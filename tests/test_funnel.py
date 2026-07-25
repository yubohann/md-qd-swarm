from dataclasses import replace
from types import SimpleNamespace

import pytest

from md_qd_swarm.contracts import EpisodeSpec, MethodSpec, ScenarioSpec, TargetManifest, Vec3
from md_qd_swarm.evaluator.funnel import evaluate_funnel
from md_qd_swarm.oracle.contracts import (
    FleetReachabilityResult,
    _constraint_check,
    _RouteMetrics,
    compute_bounded_oracle,
    compute_capacity_proxy,
    compute_exact_single_agent_oracle,
    compute_exact_two_agent_partition_oracle,
)
from md_qd_swarm.route_cooperation import audit_route_cooperation
from md_qd_swarm.runtime.receipts import LIFECYCLE, ActionToken, ReceiptBuilder
from md_qd_swarm.scene.catalogue import default_citylite_catalogue
from md_qd_swarm.taskgen.generator import generate_targets


def setup_case() -> tuple:
    catalogue = default_citylite_catalogue()
    scenario = ScenarioSpec(
        catalogue.scene_id,
        catalogue.layout_hash,
        catalogue.overlay_hash,
        catalogue.content_hash,
        2,
        8,
        "mixed",
        "low",
        "balanced-3d",
        4,
        4.0,
        0.5,
    )
    episode = EpisodeSpec.from_scenario(
        scenario,
        fleet_size=2,
        agent_start_pose_ids=tuple(
            pose.pose_id for pose in catalogue.legal_viewposes()[:2]
        ),
        recognition_range_m=14.0,
        camera_pitch_deg=0.0,
        camera_horizontal_fov_deg=120.0,
        camera_vertical_fov_deg=90.0,
        time_budget_s=600.0,
        communication="full",
    )
    manifest = generate_targets(scenario, catalogue)
    method = MethodSpec(episode.public_hash, "contextual-online-qd-rl", "Q1R1")
    ideal = FleetReachabilityResult(
        scenario.scenario_hash,
        episode.episode_hash,
        manifest.ids(),
        frozenset(),
        10.0,
        evidence_kind="test-certified-optimum",
        formal=True,
        optimality_gap=0.0,
    )
    return catalogue, scenario, episode, method, manifest, ideal


def token_for_pose(
    episode: EpisodeSpec,
    method: MethodSpec,
    catalogue,
    pose_id: str,
    *,
    target_position=None,
    heading_offset_deg: float = 0.0,
) -> ActionToken:
    pose = next(item for item in catalogue.legal_viewposes() if item.pose_id == pose_id)
    heading = (
        pose.heading_to_deg(target_position) if target_position is not None else pose.heading_deg
    ) + heading_offset_deg
    secondary = next(
        candidate
        for candidate in catalogue.legal_viewposes()
        if candidate.pose_id != pose_id
        and audit_route_cooperation(
            episode,
            catalogue,
            ((pose_id,), (candidate.pose_id,)),
        ).geometry_preflight_admitted
    )
    return ActionToken(
        action_id="selected-route",
        episode_hash=episode.episode_hash,
        episode_public_hash=episode.public_hash,
        method_hash=method.method_hash,
        context_hash="c" * 64,
        action_budget_s=episode.time_budget_s,
        descriptor=(0.2, 0.3, 0.4),
        agent_route_pose_ids=((pose_id,), (secondary.pose_id,)),
        agent_route_headings_deg=((heading,), (secondary.heading_deg,)),
    )


def n1_visible_target_pose(catalogue, episode: EpisodeSpec, manifest: TargetManifest):
    """Return a target/ViewPose pair visible under this EpisodeSpec sensor."""
    for target in manifest.targets:
        for pose in catalogue.legal_viewposes():
            if pose.visible_at_any_heading(
                target.position, episode.visibility
            ) and catalogue.line_of_sight_clear(pose.position, target.position):
                return target, pose
    raise AssertionError("fixture has no N1-visible target/ViewPose pair")


def test_funnel_is_nested_and_n3_is_private_geometric_projection() -> None:
    catalogue, scenario, episode, method, manifest, ideal = setup_case()
    target, witness = n1_visible_target_pose(catalogue, episode, manifest)
    token = token_for_pose(
        episode,
        method,
        catalogue,
        witness.pose_id,
        target_position=target.position,
    )
    report = evaluate_funnel(
        scenario, episode, manifest, ideal, catalogue, method=method, token=token
    )
    assert report.formal_n2_evidence
    assert not report.formal_benchmark_admission
    assert report.retained["N3"]
    assert target.target_id in report.retained["N3"]
    assert report.counts["N5"] == 0
    assert report.cooperation_audit is not None
    assert report.cooperation_audit.geometry_preflight_admitted
    assert report.action_admission is not None
    assert report.action_admission.admitted
    assert report.planned_coordination_preflight_admitted
    assert not report.formal_cooperation_evidence
    assert report.loss_sets["N0->N1"] == report.retained["N0"] - report.retained["N1"]
    levels = tuple(report.retained.values())
    assert all(right.issubset(left) for left, right in zip(levels[:-1], levels[1:], strict=True))


def test_funnel_rejects_routes_that_are_copies_after_translation() -> None:
    catalogue, scenario, episode, method, manifest, ideal = setup_case()
    poses = catalogue.legal_viewposes()
    token = ActionToken(
        action_id="translated-copies",
        episode_hash=episode.episode_hash,
        episode_public_hash=episode.public_hash,
        method_hash=method.method_hash,
        context_hash="c" * 64,
        action_budget_s=episode.time_budget_s,
        descriptor=(0.2, 0.3, 0.4),
        # Both agents fly the same four-metre vertical segment from translated starts.
        agent_route_pose_ids=((poses[8].pose_id,), (poses[9].pose_id,)),
        agent_route_headings_deg=((poses[8].heading_deg,), (poses[9].heading_deg,)),
    )
    with pytest.raises(ValueError, match="translated_similar_routes:0-1"):
        evaluate_funnel(
            scenario, episode, manifest, ideal, catalogue, method=method, token=token
        )


def test_explicit_noncooperative_baseline_is_scored_but_cannot_claim_cooperation() -> None:
    catalogue, scenario, episode, method, manifest, ideal = setup_case()
    baseline = replace(method, cooperation_requirement="diagnostic-only")
    poses = catalogue.legal_viewposes()
    token = ActionToken(
        action_id="noncooperative-baseline",
        episode_hash=episode.episode_hash,
        episode_public_hash=episode.public_hash,
        method_hash=baseline.method_hash,
        context_hash="c" * 64,
        action_budget_s=episode.time_budget_s,
        descriptor=(0.2, 0.3, 0.4),
        agent_route_pose_ids=((poses[8].pose_id,), (poses[9].pose_id,)),
        agent_route_headings_deg=((poses[8].heading_deg,), (poses[9].heading_deg,)),
    )
    report = evaluate_funnel(
        scenario, episode, manifest, ideal, catalogue, method=baseline, token=token
    )
    assert report.cooperation_requirement == "diagnostic-only"
    assert report.cooperation_audit is not None
    assert not report.cooperation_audit.geometry_preflight_admitted
    assert report.cooperation_audit.translated_similar_pairs == ((0, 1),)
    assert report.as_dict()["cooperation_audit"]["requirement"] == "diagnostic-only"


def test_cooperation_audit_rejects_duplicate_work_even_when_not_translated() -> None:
    catalogue, _scenario, episode, _method, _manifest, _ideal = setup_case()
    pose_id = catalogue.legal_viewposes()[4].pose_id
    audit = audit_route_cooperation(episode, catalogue, ((pose_id,), (pose_id,)))
    assert not audit.geometry_preflight_admitted
    assert not audit.coverage_decomposition
    assert set(audit.failure_reasons) == {
        "insufficient_exclusive_route_work:0",
        "insufficient_exclusive_route_work:1",
    }


def test_static_contact_graph_is_diagnostic_and_not_a_cooperation_claim() -> None:
    catalogue, _scenario, episode, _method, _manifest, _ideal = setup_case()
    poses = catalogue.legal_viewposes()
    disconnected = replace(episode, communication_range_m=0.01)
    audit = audit_route_cooperation(
        disconnected,
        catalogue,
        ((poses[2].pose_id,), (poses[4].pose_id,)),
    )
    assert audit.geometry_preflight_admitted
    assert audit.route_diversity
    assert audit.coverage_decomposition
    assert not audit.potential_contact_graph_connected
    assert not audit.failure_reasons


def test_funnel_n1_changes_with_sensor_but_n0_does_not() -> None:
    catalogue, scenario, episode, _method, manifest, ideal = setup_case()
    narrow = replace(
        episode,
        recognition_range_m=6.0,
        camera_pitch_deg=30.0,
        camera_horizontal_fov_deg=30.0,
        camera_vertical_fov_deg=30.0,
    )
    narrow_ideal = compute_capacity_proxy(scenario, narrow, manifest, catalogue)
    wide_report = evaluate_funnel(scenario, episode, manifest, ideal, catalogue)
    narrow_report = evaluate_funnel(scenario, narrow, manifest, narrow_ideal, catalogue)
    assert wide_report.retained["N0"] == narrow_report.retained["N0"] == manifest.ids()
    assert wide_report.retained["N1"] != narrow_report.retained["N1"]


def test_n3_uses_commanded_heading_not_only_waypoint_position() -> None:
    catalogue, scenario, episode, method, manifest, ideal = setup_case()
    target, witness = n1_visible_target_pose(catalogue, episode, manifest)
    pose_id = witness.pose_id
    aligned = token_for_pose(
        episode, method, catalogue, pose_id, target_position=target.position
    )
    reversed_token = token_for_pose(
        episode,
        method,
        catalogue,
        pose_id,
        target_position=target.position,
        heading_offset_deg=180.0,
    )
    aligned_report = evaluate_funnel(
        scenario, episode, manifest, ideal, catalogue, method=method, token=aligned
    )
    reversed_report = evaluate_funnel(
        scenario, episode, manifest, ideal, catalogue, method=method, token=reversed_token
    )
    assert target.target_id in aligned_report.retained["N3"]
    assert target.target_id not in reversed_report.retained["N3"]


def test_funnel_rejects_unknown_route_pose_instead_of_accepting_declared_targets() -> None:
    catalogue, scenario, episode, method, manifest, ideal = setup_case()
    token = token_for_pose(
        episode, method, catalogue, catalogue.legal_viewposes()[0].pose_id
    )
    token = replace(
        token,
        agent_route_pose_ids=(("not-a-public-viewpose",), ("not-a-public-viewpose",)),
    )
    with pytest.raises(ValueError, match="unknown public ViewPose"):
        evaluate_funnel(
            scenario, episode, manifest, ideal, catalogue, method=method, token=token
        )


def test_funnel_rejects_cross_episode_or_wrong_token_receipt() -> None:
    catalogue, scenario, episode, method, manifest, ideal = setup_case()
    token = token_for_pose(
        episode, method, catalogue, manifest.targets[0].witness_pose_ids[0]
    )
    builder = ReceiptBuilder(token, test_only_allow_direct_ids=True)
    for stage in LIFECYCLE:
        builder.advance(stage)
    receipt = builder.observe(manifest.ids(), manifest.ids(), 2.0).build()
    other_episode = replace(episode, episode_seed=episode.episode_seed + 1)
    with pytest.raises(ValueError, match="episode"):
        evaluate_funnel(
            scenario,
            other_episode,
            manifest,
            replace(ideal, episode_hash=other_episode.episode_hash),
            catalogue,
            method=method,
            token=token,
            receipts=(receipt,),
        )
    with pytest.raises(ValueError, match="selected action token"):
        evaluate_funnel(
            scenario,
            episode,
            manifest,
            ideal,
            catalogue,
            method=method,
            token=replace(token, action_id="different"),
            receipts=(receipt,),
        )


def test_capacity_proxy_cannot_claim_formal_n2() -> None:
    catalogue, scenario, episode, _method, manifest, ideal = setup_case()
    proxy = replace(
        ideal,
        evidence_kind="capacity-proxy-v1",
        formal=False,
        optimality_gap=None,
    )
    report = evaluate_funnel(scenario, episode, manifest, proxy, catalogue)
    assert report.n2_evidence_kind == "capacity-proxy-v1"
    assert not report.formal_benchmark_admission


def test_bounded_oracle_emits_coherent_routes_and_auditable_bounds() -> None:
    catalogue, scenario, episode, _method, manifest, _ideal = setup_case()
    result = compute_bounded_oracle(scenario, episode, manifest, catalogue)
    assert result.evidence_kind == "bounded-oracle-v1"
    assert not result.formal
    assert result.reachable_ids | result.unreachable_ids == manifest.ids()
    assert result.reachable_ids.isdisjoint(result.unresolved_ids)
    assert result.lower_bound_s is not None
    assert result.upper_bound_s is not None
    assert result.lower_bound_s <= result.upper_bound_s
    assert result.makespan_s == result.upper_bound_s
    assert result.constraint_status["executable"]
    assert result.constraint_status["cooperative_route_diversity"]
    assert result.constraint_status["cooperative_coverage_decomposition"]
    assert result.constraint_status["continuous_connectivity_preflight"]
    assert result.constraint_status["potential_contact_graph_connected"]
    assert result.constraint_status["cooperative_geometry_preflight"]
    assert not result.constraint_status["realized_cooperation_evidence"]
    route_target_ids = {
        target_id for route in result.agent_routes for target_id in route.target_ids
    }
    assert route_target_ids == result.reachable_ids
    assert all(route.return_to_base for route in result.agent_routes)


def test_bounded_oracle_does_not_hide_energy_in_unbound_episode() -> None:
    catalogue, scenario, episode, _method, manifest, _ideal = setup_case()
    constrained = replace(episode, energy_budget_j=1.0)
    result = compute_bounded_oracle(scenario, constrained, manifest, catalogue)
    assert result.episode_hash == constrained.episode_hash
    assert result.reachable_ids == frozenset()
    assert result.unresolved_ids == manifest.ids()
    assert result.agent_routes
    assert all(not route.target_ids for route in result.agent_routes)
    assert result.constraint_status["executable"]
    assert not result.constraint_status["cooperative_geometry_preflight"]


def test_funnel_rejects_bounded_oracle_without_executable_route_evidence() -> None:
    catalogue, scenario, episode, _method, manifest, _ideal = setup_case()
    result = compute_bounded_oracle(scenario, episode, manifest, catalogue)
    invalid = replace(result, constraint_status={**result.constraint_status, "executable": False})
    with pytest.raises(ValueError, match="not executable"):
        evaluate_funnel(scenario, episode, manifest, invalid, catalogue)


def test_exact_single_agent_oracle_cross_checks_bounded_route() -> None:
    catalogue, scenario, episode, _method, manifest, _ideal = setup_case()
    single = replace(episode, fleet_size=1, agent_start_pose_ids=(episode.agent_start_pose_ids[0],))
    exact = compute_exact_single_agent_oracle(scenario, single, manifest, catalogue)
    bounded = compute_bounded_oracle(scenario, single, manifest, catalogue)
    assert exact.evidence_kind == "exact-single-agent-v1"
    assert not exact.formal
    assert exact.optimality_gap == 0.0
    assert exact.solver_metadata["exact_within_cpu_model"]
    assert exact.reachable_ids == manifest.ids()
    assert exact.makespan_s is not None
    assert bounded.makespan_s is not None
    assert exact.makespan_s <= bounded.makespan_s + 1e-9
    assert exact.agent_routes[0].target_ids


def test_exact_single_agent_oracle_rejects_multi_agent_episode() -> None:
    catalogue, scenario, episode, _method, manifest, _ideal = setup_case()
    with pytest.raises(ValueError, match="fleet_size=1"):
        compute_exact_single_agent_oracle(scenario, episode, manifest, catalogue)


def test_exact_single_agent_preserves_unresolved_ids_when_budget_is_infeasible() -> None:
    catalogue, scenario, episode, _method, manifest, _ideal = setup_case()
    single = replace(
        episode,
        fleet_size=1,
        agent_start_pose_ids=(episode.agent_start_pose_ids[0],),
        energy_budget_j=1.0,
    )
    result = compute_exact_single_agent_oracle(scenario, single, manifest, catalogue)
    assert result.reachable_ids == frozenset()
    assert result.unresolved_ids == manifest.ids()
    assert result.agent_routes[0].target_ids == ()
    assert result.agent_routes[0].energy_j == 0.0


def test_exact_two_agent_partition_is_jointly_checked_and_auditable() -> None:
    catalogue, scenario, episode, _method, manifest, _ideal = setup_case()
    result = compute_exact_two_agent_partition_oracle(scenario, episode, manifest, catalogue)
    assert result.evidence_kind == "exact-two-agent-partition-v1"
    assert not result.formal
    assert result.constraint_status["executable"]
    assert result.constraint_status["collision_avoidance"]
    assert result.constraint_status["continuous_connectivity_preflight"]
    assert result.constraint_status["cooperative_route_diversity"]
    assert result.constraint_status["cooperative_coverage_decomposition"]
    assert result.constraint_status["potential_contact_graph_connected"]
    assert result.constraint_status["cooperative_geometry_preflight"]
    assert not result.constraint_status["realized_cooperation_evidence"]
    assert result.reachable_ids | result.unresolved_ids == manifest.ids()
    assert result.reachable_ids.isdisjoint(result.unresolved_ids)
    assert len(result.agent_routes) == 2
    route_ids = [target_id for route in result.agent_routes for target_id in route.target_ids]
    assert len(route_ids) == len(set(route_ids))
    assert set(route_ids) == result.reachable_ids
    assert result.solver_metadata["partition_evaluations"] > 0


def test_exact_two_agent_uses_per_agent_energy_budget() -> None:
    catalogue, scenario, episode, _method, manifest, _ideal = setup_case()
    constrained = replace(episode, energy_budget_j=1.0)
    result = compute_exact_two_agent_partition_oracle(
        scenario, constrained, manifest, catalogue
    )
    assert result.reachable_ids == frozenset()
    assert result.unresolved_ids == manifest.ids()
    assert len(result.agent_routes) == 2
    assert all(route.target_ids == () for route in result.agent_routes)
    assert all(route.energy_j <= constrained.energy_budget_j / 2.0 for route in result.agent_routes)
    assert result.constraint_status["executable"]
    assert not result.constraint_status["cooperative_geometry_preflight"]


def test_exact_two_agent_partition_rejects_oversized_instances() -> None:
    catalogue, scenario, episode, _method, manifest, _ideal = setup_case()
    with pytest.raises(ValueError, match="at most 7 targets"):
        compute_exact_two_agent_partition_oracle(
            scenario, episode, manifest, catalogue, max_targets=7
        )


def test_funnel_rejects_tampered_exact_oracle_route_evidence() -> None:
    catalogue, scenario, episode, _method, manifest, _ideal = setup_case()
    single = replace(episode, fleet_size=1, agent_start_pose_ids=(episode.agent_start_pose_ids[0],))
    result = compute_exact_single_agent_oracle(scenario, single, manifest, catalogue)
    tampered = replace(
        result,
        reachable_ids=frozenset(),
        unreachable_ids=manifest.ids(),
    )
    with pytest.raises(ValueError, match="route evidence does not match"):
        evaluate_funnel(scenario, single, manifest, tampered, catalogue)


def test_funnel_rejects_receipt_over_the_authorized_action_budget() -> None:
    catalogue, scenario, episode, method, manifest, ideal = setup_case()
    token = token_for_pose(
        episode, method, catalogue, manifest.targets[0].witness_pose_ids[0]
    )
    token = replace(token, action_budget_s=1.0)
    builder = ReceiptBuilder(token, test_only_allow_direct_ids=True)
    for stage in LIFECYCLE:
        builder.advance(stage)
    receipt = builder.observe(set(), set(), 2.0).build()
    with pytest.raises(ValueError, match="route_time_budget_exceeded"):
        evaluate_funnel(
            scenario,
            episode,
            manifest,
            ideal,
            catalogue,
            method=method,
            token=token,
            receipts=(receipt,),
        )


def test_funnel_rejects_manifest_that_is_not_the_frozen_scenario_output() -> None:
    catalogue, scenario, episode, _method, manifest, ideal = setup_case()
    reordered = TargetManifest(
        manifest.scenario_hash,
        tuple(reversed(manifest.targets)),
        manifest.generator_version,
    )
    with pytest.raises(ValueError, match="deterministic frozen scenario output"):
        evaluate_funnel(scenario, episode, reordered, ideal, catalogue)


def test_funnel_rejects_oracle_reachability_claims_outside_n1() -> None:
    catalogue, scenario, episode, _method, manifest, ideal = setup_case()
    narrow = replace(
        episode,
        recognition_range_m=6.0,
        camera_pitch_deg=30.0,
        camera_horizontal_fov_deg=30.0,
        camera_vertical_fov_deg=30.0,
    )
    inconsistent = replace(ideal, episode_hash=narrow.episode_hash)
    with pytest.raises(ValueError, match="outside N1"):
        evaluate_funnel(scenario, narrow, manifest, inconsistent, catalogue)


def test_bounded_oracle_rejects_crossing_between_one_second_samples() -> None:
    catalogue, scenario, episode, _method, _manifest, _ideal = setup_case()
    first_start = Vec3(-2.0, 0.0, 3.0)
    second_start = Vec3(0.0, -2.0, 3.0)
    first_end = Vec3(2.0, 0.0, 3.0)
    second_end = Vec3(0.0, 2.0, 3.0)

    def crossing_route(first: Vec3, second: Vec3) -> _RouteMetrics:
        return _RouteMetrics((), (), (), ((0.0, 1.0, first, second),), 4.0, 1.0, 0.0)

    valid, collision_ok, _communication_ok, clearance, _bytes = _constraint_check(
        (
            crossing_route(first_start, first_end),
            crossing_route(second_start, second_end),
        ),
        (SimpleNamespace(position=first_start), SimpleNamespace(position=second_start)),
        episode,
    )
    assert not valid
    assert not collision_ok
    assert clearance == 0.0


def test_bounded_oracle_nested_fleets_do_not_lose_reachable_targets() -> None:
    catalogue, scenario, episode, _method, manifest, _ideal = setup_case()
    starts = tuple(pose.pose_id for pose in catalogue.legal_viewposes())
    reachable_by_fleet = {}
    metadata_by_fleet = {}
    for fleet_size in (1, 2, 4, 8):
        fleet_episode = EpisodeSpec.from_scenario(
            scenario,
            fleet_size=fleet_size,
            agent_start_pose_ids=starts[:fleet_size],
            recognition_range_m=episode.recognition_range_m,
            camera_pitch_deg=episode.camera_pitch_deg,
            camera_horizontal_fov_deg=episode.camera_horizontal_fov_deg,
            camera_vertical_fov_deg=episode.camera_vertical_fov_deg,
            time_budget_s=episode.time_budget_s,
            communication=episode.communication,
        )
        result = compute_bounded_oracle(scenario, fleet_episode, manifest, catalogue)
        assert result.unresolved_ids == manifest.ids() - result.reachable_ids
        assert result.reachable_ids.isdisjoint(result.unresolved_ids)
        reachable_by_fleet[fleet_size] = result.reachable_ids
        metadata_by_fleet[fleet_size] = result.solver_metadata
    for smaller, larger in zip((1, 2, 4), (2, 4, 8), strict=True):
        assert reachable_by_fleet[smaller].issubset(reachable_by_fleet[larger])
    assert metadata_by_fleet[8]["nested_fleet_parent_size"] in (None, 4)
