from dataclasses import replace

from md_qd_swarm.contracts import EpisodeSpec, ScenarioSpec, Vec3, ViewPose
from md_qd_swarm.evaluator.action_admission import (
    _contact_intervals,
    _Segment,
    _temporal_arrivals,
    _Timeline,
    admit_action,
)
from md_qd_swarm.route_cooperation import audit_route_cooperation
from md_qd_swarm.runtime.receipts import ActionToken
from md_qd_swarm.scene.catalogue import SceneCatalogue, SupportSite


def _catalogue() -> SceneCatalogue:
    def pose(pose_id: str, x: float) -> ViewPose:
        return ViewPose(
            pose_id,
            Vec3(x, 0.0, 1.0),
            Vec3(x + 1.0, 0.0, 1.0),
            "corridor",
            0,
        )

    return SceneCatalogue(
        "action-scene",
        "action-layout",
        "action-overlay",
        (
            SupportSite(
                "remote-support",
                "remote",
                "facade",
                Vec3(0.0, 100.0, 5.0),
                1.0,
                2.0,
            ),
        ),
        (
            pose("start-a", 0.0),
            pose("a-meet", 5.0),
            pose("start-b", 10.0),
            pose("b-far", 20.0),
            pose("b-meet", 5.0),
            pose("end", 10.0),
        ),
        bounds_min=Vec3(-5.0, -5.0, 0.0),
        bounds_max=Vec3(30.0, 110.0, 10.0),
    )


def _episode(catalogue: SceneCatalogue, *, fleet_size: int = 2) -> EpisodeSpec:
    scenario = ScenarioSpec(
        catalogue.scene_id,
        catalogue.layout_hash,
        catalogue.overlay_hash,
        catalogue.content_hash,
        1,
        8,
        "dispersed",
        "low",
        "balanced-3d",
        0,
        0.0,
        0.0,
    )
    starts = ("start-a", "start-b")[:fleet_size]
    return EpisodeSpec.from_scenario(
        scenario,
        fleet_size=fleet_size,
        agent_start_pose_ids=starts,
        recognition_range_m=10.0,
        camera_pitch_deg=0.0,
        time_budget_s=120.0,
        communication="full",
    )


def _token(
    episode: EpisodeSpec,
    routes: tuple[tuple[str, ...], ...],
    headings: tuple[tuple[float, ...], ...],
    *,
    budget_s: float = 120.0,
) -> ActionToken:
    return ActionToken(
        "route",
        episode.episode_hash,
        episode.public_hash,
        "a" * 64,
        "b" * 64,
        budget_s,
        (0.2, 0.3, 0.4),
        routes,
        headings,
    )


def test_spatial_crossing_at_different_times_is_not_a_timed_contact() -> None:
    catalogue = _catalogue()
    episode = replace(_episode(catalogue), communication_range_m=2.0)
    routes = (("a-meet", "start-a"), ("b-far", "b-meet", "start-b"))
    headings = ((0.0, 180.0), (0.0, 180.0, 0.0))
    geometry = audit_route_cooperation(episode, catalogue, routes)
    admission = admit_action(episode, _token(episode, routes, headings), catalogue)

    assert geometry.geometry_preflight_admitted
    assert geometry.potential_contact_graph_connected
    assert admission.admitted
    assert not admission.timed_contact_graph_connected
    assert admission.minimum_agent_clearance_m is not None
    assert admission.minimum_agent_clearance_m >= 5.0


def test_declared_action_budget_cannot_hide_round_trip_cost() -> None:
    catalogue = _catalogue()
    episode = _episode(catalogue, fleet_size=1)
    token = _token(episode, (("end",),), ((0.0,),), budget_s=1.0)
    admission = admit_action(episode, token, catalogue)

    assert not admission.admitted
    assert "route_time_budget_exceeded:0" in admission.failure_reasons
    assert admission.agent_route_duration_s[0] > token.action_budget_s


def test_action_token_cannot_claim_more_time_than_the_episode() -> None:
    catalogue = _catalogue()
    episode = _episode(catalogue, fleet_size=1)
    token = _token(
        episode,
        (("start-a",),),
        ((0.0,),),
        budget_s=episode.time_budget_s + 1.0,
    )

    admission = admit_action(episode, token, catalogue)

    assert not admission.admitted
    assert "action_budget_exceeds_episode" in admission.failure_reasons


def test_contact_interval_roots_are_scaled_by_segment_duration() -> None:
    stationary = _Timeline(Vec3(0.0, 0.0, 0.0), (), 0.0, 0.0, 0.0)
    moving = _Timeline(
        Vec3(-10.0, 0.0, 0.0),
        (_Segment(0.0, 10.0, Vec3(-10.0, 0.0, 0.0), Vec3(10.0, 0.0, 0.0)),),
        10.0,
        20.0,
        0.0,
    )

    assert _contact_intervals(stationary, moving, 2.0) == ((4.0, 6.0),)


def test_temporal_connectivity_must_work_from_every_agent() -> None:
    contacts = (
        (0, 1, 0.0, 1.0),
        (1, 2, 2.0, 3.0),
    )
    assert all(value is not None for value in _temporal_arrivals(3, contacts, 0.1))
    assert _temporal_arrivals(3, contacts, 0.1, source=2)[0] is None


def test_contact_shorter_than_packet_latency_is_not_temporal_connectivity() -> None:
    catalogue = _catalogue()
    parallel = (
        ViewPose(
            "parallel-start-b",
            Vec3(10.0, 1.75, 1.0),
            Vec3(9.0, 1.75, 1.0),
            "corridor",
            0,
        ),
        ViewPose(
            "parallel-end-a",
            Vec3(10.0, 0.0, 1.0),
            Vec3(9.0, 0.0, 1.0),
            "corridor",
            0,
        ),
        ViewPose(
            "parallel-end-b",
            Vec3(0.0, 1.75, 1.0),
            Vec3(1.0, 1.75, 1.0),
            "corridor",
            0,
        ),
    )
    expanded = SceneCatalogue(
        catalogue.scene_id,
        catalogue.layout_hash,
        catalogue.overlay_hash,
        catalogue.support_sites,
        (*catalogue.viewposes, *parallel),
        bounds_min=catalogue.bounds_min,
        bounds_max=catalogue.bounds_max,
    )
    episode = replace(
        _episode(expanded),
        agent_start_pose_ids=("start-a", "parallel-start-b"),
        communication_range_m=2.0,
        communication_latency_ms=1000.0,
    )
    token = _token(
        episode,
        (("parallel-end-a",), ("parallel-end-b",)),
        ((180.0,), (0.0,)),
    )

    admission = admit_action(episode, token, expanded)

    assert admission.admitted
    assert admission.minimum_agent_clearance_m == 1.75
    assert admission.contact_intervals_s
    assert all(
        end_s - begin_s < admission.communication_transfer_time_s
        for _first, _second, begin_s, end_s in admission.contact_intervals_s
    )
    assert admission.timed_contact_pairs == ()
    assert not admission.timed_contact_graph_connected
    assert admission.temporal_arrival_s == (0.0, None)
    assert admission.temporal_all_source_arrival_s == ((0.0, None), (None, 0.0))
