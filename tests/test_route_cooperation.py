from md_qd_swarm.contracts import EpisodeSpec, ScenarioSpec, Vec3, ViewPose
from md_qd_swarm.route_cooperation import audit_route_cooperation
from md_qd_swarm.scene.catalogue import SceneCatalogue, SupportSite


def cooperation_fixture() -> tuple[SceneCatalogue, EpisodeSpec]:
    catalogue = SceneCatalogue(
        "cooperation-scene",
        "cooperation-layout",
        "cooperation-overlay",
        (
            SupportSite(
                "support",
                "center",
                "relay",
                Vec3(5.0, 2.0, 1.0),
                1.0,
                2.0,
            ),
        ),
        (
            ViewPose("start-0", Vec3(0.0, 0.0, 1.0), Vec3(1.0, 0.0, 1.0), "west", 0),
            ViewPose("start-1", Vec3(10.0, 0.0, 1.0), Vec3(9.0, 0.0, 1.0), "east", 0),
            ViewPose("forward-0", Vec3(2.0, 0.0, 1.0), Vec3(3.0, 0.0, 1.0), "west", 0),
            ViewPose("reverse-1", Vec3(8.0, 0.0, 1.0), Vec3(7.0, 0.0, 1.0), "east", 0),
            ViewPose("diverge-1", Vec3(10.0, 4.0, 1.0), Vec3(9.0, 4.0, 1.0), "east", 0),
            ViewPose("alias-a", Vec3(5.0, 5.0, 1.0), Vec3(5.0, 6.0, 1.0), "center", 0),
            ViewPose("alias-b", Vec3(5.0, 5.0, 1.0), Vec3(5.0, 6.0, 1.0), "center", 0),
        ),
    )
    scenario = ScenarioSpec(
        catalogue.scene_id,
        catalogue.layout_hash,
        catalogue.overlay_hash,
        catalogue.content_hash,
        3,
        8,
        "dispersed",
        "low",
        "balanced-3d",
        0,
        0.0,
        0.0,
    )
    episode = EpisodeSpec.from_scenario(
        scenario,
        fleet_size=2,
        agent_start_pose_ids=("start-0", "start-1"),
        recognition_range_m=10.0,
        camera_pitch_deg=0.0,
        time_budget_s=120.0,
        communication="full",
    )
    return catalogue, episode


def test_reversed_translated_route_shapes_are_rejected() -> None:
    catalogue, episode = cooperation_fixture()
    audit = audit_route_cooperation(
        episode,
        catalogue,
        (("forward-0",), ("reverse-1",)),
    )
    assert not audit.planned_cooperation_admitted
    assert audit.translated_similar_pairs == ((0, 1),)
    assert audit.reversed_alignment_pairs == ((0, 1),)


def test_distinct_pose_ids_at_the_same_position_are_not_exclusive_work() -> None:
    catalogue, episode = cooperation_fixture()
    audit = audit_route_cooperation(
        episode,
        catalogue,
        (("alias-a",), ("alias-b",)),
    )
    assert not audit.planned_cooperation_admitted
    assert not audit.coverage_decomposition


def test_divergent_routes_with_contact_and_exclusive_work_are_admitted() -> None:
    catalogue, episode = cooperation_fixture()
    audit = audit_route_cooperation(
        episode,
        catalogue,
        (("forward-0",), ("diverge-1",)),
    )
    assert audit.planned_cooperation_admitted
    assert audit.route_diversity
    assert audit.coverage_decomposition
    assert audit.coordination_graph_connected
