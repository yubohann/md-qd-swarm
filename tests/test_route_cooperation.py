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
            ViewPose("east-2", Vec3(4.0, 0.0, 1.0), Vec3(5.0, 0.0, 1.0), "east", 0),
            ViewPose("north-1", Vec3(10.0, 2.0, 1.0), Vec3(10.0, 3.0, 1.0), "north", 0),
            ViewPose("north-2", Vec3(10.0, 4.0, 1.0), Vec3(10.0, 5.0, 1.0), "north", 0),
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
    assert not audit.geometry_preflight_admitted
    assert audit.translated_similar_pairs == ((0, 1),)
    assert audit.reversed_alignment_pairs == ((0, 1),)


def test_distinct_pose_ids_at_the_same_position_are_not_exclusive_work() -> None:
    catalogue, episode = cooperation_fixture()
    audit = audit_route_cooperation(
        episode,
        catalogue,
        (("alias-a",), ("alias-b",)),
    )
    assert not audit.geometry_preflight_admitted
    assert not audit.coverage_decomposition


def test_divergent_routes_with_exclusive_work_pass_geometry_preflight() -> None:
    catalogue, episode = cooperation_fixture()
    audit = audit_route_cooperation(
        episode,
        catalogue,
        (("forward-0",), ("diverge-1",)),
    )
    assert audit.geometry_preflight_admitted
    assert audit.route_diversity
    assert audit.coverage_decomposition
    assert audit.potential_contact_graph_connected


def test_rotated_copy_of_same_route_shape_is_rejected() -> None:
    catalogue, episode = cooperation_fixture()
    audit = audit_route_cooperation(
        episode,
        catalogue,
        (("forward-0", "east-2"), ("north-1", "north-2")),
    )
    assert not audit.geometry_preflight_admitted
    assert audit.rigid_shape_similar_pairs == ((0, 1),)


def test_small_detour_does_not_hide_a_translated_route_template() -> None:
    catalogue, episode = cooperation_fixture()
    extra = (
        ViewPose("a-20", Vec3(20.0, 0.0, 1.0), Vec3(21.0, 0.0, 1.0), "x", 0),
        ViewPose("a-40", Vec3(40.0, 0.0, 1.0), Vec3(41.0, 0.0, 1.0), "x", 0),
        ViewPose("b-30", Vec3(30.0, 0.0, 1.0), Vec3(31.0, 0.0, 1.0), "x", 0),
        ViewPose("b-detour", Vec3(30.0, 2.0, 1.0), Vec3(31.0, 2.0, 1.0), "x", 0),
        ViewPose("b-back", Vec3(30.0, 0.0, 1.0), Vec3(31.0, 0.0, 1.0), "x", 0),
        ViewPose("b-50", Vec3(50.0, 0.0, 1.0), Vec3(51.0, 0.0, 1.0), "x", 0),
    )
    expanded = SceneCatalogue(
        catalogue.scene_id,
        catalogue.layout_hash,
        catalogue.overlay_hash,
        catalogue.support_sites,
        (*catalogue.viewposes, *extra),
        bounds_min=Vec3(-10.0, -10.0, 0.0),
        bounds_max=Vec3(60.0, 110.0, 10.0),
    )
    audit = audit_route_cooperation(
        episode,
        expanded,
        (("a-20", "a-40"), ("b-30", "b-detour", "b-back", "b-50")),
    )
    assert not audit.geometry_preflight_admitted
    assert audit.translated_similar_pairs == ((0, 1),)
    assert audit.pairwise_translation_overlap_fractions[0][1] >= 0.8
