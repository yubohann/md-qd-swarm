import inspect
from dataclasses import replace

import pytest

from md_qd_swarm.contracts import EpisodeSpec, ScenarioSpec, TargetManifest
from md_qd_swarm.scene.catalogue import default_citylite_catalogue
from md_qd_swarm.taskgen.generator import generate_targets, validate_manifest


def make_scenario(count: int = 32) -> ScenarioSpec:
    catalogue = default_citylite_catalogue()
    return ScenarioSpec(
        scene_id=catalogue.scene_id,
        layout_hash=catalogue.layout_hash,
        overlay_hash=catalogue.overlay_hash,
        catalogue_hash=catalogue.content_hash,
        seed=2026072401,
        target_count=count,
        density="mixed",
        occlusion="medium",
        vertical_profile="stratified-4",
    )


def test_targets_are_3d_and_have_generation_witnesses() -> None:
    catalogue = default_citylite_catalogue()
    scenario = make_scenario()
    manifest = generate_targets(scenario, catalogue)
    assert len(manifest.targets) == 32
    assert manifest.scenario_hash == scenario.scenario_hash
    assert {target.altitude_band for target in manifest.targets} == {0, 1, 2, 3}
    assert all(len(target.witness_pose_ids) >= 2 for target in manifest.targets)
    assert all(target.obstacle_clearance_m >= 0.75 for target in manifest.targets)
    assert len({round(target.position.z, 2) for target in manifest.targets}) > 4
    for target in manifest.targets:
        witnesses = {
            pose.pose_id
            for pose in catalogue.legal_viewposes()
            if pose.visible_at_any_heading(target.position, scenario.generation_visibility)
            and catalogue.line_of_sight_clear(pose.position, target.position)
        }
        assert set(target.witness_pose_ids).issubset(witnesses)


def test_generation_is_deterministic_and_episode_independent() -> None:
    catalogue = default_citylite_catalogue()
    scenario = make_scenario(8)
    first = generate_targets(scenario, catalogue)
    second = generate_targets(scenario, catalogue)
    assert first.as_dict() == second.as_dict()

    # Episode changes may alter N1-N5, never N0 or target identity.
    EpisodeSpec.from_scenario(
        scenario,
        fleet_size=1,
        agent_start_pose_ids=("start-0",),
        recognition_range_m=6.0,
        camera_pitch_deg=0.0,
        time_budget_s=120.0,
        communication="full",
    )
    EpisodeSpec.from_scenario(
        scenario,
        fleet_size=8,
        agent_start_pose_ids=tuple(f"start-{index}" for index in range(8)),
        recognition_range_m=14.0,
        camera_pitch_deg=30.0,
        time_budget_s=600.0,
        communication="limited",
    )
    assert generate_targets(scenario, catalogue).as_dict() == first.as_dict()
    assert tuple(inspect.signature(generate_targets).parameters) == ("scenario", "catalogue")


def test_generation_rejects_each_scene_content_mismatch() -> None:
    catalogue = default_citylite_catalogue()
    scenario = make_scenario(8)
    with pytest.raises(ValueError, match="layout_hash"):
        generate_targets(replace(scenario, layout_hash="wrong-layout"), catalogue)
    with pytest.raises(ValueError, match="overlay_hash"):
        generate_targets(replace(scenario, overlay_hash="wrong-overlay"), catalogue)
    modified_catalogue = replace(
        catalogue,
        viewposes=(
            replace(
                catalogue.viewposes[0],
                position=replace(catalogue.viewposes[0].position, x=999.0),
            ),
            *catalogue.viewposes[1:],
        ),
    )
    with pytest.raises(ValueError, match="catalogue_hash"):
        generate_targets(scenario, modified_catalogue)


def test_generator_does_not_invent_local_occupancy_floor() -> None:
    catalogue = default_citylite_catalogue()
    empty_sites = tuple(replace(site, occupancy=0.0) for site in catalogue.support_sites)
    empty_catalogue = replace(catalogue, support_sites=empty_sites)
    empty_scenario = replace(make_scenario(8), catalogue_hash=empty_catalogue.content_hash)
    with pytest.raises(ValueError, match="occupied structure"):
        generate_targets(empty_scenario, empty_catalogue)


def test_density_remains_scenario_bound() -> None:
    catalogue = default_citylite_catalogue()
    scenario = make_scenario(8)
    clustered = replace(scenario, density="clustered")
    assert clustered.scenario_hash != scenario.scenario_hash
    assert generate_targets(clustered, catalogue).as_dict() != generate_targets(
        scenario, catalogue
    ).as_dict()


def test_manifest_cannot_omit_the_declared_witness_evidence() -> None:
    catalogue = default_citylite_catalogue()
    scenario = make_scenario(8)
    manifest = generate_targets(scenario, catalogue)
    forged_target = replace(manifest.targets[0], witness_pose_ids=())
    forged_manifest = TargetManifest(
        manifest.scenario_hash,
        (forged_target, *manifest.targets[1:]),
        manifest.generator_version,
    )
    with pytest.raises(ValueError, match="complete valid witness set"):
        validate_manifest(scenario, catalogue, forged_manifest)


def test_manifest_and_catalogue_defensively_freeze_sequence_inputs() -> None:
    catalogue = default_citylite_catalogue()
    scenario = make_scenario(8)
    manifest = generate_targets(scenario, catalogue)

    mutable_targets = list(manifest.targets)
    copied_manifest = TargetManifest(
        manifest.scenario_hash,
        mutable_targets,
        manifest.generator_version,
    )
    manifest_hash = copied_manifest.manifest_hash
    mutable_targets.reverse()
    assert isinstance(copied_manifest.targets, tuple)
    assert copied_manifest.manifest_hash == manifest_hash

    mutable_sites = list(catalogue.support_sites)
    copied_catalogue = replace(
        catalogue,
        support_sites=mutable_sites,
    )
    catalogue_hash = copied_catalogue.content_hash
    mutable_sites.pop()
    assert isinstance(copied_catalogue.support_sites, tuple)
    assert copied_catalogue.content_hash == catalogue_hash
