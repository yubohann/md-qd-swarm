import inspect
from dataclasses import replace
from statistics import fmean

import pytest

from md_qd_swarm.contracts import EpisodeSpec, ScenarioSpec, TargetManifest
from md_qd_swarm.scene.catalogue import default_citylite_catalogue
from md_qd_swarm.taskgen.diagnostics import (
    audit_episode_visibility,
    distribution_diagnostics,
    vertical_spread_diagnostics,
)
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
        spatial_pattern="mixed",
        occlusion="medium",
        vertical_profile="balanced-3d",
        cluster_count=4,
        cluster_radius_m=4.0,
        cluster_fraction=0.5,
    )


def test_targets_are_3d_and_have_generation_witnesses() -> None:
    catalogue = default_citylite_catalogue()
    scenario = make_scenario()
    manifest = generate_targets(scenario, catalogue)
    assert len(manifest.targets) == 32
    assert manifest.scenario_hash == scenario.scenario_hash
    assert len({target.altitude_band for target in manifest.targets}) >= 3
    assert all(len(target.witness_pose_ids) >= 2 for target in manifest.targets)
    assert all(target.obstacle_clearance_m >= 0.75 for target in manifest.targets)
    assert len({round(target.position.z, 2) for target in manifest.targets}) > 4
    diagnostics = distribution_diagnostics(manifest)
    vertical = vertical_spread_diagnostics(manifest, catalogue)
    assert diagnostics.z_span_m > 8.0
    assert diagnostics.unique_z_count == 32
    assert diagnostics.occupied_altitude_band_count >= 3
    assert vertical.normalized_z_span >= 0.20
    assert vertical.normalized_z_standard_deviation >= 0.05
    assert sum(vertical.actual_altitude_band_counts.values()) == 32
    for target in manifest.targets:
        support = next(
            site
            for site in catalogue.support_sites
            if site.region == target.region and site.structure_type == target.structure_type
        )
        assert (
            support.center.z - support.height_m / 2.0 + 0.75
            <= target.position.z
            <= support.center.z + support.height_m / 2.0 - 0.75
        )
        witnesses = {
            pose.pose_id
            for pose in catalogue.legal_viewposes()
            if catalogue.line_of_sight_clear(pose.position, target.position)
        }
        assert set(target.witness_pose_ids) == witnesses


def test_height_is_bound_to_structure_and_not_scene_global() -> None:
    catalogue = default_citylite_catalogue()
    manifest = generate_targets(make_scenario(), catalogue)
    mismatches = []
    for target in manifest.targets:
        support = next(
            site
            for site in catalogue.support_sites
            if site.region == target.region and site.structure_type == target.structure_type
        )
        mismatches.append(
            target.position.z
            < support.center.z - support.height_m / 2.0 + 0.75
            or target.position.z
            > support.center.z + support.height_m / 2.0 - 0.75
        )
    assert not any(mismatches)
    # The low rubble/alley structures must not carry high-band targets.
    low_structures = {"alley", "rubble-edge"}
    assert all(
        target.altitude_band < 2
        for target in manifest.targets
        if target.structure_type in low_structures
    )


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
    with pytest.raises(ValueError, match="legal three-dimensional candidates"):
        generate_targets(empty_scenario, empty_catalogue)


def test_spatial_pattern_is_real_and_scenario_bound() -> None:
    catalogue = default_citylite_catalogue()
    scenario = make_scenario(32)
    dispersed = replace(
        scenario,
        spatial_pattern="dispersed",
        cluster_count=0,
        cluster_radius_m=0.0,
        cluster_fraction=0.0,
    )
    clustered = replace(
        scenario,
        spatial_pattern="clustered",
        cluster_fraction=1.0,
    )
    assert clustered.scenario_hash != scenario.scenario_hash
    dispersed_metrics = distribution_diagnostics(generate_targets(dispersed, catalogue))
    mixed_metrics = distribution_diagnostics(generate_targets(scenario, catalogue))
    clustered_metrics = distribution_diagnostics(generate_targets(clustered, catalogue))
    assert (
        dispersed_metrics.mean_nearest_neighbour_3d_m
        > mixed_metrics.mean_nearest_neighbour_3d_m
        > clustered_metrics.mean_nearest_neighbour_3d_m
    )
    assert (
        dispersed_metrics.close_pair_fraction_5m
        < mixed_metrics.close_pair_fraction_5m
        < clustered_metrics.close_pair_fraction_5m
    )


def test_vertical_profiles_change_continuous_three_dimensional_distribution() -> None:
    catalogue = default_citylite_catalogue()
    scenario = make_scenario(32)
    manifests = {
        profile: generate_targets(replace(scenario, vertical_profile=profile), catalogue)
        for profile in ("low-heavy", "balanced-3d", "high-access")
    }
    means = {
        profile: fmean(target.position.z for target in manifest.targets)
        for profile, manifest in manifests.items()
    }
    assert means["low-heavy"] < means["balanced-3d"] < means["high-access"]
    for manifest in manifests.values():
        diagnostics = distribution_diagnostics(manifest)
        assert diagnostics.occupied_altitude_band_count >= 3
        assert diagnostics.unique_z_count == 32
        assert diagnostics.z_span_m > 8.0


def test_occlusion_strata_come_from_geometry_not_target_index() -> None:
    catalogue = default_citylite_catalogue()
    scenario = make_scenario(32)
    manifests = {
        level: generate_targets(replace(scenario, occlusion=level), catalogue)
        for level in ("low", "medium", "high")
    }
    mean_occlusion = {
        level: fmean(target.occlusion_ratio for target in manifest.targets)
        for level, manifest in manifests.items()
    }
    assert mean_occlusion["low"] < mean_occlusion["medium"] < mean_occlusion["high"]
    for level, manifest in manifests.items():
        assert {target.occlusion_level for target in manifest.targets} == {level}
        assert all(
            target.blocked_pose_count
            == target.eligible_pose_count - len(target.witness_pose_ids)
            for target in manifest.targets
        )


def test_episode_visibility_admission_prevents_hidden_2d_collapse() -> None:
    catalogue = default_citylite_catalogue()
    scenario = replace(
        make_scenario(64),
        spatial_pattern="clustered",
        cluster_radius_m=6.0,
        cluster_fraction=1.0,
        occlusion="low",
    )
    manifest = generate_targets(scenario, catalogue)
    episode = EpisodeSpec.from_scenario(
        scenario,
        episode_seed=7,
        fleet_size=4,
        agent_start_pose_ids=tuple(pose.pose_id for pose in catalogue.legal_viewposes()[:4]),
        recognition_range_m=6.0,
        camera_pitch_deg=0.0,
        time_budget_s=300.0,
        communication="delayed",
    )
    audit = audit_episode_visibility(manifest, episode, catalogue)
    # N1 is sensor-dependent; assert the admission boundary rather than a
    # brittle count that changes when the frozen public ViewPose lattice is
    # refined.  This clustered/low-range arm must remain a rejected calibration
    # task while retaining a genuinely three-dimensional visible subset.
    assert 0 < audit.n1_count < audit.n0_count
    assert 0.0 < audit.n1_ratio < audit.minimum_n1_ratio
    assert audit.visible_altitude_band_count == 3
    assert not audit.admitted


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
    with pytest.raises(ValueError, match="incorrect visibility witnesses"):
        validate_manifest(scenario, catalogue, forged_manifest)


def test_nominal_altitude_labels_cannot_hide_a_thin_z_layer() -> None:
    catalogue = default_citylite_catalogue()
    scenario = make_scenario(8)
    manifest = generate_targets(scenario, catalogue)
    thin_targets = tuple(
        replace(
            target,
            position=replace(target.position, z=2.0 + index * 0.01),
            altitude_band=index % 4,
        )
        for index, target in enumerate(manifest.targets)
    )
    forged = TargetManifest(
        manifest.scenario_hash,
        thin_targets,
        manifest.generator_version,
    )
    with pytest.raises(ValueError, match="altitude_band contradicts its actual z"):
        validate_manifest(scenario, catalogue, forged)


def test_manifest_and_n1_audit_reject_contract_mismatches() -> None:
    catalogue = default_citylite_catalogue()
    scenario = make_scenario(8)
    manifest = generate_targets(scenario, catalogue)
    with pytest.raises(ValueError, match="altitude_band"):
        replace(manifest.targets[0], altitude_band=4)
    forged_manifest = TargetManifest(
        manifest.scenario_hash,
        (
            replace(
                manifest.targets[0],
                position=replace(manifest.targets[0].position, x=100.0),
            ),
            *manifest.targets[1:],
        ),
        manifest.generator_version,
    )
    with pytest.raises(ValueError, match="outside scene bounds"):
        validate_manifest(scenario, catalogue, forged_manifest)
    other_scenario = replace(scenario, seed=scenario.seed + 1)
    other_episode = EpisodeSpec.from_scenario(
        other_scenario,
        fleet_size=1,
        agent_start_pose_ids=("start-0",),
        recognition_range_m=14.0,
        camera_pitch_deg=0.0,
        time_budget_s=300.0,
        communication="full",
    )
    with pytest.raises(ValueError, match="not bound"):
        audit_episode_visibility(manifest, other_episode, catalogue)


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
