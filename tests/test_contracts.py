from dataclasses import replace

import pytest

from md_qd_swarm.contracts import (
    EpisodeSpec,
    MethodSpec,
    ScenarioSpec,
    Vec3,
    ViewPose,
    VisibilitySpec,
)
from md_qd_swarm.scene.catalogue import default_citylite_catalogue


def make_scenario(*, seed: int = 10, target_count: int = 8) -> ScenarioSpec:
    catalogue = default_citylite_catalogue()
    return ScenarioSpec(
        scene_id=catalogue.scene_id,
        layout_hash=catalogue.layout_hash,
        overlay_hash=catalogue.overlay_hash,
        catalogue_hash=catalogue.content_hash,
        seed=seed,
        target_count=target_count,
        spatial_pattern="mixed",
        occlusion="medium",
        vertical_profile="balanced-3d",
        cluster_count=4,
        cluster_radius_m=4.0,
        cluster_fraction=0.5,
    )


def make_episode(scenario: ScenarioSpec, **changes: object) -> EpisodeSpec:
    values: dict[str, object] = {
        "fleet_size": 2,
        "recognition_range_m": 6.0,
        "camera_pitch_deg": 0.0,
        "time_budget_s": 120.0,
        "communication": "full",
    }
    values.update(changes)
    values.setdefault(
        "agent_start_pose_ids",
        tuple(f"start-{index}" for index in range(int(values["fleet_size"]))),
    )
    return EpisodeSpec.from_scenario(scenario, **values)


def test_scenario_public_projection_hides_all_target_generation_parameters() -> None:
    scenario = make_scenario(seed=10)
    other = replace(
        make_scenario(seed=11, target_count=32),
        spatial_pattern="dispersed",
        occlusion="high",
        vertical_profile="high-access",
        cluster_count=0,
        cluster_radius_m=0.0,
        cluster_fraction=0.0,
        min_target_separation_m=3.5,
        max_structure_clearance_m=4.0,
        split_role="test",
        generator_version="private-generator-change",
    )
    assert scenario.scenario_hash != other.scenario_hash
    assert scenario.public_hash == other.public_hash
    assert set(scenario.canonical_dict(public=True)) == {
        "scene_id",
        "layout_hash",
        "overlay_hash",
        "catalogue_hash",
        "viewpose_version",
    }


def test_episode_identity_changes_without_changing_scenario_identity() -> None:
    scenario = make_scenario()
    small = make_episode(scenario, fleet_size=1, recognition_range_m=6.0)
    large = make_episode(
        scenario,
        fleet_size=8,
        recognition_range_m=14.0,
        camera_pitch_deg=30.0,
        communication="limited",
        time_budget_s=600.0,
    )
    assert small.scenario_hash == large.scenario_hash == scenario.scenario_hash
    assert small.episode_hash != large.episode_hash
    assert small.public_hash != large.public_hash


def test_episode_energy_budget_is_explicit_and_hashed() -> None:
    scenario = make_scenario()
    implicit = make_episode(scenario)
    explicit = make_episode(scenario, energy_budget_j=1234.0)
    assert implicit.energy_budget_j == 2 * 120.0 * 25.0
    assert explicit.energy_budget_j == 1234.0
    assert implicit.episode_hash != explicit.episode_hash
    assert implicit.public_hash != explicit.public_hash
    assert implicit.public_spec.energy_budget_j == implicit.energy_budget_j


def test_episode_rejects_unbound_or_malformed_scenario_hashes() -> None:
    scenario = make_scenario()
    with pytest.raises(ValueError, match="scenario_hash"):
        replace(make_episode(scenario), scenario_hash="forged")


def test_communication_profile_is_resolved_and_hashed() -> None:
    scenario = make_scenario()
    full = make_episode(scenario)
    delayed = make_episode(scenario, communication="delayed")
    assert full.communication_contract["bandwidth_kbps"] == 2048.0
    assert delayed.communication_latency_ms == 250.0
    assert delayed.episode_hash != full.episode_hash


def test_visual_profile_changes_episode_but_not_frozen_scenario_identity() -> None:
    scenario = make_scenario()
    clear = make_episode(scenario, visibility_profile="clear", minimum_rgb_contrast=0.05)
    haze = make_episode(scenario, visibility_profile="haze", minimum_rgb_contrast=0.05)
    smoke = make_episode(scenario, visibility_profile="smoke", minimum_rgb_contrast=0.10)
    assert clear.scenario_hash == haze.scenario_hash == smoke.scenario_hash
    assert len({clear.episode_hash, haze.episode_hash, smoke.episode_hash}) == 3
    assert haze.public_spec.visibility_profile == "haze"
    assert smoke.public_spec.minimum_rgb_contrast == 0.10


def test_method_arms_share_one_physical_episode_identity() -> None:
    scenario = make_scenario()
    episode = make_episode(scenario)
    qd_rl = MethodSpec(episode.public_hash, "contextual-online-qd-rl", "Q1R1")
    baseline = MethodSpec(episode.public_hash, "contextual-online-qd-rl", "Q0R0")
    assert qd_rl.method_hash != baseline.method_hash
    assert qd_rl.method_hash != replace(qd_rl, context_bins=4).method_hash
    assert qd_rl.method_hash != replace(
        qd_rl, cooperation_requirement="diagnostic-only"
    ).method_hash
    assert qd_rl.method_hash != replace(qd_rl, policy_abi_sha256="a" * 64).method_hash
    assert qd_rl.episode_public_hash == baseline.episode_public_hash == episode.public_hash
    assert episode.episode_hash == make_episode(scenario).episode_hash


def test_n1_can_union_over_yaw_without_ignoring_commanded_heading() -> None:
    pose = ViewPose("p0", Vec3(0.0, 0.0, 1.0), Vec3(1.0, 0.0, 1.0), "r", 0)
    visibility = VisibilitySpec(6.0, 0.0, 30.0, 30.0)
    behind = Vec3(-2.0, 0.0, 1.0)
    assert not pose.visible_from(behind, visibility)
    assert pose.visible_at_any_heading(behind, visibility)
    assert pose.visible_from(behind, visibility, heading_deg=180.0)


def test_contract_integer_fields_reject_booleans() -> None:
    scenario = make_scenario()
    with pytest.raises(ValueError, match="seed must be a non-negative integer"):
        replace(scenario, seed=True)
    episode = make_episode(scenario)
    with pytest.raises(ValueError, match="fleet_size"):
        replace(episode, fleet_size=True, agent_start_pose_ids=("start-0",))
    with pytest.raises(ValueError, match="confirmation_frames"):
        replace(episode, confirmation_frames=True)


def test_semantically_equal_numeric_contracts_have_identical_hashes() -> None:
    scenario = make_scenario()
    episode = make_episode(scenario)
    equivalent = replace(
        episode,
        recognition_range_m=6,
        camera_pitch_deg=-0.0,
        time_budget_s=120,
        camera_horizontal_fov_deg=60,
        camera_vertical_fov_deg=45,
    )
    assert equivalent.episode_hash == episode.episode_hash
    assert equivalent.public_hash == episode.public_hash
