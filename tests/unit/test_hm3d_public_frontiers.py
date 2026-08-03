from __future__ import annotations

from aerocity_method.runtime.hm3d_belief import PublicRangeRayReceipt
from aerocity_method.runtime.hm3d_public_frontiers import (
    all_frontiers_have_public_provenance,
    emit_public_sparse_range_frontiers,
    team_belief_from_public_receipts,
)


def _receipt(
    observation_id: str,
    agent_id: str,
    origin: tuple[float, float, float],
    endpoint: tuple[float, float, float],
) -> PublicRangeRayReceipt:
    return PublicRangeRayReceipt(
        observation_id=observation_id,
        agent_id=agent_id,
        timestamp_s=1.0,
        origin_m=origin,
        endpoint_m=endpoint,
        hit_occupied=False,
    )


def test_public_frontiers_are_rebuilt_from_range_receipts_with_provenance() -> None:
    receipts = (
        _receipt("range-uav0-x", "uav0", (0.0, 0.0, 1.0), (3.0, 0.0, 1.0)),
        _receipt("range-uav0-z", "uav0", (0.0, 0.0, 1.0), (0.0, 0.0, 4.0)),
        _receipt("range-uav1-y", "uav1", (1.0, 0.0, 1.0), (1.0, 3.0, 1.0)),
        _receipt("range-uav1-z", "uav1", (1.0, 0.0, 1.0), (1.0, 0.0, 4.0)),
    )
    belief = team_belief_from_public_receipts(
        scene_id="scene0",
        receipts=receipts,
        resolution_m=0.5,
    )

    emission = emit_public_sparse_range_frontiers(belief, maximum_frontiers=12)

    assert emission.receipt_count == len(receipts)
    assert emission.free_voxel_count > 0
    assert emission.frontiers
    assert emission.fuel_cluster_count > 0
    assert all_frontiers_have_public_provenance(emission.frontiers)
    for frontier in emission.frontiers:
        assert frontier.source_observation_ids
        assert frontier.information_gain > 0.0
        assert 0.0 <= frontier.traversal_risk <= 1.0
    rendered = repr(emission.to_dict()).casefold()
    assert "target" not in rendered
    assert "esdf" not in rendered


def test_fuel_style_boundary_views_retain_a_public_cluster_and_height_band() -> None:
    receipts = (
        _receipt("range-uav0-x", "uav0", (0.0, 0.0, 1.0), (4.0, 0.0, 1.0)),
        _receipt("range-uav0-z", "uav0", (0.0, 0.0, 1.0), (0.0, 0.0, 4.0)),
    )
    belief = team_belief_from_public_receipts(
        scene_id="scene0",
        receipts=receipts,
        resolution_m=0.5,
    )

    emission = emit_public_sparse_range_frontiers(
        belief,
        range_receipts=receipts,
        maximum_frontiers=10,
    )
    cluster_views = [
        row for row in emission.frontiers if row.proposal_kind == "fuel_cluster_viewpoint"
    ]

    assert cluster_views
    assert all(row.cluster_id is not None for row in cluster_views)
    assert all(row.cluster_relative_height_band is not None for row in cluster_views)


def test_team_belief_source_provenance_survives_merge() -> None:
    receipt = _receipt("range-uav0-z", "uav0", (0.0, 0.0, 1.0), (0.0, 0.0, 3.0))
    belief = team_belief_from_public_receipts(
        scene_id="scene0",
        receipts=(receipt,),
        resolution_m=0.5,
    )

    key = belief.world_to_voxel((0.0, 0.0, 2.0))

    assert belief.source_observation_ids(key) == ("range-uav0-z",)


def test_short_prefix_candidates_retain_the_original_measured_ray() -> None:
    receipt = _receipt("range-uav0-x", "uav0", (1.0, 2.0, 3.0), (4.0, 2.0, 3.0))
    belief = team_belief_from_public_receipts(
        scene_id="scene0",
        receipts=(receipt,),
        resolution_m=0.5,
    )

    emission = emit_public_sparse_range_frontiers(
        belief,
        range_receipts=(receipt,),
        maximum_frontiers=6,
    )

    ray_prefixes = [row for row in emission.frontiers if row.proposal_kind == "ray_prefix"]
    assert ray_prefixes
    for prefix in ray_prefixes:
        assert prefix.source_observation_ids == (receipt.observation_id,)
        assert prefix.source_ray_origin_m == receipt.origin_m
        assert prefix.source_ray_endpoint_m == receipt.endpoint_m
        assert prefix.position_m[1:] == receipt.origin_m[1:]
        assert receipt.origin_m[0] < prefix.position_m[0] < receipt.endpoint_m[0]


def test_short_prefixes_round_robin_public_agents_and_ray_directions() -> None:
    receipts = (
        _receipt("range-uav0-x", "uav0", (0.0, 0.0, 1.0), (10.0, 0.0, 1.0)),
        _receipt("range-uav0-y", "uav0", (0.0, 0.0, 1.0), (0.0, 9.0, 1.0)),
        _receipt("range-uav1-x", "uav1", (1.0, 0.0, 1.0), (9.0, 0.0, 1.0)),
        _receipt("range-uav1-y", "uav1", (1.0, 0.0, 1.0), (1.0, 8.0, 1.0)),
    )
    belief = team_belief_from_public_receipts(
        scene_id="scene0",
        receipts=receipts,
        resolution_m=0.5,
    )

    emission = emit_public_sparse_range_frontiers(
        belief,
        range_receipts=receipts,
        maximum_frontiers=8,
    )

    ray_prefixes = [row for row in emission.frontiers if row.proposal_kind == "ray_prefix"]
    assert {row.source_observation_ids[0].split("-")[1] for row in ray_prefixes} == {
        "uav0",
        "uav1",
    }
    assert {(row.position_m[0] > 0.0, row.position_m[1] > 0.0) for row in ray_prefixes} >= {
        (True, False),
        (False, True),
    }
