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
    assert all_frontiers_have_public_provenance(emission.frontiers)
    for frontier in emission.frontiers:
        assert frontier.source_observation_ids
        assert frontier.information_gain > 0.0
        assert 0.0 <= frontier.traversal_risk <= 1.0
    rendered = repr(emission.to_dict()).casefold()
    assert "target" not in rendered
    assert "esdf" not in rendered


def test_team_belief_source_provenance_survives_merge() -> None:
    receipt = _receipt("range-uav0-z", "uav0", (0.0, 0.0, 1.0), (0.0, 0.0, 3.0))
    belief = team_belief_from_public_receipts(
        scene_id="scene0",
        receipts=(receipt,),
        resolution_m=0.5,
    )

    key = belief.world_to_voxel((0.0, 0.0, 2.0))

    assert belief.source_observation_ids(key) == ("range-uav0-z",)
