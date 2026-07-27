from __future__ import annotations

import pytest

from md_qd_swarm.native_local_belief import _ray_batch_from_world_points
from md_qd_swarm.runtime.local_belief import (
    LocalVoxelMapConfig,
    build_public_local_map_state,
)


def test_world_point_adapter_distinguishes_obstacle_hit_from_far_clip() -> None:
    batch = _ray_batch_from_world_points(
        agent_index=2,
        timestamp_ns=17,
        origin_w_m=(1.0, 2.0, 3.0),
        frame_sha256="a" * 64,
        depth_values_m=(4.0, 20.0),
        world_points_w_m=((5.0, 2.0, 3.0), (1.0, 2.0, 23.0)),
        far_clip_m=20.0,
    )

    assert batch.agent_index == 2
    assert batch.rays[0].direction_w == pytest.approx((1.0, 0.0, 0.0))
    assert batch.rays[0].distance_m == pytest.approx(4.0)
    assert batch.rays[0].hit is True
    assert batch.rays[1].direction_w == pytest.approx((0.0, 0.0, 1.0))
    assert batch.rays[1].hit is False


def test_world_point_adapter_rejects_empty_or_misaligned_samples() -> None:
    with pytest.raises(ValueError, match="align"):
        _ray_batch_from_world_points(
            agent_index=0,
            timestamp_ns=0,
            origin_w_m=(0.0, 0.0, 0.0),
            frame_sha256="a" * 64,
            depth_values_m=(1.0,),
            world_points_w_m=(),
            far_clip_m=20.0,
        )


def test_dynamic_agent_hit_is_not_fused_as_static_but_same_voxel_surface_is() -> None:
    batch = _ray_batch_from_world_points(
        agent_index=0,
        timestamp_ns=0,
        origin_w_m=(0.1, 1.1, 1.1),
        frame_sha256="a" * 64,
        depth_values_m=(1.0, 1.7),
        world_points_w_m=((1.1, 1.1, 1.1), (1.8, 1.8, 1.8)),
        far_clip_m=20.0,
        dynamic_exclusion_centres_w_m=((1.1, 1.1, 1.1),),
        dynamic_exclusion_radius_m=0.2,
    )

    assert batch.rays[0].hit is False
    assert batch.rays[1].hit is True
    state = build_public_local_map_state(
        (batch,),
        config=LocalVoxelMapConfig(
            bounds_min_w_m=(0.0, 0.0, 0.0),
            bounds_max_w_m=(4.0, 4.0, 4.0),
            voxel_size_m=1.0,
            maximum_ray_range_m=3.0,
            minimum_viewpoint_clearance_m=0.5,
        ),
    )
    assert (1, 1, 1) in state.occupied_cells


def test_world_point_adapter_drops_nonfinite_samples_but_fails_if_all_invalid() -> None:
    with pytest.raises(ValueError, match="no finite"):
        _ray_batch_from_world_points(
            agent_index=0,
            timestamp_ns=0,
            origin_w_m=(0.0, 0.0, 0.0),
            frame_sha256="a" * 64,
            depth_values_m=(float("nan"),),
            world_points_w_m=((float("nan"), 0.0, 0.0),),
            far_clip_m=20.0,
        )
