from __future__ import annotations

from aerocity_method.adapters.c2_private_target_candidates import (
    C2CandidateGenerationContract,
    C2MapBounds,
    C2OccupancyGrid,
)
from aerocity_method.adapters.c2_private_target_generator import (
    C2PrivateTargetGenerationContract,
    generate_private_search_task,
    private_task_aggregate,
)
from aerocity_method.evaluation.target_search import SearchSensorContract


def _audit():
    grid = C2OccupancyGrid.from_points(
        tuple((x * 0.1, 0.0, 0.0) for x in range(0, 80, 10)),
        resolution_m=0.1,
    )
    return grid.generate_private_surface_candidates(
        scene_id="unit-scene",
        bounds=C2MapBounds(world_min=(-2.0, -2.0, -2.0), world_max=(10.0, 10.0, 2.0)),
        contract=C2CandidateGenerationContract(
            resolution_m=0.1,
            outward_clearance_m=0.2,
            boundary_margin_m=0.2,
            minimum_candidate_pool=1,
        ),
    )


def test_private_target_generation_is_balanced_and_method_view_is_target_free():
    task = generate_private_search_task(
        _audit(),
        task_instance_id="unit-task",
        episode_id="unit-episode",
        world_min=(-2.0, -2.0, -2.0),
        world_max=(10.0, 10.0, 2.0),
        sensor_contract=SearchSensorContract(
            min_range_m=0.5,
            max_range_m=8.0,
            horizontal_fov_degrees=90.0,
            vertical_fov_degrees=60.0,
            min_surface_facing_cosine=0.5,
            dwell_seconds=1.0,
            max_sample_gap_seconds=0.6,
        ),
        generation_contract=C2PrivateTargetGenerationContract(
            target_count=4,
            minimum_pairwise_spacing_m=0.5,
        ),
    )
    assert len(task.targets) == 4
    view = task.to_method_view()
    assert "targets" not in view
    aggregate = private_task_aggregate(task)
    assert aggregate["target_count"] == 4
    assert "position" not in repr(aggregate)
