from __future__ import annotations

from aerocity_method.adapters.c2_private_opportunity_calibration import (
    C2PcdLineOfSight,
    compile_synthetic_opportunities,
)
from aerocity_method.adapters.c2_private_target_candidates import (
    C2CandidateGenerationContract,
    C2MapBounds,
    C2OccupancyGrid,
)
from aerocity_method.adapters.c2_private_target_generator import (
    C2PrivateTargetGenerationContract,
    generate_private_search_task,
)
from aerocity_method.evaluation.target_search import SearchSensorContract


def _task_and_grid():
    grid = C2OccupancyGrid.from_points(
        ((0.0, 0.0, 0.0), (5.0, 0.0, 0.0), (0.0, 5.0, 0.0), (5.0, 5.0, 0.0)),
        resolution_m=0.1,
    )
    candidate_audit = grid.generate_private_surface_candidates(
        scene_id="unit-scene",
        bounds=C2MapBounds(world_min=(-2.0, -2.0, -2.0), world_max=(10.0, 10.0, 2.0)),
        contract=C2CandidateGenerationContract(
            resolution_m=0.1,
            outward_clearance_m=0.2,
            boundary_margin_m=0.2,
            minimum_candidate_pool=1,
        ),
    )
    task = generate_private_search_task(
        candidate_audit,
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
    return task, grid


def test_pcd_los_detects_an_occupied_intermediate_cell():
    grid = C2OccupancyGrid.from_points(((0.0, 0.0, 0.0),), resolution_m=0.1)
    los = C2PcdLineOfSight(grid, sample_step_m=0.05)
    assert not los((-1.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    assert los((-1.0, 1.0, 0.0), (1.0, 1.0, 0.0))


def test_synthetic_opportunity_calibration_satisfies_contract():
    task, grid = _task_and_grid()
    audit = compile_synthetic_opportunities(task, grid)
    aggregate = audit.to_evaluator_aggregate()
    assert audit.status == "PASS"
    assert aggregate["observable_targets"] == 4
    assert aggregate["opportunities_total"] == 4
    assert "target_id" not in repr(aggregate)
