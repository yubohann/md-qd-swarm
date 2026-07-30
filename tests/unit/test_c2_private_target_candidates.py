from __future__ import annotations

import struct
from pathlib import Path

import pytest

from aerocity_method.adapters.c2_private_target_candidates import (
    C2CandidateGenerationContract,
    C2MapBounds,
    C2OccupancyGrid,
)


def _contract() -> C2CandidateGenerationContract:
    return C2CandidateGenerationContract(
        resolution_m=0.1,
        outward_clearance_m=0.2,
        boundary_margin_m=0.2,
        minimum_candidate_pool=1,
    )


def test_occupancy_surface_generator_finds_clear_vertical_offsets_only():
    grid = C2OccupancyGrid.from_points(
        ((0.0, 0.0, 0.0), (0.0, 0.1, 0.0), (0.0, -0.1, 0.0)),
        resolution_m=0.1,
    )
    audit = grid.generate_private_surface_candidates(
        scene_id="unit_scene",
        bounds=C2MapBounds(world_min=(-2.0, -2.0, -2.0), world_max=(2.0, 2.0, 2.0)),
        contract=_contract(),
    )
    assert audit.occupied_cells == 3
    assert audit.candidates
    assert all(candidate.outward_normal[2] == 0 for candidate in audit.candidates)
    assert any(candidate.outward_normal == (1, 0, 0) for candidate in audit.candidates)
    aggregate = audit.to_evaluator_aggregate()
    assert aggregate["candidate_pool_passed"] is True
    assert "proposed_position" not in repr(aggregate)


def test_occupancy_surface_generator_rejects_resolution_and_boundary_mismatch():
    grid = C2OccupancyGrid.from_points(((0.0, 0.0, 0.0),), resolution_m=0.1)
    with pytest.raises(ValueError, match="resolutions differ"):
        grid.generate_private_surface_candidates(
            scene_id="unit_scene",
            bounds=C2MapBounds(world_min=(-2.0, -2.0, -2.0), world_max=(2.0, 2.0, 2.0)),
            contract=C2CandidateGenerationContract(
                resolution_m=0.2,
                outward_clearance_m=0.2,
                boundary_margin_m=0.1,
                minimum_candidate_pool=1,
            ),
        )
    assert (
        grid.generate_private_surface_candidates(
            scene_id="unit_scene",
            bounds=C2MapBounds(world_min=(-0.1, -0.1, -0.1), world_max=(0.1, 0.1, 0.1)),
            contract=_contract(),
        ).to_evaluator_aggregate()["candidate_pool_size"]
        == 0
    )


def test_binary_xyz_pcd_loader_rejects_nonconforming_or_truncated_inputs(tmp_path: Path):
    good = tmp_path / "good.pcd"
    good.write_bytes(
        b"# .PCD v0.7\n"
        b"VERSION 0.7\n"
        b"FIELDS x y z\n"
        b"SIZE 4 4 4\n"
        b"TYPE F F F\n"
        b"COUNT 1 1 1\n"
        b"WIDTH 2\n"
        b"HEIGHT 1\n"
        b"POINTS 2\n"
        b"DATA binary\n"
        + struct.pack("<ffffff", 0.0, 0.0, 0.0, 0.1, 0.0, 0.0)
    )
    grid = C2OccupancyGrid.from_binary_xyz_pcd(good, resolution_m=0.1)
    assert len(grid.cells) == 2

    truncated = tmp_path / "truncated.pcd"
    truncated.write_bytes(good.read_bytes()[:-1])
    with pytest.raises(ValueError, match="payload length"):
        C2OccupancyGrid.from_binary_xyz_pcd(truncated, resolution_m=0.1)
