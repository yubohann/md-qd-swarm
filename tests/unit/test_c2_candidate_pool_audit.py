from __future__ import annotations

from pathlib import Path

import pytest

from aerocity_method.adapters.c2_private_target_candidates import C2OccupancyGrid


def test_ascii_xyz_pcd_loader_is_self_contained(tmp_path: Path):
    fixture = tmp_path / "ascii_xyz.pcd"
    fixture.write_text(
        "# .PCD v0.7\n"
        "VERSION 0.7\n"
        "FIELDS x y z\n"
        "SIZE 4 4 4\n"
        "TYPE F F F\n"
        "COUNT 1 1 1\n"
        "WIDTH 2\n"
        "HEIGHT 1\n"
        "POINTS 2\n"
        "DATA ascii\n"
        "0.0 0.0 0.0\n"
        "0.1 0.0 0.0\n",
        encoding="ascii",
    )
    grid = C2OccupancyGrid.from_xyz_pcd(fixture, resolution_m=0.1)
    assert len(grid.cells) == 2


def test_binary_compatibility_entry_point_rejects_ascii_fixture(tmp_path: Path):
    target = tmp_path / "ascii_xyz.pcd"
    target.write_text(
        "FIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
        "WIDTH 1\nHEIGHT 1\nPOINTS 1\nDATA ascii\n0 0 0\n",
        encoding="ascii",
    )
    with pytest.raises(ValueError, match="must be binary"):
        C2OccupancyGrid.from_binary_xyz_pcd(target, resolution_m=0.1)
