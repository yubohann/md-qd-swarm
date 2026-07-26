from pathlib import Path

import pytest

from tools.native_collision_audit import (
    _axis_rays,
    _collision_enabled_ancestry,
    _cross_section_rays,
    _flight_volume_rays,
    _parser,
)


class _Prim:
    def __init__(self, path: str, valid: bool = True) -> None:
        self.path = path
        self._valid = valid

    def IsValid(self) -> bool:
        return self._valid


class _Stage:
    def GetPrimAtPath(self, path: str) -> _Prim:
        return _Prim(path, path.startswith("/World/StaticScene"))


def test_collision_audit_covers_both_directions_of_all_three_axes() -> None:
    rays = _axis_rays((-2.0, -4.0, 1.0), (2.0, 6.0, 5.0))

    assert [row[0] for row in rays] == [
        "x-positive",
        "x-negative",
        "y-positive",
        "y-negative",
        "z-positive",
        "z-negative",
    ]
    assert all(distance > 0.0 for _label, _origin, _direction, distance in rays)
    assert rays[0][1][0] < -2.0 and rays[0][2] == (1.0, 0.0, 0.0)
    assert rays[1][1][0] > 2.0 and rays[1][2] == (-1.0, 0.0, 0.0)


def test_native_audits_enable_physx_scene_queries() -> None:
    root = Path(__file__).resolve().parents[1]
    for name in ("native_collision_audit.py", "native_n1_sweep.py"):
        source = (root / "tools" / name).read_text(encoding="utf-8")
        assert "enable_scene_query_support=True" in source


def test_cross_section_audit_samples_away_from_aabb_centre() -> None:
    rays = _cross_section_rays((-2.0, -4.0, 1.0), (2.0, 6.0, 5.0), 5)

    assert len(rays) == 100
    assert len({ray[0] for ray in rays}) == len(rays)
    assert {ray[2] for ray in rays} == {
        (1.0, 0.0, 0.0),
        (-1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, -1.0, 0.0),
    }
    assert len({ray[1][1:] for ray in rays if ray[0].startswith("x-")}) == 25
    with pytest.raises(ValueError, match="odd integer"):
        _cross_section_rays((-2.0, -4.0, 1.0), (2.0, 6.0, 5.0), 4)


def test_collision_audit_default_resolves_sparse_facade_meshes() -> None:
    assert _parser().parse_args([]).cross_section_divisions == 21


def test_flight_volume_audit_scans_both_horizontal_axes() -> None:
    rays = _flight_volume_rays((0.0, 0.0, 0.0), (8.0, 4.0, 4.0), 4.0)

    assert len(rays) == 20
    assert len({ray[0] for ray in rays}) == len(rays)
    assert all(ray[3] > 0.0 for ray in rays)


def test_collision_audit_records_enabled_source_ancestry() -> None:
    enabled = {
        "/World/StaticScene/Building/Facade",
        "/World/StaticScene/Building",
    }

    stage = _Stage()
    paths = _collision_enabled_ancestry(
        stage,
        "/World/StaticScene/Building/Facade/Mesh",
        lambda prim: prim.path in enabled,
    )
    assert paths == (
        "/World/StaticScene/Building/Facade",
        "/World/StaticScene/Building",
    )
