from tools.native_collision_audit import _axis_rays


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
