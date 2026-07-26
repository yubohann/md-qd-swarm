from types import SimpleNamespace

from tools.run_qd_execution_pressure import _agent_completion_fractions, _prefix


def _pose(z: float):
    return SimpleNamespace(position=SimpleNamespace(z=z))


def test_execution_pressure_includes_asymmetric_agent_failures() -> None:
    routes = (("low", "low"), ("mid", "mid"), ("high", "high"), ("top", "top"))
    poses = {
        "low": _pose(1.0),
        "mid": _pose(2.0),
        "high": _pose(3.0),
        "top": _pose(4.0),
    }

    assert _agent_completion_fractions(
        profile="staggered",
        nominal_fraction=0.75,
        candidate_index=0,
        routes=routes,
        pose_map=poses,
    ) == (1.0, 0.75, 0.5, 0.25)
    assert _agent_completion_fractions(
        profile="single-agent-survivor",
        nominal_fraction=1.0,
        candidate_index=2,
        routes=routes,
        pose_map=poses,
    ) == (0.0, 0.0, 1.0, 0.0)
    assert _agent_completion_fractions(
        profile="low-altitude-suppressed",
        nominal_fraction=0.75,
        candidate_index=0,
        routes=routes,
        pose_map=poses,
    ) == (0.25, 0.75, 0.75, 0.75)
    assert _agent_completion_fractions(
        profile="high-altitude-suppressed",
        nominal_fraction=0.75,
        candidate_index=0,
        routes=routes,
        pose_map=poses,
    ) == (0.75, 0.75, 0.75, 0.25)


def test_zero_completion_represents_a_dropped_agent() -> None:
    assert _prefix(("p0", "p1"), 0.0) == ()
