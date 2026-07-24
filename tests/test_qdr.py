import pytest

from md_qd_swarm.contracts import TaskSpec
from md_qd_swarm.method.qdr import ContextualOnlineQDRL, PublicContext, RouteCandidate
from md_qd_swarm.runtime.receipts import ReceiptBuilder


def test_qdr_updates_realized_archive_from_physical_receipt() -> None:
    task = TaskSpec(
        "scene",
        "layout",
        "overlay",
        10,
        8,
        "mixed",
        "medium",
        "stratified-4",
        2,
        6.0,
        0.0,
        120.0,
        "full",
    )
    method = ContextualOnlineQDRL(task)
    context = PublicContext(task.public_hash, 2, 6.0, 0.0, "full", 100.0, 0.4, 0.8)
    token = method.select(
        context,
        (
            RouteCandidate(
                "low",
                ("p0", "p1"),
                20.0,
                (0.1, 0.2, 0.3),
                (("p0",), ("p1",)),
                ((0.0,), (180.0,)),
            ),
            RouteCandidate(
                "high",
                ("p2", "p3"),
                20.0,
                (0.8, 0.7, 0.6),
                (("p2",), ("p3",)),
                ((90.0,), (270.0,)),
            ),
        ),
    )
    builder = ReceiptBuilder(token)
    for stage in (
        "selected",
        "admitted",
        "commanded",
        "guarded",
        "applied",
        "arrival",
        "dwell",
        "frames",
        "observation",
    ):
        builder.advance(stage)
    receipt = builder.observe({"observed"}, {"observed"}, 4.0).build()
    realized = method.update_from_receipt(token, receipt, 0.75)
    assert realized.confirmation_auc == 0.75
    assert len(method.archive) == 1


def test_factor_arms_disable_their_respective_state_updates() -> None:
    task = TaskSpec(
        "scene",
        "layout",
        "overlay",
        10,
        8,
        "mixed",
        "medium",
        "stratified-4",
        2,
        6.0,
        0.0,
        120.0,
        "full",
    )
    context = PublicContext(task.public_hash, 2, 6.0, 0.0, "full", 100.0, 0.4, 0.8)
    candidate = (
        RouteCandidate(
            "candidate",
            ("p0", "p1"),
            20.0,
            (0.2, 0.3, 0.4),
            (("p0",), ("p1",)),
            ((0.0,), (180.0,)),
        ),
    )
    expected = {
        "Q1R1": (True, True),
        "Q1R0": (True, False),
        "Q0R1": (False, True),
        "Q0R0": (False, False),
    }
    for arm, (has_archive, has_value) in expected.items():
        method = ContextualOnlineQDRL(task, factor_arm=arm)
        token = method.select(context, candidate)
        builder = ReceiptBuilder(token)
        for stage in (
            "selected",
            "admitted",
            "commanded",
            "guarded",
            "applied",
            "arrival",
            "dwell",
            "frames",
            "observation",
        ):
            builder.advance(stage)
        receipt = builder.observe({"t0"}, {"t0"}, 2.0).build()
        method.update_from_receipt(token, receipt, 0.5)
        assert bool(method.archive) is has_archive
        assert bool(method.value_estimates) is has_value


def test_multi_agent_candidate_requires_one_heading_chain_per_agent() -> None:
    task = TaskSpec(
        "scene",
        "layout",
        "overlay",
        10,
        8,
        "mixed",
        "medium",
        "stratified-4",
        2,
        6.0,
        0.0,
        120.0,
        "full",
    )
    method = ContextualOnlineQDRL(task)
    context = PublicContext(task.public_hash, 2, 6.0, 0.0, "full", 100.0, 0.4, 0.8)
    legacy_single_chain = RouteCandidate("legacy", ("p0", "p1"), 20.0, (0.2, 0.3, 0.4))
    with pytest.raises(ValueError, match="explicit per-agent"):
        method.select(context, (legacy_single_chain,))
    one_agent = RouteCandidate(
        "incomplete",
        (),
        20.0,
        (0.2, 0.3, 0.4),
        agent_route_pose_ids=(("p0",),),
        agent_route_headings_deg=((0.0,),),
    )
    with pytest.raises(ValueError, match="one route per fleet member"):
        method.select(context, (one_agent,))
    with pytest.raises(ValueError, match="one heading"):
        RouteCandidate(
            "bad-heading",
            (),
            20.0,
            (0.2, 0.3, 0.4),
            agent_route_pose_ids=(("p0", "p1"),),
            agent_route_headings_deg=((0.0,),),
        )
