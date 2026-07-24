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
            RouteCandidate("low", ("p0",), 20.0, (0.1, 0.2, 0.3)),
            RouteCandidate("high", ("p1",), 20.0, (0.8, 0.7, 0.6)),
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
    assert realized.coverage_fraction == 0.75
    assert len(method.archive) == 1
