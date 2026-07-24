import pytest

from md_qd_swarm.runtime.receipts import ActionToken, ReceiptBuilder


def test_receipt_requires_ordered_lifecycle() -> None:
    token = ActionToken("a", "task", ("p0",), "context", (0.1, 0.2, 0.3))
    builder = ReceiptBuilder(token)
    with pytest.raises(ValueError):
        builder.advance("applied")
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
    receipt = builder.observe(
        {"t0"},
        {"t0"},
        2.0,
        communication_bytes=1024,
        communication_latency_ms=35.0,
        communication_packet_loss_rate=0.1,
        map_staleness_s=0.5,
        connectivity_edges=(("uav-0", "uav-1"),),
    ).build()
    assert receipt.is_complete()
    assert receipt.communication_bytes == 1024
    assert receipt.connectivity_edges == (("uav-0", "uav-1"),)
