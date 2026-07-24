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
    receipt = builder.observe({"t0"}, {"t0"}, 2.0).build()
    assert receipt.is_complete()
