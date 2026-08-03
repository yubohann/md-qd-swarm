from __future__ import annotations

import pytest

from aerocity_method.adapters.hm3d_baselines import ConservativeTransitTimingModel
from scripts.compile_hm3d_qd_public_plan import _timing_model


def _calibration() -> dict[str, object]:
    return {
        "schema_version": "hm3d-cf2x-transit-timing-calibration-v1",
        "status": "CALIBRATION_PASS",
        "time_model": ConservativeTransitTimingModel(
            "receipt-calibration", effective_speed_mps=0.2, tracking_margin_s=0.5
        ).to_dict(),
    }


def test_qd_plan_reads_the_published_time_model_contract() -> None:
    model = _timing_model(_calibration())

    assert model.calibration_id == "receipt-calibration"
    assert model.estimate_seconds(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))) == 5.5


@pytest.mark.parametrize(
    ("field", "value", "message"),
    (
        ("schema_version", "wrong", "schema"),
        ("status", "CALIBRATION_FAILED", "did not pass"),
        ("time_model", None, "lacks time_model"),
    ),
)
def test_qd_plan_rejects_missing_or_failed_time_calibrations(
    field: str, value: object, message: str
) -> None:
    calibration = _calibration()
    calibration[field] = value

    with pytest.raises(ValueError, match=message):
        _timing_model(calibration)
