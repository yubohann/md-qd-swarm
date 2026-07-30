"""Mechanism-level QD and RFG metrics with explicit directionality."""

from __future__ import annotations

from collections.abc import Sequence

from aerocity_method.archives.qd import QDArchive
from aerocity_method.contracts.io import finite_number


def archive_metrics(archive: QDArchive) -> dict[str, float]:
    metrics = archive.metrics()
    behavior_hashes = [elite.behavior_hash for _, elite in archive.items()]
    duplicate_count = len(behavior_hashes) - len(set(behavior_hashes))
    metrics["duplicate_ratio"] = (
        0.0 if not behavior_hashes else duplicate_count / len(behavior_hashes)
    )
    qualities = [elite.corrected_quality for _, elite in archive.items()]
    metrics["worst_cell_quality"] = min(qualities) if qualities else 0.0
    metrics["archive_bytes_estimate"] = float(len(str(archive.state_dict()).encode("utf-8")))
    return metrics


def selection_gain(selected_quality: float, default_quality: float) -> float:
    return finite_number(selected_quality, "selected_quality") - finite_number(
        default_quality, "default_quality"
    )


def selection_regret(selected_quality: float, oracle_quality: float) -> float:
    regret = finite_number(oracle_quality, "oracle_quality") - finite_number(
        selected_quality, "selected_quality"
    )
    return max(0.0, regret)


def cpe_lca(checkpoints: Sequence[float], mean_squared_errors: Sequence[float]) -> float:
    xs = tuple(finite_number(value, "checkpoint") for value in checkpoints)
    ys = tuple(finite_number(value, "mean_squared_error") for value in mean_squared_errors)
    if len(xs) != len(ys) or len(xs) < 2:
        raise ValueError("CPE-LCA requires matching curves with at least two points")
    if xs[0] < 0.0 or any(
        right <= left for left, right in zip(xs[:-1], xs[1:], strict=True)
    ):
        raise ValueError("checkpoints must be strictly increasing and non-negative")
    if any(value < 0.0 for value in ys):
        raise ValueError("mean squared errors must be non-negative")
    area = sum(
        (right_x - left_x) * (left_y + right_y) / 2.0
        for left_x, right_x, left_y, right_y in zip(
            xs[:-1], xs[1:], ys[:-1], ys[1:], strict=True
        )
    )
    return area / (xs[-1] - xs[0])


def calibration_error(predictions: Sequence[float], outcomes: Sequence[float]) -> float:
    predicted = tuple(finite_number(value, "prediction") for value in predictions)
    observed = tuple(finite_number(value, "outcome") for value in outcomes)
    if len(predicted) != len(observed) or not predicted:
        raise ValueError("calibration inputs must have the same non-zero length")
    return sum(abs(left - right) for left, right in zip(predicted, observed, strict=True)) / len(
        predicted
    )
