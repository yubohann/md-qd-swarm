"""Official MARVEL metric/descriptor contract used by A/B/C gates.

The local MARVEL-style evaluator uses swarm descriptors such as compactness,
dispersion, communication, and aggressiveness. The official MARVEL TestWorker
does not expose those quantities natively. For official alignment, the archive
descriptor must be derived from official metrics instead of silently reusing
local descriptors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


OFFICIAL_DESCRIPTOR_NAMES = (
    "explored_rate",
    "non_overlap",
    "dist_to_90_efficiency",
    "success_travel_efficiency",
)

OFFICIAL_NATIVE_METRIC_KEYS = (
    "travel_dist",
    "explored_rate",
    "success_rate",
    "dist_to_0_90",
    "length_history",
    "explored_rate_history",
    "overlap_ratio_history",
)


def clip01(value: Any) -> float:
    return max(0.0, min(1.0, float(value)))


def official_metric_quality(metrics: dict[str, Any]) -> float:
    """Quality score for official MARVEL alignment gates.

    This is a scalar gate score, not the paper's only metric. It rewards
    exploration and success, mildly rewards shorter travel, and penalizes
    overlapping sensing.
    """

    explored = clip01(metrics.get("explored_rate", 0.0))
    success = 1.0 if bool(metrics.get("success_rate", False)) else 0.0
    overlap = clip01(metrics.get("overlap_ratio_mean", metrics.get("overlap_ratio", 0.0)))
    travel = float(metrics.get("travel_dist", 0.0))
    travel_score = 1.0 / (1.0 + max(0.0, travel) / 420.0)
    return clip01(0.48 * explored + 0.26 * success + 0.16 * travel_score + 0.10 * (1.0 - overlap))


def official_descriptor(metrics: dict[str, Any]) -> tuple[float, float, float, float]:
    """Map official MARVEL metrics to the official-QD descriptor.

    Dimensions:
    1. explored_rate: final explored area fraction.
    2. non_overlap: one minus mean overlap ratio.
    3. dist_to_90_efficiency: one minus normalized distance needed to reach 90%.
    4. success_travel_efficiency: success gated by travel efficiency.
    """

    explored = clip01(metrics.get("explored_rate", 0.0))
    overlap = clip01(metrics.get("overlap_ratio_mean", metrics.get("overlap_ratio", 0.0)))
    travel = float(metrics.get("travel_dist", 0.0))
    dist90_raw = metrics.get("dist_to_0_90")
    dist90 = float(dist90_raw) if isinstance(dist90_raw, (int, float)) and dist90_raw else travel
    success = 1.0 if bool(metrics.get("success_rate", False)) else 0.0
    travel_norm = clip01(travel / 520.0)
    dist90_norm = clip01(dist90 / 520.0)
    return (explored, 1.0 - overlap, 1.0 - dist90_norm, success * (1.0 - 0.35 * travel_norm))


def official_proxy_descriptor_from_local_metrics(metrics: dict[str, Any]) -> tuple[float, float, float, float]:
    """Build an official-MARVEL descriptor target from local rollout metrics.

    This is only a target proxy for selecting/conditioning candidates before
    they are measured by the official TestWorker. Official archive updates must
    still use :func:`official_descriptor` on official rollout metrics.
    """

    explored = clip01(
        metrics.get(
            "coverage_rate",
            metrics.get("constrained_fov_score", metrics.get("search_efficiency", 0.0)),
        )
    )
    duplicate = clip01(metrics.get("duplicate_coverage", metrics.get("overlap_ratio", 0.0)))
    dist90_efficiency = clip01(
        metrics.get(
            "constrained_fov_score",
            metrics.get("search_efficiency", metrics.get("fov_utilization", explored)),
        )
    )
    success = clip01(metrics.get("success_rate", metrics.get("victim_found_rate", 0.0)))
    path_cost = clip01(metrics.get("path_cost", metrics.get("completion_time", 1.0)))
    return (
        explored,
        1.0 - duplicate,
        dist90_efficiency,
        success * (1.0 - 0.35 * path_cost),
    )


def official_proxy_descriptor_from_record(record: dict[str, Any]) -> tuple[float, float, float, float]:
    """Build an official descriptor target proxy from a local evaluation record."""

    official_payload = record.get("official_descriptor")
    if isinstance(official_payload, list) and len(official_payload) >= 4:
        return tuple(clip01(item) for item in official_payload[:4])  # type: ignore[return-value]
    metrics = record.get("metrics")
    if isinstance(metrics, dict):
        return official_proxy_descriptor_from_local_metrics(metrics)
    return (0.5, 0.5, 0.5, 0.5)


def official_cell_id(descriptor: tuple[float, float, float, float], bins: int = 6) -> str:
    return "_".join(str(int(max(0, min(bins - 1, value * bins)))) for value in descriptor)


@dataclass(frozen=True)
class MarvelOfficialEpisodeSummary:
    travel_dist: float
    explored_rate: float
    success_rate: bool
    overlap_ratio_mean: float
    makespan_steps: int
    dist_to_0_90: float | None

    def quality(self) -> float:
        return official_metric_quality(
            {
                "travel_dist": self.travel_dist,
                "explored_rate": self.explored_rate,
                "success_rate": self.success_rate,
                "overlap_ratio_mean": self.overlap_ratio_mean,
                "dist_to_0_90": self.dist_to_0_90,
            }
        )

    def descriptor(self) -> tuple[float, float, float, float]:
        return official_descriptor(
            {
                "travel_dist": self.travel_dist,
                "explored_rate": self.explored_rate,
                "success_rate": self.success_rate,
                "overlap_ratio_mean": self.overlap_ratio_mean,
                "dist_to_0_90": self.dist_to_0_90,
            }
        )
