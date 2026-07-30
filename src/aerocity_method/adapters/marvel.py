"""Fail-closed MARVEL development protocol and task-native diagnostic selectors."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aerocity_method.contracts.io import finite_number, read_json_object, require_identifier

SCHEMA_VERSION = "marvel-adapter-contract-v2"
STRATEGIES = frozenset({"random", "frontier", "greedy", "sweep"})
UPSTREAM_METRIC_KEYS = frozenset(
    {
        "travel_dist",
        "explored_rate",
        "success_rate",
        "dist_to_0_90",
        "length_history",
        "explored_rate_history",
        "overlap_ratio_history",
    }
)


@dataclass(frozen=True, slots=True)
class MarvelProtocol:
    upstream_commit: str
    development_map_dir: str
    development_map_count: int
    upstream_test_map_dir: str
    upstream_test_map_count: int
    excluded_test_maps: tuple[str, ...]
    primary_agents: int
    pilot_agents: tuple[int, ...]
    fov_degrees: int
    sensor_range_m: float
    max_episode_steps: int
    schema_version: str = SCHEMA_VERSION

    @classmethod
    def load(cls, path: Path) -> MarvelProtocol:
        payload = read_json_object(path)
        expected = {
            "schema_version",
            "benchmark_id",
            "upstream_commit",
            "splits",
            "primary_agents",
            "pilot_agents",
            "fov_degrees",
            "sensor_range_m",
            "max_episode_steps",
            "primary_metric",
            "claim_limit",
        }
        if set(payload) != expected:
            raise ValueError("MARVEL protocol fields mismatch")
        if payload["schema_version"] != SCHEMA_VERSION:
            raise ValueError("MARVEL protocol schema version mismatch")
        if payload["benchmark_id"] != "MARVEL":
            raise ValueError("MARVEL protocol benchmark_id mismatch")
        if payload["primary_metric"] != "explored_rate_auc_over_max_team_distance":
            raise ValueError("MARVEL primary metric changed without a schema revision")
        splits = payload["splits"]
        if set(splits) != {"development", "upstream_test"}:
            raise ValueError("MARVEL requires development and upstream_test splits")
        development = splits["development"]
        upstream_test = splits["upstream_test"]
        if development.get("usage") != "tuning" or upstream_test.get("usage") != "frozen_test":
            raise ValueError("MARVEL split usage must remain tuning/frozen_test")
        if set(development) != {"path", "count", "usage"}:
            raise ValueError("MARVEL development split fields mismatch")
        if set(upstream_test) != {"path", "count", "usage", "excluded_smoke_maps"}:
            raise ValueError("MARVEL upstream_test split fields mismatch")
        protocol = cls(
            upstream_commit=str(payload["upstream_commit"]),
            development_map_dir=str(development["path"]),
            development_map_count=int(development["count"]),
            upstream_test_map_dir=str(upstream_test["path"]),
            upstream_test_map_count=int(upstream_test["count"]),
            excluded_test_maps=tuple(str(value) for value in upstream_test["excluded_smoke_maps"]),
            primary_agents=int(payload["primary_agents"]),
            pilot_agents=tuple(int(value) for value in payload["pilot_agents"]),
            fov_degrees=int(payload["fov_degrees"]),
            sensor_range_m=finite_number(payload["sensor_range_m"], "sensor_range_m"),
            max_episode_steps=int(payload["max_episode_steps"]),
        )
        protocol._validate()
        return protocol

    def _validate(self) -> None:
        if len(self.upstream_commit) != 40:
            raise ValueError("MARVEL protocol requires a full upstream commit")
        if self.development_map_count <= 0 or self.upstream_test_map_count <= 0:
            raise ValueError("MARVEL split counts must be positive")
        if not self.excluded_test_maps or len(self.excluded_test_maps) != len(
            set(self.excluded_test_maps)
        ):
            raise ValueError("MARVEL requires unique excluded smoke maps")
        if any(
            Path(value).name != value or not value.endswith(".png")
            for value in self.excluded_test_maps
        ):
            raise ValueError("excluded MARVEL smoke maps must be plain PNG filenames")
        if len(self.excluded_test_maps) >= self.upstream_test_map_count:
            raise ValueError("MARVEL exclusions cannot consume the frozen test split")
        if not self.pilot_agents or self.primary_agents not in self.pilot_agents:
            raise ValueError("primary_agents must be included in pilot_agents")
        if any(value <= 0 for value in self.pilot_agents):
            raise ValueError("pilot agent counts must be positive")
        if not (0 < self.fov_degrees <= 360):
            raise ValueError("fov_degrees must be in (0, 360]")
        if self.sensor_range_m <= 0 or self.max_episode_steps <= 0:
            raise ValueError("sensor range and episode steps must be positive")

    def audit_checkout(self, checkout: Path) -> dict[str, object]:
        if not checkout.is_dir():
            return {
                "status": "NOT_DEPLOYED",
                "map_counts": {"development": 0, "upstream_test": 0},
                "excluded_test_maps": list(self.excluded_test_maps),
                "evaluable_test_map_count": 0,
                "checkpoint_present": False,
                "errors": ["CHECKOUT_MISSING"],
            }
        counts = {}
        errors = []
        for split, relative, expected in (
            ("development", self.development_map_dir, self.development_map_count),
            ("upstream_test", self.upstream_test_map_dir, self.upstream_test_map_count),
        ):
            directory = checkout / relative
            observed = len(tuple(path for path in directory.glob("*.png") if path.is_file()))
            counts[split] = observed
            if observed != expected:
                errors.append(f"{split.upper()}_MAP_COUNT_MISMATCH")
        checkpoint = checkout / "load_model" / "MARVEL" / "checkpoint.pth"
        test_directory = checkout / self.upstream_test_map_dir
        missing_exclusions = [
            name for name in self.excluded_test_maps if not (test_directory / name).is_file()
        ]
        if missing_exclusions:
            errors.append("EXCLUDED_SMOKE_MAP_MISSING")
        if not checkpoint.is_file():
            errors.append("CHECKPOINT_MISSING")
        return {
            "status": "PASS" if not errors else "FAIL",
            "map_counts": counts,
            "excluded_test_maps": list(self.excluded_test_maps),
            "evaluable_test_map_count": self.upstream_test_map_count - len(self.excluded_test_maps),
            "checkpoint_present": checkpoint.is_file(),
            "errors": errors,
        }


@dataclass(frozen=True, slots=True)
class MarvelCandidate:
    candidate_id: str
    utility: float
    distance: float
    heading_change_degrees: float
    valid: bool = True

    def __post_init__(self) -> None:
        require_identifier(self.candidate_id, "candidate_id")
        object.__setattr__(self, "utility", finite_number(self.utility, "utility"))
        distance = finite_number(self.distance, "distance")
        heading_change = finite_number(self.heading_change_degrees, "heading_change_degrees")
        if distance < 0 or not (0 <= heading_change <= 180):
            raise ValueError("candidate distance/heading change is outside its legal range")
        object.__setattr__(self, "distance", distance)
        object.__setattr__(self, "heading_change_degrees", heading_change)


def select_marvel_candidate(
    strategy: str, candidates: tuple[MarvelCandidate, ...], seed: int
) -> MarvelCandidate:
    if strategy not in STRATEGIES:
        raise ValueError(f"unsupported MARVEL strategy {strategy!r}")
    legal = tuple(candidate for candidate in candidates if candidate.valid)
    if not legal:
        raise ValueError("MARVEL selector requires at least one legal candidate")
    if strategy == "random":
        return random.Random(seed).choice(legal)
    if strategy == "frontier":
        positive = tuple(candidate for candidate in legal if candidate.utility > 0)
        pool = positive or legal
        return min(pool, key=lambda row: (row.distance, -row.utility, row.candidate_id))
    if strategy == "greedy":
        return max(
            legal,
            key=lambda row: (
                row.utility,
                -row.distance,
                -row.heading_change_degrees,
                row.candidate_id,
            ),
        )
    return min(
        legal,
        key=lambda row: (row.heading_change_degrees, -row.utility, row.distance, row.candidate_id),
    )


@dataclass(frozen=True, slots=True)
class MarvelEpisodeMetrics:
    travel_distance: float
    final_explored_rate: float
    success: bool
    distance_to_90: float | None
    explored_rate_auc_over_max_team_distance: float
    mean_overlap_ratio: float

    @classmethod
    def from_upstream(cls, payload: dict[str, Any]) -> MarvelEpisodeMetrics:
        extra = set(payload) - UPSTREAM_METRIC_KEYS
        missing = UPSTREAM_METRIC_KEYS - set(payload)
        if extra or missing:
            raise ValueError(
                f"MARVEL metric fields mismatch; missing={sorted(missing)}, extra={sorted(extra)}"
            )
        distances = tuple(
            finite_number(value, "length_history") for value in payload["length_history"]
        )
        explored = tuple(
            finite_number(value, "explored_rate_history")
            for value in payload["explored_rate_history"]
        )
        overlap = tuple(
            finite_number(value, "overlap_ratio_history")
            for value in payload["overlap_ratio_history"]
        )
        if not distances or len(distances) != len(explored) or len(overlap) != len(explored):
            raise ValueError("MARVEL metric histories must have matching non-zero lengths")
        if any(right < left for left, right in zip(distances[:-1], distances[1:], strict=True)):
            raise ValueError("MARVEL distance history must be non-decreasing")
        if any(not 0 <= value <= 1 for value in explored + overlap):
            raise ValueError("MARVEL explored/overlap rates must be in [0, 1]")
        final_rate = finite_number(payload["explored_rate"], "explored_rate")
        if not 0 <= final_rate <= 1 or abs(final_rate - explored[-1]) > 1e-9:
            raise ValueError("MARVEL final explored rate is inconsistent with its history")
        total_distance = distances[-1]
        if total_distance > 0:
            area = sum(
                (right_x - left_x) * (left_y + right_y) / 2
                for left_x, right_x, left_y, right_y in zip(
                    distances[:-1], distances[1:], explored[:-1], explored[1:], strict=True
                )
            )
            normalized_auc = area / total_distance
        else:
            normalized_auc = explored[-1]
        raw_distance_to_90 = payload["dist_to_0_90"]
        distance_to_90 = (
            None
            if raw_distance_to_90 in ([], None)
            else finite_number(raw_distance_to_90, "dist_to_0_90")
        )
        success = bool(payload["success_rate"])
        if success and final_rate <= 0.99:
            raise ValueError("MARVEL success requires final explored rate above 0.99")
        return cls(
            travel_distance=finite_number(payload["travel_dist"], "travel_dist"),
            final_explored_rate=final_rate,
            success=success,
            distance_to_90=distance_to_90,
            explored_rate_auc_over_max_team_distance=normalized_auc,
            mean_overlap_ratio=sum(overlap) / len(overlap),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "travel_distance": self.travel_distance,
            "final_explored_rate": self.final_explored_rate,
            "success": self.success,
            "distance_to_90": self.distance_to_90,
            "explored_rate_auc_over_max_team_distance": (
                self.explored_rate_auc_over_max_team_distance
            ),
            "mean_overlap_ratio": self.mean_overlap_ratio,
        }
