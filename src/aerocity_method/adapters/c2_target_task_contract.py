"""C²-specific loader for the evaluator-private geometry-search task contract.

Loading this file proves only that the task interface is explicitly frozen.  It
does not create C² target assets or turn the generic opportunity compiler into
a C² LOS adapter.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aerocity_method.contracts.io import read_json_object, require_identifier
from aerocity_method.contracts.privacy import walk_public_payload
from aerocity_method.evaluation.target_search import SearchSensorContract

C2_TARGET_SEARCH_CONTRACT_SCHEMA_VERSION = "c2-target-search-contract-v1"
_SENSOR_FIELDS = frozenset(
    {
        "min_range_m",
        "max_range_m",
        "horizontal_fov_degrees",
        "vertical_fov_degrees",
        "min_surface_facing_cosine",
        "dwell_seconds",
        "max_sample_gap_seconds",
    }
)
_REQUIRED_PRIVATE_FIELDS = frozenset(
    {
        "target_truth",
        "target_coordinates",
        "supporting_surface_id",
        "oracle_outcome",
    }
)


@dataclass(frozen=True, slots=True)
class C2TargetSearchContract:
    benchmark_id: str
    task_interface: str
    method_visibility: str
    sensor_contract: SearchSensorContract
    claim_limit: str
    schema_version: str = C2_TARGET_SEARCH_CONTRACT_SCHEMA_VERSION

    @classmethod
    def load(cls, path: Path) -> C2TargetSearchContract:
        payload = read_json_object(path)
        expected = {
            "schema_version",
            "benchmark_id",
            "task_interface",
            "method_visibility",
            "private_evaluator_fields",
            "observation_contract",
            "claim_limit",
        }
        if set(payload) != expected:
            raise ValueError("C2 target-search contract fields mismatch")
        if payload["schema_version"] != C2_TARGET_SEARCH_CONTRACT_SCHEMA_VERSION:
            raise ValueError("C2 target-search contract schema version mismatch")
        if payload["benchmark_id"] != "C2-Explorer-MARSIM":
            raise ValueError("C2 target-search benchmark ID mismatch")
        if payload["task_interface"] != "geometry-search-3d":
            raise ValueError("C2 task interface must remain geometry-search-3d")
        if payload["method_visibility"] != "public_sensor_pose_and_geometry_only":
            raise ValueError("C2 method visibility boundary mismatch")
        private_fields = payload["private_evaluator_fields"]
        if not isinstance(private_fields, list) or set(private_fields) != _REQUIRED_PRIVATE_FIELDS:
            raise ValueError("C2 private evaluator field boundary mismatch")
        raw_sensor = payload["observation_contract"]
        if not isinstance(raw_sensor, dict) or set(raw_sensor) != _SENSOR_FIELDS:
            raise ValueError("C2 observation contract fields mismatch")
        sensor = SearchSensorContract(**raw_sensor)
        contract = cls(
            benchmark_id=str(payload["benchmark_id"]),
            task_interface=str(payload["task_interface"]),
            method_visibility=str(payload["method_visibility"]),
            sensor_contract=sensor,
            claim_limit=str(payload["claim_limit"]),
        )
        contract.validate()
        return contract

    def validate(self) -> None:
        if self.schema_version != C2_TARGET_SEARCH_CONTRACT_SCHEMA_VERSION:
            raise ValueError("C2 target-search contract schema version mismatch")
        if self.benchmark_id != "C2-Explorer-MARSIM":
            raise ValueError("C2 target-search benchmark ID mismatch")
        if self.task_interface != "geometry-search-3d":
            raise ValueError("C2 task interface must remain geometry-search-3d")
        if self.method_visibility != "public_sensor_pose_and_geometry_only":
            raise ValueError("C2 method visibility boundary mismatch")
        require_identifier(self.claim_limit, "C2 target-search claim_limit")

    def to_method_bootstrap(self) -> dict[str, Any]:
        """Return the target-free payload allowed to enter method code."""

        payload = {
            "schema_version": self.schema_version,
            "benchmark_id": self.benchmark_id,
            "task_interface": self.task_interface,
            "method_visibility": self.method_visibility,
            "observation_contract": self.sensor_contract.to_method_contract(),
        }
        walk_public_payload(payload)
        return payload
