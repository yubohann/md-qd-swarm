"""Machine-enforced M0-H historical regression gate."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from aerocity_method.contracts.io import require_identifier, require_sha256
from aerocity_method.contracts.models import ABI_VERSION

_PITFALL_RE = re.compile(r"^(P\d{2}(?:_[A-Z0-9_]+)?|HIST-[A-Z0-9_-]+)$")


@dataclass(frozen=True, slots=True)
class HistoricalRegressionRecord:
    run_or_change_id: str
    authority_version: str
    code_snapshot_hash: str
    config_hash: str
    task_scene: str
    split_role: str
    historical_pitfall_ids: tuple[str, ...]
    related_review_paths: tuple[str, ...]
    preventive_controls: tuple[str, ...]
    falsification_tests: tuple[str, ...]
    falsification_results: tuple[str, ...]
    artifact_completeness_status: str
    open_upstream_failures: tuple[str, ...]
    not_applicable_justification: str = ""
    schema_version: str = ABI_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != ABI_VERSION:
            raise ValueError("historical regression schema version mismatch")
        for name in ("run_or_change_id", "authority_version", "task_scene", "split_role"):
            require_identifier(getattr(self, name), name)
        require_sha256(self.code_snapshot_hash, "code_snapshot_hash")
        require_sha256(self.config_hash, "config_hash")
        for pitfall in self.historical_pitfall_ids:
            if pitfall != "NONE_WITH_JUSTIFICATION" and _PITFALL_RE.fullmatch(pitfall) is None:
                raise ValueError(f"invalid historical pitfall ID {pitfall!r}")
        for collection_name in (
            "related_review_paths",
            "preventive_controls",
            "falsification_tests",
            "falsification_results",
            "open_upstream_failures",
        ):
            for value in getattr(self, collection_name):
                require_identifier(value, collection_name)
        if self.artifact_completeness_status not in {"PASS", "OPEN", "FAIL"}:
            raise ValueError("invalid artifact completeness status")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_or_change_id": self.run_or_change_id,
            "authority_version": self.authority_version,
            "code_snapshot_hash": self.code_snapshot_hash,
            "config_hash": self.config_hash,
            "task_scene": self.task_scene,
            "split_role": self.split_role,
            "historical_pitfall_ids": self.historical_pitfall_ids,
            "related_review_paths": self.related_review_paths,
            "preventive_controls": self.preventive_controls,
            "falsification_tests": self.falsification_tests,
            "falsification_results": self.falsification_results,
            "artifact_completeness_status": self.artifact_completeness_status,
            "open_upstream_failures": self.open_upstream_failures,
            "not_applicable_justification": self.not_applicable_justification,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> HistoricalRegressionRecord:
        return cls(
            run_or_change_id=payload["run_or_change_id"],
            authority_version=payload["authority_version"],
            code_snapshot_hash=payload["code_snapshot_hash"],
            config_hash=payload["config_hash"],
            task_scene=payload["task_scene"],
            split_role=payload["split_role"],
            historical_pitfall_ids=tuple(payload["historical_pitfall_ids"]),
            related_review_paths=tuple(payload.get("related_review_paths", [])),
            preventive_controls=tuple(payload.get("preventive_controls", [])),
            falsification_tests=tuple(payload.get("falsification_tests", [])),
            falsification_results=tuple(payload.get("falsification_results", [])),
            artifact_completeness_status=payload["artifact_completeness_status"],
            open_upstream_failures=tuple(payload.get("open_upstream_failures", [])),
            not_applicable_justification=payload.get("not_applicable_justification", ""),
            schema_version=payload.get("schema_version", ABI_VERSION),
        )


@dataclass(frozen=True, slots=True)
class HistoryGateReport:
    status: str
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.status not in {"PASS", "OPEN", "FAIL", "NOT_APPLICABLE"}:
            raise ValueError("invalid history gate status")

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "reasons": self.reasons}


def evaluate_history_gate(record: HistoricalRegressionRecord) -> HistoryGateReport:
    reasons: list[str] = []
    if not record.historical_pitfall_ids:
        reasons.append("MISSING_PITFALL_IDS")
    none_only = record.historical_pitfall_ids == ("NONE_WITH_JUSTIFICATION",)
    if none_only and not record.not_applicable_justification.strip():
        reasons.append("MISSING_NOT_APPLICABLE_JUSTIFICATION")
    if not none_only:
        if not record.related_review_paths:
            reasons.append("MISSING_REVIEW_PATHS")
        if not record.preventive_controls:
            reasons.append("MISSING_PREVENTIVE_CONTROLS")
        if not record.falsification_tests:
            reasons.append("MISSING_FALSIFICATION_TESTS")
        if len(record.falsification_results) != len(record.falsification_tests):
            reasons.append("FALSIFICATION_RESULT_COUNT_MISMATCH")
    failed_falsifiers = [
        result for result in record.falsification_results if result.upper().startswith("FAIL")
    ]
    if record.artifact_completeness_status == "FAIL" or failed_falsifiers:
        return HistoryGateReport("FAIL", tuple(reasons + ["CONFIRMED_HISTORICAL_REGRESSION"]))
    if record.open_upstream_failures:
        return HistoryGateReport("OPEN", tuple(reasons + ["OPEN_UPSTREAM_FAILURES"]))
    if record.artifact_completeness_status == "OPEN" or reasons:
        return HistoryGateReport("OPEN", tuple(reasons or ["ARTIFACTS_OPEN"]))
    if none_only:
        return HistoryGateReport("NOT_APPLICABLE", ("JUSTIFIED_NOT_APPLICABLE",))
    return HistoryGateReport("PASS", ("ALL_RELEVANT_CONTROLS_FALSIFIED",))

