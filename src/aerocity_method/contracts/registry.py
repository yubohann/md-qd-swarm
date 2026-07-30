"""Dependency-free validation for JSON-compatible YAML manifests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aerocity_method.contracts.io import read_json_object, require_identifier
from aerocity_method.contracts.models import ABI_VERSION

ADMISSION_STATES = frozenset({"admitted", "pending_admission", "run_only", "rejected"})


class AdmissionError(ValueError):
    pass


def load_json_yaml(path: str | Path) -> dict[str, Any]:
    """Load a JSON-syntax document with a .yaml extension.

    JSON is a strict subset of YAML, so manifests remain valid YAML without
    adding PyYAML to the minimal M0 dependency surface.
    """

    return read_json_object(path)


@dataclass(frozen=True, slots=True)
class ThirdPartyEntry:
    name: str
    status: str
    paper: str
    url: str
    commit: str
    root_license: str
    role: str
    expected_artifacts: tuple[str, ...]

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ThirdPartyEntry:
        required = {
            "name",
            "status",
            "paper",
            "url",
            "commit",
            "root_license",
            "role",
            "expected_artifacts",
        }
        missing = sorted(required - payload.keys())
        if missing:
            raise ValueError(f"third-party entry missing fields: {missing}")
        unexpected = sorted(payload.keys() - required)
        if unexpected:
            raise ValueError(f"third-party entry contains unexpected fields: {unexpected}")
        name = require_identifier(payload["name"], "third-party name")
        status = payload["status"]
        if status not in ADMISSION_STATES:
            raise ValueError(f"unsupported third-party admission status {status!r}")
        expected = tuple(payload["expected_artifacts"])
        for artifact in expected:
            require_identifier(artifact, "expected artifact")
        entry = cls(
            name=name,
            status=status,
            paper=str(payload["paper"]),
            url=str(payload["url"]),
            commit=str(payload["commit"]),
            root_license=str(payload["root_license"]),
            role=require_identifier(payload["role"], "third-party role"),
            expected_artifacts=expected,
        )
        if entry.status == "admitted":
            if not entry.commit or not entry.root_license or not entry.expected_artifacts:
                raise ValueError("admitted dependency requires commit, license and artifacts")
            if entry.root_license.casefold() in {"unknown", "unverified", "none"}:
                raise ValueError("admitted dependency cannot have unresolved license")
        return entry


class ThirdPartyRegistry:
    def __init__(self, payload: dict[str, Any]) -> None:
        if payload.get("schema_version") != ABI_VERSION:
            raise ValueError("third-party manifest schema version mismatch")
        entries = tuple(ThirdPartyEntry.from_dict(row) for row in payload.get("entries", []))
        if not entries:
            raise ValueError("third-party manifest must contain entries")
        names = [entry.name for entry in entries]
        if len(names) != len(set(names)):
            raise ValueError("third-party manifest contains duplicate names")
        self._entries = {entry.name: entry for entry in entries}

    def get(self, name: str) -> ThirdPartyEntry:
        try:
            return self._entries[name]
        except KeyError as exc:
            raise AdmissionError(f"unregistered dependency {name!r}") from exc

    def require_admitted(self, name: str) -> ThirdPartyEntry:
        entry = self.get(name)
        if entry.status != "admitted":
            raise AdmissionError(
                f"dependency {name!r} is {entry.status!r} and cannot enter the current matrix"
            )
        return entry

    def entries(self) -> tuple[ThirdPartyEntry, ...]:
        return tuple(sorted(self._entries.values(), key=lambda entry: entry.name))


@dataclass(frozen=True, slots=True)
class ExperimentEntry:
    experiment_id: str
    stage: str
    adapter: str
    status: str
    config: str
    split: str


class ExperimentRegistry:
    def __init__(self, payload: dict[str, Any], third_party: ThirdPartyRegistry) -> None:
        if payload.get("schema_version") != ABI_VERSION:
            raise ValueError("experiment registry schema version mismatch")
        entries: dict[str, ExperimentEntry] = {}
        for row in payload.get("entries", []):
            required = {"experiment_id", "stage", "adapter", "status", "config", "split"}
            if set(row) != required:
                raise ValueError("experiment entry fields do not match the frozen schema")
            entry = ExperimentEntry(
                experiment_id=require_identifier(row["experiment_id"], "experiment_id"),
                stage=require_identifier(row["stage"], "stage"),
                adapter=require_identifier(row["adapter"], "adapter"),
                status=require_identifier(row["status"], "status"),
                config=require_identifier(row["config"], "config"),
                split=require_identifier(row["split"], "split"),
            )
            if entry.status not in ADMISSION_STATES:
                raise ValueError("experiment entry has an unsupported admission status")
            if entry.experiment_id in entries:
                raise ValueError("duplicate experiment_id")
            if entry.status == "admitted":
                third_party.require_admitted(entry.adapter)
            entries[entry.experiment_id] = entry
        if not entries:
            raise ValueError("experiment registry must contain entries")
        self._entries = entries

    def require_admitted(self, experiment_id: str) -> ExperimentEntry:
        try:
            entry = self._entries[experiment_id]
        except KeyError as exc:
            raise AdmissionError(f"unregistered experiment {experiment_id!r}") from exc
        if entry.status != "admitted":
            raise AdmissionError(f"experiment {experiment_id!r} is not admitted")
        return entry


@dataclass(frozen=True, slots=True)
class SplitEntry:
    split_id: str
    role: str
    frozen: bool
    one_shot: bool
    opened_count: int


class SplitRegistry:
    def __init__(self, payload: dict[str, Any]) -> None:
        if payload.get("schema_version") != ABI_VERSION:
            raise ValueError("split registry schema version mismatch")
        entries: dict[str, SplitEntry] = {}
        for row in payload.get("entries", []):
            required = {"split_id", "role", "frozen", "one_shot", "opened_count"}
            if set(row) != required:
                raise ValueError("split entry fields do not match the frozen schema")
            if not isinstance(row["frozen"], bool) or not isinstance(row["one_shot"], bool):
                raise ValueError("split frozen and one_shot fields must be boolean")
            if not isinstance(row["opened_count"], int) or isinstance(row["opened_count"], bool):
                raise ValueError("split opened_count must be an integer")
            entry = SplitEntry(
                split_id=require_identifier(row["split_id"], "split_id"),
                role=require_identifier(row["role"], "split role"),
                frozen=row["frozen"],
                one_shot=row["one_shot"],
                opened_count=row["opened_count"],
            )
            if entry.opened_count < 0:
                raise ValueError("opened_count must be non-negative")
            if entry.one_shot and entry.opened_count > 1:
                raise ValueError("one-shot split has been opened more than once")
            if entry.split_id in entries:
                raise ValueError("duplicate split_id")
            entries[entry.split_id] = entry
        if not entries:
            raise ValueError("split registry must contain entries")
        self._entries = entries

    def get(self, split_id: str) -> SplitEntry:
        try:
            return self._entries[split_id]
        except KeyError as exc:
            raise AdmissionError(f"unregistered split {split_id!r}") from exc
