"""External baseline deployment contracts.

The contract deliberately distinguishes a locked checkout from a successful
build, a successful upstream smoke, and admission into our experiment matrix.
No third-party source is imported into the core package by this module.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from aerocity_method.contracts.io import read_json_object, require_identifier

SCHEMA_VERSION = "external-baseline-deployments-v1"
KINDS = frozenset({"benchmark", "algorithm", "framework", "planner"})
REUSE_POLICIES = frozenset({"core_reuse_allowed", "run_only", "reference_only"})
SOURCE_STATES = frozenset({"locked", "missing"})
BUILD_STATES = frozenset({"passed", "not_required", "pending", "blocked"})
SMOKE_STATES = frozenset({"passed", "pending", "blocked", "not_applicable"})
ADMISSION_STATES = frozenset(
    {"admitted", "run_only", "smoke_passed_not_integrated", "source_locked", "blocked"}
)
UNRESOLVED_LICENSES = frozenset({"UNRESOLVED", "NONE", "UNKNOWN"})
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


def _relative_path(raw: object, field: str) -> str:
    value = str(raw).replace("\\", "/")
    path = PurePosixPath(value)
    if path.is_absolute() or not value or ".." in path.parts:
        raise ValueError(f"{field} must be a safe repository-relative path")
    return value


@dataclass(frozen=True, slots=True)
class ExternalBaselineEntry:
    baseline_id: str
    display_name: str
    kind: str
    role: str
    upstream_url: str
    local_path: str
    commit: str
    license_id: str
    reuse_policy: str
    environment: str
    source_status: str
    build_status: str
    smoke_status: str
    admission_status: str
    required_source_artifacts: tuple[str, ...]
    required_smoke_artifacts: tuple[str, ...]
    notes: str

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ExternalBaselineEntry:
        required = {
            "baseline_id",
            "display_name",
            "kind",
            "role",
            "upstream_url",
            "local_path",
            "commit",
            "license_id",
            "reuse_policy",
            "environment",
            "source_status",
            "build_status",
            "smoke_status",
            "admission_status",
            "required_source_artifacts",
            "required_smoke_artifacts",
            "notes",
        }
        if set(payload) != required:
            missing = sorted(required - set(payload))
            extra = sorted(set(payload) - required)
            raise ValueError(f"external baseline fields mismatch; missing={missing}, extra={extra}")
        source_artifacts = tuple(
            _relative_path(item, "required_source_artifact")
            for item in payload["required_source_artifacts"]
        )
        smoke_artifacts = tuple(
            _relative_path(item, "required_smoke_artifact")
            for item in payload["required_smoke_artifacts"]
        )
        entry = cls(
            baseline_id=require_identifier(payload["baseline_id"], "baseline_id"),
            display_name=str(payload["display_name"]),
            kind=str(payload["kind"]),
            role=require_identifier(payload["role"], "external role"),
            upstream_url=str(payload["upstream_url"]),
            local_path=_relative_path(payload["local_path"], "local_path"),
            commit=str(payload["commit"]).casefold(),
            license_id=str(payload["license_id"]),
            reuse_policy=str(payload["reuse_policy"]),
            environment=require_identifier(payload["environment"], "environment"),
            source_status=str(payload["source_status"]),
            build_status=str(payload["build_status"]),
            smoke_status=str(payload["smoke_status"]),
            admission_status=str(payload["admission_status"]),
            required_source_artifacts=source_artifacts,
            required_smoke_artifacts=smoke_artifacts,
            notes=str(payload["notes"]),
        )
        entry._validate()
        return entry

    def _validate(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unsupported external kind {self.kind!r}")
        if self.reuse_policy not in REUSE_POLICIES:
            raise ValueError(f"unsupported reuse policy {self.reuse_policy!r}")
        if self.source_status not in SOURCE_STATES:
            raise ValueError(f"unsupported source state {self.source_status!r}")
        if self.build_status not in BUILD_STATES:
            raise ValueError(f"unsupported build state {self.build_status!r}")
        if self.smoke_status not in SMOKE_STATES:
            raise ValueError(f"unsupported smoke state {self.smoke_status!r}")
        if self.admission_status not in ADMISSION_STATES:
            raise ValueError(f"unsupported admission state {self.admission_status!r}")
        if self.source_status == "locked" and not COMMIT_RE.fullmatch(self.commit):
            raise ValueError("a locked source requires a full 40-character git commit")
        if self.source_status == "missing":
            if self.build_status != "blocked" or self.smoke_status != "blocked":
                raise ValueError("a missing source must have blocked build and smoke states")
            if self.admission_status != "blocked":
                raise ValueError("a missing source cannot be admitted into the experiment matrix")
        if self.smoke_status == "passed" and not self.required_smoke_artifacts:
            raise ValueError("passed smoke requires at least one evidence artifact")
        if self.admission_status in {"admitted", "run_only", "smoke_passed_not_integrated"}:
            if self.smoke_status != "passed":
                raise ValueError("executable/admitted status requires passed smoke")
            if self.build_status not in {"passed", "not_required"}:
                raise ValueError("executable/admitted status requires a usable build")
        if self.admission_status == "admitted":
            if self.reuse_policy != "core_reuse_allowed":
                raise ValueError("admitted code must explicitly allow core reuse")
            if self.license_id.upper() in UNRESOLVED_LICENSES:
                raise ValueError("unresolved license cannot be admitted for reuse")
        if self.license_id.upper() in UNRESOLVED_LICENSES and self.reuse_policy != "run_only":
            raise ValueError("unresolved-license source must remain run-only")

    @property
    def executable(self) -> bool:
        return self.admission_status in {
            "admitted",
            "run_only",
            "smoke_passed_not_integrated",
        }

    @property
    def matrix_eligible(self) -> bool:
        return self.admission_status in {"admitted", "run_only"}

    @property
    def core_reuse_allowed(self) -> bool:
        return self.admission_status == "admitted" and self.reuse_policy == "core_reuse_allowed"


class ExternalBaselineRegistry:
    def __init__(self, payload: dict[str, Any]) -> None:
        if payload.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("external baseline deployment schema version mismatch")
        entries = tuple(ExternalBaselineEntry.from_dict(row) for row in payload.get("entries", ()))
        if not entries:
            raise ValueError("external baseline registry must not be empty")
        names = [entry.baseline_id for entry in entries]
        if len(names) != len(set(names)):
            raise ValueError("duplicate external baseline_id")
        self._entries = {entry.baseline_id: entry for entry in entries}

    @classmethod
    def load(cls, path: Path) -> ExternalBaselineRegistry:
        return cls(read_json_object(path))

    def entries(self) -> tuple[ExternalBaselineEntry, ...]:
        return tuple(sorted(self._entries.values(), key=lambda row: row.baseline_id))

    def get(self, baseline_id: str) -> ExternalBaselineEntry:
        try:
            return self._entries[baseline_id]
        except KeyError as exc:
            raise ValueError(f"unknown external baseline {baseline_id!r}") from exc


def _run_git(path: Path, *arguments: str) -> tuple[int, str]:
    completed = subprocess.run(
        ("git", "-C", str(path), *arguments),
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    return completed.returncode, completed.stdout.strip()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_external_baselines(root: Path, registry: ExternalBaselineRegistry) -> dict[str, Any]:
    root = root.resolve()
    rows: list[dict[str, Any]] = []
    integrity_failures = 0
    for entry in registry.entries():
        checkout = (root / entry.local_path).resolve()
        if root not in checkout.parents:
            raise ValueError("external checkout resolved outside project root")
        errors: list[str] = []
        actual_commit = None
        dirty_paths: tuple[str, ...] = ()
        ignored_generated_paths: tuple[str, ...] = ()
        actual_remote = None
        checkout_exists = checkout.is_dir()
        source_declared_missing = entry.source_status == "missing"
        if not checkout_exists:
            if not source_declared_missing:
                errors.append("CHECKOUT_MISSING")
        elif source_declared_missing:
            errors.append("UNDECLARED_CHECKOUT_PRESENT")
        else:
            code, actual_commit = _run_git(checkout, "rev-parse", "HEAD")
            if code != 0:
                errors.append("NOT_A_GIT_CHECKOUT")
            elif actual_commit.casefold() != entry.commit:
                errors.append("COMMIT_MISMATCH")
            code, status = _run_git(checkout, "status", "--porcelain", "--untracked-files=all")
            if code != 0:
                errors.append("GIT_STATUS_FAILED")
            elif status:
                status_lines = tuple(line for line in status.splitlines() if line)
                ignored_generated_paths = tuple(
                    line
                    for line in status_lines
                    if "__pycache__/" in line.replace("\\", "/") and line.endswith(".pyc")
                )
                dirty_paths = tuple(
                    line for line in status_lines if line not in ignored_generated_paths
                )
                if dirty_paths:
                    errors.append("DIRTY_CHECKOUT")
            code, actual_remote = _run_git(checkout, "remote", "get-url", "origin")
            if code != 0:
                errors.append("ORIGIN_MISSING")
            elif actual_remote.rstrip("/").casefold() != entry.upstream_url.rstrip("/").casefold():
                errors.append("ORIGIN_MISMATCH")
        source_artifacts: list[dict[str, Any]] = []
        for relative in entry.required_source_artifacts:
            path = checkout / relative
            exists = path.is_file()
            if checkout_exists and not source_declared_missing and not exists:
                errors.append(f"SOURCE_ARTIFACT_MISSING:{relative}")
            source_artifacts.append(
                {"path": relative, "exists": exists, "sha256": _sha256(path) if exists else None}
            )
        smoke_artifacts: list[dict[str, Any]] = []
        for relative in entry.required_smoke_artifacts:
            path = root / relative
            exists = path.is_file()
            if not source_declared_missing and not exists:
                errors.append(f"SMOKE_ARTIFACT_MISSING:{relative}")
            smoke_artifacts.append(
                {"path": relative, "exists": exists, "sha256": _sha256(path) if exists else None}
            )
        status_consistent = not errors
        if not status_consistent:
            integrity_failures += 1
        rows.append(
            {
                "baseline_id": entry.baseline_id,
                "display_name": entry.display_name,
                "kind": entry.kind,
                "role": entry.role,
                "declared": {
                    "source_status": entry.source_status,
                    "build_status": entry.build_status,
                    "smoke_status": entry.smoke_status,
                    "admission_status": entry.admission_status,
                    "reuse_policy": entry.reuse_policy,
                    "license_id": entry.license_id,
                },
                "observed": {
                    "checkout": str(checkout),
                    "commit": actual_commit,
                    "origin": actual_remote,
                    "dirty_paths": list(dirty_paths),
                    "ignored_generated_paths": list(ignored_generated_paths),
                    "source_artifacts": source_artifacts,
                    "smoke_artifacts": smoke_artifacts,
                },
                "deployment_status": (
                    "NOT_DEPLOYED" if source_declared_missing else "DEPLOYED"
                ),
                "executable": entry.executable and status_consistent,
                "matrix_eligible": entry.matrix_eligible and status_consistent,
                "core_reuse_allowed": entry.core_reuse_allowed and status_consistent,
                "integrity_status": (
                    "NOT_DEPLOYED"
                    if source_declared_missing and status_consistent
                    else "PASS" if status_consistent else "FAIL"
                ),
                "errors": errors,
                "notes": entry.notes,
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "status": (
            "FAIL"
            if integrity_failures
            else "PASS_WITH_BLOCKED_ENTRIES"
            if any(row["deployment_status"] == "NOT_DEPLOYED" for row in rows)
            else "PASS"
        ),
        "integrity_failures": integrity_failures,
        "counts": {
            "registered": len(rows),
            "source_locked": sum(row["declared"]["source_status"] == "locked" for row in rows),
            "not_deployed": sum(
                row["deployment_status"] == "NOT_DEPLOYED" for row in rows
            ),
            "smoke_passed": sum(row["declared"]["smoke_status"] == "passed" for row in rows),
            "matrix_eligible": sum(bool(row["matrix_eligible"]) for row in rows),
            "core_reuse_allowed": sum(bool(row["core_reuse_allowed"]) for row in rows),
        },
        "entries": rows,
    }
