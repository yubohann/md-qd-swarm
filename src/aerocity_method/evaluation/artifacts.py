"""Artifact completeness checks before any scientific classification."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aerocity_method.contracts.io import require_identifier
from aerocity_method.contracts.models import ABI_VERSION


@dataclass(frozen=True, slots=True)
class ArtifactCompletenessReport:
    status: str
    missing_paths: tuple[str, ...]
    duplicate_shard_directories: tuple[str, ...]
    count_consistent: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": ABI_VERSION,
            "status": self.status,
            "missing_paths": self.missing_paths,
            "duplicate_shard_directories": self.duplicate_shard_directories,
            "count_consistent": self.count_consistent,
        }


def validate_artifacts(
    root: str | Path,
    required_paths: Sequence[str],
    shard_directories: Sequence[str],
    *,
    planned: int,
    executed: int,
    failed: int,
) -> ArtifactCompletenessReport:
    resolved_root = Path(root).resolve()
    missing: list[str] = []
    for relative in required_paths:
        require_identifier(relative, "required artifact path")
        path = (resolved_root / relative).resolve()
        try:
            path.relative_to(resolved_root)
        except ValueError as exc:
            raise ValueError("artifact path escapes run root") from exc
        if not path.is_file():
            missing.append(relative)
    shards = tuple(shard_directories)
    resolved_shards: list[str] = []
    for relative in shards:
        require_identifier(relative, "shard directory")
        path = (resolved_root / relative).resolve()
        try:
            path.relative_to(resolved_root)
        except ValueError as exc:
            raise ValueError("shard directory escapes run root") from exc
        normalized = path.relative_to(resolved_root).as_posix()
        resolved_shards.append(normalized)
        if not path.is_dir():
            missing.append(relative)
    duplicates = tuple(
        sorted({value for value in resolved_shards if resolved_shards.count(value) > 1})
    )
    counts = (planned, executed, failed)
    if any(not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in counts):
        raise ValueError("artifact counts must be non-negative integers")
    count_consistent = planned == executed + failed
    status = "PASS" if not missing and not duplicates and count_consistent else "FAIL"
    return ArtifactCompletenessReport(status, tuple(sorted(missing)), duplicates, count_consistent)
