"""Quality-diversity archive."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .descriptors import Descriptor


@dataclass
class ArchiveCell:
    cell_id: str
    descriptor: Descriptor
    quality: float
    record: dict[str, Any]


class QDArchive:
    def __init__(self, *, bins: int = 8, descriptor_dim: int | None = None) -> None:
        if bins < 2:
            raise ValueError("QDArchive bins must be >= 2")
        self.bins = bins
        self.descriptor_dim = descriptor_dim
        self.cells: dict[str, ArchiveCell] = {}

    def cell_id(self, descriptor: Descriptor) -> str:
        if self.descriptor_dim is None:
            self.descriptor_dim = len(descriptor.values)
        elif self.descriptor_dim != len(descriptor.values):
            raise ValueError(f"archive descriptor dim changed from {self.descriptor_dim} to {len(descriptor.values)}")
        coords = []
        for value in descriptor.values:
            idx = int(max(0, min(self.bins - 1, value * self.bins)))
            coords.append(str(idx))
        return "_".join(coords)

    def update(
        self,
        *,
        descriptor: Descriptor,
        quality: float,
        record: dict[str, Any],
        update_rule: str = "quality",
    ) -> bool:
        cell_id = self.cell_id(descriptor)
        old = self.cells.get(cell_id)
        if old is None or self._should_replace(old.record, old.quality, record, quality, update_rule):
            self.cells[cell_id] = ArchiveCell(cell_id=cell_id, descriptor=descriptor, quality=quality, record=record)
            return True
        return False

    def _should_replace(
        self,
        old_record: dict[str, Any],
        old_quality: float,
        new_record: dict[str, Any],
        new_quality: float,
        update_rule: str,
    ) -> bool:
        if update_rule != "feasibility_first":
            return new_quality > old_quality
        old_feasible = self._is_feasible(old_record)
        new_feasible = self._is_feasible(new_record)
        if new_feasible and not old_feasible:
            return True
        if old_feasible and not new_feasible:
            return False
        if new_feasible and old_feasible:
            return new_quality > old_quality
        new_violation_key = self._violation_key(new_record)
        old_violation_key = self._violation_key(old_record)
        if new_violation_key != old_violation_key:
            return new_violation_key < old_violation_key
        return new_quality > old_quality

    @staticmethod
    def _is_feasible(record: dict[str, Any]) -> bool:
        return bool((record.get("constraint_report") or {}).get("feasible", False))

    @staticmethod
    def _violation_key(record: dict[str, Any]) -> tuple[float, float]:
        constraint = record.get("constraint_report") or {}
        return (
            float(constraint.get("violation_count", 999.0)),
            float(constraint.get("constraint_violation", 999.0)),
        )

    def records(self) -> list[dict[str, Any]]:
        return [cell.record for cell in sorted(self.cells.values(), key=lambda item: item.cell_id)]

    def coverage(self) -> float:
        dim = int(self.descriptor_dim or 4)
        return len(self.cells) / float(self.bins ** dim)

    def qd_score(self) -> float:
        return sum(max(0.0, cell.quality) for cell in self.cells.values())

    def feasible_cells(self) -> list[ArchiveCell]:
        return [cell for cell in self.cells.values() if self._is_feasible(cell.record)]

    def feasible_coverage(self) -> float:
        dim = int(self.descriptor_dim or 4)
        return len(self.feasible_cells()) / float(self.bins ** dim)

    def feasible_qd_score(self) -> float:
        return sum(max(0.0, cell.quality) for cell in self.feasible_cells())

    def best(self, count: int) -> list[dict[str, Any]]:
        return [
            cell.record
            for cell in sorted(self.cells.values(), key=lambda item: item.quality, reverse=True)[:count]
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "md_qd_swarm_archive_v1",
            "bins": self.bins,
            "descriptor_dim": int(self.descriptor_dim or 4),
            "coverage": self.coverage(),
            "qd_score": self.qd_score(),
            "cell_count": len(self.cells),
            "feasible_coverage": self.feasible_coverage(),
            "feasible_qd_score": self.feasible_qd_score(),
            "feasible_cell_count": len(self.feasible_cells()),
            "cells": [
                {
                    "cell_id": cell.cell_id,
                    "quality": cell.quality,
                    "descriptor": cell.descriptor.to_dict(),
                    "candidate_id": cell.record["candidate_id"],
                    "feasible": self._is_feasible(cell.record),
                }
                for cell in sorted(self.cells.values(), key=lambda item: item.cell_id)
            ],
        }
