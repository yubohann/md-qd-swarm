"""Candidate identifiers and serialization."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    values: dict[str, Any]
    generation: int
    source: str
    parent_ids: tuple[str, ...] = ()
    operator_id: str | None = None
    target_descriptor: tuple[float, ...] | None = None

    @classmethod
    def build(
        cls,
        *,
        values: dict[str, Any],
        generation: int,
        source: str,
        index: int,
        parent_ids: tuple[str, ...] = (),
        operator_id: str | None = None,
        target_descriptor: tuple[float, ...] | None = None,
    ) -> "Candidate":
        material = json.dumps(
            {
                "generation": generation,
                "index": index,
                "operator_id": operator_id,
                "source": source,
                "target_descriptor": target_descriptor,
                "values": values,
            },
            sort_keys=True,
        )
        digest = hashlib.sha1(material.encode("utf-8")).hexdigest()[:10]
        return cls(
            candidate_id=f"g{generation:03d}_{index:04d}_{digest}",
            values=values,
            generation=generation,
            source=source,
            parent_ids=parent_ids,
            operator_id=operator_id,
            target_descriptor=target_descriptor,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "md_qd_swarm_candidate_v1",
            "candidate_id": self.candidate_id,
            "generation": self.generation,
            "source": self.source,
            "parent_ids": list(self.parent_ids),
            "operator_id": self.operator_id,
            "target_descriptor": list(self.target_descriptor) if self.target_descriptor is not None else None,
            "values": self.values,
        }

