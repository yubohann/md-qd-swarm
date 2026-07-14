"""MissionSpec schema and helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MissionSpec:
    mission_id: str
    task_type: str
    agent_count: int
    map_size: tuple[float, float, float]
    obstacle_density: float
    target_density: float
    communication_top_k: int
    time_limit: int
    raw: dict[str, Any]

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "MissionSpec":
        map_size = payload.get("map_size", [50.0, 50.0, 8.0])
        return cls(
            mission_id=str(payload["mission_id"]),
            task_type=str(payload["task_type"]),
            agent_count=int(payload.get("agent_count", 6)),
            map_size=(float(map_size[0]), float(map_size[1]), float(map_size[2])),
            obstacle_density=float(payload.get("obstacle_density", 0.25)),
            target_density=float(payload.get("target_density", 0.25)),
            communication_top_k=int(payload.get("communication_spec", {}).get("top_k", 4)),
            time_limit=int(payload.get("time_limit", 256)),
            raw=payload,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "mission_id": self.mission_id,
            "task_type": self.task_type,
            "agent_count": self.agent_count,
            "map_size": list(self.map_size),
            "obstacle_density": self.obstacle_density,
            "target_density": self.target_density,
            "communication_top_k": self.communication_top_k,
            "time_limit": self.time_limit,
            "raw": self.raw,
        }

