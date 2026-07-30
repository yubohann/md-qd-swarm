"""Pure accounting for public C2 observation-interface witnesses."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class AgentObservationLedger:
    odometry_messages: int = 0
    sensor_pose_messages: int = 0
    geometry_cloud_messages: int = 0
    nonempty_geometry_cloud_messages: int = 0
    source_observation_ids: set[str] = field(default_factory=set)

    def record_odometry(self) -> None:
        self.odometry_messages += 1

    def record_sensor_pose(self) -> None:
        self.sensor_pose_messages += 1

    def record_geometry_cloud(self, source_observation_id: str, point_count: int) -> None:
        if not source_observation_id.strip():
            raise ValueError("source_observation_id must be non-empty")
        if not isinstance(point_count, int) or isinstance(point_count, bool) or point_count < 0:
            raise ValueError("point_count must be a non-negative integer")
        self.geometry_cloud_messages += 1
        if point_count > 0:
            self.nonempty_geometry_cloud_messages += 1
            self.source_observation_ids.add(source_observation_id)

    @property
    def ready(self) -> bool:
        return (
            self.odometry_messages > 0
            and self.sensor_pose_messages > 0
            and self.nonempty_geometry_cloud_messages > 0
            and bool(self.source_observation_ids)
        )

    def summary(self) -> dict[str, int | bool]:
        return {
            "odometry_messages": self.odometry_messages,
            "sensor_pose_messages": self.sensor_pose_messages,
            "geometry_cloud_messages": self.geometry_cloud_messages,
            "nonempty_geometry_cloud_messages": self.nonempty_geometry_cloud_messages,
            "unique_source_observation_ids": len(self.source_observation_ids),
            "ready": self.ready,
        }


class TeamObservationLedger:
    def __init__(self, agent_ids: range) -> None:
        identifiers = tuple(agent_ids)
        if not identifiers or any(
            not isinstance(agent_id, int) or isinstance(agent_id, bool) or agent_id < 1
            for agent_id in identifiers
        ):
            raise ValueError("agent_ids must be non-empty positive integers")
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("agent_ids must be unique")
        self._agents = {agent_id: AgentObservationLedger() for agent_id in identifiers}

    def _agent(self, agent_id: int) -> AgentObservationLedger:
        if agent_id not in self._agents:
            raise ValueError(f"unknown agent_id {agent_id}")
        return self._agents[agent_id]

    def record_odometry(self, agent_id: int) -> None:
        self._agent(agent_id).record_odometry()

    def record_sensor_pose(self, agent_id: int) -> None:
        self._agent(agent_id).record_sensor_pose()

    def record_geometry_cloud(
        self, agent_id: int, source_observation_id: str, point_count: int
    ) -> None:
        self._agent(agent_id).record_geometry_cloud(source_observation_id, point_count)

    def summary(self) -> dict[str, object]:
        agents = {str(agent_id): ledger.summary() for agent_id, ledger in self._agents.items()}
        return {
            "agents": agents,
            "all_agents_ready": all(ledger.ready for ledger in self._agents.values()),
        }
