"""Fail-closed audit for public C2 observation-interface witnesses."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aerocity_method.adapters.c2 import C2Protocol
from aerocity_method.contracts.io import read_json_object, require_identifier

C2_OBSERVATION_SCHEMA_VERSION = "c2-observation-schema-gate-v1"
C2_OBSERVATION_WITNESS_SCHEMA = "c2-observation-schema-v1"
PUBLIC_TOPICS = {
    "odometry": "/lidar_slam/odom_<agent_id>",
    "sensor_pose": "/quad_<agent_id>/pcl_render_node/sensor_pose",
    "geometry_cloud": "/quad_<agent_id>/pcl_render_node/cloud",
}


@dataclass(frozen=True, slots=True)
class ObservationSchemaCase:
    case_id: str
    scene: str
    agents: int
    initial_positions: tuple[tuple[float, float, float], ...]

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ObservationSchemaCase:
        expected = {"case_id", "scene", "agents", "initial_positions"}
        if set(payload) != expected:
            raise ValueError("C2 observation-schema case fields mismatch")
        return cls(
            case_id=str(payload["case_id"]),
            scene=str(payload["scene"]),
            agents=int(payload["agents"]),
            initial_positions=tuple(
                tuple(float(value) for value in position)
                for position in payload["initial_positions"]
            ),
        )

    def validate(self) -> list[str]:
        errors: list[str] = []
        require_identifier(self.case_id, "C2 observation-schema case_id")
        require_identifier(self.scene, "C2 observation-schema scene")
        if self.agents < 2:
            errors.append("AGENT_COUNT_TOO_SMALL")
        if len(self.initial_positions) != self.agents or any(
            len(position) != 3 for position in self.initial_positions
        ):
            errors.append("INITIAL_POSITIONS_INVALID")
        return errors


def _case_paths(root: Path, case_id: str) -> tuple[Path, Path]:
    directory = root / "reports" / "benchmark-qualification" / "c2" / case_id
    return directory / "case-summary.json", directory / "observation-schema.json"


def audit_c2_observation_schema(root: Path, config_path: Path) -> dict[str, object]:
    root = root.resolve()
    config = read_json_object(config_path)
    errors: list[str] = []
    if config.get("schema_version") != C2_OBSERVATION_SCHEMA_VERSION:
        errors.append("SCHEMA_VERSION_MISMATCH")
    protocol_path = str(config.get("protocol_path", ""))
    try:
        protocol = C2Protocol.load(root / protocol_path)
    except Exception as exc:  # pragma: no cover - covered through fail-closed behavior.
        protocol = None
        errors.append(f"PROTOCOL_LOAD_FAILED:{type(exc).__name__}")
    cases = tuple(ObservationSchemaCase.from_dict(row) for row in config.get("cases", ()))
    if not cases:
        errors.append("CASES_EMPTY")
    identifiers = [case.case_id for case in cases]
    if len(identifiers) != len(set(identifiers)):
        errors.append("DUPLICATE_CASE_ID")
    for case in cases:
        errors.extend(f"{case.case_id}:{error}" for error in case.validate())
    expected_scenes = set()
    if protocol is not None:
        expected_scenes = {scene for _, scenes in protocol.scene_splits for scene in scenes}
    observed_scenes = {case.scene for case in cases}
    if expected_scenes != observed_scenes:
        errors.append("SCENE_COVERAGE_MISMATCH")

    rows: list[dict[str, object]] = []
    for case in cases:
        case_errors: list[str] = []
        summary_path, witness_path = _case_paths(root, case.case_id)
        summary = read_json_object(summary_path) if summary_path.is_file() else {}
        witness = read_json_object(witness_path) if witness_path.is_file() else {}
        if not summary_path.is_file():
            case_errors.append("CASE_SUMMARY_MISSING")
        if not witness_path.is_file():
            case_errors.append("OBSERVATION_WITNESS_MISSING")
        expected_positions = {
            f"agent_{index}": list(position)
            for index, position in enumerate(case.initial_positions, 1)
        }
        summary_expected = {
            "schema_version": "c2-qualification-case-v4",
            "case_id": case.case_id,
            "map": case.scene,
            "agents": case.agents,
            "initial_positions": expected_positions,
            "initial_positions_source": "upstream_scene_launch",
            "probe_mode": "ObservationSchema",
            "planner_source_modified": False,
            "controller_equations_modified": False,
            "dynamics_equations_modified": False,
            "launch_alive_after_probe": True,
            "oom_killed": False,
            "runtime_artifact": "observation-schema.json",
            "runtime_artifact_exists": True,
            "status": "PASS",
        }
        for name, expected in summary_expected.items():
            if summary.get(name) != expected:
                case_errors.append(f"SUMMARY_{name.upper()}_MISMATCH")
        if summary.get("probe_exit_code") != 0:
            case_errors.append("SUMMARY_PROBE_EXIT_CODE_MISMATCH")
        witness_expected = {
            "schema_version": C2_OBSERVATION_WITNESS_SCHEMA,
            "case_id": case.case_id,
            "map": case.scene,
            "agents": case.agents,
            "renderer": "upstream-pcl-cpu-compatibility",
            "public_topics": PUBLIC_TOPICS,
            "status": "PASS",
        }
        for name, expected in witness_expected.items():
            if witness.get(name) != expected:
                case_errors.append(f"WITNESS_{name.upper()}_MISMATCH")
        stream_summary = witness.get("stream_summary")
        if (
            not isinstance(stream_summary, dict)
            or stream_summary.get("all_agents_ready") is not True
        ):
            case_errors.append("PUBLIC_OBSERVATION_STREAM_NOT_READY")
        else:
            agents = stream_summary.get("agents")
            if not isinstance(agents, dict) or set(agents) != {
                str(agent_id) for agent_id in range(1, case.agents + 1)
            }:
                case_errors.append("AGENT_STREAM_SUMMARY_MISMATCH")
            elif any(
                not isinstance(agent, dict)
                or agent.get("ready") is not True
                or not isinstance(agent.get("unique_source_observation_ids"), int)
                or agent["unique_source_observation_ids"] < 1
                for agent in agents.values()
            ):
                case_errors.append("SOURCE_OBSERVATION_ID_NOT_WITNESSED")
        rows.append(
            {
                "case_id": case.case_id,
                "scene": case.scene,
                "agents": case.agents,
                "status": "PASS" if not case_errors else "FAIL",
                "errors": sorted(set(case_errors)),
                "summary_path": summary_path.relative_to(root).as_posix(),
                "witness_path": witness_path.relative_to(root).as_posix(),
            }
        )
        errors.extend(f"{case.case_id}:{error}" for error in case_errors)
    return {
        "schema_version": C2_OBSERVATION_SCHEMA_VERSION,
        "status": "PASS" if not errors else "NOT_READY",
        "case_count": len(rows),
        "cases": rows,
        "errors": sorted(set(errors)),
        "claim_limit": (
            "Public observation-interface gate only; it does not establish target visibility, "
            "legal observation opportunities, task validity, overlay safety or method performance."
        ),
    }


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Audit C2 public observation-interface witnesses")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit_c2_observation_schema(args.root, args.config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": report["status"], "case_count": report["case_count"]}))
    return 0 if report["status"] == "PASS" else 8


if __name__ == "__main__":
    raise SystemExit(main())
