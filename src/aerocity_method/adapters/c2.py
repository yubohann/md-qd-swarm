"""Fail-closed C2-Explorer/MARSIM qualification and split contract."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aerocity_method.contracts.io import read_json_object, require_identifier

C2_PROTOCOL_SCHEMA_VERSION = "c2-adapter-contract-v3"
C2_RUNTIME_SCHEMA_VERSION = "c2-runtime-qualification-v4"
C2_CASE_SCHEMA_VERSION = "c2-qualification-case-v4"
C2_TASK_PROGRESS_SCHEMA_VERSION = "c2-task-progress-v1"
SPLIT_NAMES = frozenset({"development", "frozen_test", "diagnostic_only"})


@dataclass(frozen=True, slots=True)
class C2CaseRequirement:
    case_id: str
    scene: str
    agents: int
    initial_positions: tuple[tuple[float, float, float], ...]

    def __post_init__(self) -> None:
        require_identifier(self.case_id, "C2 case_id")
        require_identifier(self.scene, "C2 scene")
        if self.agents < 1:
            raise ValueError("C2 case agents must be positive")
        if len(self.initial_positions) != self.agents:
            raise ValueError("C2 initial positions must match the requested agent count")
        if any(len(position) != 3 for position in self.initial_positions):
            raise ValueError("C2 initial positions must be xyz triples")

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> C2CaseRequirement:
        if set(payload) != {"case_id", "scene", "agents", "initial_positions"}:
            raise ValueError("C2 case requirement fields mismatch")
        return cls(
            case_id=str(payload["case_id"]),
            scene=str(payload["scene"]),
            agents=int(payload["agents"]),
            initial_positions=tuple(
                tuple(float(value) for value in position)
                for position in payload["initial_positions"]
            ),
        )


@dataclass(frozen=True, slots=True)
class C2TaskProgressRequirement:
    case_id: str
    scene: str
    agents: int
    initial_positions: tuple[tuple[float, float, float], ...]
    minimum_growth_voxels: int

    def __post_init__(self) -> None:
        require_identifier(self.case_id, "C2 task-progress case_id")
        require_identifier(self.scene, "C2 task-progress scene")
        if self.agents < 2:
            raise ValueError("C2 task-progress cases must exercise multiple UAVs")
        if len(self.initial_positions) != self.agents:
            raise ValueError("C2 task-progress initial positions must match the agent count")
        if any(len(position) != 3 for position in self.initial_positions):
            raise ValueError("C2 task-progress initial positions must be xyz triples")
        if self.minimum_growth_voxels != 1000:
            raise ValueError("C2 task-progress threshold is frozen at 1000 voxels")

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> C2TaskProgressRequirement:
        expected = {"case_id", "scene", "agents", "initial_positions", "minimum_growth_voxels"}
        if set(payload) != expected:
            raise ValueError("C2 task-progress requirement fields mismatch")
        return cls(
            case_id=str(payload["case_id"]),
            scene=str(payload["scene"]),
            agents=int(payload["agents"]),
            initial_positions=tuple(
                tuple(float(value) for value in position)
                for position in payload["initial_positions"]
            ),
            minimum_growth_voxels=int(payload["minimum_growth_voxels"]),
        )


@dataclass(frozen=True, slots=True)
class C2Protocol:
    upstream_commit: str
    renderer: str
    scene_splits: tuple[tuple[str, tuple[str, ...]], ...]
    required_cases: tuple[C2CaseRequirement, ...]
    diagnostic_cases: tuple[C2CaseRequirement, ...]
    task_progress_cases: tuple[C2TaskProgressRequirement, ...]
    schema_version: str = C2_PROTOCOL_SCHEMA_VERSION

    @classmethod
    def load(cls, path: Path) -> C2Protocol:
        payload = read_json_object(path)
        expected = {
            "schema_version",
            "benchmark_id",
            "upstream_commit",
            "renderer",
            "scene_splits",
            "required_cases",
            "diagnostic_cases",
            "task_progress_cases",
            "claim_limit",
        }
        if set(payload) != expected:
            raise ValueError("C2 protocol fields mismatch")
        if payload["schema_version"] != C2_PROTOCOL_SCHEMA_VERSION:
            raise ValueError("C2 protocol schema version mismatch")
        if payload["benchmark_id"] != "C2-Explorer-MARSIM":
            raise ValueError("C2 benchmark_id mismatch")
        raw_splits = payload["scene_splits"]
        if set(raw_splits) != SPLIT_NAMES:
            raise ValueError("C2 scene split names mismatch")
        protocol = cls(
            upstream_commit=str(payload["upstream_commit"]),
            renderer=str(payload["renderer"]),
            scene_splits=tuple(
                sorted(
                    (str(name), tuple(str(scene) for scene in scenes))
                    for name, scenes in raw_splits.items()
                )
            ),
            required_cases=tuple(
                C2CaseRequirement.from_dict(row) for row in payload["required_cases"]
            ),
            diagnostic_cases=tuple(
                C2CaseRequirement.from_dict(row) for row in payload["diagnostic_cases"]
            ),
            task_progress_cases=tuple(
                C2TaskProgressRequirement.from_dict(row)
                for row in payload["task_progress_cases"]
            ),
        )
        protocol._validate()
        return protocol

    def _validate(self) -> None:
        if len(self.upstream_commit) != 40:
            raise ValueError("C2 protocol requires a full upstream commit")
        if self.renderer != "upstream-pcl-cpu-compatibility":
            raise ValueError("C2 renderer boundary changed without a schema revision")
        scene_owners: dict[str, str] = {}
        for split, scenes in self.scene_splits:
            if not scenes:
                raise ValueError("C2 scene splits must be non-empty")
            for scene in scenes:
                require_identifier(scene, "C2 split scene")
                if scene in scene_owners:
                    raise ValueError("C2 scenes cannot appear in multiple splits")
                scene_owners[scene] = split
        all_cases = self.required_cases + self.diagnostic_cases + self.task_progress_cases
        identifiers = [row.case_id for row in all_cases]
        if not self.required_cases or len(identifiers) != len(set(identifiers)):
            raise ValueError("C2 case identifiers must be non-empty and unique")
        required_scenes = {row.scene for row in self.required_cases}
        frozen_scenes = dict(self.scene_splits)["frozen_test"]
        if not set(frozen_scenes).issubset(required_scenes):
            raise ValueError("every frozen C2 scene requires a qualification case")
        if any(row.agents < 2 for row in self.required_cases):
            raise ValueError("required C2 qualification cases must exercise multiple UAVs")
        progress_scenes = {row.scene for row in self.task_progress_cases}
        if progress_scenes != set(scene_owners):
            raise ValueError("every C2 split scene requires task-progress evidence")

    @staticmethod
    def _audit_case(root: Path, requirement: C2CaseRequirement) -> dict[str, object]:
        directory = root / "reports" / "benchmark-qualification" / "c2" / requirement.case_id
        summary_path = directory / "case-summary.json"
        runtime_path = directory / "runtime.json"
        errors: list[str] = []
        if not summary_path.is_file():
            errors.append("CASE_SUMMARY_MISSING")
            summary: dict[str, Any] = {}
        else:
            summary = read_json_object(summary_path)
        if not runtime_path.is_file():
            errors.append("RUNTIME_EVIDENCE_MISSING")
            runtime: dict[str, Any] = {}
        else:
            runtime = read_json_object(runtime_path)
        expected_values = {
            "case_id": requirement.case_id,
            "map": requirement.scene,
            "agents": requirement.agents,
        }
        for name, expected in expected_values.items():
            if summary.get(name) != expected or runtime.get(name) != expected:
                errors.append(f"{name.upper()}_MISMATCH")
        expected_positions = {
            f"agent_{index}": list(position)
            for index, position in enumerate(requirement.initial_positions, 1)
        }
        if (
            summary.get("initial_positions") != expected_positions
            or runtime.get("initial_positions") != expected_positions
        ):
            errors.append("INITIAL_POSITIONS_MISMATCH")
        if summary.get("initial_positions_source") != "upstream_scene_launch":
            errors.append("INITIAL_POSITIONS_SOURCE_MISMATCH")
        if runtime.get("schema_version") != C2_RUNTIME_SCHEMA_VERSION:
            errors.append("RUNTIME_SCHEMA_NOT_V4")
        if summary.get("schema_version") != C2_CASE_SCHEMA_VERSION:
            errors.append("CASE_SCHEMA_NOT_V4")
        if summary.get("planner_source_modified") is not False:
            errors.append("PLANNER_SOURCE_BOUNDARY_VIOLATION")
        if runtime.get("renderer") != "upstream-pcl-cpu-compatibility":
            errors.append("RENDERER_BOUNDARY_MISMATCH")
        if summary.get("status") != "PASS" or runtime.get("status") != "PASS":
            errors.append("CASE_NOT_PASSED")
        return {
            "case_id": requirement.case_id,
            "scene": requirement.scene,
            "agents": requirement.agents,
            "status": "PASS" if not errors else "FAIL",
            "errors": sorted(set(errors)),
            "summary_path": summary_path.relative_to(root).as_posix(),
            "runtime_path": runtime_path.relative_to(root).as_posix(),
        }

    @staticmethod
    def _audit_task_progress_case(
        root: Path, requirement: C2TaskProgressRequirement
    ) -> dict[str, object]:
        directory = root / "reports" / "benchmark-qualification" / "c2" / requirement.case_id
        summary_path = directory / "case-summary.json"
        progress_path = directory / "task-progress.json"
        errors: list[str] = []
        if not summary_path.is_file():
            errors.append("CASE_SUMMARY_MISSING")
            summary: dict[str, Any] = {}
        else:
            summary = read_json_object(summary_path)
        if not progress_path.is_file():
            errors.append("TASK_PROGRESS_EVIDENCE_MISSING")
            progress: dict[str, Any] = {}
        else:
            progress = read_json_object(progress_path)
        expected_values = {
            "case_id": requirement.case_id,
            "map": requirement.scene,
            "agents": requirement.agents,
        }
        for name, expected in expected_values.items():
            if summary.get(name) != expected or progress.get(name) != expected:
                errors.append(f"{name.upper()}_MISMATCH")
        expected_positions = {
            f"agent_{index}": list(position)
            for index, position in enumerate(requirement.initial_positions, 1)
        }
        if summary.get("initial_positions") != expected_positions:
            errors.append("INITIAL_POSITIONS_MISMATCH")
        if progress.get("initial_positions") != expected_positions:
            errors.append("TASK_PROGRESS_INITIAL_POSITIONS_MISMATCH")
        summary_expected = {
            "schema_version": C2_CASE_SCHEMA_VERSION,
            "initial_positions_source": "upstream_scene_launch",
            "probe_mode": "TaskProgress",
            "planner_source_modified": False,
            "controller_equations_modified": False,
            "dynamics_equations_modified": False,
            "launch_alive_after_probe": True,
            "oom_killed": False,
            "runtime_artifact": "task-progress.json",
            "runtime_artifact_exists": True,
            "status": "PASS",
        }
        for name, expected in summary_expected.items():
            if summary.get(name) != expected:
                errors.append(f"SUMMARY_{name.upper()}_MISMATCH")
        if summary.get("probe_exit_code") != 0:
            errors.append("SUMMARY_PROBE_EXIT_CODE_MISMATCH")
        progress_expected = {
            "schema_version": C2_TASK_PROGRESS_SCHEMA_VERSION,
            "renderer": "upstream-pcl-cpu-compatibility",
            "minimum_growth_voxels": requirement.minimum_growth_voxels,
            "status": "PASS",
            "public_topics": {"occupied_surface": "/sdf_map/occupancy_all_<agent_id>"},
        }
        for name, expected in progress_expected.items():
            if progress.get(name) != expected:
                errors.append(f"TASK_PROGRESS_{name.upper()}_MISMATCH")
        team_progress = progress.get("team_map_progress")
        if not isinstance(team_progress, dict):
            errors.append("TEAM_PROGRESS_MISSING")
        else:
            if team_progress.get("all_streams_ready") is not True:
                errors.append("PUBLIC_STREAMS_NOT_READY")
            growth = team_progress.get("team_occupied_surface_voxel_union_growth")
            if isinstance(growth, bool) or not isinstance(growth, int):
                errors.append("TEAM_PROGRESS_GROWTH_INVALID")
            elif growth < requirement.minimum_growth_voxels:
                errors.append("TEAM_PROGRESS_BELOW_THRESHOLD")
        return {
            "case_id": requirement.case_id,
            "scene": requirement.scene,
            "agents": requirement.agents,
            "minimum_growth_voxels": requirement.minimum_growth_voxels,
            "status": "PASS" if not errors else "FAIL",
            "errors": sorted(set(errors)),
            "summary_path": summary_path.relative_to(root).as_posix(),
            "task_progress_path": progress_path.relative_to(root).as_posix(),
        }

    def audit(self, root: Path) -> dict[str, object]:
        required = tuple(self._audit_case(root, row) for row in self.required_cases)
        diagnostics = tuple(self._audit_case(root, row) for row in self.diagnostic_cases)
        task_progress = tuple(
            self._audit_task_progress_case(root, row) for row in self.task_progress_cases
        )
        failed_required = [row["case_id"] for row in required if row["status"] != "PASS"]
        failed_task_progress = [
            row["case_id"] for row in task_progress if row["status"] != "PASS"
        ]
        return {
            "schema_version": C2_PROTOCOL_SCHEMA_VERSION,
            "status": "PASS" if not failed_required and not failed_task_progress else "NOT_READY",
            "renderer": self.renderer,
            "scene_splits": dict(self.scene_splits),
            "required_cases": list(required),
            "diagnostic_cases": list(diagnostics),
            "task_progress_cases": list(task_progress),
            "failed_required_cases": failed_required,
            "failed_task_progress_cases": failed_task_progress,
            "claim_limit": (
                "CPU PCL runtime plus public occupied-surface progress evidence only; exact "
                "upstream OpenGL rendering, task performance and method-scale comparison are "
                "not claimed"
            ),
        }
