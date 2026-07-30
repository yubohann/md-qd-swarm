from __future__ import annotations

import json
from pathlib import Path

from aerocity_method.adapters.c2 import C2Protocol


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _protocol_payload() -> dict[str, object]:
    return {
        "schema_version": "c2-adapter-contract-v3",
        "benchmark_id": "C2-Explorer-MARSIM",
        "upstream_commit": "a" * 40,
        "renderer": "upstream-pcl-cpu-compatibility",
        "scene_splits": {
            "development": ["dev_scene"],
            "frozen_test": ["test_scene"],
            "diagnostic_only": ["diagnostic_scene"],
        },
        "required_cases": [
            {
                "case_id": "dev-case",
                "scene": "dev_scene",
                "agents": 2,
                "initial_positions": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            },
            {
                "case_id": "test-case",
                "scene": "test_scene",
                "agents": 2,
                "initial_positions": [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
            },
        ],
        "diagnostic_cases": [
            {
                "case_id": "diagnostic-case",
                "scene": "diagnostic_scene",
                "agents": 1,
                "initial_positions": [[13.0, 14.0, 15.0]],
            }
        ],
        "task_progress_cases": [
            {
                "case_id": "dev-progress",
                "scene": "dev_scene",
                "agents": 2,
                "initial_positions": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                "minimum_growth_voxels": 1000,
            },
            {
                "case_id": "test-progress",
                "scene": "test_scene",
                "agents": 2,
                "initial_positions": [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
                "minimum_growth_voxels": 1000,
            },
            {
                "case_id": "diagnostic-progress",
                "scene": "diagnostic_scene",
                "agents": 2,
                "initial_positions": [[13.0, 14.0, 15.0], [16.0, 17.0, 18.0]],
                "minimum_growth_voxels": 1000,
            },
        ],
        "claim_limit": "test fixture",
    }


def _write_case(
    root: Path,
    case_id: str,
    scene: str,
    initial_positions: list[list[float]],
    status: str,
) -> None:
    agents = len(initial_positions)
    positions = {
        f"agent_{index}": position for index, position in enumerate(initial_positions, 1)
    }
    directory = root / "reports" / "benchmark-qualification" / "c2" / case_id
    _write_json(
        directory / "case-summary.json",
        {
            "case_id": case_id,
            "map": scene,
            "agents": agents,
            "initial_positions": positions,
            "initial_positions_source": "upstream_scene_launch",
            "planner_source_modified": False,
            "status": status,
        },
    )
    _write_json(
        directory / "runtime.json",
        {
            "schema_version": "c2-runtime-qualification-v4",
            "case_id": case_id,
            "map": scene,
            "agents": agents,
            "initial_positions": positions,
            "renderer": "upstream-pcl-cpu-compatibility",
            "status": status,
        },
    )
    summary_path = directory / "case-summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["schema_version"] = "c2-qualification-case-v4"
    _write_json(summary_path, summary)


def _write_task_progress_case(
    root: Path,
    case_id: str,
    scene: str,
    initial_positions: list[list[float]],
    *,
    growth: int = 1000,
    streams_ready: bool = True,
) -> None:
    agents = len(initial_positions)
    positions = {
        f"agent_{index}": position for index, position in enumerate(initial_positions, 1)
    }
    directory = root / "reports" / "benchmark-qualification" / "c2" / case_id
    _write_json(
        directory / "case-summary.json",
        {
            "schema_version": "c2-qualification-case-v4",
            "case_id": case_id,
            "map": scene,
            "agents": agents,
            "initial_positions": positions,
            "initial_positions_source": "upstream_scene_launch",
            "probe_mode": "TaskProgress",
            "planner_source_modified": False,
            "controller_equations_modified": False,
            "dynamics_equations_modified": False,
            "launch_alive_after_probe": True,
            "oom_killed": False,
            "runtime_artifact": "task-progress.json",
            "runtime_artifact_exists": True,
            "probe_exit_code": 0,
            "status": "PASS",
        },
    )
    _write_json(
        directory / "task-progress.json",
        {
            "schema_version": "c2-task-progress-v1",
            "case_id": case_id,
            "map": scene,
            "agents": agents,
            "initial_positions": positions,
            "renderer": "upstream-pcl-cpu-compatibility",
            "minimum_growth_voxels": 1000,
            "status": "PASS",
            "public_topics": {"occupied_surface": "/sdf_map/occupancy_all_<agent_id>"},
            "team_map_progress": {
                "all_streams_ready": streams_ready,
                "team_occupied_surface_voxel_union_growth": growth,
            },
        },
    )


def test_c2_protocol_fails_closed_until_runtime_and_progress_cases_pass(tmp_path: Path):
    path = tmp_path / "protocol.json"
    _write_json(path, _protocol_payload())
    protocol = C2Protocol.load(path)
    assert protocol.audit(tmp_path)["status"] == "NOT_READY"
    _write_case(tmp_path, "dev-case", "dev_scene", [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], "PASS")
    _write_case(
        tmp_path,
        "test-case",
        "test_scene",
        [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
        "FAIL",
    )
    assert protocol.audit(tmp_path)["status"] == "NOT_READY"
    _write_case(
        tmp_path,
        "test-case",
        "test_scene",
        [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
        "PASS",
    )
    _write_task_progress_case(
        tmp_path, "dev-progress", "dev_scene", [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    )
    _write_task_progress_case(
        tmp_path, "test-progress", "test_scene", [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]]
    )
    _write_task_progress_case(
        tmp_path,
        "diagnostic-progress",
        "diagnostic_scene",
        [[13.0, 14.0, 15.0], [16.0, 17.0, 18.0]],
    )
    report = protocol.audit(tmp_path)
    assert report["status"] == "PASS"
    assert report["failed_required_cases"] == []


def test_c2_protocol_fails_closed_when_public_progress_is_below_threshold(tmp_path: Path):
    path = tmp_path / "protocol.json"
    _write_json(path, _protocol_payload())
    protocol = C2Protocol.load(path)
    _write_task_progress_case(
        tmp_path,
        "dev-progress",
        "dev_scene",
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        growth=999,
    )
    report = protocol.audit(tmp_path)
    progress = next(
        row for row in report["task_progress_cases"] if row["case_id"] == "dev-progress"
    )
    assert report["status"] == "NOT_READY"
    assert "TEAM_PROGRESS_BELOW_THRESHOLD" in progress["errors"]


def test_c2_protocol_rejects_non_upstream_initial_positions(tmp_path: Path):
    path = tmp_path / "protocol.json"
    _write_json(path, _protocol_payload())
    protocol = C2Protocol.load(path)
    _write_case(
        tmp_path,
        "dev-case",
        "dev_scene",
        [[0.0, 0.0, 0.0], [4.0, 5.0, 6.0]],
        "PASS",
    )
    report = protocol.audit(tmp_path)
    dev_case = next(row for row in report["required_cases"] if row["case_id"] == "dev-case")
    assert "INITIAL_POSITIONS_MISMATCH" in dev_case["errors"]


def test_repository_c2_protocol_binds_current_compatibility_evidence():
    root = Path(__file__).resolve().parents[2]
    protocol = C2Protocol.load(root / "configs" / "external" / "c2_protocol.json")
    report = protocol.audit(root)
    assert report["status"] == "PASS"
    assert report["failed_required_cases"] == []
    assert {
        row["case_id"] for row in report["required_cases"]
    } == {
        "cubicle-office-cpu-2uav-diagnostic-v5-r9-hotlogoff",
        "octa-maze-cpu-2uav-diagnostic-v5-r10-hotlogoff",
    }
    assert report["failed_task_progress_cases"] == []
    assert {row["case_id"] for row in report["task_progress_cases"]} == {
        "open-plan-office-cpu-2uav-task-progress-v1-r4",
        "cubicle-office-cpu-2uav-task-progress-v1-r4",
        "octa-maze-cpu-2uav-task-progress-v1-r4",
    }
