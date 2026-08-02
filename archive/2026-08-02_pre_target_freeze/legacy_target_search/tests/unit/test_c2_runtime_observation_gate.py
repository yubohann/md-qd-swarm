from __future__ import annotations

import json
from pathlib import Path

from aerocity_method.adapters.c2_runtime_observation import C2RuntimeObservationRecorder
from aerocity_method.adapters.c2_runtime_observation_gate import (
    audit_c2_runtime_observation_gate,
)


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _private_witness(case_id: str, scene: str) -> dict[str, object]:
    recorder = C2RuntimeObservationRecorder(
        episode_id="development-episode-000",
        agent_ids=(1, 2),
        max_sync_delta_seconds=0.05,
    )
    for agent_id in (1, 2):
        recorder.record_sensor_pose(
            agent_id=agent_id,
            timestamp_seconds=1.0,
            sensor_position=(float(agent_id), 0.0, 1.0),
            sensor_orientation_xyzw=(0.0, 0.0, 0.0, 1.0),
        )
        for ordinal in (1, 2):
            recorder.record_geometry_cloud(
                agent_id=agent_id,
                timestamp_seconds=1.0 + 0.01 * ordinal,
                stamp_seconds=1,
                stamp_nanoseconds=10_000_000 * ordinal,
                header_sequence=ordinal,
                point_count=12,
            )
    payload = recorder.finalize().to_evaluator_private_dict()
    payload.update(
        {
            "case_id": case_id,
            "map": scene,
            "native_planner_triggered": True,
            "evaluation_timestamp_semantics": "seconds_since_post_warmup_window_start",
        }
    )
    return payload


def _summary(case_id: str, scene: str) -> dict[str, object]:
    return {
        "schema_version": "c2-qualification-case-v4",
        "case_id": case_id,
        "map": scene,
        "agents": 2,
        "probe_mode": "TargetSearchObservation",
        "planner_source_modified": False,
        "controller_equations_modified": False,
        "dynamics_equations_modified": False,
        "launch_alive_after_probe": True,
        "oom_killed": False,
        "runtime_artifact": "target-search-observations.private.json",
        "runtime_artifact_exists": True,
        "probe_exit_code": 0,
        "runtime_gate": {"warmup_seconds": 12.0, "observe_seconds": 30.0},
        "status": "PASS",
    }


def _config(root: Path) -> Path:
    repository_root = Path(__file__).resolve().parents[2]
    scenes = ("cubicle_office", "open_plan_office", "octa_maze")
    cases = []
    for ordinal, scene in enumerate(scenes, 1):
        case_id = f"case-{ordinal}"
        private_path = root / "private" / case_id / "witness.json"
        summary_path = root / "private" / case_id / "summary.json"
        _write(private_path, _private_witness(case_id, scene))
        _write(summary_path, _summary(case_id, scene))
        cases.append(
            {
                "case_id": case_id,
                "scene": scene,
                "agents": 2,
                "private_witness_path": private_path.relative_to(root).as_posix(),
                "case_summary_path": summary_path.relative_to(root).as_posix(),
            }
        )
    config_path = root / "config.json"
    _write(
        config_path,
        {
            "schema_version": "c2-runtime-observation-gate-v1",
            "benchmark_id": "C2-Explorer-MARSIM",
            "protocol_path": str(repository_root / "configs" / "external" / "c2_protocol.json"),
            "max_sync_delta_seconds": 0.05,
            "warmup_seconds": 12.0,
            "observe_seconds": 30.0,
            "cases": cases,
        },
    )
    return config_path


def test_runtime_observation_gate_emits_only_target_free_aggregates(tmp_path: Path):
    report = audit_c2_runtime_observation_gate(tmp_path, _config(tmp_path))

    assert report["status"] == "PASS"
    assert report["case_count"] == 3
    assert report["errors"] == []
    assert all(row["runtime_observation"]["accepted_witness_count"] == 4 for row in report["cases"])
    assert "witnesses" not in repr(report)
    assert "sensor_position" not in repr(report)
    assert "source_observation_id" not in repr(report)


def test_runtime_observation_gate_fails_closed_when_timestamp_semantics_drift(tmp_path: Path):
    config_path = _config(tmp_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    witness_path = tmp_path / config["cases"][0]["private_witness_path"]
    witness = json.loads(witness_path.read_text(encoding="utf-8"))
    witness["evaluation_timestamp_semantics"] = "wall_clock"
    _write(witness_path, witness)

    report = audit_c2_runtime_observation_gate(tmp_path, config_path)

    assert report["status"] == "NOT_READY"
    assert any(
        "WITNESS_EVALUATION_TIMESTAMP_SEMANTICS_MISMATCH" in error
        for error in report["errors"]
    )
