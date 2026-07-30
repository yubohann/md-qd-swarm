from __future__ import annotations

import json
from pathlib import Path

import pytest

from aerocity_method.adapters.falcon import (
    FalconEpisodeMetrics,
    FalconProtocol,
    summarize_falcon_runtime,
)


def _write_runtime_artifacts(root: Path, *, process_died: bool = False) -> None:
    root.mkdir(parents=True)
    (root / "nodes-final.txt").write_text(
        "/exploration_node\n/map_render_node\n/poscmd_2_odom\n/traj_server\n",
        encoding="utf-8",
    )
    (root / "nodes.txt").write_text("/exploration_node\n", encoding="utf-8")
    topics = "/planning/pos_cmd\n/uav_simulator/depth_image\n/uav_simulator/odometry\n"
    (root / "topics-final.txt").write_text(topics, encoding="utf-8")
    (root / "topics.txt").write_text(topics, encoding="utf-8")
    for name in ("depth-sample.txt", "odometry-sample.txt", "position-command-sample.txt"):
        (root / name).write_text("x: 1.0\n", encoding="utf-8")
    log = (
        "power_plant.pcd\nGPU Name: NVIDIA GeForce RTX 4090\n"
        "Coverage: 12.5\nCoverage: 19.0\npath length: 4.25\n"
    )
    if process_died:
        log += "process has died\n"
    (root / "roslaunch.log").write_text(log, encoding="utf-8")
    (root / "container-inspect.json").write_text("[]\n", encoding="utf-8")


def _inspect(exit_code: int = 0) -> list[dict[str, object]]:
    return [
        {
            "Id": "container-id",
            "Name": "/falcon-runtime",
            "Image": "sha256:image-id",
            "Config": {"Image": "falcon:image"},
            "State": {"ExitCode": exit_code, "OOMKilled": False},
        }
    ]


def test_runtime_summary_requires_real_motion_and_sensor_samples(tmp_path: Path):
    evidence = tmp_path / "reports" / "falcon" / "power"
    _write_runtime_artifacts(evidence)
    summary = summarize_falcon_runtime(
        evidence,
        root=tmp_path,
        case_id="power",
        map_name="power_plant",
        renderer="cuda-pointcloud",
        container_inspect=_inspect(),
        source_commit="abc123",
    )
    assert summary["status"] == "PASS"
    assert summary["coverage_delta"] == 6.5
    assert summary["path_length_max_m"] == 4.25
    assert summary["samples"] == {
        "depth": True,
        "odometry": True,
        "position_command": True,
    }


def test_runtime_summary_fails_closed_when_a_ros_process_dies(tmp_path: Path):
    evidence = tmp_path / "reports" / "falcon" / "power"
    _write_runtime_artifacts(evidence, process_died=True)
    summary = summarize_falcon_runtime(
        evidence,
        root=tmp_path,
        case_id="power",
        map_name="power_plant",
        renderer="cuda-pointcloud",
        container_inspect=_inspect(),
        source_commit="abc123",
    )
    assert summary["status"] == "FAIL"
    assert "no_process_died" in summary["failures"]


def _development_protocol(tmp_path: Path, *, frozen_test: list[str] | None = None) -> Path:
    checkout = tmp_path / "checkout"
    config_path = checkout / "config" / "scene.yaml"
    asset_path = checkout / "asset" / "scene.pcd"
    config_path.parent.mkdir(parents=True)
    asset_path.parent.mkdir(parents=True)
    config_path.write_text("map_dimension: 3\n", encoding="utf-8")
    asset_path.write_bytes(b"pcd")
    import hashlib

    payload = {
        "schema_version": "falcon-development-contract-v1",
        "benchmark_id": "FALCON",
        "upstream_commit": "a" * 40,
        "mode": "single_uav_3d_development_only",
        "splits": {
            "development": [] if frozen_test else ["scene"],
            "validation": [],
            "frozen_test": frozen_test or [],
        },
        "scene_registry": [
            {
                "scene_id": "scene",
                "map_config_path": "config/scene.yaml",
                "map_asset_path": "asset/scene.pcd",
                "map_config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
                "map_asset_sha256": hashlib.sha256(asset_path.read_bytes()).hexdigest(),
                "renderer": "cuda-pointcloud",
                "qualification_case_id": "scene-r1",
            }
        ],
        "agent_count": 1,
        "primary_metric": "coverage_gain_auc_time_m3",
        "license_status": "unresolved",
        "formal_comparison_allowed": False,
        "claim_limit": "development only",
    }
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(json.dumps(payload), encoding="utf-8")
    return protocol_path


def test_development_protocol_locks_assets_without_claiming_a_holdout(tmp_path: Path):
    protocol = FalconProtocol.load(_development_protocol(tmp_path))
    audit = protocol.audit_checkout(tmp_path / "checkout")
    assert audit["status"] == "PASS_WITH_LIMITS"
    assert audit["development_ready"]
    assert not audit["confirmatory_ready"]
    assert audit["splits"]["frozen_test"] == []


def test_development_protocol_rejects_relabeling_inspected_scene_as_holdout(tmp_path: Path):
    with pytest.raises(ValueError, match="cannot be relabeled"):
        FalconProtocol.load(_development_protocol(tmp_path, frozen_test=["scene"]))


def test_episode_metrics_compute_time_auc_and_path_efficiency():
    log = (
        "Duration: 0.0, Coverage: 10.0\n"
        "Duration: 2.0, Coverage: 14.0\n"
        "Duration: 4.0, Coverage: 18.0\n"
        "Flight time: -10.0, path length: 0.0\n"
        "Flight time: 1.0, path length: 2.0\n"
        "Flight time: 4.0, path length: 5.0\n"
        "[FSM] Total time too long!\n"
    )
    metrics = FalconEpisodeMetrics.from_log(log)
    assert metrics.coverage_gain_m3 == 8.0
    assert metrics.coverage_gain_auc_time_m3 == 4.0
    assert metrics.coverage_gain_rate_m3_per_s == 2.0
    assert metrics.coverage_gain_per_path_m2 == 1.6
    assert metrics.fsm_deadline_overrun_count == 1


def test_episode_metrics_fail_closed_on_decreasing_cumulative_coverage():
    log = (
        "Duration: 0.0, Coverage: 10.0\n"
        "Duration: 1.0, Coverage: 9.0\n"
        "Flight time: 1.0, path length: 1.0\n"
    )
    with pytest.raises(ValueError, match="coverage must be non-decreasing"):
        FalconEpisodeMetrics.from_log(log)


def test_repository_falcon_protocol_matches_locked_checkout():
    root = Path(__file__).resolve().parents[2]
    protocol = FalconProtocol.load(root / "configs" / "external" / "falcon_protocol.json")
    audit = protocol.audit_checkout(root / "external" / "baselines" / "falcon-official")
    assert audit["status"] == "NOT_DEPLOYED", audit
    assert not audit["development_ready"]
    assert audit["errors"] == ["CHECKOUT_MISSING"]
    assert audit["splits"] == {
        "development": ["duplex_office", "power_plant"],
        "validation": [],
        "frozen_test": [],
    }
