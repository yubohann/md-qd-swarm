from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from aerocity_method.runtime.sensors import FORMAL_SENSOR_PILOT_MODES, SensorProfile

ROOT = Path(__file__).resolve().parents[2]
ASSEMBLER_PATH = ROOT / "scripts" / "assemble_hm3d_h15_sensor_pilot.py"


def _load_assembler():
    spec = importlib.util.spec_from_file_location("hm3d_h15_assembler", ASSEMBLER_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _profile(mode: str) -> SensorProfile:
    if mode == "physics_only":
        return SensorProfile("physics-only-baseline", mode, 0.0, (), ())
    if mode == "sparse_range_3d":
        return SensorProfile("sparse-range-3d-vfov90", mode, 10.0, ("transit", "observe", "dwell", "map_update"), ("range_points", "source_observation_id"), range_enabled=True)
    if mode == "low_resolution_depth":
        return SensorProfile("depth-low-96", mode, 5.0, ("transit", "observe", "dwell"), ("depth", "source_observation_id"), width=96, height=96, depth_enabled=True)
    if mode == "depth_256":
        return SensorProfile("depth-control-256", mode, 5.0, ("transit", "observe", "dwell"), ("depth", "source_observation_id"), width=256, height=256, depth_enabled=True)
    return SensorProfile("rgbd-event-128", mode, 5.0, ("observe", "dwell"), ("depth", "rgb", "source_observation_id"), width=128, height=128, rgb_enabled=True, depth_enabled=True)


def _worker_row(fleet_size: int, mode: str) -> dict[str, object]:
    profile = _profile(mode)
    observations = [0] * fleet_size if mode == "physics_only" else [3] * fleet_size
    return {
        "schema_version": "hm3d-h15-sensor-row-v1",
        "status": "H15_REAL_SENSOR_ROW_COMPLETE",
        "synthetic": False,
        "evidence_class": "real_runtime_measurement",
        "runtime_run_id": f"isaac-hm3d-h15-{fleet_size}-{mode}",
        "runtime_command_sha256": "a" * 64,
        "runner_version": "hm3d-h15-real-sensor-row-v2",
        "source_observation_binding": True,
        "selection_partition": "train",
        "scene_id": "00244-E64sjs3Dyfd",
        "visual_usd_sha256": "b" * 64,
        "collision_usd_sha256": "c" * 64,
        "camera_position_source_sha256": "d" * 64,
        "pilot_claim_limit": "Throughput only",
        "fleet_size": fleet_size,
        "mode": mode,
        "record": {
            "comparison_id": "h15-hm3d-train-00244-vfov90-v1",
            "scene_id": "00244-E64sjs3Dyfd",
            "episode_id": "h15-throughput-episode",
            "fleet_size": fleet_size,
            "profile": profile.to_dict(),
            "physics_dt_s": 1.0 / 120.0,
            "planned_episodes": 1,
            "executed_episodes": 1,
            "failed_episodes": 0,
            "physics_real_time_factor": 1.0,
            "environment_steps_per_s": 120.0,
            "sensor_frames_per_s": 0.0 if mode == "physics_only" else 10.0,
            "render_time_s": 0.0,
            "transfer_time_s": 0.0,
            "gpu_memory_mb": 1.0,
            "cpu_memory_mb": 1.0,
            "dropped_frames": 0,
            "observations_per_agent": observations,
            "explored_free_flight_volume_auc_time": 0.0,
            "wall_clock_to_quality_s": 1.0,
        },
    }


def _write_complete_matrix(rows_dir: Path) -> None:
    rows_dir.mkdir()
    for fleet_size in (2, 4, 6):
        for mode in FORMAL_SENSOR_PILOT_MODES:
            (rows_dir / f"row_N{fleet_size}_{mode}_v1.json").write_text(
                json.dumps(_worker_row(fleet_size, mode)), encoding="utf-8"
            )


def test_assembler_returns_exact_p06_payload_and_full_provenance(tmp_path: Path):
    module = _load_assembler()
    rows_dir = tmp_path / "rows"
    _write_complete_matrix(rows_dir)

    payload, audit = module.assemble(rows_dir, "sparse_range_3d")

    assert set(payload) == {
        "evidence_class", "runtime_run_id", "runtime_command_sha256", "source_observation_binding",
        "selection_partition", "records", "selected_profile", "entitlements",
    }
    assert len(payload["records"]) == 6
    assert payload["selected_profile"]["mode"] == "sparse_range_3d"
    method_ids = {row["method_id"] for row in payload["entitlements"]}
    assert {
        "random_public_candidate",
        "auction_cost_utility",
        "mapex_2025_fixed_altitude_upen",
        "realised_qd_rfg_rb_sf_sac",
        "masked_discrete_sac",
        "receipt_gated_fragment_reuse",
    }.issubset(method_ids)
    assert audit["matrix"]["status"] == "PASS"
    assert len(audit["row_files"]) == 6


def test_assembler_rejects_mixed_source_hashes(tmp_path: Path):
    module = _load_assembler()
    rows_dir = tmp_path / "rows"
    _write_complete_matrix(rows_dir)
    changed = rows_dir / "row_N6_sparse_range_3d_v1.json"
    payload = json.loads(changed.read_text(encoding="utf-8"))
    payload["collision_usd_sha256"] = "e" * 64
    changed.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="source-consistent"):
        module.assemble(rows_dir, "sparse_range_3d")


def test_assembler_ignores_smoke_rows_and_requires_full_formal_matrix(tmp_path: Path):
    module = _load_assembler()
    rows_dir = tmp_path / "rows"
    rows_dir.mkdir()
    (rows_dir / "smoke_n2_depth.json").write_text(json.dumps(_worker_row(2, "low_resolution_depth")), encoding="utf-8")

    with pytest.raises(ValueError, match="no formal H15 rows"):
        module.assemble(rows_dir, "sparse_range_3d")
