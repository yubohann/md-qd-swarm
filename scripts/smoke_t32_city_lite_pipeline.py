"""CPU smoke for City-Lite construction and fresh paired-dispatch guards."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import build_t32_city_lite_c3_dispatch as builder
import derive_t32_rivermark_city_lite as city_lite
import t32_c3_dispatch_loader as loader


SCENE_CONTRACT = (
    ROOT
    / "isaaclab_high_fidelity_scenes"
    / "hi_fi_search_rescue_rivermark_city_lite_v1_r2"
    / "rivermark_city_lite_scene_contract_v1.json"
)
RETIRED_STAGING_ARC_SCENE_CONTRACT = (
    ROOT
    / "isaaclab_high_fidelity_scenes"
    / "hi_fi_search_rescue_rivermark_city_lite_v1"
    / "rivermark_city_lite_scene_contract_v1.json"
)
ISAAC_PYTHON = Path(r"C:\Users\Administrator\anaconda3\envs\env_isaaclab\python.exe")


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise ValueError(f"refusing to overwrite smoke fixture: {path}")
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _bind(path: Path) -> dict[str, Any]:
    return builder._binding(path)


def _expect_rejected(function: Callable[[], Any]) -> bool:
    try:
        function()
    except (builder.DispatchError, city_lite.CityLiteError, OSError, KeyError, TypeError, ValueError):
        return True
    return False


def _fixtures(root: Path, *, seed: int) -> dict[str, Path]:
    scene = city_lite.validate_contract(SCENE_CONTRACT)
    final_usd = Path(str(dict(dict(scene["outputs"])["final_combined_usd"])["path"]))
    admission = root / "city_lite_runtime_admission.json"
    _write(
        admission,
        {
            "schema": builder.ADMISSION_SCHEMA,
            "scene_id": builder.SCENE_ID,
            "gate_status": "pass_city_lite_runtime_admission",
            "scene_contract": _bind(SCENE_CONTRACT),
            "checks": {
                "scene_load": True,
                "zero_unresolved_references": True,
                "collision": True,
                "lidar_visibility": True,
                "target_legality": True,
                "route_execution": True,
                "safety": True,
                "runtime_stability": True,
                "single_isaac_process": True,
            },
            "fixture_only": False,
            "long_rollout_started": False,
        },
    )
    public = root / "public_manifest.json"
    hidden = root / "hidden_manifest.json"
    _write(
        public,
        {
            "schema": "smoke_city_lite_public_target_manifest_v1",
            "layout_id": builder.SCENE_ID,
            "usd_path": str(final_usd),
            "base_seed": seed,
            "target_count": 32,
            "policy_may_load_this_file": True,
            "target_coordinates_available_to_policy": False,
        },
    )
    _write(
        hidden,
        {
            "schema": "smoke_city_lite_hidden_target_manifest_v1",
            "layout_id": builder.SCENE_ID,
            "base_seed": seed,
            "policy_may_load_this_file": False,
            "targets": [[float(index), 0.0, 10.0] for index in range(32)],
        },
    )
    target = root / "target_contract.json"
    _write(
        target,
        {
            "schema": builder.TARGET_SCHEMA,
            "scene_id": builder.SCENE_ID,
            "target_version": "city_lite_smoke_v1",
            "scene_contract": _bind(SCENE_CONTRACT),
            "runtime_admission": _bind(admission),
            "pairs": [
                {
                    "base_seed": seed,
                    "scenario_cell_id": "G0T1",
                    "geometry_owner": "G0",
                    "layout_id": builder.SCENE_ID,
                    "public_manifest": _bind(public),
                    "hidden_manifest_evaluator_only": _bind(hidden),
                }
            ],
        },
    )
    seeds = root / "seed_allocation.json"
    _write(
        seeds,
        {
            "schema": builder.SEED_SCHEMA,
            "allocation_version": "city_lite_smoke_v1",
            "paired_cohort_id": "city_lite_smoke_paired_cohort_v1",
            "paired_gate_seeds": [seed],
            "train_seeds": [],
            "development_seeds": [],
            "consumed_or_historical_seeds": sorted(builder.KNOWN_HISTORICAL_SEEDS),
        },
    )
    runtime = root / "runtime_control.json"
    _write(runtime, builder.expected_runtime_control())
    checkpoint_paths: dict[str, Path] = {}
    for name in ("c1b", "ranker", "base_policy", "e8g_gate"):
        path = root / f"{name}.fixture"
        path.write_bytes(f"smoke-only-{name}\n".encode("ascii"))
        checkpoint_paths[name] = path
    return {
        "admission": admission,
        "public": public,
        "hidden": hidden,
        "target": target,
        "seeds": seeds,
        "runtime": runtime,
        **checkpoint_paths,
    }


def _build(root: Path, fixtures: dict[str, Path], *, seed: int) -> dict[str, Any]:
    return builder.build(
        output_root=root / "dispatch",
        scene_contract_path=SCENE_CONTRACT,
        admission_path=fixtures["admission"],
        target_contract_path=fixtures["target"],
        seed_allocation_path=fixtures["seeds"],
        runtime_control_path=fixtures["runtime"],
        seed=seed,
        scenario_cell="G0T1",
        isaac_python=ISAAC_PYTHON,
        e8g_runner=builder.E8G_DEFAULT,
        c1b_checkpoint=fixtures["c1b"],
        descriptor_ranker=fixtures["ranker"],
        base_policy=fixtures["base_policy"],
        e8g_gate=fixtures["e8g_gate"],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(ROOT.resolve()) or output.drive.upper() == "F:":
        parser.error("output must be a new project-local artifact outside F:")
    scene = city_lite.validate_contract(SCENE_CONTRACT)
    seed = 2026080001
    debug = ROOT / "debug"
    debug.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="city-lite-pipeline-smoke-", dir=debug) as temporary:
        work = Path(temporary)
        fixtures = _fixtures(work, seed=seed)
        manifest = _build(work, fixtures, seed=seed)
        dispatch = work / "dispatch" / "city_lite_c3_paired_dispatch_manifest.json"
        loader_valid = loader.validate(dispatch)

        mutated_retry = work / "mutated_retry_dispatch.json"
        retry_payload = json.loads(json.dumps(manifest))
        retry_payload["budget"]["maximum_retries_per_row"] = 1
        retry_payload["payload_sha256"] = builder._payload_sha256(retry_payload)
        _write(mutated_retry, retry_payload)

        bad_admission = work / "bad_unresolved_admission.json"
        admission_payload = json.loads(fixtures["admission"].read_text(encoding="utf-8"))
        admission_payload["checks"]["zero_unresolved_references"] = False
        admission_payload["gate_status"] = "fail_city_lite_runtime_admission"
        _write(bad_admission, admission_payload)

        fixture_admission = work / "fixture_runtime_admission.json"
        fixture_admission_payload = json.loads(fixtures["admission"].read_text(encoding="utf-8"))
        fixture_admission_payload["fixture_only"] = True
        _write(fixture_admission, fixture_admission_payload)

        bad_target_version = work / "bad_target_version.json"
        target_payload = json.loads(fixtures["target"].read_text(encoding="utf-8"))
        target_payload.pop("target_version")
        _write(bad_target_version, target_payload)

        historical_target_version = work / "historical_target_version.json"
        historical_target_payload = json.loads(fixtures["target"].read_text(encoding="utf-8"))
        historical_target_payload["target_version"] = "city_lite_resume_r14"
        _write(historical_target_version, historical_target_payload)

        overlapping_seed_allocation = work / "overlapping_seed_allocation.json"
        overlapping_seed_payload = json.loads(fixtures["seeds"].read_text(encoding="utf-8"))
        overlapping_seed_payload["train_seeds"] = [seed]
        _write(overlapping_seed_allocation, overlapping_seed_payload)

        full_city_public = work / "full_city_public.json"
        public_payload = json.loads(fixtures["public"].read_text(encoding="utf-8"))
        public_payload["layout_id"] = "RIVERMARK_CITY"
        _write(full_city_public, public_payload)
        full_city_target = work / "full_city_target.json"
        full_target_payload = json.loads(fixtures["target"].read_text(encoding="utf-8"))
        full_target_payload["pairs"][0]["public_manifest"] = _bind(full_city_public)
        _write(full_city_target, full_target_payload)

        retired_dispatch = work / "retired_dispatch.json"
        _write(retired_dispatch, {"schema": "md_qd_swarm_t32_city_u500_r14_v14_transfer_dispatch_v1"})

        checks = {
            "real_city_lite_static_contract_valid": scene.get("gate_status") == "pass_city_lite_static_construction",
            "real_city_lite_zero_active_unresolved": int(dict(scene.get("stage_probe") or {}).get("unresolved_diagnostic_count", -1)) == 0,
            "retired_pre_move_scene_contract_rejected": _expect_rejected(
                lambda: city_lite.validate_contract(RETIRED_STAGING_ARC_SCENE_CONTRACT)
            ),
            "current_runner_parser_abi_bound": bool(builder._runner_cli_contract()),
            "positive_fresh_single_job_build": manifest.get("schema") == builder.SCHEMA and len(manifest.get("jobs") or []) == 1,
            "positive_loader_accepts_new_schema": loader_valid.get("payload_sha256") == manifest.get("payload_sha256"),
            "parallelism_is_one": int(dict(manifest["budget"])["maximum_parallel_isaac_processes"]) == 1,
            "retry_is_zero": int(dict(manifest["budget"])["maximum_retries_per_row"]) == 0,
            "all_execution_permissions_closed": all(
                value is False for key, value in dict(manifest["permissions"]).items() if key != "command_only_preflight"
            ),
            "forced_order_is_default_diffusion_descriptor_f9": [
                row["expected_role"] for row in dict(manifest["command_plan"])["forced_action_order"]
            ] == ["heuristic_default", "diffusion_opportunity", "descriptor_opportunity", "f9_hard_negative"],
            "historical_seed_rejected": _expect_rejected(lambda: builder._validate_seed_allocation(fixtures["seeds"], 2026079725)),
            "historical_r14_path_rejected": _expect_rejected(
                lambda: builder._reject_path(ROOT / "paper_notes" / "t32_city_only_c3_collection_dispatch_cityslate_20260714_r14_v14_u500_r3", "negative")
            ),
            "retired_dispatch_schema_rejected_by_current_loader": _expect_rejected(
                lambda: loader.validate(retired_dispatch)
            ),
            "full_city_layout_rejected": _expect_rejected(
                lambda: builder._validate_target_contract(
                    full_city_target,
                    scene_contract_path=SCENE_CONTRACT,
                    admission_path=fixtures["admission"],
                    seed=seed,
                    scenario_cell="G0T1",
                )
            ),
            "missing_target_version_rejected": _expect_rejected(
                lambda: builder._validate_target_contract(
                    bad_target_version,
                    scene_contract_path=SCENE_CONTRACT,
                    admission_path=fixtures["admission"],
                    seed=seed,
                    scenario_cell="G0T1",
                )
            ),
            "unresolved_runtime_admission_rejected": _expect_rejected(
                lambda: builder._validate_admission(bad_admission, SCENE_CONTRACT)
            ),
            "fixture_runtime_admission_rejected": _expect_rejected(
                lambda: builder._validate_admission(fixture_admission, SCENE_CONTRACT)
            ),
            "historical_target_version_rejected": _expect_rejected(
                lambda: builder._validate_target_contract(
                    historical_target_version,
                    scene_contract_path=SCENE_CONTRACT,
                    admission_path=fixtures["admission"],
                    seed=seed,
                    scenario_cell="G0T1",
                )
            ),
            "cross_split_seed_overlap_rejected": _expect_rejected(
                lambda: builder._validate_seed_allocation(overlapping_seed_allocation, seed)
            ),
            "retry_one_rejected_even_with_fresh_payload_hash": _expect_rejected(lambda: builder.validate(mutated_retry)),
            "no_isaac_started": True,
        }
    payload = {
        "schema": "md_qd_swarm_t32_city_lite_pipeline_cpu_smoke_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "checks": checks,
        "gate_status": "pass_city_lite_pipeline_cpu_smoke" if all(checks.values()) else "fail_city_lite_pipeline_cpu_smoke",
        "isaac_started": False,
        "simulation_app_started": False,
        "long_rollout_started": False,
        "claim_boundary": "CPU-only synthetic dispatch guard smoke plus read-only validation of the real static City-Lite contract. It is not runtime scene admission, C3 evidence, validation, or blind evidence.",
    }
    _write(output, payload)
    print(json.dumps({"output": str(output), "gate_status": payload["gate_status"], "checks": checks}, indent=2))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
