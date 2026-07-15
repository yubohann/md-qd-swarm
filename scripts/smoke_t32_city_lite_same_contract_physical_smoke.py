"""CPU-only validation for the City-Lite same-contract physical-smoke builder."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import build_t32_city_lite_c3_dispatch as dispatch
import build_t32_city_lite_c3_paired_inputs as paired_inputs
import build_t32_city_lite_same_contract_physical_smoke as physical
import build_t32_city_lite_runtime_admission as admission
import derive_t32_rivermark_city_lite as city_lite


SCENE_CONTRACT = (
    ROOT
    / "isaaclab_high_fidelity_scenes"
    / "hi_fi_search_rescue_rivermark_city_lite_v1_r2"
    / "rivermark_city_lite_scene_contract_v1.json"
)
RUNTIME_ADMISSION_STAGE = (
    ROOT
    / "debug"
    / "t32_city_lite_runtime_admission_parent_exit_witness_20260715_080125"
    / "runtime_admission_stage_result.json"
)
ISAAC_PYTHON = Path(r"C:\Users\Administrator\anaconda3\envs\env_isaaclab\python.exe")
SYNTHETIC_CPU_FIXTURE_SEED = 777777771
SYNTHETIC_CPU_ADMISSION_SEED = 777777772


def _write(path: Path, payload: dict) -> None:
    if path.exists():
        raise ValueError(f"refusing to overwrite CPU-smoke output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _current_admission_stage(*, root: Path) -> Path:
    """Make an ephemeral command-only current-source fixture; never execute it."""

    manifest = admission.build(output_root=root / "admission", scene_contract_path=SCENE_CONTRACT, isaac_python=ISAAC_PYTHON)
    manifest_path = root / "admission" / "runtime_admission_manifest.json"
    admission.validate(manifest_path)
    stage_path = root / "admission" / "runtime_admission_stage_result.json"
    stage_path.write_text(
        json.dumps(
            {
                "schema": admission.ADMISSION_SCHEMA,
                "scene_id": admission.SCENE_ID,
                "gate_status": "pass_city_lite_runtime_admission",
                "checks": {name: True for name in sorted(admission.REQUIRED_ADMISSION_CHECKS)},
                "hidden_leakage": False,
                "bindings": {"manifest": admission._binding(manifest_path)},
                "fixture_only": False,
                "long_rollout_started": False,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return stage_path


def _stale_admission_rejected() -> bool:
    if not RUNTIME_ADMISSION_STAGE.is_file():
        return True
    try:
        paired_inputs._validate_admission(RUNTIME_ADMISSION_STAGE, SCENE_CONTRACT)
    except paired_inputs.InputError:
        return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(ROOT.resolve()) or output.drive.upper() == "F:":
        parser.error("output must be a new project-local path outside F:")
    started = datetime.now(timezone.utc).isoformat()
    original_fresh_seed = physical._fresh_seed
    original_admission_fresh_seed = admission._fresh_seed
    try:
        # This source-bound fixture never launches Isaac and is deleted before
        # exit, so it cannot consume or reserve an experimental seed.
        physical._fresh_seed = lambda: SYNTHETIC_CPU_FIXTURE_SEED
        admission._fresh_seed = lambda: SYNTHETIC_CPU_ADMISSION_SEED
        with tempfile.TemporaryDirectory(prefix="t32_city_lite_physical_smoke_cpu_", dir=ROOT) as temporary:
            root = Path(temporary)
            admission_stage = _current_admission_stage(root=root)
            manifest = physical.build(output_root=root / "smoke", scene_contract_path=SCENE_CONTRACT, device="cuda:0")
            manifest_path = root / "smoke" / "same_contract_physical_smoke_manifest.json"
            validated = physical.validate(manifest_path)
            commands = [list(row) for row in list(dict(validated["runtime"])["commands"] or [])]
            preflight = json.loads((root / "smoke" / "same_contract_physical_smoke_preflight.json").read_text(encoding="utf-8"))
            stage_path = root / "smoke" / "same_contract_physical_smoke_stage_result.json"
            stage_path.write_text(
                json.dumps(
                    {
                        "schema": dispatch.PHYSICAL_SMOKE_SCHEMA,
                        "scene_id": dispatch.SCENE_ID,
                        "gate_status": "pass_city_lite_same_contract_physical_smoke",
                        "checks": {name: True for name in sorted(dispatch.PHYSICAL_SMOKE_CHECKS)},
                        "hidden_leakage": False,
                        "resource_usage": dict(dispatch.PARALLEL_RESOURCE_CONTRACT),
                        "same_contract": validated["same_contract"],
                        "parallel_block_authorized": True,
                        "bindings": {"manifest": physical.admission._binding(manifest_path)},
                    },
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            paired_bundle = paired_inputs.build(
                output_root=root / "paired",
                scene_contract=SCENE_CONTRACT,
                admission_stage=admission_stage,
                physical_smoke_stage=stage_path,
                isaac_python=ISAAC_PYTHON,
            )
            paired_control = dict(paired_bundle["runtime_control_contract"])
            paired_commands = list(paired_bundle["command_only_dispatch_plan"])
            checks = {
                "real_city_lite_static_contract_valid": city_lite.validate_contract(SCENE_CONTRACT).get("gate_status") == "pass_city_lite_static_construction",
                "runner_budget_is_current_source_constant": (
                    dict(validated["runtime"])["policy_updates"]
                    == int(physical._runner_contract()["policy_updates"])
                    and dict(preflight["runner_contract"])["policy_update_source_symbol"]
                    == physical.SMOKE_BUDGET_SYMBOL
                ),
                "four_explicit_physical_commands": len(commands) == 4 and len({tuple(command) for command in commands}) == 4,
                "physical_command_is_explicit_city_lite": all(physical.SMOKE_MODE_FLAG in command and "--city-lite-scene-contract" in command for command in commands),
                "physical_command_binds_explicit_cuda_device": all(command[command.index("--device") + 1] == "cuda:0" for command in commands) and dict(validated["same_contract"])["device"] == "cuda:0",
                "physical_command_rejects_legacy_gates": all("--e8g-gate" not in command and "--e8j-gate" not in command for command in commands),
                "physical_command_preserves_clearance_and_guard_band": all("--enable-public-cell-route-planner" in command and command[command.index("--actor-command-residual-gain-m") + 1] == "0.0" for command in commands),
                "fixture_seed_is_synthetic_not_historical": int(dict(validated["runtime"])["seed"]) == SYNTHETIC_CPU_FIXTURE_SEED and SYNTHETIC_CPU_FIXTURE_SEED not in physical.admission.FORBIDDEN_RUNTIME_SEEDS,
                "same_contract_has_only_stable_cross_seed_bindings": dict(validated["same_contract"])["target_adapter_schema"] == dispatch.TARGET_SCHEMA and dict(validated["same_contract"])["target_count"] == 32 and "target_manifest" not in dict(validated["same_contract"]),
                "paired_bundle_reuses_physical_smoke_runtime_control_source": (
                    paired_control == dict(validated["runtime_control_source"])
                    and dict(paired_bundle["physical_smoke_stage"]) == physical.admission._binding(stage_path)
                    and all(
                        command[command.index("--runtime-control-contract") + 1] == paired_control["path"]
                        for row in paired_commands
                        for command in [list(row["command"])]
                    )
                ),
                "paired_allocation_excludes_consumed_physical_smoke_seeds": (
                    SYNTHETIC_CPU_FIXTURE_SEED not in set(dict(paired_bundle["seed_allocation"]).get("paired_gate_seeds") or [])
                    and SYNTHETIC_CPU_FIXTURE_SEED not in set(dict(paired_bundle["seed_allocation"]).get("train_seeds") or [])
                    and SYNTHETIC_CPU_FIXTURE_SEED not in set(dict(paired_bundle["seed_allocation"]).get("development_seeds") or [])
                    and SYNTHETIC_CPU_FIXTURE_SEED not in set(dict(paired_bundle["seed_allocation"]).get("sealed_final_test_seeds") or [])
                ),
                "stale_route_interpolation_admission_rejected": _stale_admission_rejected(),
                "resource_contract_is_four_process_no_retry": dict(preflight["resource_contract"]) == {**dispatch.PARALLEL_RESOURCE_CONTRACT, "device": "cuda:0", "cancellation_boundary": physical.CANCELLATION_BOUNDARY},
                "cancellation_guard_uses_status_owner_and_rejects_followup": (
                    physical._cancellation_behavior(
                        preflight=preflight,
                        gate={"city_lite_execution_mode": "same_contract_physical_smoke", "t32_candidate_action_mode_enabled": False},
                        status={"candidate_action_decision_count": 0, "planned_policy_update_count": int(dict(validated["runtime"])["policy_updates"])},
                        policy_updates=int(dict(validated["runtime"])["policy_updates"]),
                    )
                    and not physical._cancellation_behavior(
                        preflight=preflight,
                        gate={"city_lite_execution_mode": "same_contract_physical_smoke", "t32_candidate_action_mode_enabled": False},
                        status={"candidate_action_decision_count": 1, "planned_policy_update_count": int(dict(validated["runtime"])["policy_updates"])},
                        policy_updates=int(dict(validated["runtime"])["policy_updates"]),
                    )
                ),
                "no_isaac_started": True,
            }
    finally:
        physical._fresh_seed = original_fresh_seed
        admission._fresh_seed = original_admission_fresh_seed
    payload = {
        "schema": "md_qd_swarm_t32_city_lite_same_contract_physical_smoke_cpu_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_start_utc": started,
        "runtime_end_utc": datetime.now(timezone.utc).isoformat(),
        "checks": checks,
        "gate_status": "pass_city_lite_same_contract_physical_smoke_cpu" if all(checks.values()) else "fail_city_lite_same_contract_physical_smoke_cpu",
        "result": {"status": "pass" if all(checks.values()) else "fail", "isaac_started": False, "simulation_app_started": False},
        "gate": {"status": "pass" if all(checks.values()) else "fail", "next_stage_released": False, "reason": "CPU-only builder validation cannot release a physical or long runtime process."},
        "status_patch": {"same_contract_physical_smoke": "not_assessed_cpu_only", "c3_live_action": False},
        "failure_class": None if all(checks.values()) else "physical_smoke_source_or_contract_failure",
        "permissions": {"physical_smoke_live": False, "c3_action": False, "collection": False, "c3_training": False, "c4": False, "c5": False},
        "resource_usage": {"isaac_processes": 0, "workers": 0, "parallelism": 0, "retry": 0},
        "stdout": "emitted by CPU-only physical-smoke builder validation",
        "stderr": "",
        "cancellation_status": "not_applicable_cpu_only",
        "claim_boundary": "CPU-only builder validation. It is not a physical smoke, runtime admission, opportunity label, C3 result, or full-City evidence.",
    }
    _write(output, payload)
    print(json.dumps({"output": str(output), "gate_status": payload["gate_status"], "checks": checks}, indent=2))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
