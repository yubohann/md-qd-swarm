"""Build and execute one source-bound City-Lite same-contract physical smoke.

The smoke is deliberately shorter than U500, uses its own non-cohort seed, and
never creates a CandidateSet or a C3 label.  A passing result is usable only as
the single-use physical prerequisite for one separately authorized C3 action.
"""

from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import build_t32_city_lite_c3_dispatch as dispatch
import build_t32_city_lite_runtime_admission as admission
import derive_t32_rivermark_city_lite as city_lite


MANIFEST_SCHEMA = "md_qd_swarm_t32_city_lite_same_contract_physical_smoke_manifest_v1"
PREFLIGHT_SCHEMA = "md_qd_swarm_t32_city_lite_same_contract_physical_smoke_preflight_v1"
STAGE_SCHEMA = dispatch.PHYSICAL_SMOKE_SCHEMA
SCENE_ID = city_lite.SCENE_ID
RUNNER = admission.RUNNER
SMOKE_MODE_FLAG = "--city-lite-same-contract-physical-smoke-mode"
SMOKE_BUDGET_SYMBOL = "CITY_LITE_SAME_CONTRACT_PHYSICAL_SMOKE_POLICY_UPDATES"
REQUIRED_RUNNER_FLAGS = frozenset(
    {
        SMOKE_MODE_FLAG,
        "--city-lite-scene-contract",
        "--public-manifest",
        "--hidden-manifest",
        "--output-dir",
        "--smoke-seed",
        "--policy-updates",
        "--steps-per-update",
        "--low-level-controller",
        "--actor-command-residual-gain-m",
        "--enable-public-cell-route-planner",
    }
)
FORBIDDEN_TOKENS = (
    "r13",
    "r14",
    "v14",
    "cityslate",
    "resume",
    "restore",
    "continue_v14",
    "validation64",
    "blind128",
)
CANCELLATION_BOUNDARY = "terminate_current_physical_smoke_only; quarantine_partial; do_not_start_c3_action_or_followup"
PARALLELISM = int(dispatch.PARALLEL_RESOURCE_CONTRACT["parallelism"])


class PhysicalSmokeError(ValueError):
    """Raised when a physical-smoke contract is incomplete or stale."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PhysicalSmokeError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise PhysicalSmokeError(f"expected a JSON object: {path}")
    return payload


def _reject(path: Path | str, label: str, *, project_local: bool = True) -> Path:
    value = Path(path).resolve()
    text = str(value).replace("/", "\\").lower()
    if value.drive.upper() == "F:" or any(token in text for token in FORBIDDEN_TOKENS):
        raise PhysicalSmokeError(f"{label} contains a historical or sealed token: {value}")
    if project_local and not value.is_relative_to(ROOT.resolve()):
        raise PhysicalSmokeError(f"{label} must be project-local: {value}")
    return value


def _runner_contract() -> dict[str, Any]:
    source = RUNNER.read_text(encoding="utf-8-sig")
    tree = ast.parse(source, filename=str(RUNNER))
    options: set[str] = set()
    policy_updates: int | None = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            for argument in node.args:
                if isinstance(argument, ast.Constant) and isinstance(argument.value, str) and argument.value.startswith("-"):
                    options.add(argument.value)
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(target, ast.Name) and target.id == SMOKE_BUDGET_SYMBOL for target in targets):
                value = node.value
                if isinstance(value, ast.Constant) and isinstance(value.value, int):
                    policy_updates = int(value.value)
    missing = sorted(REQUIRED_RUNNER_FLAGS.difference(options))
    if missing:
        raise PhysicalSmokeError(f"current runner lacks physical-smoke flags: {missing}")
    if policy_updates is None or not 1 <= policy_updates < 500:
        raise PhysicalSmokeError("current runner physical-smoke budget must be a positive source constant below U500")
    return {
        "runner": admission._binding(RUNNER),
        "options": sorted(options),
        "policy_update_source_symbol": SMOKE_BUDGET_SYMBOL,
        "policy_updates": policy_updates,
    }


def _consumed_smoke_seeds() -> set[int]:
    values: set[int] = set()
    for path in (ROOT / "debug").rglob("same_contract_physical_smoke_manifest.json"):
        try:
            values.add(int(dict(_read(path).get("runtime") or {}).get("seed", -1)))
        except (OSError, PhysicalSmokeError, TypeError, ValueError):
            continue
    values.discard(-1)
    return values


def _fresh_seed() -> int:
    forbidden = (
        set(admission.FORBIDDEN_RUNTIME_SEEDS)
        | set(dispatch.KNOWN_HISTORICAL_SEEDS)
        | _consumed_smoke_seeds()
    )
    while True:
        seed = 300000000 + secrets.randbelow(600000000)
        if seed not in forbidden:
            return seed


def _device(value: str) -> str:
    device = str(value).strip()
    if not re.fullmatch(r"cuda:[0-9]+", device):
        raise PhysicalSmokeError("physical-smoke device must be an explicit CUDA ordinal")
    return device


def _command(
    *,
    isaac_python: Path,
    scene_contract: Path,
    public_manifest: Path,
    hidden_manifest: Path,
    output_dir: Path,
    seed: int,
    policy_updates: int,
    device: str,
) -> list[str]:
    return [
        str(isaac_python),
        str(RUNNER),
        SMOKE_MODE_FLAG,
        "--city-lite-scene-contract", str(scene_contract),
        "--matrix-row-mode",
        "--live-method", "proposed_descriptor_conditioned_qd_rl",
        "--public-manifest", str(public_manifest),
        "--hidden-manifest", str(hidden_manifest),
        "--output-dir", str(output_dir),
        "--smoke-seed", str(seed),
        "--device", device,
        "--policy-updates", str(policy_updates),
        "--steps-per-update", "80",
        "--settle-steps", "80",
        "--telemetry-stride-updates", "1",
        "--low-level-controller", "legacy_hover_pd",
        "--actor-command-residual-gain-m", "0.0",
        "--reset-public-start-pose-after-sim-reset",
        "--disable-static-presentation-drone-collisions",
        "--enable-proposed-neutral-public-sweep-base",
        "--enable-public-cell-route-planner",
        "--coverage-curriculum-alpha", "1.0",
        "--enable-distance-aware-public-route-timeout",
    ]


def _assert_command_safe(command: list[str], *, scene_contract: Path, policy_updates: int, device: str) -> None:
    lowered = "\n".join(command).replace("/", "\\").lower()
    if any(token in lowered for token in FORBIDDEN_TOKENS) or "--e8g-gate" in command or "--e8j-gate" in command:
        raise PhysicalSmokeError("physical-smoke command contains legacy, sealed, or full-City gate input")
    required = {SMOKE_MODE_FLAG, "--city-lite-scene-contract", "--actor-command-residual-gain-m"}
    if not required.issubset(command):
        raise PhysicalSmokeError("physical-smoke command lacks explicit City-Lite runtime binding")
    if command[command.index("--city-lite-scene-contract") + 1] != str(scene_contract):
        raise PhysicalSmokeError("physical-smoke scene-contract binding drifted")
    if command[command.index("--policy-updates") + 1] != str(policy_updates):
        raise PhysicalSmokeError("physical-smoke budget was not generated from the current source contract")
    if command[command.index("--device") + 1] != device:
        raise PhysicalSmokeError("physical-smoke GPU device was not explicitly bound")
    if command[command.index("--actor-command-residual-gain-m") + 1] != "0.0":
        raise PhysicalSmokeError("physical-smoke must keep the actor residual at zero")


def _target_legality(payload: dict[str, Any]) -> bool:
    return admission._target_legality_passes(payload)


def _same_contract(*, scene_contract: Path, runtime_control: Path, device: str) -> dict[str, Any]:
    return {
        "scene_contract": admission._binding(scene_contract),
        "runtime_control_source": admission._binding(runtime_control),
        "e8g_runner": admission._binding(RUNNER),
        "device": device,
        "target_adapter_schema": dispatch.TARGET_SCHEMA,
        "target_count": 32,
        "resource_contract": dict(dispatch.PARALLEL_RESOURCE_CONTRACT),
    }


def build(*, output_root: Path, scene_contract_path: Path, device: str, isaac_python: Path | None = None) -> dict[str, Any]:
    output_root = _reject(output_root, "physical-smoke output root")
    scene_contract_path = _reject(scene_contract_path, "scene contract")
    if output_root.exists():
        raise PhysicalSmokeError(f"physical-smoke output root already exists: {output_root}")
    scene = city_lite.validate_contract(scene_contract_path)
    if scene.get("gate_status") != "pass_city_lite_static_construction":
        raise PhysicalSmokeError("physical smoke requires the current static City-Lite contract")
    final_usd = Path(str(dict(dict(scene.get("outputs") or {}).get("final_combined_usd") or {}).get("path") or "")).resolve()
    if not final_usd.is_file():
        raise PhysicalSmokeError("current City-Lite final USD is missing")
    runner_contract = _runner_contract()
    resolved_python = admission._resolve_isaac_python(isaac_python)
    device = _device(device)
    geometry = admission._mission_geometry(scene)
    seed = _fresh_seed()
    targets, target_audit = admission._hidden_targets(seed=seed, final_usd=final_usd, geometry=geometry, profile="G0")
    target_ids = [str(row["target_id"]) for row in targets]
    if len(target_ids) != 32 or len(target_ids) != len(set(target_ids)):
        raise PhysicalSmokeError("physical-smoke target identity contract is invalid")
    staging = output_root.parent / f".{output_root.name}.staging-{os.getpid()}"
    if staging.exists():
        raise PhysicalSmokeError(f"physical-smoke staging root already exists: {staging}")
    staging.mkdir(parents=True, exist_ok=False)
    try:
        public_path = staging / "city_lite_public_mission_manifest.json"
        hidden_path = staging / "city_lite_evaluator_hidden_targets.json"
        target_audit_path = staging / "city_lite_target_geometry_audit.json"
        control_path = staging / "runtime_control_contract.json"
        final_public_path = output_root / public_path.name
        final_hidden_path = output_root / hidden_path.name
        final_target_audit_path = output_root / target_audit_path.name
        final_control_path = output_root / control_path.name
        runtime_root = output_root / "physical_smoke_runtime"
        worker_outputs = [runtime_root / f"worker_{index:02d}" for index in range(PARALLELISM)]
        public = {
            "schema": admission.PUBLIC_SCHEMA,
            "layout_id": SCENE_ID,
            "geometry_owner": "physical_smoke_noncohort",
            "base_seed": seed,
            "scene_contract_hash_sha256": admission._sha256(scene_contract_path),
            "layout_hash": admission._sha256(final_usd),
            "usd_path": str(final_usd),
            "agent_count": 8,
            "drone_starts": geometry["drone_starts"],
            "formal_scoring_volume_m": geometry["formal_scoring_volume_m"],
            "flight_envelope_m": geometry["flight_envelope_m"],
            "flight_command_envelope_m": geometry["flight_command_envelope_m"],
            "target_count": 32,
            "target_ids": target_ids,
            "policy_may_load_this_file": True,
            "target_coordinates_available_to_policy": False,
            "hidden_outcome_available_to_policy": False,
            "target_generation": admission.target_geometry.VERSION,
            "target_geometry_contract": str(dict(target_audit["profile"]).get("target_geometry_contract")),
        }
        hidden = {
            "schema": admission.HIDDEN_SCHEMA,
            "audit_only": True,
            "base_seed": seed,
            "geometry_owner": "physical_smoke_noncohort",
            "layout_hash": admission._sha256(final_usd),
            "layout_id": SCENE_ID,
            "policy_loadable": False,
            "targets": targets,
        }
        admission._atomic_json(public_path, public)
        admission._atomic_json(hidden_path, hidden)
        admission._atomic_json(target_audit_path, target_audit)
        admission._atomic_json(control_path, dispatch.expected_runtime_control())
        policy_updates = int(runner_contract["policy_updates"])
        commands = [
            _command(
                isaac_python=resolved_python,
                scene_contract=scene_contract_path,
                public_manifest=final_public_path,
                hidden_manifest=final_hidden_path,
                output_dir=worker_output,
                seed=seed,
                policy_updates=policy_updates,
                device=device,
            )
            for worker_output in worker_outputs
        ]
        for command in commands:
            _assert_command_safe(command, scene_contract=scene_contract_path, policy_updates=policy_updates, device=device)
        preflight = {
            "schema": PREFLIGHT_SCHEMA,
            "created_utc": _utc_now(),
            "scene_id": SCENE_ID,
            "scene_contract": admission._binding(scene_contract_path),
            "final_city_lite_usd": admission._binding(final_usd),
            "mission_geometry": geometry,
            "runner_contract": runner_contract,
            "population_contract": {"uav_count": 8, "target_count": 32, "smoke_policy_updates": policy_updates},
            "target_legality": admission._target_legality_payload(targets=targets, target_ids=target_ids, public=public, audit=target_audit, final_usd=final_usd, profile="G0"),
            "target_geometry_audit": admission._binding_at(target_audit_path, final_target_audit_path),
            "low_prop_collision_decisions": admission._low_prop_decisions(scene, geometry),
            "runtime_commands": commands,
            "command_parser_revalidated": True,
            "resource_contract": {
                **dispatch.PARALLEL_RESOURCE_CONTRACT,
                "retry": 0,
                "device": device,
                "cancellation_boundary": CANCELLATION_BOUNDARY,
            },
            "permissions": {"command_only_preflight": True, "physical_smoke_live": False, "c3_action": False, "collection": False, "c3_training": False, "c4": False, "c5": False},
            "claim_boundary": "CPU-only source-bound physical-smoke preflight. It creates no runtime admission, opportunity, C3, RL, QD, or full-City evidence.",
        }
        preflight["payload_sha256"] = admission._payload_sha256(preflight)
        admission._atomic_json(staging / "same_contract_physical_smoke_preflight.json", preflight)
        same_contract = {
            "scene_contract": admission._binding(scene_contract_path),
            "runtime_control_source": admission._binding_at(control_path, final_control_path),
            "e8g_runner": admission._binding(RUNNER),
            "device": device,
            "target_adapter_schema": dispatch.TARGET_SCHEMA,
            "target_count": 32,
            "resource_contract": dict(dispatch.PARALLEL_RESOURCE_CONTRACT),
        }
        manifest = {
            "schema": MANIFEST_SCHEMA,
            "status": "city_lite_same_contract_physical_smoke_constructed_command_only",
            "created_utc": _utc_now(),
            "scene_id": SCENE_ID,
            "scene_contract": admission._binding(scene_contract_path),
            "final_city_lite_usd": admission._binding(final_usd),
            "public_manifest": admission._binding_at(public_path, final_public_path),
            "hidden_manifest_evaluator_only": admission._binding_at(hidden_path, final_hidden_path),
            "target_geometry_audit": admission._binding_at(target_audit_path, final_target_audit_path),
            "runtime_control_source": admission._binding_at(control_path, final_control_path),
            "preflight": admission._binding_at(staging / "same_contract_physical_smoke_preflight.json", output_root / "same_contract_physical_smoke_preflight.json"),
            "same_contract": same_contract,
            "runtime": {
                "isaac_python": admission._binding(resolved_python),
                "e8g_runner": admission._binding(RUNNER),
                "runner_contract": runner_contract,
                "seed": seed,
                "worker_outputs": [str(path) for path in worker_outputs],
                "commands": commands,
                "policy_updates": policy_updates,
                "device": device,
                "retry": 0,
                "parallelism": PARALLELISM,
                "worker_count": PARALLELISM,
            },
            "permissions": {"execute_exactly_one_parallel_physical_smoke_block": True, "c3_action": False, "collection": False, "c3_training": False, "c4": False, "c5": False},
            "claim_boundary": "Exactly one fresh non-cohort City-Lite four-process same-contract physical-smoke block may execute. It is not runtime admission, an opportunity label, C3 evidence, or a full-City result.",
        }
        manifest["payload_sha256"] = admission._payload_sha256(manifest)
        admission._atomic_json(staging / "same_contract_physical_smoke_manifest.json", manifest)
        os.replace(staging, output_root)
        return validate(output_root / "same_contract_physical_smoke_manifest.json")
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def validate(path: Path) -> dict[str, Any]:
    path = _reject(path, "physical-smoke manifest")
    manifest = _read(path)
    if (
        manifest.get("schema") != MANIFEST_SCHEMA
        or manifest.get("status") != "city_lite_same_contract_physical_smoke_constructed_command_only"
        or manifest.get("scene_id") != SCENE_ID
        or str(manifest.get("payload_sha256") or "") != admission._payload_sha256(manifest)
    ):
        raise PhysicalSmokeError("physical-smoke manifest schema, status, or hash is invalid")
    runtime = dict(manifest.get("runtime") or {})
    device = _device(str(runtime.get("device") or ""))
    bindings = (
        ("scene contract", manifest.get("scene_contract")),
        ("final City-Lite USD", manifest.get("final_city_lite_usd")),
        ("public manifest", manifest.get("public_manifest")),
        ("hidden manifest", manifest.get("hidden_manifest_evaluator_only")),
        ("target geometry audit", manifest.get("target_geometry_audit")),
        ("runtime-control source", manifest.get("runtime_control_source")),
        ("preflight", manifest.get("preflight")),
        ("Isaac Python", runtime.get("isaac_python")),
        ("E8g runner", runtime.get("e8g_runner")),
    )
    for label, binding in bindings:
        row = dict(binding or {})
        source = Path(str(row.get("path") or "")).resolve()
        if not admission._same(row, source):
            raise PhysicalSmokeError(f"physical-smoke {label} binding drifted: {source}")
    scene_path = Path(str(dict(manifest["scene_contract"])["path"])).resolve()
    scene = city_lite.validate_contract(scene_path)
    final_usd = Path(str(dict(dict(scene.get("outputs") or {}).get("final_combined_usd") or {}).get("path") or "")).resolve()
    if not admission._same(dict(manifest["final_city_lite_usd"]), final_usd):
        raise PhysicalSmokeError("physical-smoke final USD no longer matches the City-Lite contract")
    public = _read(Path(str(dict(manifest["public_manifest"])["path"])))
    hidden = _read(Path(str(dict(manifest["hidden_manifest_evaluator_only"])["path"])))
    target_audit = _read(Path(str(dict(manifest["target_geometry_audit"])["path"])))
    control_path = Path(str(dict(manifest["runtime_control_source"])["path"])).resolve()
    preflight = _read(Path(str(dict(manifest["preflight"])["path"])))
    runner_contract = _runner_contract()
    if (
        public.get("schema") != admission.PUBLIC_SCHEMA
        or hidden.get("schema") != admission.HIDDEN_SCHEMA
        or public.get("layout_id") != SCENE_ID
        or hidden.get("layout_id") != SCENE_ID
        or "targets" in public
        or public.get("policy_may_load_this_file") is not True
        or public.get("target_coordinates_available_to_policy") is not False
        or hidden.get("policy_loadable") is not False
        or len(list(hidden.get("targets") or [])) != 32
        or int(public.get("target_count", -1)) != 32
        or int(runtime.get("seed", -1)) in set(admission.FORBIDDEN_RUNTIME_SEEDS) | set(dispatch.KNOWN_HISTORICAL_SEEDS)
        or int(runtime.get("retry", -1)) != 0
        or int(runtime.get("parallelism", -1)) != PARALLELISM
        or int(runtime.get("worker_count", -1)) != PARALLELISM
        or _read(control_path) != dispatch.expected_runtime_control()
        or dict(runtime.get("runner_contract") or {}) != runner_contract
        or preflight.get("schema") != PREFLIGHT_SCHEMA
        or str(preflight.get("payload_sha256") or "") != admission._payload_sha256(preflight)
        or not _target_legality(dict(preflight.get("target_legality") or {}))
        or dict(preflight.get("resource_contract") or {}).get("cancellation_boundary") != CANCELLATION_BOUNDARY
        or dict(preflight.get("resource_contract") or {}).get("device") != device
        or {
            key: dict(preflight.get("resource_contract") or {}).get(key)
            for key in dispatch.PARALLEL_RESOURCE_CONTRACT
        }
        != dispatch.PARALLEL_RESOURCE_CONTRACT
    ):
        raise PhysicalSmokeError("physical-smoke input, resource, target, or parser contract failed")
    if not admission.target_geometry.audit_is_current(target_audit, final_usd=final_usd, profile="G0"):
        raise PhysicalSmokeError("physical-smoke target geometry audit is stale or source-unbound")
    expected_same_contract = _same_contract(scene_contract=scene_path, runtime_control=control_path, device=device)
    if dict(manifest.get("same_contract") or {}) != expected_same_contract:
        raise PhysicalSmokeError("physical-smoke same-contract binding drifted")
    worker_outputs = [Path(str(value)).resolve() for value in list(runtime.get("worker_outputs") or [])]
    expected_commands = [
        _command(
            isaac_python=Path(str(dict(runtime["isaac_python"])["path"])),
            scene_contract=scene_path,
            public_manifest=Path(str(dict(manifest["public_manifest"])["path"])),
            hidden_manifest=Path(str(dict(manifest["hidden_manifest_evaluator_only"])["path"])),
            output_dir=worker_output,
            seed=int(runtime["seed"]),
            policy_updates=int(runner_contract["policy_updates"]),
            device=device,
        )
        for worker_output in worker_outputs
    ]
    if (
        len(worker_outputs) != PARALLELISM
        or len(set(worker_outputs)) != PARALLELISM
        or list(runtime.get("commands") or []) != expected_commands
    ):
        raise PhysicalSmokeError("physical-smoke command drifted from the current source/parser contract")
    for command in expected_commands:
        _assert_command_safe(command, scene_contract=scene_path, policy_updates=int(runner_contract["policy_updates"]), device=device)
    return manifest


def _completion(*, gate: dict[str, Any], status: dict[str, Any], completed: subprocess.CompletedProcess[str], policy_updates: int) -> dict[str, Any]:
    parent_witnessed = (
        completed.returncode == 0
        and gate.get("live_run_state") == "payload_written_close_pending"
        and status.get("live_run_state") == "payload_written_close_pending"
        and gate.get("gate_status") == "matrix_row_complete"
        and bool(gate.get("run_completed_at_utc"))
        and int(gate.get("policy_update_count", -1)) == policy_updates
    )
    post_close = (
        completed.returncode == 0
        and gate.get("live_run_state") == "process_exit_ready"
        and status.get("live_run_state") == "process_exit_ready"
        and bool(status.get("simulation_app_close_completed_at_utc"))
        and int(gate.get("policy_update_count", -1)) == policy_updates
    )
    if post_close:
        return {"completed": True, "source": "runner_post_close_telemetry", "runtime_end_utc": status.get("simulation_app_close_completed_at_utc")}
    if parent_witnessed:
        return {"completed": True, "source": "parent_subprocess_clean_exit_after_final_runner_payload", "runtime_end_utc": gate.get("run_completed_at_utc")}
    return {"completed": False, "source": "no_durable_completion_evidence", "runtime_end_utc": None}


def _cancellation_behavior(*, preflight: dict[str, Any], gate: dict[str, Any], status: dict[str, Any], policy_updates: int) -> bool:
    """Verify that the smoke cannot make or continue a C3 action.

    The physical-mode runner owns the decision count in live_run_status, not
    gate_decision.  Candidate mode must be disabled, so a clean completion
    proves the declared cancellation boundary did not start a follow-up.
    """

    return (
        dict(preflight.get("resource_contract") or {}).get("cancellation_boundary") == CANCELLATION_BOUNDARY
        and gate.get("city_lite_execution_mode") == "same_contract_physical_smoke"
        and gate.get("t32_candidate_action_mode_enabled") is False
        and int(status.get("candidate_action_decision_count", -1)) == 0
        and int(status.get("planned_policy_update_count", -1)) == policy_updates
    )


def _worker_stage(
    *,
    output_dir: Path,
    completed: subprocess.CompletedProcess[str],
    preflight: dict[str, Any],
    policy_updates: int,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = output_dir / "physical_smoke_stdout.txt"
    stderr_path = output_dir / "physical_smoke_stderr.txt"
    stdout_path.write_text(completed.stdout or "", encoding="utf-8")
    stderr_path.write_text(completed.stderr or "", encoding="utf-8")
    gate_path = output_dir / "gate_decision.json"
    status_path = output_dir / "live_run_status.json"
    gate = _read(gate_path) if gate_path.is_file() else {}
    status = _read(status_path) if status_path.is_file() else {}
    checks_gate = dict(gate.get("gate_checks") or {})
    presentation = dict(gate.get("presentation_drone_collision_isolation") or {})
    sensor_mount = dict(gate.get("sensor_mount_report") or {})
    sensor_update = dict(gate.get("sensor_update_report") or {})
    route = dict(gate.get("fixed_default_route_execution") or {})
    completion = _completion(gate=gate, status=status, completed=completed, policy_updates=policy_updates)
    checks = {
        "scene_load": bool(dict(gate.get("scene_reference_report") or {}).get("city_scene_reference_added")) and int(gate.get("stage_prim_count_final", 0) or 0) > 0,
        "spawn": int(gate.get("agent_count", -1)) == 8 and len(list(gate.get("initial_root_pos_w") or [])) == 8,
        "lidar_visibility": bool(dict(sensor_mount.get("mounted") or {}).get("lidar")) and bool(dict(sensor_update.get("updated") or {}).get("lidar")) and bool(checks_gate.get("lidar_has_finite_ranges")),
        "route_execution": route.get("schema") == "md_qd_swarm_t32_city_lite_fixed_default_route_execution_v1" and route.get("authority") == "fixed_public_default_bound_before_discovery" and route.get("execution_complete") is True and route.get("target_coordinates_used_before_detection") is False,
        "collision_clearance": bool(presentation.get("applied")) and bool(checks_gate.get("trajectory_segment_collision_count_zero")) and bool(checks_gate.get("contact_hard_fail_false")),
        "safety": bool(checks_gate.get("min_separation_ge_gate")) and bool(checks_gate.get("out_of_bounds_count_zero")) and bool(checks_gate.get("trajectory_guard_enabled")),
        "hidden_leakage_false": gate.get("hidden_manifest_loaded_by_policy") is False and gate.get("planner_uses_hidden_target_coordinates") is False,
        "durable_completion": completion["completed"] is True,
        "cancellation_behavior": _cancellation_behavior(preflight=preflight, gate=gate, status=status, policy_updates=policy_updates),
    }
    return {
        "returncode": int(completed.returncode),
        "checks": checks,
        "hidden_leakage": gate.get("hidden_manifest_loaded_by_policy") is not False,
        "runtime_start_utc": gate.get("run_started_at_utc"),
        "runtime_completion_evidence": completion,
        "stdout": admission._binding(stdout_path),
        "stderr": admission._binding(stderr_path),
        "runner_gate": admission._binding(gate_path) if gate_path.is_file() else None,
        "runner_status": admission._binding(status_path) if status_path.is_file() else None,
    }


def _stage_result(
    manifest_path: Path,
    manifest: dict[str, Any],
    completed: list[subprocess.CompletedProcess[str]],
) -> dict[str, Any]:
    runtime = dict(manifest["runtime"])
    outputs = [Path(str(value)).resolve() for value in list(runtime.get("worker_outputs") or [])]
    if len(outputs) != PARALLELISM or len(completed) != PARALLELISM:
        raise PhysicalSmokeError("physical-smoke worker count drifted")
    preflight = _read(Path(str(dict(manifest["preflight"])["path"])))
    workers = [
        _worker_stage(
            output_dir=output,
            completed=result,
            preflight=preflight,
            policy_updates=int(runtime["policy_updates"]),
        )
        for output, result in zip(outputs, completed)
    ]
    checks = {
        name: all(bool(dict(worker["checks"]).get(name)) for worker in workers)
        for name in dispatch.PHYSICAL_SMOKE_CHECKS
    }
    passed = all(checks.values())
    completion_rows = [dict(worker["runtime_completion_evidence"]) for worker in workers]
    runtime_ends = [str(row.get("runtime_end_utc")) for row in completion_rows if row.get("runtime_end_utc")]
    return {
        "schema": STAGE_SCHEMA,
        "created_utc": _utc_now(),
        "scene_id": SCENE_ID,
        "gate_status": "pass_city_lite_same_contract_physical_smoke" if passed else "fail_city_lite_same_contract_physical_smoke",
        "result": {"status": "pass" if passed else "fail", "worker_returncodes": [int(worker["returncode"]) for worker in workers]},
        "gate": {"status": "pass" if passed else "fail", "next_stage_released": passed, "next_stage": "authorize_parallel_city_lite_c3_block" if passed else "quarantine_and_repair"},
        "checks": checks,
        "bindings": {"manifest": admission._binding(manifest_path), "scene_contract": dict(manifest["scene_contract"]), "public_manifest": dict(manifest["public_manifest"]), "hidden_manifest_evaluator_only": dict(manifest["hidden_manifest_evaluator_only"]), "workers": workers},
        "status_patch": {"same_contract_physical_smoke": "pass" if passed else "fail_quarantined", "c3_live_action": False, "collection": False, "c3_training": False, "c4": False, "c5": False},
        "failure_class": None if passed else "physical_smoke_execution_or_safety_failure",
        "same_contract": dict(manifest["same_contract"]),
        "hidden_leakage": any(bool(worker["hidden_leakage"]) for worker in workers),
        "parallel_block_authorized": passed,
        "runtime_start_utc": min((str(worker.get("runtime_start_utc")) for worker in workers if worker.get("runtime_start_utc")), default=None),
        "runtime_end_utc": max(runtime_ends) if runtime_ends else None,
        "runtime_completion_evidence": completion_rows,
        "resource_usage": dict(dispatch.PARALLEL_RESOURCE_CONTRACT),
        "stdout": [worker["stdout"] for worker in workers],
        "stderr": [worker["stderr"] for worker in workers],
        "cancellation_status": "not_cancelled_parallel_block_completed" if all(int(worker["returncode"]) == 0 for worker in workers) else "failed_or_cancelled_quarantined",
        "claim_boundary": "One non-cohort City-Lite four-process physical-smoke block only. A pass authorizes only the matching four-process C3 block; it is not admission, opportunity, collection, C3 training, C4/C5, or full-City evidence.",
    }


def execute(manifest_path: Path) -> dict[str, Any]:
    manifest_path = _reject(manifest_path, "physical-smoke manifest")
    manifest = validate(manifest_path)
    runtime = dict(manifest["runtime"])
    outputs = [Path(str(value)).resolve() for value in list(runtime.get("worker_outputs") or [])]
    commands = [list(row) for row in list(runtime.get("commands") or [])]
    if len(outputs) != PARALLELISM or len(commands) != PARALLELISM or any(path.exists() for path in outputs):
        raise PhysicalSmokeError("physical-smoke worker output is stale, incomplete, or already consumed")
    processes: list[subprocess.Popen[str]] = []
    try:
        for command in commands:
            processes.append(subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
        completed = []
        for process in processes:
            stdout, stderr = process.communicate()
            completed.append(
                subprocess.CompletedProcess(process.args, int(process.returncode or 0), stdout, stderr)
            )
    except BaseException:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            process.wait()
        raise
    result = _stage_result(manifest_path, manifest, completed)
    result["payload_sha256"] = admission._payload_sha256(result)
    admission._atomic_json(manifest_path.parent / "same_contract_physical_smoke_stage_result.json", result)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build")
    build_parser.add_argument("--output-root", required=True, type=Path)
    build_parser.add_argument("--scene-contract", required=True, type=Path)
    build_parser.add_argument("--device", required=True)
    build_parser.add_argument("--isaac-python", type=Path)
    validate_parser = sub.add_parser("validate")
    validate_parser.add_argument("--manifest", required=True, type=Path)
    execute_parser = sub.add_parser("execute")
    execute_parser.add_argument("--manifest", required=True, type=Path)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        if args.command == "build":
            payload = build(output_root=args.output_root, scene_contract_path=args.scene_contract, device=args.device, isaac_python=args.isaac_python)
        elif args.command == "validate":
            payload = validate(args.manifest)
        else:
            payload = execute(args.manifest)
    except (PhysicalSmokeError, city_lite.CityLiteError, OSError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, sort_keys=True), file=sys.stderr)
        return 2
    print(json.dumps({"schema": payload.get("schema"), "status": payload.get("status", payload.get("gate_status"))}, sort_keys=True))
    return 0 if args.command != "execute" or payload.get("gate_status") == "pass_city_lite_same_contract_physical_smoke" else 1


if __name__ == "__main__":
    raise SystemExit(main())
