"""Build one fresh, fail-closed City-Lite C3 paired-gate dispatch.

The builder accepts only explicit, versioned scene/target/seed inputs.  It
creates one GxT1 job, retry=0, parallelism=1, and no rollout or training
permission.  Historical R13/R14 paths, seeds, manifests, and full-City scene
IDs are rejected rather than adapted.
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import derive_t32_rivermark_city_lite as city_lite
import supervise_t32_target_free_reference as supervision
import t32_city_lite_legal_free_space_targets as target_geometry
from method.t32_qd_rl.closed_loop_labels import C3_RETURN_WEIGHT_CONTRACT, C3_RETURN_WEIGHTS


SCHEMA = "md_qd_swarm_t32_city_lite_c3_paired_dispatch_v1"
TARGET_SCHEMA = "md_qd_swarm_t32_city_lite_target_adapter_contract_v1"
SEED_SCHEMA = "md_qd_swarm_t32_city_lite_seed_allocation_v1"
ADMISSION_SCHEMA = "md_qd_swarm_t32_city_lite_runtime_admission_v1"
SCENE_ID = city_lite.SCENE_ID
COHORT_SCHEMA = "md_qd_swarm_t32_city_lite_paired_opportunity_cohort_v1"
ACTION_AUTHORIZATION_SCHEMA = "md_qd_swarm_t32_city_lite_c3_one_action_authorization_v1"
PHYSICAL_SMOKE_SCHEMA = "md_qd_swarm_t32_city_lite_same_contract_physical_smoke_v1"
OPPORTUNITY_FAMILIES = ("diffusion_opportunity", "descriptor_opportunity")
EARLY_EFFICIENCY_HORIZON_UPDATES = 220
MIN_PAIRED_GATE_SEEDS = 8
EARLY_EFFICIENCY_PROTOCOL = {
    "protocol_version": "city_lite_c3_early_efficiency_u220_v1",
    "primary_delta_metric": "delta_aurc_confirmed_u220_vs_same_seed_default",
    "primary_horizon_updates": EARLY_EFFICIENCY_HORIZON_UPDATES,
    "terminal_u500_policy": "hard_non_regression_only",
    "minimum_paired_gate_seeds": MIN_PAIRED_GATE_SEEDS,
}
DISCOVERY = ROOT / "scripts" / "run_t32_c3_candidate_discovery.py"
FORCED = ROOT / "scripts" / "run_t32_c3_forced_return_label.py"
COHORT_AUDITOR = ROOT / "scripts" / "audit_t32_city_lite_c3_paired_cohort.py"
LOADER = ROOT / "scripts" / "t32_c3_dispatch_loader.py"
E8G_DEFAULT = ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"

CITY_LITE_C3_RUNNER_FLAGS = frozenset(
    {
        "--city-lite-c3-candidate-mode",
        "--city-lite-scene-contract",
        "--public-manifest",
        "--hidden-manifest",
        "--output-dir",
        "--smoke-seed",
        "--device",
        "--policy-updates",
        "--low-level-controller",
        "--actor-command-residual-gain-m",
        "--enable-public-cell-route-planner",
    }
)

KNOWN_HISTORICAL_SEEDS = frozenset({2026079601, *range(2026079700, 2026079727)})
FORBIDDEN_PATH_TOKENS = (
    "t32_city_only_c3_collection_dispatch_cityslate_20260714_r13",
    "t32_city_only_c3_collection_dispatch_cityslate_20260714_r14",
    "t32_c3_candidate_contract_r13",
    "t32_c3_candidate_contract_r14",
    "t32_u500_collection_20260714",
    "validation64",
    "blind128",
)
FORBIDDEN_VERSION_TOKENS = ("r13", "r14", "cityslate", "resume", "restore", "continue_v14")


class DispatchError(ValueError):
    """Raised when a dispatch input is stale, historical, or over-permissive."""


def _cuda_device(value: str) -> str:
    device = str(value).strip()
    if not re.fullmatch(r"cuda:[0-9]+", device):
        raise DispatchError("City-Lite dispatch device must be an explicit CUDA ordinal")
    return device


PHYSICAL_SMOKE_CHECKS = frozenset({
    "scene_load",
    "spawn",
    "lidar_visibility",
    "route_execution",
    "collision_clearance",
    "safety",
    "hidden_leakage_false",
    "durable_completion",
    "cancellation_behavior",
})
ACTION_KINDS = frozenset({"candidate_discovery", "forced_return"})
PARALLEL_RESOURCE_CONTRACT = {
    "isaac_processes": 4,
    "workers": 4,
    "parallelism": 4,
    "retry": 0,
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def _payload_sha256(payload: dict[str, Any]) -> str:
    return _canonical({key: value for key, value in payload.items() if key != "payload_sha256"})


def _read(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DispatchError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise DispatchError(f"expected a JSON object: {path}")
    return value


def _binding(path: Path, *, final_path: Path | None = None) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise DispatchError(f"required input is missing: {path}")
    return {
        "path": str((final_path or path).resolve()),
        "sha256": _sha256(path),
        "size_bytes": path.stat().st_size,
    }


def _same(binding: dict[str, Any], path: Path) -> bool:
    try:
        return (
            Path(str(binding.get("path") or "")).resolve() == path.resolve()
            and path.is_file()
            and str(binding.get("sha256") or "") == _sha256(path)
        )
    except OSError:
        return False


def _same_complete_binding(binding: dict[str, Any], path: Path) -> bool:
    return _same(binding, path) and int(binding.get("size_bytes", -1)) == path.stat().st_size


def _action_role(*, action_kind: str, action_index: int | None) -> str:
    if action_kind == "candidate_discovery" and action_index is None:
        return "candidate_discovery"
    if action_kind == "forced_return" and action_index is not None and 0 <= action_index < 4:
        return ("heuristic_default", *OPPORTUNITY_FAMILIES, "f9_hard_negative")[action_index]
    raise DispatchError("authorization action kind/index is invalid")


def _physical_smoke_contract(manifest: dict[str, Any]) -> dict[str, Any]:
    runtime = dict(manifest.get("runtime") or {})
    return {
        "scene_contract": dict(manifest.get("scene_contract") or {}),
        "runtime_control_source": dict(manifest.get("runtime_control_source") or {}),
        "e8g_runner": dict(runtime.get("e8g_runner") or {}),
        "device": _cuda_device(str(runtime.get("device") or "")),
        "target_adapter_schema": TARGET_SCHEMA,
        "target_count": 32,
        "resource_contract": dict(PARALLEL_RESOURCE_CONTRACT),
    }


def _validate_physical_smoke(path: Path, *, manifest: dict[str, Any]) -> dict[str, Any]:
    path = _reject_path(path, "same-contract physical smoke", project_local=True)
    payload = _read(path)
    checks = dict(payload.get("checks") or {})
    resources = dict(payload.get("resource_usage") or {})
    if (
        payload.get("schema") != PHYSICAL_SMOKE_SCHEMA
        or payload.get("scene_id") != SCENE_ID
        or payload.get("gate_status") != "pass_city_lite_same_contract_physical_smoke"
        or set(checks) != PHYSICAL_SMOKE_CHECKS
        or not all(value is True for value in checks.values())
        or payload.get("hidden_leakage") is not False
        or resources != PARALLEL_RESOURCE_CONTRACT
        or dict(payload.get("same_contract") or {}) != _physical_smoke_contract(manifest)
        or payload.get("parallel_block_authorized") is not True
    ):
        raise DispatchError("same-contract physical smoke is missing, incomplete, or bound to another contract")
    return payload


def validate_action_authorization(
    authorization_path: Path,
    *,
    manifest_path: Path,
    manifest: dict[str, Any],
    job: dict[str, Any],
    action_kind: str,
    action_index: int | None,
    output_dir: Path,
    entrypoint: Path,
) -> dict[str, Any]:
    """Validate one consumed-never-retried City-Lite action permission."""

    authorization_path = _reject_path(authorization_path, "action authorization", project_local=True)
    output_dir = _reject_path(output_dir, "authorized action output", project_local=True)
    entrypoint = _reject_path(entrypoint, "authorized runner", project_local=True)
    if authorization_path != output_dir / "c3_one_action_authorization.json":
        raise DispatchError("one-action authorization must reside in its immutable action shard")
    if dict(manifest.get("permissions") or {}).get("paired_block_rollout") is not False:
        raise DispatchError("only a command-only paired dispatch may receive a one-action authorization")
    expected_action = {
        "kind": action_kind,
        "index": action_index,
        "role": _action_role(action_kind=action_kind, action_index=action_index),
        "output_dir": str(output_dir),
    }
    payload = _read(authorization_path)
    if (
        payload.get("schema") != ACTION_AUTHORIZATION_SCHEMA
        or payload.get("status") != "pass_city_lite_c3_one_action_authorization"
        or not _same_complete_binding(dict(payload.get("dispatch_manifest") or {}), manifest_path)
        or payload.get("dispatch_payload_sha256") != manifest.get("payload_sha256")
        or payload.get("job_id") != job.get("job_id")
        or dict(payload.get("action") or {}) != expected_action
        or not _same_complete_binding(dict(payload.get("entrypoint") or {}), entrypoint)
        or dict(payload.get("authorization_scope") or {})
        != {"one_isaac_process": True, "retry": 0, "automatic_follow_up": False}
    ):
        raise DispatchError("one-action authorization does not match the current dispatch/action/runner")
    status_binding = dict(payload.get("current_status") or {})
    status_path = _reject_path(Path(str(status_binding.get("path") or "")), "authorization current status", project_local=True)
    if not _same_complete_binding(status_binding, status_path):
        raise DispatchError("one-action authorization status binding is stale")
    status = _read(status_path)
    current_permission = dict(status.get("current_permission") or {})
    if (
        current_permission.get("city_lite_paired_g0t1_allowed") is not False
        or current_permission.get("city_lite_same_contract_physical_smoke_allowed") is not False
    ):
        raise DispatchError("broad live permission is forbidden; authorization must remain one-action only")
    smoke_binding = dict(payload.get("physical_smoke") or {})
    smoke_path = _reject_path(Path(str(smoke_binding.get("path") or "")), "authorization physical smoke", project_local=True)
    if not _same_complete_binding(smoke_binding, smoke_path):
        raise DispatchError("one-action authorization physical-smoke binding is stale")
    _validate_physical_smoke(smoke_path, manifest=manifest)
    consumption = output_dir / "c3_one_action_authorization_consumed.json"
    if consumption.exists():
        raise DispatchError("one-action authorization is already consumed; retry and automatic follow-up are forbidden")
    return payload


def consume_action_authorization(
    authorization: dict[str, Any], *, authorization_path: Path, output_dir: Path
) -> dict[str, Any]:
    """Atomically consume authorization before the only permitted Isaac launch."""

    output_dir = _reject_path(output_dir, "authorized action output", project_local=True)
    receipt = output_dir / "c3_one_action_authorization_consumed.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(str(receipt), os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    except FileExistsError as exc:
        raise DispatchError("one-action authorization is already consumed") from exc
    payload = {
        "schema": "md_qd_swarm_t32_city_lite_c3_one_action_authorization_consumption_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "authorization": _binding(authorization_path),
        "action": dict(authorization.get("action") or {}),
        "status": "consumed_before_isaac_launch_no_retry",
    }
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        try:
            receipt.unlink()
        except OSError:
            pass
        raise
    return _binding(receipt)


def authorize_action(
    *,
    output_path: Path,
    manifest_path: Path,
    job_id: str,
    action_kind: str,
    action_index: int | None,
    action_output: Path,
    physical_smoke_path: Path,
    current_status_path: Path,
) -> dict[str, Any]:
    """Create an immutable authorization for exactly one already-smoked action."""

    manifest_path = _reject_path(manifest_path, "action authorization dispatch", project_local=True)
    manifest = validate(manifest_path)
    job = next((dict(row) for row in manifest.get("jobs") or [] if row.get("job_id") == job_id), None)
    if job is None:
        raise DispatchError("action authorization dispatch job is missing or ambiguous")
    role = _action_role(action_kind=action_kind, action_index=action_index)
    action_output = _reject_path(action_output, "action authorization output", project_local=True)
    expected_output = (
        Path(str(job["output_dir"])).resolve()
        if action_kind == "candidate_discovery"
        else Path(str(job["output_dir"])).resolve() / "forced_returns" / f"action_{int(action_index):02d}"
    )
    if action_output != expected_output:
        raise DispatchError("action authorization output differs from immutable job/action shard")
    entrypoint = DISCOVERY if action_kind == "candidate_discovery" else FORCED
    status_path = _reject_path(current_status_path, "action authorization current status", project_local=True)
    smoke_path = _reject_path(physical_smoke_path, "action authorization physical smoke", project_local=True)
    _validate_physical_smoke(smoke_path, manifest=manifest)
    output_path = _reject_path(output_path, "action authorization artifact", project_local=True)
    if output_path != action_output / "c3_one_action_authorization.json" or output_path.exists():
        raise DispatchError("authorization must be a new c3_one_action_authorization.json in its action shard")
    current_permission = dict(_read(status_path).get("current_permission") or {})
    if (
        current_permission.get("city_lite_paired_g0t1_allowed") is not False
        or current_permission.get("city_lite_same_contract_physical_smoke_allowed") is not False
    ):
        raise DispatchError("broad live permission is forbidden; authorization must remain one-action only")
    if (action_output / "c3_one_action_authorization_consumed.json").exists():
        raise DispatchError("one-action authorization is already consumed; retry and automatic follow-up are forbidden")
    payload = {
        "schema": ACTION_AUTHORIZATION_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "pass_city_lite_c3_one_action_authorization",
        "dispatch_manifest": _binding(manifest_path),
        "dispatch_payload_sha256": str(manifest.get("payload_sha256") or ""),
        "job_id": str(job["job_id"]),
        "action": {
            "kind": action_kind,
            "index": action_index,
            "role": role,
            "output_dir": str(action_output),
        },
        "entrypoint": _binding(entrypoint),
        "physical_smoke": _binding(smoke_path),
        "current_status": _binding(status_path),
        "authorization_scope": {"one_isaac_process": True, "retry": 0, "automatic_follow_up": False},
        "claim_boundary": "One City-Lite action only; no retry, automatic follow-up, collection, training, C4, C5, validation, sealed-final, or full-City claim.",
    }
    _atomic_json(output_path, payload)
    return validate_action_authorization(
        output_path,
        manifest_path=manifest_path,
        manifest=manifest,
        job=job,
        action_kind=action_kind,
        action_index=action_index,
        output_dir=action_output,
        entrypoint=entrypoint,
    )


def _require_city_lite_version(value: Any, label: str) -> str:
    version = str(value or "").strip()
    lowered = version.lower()
    if not lowered.startswith("city_lite_") or any(token in lowered for token in FORBIDDEN_VERSION_TOKENS):
        raise DispatchError(f"{label} must be a fresh city_lite_* version without historical/resume tokens")
    return version


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _reject_path(path: Path | str, label: str, *, project_local: bool = False) -> Path:
    path = Path(path).resolve()
    text = str(path).replace("/", "\\").lower()
    if path.drive.upper() == "F:" or any(token in text for token in FORBIDDEN_PATH_TOKENS):
        raise DispatchError(f"{label} contains a historical or sealed path: {path}")
    if project_local and not path.is_relative_to(ROOT.resolve()):
        raise DispatchError(f"{label} must be project-local: {path}")
    return path


def candidate_policy() -> dict[str, Any]:
    return {
        "selection_policy": "city_lite_u500_public_cost_diverse_source_complement_v1",
        "k": 4,
        "include_heuristic_default": True,
        "minimum_runtime_opportunity_candidates": 2,
        "minimum_hard_negative_candidates": 1,
        "exploration_count": 0,
        "teacher_score_sampling_allowed": False,
        "require_distinct_opportunity_public_cells": True,
        "require_distinct_opportunity_source_signatures": True,
        "minimum_opportunity_endpoint_distance_m": 12.0,
        "require_role_exclusive_candidates": True,
        "opportunity_source_groups": [["diffusion_route_proposal"], ["descriptor_cell_ranker_candidate"]],
        "require_opportunity_source_group_coverage": True,
        "require_opportunity_primary_source_group_coverage": True,
        "require_opportunity_family_lineage": True,
        "opportunity_family_roles": [
            {"role": "diffusion_opportunity", "required_sources": ["diffusion_route_proposal"]},
            {"role": "descriptor_opportunity", "required_sources": ["descriptor_cell_ranker_candidate"]},
        ],
        "opportunity_excluded_sources": ["myopic_confusable_candidate"],
        "opportunity_candidate_start_cost_weight": 0.45,
        "opportunity_base_to_candidate_cost_weight": 0.75,
        "maximum_opportunity_candidate_start_distance_norm": 0.80,
        "maximum_opportunity_base_to_candidate_xy_norm": 0.50,
        "minimum_opportunity_heuristic_default_score_gap": 0.05,
        "opportunity_gate_unit": "opportunity_family_on_predeclared_paired_cohort",
        "opportunity_individual_loss_policy": "retain_and_diagnose",
        "opportunity_seed_selection_allowed": False,
    }


def expected_runtime_control() -> dict[str, Any]:
    return {
        "disable_static_presentation_drone_collisions": True,
        "layout_collision_proxy_paths_modified": 0,
        "low_level_controller": "legacy_hover_pd",
        "phase0_parameters": {
            "base_thrust_per_rotor_n": 0.06935,
            "horizontal_max_speed_m_s": 4.5,
            "horizontal_position_to_velocity_gain": 0.35,
            "horizontal_velocity_gain": 1.8,
            "max_tilt_rad": 0.23,
        },
        "presentation_collision_path_count": 8,
        "presentation_drone_count": 8,
        "reset_public_start_pose_after_sim_reset": True,
        "source_usd_modified": False,
    }


def _parser_options(parser: argparse.ArgumentParser) -> list[str]:
    return sorted(
        {
            option
            for action in parser._actions
            for option in action.option_strings
            if option not in {"-h", "--help"}
        }
    )


def _runner_cli_contract() -> dict[str, Any]:
    discovery_runner = importlib.import_module("run_t32_c3_candidate_discovery")
    forced_runner = importlib.import_module("run_t32_c3_forced_return_label")
    discovery_options = _parser_options(discovery_runner.build_parser())
    forced_options = _parser_options(forced_runner.build_parser())
    expected_discovery = {
        "--job-manifest", "--job-id", "--output-dir", "--action-authorization", "--command-only"
    }
    expected_forced = {
        "--job-manifest",
        "--discovery-result",
        "--action-index",
        "--output-dir",
        "--baseline-result",
        "--replay-binding",
        "--action-authorization",
        "--command-only",
    }
    if set(discovery_options) != expected_discovery or set(forced_options) != expected_forced:
        raise DispatchError("current discovery/forced runner parser ABI changed; builder requires review")
    return {
        "candidate_discovery": {"options": discovery_options, **_binding(DISCOVERY)},
        "forced_return": {"options": forced_options, **_binding(FORCED)},
    }


def _city_lite_c3_runner_contract(path: Path) -> dict[str, Any]:
    """Bind the live Isaac parser rather than accepting an inherited command line."""

    path = _reject_path(path, "City-Lite C3 Isaac runner", project_local=True)
    source = path.read_text(encoding="utf-8-sig")
    tree = ast.parse(source, filename=str(path))
    options: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Attribute) or node.func.attr != "add_argument":
            continue
        for argument in node.args:
            if isinstance(argument, ast.Constant) and isinstance(argument.value, str) and argument.value.startswith("-"):
                options.add(argument.value)
    missing = sorted(CITY_LITE_C3_RUNNER_FLAGS.difference(options))
    if missing or "city_lite_c3_candidate_mode" not in source:
        detail = ", ".join(missing or ["city_lite_c3_candidate_mode implementation"])
        raise DispatchError(f"current Isaac runner lacks the explicit City-Lite C3 runtime contract: {detail}")
    return {"runner": _binding(path), "required_options": sorted(CITY_LITE_C3_RUNNER_FLAGS)}


def _validate_admission(path: Path, scene_contract_path: Path) -> dict[str, Any]:
    path = _reject_path(path, "runtime admission", project_local=True)
    payload = _read(path)
    required_checks = {
        "scene_load",
        "zero_unresolved_references",
        "collision",
        "lidar_visibility",
        "target_legality",
        "route_execution",
        "safety",
        "runtime_stability",
        "single_isaac_process",
    }
    checks = dict(payload.get("checks") or {})
    stage_bindings = dict(payload.get("bindings") or {})
    scene_binding = dict(stage_bindings.get("scene_contract") or {})
    if (
        payload.get("schema") != ADMISSION_SCHEMA
        or payload.get("scene_id") != SCENE_ID
        or payload.get("gate_status") != "pass_city_lite_runtime_admission"
        or set(checks) != required_checks
        or not all(value is True for value in checks.values())
        or not _same(scene_binding, scene_contract_path)
        or payload.get("fixture_only") is not False
        or payload.get("long_rollout_started") is not False
    ):
        raise DispatchError("City-Lite runtime admission is missing, stale, incomplete, or over-broad")
    return payload


def _validate_seed_allocation(path: Path, seed: int) -> dict[str, Any]:
    path = _reject_path(path, "seed allocation", project_local=True)
    payload = _read(path)
    paired = [int(value) for value in payload.get("paired_gate_seeds") or []]
    train = [int(value) for value in payload.get("train_seeds") or []]
    development = [int(value) for value in payload.get("development_seeds") or []]
    consumed = {int(value) for value in payload.get("consumed_or_historical_seeds") or []}
    allocated = paired + train + development
    cohort_id = str(payload.get("paired_cohort_id") or "").strip()
    if cohort_id:
        _require_city_lite_version(cohort_id, "paired cohort id")
    if (
        payload.get("schema") != SEED_SCHEMA
        or not _require_city_lite_version(payload.get("allocation_version"), "seed allocation version")
        or dict(payload.get("c3_protocol") or {}) != EARLY_EFFICIENCY_PROTOCOL
        or not cohort_id
        or len(paired) < MIN_PAIRED_GATE_SEEDS
        or len(paired) != len(set(paired))
        or seed not in paired
        or seed in consumed
        or seed in KNOWN_HISTORICAL_SEEDS
        or set(allocated).intersection(consumed)
        or set(allocated).intersection(KNOWN_HISTORICAL_SEEDS)
        or len(allocated) != len(set(allocated))
    ):
        raise DispatchError("selected seed is not a unique fresh paired-gate allocation")
    return payload


def _validate_target_contract(
    path: Path, *, scene_contract_path: Path, admission_path: Path, seed: int, scenario_cell: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    path = _reject_path(path, "target/adapter contract", project_local=True)
    payload = _read(path)
    target_version = str(payload.get("target_version") or "")
    actual_default_trace = target_version == "city_lite_c3_opportunity_visibility_targets_v6"
    if (
        payload.get("schema") != TARGET_SCHEMA
        or payload.get("scene_id") != SCENE_ID
        or not _require_city_lite_version(payload.get("target_version"), "target version")
        or target_version not in {
            "city_lite_c3_opportunity_visibility_targets_v4",
            "city_lite_c3_opportunity_visibility_targets_v6",
        }
        or not _same(dict(payload.get("scene_contract") or {}), scene_contract_path)
        or not _same(dict(payload.get("runtime_admission") or {}), admission_path)
    ):
        raise DispatchError("target/adapter contract is stale or bound to another scene")
    matches = [
        dict(row)
        for row in payload.get("pairs") or []
        if int(row.get("base_seed", -1)) == seed and str(row.get("scenario_cell_id") or "") == scenario_cell
    ]
    if len(matches) != 1:
        raise DispatchError("target contract has no unique selected seed/scenario pair")
    pair = matches[0]
    if pair.get("geometry_owner") != scenario_cell[:2] or pair.get("layout_id") != SCENE_ID:
        raise DispatchError("target pair geometry/layout binding is invalid")
    public_path = _reject_path(Path(str(dict(pair.get("public_manifest") or {}).get("path") or "")), "public target manifest", project_local=True)
    hidden_path = _reject_path(Path(str(dict(pair.get("hidden_manifest_evaluator_only") or {}).get("path") or "")), "hidden target manifest", project_local=True)
    if not _same(dict(pair.get("public_manifest") or {}), public_path) or not _same(
        dict(pair.get("hidden_manifest_evaluator_only") or {}), hidden_path
    ):
        raise DispatchError("target manifest binding drifted")
    public, hidden = _read(public_path), _read(hidden_path)
    scene = city_lite.validate_contract(scene_contract_path)
    final_usd = Path(str(dict(dict(scene.get("outputs") or {}).get("final_combined_usd") or {}).get("path") or "")).resolve()
    public_seed = int(public.get("base_seed", public.get("target_density_seed", -1)))
    hidden_seed = int(hidden.get("base_seed", hidden.get("target_density_seed", -1)))
    if (
        public.get("layout_id", public.get("scene_id")) != SCENE_ID
        or Path(str(public.get("usd_path") or "")).resolve() != final_usd
        or int(public.get("target_count", -1)) != 32
        or public_seed != seed
        or public.get("policy_may_load_this_file") is not True
        or public.get("target_coordinates_available_to_policy") is not False
        or "targets" in public
        or hidden.get("layout_id", hidden.get("scene_id")) != SCENE_ID
        or hidden_seed != seed
        or hidden.get("policy_loadable") is not False
        or len(list(hidden.get("targets") or [])) != 32
    ):
        raise DispatchError("target public/hidden leakage, population, scene, or seed contract failed")
    target_audit_path = _reject_path(Path(str(dict(pair.get("target_geometry_audit") or {}).get("path") or "")), "target geometry audit", project_local=True)
    if not _same(dict(pair.get("target_geometry_audit") or {}), target_audit_path):
        raise DispatchError("target geometry audit binding drifted")
    target_audit = _read(target_audit_path)
    owner = scenario_cell[:2]
    expected_contract = f"city_lite_{owner.lower()}_opportunity_visibility_pressure_{'v6' if actual_default_trace else 'v4'}"
    reference_result_path: Path | None = None
    if actual_default_trace:
        reference_binding = dict(pair.get("actual_default_reference_result") or {})
        reference_result_path = _reject_path(
            Path(str(reference_binding.get("path") or "")),
            "target-free actual-default reference result",
            project_local=True,
        )
        if not _same_complete_binding(reference_binding, reference_result_path):
            raise DispatchError("target-free actual-default reference binding drifted")
        reference_result = _read(reference_result_path)
        try:
            reference_status = _read(reference_result_path.parent / "live_run_status.json")
        except DispatchError:
            raise DispatchError("target-free actual-default reference status is missing") from None
        completed_checks = supervision.completed_reference_checks(
            gate=reference_result,
            status=reference_status,
            expected_seed=seed,
            expected_policy_updates=500,
            runner_path=target_geometry.RUNNER,
        )
        if not all(completed_checks.values()):
            raise DispatchError("target-free actual-default reference is not a complete empty-target U500 execution")
    if (
        public.get("target_generation")
        != (target_geometry.ACTUAL_TRACE_VERSION if actual_default_trace else target_geometry.VERSION)
        or public.get("target_geometry_contract") != expected_contract
        or not target_geometry.audit_is_current(
            target_audit,
            final_usd=final_usd,
            profile=owner,
            actual_default_reference_result=reference_result_path,
        )
        or (
            target_audit.get("actual_default_trace_direct_detection_exclusion_passed") is not True
            if actual_default_trace
            else target_audit.get("planned_default_tube_direct_detection_exclusion_passed") is not True
        )
        or (
            int(target_audit.get("actual_default_trace_direct_detection_count", -1)) != 0
            if actual_default_trace
            else int(target_audit.get("planned_default_tube_direct_detection_count", -1)) != 0
        )
        or target_audit.get("all_targets_have_nondefault_public_sensor_visibility_witness") is not True
        or target_audit.get("target_detection_model") != "evaluator_range_vertical_fov_line_of_sight_proxy_v1"
        or target_audit.get("target_detection_model_is_raw_lidar_semantic_classifier") is not False
        or dict(pair.get("geometry_contract") or {}).get("target_geometry_audit_sha256")
        != hashlib.sha256(json.dumps(target_audit, sort_keys=True).encode("utf-8")).hexdigest()
    ):
        raise DispatchError("legal-free-space target geometry audit is stale, unbound, or mismatched")
    return payload, pair


def _validate_runtime_control(path: Path) -> dict[str, Any]:
    path = _reject_path(path, "runtime control contract", project_local=True)
    payload = _read(path)
    if payload != expected_runtime_control():
        raise DispatchError("runtime control differs from the preserved C1b/legacy controller contract")
    return payload


def _command_plan(
    *, manifest_path: Path, job_id: str, output: Path, isaac_python: Path,
    paired_cohort_id: str, paired_cohort_seeds: list[int]
) -> dict[str, Any]:
    discovery_result = output / "c3_candidate_discovery_result.json"
    baseline_result = output / "forced_returns" / "action_00" / "c3_forced_return_result.json"
    cohort_input = output / "paired_cohort_result_envelope.json"
    cohort_output = output / "paired_cohort_gate_audit.json"
    discovery = [
        str(isaac_python), str(DISCOVERY), "--job-manifest", str(manifest_path), "--job-id", job_id,
        "--output-dir", str(output), "--command-only",
    ]
    actions: list[dict[str, Any]] = []
    roles = ("heuristic_default", *OPPORTUNITY_FAMILIES, "f9_hard_negative")
    for index, role in enumerate(roles):
        action_output = output / "forced_returns" / f"action_{index:02d}"
        command = [
            str(isaac_python), str(FORCED), "--job-manifest", str(manifest_path),
            "--discovery-result", str(discovery_result), "--action-index", str(index),
            "--output-dir", str(action_output),
        ]
        if index:
            command.extend(["--baseline-result", str(baseline_result)])
        command.append("--command-only")
        actions.append({
            "action_index": index,
            "expected_role": role,
            "opportunity_family": role if role in OPPORTUNITY_FAMILIES else None,
            "command_only": command,
        })
    return {
        "discovery_command_only": discovery,
        "forced_action_order": actions,
        "paired_cohort_gate_command": [
            str(isaac_python), str(COHORT_AUDITOR), "--input", str(cohort_input),
            "--output", str(cohort_output),
        ],
        "execution_order": [0, 1, 2, 3],
        "execution_stages": [
            {"stage": "candidate_discovery", "action_indices": [], "parallelism": 1},
            {"stage": "default", "action_indices": [0], "parallelism": 1},
            {"stage": "post_default_independent_actions", "action_indices": [1, 2, 3], "parallelism": 3},
        ],
        "resource_contract": dict(PARALLEL_RESOURCE_CONTRACT),
        "fresh_episode_start_for_every_action": True,
        "retry_count": 0,
        "automatic_next_job": False,
        "stop_after_any_partial_or_failed_action": True,
        "opportunity_gate": {
            "schema": COHORT_SCHEMA,
            "unit": "opportunity_family_on_predeclared_paired_cohort",
            "cohort_id": paired_cohort_id,
            "expected_seed_count": len(paired_cohort_seeds),
            "expected_seeds": list(paired_cohort_seeds),
            "families": list(OPPORTUNITY_FAMILIES),
            "primary_delta": "delta_aurc_confirmed_u220_vs_same_seed_default",
            "primary_horizon_updates": EARLY_EFFICIENCY_HORIZON_UPDATES,
            "label_retention_admission": "execution_valid_complete_public_labels_including_scientific_losses",
            "fresh_train_collection_release": "requires_complete_execution_valid_paired_slate_but_not_paired_headroom",
            "paired_seed_training": "forbidden_paired_gate_seeds_are_non_gradient_evidence",
            "family_headroom_gate": "positive_fraction_mean_delta_and_u500_non_regression_required_for_method_promotion_not_collection_release",
            "per_seed_support_diagnostic": "each_seed_positive_opportunity_support_reported_but_not_a_label_admission_gate",
            "terminal_non_regression_diagnostic": "confirmed_u500_regression_is_retained_as_a_negative_label_and_final_method_diagnostic",
            "f9_excluded": True,
            "individual_loss_policy": "retain_and_diagnose",
            "seed_selection_allowed": False,
        },
        "stop_after_opportunity_family_headroom_failure": False,
        "stop_after_invalid_or_incomplete_label": True,
        "stop_after_individual_opportunity_loss": False,
    }


def build(
    *,
    output_root: Path,
    scene_contract_path: Path,
    admission_path: Path,
    target_contract_path: Path,
    seed_allocation_path: Path,
    runtime_control_path: Path,
    seed: int,
    scenario_cell: str,
    isaac_python: Path,
    e8g_runner: Path,
    descriptor_ranker: Path,
    device: str,
) -> dict[str, Any]:
    output_root = _reject_path(output_root, "dispatch output", project_local=True)
    if output_root.exists():
        raise DispatchError(f"refusing to reuse immutable dispatch root: {output_root}")
    if scenario_cell not in {"G0T1", "G1T1"}:
        raise DispatchError("scenario cell must be exactly G0T1 or G1T1")
    if seed in KNOWN_HISTORICAL_SEEDS:
        raise DispatchError(f"historical R13/R14 seed is forbidden: {seed}")
    device = _cuda_device(device)

    scene_contract_path = _reject_path(scene_contract_path, "scene contract", project_local=True)
    city_lite.validate_contract(scene_contract_path)
    _validate_admission(admission_path, scene_contract_path)
    seed_allocation = _validate_seed_allocation(seed_allocation_path, seed)
    paired_cohort_id = str(seed_allocation["paired_cohort_id"])
    paired_cohort_seeds = [int(value) for value in seed_allocation["paired_gate_seeds"]]
    _, target_pair = _validate_target_contract(
        target_contract_path,
        scene_contract_path=scene_contract_path,
        admission_path=admission_path,
        seed=seed,
        scenario_cell=scenario_cell,
    )
    runtime_control = _validate_runtime_control(runtime_control_path)
    runner_cli = _runner_cli_contract()
    explicit_files = {
        "isaac_python": _reject_path(isaac_python, "Isaac Python"),
        "e8g_runner": _reject_path(e8g_runner, "E8g runner", project_local=True),
        "descriptor_cell_ranker": _reject_path(descriptor_ranker, "descriptor ranker", project_local=True),
    }
    for label, path in explicit_files.items():
        if not path.is_file():
            raise DispatchError(f"explicit {label} input is missing: {path}")
    city_lite_runner_contract = _city_lite_c3_runner_contract(explicit_files["e8g_runner"])

    staging = output_root.parent / f".{output_root.name}.staging-{os.getpid()}"
    if staging.exists():
        raise DispatchError(f"staging path already exists: {staging}")
    staging.mkdir(parents=True, exist_ok=False)
    try:
        manifest_name = "city_lite_c3_paired_dispatch_manifest.json"
        final_manifest = output_root / manifest_name
        job_id = f"city_lite_v1_fresh_seed{seed}_{scenario_cell.lower()}"
        job_output = output_root / "runs" / f"seed{seed}" / scenario_cell.lower()
        command_plan = _command_plan(
            manifest_path=final_manifest,
            job_id=job_id,
            output=job_output,
            isaac_python=explicit_files["isaac_python"],
            paired_cohort_id=paired_cohort_id,
            paired_cohort_seeds=paired_cohort_seeds,
        )
        manifest = {
            "schema": SCHEMA,
            "status": "city_lite_paired_dispatch_constructed_permissions_closed",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "study_id": "t32_city_lite_v1_fresh_paired_headroom_gate",
            "scene_id": SCENE_ID,
            "scene_contract": _binding(scene_contract_path),
            "runtime_admission": _binding(admission_path),
            "target_adapter_contract": _binding(target_contract_path),
            "seed_allocation": _binding(seed_allocation_path),
            "paired_cohort": {
                "schema": COHORT_SCHEMA,
                "cohort_id": paired_cohort_id,
                "expected_seeds": paired_cohort_seeds,
                "unit": "opportunity_family_on_predeclared_paired_cohort",
            },
            "runtime_control_source": _binding(runtime_control_path),
            "runtime": {
                "isaac_python": _binding(explicit_files["isaac_python"]),
                "e8g_runner": _binding(explicit_files["e8g_runner"]),
                "device": device,
                "city_lite_c3_runner_contract": city_lite_runner_contract,
                "candidate_discovery_runner": _binding(DISCOVERY),
                "forced_return_runner": _binding(FORCED),
                "paired_cohort_auditor": _binding(COHORT_AUDITOR),
                "dispatch_loader": _binding(LOADER),
                "dispatch_builder": _binding(Path(__file__).resolve()),
                "runner_cli_contract": runner_cli,
            },
            "checkpoints": {
                "descriptor_cell_ranker": _binding(explicit_files["descriptor_cell_ranker"]),
            },
            "candidate_sampling": candidate_policy(),
            "population_contract": {"uav_count": 8, "target_count": 32},
            "budget": {
                "candidate_discovery_policy_updates": 500,
                "forced_return_policy_updates": 500,
                "steps_per_update": 80,
                "runtime_period_updates": 24,
                "runtime_min_age_updates": 0,
                "runtime_max_decisions": 3,
                "runtime_agent_cooldown_decisions": 2,
                "control_response_max_updates": 5,
                "maximum_parallel_isaac_processes": 4,
                "maximum_parallel_per_block": 4,
                "maximum_retries_per_row": 0,
                "maximum_forced_actions_per_decision": 4,
            },
            "return_contract": {
                "name": C3_RETURN_WEIGHT_CONTRACT,
                "weights": asdict(C3_RETURN_WEIGHTS),
                "primary_metric": "auc_confirmed_u220",
                "primary_horizon_updates": EARLY_EFFICIENCY_HORIZON_UPDATES,
                "terminal_u500_policy": "hard_non_regression_only",
            },
            "runtime_control_contract": runtime_control,
            "jobs": [
                {
                    "job_id": job_id,
                    "layout_id": SCENE_ID,
                    "layout_split_role": "fresh_city_lite_paired_gate_not_gradient_or_development",
                    "within_city_lite_only": True,
                    "map_disjoint": False,
                    "base_seed": seed,
                    "paired_cohort_id": paired_cohort_id,
                    "scenario_cell_id": scenario_cell,
                    "geometry_owner": scenario_cell[:2],
                    "runtime_overlay": "T1_F4_F5",
                    "inputs": {
                        "public_manifest": dict(target_pair["public_manifest"]),
                        "hidden_manifest_evaluator_only": dict(target_pair["hidden_manifest_evaluator_only"]),
                    },
                    "output_dir": str(job_output),
                }
            ],
            "command_plan": command_plan,
            "execution_boundary": {
                "scene": SCENE_ID,
                "city_lite_only": True,
                "full_official_rivermark_claim": False,
                "replay_mode": "replay_from_episode_start",
                "snapshot_clone": False,
                "validation64_allowed": False,
                "blind128_allowed": False,
            },
            "permissions": {
                "command_only_preflight": True,
                "paired_block_rollout": False,
                "second_scenario_cell": False,
                "multi_seed_collection": False,
                "formal_collection": False,
                "c3_training": False,
                "c4": False,
                "c5": False,
                "validation64": False,
                "blind128": False,
            },
            "claim_boundary": "One fresh City-Lite GxT1 dispatch shard bound to a predeclared paired cohort. Construction grants no rollout, collection, C3 training, C4/C5, development selection, sealed-final-test, full-City, map-disjoint, or generalization claim.",
        }
        manifest["payload_sha256"] = _payload_sha256(manifest)
        _atomic_json(staging / manifest_name, manifest)
        receipt = {
            "schema": "md_qd_swarm_t32_city_lite_c3_paired_dispatch_receipt_v1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "dispatch": _binding(staging / manifest_name, final_path=final_manifest),
            "isaac_started": False,
            "long_rollout_started": False,
        }
        _atomic_json(staging / "dispatch_build_receipt.json", receipt)
        os.replace(staging, output_root)
        return validate(final_manifest)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def validate(path: Path) -> dict[str, Any]:
    path = _reject_path(path, "City-Lite dispatch", project_local=True)
    manifest = _read(path)
    if (
        manifest.get("schema") != SCHEMA
        or manifest.get("status") != "city_lite_paired_dispatch_constructed_permissions_closed"
        or manifest.get("scene_id") != SCENE_ID
        or str(manifest.get("payload_sha256") or "") != _payload_sha256(manifest)
        or dict(manifest.get("candidate_sampling") or {}) != candidate_policy()
        or dict(manifest.get("runtime_control_contract") or {}) != expected_runtime_control()
        or dict(dict(manifest.get("runtime") or {}).get("runner_cli_contract") or {}) != _runner_cli_contract()
    ):
        raise DispatchError("City-Lite dispatch schema, hash, scene, candidate, or controller contract failed")
    runtime = dict(manifest.get("runtime") or {})
    device = _cuda_device(str(runtime.get("device") or ""))
    runner_binding = dict(runtime.get("e8g_runner") or {})
    runner_path = Path(str(runner_binding.get("path") or ""))
    if dict(runtime.get("city_lite_c3_runner_contract") or {}) != _city_lite_c3_runner_contract(runner_path):
        raise DispatchError("City-Lite C3 Isaac runner parser contract drifted")
    bindings = [
        ("scene contract", manifest.get("scene_contract"), True),
        ("runtime admission", manifest.get("runtime_admission"), True),
        ("target adapter contract", manifest.get("target_adapter_contract"), True),
        ("seed allocation", manifest.get("seed_allocation"), True),
        ("runtime control source", manifest.get("runtime_control_source"), True),
        ("Isaac Python", runtime.get("isaac_python"), False),
        ("E8g runner", runtime.get("e8g_runner"), True),
        ("candidate discovery runner", runtime.get("candidate_discovery_runner"), True),
        ("forced return runner", runtime.get("forced_return_runner"), True),
        ("dispatch loader", runtime.get("dispatch_loader"), True),
        *[
            (f"checkpoint {label}", binding, True)
            for label, binding in dict(manifest.get("checkpoints") or {}).items()
        ],
    ]
    for label, binding, project_local in bindings:
        row = dict(binding or {})
        source = _reject_path(Path(str(row.get("path") or "")), label, project_local=project_local)
        if (
            not source.is_file()
            or str(row.get("sha256") or "") != _sha256(source)
            or int(row.get("size_bytes", -1)) != source.stat().st_size
        ):
            raise DispatchError(f"dispatch source binding drifted: {source}")
    # The builder and paired auditor are post-dispatch CPU-only provenance and
    # gate code.  They cannot alter a prepared Isaac command, controller,
    # scene, target, route, or action authorization.  Keep their immutable
    # recorded bindings in the manifest, but do not retire a live-compatible
    # action shard merely because a later static audit correction was made.
    # Live runners, the scene/target contract, and all execution inputs remain
    # fail-closed in ``bindings`` above.
    scene_path = Path(str(dict(manifest["scene_contract"])["path"]))
    admission_path = Path(str(dict(manifest["runtime_admission"])["path"]))
    target_path = Path(str(dict(manifest["target_adapter_contract"])["path"]))
    seed_path = Path(str(dict(manifest["seed_allocation"])["path"]))
    city_lite.validate_contract(scene_path)
    _validate_admission(admission_path, scene_path)
    jobs = [dict(row) for row in manifest.get("jobs") or []]
    if len(jobs) != 1:
        raise DispatchError("paired dispatch must contain exactly one job")
    job = jobs[0]
    seed = int(job.get("base_seed", -1))
    scenario = str(job.get("scenario_cell_id") or "")
    seed_allocation = _validate_seed_allocation(seed_path, seed)
    _validate_target_contract(
        target_path,
        scene_contract_path=scene_path,
        admission_path=admission_path,
        seed=seed,
        scenario_cell=scenario,
    )
    budget = dict(manifest.get("budget") or {})
    permissions = dict(manifest.get("permissions") or {})
    weights = dict(dict(manifest.get("return_contract") or {}).get("weights") or {})
    return_contract = dict(manifest.get("return_contract") or {})
    command = dict(manifest.get("command_plan") or {})
    expected_permissions = {
        "command_only_preflight": True,
        "paired_block_rollout": False,
        "second_scenario_cell": False,
        "multi_seed_collection": False,
        "formal_collection": False,
        "c3_training": False,
        "c4": False,
        "c5": False,
        "validation64": False,
        "blind128": False,
    }
    job_id = f"city_lite_v1_fresh_seed{seed}_{scenario.lower()}"
    job_output = _reject_path(Path(str(job.get("output_dir") or "")), "job output", project_local=True)
    expected_command = _command_plan(
        manifest_path=path,
        job_id=job_id,
        output=job_output,
        isaac_python=Path(str(dict(runtime["isaac_python"])["path"])),
        paired_cohort_id=str(seed_allocation["paired_cohort_id"]),
        paired_cohort_seeds=[int(value) for value in seed_allocation["paired_gate_seeds"]],
    )
    expected_cohort = {
        "schema": COHORT_SCHEMA,
        "cohort_id": str(seed_allocation["paired_cohort_id"]),
        "expected_seeds": [int(value) for value in seed_allocation["paired_gate_seeds"]],
        "unit": "opportunity_family_on_predeclared_paired_cohort",
    }
    if (
        job.get("layout_id") != SCENE_ID
        or job.get("within_city_lite_only") is not True
        or job.get("job_id") != job_id
        or seed in KNOWN_HISTORICAL_SEEDS
        or scenario not in {"G0T1", "G1T1"}
        or device != str(runtime.get("device") or "")
        or int(budget.get("candidate_discovery_policy_updates", -1)) != 500
        or int(budget.get("forced_return_policy_updates", -1)) != 500
        or int(budget.get("steps_per_update", -1)) != 80
        or int(budget.get("maximum_parallel_isaac_processes", -1)) != 4
        or int(budget.get("maximum_parallel_per_block", -1)) != 4
        or int(budget.get("maximum_retries_per_row", -1)) != 0
        or str(return_contract.get("name") or "") != C3_RETURN_WEIGHT_CONTRACT
        or weights != asdict(C3_RETURN_WEIGHTS)
        or return_contract.get("primary_metric") != "auc_confirmed_u220"
        or int(return_contract.get("primary_horizon_updates", -1)) != EARLY_EFFICIENCY_HORIZON_UPDATES
        or return_contract.get("terminal_u500_policy") != "hard_non_regression_only"
        or float(weights.get("qd_score", -1)) != 0.0
        or float(weights.get("duplicate_coverage", -1)) != 0.0
        or dict(manifest.get("paired_cohort") or {}) != expected_cohort
        or str(job.get("paired_cohort_id") or "") != expected_cohort["cohort_id"]
        or permissions != expected_permissions
        or command != expected_command
    ):
        raise DispatchError("paired dispatch execution, permission, budget, or return boundary failed")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build")
    build_parser.add_argument("--output-root", required=True, type=Path)
    build_parser.add_argument("--scene-contract", required=True, type=Path)
    build_parser.add_argument("--runtime-admission", required=True, type=Path)
    build_parser.add_argument("--target-contract", required=True, type=Path)
    build_parser.add_argument("--seed-allocation", required=True, type=Path)
    build_parser.add_argument("--runtime-control-contract", required=True, type=Path)
    build_parser.add_argument("--seed", required=True, type=int)
    build_parser.add_argument("--scenario-cell", required=True, choices=("G0T1", "G1T1"))
    build_parser.add_argument("--isaac-python", required=True, type=Path)
    build_parser.add_argument("--e8g-runner", required=True, type=Path)
    build_parser.add_argument("--descriptor-ranker", required=True, type=Path)
    build_parser.add_argument("--device", required=True)
    validate_parser = sub.add_parser("validate")
    validate_parser.add_argument("--dispatch", required=True, type=Path)
    authorize_parser = sub.add_parser("authorize-action")
    authorize_parser.add_argument("--output", required=True, type=Path)
    authorize_parser.add_argument("--dispatch", required=True, type=Path)
    authorize_parser.add_argument("--job-id", required=True)
    authorize_parser.add_argument("--action-kind", required=True, choices=sorted(ACTION_KINDS))
    authorize_parser.add_argument("--action-index", type=int, default=None)
    authorize_parser.add_argument("--action-output", required=True, type=Path)
    authorize_parser.add_argument("--physical-smoke", required=True, type=Path)
    authorize_parser.add_argument("--current-status", required=True, type=Path)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.command == "validate":
            payload = validate(args.dispatch)
        elif args.command == "authorize-action":
            payload = authorize_action(
                output_path=args.output,
                manifest_path=args.dispatch,
                job_id=args.job_id,
                action_kind=args.action_kind,
                action_index=args.action_index,
                action_output=args.action_output,
                physical_smoke_path=args.physical_smoke,
                current_status_path=args.current_status,
            )
        else:
            payload = build(
                output_root=args.output_root,
                scene_contract_path=args.scene_contract,
                admission_path=args.runtime_admission,
                target_contract_path=args.target_contract,
                seed_allocation_path=args.seed_allocation,
                runtime_control_path=args.runtime_control_contract,
                seed=args.seed,
                scenario_cell=args.scenario_cell,
                isaac_python=args.isaac_python,
                e8g_runner=args.e8g_runner,
                descriptor_ranker=args.descriptor_ranker,
                device=args.device,
            )
    except (DispatchError, city_lite.CityLiteError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps({"schema": payload.get("schema"), "status": payload.get("status"), "payload_sha256": payload.get("payload_sha256")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
