#!/usr/bin/env python3
"""Construct one fresh, isolated City-Lite forced-diffusion semantic canary.

This builder never launches Isaac.  It creates exactly one G0T1 public/hidden
target pair, reserves its seed permanently, and emits only a command-only
dispatch build for discovery → default → diffusion.  It cannot produce a
paired cohort, descriptor action, F9 action, collection, or training input.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tempfile
from typing import Any

import build_t32_city_lite_c3_forced_diffusion_canary_dispatch as canary_dispatch
import build_t32_city_lite_c3_paired_inputs as paired_inputs
import build_t32_city_lite_runtime_admission as admission
import build_t32_city_lite_same_contract_physical_smoke as physical_smoke
import derive_t32_rivermark_city_lite as city_lite


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
STATUS = PLAN / "CURRENT_STATUS.json"
SCHEMA = "md_qd_swarm_t32_city_lite_forced_diffusion_canary_input_bundle_v1"
SCENE_ID = city_lite.SCENE_ID
ACTIVE_RECORD = "c3_route_regret_same_contract_physical_smoke_20260716"
ACTIVE_STATUS = "route_regret_source_revision_and_same_contract_physical_smoke_passed_canary_builder_pending"
TIMEOUT_RECORD = "c3_route_regret_canary_discovery_timeout_quarantined_20260716"
TIMEOUT_STATUS = "isolated_canary_discovery_partial_quarantined_fresh_canary_builder_open"
PREFLIGHT_RECORD = "c3_route_regret_recovery_diffusion_preflight_contract_failure_20260716"
PREFLIGHT_STATUS = "recovery_diffusion_preflight_contract_failure_fresh_canary_builder_open"
FORBIDDEN_PATH_TOKENS = frozenset({
    *canary_dispatch.paired.FORBIDDEN_PATH_TOKENS,
    *canary_dispatch.paired.FORBIDDEN_VERSION_TOKENS,
    "v14", "validation64", "blind128",
})


class CanaryInputError(ValueError):
    """Raised when a canary input would violate the current C3 authority."""


def _read(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CanaryInputError(f"cannot read JSON: {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise CanaryInputError(f"expected JSON object: {path}")
    return payload


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path, *, final_path: Path | None = None) -> dict[str, Any]:
    path = path.resolve()
    return {
        "path": str((final_path or path).resolve()),
        "sha256": _sha(path),
        "size_bytes": path.stat().st_size,
    }


def _atomic(path: Path, payload: dict[str, Any]) -> None:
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


def _resolve_project(path_text: str, label: str) -> Path:
    path = Path(path_text)
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    try:
        path.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise CanaryInputError(f"{label} must be project-local") from exc
    if not path.is_file():
        raise CanaryInputError(f"{label} is missing: {path}")
    return path


def _fresh_seed(forbidden: set[int]) -> int:
    while True:
        seed = 300000000 + secrets.randbelow(600000000)
        if seed not in forbidden:
            return seed


def _reexec_without_foreign_pxr_dll_root(*, isaac_python: Path) -> int | None:
    """Restart this CPU builder with a PATH safe for Isaac's OpenUSD DLLs."""

    if os.name != "nt" or os.environ.get("MD_QD_SWARM_C3_PXR_PATH_CLEAN") == "1":
        return None
    entries = os.environ.get("PATH", "").split(os.pathsep)
    clean_entries = [
        entry for entry in entries
        if entry and "\\inkscape\\" not in entry.replace("/", "\\").lower()
    ]
    if len(clean_entries) == len(entries):
        return None
    # ``pxr._tf`` consults the process DLL search path that is initialized at
    # interpreter startup.  Changing os.environ inside this process is too
    # late: the recorded C3 build still loaded Inkscape's Python 3.12 DLLs.
    # Re-exec the same parser/source with only that unrelated application root
    # stripped.  This starts no SimulationApp or Isaac/Kit runtime.
    child_env = dict(os.environ)
    child_env["PATH"] = os.pathsep.join(clean_entries)
    child_env["MD_QD_SWARM_C3_PXR_PATH_CLEAN"] = "1"
    interpreter = isaac_python.resolve()
    if not interpreter.is_file():
        raise CanaryInputError("Isaac Python is missing")
    return subprocess.run(
        [str(interpreter), str(Path(__file__).resolve()), *sys.argv[1:]],
        cwd=str(ROOT),
        env=child_env,
        check=False,
    ).returncode


def _validate_current_authority(*, physical_stage: Path) -> tuple[dict[str, Any], Path]:
    status = _read(STATUS)
    active = dict(status.get("active_c3_execution") or {})
    physical = dict(active.get("same_contract_physical_smoke") or {})
    permissions = dict(active.get("permissions") or {})
    revision = dict(status.get(ACTIVE_RECORD) or {})
    revision_permissions = dict(revision.get("permissions") or {})
    timeout_revision = dict(status.get(TIMEOUT_RECORD) or {})
    timeout_permissions = dict(timeout_revision.get("permissions") or {})
    preflight_revision = dict(status.get(PREFLIGHT_RECORD) or {})
    preflight_permissions = dict(preflight_revision.get("permissions") or {})
    bound_stage = _resolve_project(str(physical.get("path") or ""), "current physical-smoke stage")
    if (
        (active.get("record"), active.get("status")) not in {
            (ACTIVE_RECORD, ACTIVE_STATUS),
            (TIMEOUT_RECORD, TIMEOUT_STATUS),
            (PREFLIGHT_RECORD, PREFLIGHT_STATUS),
        }
        or physical_stage.resolve() != bound_stage
        or str(physical.get("sha256") or "") != _sha(physical_stage)
        or int(physical.get("seed", -1)) != 467248984
        or (
            (
                active.get("record") == ACTIVE_RECORD
                and (
                    revision.get("status") != "pass_generic_same_contract_physical_smoke_isolated_forced_diffusion_canary_builder_pending"
                    or revision_permissions.get("isolated_forced_diffusion_canary_builder") is not True
                    or revision_permissions.get("targeted_forced_diffusion_canary") is not False
                )
            )
            or (
                active.get("record") == TIMEOUT_RECORD
                and (
                    timeout_revision.get("status") != "isolated_canary_discovery_partial_quarantined_fresh_canary_builder_open"
                    or timeout_permissions.get("fresh_canary_builder") is not True
                    or timeout_permissions.get("targeted_forced_diffusion_canary") is not False
                    or timeout_revision.get("seed_reuse_allowed") is not False
                )
            )
            or (
                active.get("record") == PREFLIGHT_RECORD
                and (
                    preflight_revision.get("status")
                    != "source_bound_command_only_failure_fresh_canary_builder_open"
                    or preflight_permissions.get("fresh_canary_builder") is not True
                    or preflight_permissions.get("targeted_forced_diffusion_canary") is not False
                    or preflight_revision.get("seed_reuse_allowed") is not False
                )
            )
        )
        or any(permissions.get(key) is not False for key in (
            "g0_live", "g1_live", "collection", "c3_training", "c4", "c5",
            "validation", "sealed_final", "blind",
        ))
    ):
        raise CanaryInputError("CURRENT_STATUS does not authorize only the isolated canary builder")
    return status, bound_stage


def build(
    *,
    output_root: Path,
    scene_contract: Path,
    runtime_admission_stage: Path,
    physical_smoke_stage: Path,
    isaac_python: Path,
) -> dict[str, Any]:
    output_root = _resolve_output(output_root)
    scene_contract = _resolve_project(str(scene_contract), "scene contract")
    runtime_admission_stage = _resolve_project(str(runtime_admission_stage), "runtime admission stage")
    physical_smoke_stage = _resolve_project(str(physical_smoke_stage), "physical-smoke stage")
    isaac_python = Path(isaac_python).resolve()
    if not isaac_python.is_file():
        raise CanaryInputError("Isaac Python is missing")
    _validate_current_authority(physical_stage=physical_smoke_stage)
    scene = city_lite.validate_contract(scene_contract)
    _, runtime_control_path, device, smoke_seed = paired_inputs._validate_physical_smoke_stage(
        physical_smoke_stage, scene_contract
    )
    _, admission_seed = paired_inputs._validate_admission(runtime_admission_stage, scene_contract)
    checkpoints = paired_inputs._checkpoint_contract()
    forbidden = (
        set(admission.FORBIDDEN_RUNTIME_SEEDS)
        | set(canary_dispatch.paired.KNOWN_HISTORICAL_SEEDS)
        | set(physical_smoke._consumed_smoke_seeds())
        | paired_inputs._prior_project_seeds()
        | {admission_seed, smoke_seed}
    )
    seed = _fresh_seed(forbidden)
    canary_id = f"city_lite_forced_diffusion_canary_{secrets.token_hex(8)}"
    staging = output_root.parent / f".{output_root.name}.staging-{os.getpid()}"
    if staging.exists():
        raise CanaryInputError("canary staging root already exists")
    staging.mkdir(parents=True)
    try:
        final_usd = Path(
            str(dict(dict(scene.get("outputs") or {}).get("final_combined_usd") or {}).get("path") or "")
        ).resolve()
        geometry = admission._mission_geometry(scene)
        targets, target_audit = paired_inputs._targets(
            seed=seed, owner="G0", geometry=geometry, final_usd=final_usd
        )
        target_dir = staging / "targets" / f"seed{seed}" / "g0t1"
        public_path = target_dir / "public_manifest.json"
        hidden_path = target_dir / "evaluator_hidden_manifest.json"
        audit_path = target_dir / "target_geometry_audit.json"
        target_ids = [row["target_id"] for row in targets]
        _atomic(public_path, {
            "schema": admission.PUBLIC_SCHEMA,
            "layout_id": SCENE_ID,
            "geometry_owner": "G0",
            "base_seed": seed,
            "scene_contract_hash_sha256": _sha(scene_contract),
            "layout_hash": _sha(final_usd),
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
        })
        _atomic(hidden_path, {
            "schema": admission.HIDDEN_SCHEMA,
            "audit_only": True,
            "base_seed": seed,
            "geometry_owner": "G0",
            "layout_hash": _sha(final_usd),
            "layout_id": SCENE_ID,
            "policy_loadable": False,
            "targets": targets,
        })
        _atomic(audit_path, target_audit)
        allocation_path = staging / "seed_allocation.json"
        _atomic(allocation_path, {
            "schema": canary_dispatch.SEED_SCHEMA,
            "allocation_version": "city_lite_c3_forced_diffusion_canary_v1",
            "canary_id": canary_id,
            "canary_seed": seed,
            "formal_paired_cohort": False,
            "consumed_or_historical_seeds": sorted(forbidden),
            "exclusion_policy": "all historical, admission, smoke, canary, partial and allocated project seeds are excluded",
        })
        target_contract_path = staging / "target_adapter_contract.json"
        _atomic(target_contract_path, {
            "schema": canary_dispatch.paired.TARGET_SCHEMA,
            "scene_id": SCENE_ID,
            "target_version": "city_lite_c3_opportunity_visibility_targets_v4",
            "scene_contract": _binding(scene_contract),
            "runtime_admission": _binding(runtime_admission_stage),
            "pairs": [{
                "base_seed": seed,
                "scenario_cell_id": "G0T1",
                "geometry_owner": "G0",
                "layout_id": SCENE_ID,
                "geometry_contract": {
                    "static_usd_hash": _sha(final_usd),
                    "target_geometry_contract": str(dict(target_audit["profile"]).get("target_geometry_contract")),
                    "target_coordinate_order_sha256": hashlib.sha256(
                        json.dumps(targets, sort_keys=True).encode("utf-8")
                    ).hexdigest(),
                    "target_geometry_audit_sha256": hashlib.sha256(
                        json.dumps(target_audit, sort_keys=True).encode("utf-8")
                    ).hexdigest(),
                },
                "public_manifest": _binding(
                    public_path, final_path=output_root / public_path.relative_to(staging)
                ),
                "hidden_manifest_evaluator_only": _binding(
                    hidden_path, final_path=output_root / hidden_path.relative_to(staging)
                ),
                "target_geometry_audit": _binding(
                    audit_path, final_path=output_root / audit_path.relative_to(staging)
                ),
            }],
        })
        checkpoint_path = staging / "checkpoint_contract.json"
        _atomic(checkpoint_path, {
            "schema": "md_qd_swarm_t32_city_lite_c3_forced_diffusion_canary_checkpoint_contract_v1",
            "bindings": {name: _binding(path) for name, path in checkpoints.items()},
        })
        dispatch_root = output_root / "dispatch"
        command = [
            str(isaac_python), str(canary_dispatch.__file__), "build",
            "--output-root", str(dispatch_root),
            "--scene-contract", str(scene_contract),
            "--runtime-admission", str(runtime_admission_stage),
            "--target-contract", str(output_root / target_contract_path.relative_to(staging)),
            "--seed-allocation", str(output_root / allocation_path.relative_to(staging)),
            "--runtime-control-contract", str(runtime_control_path),
            "--seed", str(seed),
            "--scenario-cell", "G0T1",
            "--isaac-python", str(isaac_python),
            "--e8g-runner", str(canary_dispatch.paired.E8G_DEFAULT),
            "--descriptor-ranker", str(checkpoints["descriptor_cell_ranker"]),
            "--device", device,
        ]
        canary_dispatch.build_parser().parse_args(command[2:])
        bundle = {
            "schema": SCHEMA,
            "created_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
            "scene_id": SCENE_ID,
            "canary_id": canary_id,
            "canary_seed": seed,
            "scenario_cell_id": "G0T1",
            "scene_contract": _binding(scene_contract),
            "runtime_admission": _binding(runtime_admission_stage),
            "physical_smoke_stage": _binding(physical_smoke_stage),
            "seed_allocation": _binding(
                allocation_path, final_path=output_root / allocation_path.relative_to(staging)
            ),
            "target_adapter_contract": _binding(
                target_contract_path, final_path=output_root / target_contract_path.relative_to(staging)
            ),
            "runtime_control_contract": _binding(runtime_control_path),
            "runtime_device": device,
            "checkpoint_contract": _binding(
                checkpoint_path, final_path=output_root / checkpoint_path.relative_to(staging)
            ),
            "command_only_dispatch_build": command,
            "dispatch_root": str(dispatch_root),
            "permissions": {
                "input_construction": True,
                "dispatch_construction": True,
                "targeted_forced_diffusion_canary": False,
                "paired_cohort": False,
                "descriptor": False,
                "f9": False,
                "g1": False,
                "collection": False,
                "c3_training": False,
                "c4": False,
                "c5": False,
                "validation": False,
                "sealed_final": False,
                "blind": False,
            },
            "claim_boundary": "Fresh isolated City-Lite canary construction only. No Isaac process, paired-family evidence, selector data, collection, training, C4/C5, validation, sealed-final or full-City claim is released.",
        }
        _atomic(staging / "forced_diffusion_canary_input_bundle.json", bundle)
        os.replace(staging, output_root)
        return _read(output_root / "forced_diffusion_canary_input_bundle.json")
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _resolve_output(path: Path) -> Path:
    path = path.resolve()
    try:
        path.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise CanaryInputError("canary output root must be project-local") from exc
    if path.exists():
        raise CanaryInputError("canary output root must be new")
    if path.drive.upper() == "F:" or any(token in str(path).lower() for token in FORBIDDEN_PATH_TOKENS):
        raise CanaryInputError("canary output root contains a forbidden historical token")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--scene-contract", required=True, type=Path)
    parser.add_argument("--runtime-admission-stage", required=True, type=Path)
    parser.add_argument("--physical-smoke-stage", required=True, type=Path)
    parser.add_argument("--isaac-python", required=True, type=Path)
    args = parser.parse_args()
    reexec_returncode = _reexec_without_foreign_pxr_dll_root(isaac_python=args.isaac_python)
    if reexec_returncode is not None:
        return reexec_returncode
    try:
        payload = build(
            output_root=args.output_root, scene_contract=args.scene_contract,
            runtime_admission_stage=args.runtime_admission_stage,
            physical_smoke_stage=args.physical_smoke_stage, isaac_python=args.isaac_python,
        )
    except (CanaryInputError, ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps({"schema": payload["schema"], "canary_id": payload["canary_id"], "seed": payload["canary_seed"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
