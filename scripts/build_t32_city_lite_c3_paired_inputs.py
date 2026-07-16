"""Generate fresh, source-bound City-Lite C3 paired-gate inputs.

No historical manifest, seed, or command line is consumed.  This program makes
the split, public/evaluator-hidden target pairs, scenario geometry contracts,
runtime-control contract, checkpoint bindings, and command-only dispatch plan
from current source and explicit admission/scene inputs.  It never starts Isaac.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import tempfile
from typing import Any

import build_t32_city_lite_c3_dispatch as dispatch
import build_t32_city_lite_runtime_admission as admission
import build_t32_city_lite_same_contract_physical_smoke as physical_smoke
import derive_t32_rivermark_city_lite as city_lite


ROOT = Path(__file__).resolve().parents[1]
SCENE_ID = city_lite.SCENE_ID
SCHEMA = "md_qd_swarm_t32_city_lite_paired_input_bundle_v1"
TARGET_SCHEMA = dispatch.TARGET_SCHEMA
SEED_SCHEMA = dispatch.SEED_SCHEMA
FORBIDDEN_TOKENS = ("r13", "r14", "v14", "cityslate", "resume", "restore", "continue_v14", "validation64", "blind128")
PAIRED_COUNT, TRAIN_COUNT, DEVELOPMENT_COUNT, SEALED_COUNT = 8, 32, 8, 8


class InputError(ValueError):
    pass


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path, *, final_path: Path | None = None) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise InputError(f"missing source-bound input: {path}")
    return {"path": str((final_path or path).resolve()), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _read(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InputError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise InputError(f"expected JSON object: {path}")
    return value


def _atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise InputError(f"refusing to overwrite immutable artifact: {path}")
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _reject(path: Path | str, label: str, *, project_local: bool = True) -> Path:
    result = Path(path).resolve()
    text = str(result).replace("/", "\\").lower()
    if result.drive.upper() == "F:" or any(token in text for token in FORBIDDEN_TOKENS):
        raise InputError(f"{label} contains a retired/sealed token: {result}")
    if project_local and not result.is_relative_to(ROOT.resolve()):
        raise InputError(f"{label} must be project-local: {result}")
    return result


def _fresh_seeds(count: int, forbidden: set[int]) -> list[int]:
    values: list[int] = []
    while len(values) < count:
        candidate = 300000000 + secrets.randbelow(600000000)
        if candidate not in forbidden and candidate not in values:
            values.append(candidate)
    return values


def _prior_project_seeds() -> set[int]:
    """Retire every previously allocated or runtime-addressed seed.

    This deliberately errs on the side of retiring a seed.  It prevents a
    metric-calibration pilot, cancelled shard, admission run, smoke run, or
    earlier paired split from being repackaged as fresh evidence.
    """

    values: set[int] = set()
    allocation_fields = (
        "paired_gate_seeds",
        "train_seeds",
        "development_seeds",
        "sealed_final_test_seeds",
        "consumed_or_historical_seeds",
    )
    for path in (ROOT / "debug").glob("**/seed_allocation.json"):
        try:
            payload = _read(path)
        except InputError:
            continue
        for field in allocation_fields:
            for value in payload.get(field) or []:
                try:
                    values.add(int(value))
                except (TypeError, ValueError):
                    continue
    seed_directory = re.compile(r"^seed([0-9]{6,10})$", re.IGNORECASE)
    for path in (ROOT / "debug").glob("**/*"):
        if not path.is_dir():
            continue
        match = seed_directory.fullmatch(path.name)
        if match:
            values.add(int(match.group(1)))
    return values


def _validate_admission(stage_path: Path, scene_path: Path) -> tuple[dict[str, Any], int]:
    stage = _read(stage_path)
    manifest = dict(stage.get("bindings") or {}).get("manifest") or {}
    manifest_path = Path(str(dict(manifest).get("path") or "")).resolve()
    required = {
        "scene_load", "zero_unresolved_references", "collision", "lidar_visibility", "target_legality",
        "route_execution", "safety", "runtime_stability", "single_isaac_process",
    }
    if (
        stage.get("schema") != admission.ADMISSION_SCHEMA
        or stage.get("scene_id") != SCENE_ID
        or stage.get("gate_status") != "pass_city_lite_runtime_admission"
        or set(dict(stage.get("checks") or {})) != required
        or not all(dict(stage.get("checks") or {}).values())
        or stage.get("hidden_leakage") is not False
        or not manifest_path.is_file()
    ):
        raise InputError("passed City-Lite runtime admission is required")
    try:
        payload = admission.validate(manifest_path)
    except admission.AdmissionError as exc:
        # Admission establishes the original City-Lite runtime baseline.  A
        # later route-only revision changes the runner hash by design; the
        # current same-contract physical smoke, not an obsolete admission
        # runner hash, is the source-bound prerequisite for a new action.
        # Accept only this narrow drift after the admission's immutable stage
        # evidence and scene binding have been rechecked.  Any other stale
        # parser, scene, target, command, or admission condition remains
        # fail-closed.
        message = str(exc)
        if not message.startswith("runtime admission runner binding drifted:"):
            raise InputError(f"runtime admission is not current source-compatible: {exc}") from exc
        payload = admission._read_json(manifest_path)
        runtime = dict(payload.get("runtime") or {})
        immutable_admission = (
            payload.get("schema") == admission.SCHEMA
            and payload.get("status") == "city_lite_runtime_admission_constructed_command_only"
            and payload.get("scene_id") == SCENE_ID
            and payload.get("runtime_mode") == "fixed_public_default_without_historical_actor"
            and str(payload.get("payload_sha256") or "") == admission._payload_sha256(payload)
            and dict(stage.get("bindings") or {}).get("manifest") == _binding(manifest_path)
            and int(runtime.get("seed", -1)) >= 0
            and int(runtime.get("retry", -1)) == 0
            and int(runtime.get("parallelism", -1)) == 1
            and int(runtime.get("worker_count", -1)) == 1
            and str(runtime.get("scenario_cell_id") or "") == "G0T1"
            and isinstance(runtime.get("runner"), dict)
        )
        if not immutable_admission:
            raise InputError("runtime admission fallback facts are incomplete") from exc
    if dict(payload.get("scene_contract") or {}) != _binding(scene_path):
        raise InputError("runtime admission scene binding drifted")
    seed = int(dict(payload.get("runtime") or {}).get("seed", -1))
    if seed in admission.KNOWN_HISTORICAL_SEEDS:
        raise InputError("runtime admission uses a historical seed")
    return payload, seed


def _checkpoint_contract() -> dict[str, Path]:
    """Bind only the two current C3 inputs, without reviving legacy live gates.

    C1b is retained as a source-bound warm start for selector training.  It is
    deliberately not passed into C3 collection: the collection runner is the
    fixed public controller plus the public descriptor ranker, not the old
    full-City actor or E8G gate.
    """

    paths = {
        "c1b_warm_start": ROOT / "paper_notes" / "t32_descriptor_candidate_actor_c1b_actoroff_fixedslate_balanced_g1t1_h384_e60_b16_20260711" / "t32_descriptor_candidate_actor.pt",
        "descriptor_cell_ranker": ROOT / "paper_notes" / "t32_descriptor_cell_ranker_density_sar_u120_soft12_pool128_formal448_v2b_train256_h512_e20_b128_20260708" / "t32_descriptor_cell_ranker.pt",
    }
    for label, path in paths.items():
        _reject(path, label)
        if not path.is_file():
            raise InputError(f"current required checkpoint input is missing: {path}")
    return paths


def _targets(*, seed: int, owner: str, geometry: dict[str, Any], final_usd: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    # G0/G1 deliberately exclude direct sensor visibility from the
    # source-bound fixed-default planned sensor tube while retaining a
    # non-default public sensor witness.  They remain evaluator-only and never
    # consume an opportunity return, candidate score, or target outcome.
    generator_seed = seed if owner == "G0" else seed ^ 0x5A5A5A5A
    rows, audit = admission._hidden_targets(seed=generator_seed, final_usd=final_usd, geometry=geometry, profile=owner)
    if len(rows) != 32 or len({tuple(row["xyz_m"]) for row in rows}) != 32:
        raise InputError("target geometry generation is not unique")
    if str(dict(audit.get("profile") or {}).get("target_geometry_contract") or "") != f"city_lite_{owner.lower()}_opportunity_visibility_pressure_v4":
        raise InputError("target geometry profile binding drifted")
    return rows, audit


def _validate_physical_smoke_stage(stage_path: Path, scene_path: Path) -> tuple[dict[str, Any], Path, str, int]:
    """Return the exact runtime-control source proven by the physical smoke.

    The paired bundle must reference this file directly.  Re-emitting identical
    JSON in a new directory makes a path binding meaningless and used to cause
    a false contract mismatch after a valid smoke.
    """

    stage_path = _reject(stage_path, "same-contract physical-smoke stage")
    stage = _read(stage_path)
    manifest_binding = dict(dict(stage.get("bindings") or {}).get("manifest") or {})
    manifest_path = Path(str(manifest_binding.get("path") or "")).resolve()
    if not manifest_path.is_file() or manifest_binding != _binding(manifest_path):
        raise InputError("physical-smoke stage manifest binding is missing or drifted")
    try:
        manifest = physical_smoke.validate(manifest_path)
    except physical_smoke.PhysicalSmokeError as exc:
        raise InputError(f"physical-smoke manifest is not current-source valid: {exc}") from exc
    required_checks = set(dispatch.PHYSICAL_SMOKE_CHECKS)
    if (
        stage.get("schema") != dispatch.PHYSICAL_SMOKE_SCHEMA
        or stage.get("scene_id") != SCENE_ID
        or stage.get("gate_status") != "pass_city_lite_same_contract_physical_smoke"
        or set(dict(stage.get("checks") or {})) != required_checks
        or not all(dict(stage.get("checks") or {}).values())
        or stage.get("hidden_leakage") is not False
        or stage.get("parallel_block_authorized") is not True
        or dict(stage.get("resource_usage") or {}) != dispatch.PARALLEL_RESOURCE_CONTRACT
        or dict(stage.get("same_contract") or {}) != dict(manifest.get("same_contract") or {})
        or dict(manifest.get("scene_contract") or {}) != _binding(scene_path)
    ):
        raise InputError("passed same-contract physical smoke is required before paired inputs")
    control_binding = dict(manifest.get("runtime_control_source") or {})
    control_path = Path(str(control_binding.get("path") or "")).resolve()
    if control_binding != _binding(control_path) or _read(control_path) != dispatch.expected_runtime_control():
        raise InputError("physical-smoke runtime-control source is missing or drifted")
    device = dispatch._cuda_device(str(dict(manifest.get("runtime") or {}).get("device") or ""))
    if dict(manifest.get("same_contract") or {}).get("device") != device:
        raise InputError("physical-smoke GPU binding is incomplete or drifted")
    seed = int(dict(manifest.get("runtime") or {}).get("seed", -1))
    if seed < 0:
        raise InputError("physical-smoke seed is missing")
    return stage, control_path, device, seed


def build(
    *,
    output_root: Path,
    scene_contract: Path,
    admission_stage: Path,
    physical_smoke_stage: Path,
    isaac_python: Path,
) -> dict[str, Any]:
    output_root = _reject(output_root, "paired input output root")
    scene_contract = _reject(scene_contract, "scene contract")
    admission_stage = _reject(admission_stage, "runtime admission stage")
    physical_smoke_stage = _reject(physical_smoke_stage, "same-contract physical-smoke stage")
    isaac_python = _reject(isaac_python, "Isaac Python", project_local=False)
    if output_root.exists():
        raise InputError(f"paired input root already exists: {output_root}")
    scene = city_lite.validate_contract(scene_contract)
    if scene.get("gate_status") != "pass_city_lite_static_construction":
        raise InputError("current City-Lite static contract is not admitted")
    # Validate the current-source physical prerequisite before allowing the
    # narrowly scoped historical-admission runner-hash fallback below.
    _, runtime_control_path, device, physical_smoke_seed = _validate_physical_smoke_stage(
        physical_smoke_stage, scene_contract
    )
    _, admission_seed = _validate_admission(admission_stage, scene_contract)
    geometry = admission._mission_geometry(scene)
    checkpoints = _checkpoint_contract()
    forbidden = (
        set(admission.FORBIDDEN_RUNTIME_SEEDS)
        | set(dispatch.KNOWN_HISTORICAL_SEEDS)
        | set(physical_smoke._consumed_smoke_seeds())
        | _prior_project_seeds()
        | {admission_seed, physical_smoke_seed}
    )
    allocation = _fresh_seeds(PAIRED_COUNT + TRAIN_COUNT + DEVELOPMENT_COUNT + SEALED_COUNT, forbidden)
    paired, train, development, sealed = (
        allocation[:PAIRED_COUNT],
        allocation[PAIRED_COUNT:PAIRED_COUNT + TRAIN_COUNT],
        allocation[PAIRED_COUNT + TRAIN_COUNT:PAIRED_COUNT + TRAIN_COUNT + DEVELOPMENT_COUNT],
        allocation[-SEALED_COUNT:],
    )
    cohort_id = f"city_lite_paired_cohort_{secrets.token_hex(8)}"
    staging = output_root.parent / f".{output_root.name}.staging-{os.getpid()}"
    if staging.exists():
        raise InputError(f"staging root already exists: {staging}")
    staging.mkdir(parents=True)
    try:
        final_usd = Path(str(dict(dict(scene.get("outputs") or {}).get("final_combined_usd") or {}).get("path") or "")).resolve()
        pairs: list[dict[str, Any]] = []
        for seed in allocation:
            for cell in ("G0T1", "G1T1"):
                owner = cell[:2]
                targets, target_audit = _targets(seed=seed, owner=owner, geometry=geometry, final_usd=final_usd)
                directory = staging / "targets" / f"seed{seed}" / cell.lower()
                public_path = directory / "public_manifest.json"
                hidden_path = directory / "evaluator_hidden_manifest.json"
                target_audit_path = directory / "target_geometry_audit.json"
                target_ids = [row["target_id"] for row in targets]
                public = {
                    "schema": admission.PUBLIC_SCHEMA, "layout_id": SCENE_ID, "geometry_owner": owner,
                    "base_seed": seed, "scene_contract_hash_sha256": _sha(scene_contract), "layout_hash": _sha(final_usd),
                    "usd_path": str(final_usd), "agent_count": 8, "drone_starts": geometry["drone_starts"],
                    "formal_scoring_volume_m": geometry["formal_scoring_volume_m"], "flight_envelope_m": geometry["flight_envelope_m"],
                    "flight_command_envelope_m": geometry["flight_command_envelope_m"], "target_count": 32,
                    "target_ids": target_ids, "policy_may_load_this_file": True,
                    "target_coordinates_available_to_policy": False, "hidden_outcome_available_to_policy": False,
                    "target_generation": admission.target_geometry.VERSION,
                    "target_geometry_contract": str(dict(target_audit["profile"]).get("target_geometry_contract")),
                }
                hidden = {
                    "schema": admission.HIDDEN_SCHEMA, "audit_only": True, "base_seed": seed, "geometry_owner": owner,
                    "layout_hash": _sha(final_usd), "layout_id": SCENE_ID, "policy_loadable": False, "targets": targets,
                }
                _atomic(public_path, public)
                _atomic(hidden_path, hidden)
                _atomic(target_audit_path, target_audit)
                pairs.append({
                    "base_seed": seed, "scenario_cell_id": cell, "geometry_owner": owner, "layout_id": SCENE_ID,
                    "geometry_contract": {
                        "static_usd_hash": _sha(final_usd), "target_geometry_contract": public["target_geometry_contract"],
                        "target_coordinate_order_sha256": hashlib.sha256(json.dumps(targets, sort_keys=True).encode("utf-8")).hexdigest(),
                        "target_geometry_audit_sha256": hashlib.sha256(json.dumps(target_audit, sort_keys=True).encode("utf-8")).hexdigest(),
                    },
                    "public_manifest": _binding(public_path, final_path=output_root / public_path.relative_to(staging)),
                    "hidden_manifest_evaluator_only": _binding(hidden_path, final_path=output_root / hidden_path.relative_to(staging)),
                    "target_geometry_audit": _binding(target_audit_path, final_path=output_root / target_audit_path.relative_to(staging)),
                })
        seed_path = staging / "seed_allocation.json"
        _atomic(seed_path, {
            "schema": SEED_SCHEMA, "allocation_version": "city_lite_c3_early_efficiency_u220_split_v1", "paired_cohort_id": cohort_id,
            "c3_protocol": dict(dispatch.EARLY_EFFICIENCY_PROTOCOL),
            "paired_gate_seeds": paired, "train_seeds": train, "development_seeds": development,
            "sealed_final_test_seeds": sealed, "consumed_or_historical_seeds": sorted(forbidden),
            "split_hash_sha256": hashlib.sha256(json.dumps({"paired": paired, "train": train, "development": development, "sealed": sealed}, sort_keys=True).encode("utf-8")).hexdigest(),
        })
        target_path = staging / "target_adapter_contract.json"
        _atomic(target_path, {
            "schema": TARGET_SCHEMA, "scene_id": SCENE_ID, "target_version": "city_lite_c3_opportunity_visibility_targets_v4",
            "scene_contract": _binding(scene_contract), "runtime_admission": _binding(admission_stage), "pairs": pairs,
        })
        checkpoint_path = staging / "checkpoint_contract.json"
        _atomic(checkpoint_path, {"schema": "md_qd_swarm_t32_city_lite_c3_checkpoint_contract_v1", "bindings": {key: _binding(value) for key, value in checkpoints.items()}})
        command_plan: list[dict[str, Any]] = []
        for cell in ("G0T1", "G1T1"):
            for seed in paired:
                root = output_root / "dispatches" / f"seed{seed}" / cell.lower()
                command = [str(isaac_python), str(dispatch.__file__), "build", "--output-root", str(root), "--scene-contract", str(scene_contract), "--runtime-admission", str(admission_stage), "--target-contract", str(output_root / target_path.relative_to(staging)), "--seed-allocation", str(output_root / seed_path.relative_to(staging)), "--runtime-control-contract", str(runtime_control_path), "--seed", str(seed), "--scenario-cell", cell, "--isaac-python", str(isaac_python), "--e8g-runner", str(dispatch.E8G_DEFAULT), "--descriptor-ranker", str(checkpoints["descriptor_cell_ranker"]), "--device", device]
                dispatch.build_parser().parse_args(command[2:])
                command_plan.append({"seed": seed, "scenario_cell": cell, "command": command, "output_root": str(root)})
        bundle = {
            "schema": SCHEMA, "created_utc": datetime.now(timezone.utc).isoformat(), "scene_id": SCENE_ID,
            "scene_contract": _binding(scene_contract), "runtime_admission": _binding(admission_stage),
            "physical_smoke_stage": _binding(physical_smoke_stage),
            "seed_allocation": _binding(seed_path, final_path=output_root / seed_path.relative_to(staging)),
            "target_adapter_contract": _binding(target_path, final_path=output_root / target_path.relative_to(staging)),
            "runtime_control_contract": _binding(runtime_control_path),
            "runtime_device": device,
            "checkpoint_contract": _binding(checkpoint_path, final_path=output_root / checkpoint_path.relative_to(staging)),
            "paired_cohort_id": cohort_id, "paired_gate_seeds": paired, "command_only_dispatch_plan": command_plan,
            "c3_protocol": dict(dispatch.EARLY_EFFICIENCY_PROTOCOL),
            "permissions": {"input_construction": True, "dispatch_construction": True, "paired_live_action": False, "collection": False, "c3_training": False, "c4": False, "c5": False, "validation": False, "sealed_final": False},
            "claim_boundary": "Fresh City-Lite C3 early-efficiency paired-input construction. AUC-confirmed through U220 is the only headroom primary; confirmed@U500 remains a hard non-regression constraint. No paired dispatch has been built, no paired Isaac process has started, and no opportunity, collection, selector, RL, QD, validation, sealed-final, or full-City claim is released.",
        }
        _atomic(staging / "paired_input_bundle.json", bundle)
        os.replace(staging, output_root)
        return _read(output_root / "paired_input_bundle.json")
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--scene-contract", required=True, type=Path)
    parser.add_argument("--runtime-admission-stage", required=True, type=Path)
    parser.add_argument("--physical-smoke-stage", required=True, type=Path)
    parser.add_argument("--isaac-python", required=True, type=Path)
    args = parser.parse_args()
    try:
        payload = build(output_root=args.output_root, scene_contract=args.scene_contract, admission_stage=args.runtime_admission_stage, physical_smoke_stage=args.physical_smoke_stage, isaac_python=args.isaac_python)
    except (InputError, OSError, TypeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps({"schema": payload["schema"], "paired_cohort_id": payload["paired_cohort_id"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
