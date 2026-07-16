"""Materialise V5 C3 paired target inputs from completed target-free traces.

This is the second half of the fast-fail pipeline:

1. target-free default references run first and record actual U0..U500 poses;
2. this CPU-only builder rejects every stale/incomplete reference and samples
   3-D legal free-space targets off the exact evaluator pose trace;
3. only then can the normal C3 dispatch builder construct candidate jobs.

No Isaac process is started here and no hidden target coordinate is made public.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in os.sys.path:
    os.sys.path.insert(0, str(ROOT / "scripts"))

import build_t32_city_lite_c3_dispatch as dispatch
import build_t32_city_lite_c3_paired_inputs as paired_inputs
import build_t32_city_lite_target_free_reference_inputs as reference_inputs
import derive_t32_rivermark_city_lite as city_lite
import t32_city_lite_legal_free_space_targets as target_geometry


SCHEMA = "md_qd_swarm_t32_city_lite_paired_input_bundle_v2"
TARGET_VERSION = "city_lite_c3_opportunity_visibility_targets_v5"


class V5InputError(ValueError):
    pass


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path, *, final_path: Path | None = None) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise V5InputError(f"missing source-bound input: {path}")
    return {"path": str((final_path or path).resolve()), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _same(binding: dict[str, Any], path: Path) -> bool:
    try:
        return dict(binding) == _binding(path)
    except (OSError, TypeError, ValueError, V5InputError):
        return False


def _read(path: Path, *, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise V5InputError(f"cannot read {label}: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise V5InputError(f"{label} is not a JSON object: {path}")
    return value


def _atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise V5InputError(f"refusing to overwrite immutable artifact: {path}")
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
    lowered = str(result).replace("/", "\\").lower()
    if result.drive.upper() == "F:" or any(token in lowered for token in reference_inputs.FORBIDDEN_TOKENS):
        raise V5InputError(f"{label} contains a retired/sealed token: {result}")
    if project_local and not result.is_relative_to(ROOT.resolve()):
        raise V5InputError(f"{label} must be project-local: {result}")
    return result


def _reference_bundle(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], Path, Path]:
    path = _reject(path, "target-free reference bundle")
    bundle = _read(path, label="target-free reference bundle")
    scene_binding = dict(bundle.get("scene_contract") or {})
    admission_binding = dict(bundle.get("runtime_admission") or {})
    seed_binding = dict(bundle.get("seed_allocation") or {})
    scene_path = Path(str(scene_binding.get("path") or "")).resolve()
    admission_path = Path(str(admission_binding.get("path") or "")).resolve()
    seed_path = Path(str(seed_binding.get("path") or "")).resolve()
    if (
        bundle.get("schema") != reference_inputs.SCHEMA
        or bundle.get("scene_id") != city_lite.SCENE_ID
        or not _same(scene_binding, scene_path)
        or not _same(admission_binding, admission_path)
        or not _same(seed_binding, seed_path)
        or dict(bundle.get("runner") or {}) != _binding(target_geometry.RUNNER)
        or dict(bundle.get("execution") or {}).get("policy_updates") != 500
        or dict(bundle.get("execution") or {}).get("parallelism") != 4
    ):
        raise V5InputError("target-free reference bundle is stale or source-incompatible")
    allocation = _read(seed_path, label="target-free reference allocation")
    paired = [int(value) for value in allocation.get("paired_gate_seeds") or []]
    references = [dict(row) for row in bundle.get("references") or []]
    if (
        allocation.get("schema") != reference_inputs.SEED_SCHEMA
        or len(paired) != dispatch.MIN_PAIRED_GATE_SEEDS
        or len(set(paired)) != len(paired)
        or len(references) != len(paired)
        or {int(row.get("base_seed", -1)) for row in references} != set(paired)
    ):
        raise V5InputError("target-free reference allocation is incomplete or not an eight-seed paired cohort")
    return bundle, references, allocation, scene_path, admission_path


def _reference_result(reference: dict[str, Any], *, seed: int) -> Path:
    gate_path = _reject(Path(str(reference.get("expected_gate_decision") or "")), "target-free gate decision")
    status_path = _reject(Path(str(reference.get("expected_status") or "")), "target-free completion status")
    gate, status = _read(gate_path, label="target-free gate decision"), _read(status_path, label="target-free completion status")
    curve = dict(gate.get("confirmed_return_curve") or {})
    expected_curve = {f"U{index}" for index in range(10, 501, 10)}
    trace = dict(gate.get("target_free_default_reference_trace") or {})
    fixed_default = dict(gate.get("fixed_default_route_execution") or {})
    if (
        gate.get("gate_status") != "matrix_row_complete"
        or gate.get("live_run_state") != "process_exit_ready"
        or gate.get("hidden_leakage") is not False
        or gate.get("city_lite_execution_mode") != "target_free_default_reference"
        or gate.get("target_free_default_reference_mode") is not True
        or int(gate.get("policy_update_count", -1)) != 500
        or set(curve) != expected_curve
        or any(float(value) != 0.0 for value in curve.values())
        or status.get("live_run_state") != "process_exit_ready"
        or fixed_default.get("execution_complete") is not True
        or int(fixed_default.get("candidate_action_decision_count", -1)) != 0
        or fixed_default.get("authority") != "fixed_public_default_bound_before_discovery"
        or int(trace.get("base_seed", -1)) != int(seed)
        or trace.get("schema") != target_geometry.ACTUAL_TRACE_SCHEMA
        or trace.get("target_free_reference") is not True
        or trace.get("trace_complete") is not True
    ):
        raise V5InputError(f"target-free reference execution is incomplete for seed {seed}")
    return gate_path


def build(*, output_root: Path, reference_bundle: Path, runtime_control_contract: Path) -> dict[str, Any]:
    output_root = _reject(output_root, "V5 paired input output root")
    reference_bundle = _reject(reference_bundle, "target-free reference bundle")
    runtime_control_contract = _reject(runtime_control_contract, "runtime-control contract")
    if output_root.exists():
        raise V5InputError(f"V5 paired input root already exists: {output_root}")
    bundle, references, reference_allocation, scene_path, admission_path = _reference_bundle(reference_bundle)
    scene = city_lite.validate_contract(scene_path)
    if scene.get("gate_status") != "pass_city_lite_static_construction":
        raise V5InputError("City-Lite static contract is not admitted")
    paired_inputs._validate_admission(admission_path, scene_path)
    runtime_control = _read(runtime_control_contract, label="runtime-control contract")
    if runtime_control != dispatch.expected_runtime_control():
        raise V5InputError("runtime-control contract drifted")
    geometry = paired_inputs.admission._mission_geometry(scene)
    final_usd = Path(str(dict(dict(scene.get("outputs") or {}).get("final_combined_usd") or {}).get("path") or "")).resolve()
    checkpoint_paths = paired_inputs._checkpoint_contract()
    reference_by_seed = {int(row["base_seed"]): row for row in references}
    paired = [int(value) for value in reference_allocation.get("paired_gate_seeds") or []]
    staging = output_root.parent / f".{output_root.name}.staging-{os.getpid()}"
    if staging.exists():
        raise V5InputError(f"staging root already exists: {staging}")
    staging.mkdir(parents=True)
    try:
        pairs: list[dict[str, Any]] = []
        for base_seed in paired:
            reference_path = _reference_result(reference_by_seed[base_seed], seed=base_seed)
            for cell in ("G0T1", "G1T1"):
                owner = cell[:2]
                generator_seed = base_seed if owner == "G0" else base_seed ^ 0x5A5A5A5A
                targets, target_audit = target_geometry.generate(
                    seed=generator_seed,
                    final_usd=final_usd,
                    geometry=geometry,
                    profile=owner,
                    actual_default_reference_result=reference_path,
                    reference_base_seed=base_seed,
                )
                if not target_geometry.audit_is_current(
                    target_audit,
                    final_usd=final_usd,
                    profile=owner,
                    actual_default_reference_result=reference_path,
                ):
                    raise V5InputError(f"V5 target audit is not current for seed {base_seed}/{cell}")
                directory = staging / "targets" / f"seed{base_seed}" / cell.lower()
                public_path = directory / "public_manifest.json"
                hidden_path = directory / "evaluator_hidden_manifest.json"
                audit_path = directory / "target_geometry_audit.json"
                public = {
                    "schema": paired_inputs.admission.PUBLIC_SCHEMA,
                    "layout_id": city_lite.SCENE_ID,
                    "geometry_owner": owner,
                    "base_seed": base_seed,
                    "scene_contract_hash_sha256": _sha(scene_path),
                    "layout_hash": _sha(final_usd),
                    "usd_path": str(final_usd),
                    "agent_count": 8,
                    "drone_starts": geometry["drone_starts"],
                    "formal_scoring_volume_m": geometry["formal_scoring_volume_m"],
                    "flight_envelope_m": geometry["flight_envelope_m"],
                    "flight_command_envelope_m": geometry["flight_command_envelope_m"],
                    "target_count": 32,
                    "target_ids": [row["target_id"] for row in targets],
                    "policy_may_load_this_file": True,
                    "target_coordinates_available_to_policy": False,
                    "hidden_outcome_available_to_policy": False,
                    "target_generation": target_geometry.ACTUAL_TRACE_VERSION,
                    "target_geometry_contract": str(dict(target_audit["profile"]).get("target_geometry_contract")),
                }
                hidden = {
                    "schema": paired_inputs.admission.HIDDEN_SCHEMA,
                    "audit_only": True,
                    "base_seed": base_seed,
                    "geometry_owner": owner,
                    "layout_hash": _sha(final_usd),
                    "layout_id": city_lite.SCENE_ID,
                    "policy_loadable": False,
                    "targets": targets,
                }
                _atomic(public_path, public)
                _atomic(hidden_path, hidden)
                _atomic(audit_path, target_audit)
                final_public = output_root / public_path.relative_to(staging)
                final_hidden = output_root / hidden_path.relative_to(staging)
                final_audit = output_root / audit_path.relative_to(staging)
                pairs.append(
                    {
                        "base_seed": base_seed,
                        "scenario_cell_id": cell,
                        "geometry_owner": owner,
                        "layout_id": city_lite.SCENE_ID,
                        "actual_default_reference_result": _binding(reference_path),
                        "geometry_contract": {
                            "static_usd_hash": _sha(final_usd),
                            "target_geometry_contract": public["target_geometry_contract"],
                            "target_coordinate_order_sha256": hashlib.sha256(json.dumps(targets, sort_keys=True).encode("utf-8")).hexdigest(),
                            "target_geometry_audit_sha256": hashlib.sha256(json.dumps(target_audit, sort_keys=True).encode("utf-8")).hexdigest(),
                            "actual_default_reference_result_sha256": _sha(reference_path),
                        },
                        "public_manifest": _binding(public_path, final_path=final_public),
                        "hidden_manifest_evaluator_only": _binding(hidden_path, final_path=final_hidden),
                        "target_geometry_audit": _binding(audit_path, final_path=final_audit),
                    }
                )
        seed_path = staging / "seed_allocation.json"
        _atomic(seed_path, {
            "schema": dispatch.SEED_SCHEMA,
            "allocation_version": "city_lite_c3_v5_actual_default_trace_split_v1",
            "paired_cohort_id": str(bundle["paired_cohort_id"]),
            "c3_protocol": dict(dispatch.EARLY_EFFICIENCY_PROTOCOL),
            "paired_gate_seeds": paired,
            "train_seeds": list(reference_allocation.get("train_seeds") or []),
            "development_seeds": list(reference_allocation.get("development_seeds") or []),
            "sealed_final_test_seeds": list(reference_allocation.get("sealed_final_test_seeds") or []),
            "consumed_or_historical_seeds": list(reference_allocation.get("consumed_or_historical_seeds") or []),
            "split_hash_sha256": str(reference_allocation.get("split_hash_sha256") or ""),
        })
        target_path = staging / "target_adapter_contract.json"
        _atomic(target_path, {
            "schema": dispatch.TARGET_SCHEMA,
            "scene_id": city_lite.SCENE_ID,
            "target_version": TARGET_VERSION,
            "scene_contract": _binding(scene_path),
            "runtime_admission": _binding(admission_path),
            "target_free_reference_bundle": _binding(reference_bundle),
            "pairs": pairs,
        })
        checkpoint_path = staging / "checkpoint_contract.json"
        _atomic(checkpoint_path, {
            "schema": "md_qd_swarm_t32_city_lite_c3_checkpoint_contract_v1",
            "bindings": {key: _binding(value) for key, value in checkpoint_paths.items()},
        })
        command_plan: list[dict[str, Any]] = []
        isaac_python = Path(str(dict(bundle.get("isaac_python") or {}).get("path") or "")).resolve()
        if not _same(dict(bundle.get("isaac_python") or {}), isaac_python):
            raise V5InputError("reference bundle Isaac Python binding drifted")
        for cell in ("G0T1", "G1T1"):
            for seed in paired:
                root = output_root / "dispatches" / f"seed{seed}" / cell.lower()
                command = [
                    str(isaac_python), str(dispatch.__file__), "build",
                    "--output-root", str(root),
                    "--scene-contract", str(scene_path),
                    "--runtime-admission", str(admission_path),
                    "--target-contract", str(output_root / target_path.relative_to(staging)),
                    "--seed-allocation", str(output_root / seed_path.relative_to(staging)),
                    "--runtime-control-contract", str(runtime_control_contract),
                    "--seed", str(seed), "--scenario-cell", cell,
                    "--isaac-python", str(isaac_python),
                    "--e8g-runner", str(dispatch.E8G_DEFAULT),
                    "--descriptor-ranker", str(checkpoint_paths["descriptor_cell_ranker"]),
                    "--device", str(bundle.get("runtime_device") or "cuda:0"),
                ]
                dispatch.build_parser().parse_args(command[2:])
                command_plan.append({"seed": seed, "scenario_cell": cell, "command": command, "output_root": str(root)})
        payload = {
            "schema": SCHEMA,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "scene_id": city_lite.SCENE_ID,
            "source_target_free_reference_bundle": _binding(reference_bundle),
            "scene_contract": _binding(scene_path),
            "runtime_admission": _binding(admission_path),
            "runtime_control_contract": _binding(runtime_control_contract),
            "seed_allocation": _binding(seed_path, final_path=output_root / seed_path.relative_to(staging)),
            "target_adapter_contract": _binding(target_path, final_path=output_root / target_path.relative_to(staging)),
            "checkpoint_contract": _binding(checkpoint_path, final_path=output_root / checkpoint_path.relative_to(staging)),
            "paired_cohort_id": str(bundle["paired_cohort_id"]),
            "paired_gate_seeds": paired,
            "command_only_dispatch_plan": command_plan,
            "c3_protocol": dict(dispatch.EARLY_EFFICIENCY_PROTOCOL),
            "permissions": {
                "input_construction": True, "dispatch_construction": True,
                "paired_live_action": False, "collection": False, "c3_training": False,
                "c4": False, "c5": False, "validation": False, "sealed_final": False,
            },
            "claim_boundary": "Fresh City-Lite V5 target input construction. Every target is 3-D legal-free-space stratified and excludes only a source-bound target-free actual-default U500 pose trace. No paired C3 action, training, RL, QD, validation, sealed-final, or full-City claim is released.",
        }
        _atomic(staging / "paired_input_bundle.json", payload)
        os.replace(staging, output_root)
        return _read(output_root / "paired_input_bundle.json", label="V5 paired input bundle")
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--target-free-reference-bundle", required=True, type=Path)
    parser.add_argument("--runtime-control-contract", required=True, type=Path)
    args = parser.parse_args()
    try:
        payload = build(
            output_root=args.output_root,
            reference_bundle=args.target_free_reference_bundle,
            runtime_control_contract=args.runtime_control_contract,
        )
    except (V5InputError, OSError, TypeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps({"schema": payload["schema"], "paired_cohort_id": payload["paired_cohort_id"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
