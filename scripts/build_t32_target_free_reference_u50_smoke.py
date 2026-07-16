"""Build one fresh command-only U50 target-free reference physical smoke.

This is deliberately outside every paired cohort.  It validates the parent
supervision and short-horizon physical route contract before an expensive U500
target-free reference wave is launched.  It creates no targets and no C3
labels; the evaluator-only manifest is empty.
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

import build_t32_city_lite_c3_paired_inputs as paired_inputs
import build_t32_city_lite_runtime_admission as admission
import build_t32_city_lite_target_free_reference_inputs as reference_inputs
import derive_t32_rivermark_city_lite as city_lite
import supervise_t32_target_free_reference as supervision
import t32_city_lite_legal_free_space_targets as target_geometry


SCHEMA = "md_qd_swarm_t32_target_free_reference_u50_smoke_bundle_v1"
POLICY_UPDATES = 50


class U50SmokeInputError(ValueError):
    pass


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path, *, final_path: Path | None = None) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise U50SmokeInputError(f"missing source-bound input: {path}")
    return {
        "path": str((final_path or path).resolve()),
        "sha256": _sha(path),
        "size_bytes": path.stat().st_size,
    }


def _atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise U50SmokeInputError(f"refusing to overwrite immutable artifact: {path}")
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
    try:
        return reference_inputs._reject(path, label, project_local=project_local)
    except reference_inputs.ReferenceInputError as exc:
        raise U50SmokeInputError(str(exc)) from exc


def build(*, output_root: Path, scene_contract: Path, admission_stage: Path, isaac_python: Path) -> dict[str, Any]:
    output_root = _reject(output_root, "U50 target-free smoke output root")
    scene_contract = _reject(scene_contract, "City-Lite scene contract")
    admission_stage = _reject(admission_stage, "runtime admission stage")
    isaac_python = _reject(isaac_python, "Isaac Python", project_local=False)
    if output_root.exists():
        raise U50SmokeInputError(f"U50 target-free smoke root already exists: {output_root}")
    if not isaac_python.is_file():
        raise U50SmokeInputError(f"Isaac Python is missing: {isaac_python}")
    scene = city_lite.validate_contract(scene_contract)
    if scene.get("gate_status") != "pass_city_lite_static_construction":
        raise U50SmokeInputError("current City-Lite static contract is not admitted")
    paired_inputs._validate_admission(admission_stage, scene_contract)
    runner_binding = reference_inputs._runner_contract()
    geometry = admission._mission_geometry(scene)
    final_usd = Path(
        str(dict(dict(scene.get("outputs") or {}).get("final_combined_usd") or {}).get("path") or "")
    ).resolve()
    forbidden = (
        set(admission.FORBIDDEN_RUNTIME_SEEDS)
        | set(paired_inputs.dispatch.KNOWN_HISTORICAL_SEEDS)
        | set(paired_inputs._prior_project_seeds())
    )
    seed = reference_inputs._fresh_seeds(1, forbidden)[0]
    staging = output_root.parent / f".{output_root.name}.staging-{os.getpid()}"
    if staging.exists():
        raise U50SmokeInputError(f"U50 target-free smoke staging root already exists: {staging}")
    staging.mkdir(parents=True)
    try:
        public_path = staging / "public_manifest.json"
        hidden_path = staging / "evaluator_hidden_manifest.json"
        public = {
            "schema": admission.PUBLIC_SCHEMA,
            "layout_id": city_lite.SCENE_ID,
            "geometry_owner": "TARGET_FREE_DEFAULT_REFERENCE_U50_SMOKE",
            "base_seed": int(seed),
            "scene_contract_hash_sha256": _sha(scene_contract),
            "layout_hash": _sha(final_usd),
            "usd_path": str(final_usd),
            "agent_count": 8,
            "drone_starts": geometry["drone_starts"],
            "formal_scoring_volume_m": geometry["formal_scoring_volume_m"],
            "flight_envelope_m": geometry["flight_envelope_m"],
            "flight_command_envelope_m": geometry["flight_command_envelope_m"],
            "target_count": 0,
            "target_ids": [],
            "target_free_default_reference": True,
            "policy_may_load_this_file": True,
            "target_coordinates_available_to_policy": False,
            "hidden_outcome_available_to_policy": False,
        }
        hidden = {
            "schema": admission.HIDDEN_SCHEMA,
            "audit_only": True,
            "base_seed": int(seed),
            "geometry_owner": "TARGET_FREE_DEFAULT_REFERENCE_U50_SMOKE",
            "layout_hash": _sha(final_usd),
            "layout_id": city_lite.SCENE_ID,
            "policy_loadable": False,
            "target_free_default_reference": True,
            "targets": [],
        }
        _atomic(public_path, public)
        _atomic(hidden_path, hidden)
        final_public = output_root / public_path.relative_to(staging)
        final_hidden = output_root / hidden_path.relative_to(staging)
        output_dir = output_root / "run" / "target_free_default_reference_u50"
        child_command = reference_inputs._reference_command(
            isaac_python=isaac_python,
            scene_contract=scene_contract,
            public_manifest=final_public,
            hidden_manifest=final_hidden,
            output_dir=output_dir,
            seed=seed,
            policy_updates=POLICY_UPDATES,
        )
        supervisor = Path(supervision.__file__).resolve()
        supervisor_command = [
            str(isaac_python), str(supervisor),
            "--output-dir", str(output_dir),
            "--runner", str(target_geometry.RUNNER),
            "--runner-sha256", str(runner_binding["sha256"]),
            "--seed", str(seed),
            "--expected-policy-updates", str(POLICY_UPDATES),
            "--",
            *child_command,
        ]
        bundle = {
            "schema": SCHEMA,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "scene_id": city_lite.SCENE_ID,
            "scene_contract": _binding(scene_contract),
            "runtime_admission": _binding(admission_stage),
            "isaac_python": _binding(isaac_python),
            "runner": runner_binding,
            "supervisor": _binding(supervisor),
            "runtime_device": "cuda:0",
            "seed": int(seed),
            "public_manifest": _binding(public_path, final_path=final_public),
            "hidden_manifest_evaluator_only": _binding(hidden_path, final_path=final_hidden),
            "expected_gate_decision": str(output_dir / "gate_decision.json"),
            "expected_status": str(output_dir / "live_run_status.json"),
            "child_command": child_command,
            "supervisor_command": supervisor_command,
            "execution": {
                "mode": "target_free_default_reference_u50_smoke",
                "policy_updates": POLICY_UPDATES,
                "validated_curve_prefix_updates": list(range(10, POLICY_UPDATES + 1, 10)),
                "reported_curve_updates": list(range(10, 501, 10)),
                "parallelism": 1,
                "retry": 0,
                "not_a_paired_cohort": True,
            },
            "permissions": {
                "target_free_u50_physical_smoke": False,
                "target_generation": False,
                "paired_default": False,
                "opportunity": False,
                "collection": False,
                "c3_training": False,
                "c4": False,
                "c5": False,
                "validation": False,
                "sealed_final": False,
            },
            "claim_boundary": "Fresh target-free U50 City-Lite physical smoke only. It validates a short fixed-default trace and parent completion ownership; it has no targets, C3 label, paired comparison, training, RL, QD, validation, sealed-final, or full-City claim.",
        }
        _atomic(staging / "target_free_reference_u50_smoke_bundle.json", bundle)
        os.replace(staging, output_root)
        return json.loads((output_root / "target_free_reference_u50_smoke_bundle.json").read_text(encoding="utf-8"))
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--scene-contract", required=True, type=Path)
    parser.add_argument("--runtime-admission-stage", required=True, type=Path)
    parser.add_argument("--isaac-python", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = build(
            output_root=args.output_root,
            scene_contract=args.scene_contract,
            admission_stage=args.runtime_admission_stage,
            isaac_python=args.isaac_python,
        )
    except (U50SmokeInputError, OSError, TypeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps({"schema": result["schema"], "seed": result["seed"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
