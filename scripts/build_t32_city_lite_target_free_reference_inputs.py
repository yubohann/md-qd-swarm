"""Build fresh, command-only target-free default references for C3 V5.

The output deliberately contains no hidden target coordinates and launches no
Isaac process.  A later, explicitly authorised four-process wave executes the
eight target-free defaults.  Their actual U0..U500 root traces become the only
visibility-exclusion reference accepted by the V5 target sampler.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in os.sys.path:
    os.sys.path.insert(0, str(ROOT / "scripts"))

import build_t32_city_lite_c3_paired_inputs as paired_inputs
import build_t32_city_lite_runtime_admission as admission
import derive_t32_rivermark_city_lite as city_lite
import supervise_t32_target_free_reference as supervision
import t32_city_lite_legal_free_space_targets as target_geometry


SCHEMA = "md_qd_swarm_t32_city_lite_target_free_reference_bundle_v1"
SEED_SCHEMA = "md_qd_swarm_t32_city_lite_target_free_reference_seed_allocation_v1"
PAIRED_COUNT, TRAIN_COUNT, DEVELOPMENT_COUNT, SEALED_COUNT = 8, 32, 8, 8
FORBIDDEN_TOKENS = (
    "r13", "r14", "v14", "cityslate", "resume", "restore", "continue_v14", "validation64", "blind128",
)


class ReferenceInputError(ValueError):
    pass


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path, *, final_path: Path | None = None) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise ReferenceInputError(f"missing source-bound input: {path}")
    return {"path": str((final_path or path).resolve()), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise ReferenceInputError(f"refusing to overwrite immutable artifact: {path}")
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
    if result.drive.upper() == "F:" or any(token in lowered for token in FORBIDDEN_TOKENS):
        raise ReferenceInputError(f"{label} contains a retired/sealed token: {result}")
    if project_local and not result.is_relative_to(ROOT.resolve()):
        raise ReferenceInputError(f"{label} must be project-local: {result}")
    return result


def _fresh_seeds(count: int, forbidden: set[int]) -> list[int]:
    values: list[int] = []
    while len(values) < count:
        candidate = 300000000 + secrets.randbelow(600000000)
        if candidate not in forbidden and candidate not in values:
            values.append(candidate)
    return values


def _runner_contract() -> dict[str, Any]:
    source = target_geometry.RUNNER.read_text(encoding="utf-8-sig")
    required = (
        "--city-lite-target-free-default-reference-mode",
        "--city-lite-scene-contract",
        "--public-manifest",
        "--hidden-manifest",
        "--policy-updates",
        "--disable-early-stop-on-all-confirmed",
        "target_free_default_reference_mode",
    )
    missing = [token for token in required if token not in source]
    if missing:
        raise ReferenceInputError(f"current runner lacks target-free reference contract: {missing}")
    return _binding(target_geometry.RUNNER)


def _reference_command(
    *,
    isaac_python: Path,
    scene_contract: Path,
    public_manifest: Path,
    hidden_manifest: Path,
    output_dir: Path,
    seed: int,
    policy_updates: int = 500,
) -> list[str]:
    if int(policy_updates) < 10 or int(policy_updates) > 500 or int(policy_updates) % 10 != 0:
        raise ReferenceInputError("target-free policy updates must be U10-aligned within U10...U500")
    command = [
        str(isaac_python), str(target_geometry.RUNNER),
        "--city-lite-target-free-default-reference-mode",
        "--city-lite-scene-contract", str(scene_contract),
        "--matrix-row-mode",
        "--live-method", "proposed_descriptor_conditioned_qd_rl",
        "--public-manifest", str(public_manifest),
        "--hidden-manifest", str(hidden_manifest),
        "--output-dir", str(output_dir),
        "--smoke-seed", str(seed),
        "--device", "cuda:0",
        "--policy-updates", str(int(policy_updates)),
        "--steps-per-update", "80",
        "--settle-steps", "80",
        "--telemetry-stride-updates", "1",
        "--low-level-controller", "legacy_hover_pd",
        "--reset-public-start-pose-after-sim-reset",
        "--disable-static-presentation-drone-collisions",
        "--enable-proposed-neutral-public-sweep-base",
        "--enable-public-cell-route-planner",
        "--coverage-curriculum-alpha", "1.0",
        "--actor-command-residual-gain-m", "0.0",
        "--enable-distance-aware-public-route-timeout",
        "--disable-early-stop-on-all-confirmed",
    ]
    lowered = "\n".join(command).replace("/", "\\").lower()
    if any(token in lowered for token in FORBIDDEN_TOKENS):
        raise ReferenceInputError("target-free reference command contains a retired/sealed token")
    if command.count("--city-lite-target-free-default-reference-mode") != 1:
        raise ReferenceInputError("target-free reference command mode is ambiguous")
    return command


def build(*, output_root: Path, scene_contract: Path, admission_stage: Path, isaac_python: Path) -> dict[str, Any]:
    output_root = _reject(output_root, "target-free reference output root")
    scene_contract = _reject(scene_contract, "City-Lite scene contract")
    admission_stage = _reject(admission_stage, "runtime admission stage")
    isaac_python = _reject(isaac_python, "Isaac Python", project_local=False)
    if output_root.exists():
        raise ReferenceInputError(f"target-free reference root already exists: {output_root}")
    if not isaac_python.is_file():
        raise ReferenceInputError(f"Isaac Python is missing: {isaac_python}")
    scene = city_lite.validate_contract(scene_contract)
    if scene.get("gate_status") != "pass_city_lite_static_construction":
        raise ReferenceInputError("current City-Lite static contract is not admitted")
    # The target-free run is itself the narrowly scoped new physical canary.
    # Recheck immutable admission facts but do not falsely require its old
    # runner hash after this route-observation-contract revision.
    paired_inputs._validate_admission(admission_stage, scene_contract)
    runner_binding = _runner_contract()
    geometry = admission._mission_geometry(scene)
    final_usd = Path(str(dict(dict(scene.get("outputs") or {}).get("final_combined_usd") or {}).get("path") or "")).resolve()
    forbidden = (
        set(admission.FORBIDDEN_RUNTIME_SEEDS)
        | set(paired_inputs.dispatch.KNOWN_HISTORICAL_SEEDS)
        | set(paired_inputs._prior_project_seeds())
    )
    allocation = _fresh_seeds(PAIRED_COUNT + TRAIN_COUNT + DEVELOPMENT_COUNT + SEALED_COUNT, forbidden)
    paired = allocation[:PAIRED_COUNT]
    train = allocation[PAIRED_COUNT:PAIRED_COUNT + TRAIN_COUNT]
    development = allocation[PAIRED_COUNT + TRAIN_COUNT:PAIRED_COUNT + TRAIN_COUNT + DEVELOPMENT_COUNT]
    sealed = allocation[-SEALED_COUNT:]
    cohort_id = f"city_lite_v5_target_free_reference_{secrets.token_hex(8)}"
    staging = output_root.parent / f".{output_root.name}.staging-{os.getpid()}"
    if staging.exists():
        raise ReferenceInputError(f"staging root already exists: {staging}")
    staging.mkdir(parents=True)
    try:
        references: list[dict[str, Any]] = []
        commands: list[dict[str, Any]] = []
        for seed in paired:
            directory = staging / "references" / f"seed{seed}"
            public_path = directory / "public_manifest.json"
            hidden_path = directory / "evaluator_hidden_manifest.json"
            public = {
                "schema": admission.PUBLIC_SCHEMA,
                "layout_id": city_lite.SCENE_ID,
                "geometry_owner": "TARGET_FREE_DEFAULT_REFERENCE",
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
                "geometry_owner": "TARGET_FREE_DEFAULT_REFERENCE",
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
            output_dir = output_root / "runs" / f"seed{seed}" / "target_free_default_reference"
            child_command = _reference_command(
                isaac_python=isaac_python,
                scene_contract=scene_contract,
                public_manifest=final_public,
                hidden_manifest=final_hidden,
                output_dir=output_dir,
                seed=seed,
            )
            supervisor_path = Path(supervision.__file__).resolve()
            supervisor_command = [
                str(isaac_python), str(supervisor_path),
                "--output-dir", str(output_dir),
                "--runner", str(target_geometry.RUNNER),
                "--runner-sha256", str(runner_binding["sha256"]),
                "--seed", str(seed),
                "--expected-policy-updates", "500",
                "--",
                *child_command,
            ]
            references.append(
                {
                    "base_seed": int(seed),
                    "public_manifest": _binding(public_path, final_path=final_public),
                    "hidden_manifest_evaluator_only": _binding(hidden_path, final_path=final_hidden),
                    "expected_gate_decision": str(output_dir / "gate_decision.json"),
                    "expected_status": str(output_dir / "live_run_status.json"),
                    "supervisor_command": supervisor_command,
                }
            )
            commands.append(
                {
                    "seed": int(seed),
                    "output_dir": str(output_dir),
                    "child_command": child_command,
                    "supervisor_command": supervisor_command,
                }
            )
        seed_path = staging / "seed_allocation.json"
        _atomic(seed_path, {
            "schema": SEED_SCHEMA,
            "allocation_version": "city_lite_c3_v5_target_free_reference_split_v1",
            "paired_cohort_id": cohort_id,
            "paired_gate_seeds": paired,
            "train_seeds": train,
            "development_seeds": development,
            "sealed_final_test_seeds": sealed,
            "consumed_or_historical_seeds": sorted(forbidden),
            "split_hash_sha256": _canonical({"paired": paired, "train": train, "development": development, "sealed": sealed}),
        })
        bundle = {
            "schema": SCHEMA,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "scene_id": city_lite.SCENE_ID,
            "scene_contract": _binding(scene_contract),
            "runtime_admission": _binding(admission_stage),
            "runner": runner_binding,
            "supervisor": _binding(Path(supervision.__file__)),
            "isaac_python": _binding(isaac_python),
            "runtime_device": "cuda:0",
            "seed_allocation": _binding(seed_path, final_path=output_root / seed_path.relative_to(staging)),
            "paired_cohort_id": cohort_id,
            "paired_gate_seeds": paired,
            "references": references,
            "command_only_plan": commands,
            "execution": {
                "mode": "target_free_default_reference",
                "policy_updates": 500,
                "interval_curve_updates": list(range(10, 501, 10)),
                "parallelism": 4,
                "wave_seeds": [paired[:4], paired[4:]],
                "retry": 0,
                "automatic_next_action": False,
                "reference_is_not_c3_baseline_label": True,
            },
            "permissions": {
                "input_construction": True,
                "target_free_reference_live": False,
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
            "claim_boundary": "Fresh City-Lite V5 target-free-default reference inputs only. It has no targets, no outcome label, no opportunity result, and releases neither C3 paired execution nor training.",
        }
        _atomic(staging / "target_free_reference_bundle.json", bundle)
        os.replace(staging, output_root)
        return json.loads((output_root / "target_free_reference_bundle.json").read_text(encoding="utf-8"))
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _canonical(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--scene-contract", required=True, type=Path)
    parser.add_argument("--runtime-admission-stage", required=True, type=Path)
    parser.add_argument("--isaac-python", required=True, type=Path)
    args = parser.parse_args()
    try:
        payload = build(
            output_root=args.output_root,
            scene_contract=args.scene_contract,
            admission_stage=args.runtime_admission_stage,
            isaac_python=args.isaac_python,
        )
    except (ReferenceInputError, OSError, TypeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps({"schema": payload["schema"], "paired_cohort_id": payload["paired_cohort_id"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
