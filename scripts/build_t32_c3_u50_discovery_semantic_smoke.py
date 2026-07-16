"""Build one fresh U50 target-bearing CandidateSet semantic smoke.

This is deliberately not a paired C3 row.  It uses the same fresh seed's
parent-supervised target-free U50 trajectory to exclude default direct sensor
discoveries through U50, then exercises discovery's CandidateSet and route
lineage contract.  The target condition is a U50-prefix semantic fixture, not
the formal per-seed U500 V6 target contract and cannot become a C3 label.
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
import supervise_t32_target_free_reference as supervision
import t32_city_lite_legal_free_space_targets as target_geometry


SCHEMA = "md_qd_swarm_t32_c3_u50_discovery_semantic_smoke_bundle_v1"
POLICY_UPDATES = 50


class U50DiscoveryInputError(ValueError):
    pass


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path, *, final_path: Path | None = None) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise U50DiscoveryInputError(f"missing source-bound input: {path}")
    return {
        "path": str((final_path or path).resolve()),
        "sha256": _sha(path),
        "size_bytes": path.stat().st_size,
    }


def _same(binding: object, path: Path) -> bool:
    try:
        return dict(binding or {}) == _binding(path)
    except (OSError, TypeError, ValueError, U50DiscoveryInputError):
        return False


def _read(path: Path, *, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise U50DiscoveryInputError(f"cannot read {label}: {path}") from exc
    if not isinstance(value, dict):
        raise U50DiscoveryInputError(f"{label} must be a JSON object: {path}")
    return value


def _atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise U50DiscoveryInputError(f"refusing to overwrite immutable artifact: {path}")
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
        raise U50DiscoveryInputError(str(exc)) from exc


def _candidate_command(
    *,
    isaac_python: Path,
    scene_contract: Path,
    public_manifest: Path,
    hidden_manifest: Path,
    output_dir: Path,
    seed: int,
    descriptor_ranker: Path,
) -> list[str]:
    control = dispatch.expected_runtime_control()
    phase0 = dict(control["phase0_parameters"])
    return [
        str(isaac_python), str(target_geometry.RUNNER),
        "--city-lite-c3-candidate-mode",
        "--city-lite-scene-contract", str(scene_contract),
        "--matrix-row-mode",
        "--live-method", "proposed_descriptor_conditioned_qd_rl",
        "--public-manifest", str(public_manifest),
        "--hidden-manifest", str(hidden_manifest),
        "--output-dir", str(output_dir),
        "--smoke-seed", str(seed),
        "--device", "cuda:0",
        "--policy-updates", str(POLICY_UPDATES),
        "--steps-per-update", "80",
        "--settle-steps", "80",
        "--telemetry-stride-updates", "1",
        "--low-level-controller", str(control["low_level_controller"]),
        "--actor-command-residual-gain-m", "0.0",
        "--phase0-base-thrust-per-rotor-n", str(phase0["base_thrust_per_rotor_n"]),
        "--phase0-horizontal-max-speed-m-s", str(phase0["horizontal_max_speed_m_s"]),
        "--phase0-horizontal-position-to-velocity-gain", str(phase0["horizontal_position_to_velocity_gain"]),
        "--phase0-horizontal-velocity-gain", str(phase0["horizontal_velocity_gain"]),
        "--phase0-max-tilt-rad", str(phase0["max_tilt_rad"]),
        "--reset-public-start-pose-after-sim-reset",
        "--disable-static-presentation-drone-collisions",
        "--enable-proposed-neutral-public-sweep-base",
        "--enable-public-cell-route-planner",
        "--enable-t32-candidate-action-actor-route-starts",
        "--t32-candidate-action-selector", "actor_off",
        "--t32-candidate-action-runtime-selector", "actor_off",
        "--enable-t32-candidate-action-actor-post-confirm",
        "--t32-candidate-action-post-confirm-selector", "actor_off",
        "--t32-candidate-action-post-confirm-missing-actor-policy", "fail_closed",
        "--enable-t32-candidate-action-actor-runtime-retask",
        "--t32-candidate-action-runtime-period-updates", "24",
        "--t32-candidate-action-runtime-min-age-updates", "0",
        "--t32-candidate-action-runtime-age-source", "route_chain",
        "--t32-candidate-action-runtime-max-decisions", "3",
        "--t32-candidate-action-runtime-agent-cooldown-decisions", "2",
        "--t32-candidate-action-control-response-max-updates", "5",
        "--t32-descriptor-cell-ranker-checkpoint", str(descriptor_ranker),
        "--t32-candidate-action-top-k-per-source", "8",
        "--t32-candidate-action-max-candidates", "128",
        "--t32-candidate-action-ranker-top-k-per-agent", "16",
    ]


def build(*, output_root: Path, target_free_bundle: Path) -> dict[str, Any]:
    output_root = _reject(output_root, "U50 discovery semantic-smoke output root")
    target_free_bundle = _reject(target_free_bundle, "U50 target-free source bundle")
    if output_root.exists():
        raise U50DiscoveryInputError(f"U50 discovery semantic-smoke root already exists: {output_root}")
    reference = _read(target_free_bundle, label="U50 target-free source bundle")
    if reference.get("schema") != "md_qd_swarm_t32_target_free_reference_u50_smoke_bundle_v1":
        raise U50DiscoveryInputError("source bundle is not the U50 target-free smoke contract")
    scene_path = _reject(Path(str(dict(reference.get("scene_contract") or {}).get("path") or "")), "scene contract")
    admission_path = _reject(Path(str(dict(reference.get("runtime_admission") or {}).get("path") or "")), "runtime admission")
    isaac_python = _reject(Path(str(dict(reference.get("isaac_python") or {}).get("path") or "")), "Isaac Python", project_local=False)
    gate_path = _reject(Path(str(reference.get("expected_gate_decision") or "")), "U50 target-free gate")
    status_path = _reject(Path(str(reference.get("expected_status") or "")), "U50 target-free status")
    seed = int(reference.get("seed", -1))
    if (
        seed < 0
        or not _same(reference.get("scene_contract"), scene_path)
        or not _same(reference.get("runtime_admission"), admission_path)
        or not _same(reference.get("isaac_python"), isaac_python)
        or dict(reference.get("runner") or {}) != _binding(target_geometry.RUNNER)
        or dict(reference.get("supervisor") or {}) != _binding(Path(supervision.__file__))
        or int(dict(reference.get("execution") or {}).get("policy_updates", -1)) != POLICY_UPDATES
    ):
        raise U50DiscoveryInputError("U50 target-free source bindings are stale or incomplete")
    gate, status = _read(gate_path, label="U50 target-free gate"), _read(status_path, label="U50 target-free status")
    if not all(
        supervision.completed_reference_checks(
            gate=gate,
            status=status,
            expected_seed=seed,
            expected_policy_updates=POLICY_UPDATES,
            runner_path=target_geometry.RUNNER,
        ).values()
    ):
        raise U50DiscoveryInputError("U50 target-free source is not durably complete")
    scene = city_lite.validate_contract(scene_path)
    if scene.get("gate_status") != "pass_city_lite_static_construction":
        raise U50DiscoveryInputError("City-Lite static contract is not admitted")
    paired_inputs._validate_admission(admission_path, scene_path)
    geometry = paired_inputs.admission._mission_geometry(scene)
    final_usd = Path(str(dict(dict(scene.get("outputs") or {}).get("final_combined_usd") or {}).get("path") or "")).resolve()
    checkpoints = paired_inputs._checkpoint_contract()
    staging = output_root.parent / f".{output_root.name}.staging-{os.getpid()}"
    if staging.exists():
        raise U50DiscoveryInputError(f"U50 discovery semantic-smoke staging root already exists: {staging}")
    staging.mkdir(parents=True)
    try:
        targets, target_audit = target_geometry.generate(
            seed=seed,
            final_usd=final_usd,
            geometry=geometry,
            profile="G0",
            actual_default_reference_result=gate_path,
            reference_base_seed=seed,
            actual_default_reference_policy_updates=POLICY_UPDATES,
        )
        expected_generation = f"{target_geometry.ACTUAL_TRACE_VERSION}_u{POLICY_UPDATES}_semantic_smoke"
        prefix_contract = dict(target_audit.get("actual_default_reference_trace") or {})
        if (
            len(targets) != 32
            or target_audit.get("target_generation") != expected_generation
            or int(prefix_contract.get("policy_update_count", -1)) != POLICY_UPDATES
            or target_audit.get("actual_default_trace_direct_detection_exclusion_passed") is not True
            or int(target_audit.get("actual_default_trace_direct_detection_count", -1)) != 0
            or target_audit.get("all_targets_have_nondefault_public_sensor_visibility_witness") is not True
            or target_audit.get("actual_default_trace_semantic_smoke_prefix_updates") != POLICY_UPDATES
        ):
            raise U50DiscoveryInputError("U50 prefix target contract is incomplete")
        public_path = staging / "public_manifest.json"
        hidden_path = staging / "evaluator_hidden_manifest.json"
        audit_path = staging / "target_geometry_audit.json"
        public = {
            "schema": paired_inputs.admission.PUBLIC_SCHEMA,
            "layout_id": city_lite.SCENE_ID,
            "geometry_owner": "G0",
            "base_seed": seed,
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
            "target_generation": expected_generation,
            "target_geometry_contract": "city_lite_g0_opportunity_visibility_pressure_v6_u50_semantic_smoke",
        }
        hidden = {
            "schema": paired_inputs.admission.HIDDEN_SCHEMA,
            "audit_only": True,
            "base_seed": seed,
            "geometry_owner": "G0",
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
        run_output = output_root / "run" / "candidate_discovery_u50"
        command = _candidate_command(
            isaac_python=isaac_python,
            scene_contract=scene_path,
            public_manifest=final_public,
            hidden_manifest=final_hidden,
            output_dir=run_output,
            seed=seed,
            descriptor_ranker=checkpoints["descriptor_cell_ranker"],
        )
        bundle = {
            "schema": SCHEMA,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "scene_id": city_lite.SCENE_ID,
            "seed": seed,
            "source_target_free_u50_bundle": _binding(target_free_bundle),
            "source_target_free_gate": _binding(gate_path),
            "scene_contract": _binding(scene_path),
            "runtime_admission": _binding(admission_path),
            "isaac_python": _binding(isaac_python),
            "runner": _binding(target_geometry.RUNNER),
            "target_sampler": _binding(Path(target_geometry.__file__)),
            "candidate_discovery_parent": _binding(ROOT / "scripts" / "run_t32_c3_candidate_discovery.py"),
            "descriptor_ranker": _binding(checkpoints["descriptor_cell_ranker"]),
            "public_manifest": _binding(public_path, final_path=final_public),
            "hidden_manifest_evaluator_only": _binding(hidden_path, final_path=final_hidden),
            "target_geometry_audit": _binding(audit_path, final_path=final_audit),
            "candidate_sampling": dispatch.candidate_policy(),
            "child_command": command,
            "expected_gate_decision": str(run_output / "gate_decision.json"),
            "expected_status": str(run_output / "live_run_status.json"),
            "execution": {
                "mode": "u50_candidate_discovery_semantic_smoke",
                "policy_updates": POLICY_UPDATES,
                "validated_curve_prefix_updates": list(range(10, POLICY_UPDATES + 1, 10)),
                "reported_curve_updates": list(range(10, 501, 10)),
                "parallelism": 1,
                "retry": 0,
                "not_a_paired_cohort": True,
            },
            "permissions": {
                "u50_discovery_semantic_smoke": False,
                "paired_default": False,
                "opportunity": False,
                "collection": False,
                "c3_training": False,
                "c4": False,
                "c5": False,
                "validation": False,
                "sealed_final": False,
            },
            "claim_boundary": "Fresh U50 target-bearing discovery semantic smoke only. It validates U50-prefix target exclusion, durable completion, CandidateSet/source/route bindings and an honest U10...U500 incomplete curve. It is not a U500 V6 target contract, C3 label, paired comparison, collection, training, RL, QD, validation, sealed-final or full-City evidence.",
        }
        _atomic(staging / "u50_discovery_semantic_smoke_bundle.json", bundle)
        os.replace(staging, output_root)
        return _read(output_root / "u50_discovery_semantic_smoke_bundle.json", label="built U50 semantic-smoke bundle")
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--target-free-bundle", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = build(output_root=args.output_root, target_free_bundle=args.target_free_bundle)
    except (U50DiscoveryInputError, OSError, TypeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps({"schema": result["schema"], "seed": result["seed"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
