"""Build and run one U150 target contract excluding the full default trace.

This is a bounded diagnostic task, explicitly named ``off-default-U150``. It
uses a fresh target-free U150 fixed-default trace to place legal 3-D targets
outside that trace, then runs one target-bearing candidate discovery.  The
policy receives only the public manifest; target coordinates remain evaluator
only.  No result from this entry point is a formal C3 gate or training datum.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for path in (ROOT, SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import build_t32_c3_u50_discovery_semantic_smoke as u50_command  # noqa: E402
import build_t32_city_lite_c3_paired_inputs as paired_inputs  # noqa: E402
import build_t32_city_lite_runtime_admission as admission  # noqa: E402
import derive_t32_rivermark_city_lite as city_lite  # noqa: E402
import run_t32_c3_candidate_discovery as discovery  # noqa: E402
import supervise_t32_target_free_reference as supervision  # noqa: E402
import t32_city_lite_legal_free_space_targets as target_geometry  # noqa: E402


BUNDLE_SCHEMA = "md_qd_swarm_t32_c3_u150_off_default_sparse_3d_stress_bundle_v2"
RESULT_SCHEMA = "md_qd_swarm_t32_c3_u150_off_default_sparse_3d_stress_discovery_result_v2"
PREFIX_DISCOVERY_SCHEMA = "md_qd_swarm_t32_c3_prefix_horizon_discovery_smoke_v1"
POLICY_UPDATES = 150
PREFIX_POLICY_UPDATES = frozenset({50, POLICY_UPDATES})


class StressError(ValueError):
    pass


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise StressError(f"missing source-bound input: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _read(path: Path, *, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StressError(f"cannot read {label}: {path}") from exc
    if not isinstance(value, dict):
        raise StressError(f"{label} must be a JSON object")
    return value


def _write_new(path: Path, value: dict[str, Any]) -> None:
    if path.exists():
        raise StressError(f"refusing to overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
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


def _replace(command: list[str], option: str, value: str) -> list[str]:
    result = list(command)
    if result.count(option) != 1:
        raise StressError(f"candidate command must contain exactly one {option}")
    index = result.index(option)
    if index + 1 >= len(result):
        raise StressError(f"candidate command lacks value for {option}")
    result[index + 1] = value
    return result


def _reference(reference_result: Path) -> tuple[dict[str, Any], dict[str, Any], Path]:
    result = _read(reference_result, label="U150 target-free reference result")
    if result.get("schema") != "md_qd_swarm_t32_c3_u150_off_default_target_free_reference_v2" or result.get("status_name") != "pass_u150_target_free_default_reference":
        raise StressError("target-free U150 reference did not pass")
    plan_path = Path(str(dict(result.get("plan") or {}).get("path") or "")).resolve()
    if dict(result.get("plan") or {}) != _binding(plan_path):
        raise StressError("target-free plan binding drifted")
    plan = _read(plan_path, label="U150 target-free plan")
    if int(plan.get("policy_updates", -1)) != POLICY_UPDATES:
        raise StressError("target-free reference horizon is not U150")
    gate_path = Path(str(dict(result.get("gate") or {}).get("path") or "")).resolve()
    if dict(result.get("gate") or {}) != _binding(gate_path):
        raise StressError("target-free gate binding drifted")
    status_path = Path(str(dict(result.get("status") or {}).get("path") or "")).resolve()
    gate, status = _read(gate_path, label="target-free U150 gate"), _read(status_path, label="target-free U150 status")
    if not all(
        supervision.completed_reference_checks(
            gate=gate,
            status=status,
            expected_seed=int(plan["seed"]),
            expected_policy_updates=POLICY_UPDATES,
            runner_path=Path(str(dict(plan["runner"])["path"])),
        ).values()
    ):
        raise StressError("target-free U150 reference is not durably complete")
    return result, plan, gate_path


def _build(*, output_root: Path, reference_result: Path) -> dict[str, Any]:
    raise StressError(
        "RETIRED: this U150 plan binds only static fixed-heading camera witnesses. "
        "Use camera_semantic_viewpoint_route_v3 with a pre-registered ViewPose route plan; "
        "do not execute or rename this diagnostic entry point."
    )
    output_root = output_root.resolve()
    if output_root.exists() or not output_root.is_relative_to(ROOT):
        raise StressError("output root must be fresh and project-local")
    reference, plan, gate_path = _reference(reference_result.resolve())
    seed = int(plan["seed"])
    scene_path = Path(str(dict(plan["scene_contract"])["path"])).resolve()
    admission_path = Path(str(dict(plan["runtime_admission"])["path"])).resolve()
    isaac_python = Path(str(dict(plan["isaac_python"])["path"])).resolve()
    scene = city_lite.validate_contract(scene_path)
    paired_inputs._validate_admission(admission_path, scene_path)
    geometry = admission._mission_geometry(scene)
    final_usd = Path(str(dict(dict(scene.get("outputs") or {}).get("final_combined_usd") or {}).get("path") or "")).resolve()
    targets, audit = target_geometry.generate(
        seed=seed,
        final_usd=final_usd,
        geometry=geometry,
        profile=target_geometry.SPARSE_3D_STRESS_PROFILE,
        actual_default_reference_result=gate_path,
        reference_base_seed=seed,
        actual_default_reference_policy_updates=POLICY_UPDATES,
    )
    reference_contract = dict(audit.get("actual_default_reference_trace") or {})
    required = {
        "count": len(targets) == 32,
        "u150_reference": int(reference_contract.get("policy_update_count", -1)) == POLICY_UPDATES,
        "u150_camera_frustum_exclusion": audit.get("actual_default_camera_frustum_exclusion_passed") is True
        and int(audit.get("actual_default_camera_frustum_exposure_count", -1)) == 0,
        "alternative_camera_witness": audit.get("all_targets_have_nondefault_public_camera_frustum_witness") is True,
    }
    if not all(required.values()):
        raise StressError(f"off-default U150 target contract failed: {[key for key, value in required.items() if not value]}")
    public_path, hidden_path, audit_path = (
        output_root / "public_manifest.json",
        output_root / "evaluator_hidden_manifest.json",
        output_root / "target_geometry_audit.json",
    )
    public = {
        "schema": admission.PUBLIC_SCHEMA,
        "layout_id": city_lite.SCENE_ID,
        "geometry_owner": "G0D_SPARSE_3D_OFF_DEFAULT_U150_STRESS",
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
        "target_generation": str(audit["target_generation"]),
        "target_geometry_contract": "city_lite_g0d_sparse_3d_off_default_u150_stress_v2",
    }
    hidden = {
        "schema": admission.HIDDEN_SCHEMA,
        "audit_only": True,
        "base_seed": seed,
        "geometry_owner": "G0D_SPARSE_3D_OFF_DEFAULT_U150_STRESS",
        "layout_hash": _sha(final_usd),
        "layout_id": city_lite.SCENE_ID,
        "policy_loadable": False,
        "targets": targets,
    }
    _write_new(public_path, public)
    _write_new(hidden_path, hidden)
    _write_new(audit_path, audit)
    checkpoint = paired_inputs._checkpoint_contract()["descriptor_cell_ranker"]
    run_dir = output_root / "run" / "candidate_discovery_u150"
    command = u50_command._candidate_command(
        isaac_python=isaac_python,
        scene_contract=scene_path,
        public_manifest=public_path,
        hidden_manifest=hidden_path,
        output_dir=run_dir,
        seed=seed,
        descriptor_ranker=checkpoint,
    )
    command = _replace(command, "--policy-updates", str(POLICY_UPDATES))
    # This stress protocol is defined by camera-semantic discovery.  Preserve
    # the real TiledCamera/marker contract in every U50/U150 candidate run;
    # falling back to the retired range/vertical-angle proxy is forbidden.
    command.extend([
        "--enable-city-rescue-semantic-camera",
        "--sensor-strict",
    ])
    bundle = {
        "schema": BUNDLE_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "policy_updates": POLICY_UPDATES,
        "reference_result": _binding(reference_result.resolve()),
        "reference_gate": _binding(gate_path),
        "scene_contract": _binding(scene_path),
        "runtime_admission": _binding(admission_path),
        "isaac_python": _binding(isaac_python),
        "runner": _binding(target_geometry.RUNNER),
        "target_sampler": _binding(Path(target_geometry.__file__)),
        "descriptor_ranker": _binding(checkpoint),
        "public_manifest": _binding(public_path),
        "hidden_manifest_evaluator_only": _binding(hidden_path),
        "target_geometry_audit": _binding(audit_path),
        "candidate_sampling": paired_inputs.dispatch.candidate_policy(),
        "child_command": command,
        "run_dir": str(run_dir),
        "claim_boundary": "One fresh G0D sparse-3D off-default-U150 stress-task candidate discovery. The 32 evaluator targets use the same hidden manifest for every later paired action and are selected only from public City-Lite geometry plus a target-free default trace. It is not a paired result, C3 gate, train label, C4/C5, validation, blind, sealed-final, or full-City evidence.",
    }
    _write_new(output_root / "u150_off_default_stress_bundle.json", bundle)
    return bundle


def _run(bundle_path: Path, *, policy_updates: int) -> dict[str, Any]:
    bundle = _read(bundle_path, label="off-default U150 stress bundle")
    if (
        bundle.get("schema") != BUNDLE_SCHEMA
        or int(bundle.get("policy_updates", -1)) != POLICY_UPDATES
        or int(policy_updates) not in PREFIX_POLICY_UPDATES
    ):
        raise StressError("unsupported off-default U150 stress bundle")
    for key in ("reference_result", "reference_gate", "scene_contract", "runtime_admission", "isaac_python", "runner", "target_sampler", "descriptor_ranker", "public_manifest", "hidden_manifest_evaluator_only", "target_geometry_audit"):
        binding = dict(bundle.get(key) or {})
        if binding != _binding(Path(str(binding.get("path") or ""))):
            raise StressError(f"source binding drifted: {key}")
    output = bundle_path.parent / "run" / f"candidate_discovery_u{int(policy_updates)}"
    if output.exists():
        raise StressError("candidate-discovery output already exists")
    command = _replace([str(value) for value in list(bundle["child_command"])], "--output-dir", str(output))
    command = _replace(command, "--policy-updates", str(int(policy_updates)))
    if "--enable-city-rescue-semantic-camera" not in command or "--sensor-strict" not in command:
        raise StressError("G0D discovery command lacks the required camera-semantic contract")
    completed = subprocess.run(command, cwd=ROOT)
    if completed.returncode != 0:
        raise StressError(f"U150 stress discovery child returned {completed.returncode}")
    gate = discovery._promote_after_child_exit(
        output=output,
        child_returncode=int(completed.returncode),
        expected_policy_updates=int(policy_updates),
        runner_path=Path(str(dict(bundle["runner"])["path"])),
    )
    discovery._assert_e8g_gate_allows_discovery(gate, control_contract=None)
    report, candidate_set, selected = discovery.select_candidate_decision(
        list(gate.get("candidate_action_decision_reports") or []), dict(bundle["candidate_sampling"])
    )
    curve, contract = dict(gate.get("confirmed_return_curve") or {}), dict(gate.get("confirmed_return_curve_contract") or {})
    checks = {
        "durable": gate.get("live_run_state") == "process_exit_ready",
        "requested_horizon": int(gate.get("policy_update_count", -1)) == int(policy_updates),
        "hidden_policy_false": gate.get("hidden_manifest_loaded_by_policy") is False,
        "camera_semantic_contract": dict(gate.get("camera_semantic_discovery_contract") or {}).get("schema")
        == "md_qd_swarm_t32_camera_semantic_discovery_v2",
        "curve": set(curve) == {f"U{point}" for point in range(10, 501, 10)}
        and all(
            (value is not None and float(value) >= 0.0)
            if point <= int(policy_updates)
            else value is None
            for point, value in ((point, curve[f"U{point}"]) for point in range(10, 501, 10))
        )
        and int(contract.get("completed_policy_updates", -1)) == int(policy_updates)
        and contract.get("complete_through_curve_horizon") is (int(policy_updates) >= 500),
        "four_actions": [str(row.get("role") or "") for row in selected]
        == [discovery.DEFAULT_ROLE, *discovery.OPPORTUNITY_FAMILIES, discovery.F9_ROLE],
    }
    result = {
        "schema": PREFIX_DISCOVERY_SCHEMA if int(policy_updates) < POLICY_UPDATES else RESULT_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": (
            "pass_c3_prefix_horizon_discovery_smoke"
            if int(policy_updates) < POLICY_UPDATES and all(checks.values())
            else "fail_c3_prefix_horizon_discovery_smoke"
            if int(policy_updates) < POLICY_UPDATES
            else "pass_u150_off_default_stress_discovery"
            if all(checks.values())
            else "fail_u150_off_default_stress_discovery"
        ),
        "bundle": _binding(bundle_path),
        "command": command,
        "source_gate": _binding(output / "gate_decision.json"),
        "source_status": _binding(output / "live_run_status.json"),
        "source_seed": int(bundle["seed"]),
        "policy_updates": int(policy_updates),
        "candidate_decision": {
            "context": discovery._context(report),
            "update_index": discovery._update(report),
            "public_state_hash": candidate_set.public_state_hash,
            "candidate_set_hash": candidate_set.candidate_set_hash,
            "candidate_set": candidate_set.to_dict(),
        },
        "selected_actions": selected,
        "checks": checks,
        "hidden_leakage": False,
        "formal_gate_authority": False,
        "training_authority": False,
        "claim_boundary": bundle["claim_boundary"],
    }
    destination = (
        bundle_path.parent / "u50_prefix_discovery_smoke_result.json"
        if int(policy_updates) == 50
        else bundle_path.parent / "u150_off_default_stress_discovery_result.json"
    )
    _write_new(destination, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    build = commands.add_parser("build", help="CPU-only target manifest and command construction")
    build.add_argument("--output-root", required=True, type=Path)
    build.add_argument("--reference-result", required=True, type=Path)
    run = commands.add_parser("run", help="run source-bound G0D candidate discovery at U50 or U150")
    run.add_argument("--bundle", required=True, type=Path)
    run.add_argument("--policy-updates", required=True, type=int, choices=sorted(PREFIX_POLICY_UPDATES))
    args = parser.parse_args()
    try:
        if args.mode == "build":
            bundle = _build(output_root=args.output_root, reference_result=args.reference_result)
            print(json.dumps({"status": "pass_u150_off_default_stress_command_only", "bundle": str(args.output_root.resolve() / "u150_off_default_stress_bundle.json"), "seed": bundle["seed"]}, sort_keys=True))
            return 0
        result = _run(args.bundle.resolve(), policy_updates=int(args.policy_updates))
        print(json.dumps({"status": result["status"], "checks": result["checks"]}, sort_keys=True))
        return 0 if result["status"].startswith("pass_") else 1
    except (StressError, discovery.DiscoveryError, OSError, KeyError, TypeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    raise SystemExit(main())
