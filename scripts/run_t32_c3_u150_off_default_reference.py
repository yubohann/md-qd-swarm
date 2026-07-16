"""Materialise and run one fresh target-free U150 fixed-default reference.

The result has zero targets.  Its only purpose is to provide an actual
eight-drone U150 root-pose trace for a separately named off-default-route
stress-task target contract.  It cannot be used as a C3 return label or a
method comparison.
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

import build_t32_city_lite_c3_paired_inputs as paired_inputs  # noqa: E402
import build_t32_city_lite_runtime_admission as admission  # noqa: E402
import build_t32_city_lite_target_free_reference_inputs as references  # noqa: E402
import derive_t32_rivermark_city_lite as city_lite  # noqa: E402
import supervise_t32_target_free_reference as supervision  # noqa: E402
import t32_city_lite_legal_free_space_targets as target_geometry  # noqa: E402


SCHEMA = "md_qd_swarm_t32_c3_u150_off_default_target_free_reference_v2"
POLICY_UPDATES = 150


class ReferenceError(ValueError):
    pass


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise ReferenceError(f"missing input: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _read(path: Path, *, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReferenceError(f"cannot read {label}: {path}") from exc
    if not isinstance(value, dict):
        raise ReferenceError(f"{label} must be a JSON object")
    return value


def _write_new(path: Path, value: dict[str, Any]) -> None:
    if path.exists():
        raise ReferenceError(f"refusing to overwrite: {path}")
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


def _plan(*, output_root: Path, scene_contract: Path, admission_stage: Path, isaac_python: Path, seed: int) -> dict[str, Any]:
    output_root = output_root.resolve()
    scene_contract = scene_contract.resolve()
    admission_stage = admission_stage.resolve()
    isaac_python = isaac_python.resolve()
    if output_root.exists() or not output_root.is_relative_to(ROOT):
        raise ReferenceError("output root must be fresh and project-local")
    if int(seed) < 1:
        raise ReferenceError("seed must be positive")
    if not isaac_python.is_file():
        raise ReferenceError("Isaac Python is missing")
    scene = city_lite.validate_contract(scene_contract)
    if scene.get("gate_status") != "pass_city_lite_static_construction":
        raise ReferenceError("City-Lite scene contract is not admitted")
    paired_inputs._validate_admission(admission_stage, scene_contract)
    geometry = admission._mission_geometry(scene)
    final_usd = Path(str(dict(dict(scene.get("outputs") or {}).get("final_combined_usd") or {}).get("path") or "")).resolve()
    if not final_usd.is_file():
        raise ReferenceError("City-Lite USD is missing")
    public_path = output_root / "public_manifest.json"
    hidden_path = output_root / "evaluator_hidden_manifest.json"
    run_dir = output_root / "run" / "target_free_default_reference_u150"
    public = {
        "schema": admission.PUBLIC_SCHEMA,
        "layout_id": city_lite.SCENE_ID,
        "geometry_owner": "TARGET_FREE_DEFAULT_REFERENCE_U150_CAMERA_SEMANTIC_V2",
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
        "geometry_owner": "TARGET_FREE_DEFAULT_REFERENCE_U150_CAMERA_SEMANTIC_V2",
        "layout_hash": _sha(final_usd),
        "layout_id": city_lite.SCENE_ID,
        "policy_loadable": False,
        "target_free_default_reference": True,
        "targets": [],
    }
    _write_new(public_path, public)
    _write_new(hidden_path, hidden)
    child = references._reference_command(
        isaac_python=isaac_python,
        scene_contract=scene_contract,
        public_manifest=public_path,
        hidden_manifest=hidden_path,
        output_dir=run_dir,
        seed=int(seed),
        policy_updates=POLICY_UPDATES,
    )
    # Zero targets mean the camera cannot discover anything in this run.  Its
    # real pose, quaternion and intrinsics trace is the public geometric
    # exclusion tube used by the separately named sparse-3D stress sampler.
    child.extend([
        "--enable-city-rescue-semantic-camera",
        "--sensor-strict",
    ])
    runner = target_geometry.RUNNER.resolve()
    supervisor_command = [
        str(isaac_python), str(Path(supervision.__file__).resolve()),
        "--output-dir", str(run_dir),
        "--runner", str(runner),
        "--runner-sha256", _sha(runner),
        "--seed", str(int(seed)),
        "--expected-policy-updates", str(POLICY_UPDATES),
        "--", *child,
    ]
    return {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "command_only",
        "seed": int(seed),
        "policy_updates": POLICY_UPDATES,
        "scene_contract": _binding(scene_contract),
        "runtime_admission": _binding(admission_stage),
        "isaac_python": _binding(isaac_python),
        "runner": _binding(runner),
        "supervisor": _binding(Path(supervision.__file__)),
        "public_manifest": _binding(public_path),
        "hidden_manifest_evaluator_only": _binding(hidden_path),
        "run_dir": str(run_dir),
        "child_command": child,
        "camera_semantic_trace_required": True,
        "supervisor_command": supervisor_command,
        "claim_boundary": (
            "One fresh target-free U150 fixed-default trace. It contains zero targets and produces no C3 action, "
            "return label, opportunity result, training datum, C4/C5, validation, blind, sealed-final, or full-City claim."
        ),
    }


def _execute(plan_path: Path) -> dict[str, Any]:
    plan = _read(plan_path, label="U150 target-free plan")
    if plan.get("schema") != SCHEMA or plan.get("mode") != "command_only":
        raise ReferenceError("unsupported U150 target-free plan")
    for key in ("scene_contract", "runtime_admission", "isaac_python", "runner", "supervisor", "public_manifest", "hidden_manifest_evaluator_only"):
        binding = dict(plan.get(key) or {})
        if binding != _binding(Path(str(binding.get("path") or ""))):
            raise ReferenceError(f"source binding drifted: {key}")
    run_dir = Path(str(plan["run_dir"])).resolve()
    if run_dir.exists():
        raise ReferenceError("target-free U150 output already exists")
    log_path = plan_path.parent / "target_free_reference_u150_stdout_stderr.log"
    with log_path.open("x", encoding="utf-8", newline="\n") as stream:
        completed = subprocess.run(
            [str(value) for value in list(plan["supervisor_command"])],
            cwd=ROOT,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
    gate_path, status_path = run_dir / "gate_decision.json", run_dir / "live_run_status.json"
    gate = _read(gate_path, label="target-free U150 gate") if gate_path.is_file() else {}
    status = _read(status_path, label="target-free U150 status") if status_path.is_file() else {}
    camera_trace = dict(dict(gate.get("target_free_default_reference_trace") or {}).get("semantic_camera_trace") or {})
    camera_routes = list(camera_trace.get("camera_pose_routes") or [])
    camera_trace_complete = (
        bool(plan.get("camera_semantic_trace_required"))
        and camera_trace.get("schema") == "md_qd_swarm_t32_target_free_actual_tiled_camera_trace_v1"
        and camera_trace.get("camera_semantic_contract") == "md_qd_swarm_t32_camera_semantic_discovery_v2"
        and camera_trace.get("target_coordinates_or_outcomes_consumed") is False
        and camera_trace.get("trace_complete") is True
        and int(camera_trace.get("policy_update_count", -1)) == POLICY_UPDATES
        and int(camera_trace.get("agent_count", -1)) == 8
        and len(list(camera_trace.get("image_shape_px") or [])) == 2
        and len(list(camera_trace.get("intrinsic_matrices") or [])) == 8
        and len(camera_routes) == 8
        and all(
            int(dict(route).get("agent_id", -1)) == agent_id
            and list(dict(route).get("policy_update_indices") or []) == list(range(POLICY_UPDATES))
            and len(list(dict(route).get("camera_pos_w_m") or [])) == POLICY_UPDATES
            and len(list(dict(route).get("camera_quat_w_world") or [])) == POLICY_UPDATES
            for agent_id, route in enumerate(camera_routes)
        )
    )
    checks = {
        "returncode_zero": completed.returncode == 0,
        "supervised_reference": bool(gate)
        and bool(status)
        and all(
            supervision.completed_reference_checks(
                gate=gate,
                status=status,
                expected_seed=int(plan["seed"]),
                expected_policy_updates=POLICY_UPDATES,
                runner_path=Path(str(dict(plan["runner"])["path"])),
            ).values()
        ),
        "camera_semantic_pose_intrinsics_trace_complete": camera_trace_complete,
    }
    result = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "executed",
        "plan": _binding(plan_path),
        "execution_returncode": int(completed.returncode),
        "runtime_log": _binding(log_path),
        "gate": _binding(gate_path) if gate_path.is_file() else None,
        "status": _binding(status_path) if status_path.is_file() else None,
        "checks": checks,
        "status_name": "pass_u150_target_free_default_reference" if all(checks.values()) else "fail_u150_target_free_default_reference",
        "claim_boundary": plan["claim_boundary"],
    }
    _write_new(plan_path.parent / "u150_target_free_reference_result.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    command_only = commands.add_parser("plan", help="write source-bound reference manifests and command")
    command_only.add_argument("--output-root", required=True, type=Path)
    command_only.add_argument("--scene-contract", required=True, type=Path)
    command_only.add_argument("--runtime-admission", required=True, type=Path)
    command_only.add_argument("--isaac-python", required=True, type=Path)
    command_only.add_argument("--seed", required=True, type=int)
    execute = commands.add_parser("execute", help="run the planned target-free reference")
    execute.add_argument("--plan", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.mode == "plan":
            plan = _plan(
                output_root=args.output_root,
                scene_contract=args.scene_contract,
                admission_stage=args.runtime_admission,
                isaac_python=args.isaac_python,
                seed=int(args.seed),
            )
            path = args.output_root.resolve() / "u150_target_free_reference_plan.json"
            _write_new(path, plan)
            print(json.dumps({"status": "pass_u150_target_free_reference_command_only", "plan": str(path)}, sort_keys=True))
            return 0
        result = _execute(args.plan.resolve())
        print(json.dumps({"status": result["status_name"], "checks": result["checks"]}, sort_keys=True))
        return 0 if result["status_name"].startswith("pass_") else 1
    except (ReferenceError, OSError, KeyError, TypeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    raise SystemExit(main())
