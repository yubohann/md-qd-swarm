"""Replay frozen C2b failures with diagnostic-only exact contact provenance.

The frozen E8g runner is imported without modification and its city sensor
factory is replaced in memory by a transparent wrapper.  The wrapper subscribes
to PhysX contact-report events and binds exact actor/collider paths and contact
points to the existing inner-step root state and trajectory-guard geometry.

This is not a C2b retry, cannot overwrite the frozen C2b tree, preserves the
0.20 N hard-contact rule, and grants no training or paper-table permission.
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import traceback
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for _path in (ROOT, SCRIPT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
BUILDER = ROOT / "scripts" / "build_t32_c2b_slate_job_manifest.py"
FROZEN_E8G = ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"
FROZEN_E8G_SHA256 = "c0c2bc5b5fa2eb9e7a44cc326c47a89ea44c288025f46a962b2958c251509dd5"
FROZEN_C2B_ROOT = ROOT / "paper_notes" / "t32_c2b_preflight_20260711"
DEFAULT_MANIFEST = FROZEN_C2B_ROOT / "c2b_slate_micro_manifest_v1.json"
DEFAULT_OUTPUT = ROOT / "paper_notes" / "t32_c2b_contact_exact_diagnostic_20260711"
HARD_CONTACT_THRESHOLD_N = 0.20
SCHEMA_PLAN = "md_qd_swarm_t32_c2b_contact_exact_diagnostic_plan_v1"
SCHEMA_PROVENANCE = "md_qd_swarm_t32_c2b_contact_exact_provenance_v1"
SCHEMA_SUMMARY = "md_qd_swarm_t32_c2b_contact_exact_diagnostic_summary_v1"
CHILD_MODE_ENV = "T32_C2B_CONTACT_EXACT_DIAGNOSTIC_CHILD"
CHILD_OUTPUT_ENV = "T32_C2B_CONTACT_EXACT_DIAGNOSTIC_OUTPUT"
CHILD_META_ENV = "T32_C2B_CONTACT_EXACT_DIAGNOSTIC_META"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    from scripts.t32_contact_provenance import assert_diagnostic_output_path

    resolved = assert_diagnostic_output_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _replace_or_append(arguments: list[Any], flag: str, value: Any) -> list[str]:
    result: list[str] = []
    values = [str(item) for item in arguments]
    index = 0
    while index < len(values):
        if values[index] == flag:
            if index + 1 >= len(values):
                raise ValueError(f"dangling command flag: {flag}")
            index += 2
            continue
        result.append(values[index])
        index += 1
    return [*result, flag, str(value)]


def _ensure_flag(arguments: list[Any], flag: str) -> list[str]:
    return [str(item) for item in arguments if str(item) != flag] + [flag]


def _validate_frozen_inputs(manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing C2b JobManifest: {manifest_path}")
    validation = subprocess.run(
        [sys.executable, str(BUILDER), "validate", "--job-manifest", str(manifest_path)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=120,
    )
    if validation.returncode:
        raise RuntimeError("C2b JobManifest validation failed: " + validation.stderr.strip())
    if _sha256(FROZEN_E8G) != FROZEN_E8G_SHA256:
        raise RuntimeError("frozen E8g source hash changed; diagnostic replay is fail-closed")
    return _read_json(manifest_path)


def _task_for(
    *,
    manifest: dict[str, Any],
    manifest_path: Path,
    job_index: int,
    action_role: str,
    output_root: Path,
    diagnostic_evaluation_updates: int,
) -> dict[str, Any]:
    job = dict(manifest["jobs"][job_index])
    action = next(
        (dict(item) for item in list(job.get("forced_actions") or []) if str(item.get("role")) == action_role),
        None,
    )
    if action is None:
        raise ValueError(f"job {job['job_id']} has no action role {action_role!r}")
    source_command = [str(item) for item in list(dict(job["episode_input"])["e8g_command"])]
    runtime = dict(dict(job["episode_input"])["runtime_interpreter"])
    runner = dict(dict(job["episode_input"])["e8g_runner"])
    runtime_path = Path(str(runtime["path"])).resolve()
    runner_path = Path(str(runner["path"])).resolve()
    if not runtime_path.is_file() or _sha256(runtime_path) != str(runtime["sha256"]):
        raise RuntimeError(f"bound Isaac interpreter is missing or stale for {job['job_id']}")
    if runner_path != FROZEN_E8G.resolve() or _sha256(runner_path) != FROZEN_E8G_SHA256:
        raise RuntimeError(f"job {job['job_id']} is not bound to the frozen E8g runner")
    if len(source_command) < 2:
        raise ValueError(f"short E8g source command for {job['job_id']}")
    if Path(source_command[0]).resolve() != runtime_path or Path(source_command[1]).resolve() != runner_path:
        raise RuntimeError(f"source command runtime/runner binding mismatch for {job['job_id']}")

    row_dir = output_root / "rows" / str(job["job_id"]) / str(action_role)
    provenance_path = row_dir / "contact_exact_provenance.json"
    arguments = list(source_command[2:])
    for flag, value in (
        ("--output-dir", str(row_dir)),
        ("--public-manifest", str(job["episode_input"]["public_manifest"])),
        ("--hidden-manifest", str(job["episode_input"]["hidden_manifest"])),
        ("--smoke-seed", str(job["seed"])),
        ("--t32-forced-oracle-evaluation-updates", str(int(diagnostic_evaluation_updates))),
        ("--contact-force-hard-fail-n", "0.20"),
        ("--trajectory-segment-clearance-m", "0.50"),
        ("--local-safety-clearance-m", "0.50"),
        ("--t32-candidate-action-selector", "forced"),
        ("--t32-candidate-action-runtime-selector", "forced"),
        ("--t32-candidate-action-post-confirm-selector", "forced"),
        ("--t32-forced-candidate-action-id", str(action["action_id"])),
        ("--t32-forced-candidate-set-hash", str(job["replay_binding"]["candidate_set_hash"])),
        ("--t32-forced-decision-update-index", str(job["decision_update_index"])),
    ):
        arguments = _replace_or_append(arguments, flag, value)
    arguments = _ensure_flag(arguments, "--disable-early-stop-on-all-confirmed")
    child_command = [str(runtime_path), str(Path(__file__).resolve()), *arguments]
    metadata = {
        "schema": "md_qd_swarm_t32_c2b_contact_exact_child_binding_v1",
        "study_id": "t32_c2b_contact_exact_diagnostic_20260711",
        "job_manifest": str(manifest_path),
        "job_manifest_sha256": _sha256(manifest_path),
        "job_manifest_payload_sha256": str(manifest["payload_sha256"]),
        "job_index": int(job_index),
        "job_id": str(job["job_id"]),
        "scenario_cell_id": str(job["scenario_cell_id"]),
        "seed": int(job["seed"]),
        "action_role": str(action_role),
        "forced_action_id": str(action["action_id"]),
        "decision_update_index": int(job["decision_update_index"]),
        "candidate_set_hash": str(job["replay_binding"]["candidate_set_hash"]),
        "public_state_hash": str(job["replay_binding"]["public_state_hash"]),
        "original_e8g_runner": str(runner_path),
        "original_e8g_runner_sha256": FROZEN_E8G_SHA256,
        "hard_contact_threshold_n": HARD_CONTACT_THRESHOLD_N,
        "diagnostic_evaluation_updates": int(diagnostic_evaluation_updates),
        "frozen_oracle_evaluation_updates": int(job["oracle_evaluation"]["policy_updates"]),
        "trajectory_guard_clearance_m": 0.50,
        "local_safety_clearance_m": 0.50,
        "diagnostic_only": True,
        "c2b_retry": False,
        "training_or_oracle_permission": False,
    }
    return {
        "job_index": int(job_index),
        "job_id": str(job["job_id"]),
        "scenario_cell_id": str(job["scenario_cell_id"]),
        "seed": int(job["seed"]),
        "action_role": str(action_role),
        "row_dir": str(row_dir),
        "provenance_path": str(provenance_path),
        "command": child_command,
        "metadata": metadata,
        "row_timeout_sec": int(job["oracle_evaluation"].get("row_timeout_sec", 3600)),
    }


def _build_plan(args: argparse.Namespace) -> dict[str, Any]:
    manifest_path = Path(args.job_manifest).resolve()
    output_root = Path(args.output_dir).resolve()
    from scripts.t32_contact_provenance import assert_diagnostic_output_path

    assert_diagnostic_output_path(output_root / "diagnostic_plan.json")
    manifest = _validate_frozen_inputs(manifest_path)
    requested_seeds = {int(value) for value in args.seeds}
    roles = [str(value) for value in args.action_roles]
    matches = [
        index
        for index, job in enumerate(list(manifest.get("jobs") or []))
        if int(job.get("seed", -1)) in requested_seeds and str(job.get("scenario_cell_id")) == "G0T1"
    ]
    found_seeds = {int(manifest["jobs"][index]["seed"]) for index in matches}
    if found_seeds != requested_seeds:
        raise ValueError(f"requested G0T1 seeds absent from JobManifest: {sorted(requested_seeds - found_seeds)}")
    tasks = [
        _task_for(
            manifest=manifest,
            manifest_path=manifest_path,
            job_index=index,
            action_role=role,
            output_root=output_root,
            diagnostic_evaluation_updates=int(args.diagnostic_evaluation_updates),
        )
        for index in matches
        for role in roles
    ]
    plan = {
        "schema": SCHEMA_PLAN,
        "created_utc": _utc_now(),
        "study_id": str(args.study_id),
        "job_manifest": str(manifest_path),
        "job_manifest_sha256": _sha256(manifest_path),
        "job_manifest_payload_sha256": str(manifest["payload_sha256"]),
        "diagnostic_runner": str(Path(__file__).resolve()),
        "diagnostic_runner_sha256": _sha256(Path(__file__).resolve()),
        "original_e8g_runner": str(FROZEN_E8G),
        "original_e8g_runner_sha256": FROZEN_E8G_SHA256,
        "original_e8g_runner_hash_verified": True,
        "output_root": str(output_root),
        "seeds": sorted(requested_seeds),
        "action_roles": roles,
        "task_count": len(tasks),
        "parallel_jobs": int(args.parallel_jobs),
        "maximum_retries_per_row": 0,
        "diagnostic_evaluation_updates": int(args.diagnostic_evaluation_updates),
        "frozen_oracle_evaluation_updates_unchanged": 440,
        "hard_contact_threshold_n": HARD_CONTACT_THRESHOLD_N,
        "trajectory_guard_clearance_m": 0.50,
        "local_safety_clearance_m": 0.50,
        "threshold_changed": False,
        "tasks": tasks,
        "diagnostic_only": True,
        "c2b_retry": False,
        "training_or_oracle_permission": False,
        "paper_main_table_permission": False,
        "claim_boundary": (
            "Exact-contact root-cause replay only. It does not replace or retry frozen C2b, "
            "does not change the 0.20 N rule, and cannot authorize C3/C4 training."
        ),
    }
    plan["plan_payload_sha256"] = _canonical_sha(
        {key: value for key, value in plan.items() if key not in {"created_utc", "plan_payload_sha256"}}
    )
    return plan


def _terminate_tree(process: subprocess.Popen[Any]) -> str:
    try:
        result = subprocess.run(
            ["taskkill", "/PID", str(process.pid), "/T", "/F"],
            text=True,
            capture_output=True,
            timeout=30,
        )
        return "taskkill" if result.returncode == 0 else "taskkill_failed"
    except Exception:
        try:
            process.kill()
            return "process_kill"
        except Exception:
            return "termination_failed"


def _run_task(task: dict[str, Any]) -> dict[str, Any]:
    row_dir = Path(str(task["row_dir"])).resolve()
    row_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = row_dir / "stdout.log"
    stderr_path = row_dir / "stderr.log"
    environment = os.environ.copy()
    environment[CHILD_MODE_ENV] = "1"
    environment[CHILD_OUTPUT_ENV] = str(task["provenance_path"])
    environment[CHILD_META_ENV] = json.dumps(task["metadata"], sort_keys=True, separators=(",", ":"))
    started = time.monotonic()
    timeout_sec = int(task["row_timeout_sec"])
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
        process = subprocess.Popen(
            [str(value) for value in task["command"]],
            cwd=ROOT,
            env=environment,
            stdout=stdout,
            stderr=stderr,
            text=True,
        )
        timed_out = False
        termination = "not_required"
        try:
            returncode = process.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            timed_out = True
            termination = _terminate_tree(process)
            try:
                returncode = process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                returncode = -999
    provenance_path = Path(str(task["provenance_path"]))
    provenance = _read_json(provenance_path) if provenance_path.is_file() else None
    gate_path = row_dir / "gate_decision.json"
    gate = _read_json(gate_path) if gate_path.is_file() else None
    recording_contract = dict((provenance or {}).get("recording_contract") or {})
    filtered_static_sensor_mounted = bool(
        provenance is not None
        and recording_contract.get("filtered_static_scene_contact_sensor")
        and not recording_contract.get("filtered_static_scene_mount_error")
    )
    record = {
        "job_index": int(task["job_index"]),
        "job_id": str(task["job_id"]),
        "scenario_cell_id": str(task["scenario_cell_id"]),
        "seed": int(task["seed"]),
        "action_role": str(task["action_role"]),
        "row_dir": str(row_dir),
        "returncode": int(returncode),
        "timed_out": bool(timed_out),
        "termination_method": termination,
        "wall_time_sec": round(time.monotonic() - started, 3),
        "provenance_path": str(provenance_path),
        "provenance_exists": provenance is not None,
        "provenance_sha256": _sha256(provenance_path) if provenance is not None else None,
        "provenance_status": None if provenance is None else provenance.get("diagnostic_status"),
        "exact_hard_contact_identified": bool(provenance and provenance.get("exact_hard_contact_identified")),
        "hard_contact_sensor_body_identified": bool(
            provenance and provenance.get("hard_contact_sensor_body_identified")
        ),
        "filtered_static_scene_sensor_mounted": filtered_static_sensor_mounted,
        "filtered_static_scene_mount_error": recording_contract.get(
            "filtered_static_scene_mount_error"
        ),
        "core_gate_exists": gate is not None,
        "core_gate_sha256": _sha256(gate_path) if gate is not None else None,
        "core_max_contact_force_n": None if gate is None else gate.get("contact_force_max_n"),
        "core_quality_safety_rejected": None if gate is None else gate.get("quality_safety_rejected"),
        "execution_ok": bool(
            returncode == 0
            and provenance is not None
            and gate is not None
            and filtered_static_sensor_mounted
        ),
        "diagnostic_only": True,
        "c2b_retry": False,
    }
    _write_json(row_dir / "diagnostic_row_result.json", record)
    return record


def _outer_main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--study-id", default="t32_c2b_contact_exact_diagnostic_20260711")
    parser.add_argument("--seeds", nargs="+", type=int, default=[2026079253, 2026079254])
    parser.add_argument("--action-roles", nargs="+", default=["forced_default_anchor"])
    parser.add_argument("--parallel-jobs", type=int, default=2)
    parser.add_argument(
        "--diagnostic-evaluation-updates",
        type=int,
        default=140,
        help="Diagnostic-only replay horizon; 140 includes the reproducible first hard contact near U117.",
    )
    parser.add_argument("--command-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= int(args.parallel_jobs) <= 4:
        raise SystemExit("parallel-jobs must be in [1,4]")
    if int(args.diagnostic_evaluation_updates) < 130 or int(args.diagnostic_evaluation_updates) > 440:
        raise SystemExit("diagnostic-evaluation-updates must be in [130,440]")
    plan = _build_plan(args)
    if args.command_only:
        print(json.dumps(plan, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    output_root = Path(str(plan["output_root"])).resolve()
    _write_json(output_root / "diagnostic_plan.json", plan)
    records: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(int(args.parallel_jobs), len(plan["tasks"]))) as pool:
        futures = [pool.submit(_run_task, dict(task)) for task in list(plan["tasks"])]
        for future in as_completed(futures):
            records.append(future.result())
    records.sort(key=lambda row: (int(row["seed"]), str(row["action_role"])))
    execution_ok = bool(records) and all(bool(row["execution_ok"]) for row in records)
    exact_count = sum(1 for row in records if bool(row["exact_hard_contact_identified"]))
    body_count = sum(1 for row in records if bool(row["hard_contact_sensor_body_identified"]))
    if not execution_ok:
        diagnostic_status = "fail_exact_contact_diagnostic_execution"
    elif exact_count == len(records):
        diagnostic_status = "pass_exact_hard_contact_provenance"
    elif body_count == len(records):
        diagnostic_status = "partial_hard_contact_body_identified_counterpart_unavailable"
    else:
        diagnostic_status = "inconclusive_hard_contact_not_reproduced_or_unresolved"
    summary = {
        "schema": SCHEMA_SUMMARY,
        "created_utc": _utc_now(),
        "study_id": str(plan["study_id"]),
        "diagnostic_plan": str(output_root / "diagnostic_plan.json"),
        "diagnostic_plan_sha256": _sha256(output_root / "diagnostic_plan.json"),
        "job_manifest": str(plan["job_manifest"]),
        "job_manifest_sha256": str(plan["job_manifest_sha256"]),
        "original_e8g_runner": str(FROZEN_E8G),
        "original_e8g_runner_sha256_before": FROZEN_E8G_SHA256,
        "original_e8g_runner_sha256_after": _sha256(FROZEN_E8G),
        "original_e8g_runner_unchanged": _sha256(FROZEN_E8G) == FROZEN_E8G_SHA256,
        "hard_contact_threshold_n": HARD_CONTACT_THRESHOLD_N,
        "threshold_changed": False,
        "task_count": len(records),
        "execution_ok_count": sum(1 for row in records if bool(row["execution_ok"])),
        "exact_hard_contact_identified_count": exact_count,
        "hard_contact_sensor_body_identified_count": body_count,
        "diagnostic_status": diagnostic_status,
        "rows": records,
        "diagnostic_only": True,
        "c2b_retry": False,
        "training_or_oracle_permission": False,
        "retrain_permission": False,
        "paper_main_table_permission": False,
        "claim_boundary": (
            "This summary identifies contact provenance only. It cannot rehabilitate frozen C2b "
            "or authorize training, confirmatory oracle scale, or paper claims."
        ),
    }
    _write_json(output_root / "diagnostic_summary.json", summary)
    print(
        json.dumps(
            {
                "diagnostic_status": diagnostic_status,
                "execution_ok_count": summary["execution_ok_count"],
                "exact_hard_contact_identified_count": exact_count,
                "hard_contact_sensor_body_identified_count": body_count,
                "task_count": len(records),
            },
            sort_keys=True,
        )
    )
    return 0 if execution_ok else 1


def _vec3(value: Any) -> list[float] | None:
    if value is None:
        return None
    try:
        if all(hasattr(value, key) for key in ("x", "y", "z")):
            return [float(value.x), float(value.y), float(value.z)]
        return [float(value[index]) for index in range(3)]
    except Exception:
        return None


def _enum_value(value: Any) -> int | str:
    try:
        return int(value)
    except Exception:
        return str(value)


def _path_from_id(value: Any) -> str | None:
    try:
        from pxr import PhysicsSchemaTools

        path = str(PhysicsSchemaTools.intToSdfPath(value))
        return path if path and path != "/" else None
    except Exception:
        return None


def _robot_env_id(paths: list[str | None]) -> int | None:
    for path in paths:
        match = re.search(r"/World/Env_(\d+)/Robot(?:/|$)", str(path or ""))
        if match:
            return int(match.group(1))
    return None


class _ExactContactInstrumentedSuite:
    """Transparent sensor-suite proxy with observational PhysX instrumentation."""

    def __init__(self, base: Any, *, args: Any, output_path: Path, metadata: dict[str, Any]) -> None:
        if not math.isclose(
            float(getattr(args, "contact_force_hard_fail_n", -1.0)),
            HARD_CONTACT_THRESHOLD_N,
            abs_tol=1.0e-12,
        ):
            raise RuntimeError("diagnostic child must explicitly preserve the 0.20 N E8g safety threshold")
        if not math.isclose(
            float(getattr(args, "trajectory_segment_clearance_m", -1.0)), 0.50, abs_tol=1.0e-12
        ):
            raise RuntimeError("diagnostic child must preserve the frozen 0.50 m trajectory guard clearance")
        if not math.isclose(
            float(getattr(args, "local_safety_clearance_m", -1.0)), 0.50, abs_tol=1.0e-12
        ):
            raise RuntimeError("diagnostic child must preserve the frozen 0.50 m local safety clearance")
        self._base = base
        self._args = args
        self._output_path = output_path
        self._metadata = metadata
        self._lock = threading.Lock()
        self._callback_events: list[dict[str, Any]] = []
        self._pending_step: dict[str, Any] | None = None
        self._prebuffer: deque[dict[str, Any]] = deque(maxlen=8)
        self._records: list[dict[str, Any]] = []
        self._post_event_steps_remaining = 0
        self._total_policy_inner_steps = 0
        self._callback_header_count = 0
        self._callback_robot_header_count = 0
        self._max_aggregate_force_n = 0.0
        self._first_hard_contact: dict[str, Any] | None = None
        self._first_record: dict[str, Any] | None = None
        self._last_record: dict[str, Any] | None = None
        self._finalized = False
        self._filtered_static_sensor: Any | None = None
        self._filtered_static_sensor_mount_error: str | None = None
        self._filtered_nonstatic_sensor: Any | None = None
        self._filtered_nonstatic_sensor_mount_error: str | None = None
        self._filtered_robot_sensor: Any | None = None
        self._filtered_robot_sensor_mount_error: str | None = None
        self._collision_inventory: dict[str, Any] = {
            "enabled_collision_prim_paths": [],
            "static_scene_collision_prim_paths": [],
            "robot_collision_prim_paths": [],
            "other_world_collision_prim_paths": [],
            "inventory_error": None,
        }
        try:
            import omni.usd
            from pxr import UsdPhysics

            stage = omni.usd.get_context().get_stage()
            enabled: list[str] = []
            if stage is not None:
                for prim in stage.TraverseAll():
                    if not prim.HasAPI(UsdPhysics.CollisionAPI):
                        continue
                    api = UsdPhysics.CollisionAPI(prim)
                    attr = api.GetCollisionEnabledAttr()
                    if attr and attr.HasAuthoredValueOpinion() and attr.Get() is False:
                        continue
                    enabled.append(str(prim.GetPath()))
            static_paths = sorted(path for path in enabled if path.startswith("/World/StaticScene/"))
            robot_paths = sorted(path for path in enabled if re.match(r"^/World/Env_\d+/Robot/", path))
            other_paths = sorted(
                path
                for path in enabled
                if path not in set(static_paths) and path not in set(robot_paths)
            )
            self._collision_inventory = {
                "enabled_collision_prim_paths": sorted(enabled),
                "static_scene_collision_prim_paths": static_paths,
                "robot_collision_prim_paths": robot_paths,
                "other_world_collision_prim_paths": other_paths,
                "inventory_error": None,
            }
        except Exception as exc:
            self._collision_inventory["inventory_error"] = repr(exc)
        try:
            from isaaclab.sensors import ContactSensor, ContactSensorCfg

            self._filtered_static_sensor = ContactSensor(
                ContactSensorCfg(
                    prim_path="/World/Env_.*/Robot/body",
                    update_period=0.0,
                    history_length=1,
                    track_pose=True,
                    track_air_time=True,
                    force_threshold=0.01,
                    filter_prim_paths_expr=["/World/StaticScene/.*"],
                )
            )
        except Exception as exc:
            self._filtered_static_sensor_mount_error = repr(exc)
        try:
            from isaaclab.sensors import ContactSensor, ContactSensorCfg

            nonstatic_paths = list(self._collision_inventory["other_world_collision_prim_paths"])
            if nonstatic_paths:
                self._filtered_nonstatic_sensor = ContactSensor(
                    ContactSensorCfg(
                        prim_path="/World/Env_.*/Robot/body",
                        update_period=0.0,
                        history_length=1,
                        track_pose=True,
                        track_air_time=True,
                        force_threshold=0.01,
                        filter_prim_paths_expr=nonstatic_paths,
                    )
                )
        except Exception as exc:
            self._filtered_nonstatic_sensor_mount_error = repr(exc)
        try:
            from isaaclab.sensors import ContactSensor, ContactSensorCfg

            robot_paths = list(self._collision_inventory["robot_collision_prim_paths"])
            if robot_paths:
                self._filtered_robot_sensor = ContactSensor(
                    ContactSensorCfg(
                        prim_path="/World/Env_.*/Robot/body",
                        update_period=0.0,
                        history_length=1,
                        track_pose=True,
                        track_air_time=True,
                        force_threshold=0.01,
                        filter_prim_paths_expr=robot_paths,
                    )
                )
        except Exception as exc:
            self._filtered_robot_sensor_mount_error = repr(exc)
        from omni.physx import get_physx_simulation_interface

        self._subscription = get_physx_simulation_interface().subscribe_contact_report_events(
            self._on_contact_report
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)

    @staticmethod
    def _run_frame() -> Any | None:
        frame = inspect.currentframe()
        try:
            current = None if frame is None else frame.f_back
            while current is not None:
                if current.f_code.co_name == "run_live_smoke" and "robot" in current.f_locals:
                    return current
                current = current.f_back
            return None
        finally:
            del frame

    def _on_contact_report(self, headers: Any, contact_data: Any) -> None:
        events: list[dict[str, Any]] = []
        for header in list(headers or []):
            self._callback_header_count += 1
            actor0 = _path_from_id(getattr(header, "actor0", None))
            actor1 = _path_from_id(getattr(header, "actor1", None))
            collider0 = _path_from_id(getattr(header, "collider0", None))
            collider1 = _path_from_id(getattr(header, "collider1", None))
            paths = [actor0, actor1, collider0, collider1]
            if not any("/Robot" in str(path or "") for path in paths):
                continue
            self._callback_robot_header_count += 1
            offset = int(getattr(header, "contact_data_offset", 0) or 0)
            count = int(getattr(header, "num_contact_data", 0) or 0)
            points: list[dict[str, Any]] = []
            for index in range(offset, offset + count):
                datum = contact_data[index]
                impulse = _vec3(getattr(datum, "impulse", None))
                impulse_norm = math.sqrt(sum(value * value for value in impulse)) if impulse else None
                points.append(
                    {
                        "position_w": _vec3(getattr(datum, "position", None)),
                        "normal_w": _vec3(getattr(datum, "normal", None)),
                        "impulse_ns": impulse,
                        "impulse_norm_ns": impulse_norm,
                        "force_proxy_n": None if impulse_norm is None else float(impulse_norm / float(self._args.dt)),
                        "separation_m": (
                            None
                            if getattr(datum, "separation", None) is None
                            else float(getattr(datum, "separation"))
                        ),
                        "face_index0": int(getattr(datum, "face_index0", -1)),
                        "face_index1": int(getattr(datum, "face_index1", -1)),
                    }
                )
            env0 = _robot_env_id([actor0, collider0])
            env1 = _robot_env_id([actor1, collider1])
            if env0 is not None and env1 is not None and env0 != env1:
                contact_class = "drone_drone"
            elif env0 is not None or env1 is not None:
                contact_class = "drone_scene_or_shared_static"
            else:
                contact_class = "robot_path_unresolved"
            events.append(
                {
                    "event_type": _enum_value(getattr(header, "type", "unknown")),
                    "actor0_prim": actor0,
                    "actor1_prim": actor1,
                    "collider0_prim": collider0,
                    "collider1_prim": collider1,
                    "robot_environment_ids": sorted({value for value in (env0, env1) if value is not None}),
                    "contact_class": contact_class,
                    "contact_points": points,
                    "exact_actor_and_collider_paths_from_physx_header": bool(
                        (actor0 or collider0) and (actor1 or collider1)
                    ),
                }
            )
        if events:
            with self._lock:
                self._callback_events.extend(events)

    def _drain_callback_events(self) -> list[dict[str, Any]]:
        with self._lock:
            events = self._callback_events
            self._callback_events = []
        return events

    @staticmethod
    def _tensor_rows(value: Any) -> list[Any]:
        if value is None:
            return []
        detached = value
        for method_name in ("detach", "cpu"):
            method = getattr(detached, method_name, None)
            if callable(method):
                detached = method()
        tolist = getattr(detached, "tolist", None)
        return list(tolist()) if callable(tolist) else list(detached)

    @staticmethod
    def _filtered_force_details(sensor: Any, expressions: list[str]) -> dict[str, Any]:
        import torch

        matrix = None if sensor is None else getattr(sensor.data, "force_matrix_w", None)
        if matrix is None or not matrix.numel():
            return {
                "filter_prim_paths_expr": expressions,
                "force_matrix_available": matrix is not None,
                "filtered_contact_detected": False,
            }
        norms = torch.linalg.norm(matrix, dim=-1)
        flattened = norms.reshape(-1)
        index = int(torch.argmax(flattened).detach().cpu())
        value = float(flattened[index].detach().cpu())
        shape = [int(item) for item in list(norms.shape)]
        env_slot = body_slot = filter_slot = None
        if len(shape) == 3:
            filter_count = shape[2]
            body_count = shape[1]
            env_slot = index // (body_count * filter_count)
            remainder = index % (body_count * filter_count)
            body_slot = remainder // filter_count
            filter_slot = remainder % filter_count
        matched_path = (
            expressions[filter_slot]
            if filter_slot is not None and 0 <= filter_slot < len(expressions)
            else None
        )
        return {
            "filter_prim_paths_expr": expressions,
            "force_matrix_norm_shape": shape,
            "max_filtered_normal_force_n": value,
            "environment_index": env_slot,
            "body_index": body_slot,
            "filter_index": filter_slot,
            "matched_filter_prim_path": matched_path,
            "filtered_contact_detected": value > 0.0,
        }

    def _aggregate_force_details(self) -> dict[str, Any] | None:
        try:
            import torch

            sensor = getattr(self._base, "contact", None)
            forces = None if sensor is None else getattr(sensor.data, "net_forces_w", None)
            if forces is None or not forces.numel():
                return None
            norms = torch.linalg.norm(forces, dim=-1)
            flattened = norms.reshape(-1)
            flat_index = int(torch.argmax(flattened).detach().cpu())
            value = float(flattened[flat_index].detach().cpu())
            if not math.isfinite(value):
                return None
            shape = [int(item) for item in list(norms.shape)]
            if len(shape) != 2:
                return {
                    "max_net_force_n": value,
                    "net_force_norm_shape": shape,
                    "body_identity_status": "unexpected_net_force_shape",
                }
            env_index = flat_index // shape[1]
            body_index = flat_index % shape[1]
            force_vector = [float(item) for item in forces[env_index, body_index].detach().cpu().tolist()]
            body_names: list[str] = []
            body_paths: list[str] = []
            try:
                body_names = [str(item) for item in list(getattr(sensor, "body_names"))]
            except Exception:
                pass
            try:
                view = getattr(sensor, "body_physx_view")
                body_paths = [str(item) for item in list(getattr(view, "prim_paths"))]
            except Exception:
                pass
            path_index = env_index * shape[1] + body_index
            body_name = body_names[body_index] if body_index < len(body_names) else None
            body_path = body_paths[path_index] if path_index < len(body_paths) else None
            top_k = min(8, int(flattened.numel()))
            top_values, top_indices = torch.topk(flattened, k=top_k)
            top_bodies: list[dict[str, Any]] = []
            for raw_value, raw_index in zip(top_values.detach().cpu().tolist(), top_indices.detach().cpu().tolist()):
                top_env = int(raw_index) // shape[1]
                top_body = int(raw_index) % shape[1]
                top_path_index = top_env * shape[1] + top_body
                top_bodies.append(
                    {
                        "environment_index": top_env,
                        "body_index": top_body,
                        "body_name": body_names[top_body] if top_body < len(body_names) else None,
                        "body_prim": body_paths[top_path_index] if top_path_index < len(body_paths) else None,
                        "net_force_n": float(raw_value),
                    }
                )
            details = {
                "max_net_force_n": value,
                "net_force_w": force_vector,
                "net_force_norm_shape": shape,
                "environment_index": env_index,
                "body_index": body_index,
                "body_name": body_name,
                "body_prim": body_path,
                "body_names": body_names,
                "body_physx_paths": body_paths,
                "body_identity_status": (
                    "exact_sensor_body_prim" if body_path else "sensor_body_index_only"
                ),
                "counterpart_identity_status": "unavailable_unfiltered_aggregate",
                "top_sensor_bodies": top_bodies,
            }
            filtered = self._filtered_static_sensor
            if filtered is not None:
                matrix = getattr(filtered.data, "force_matrix_w", None)
                points = getattr(filtered.data, "contact_pos_w", None)
                if matrix is not None and matrix.numel():
                    matrix_norms = torch.linalg.norm(matrix, dim=-1)
                    matrix_flat = matrix_norms.reshape(-1)
                    matrix_index = int(torch.argmax(matrix_flat).detach().cpu())
                    matrix_value = float(matrix_flat[matrix_index].detach().cpu())
                    matrix_shape = [int(item) for item in list(matrix_norms.shape)]
                    env_slot = None
                    body_slot = None
                    filter_slot = None
                    if len(matrix_shape) == 3:
                        filter_count = matrix_shape[2]
                        body_count = matrix_shape[1]
                        env_slot = matrix_index // (body_count * filter_count)
                        remainder = matrix_index % (body_count * filter_count)
                        body_slot = remainder // filter_count
                        filter_slot = remainder % filter_count
                    contact_point = None
                    if (
                        points is not None
                        and env_slot is not None
                        and body_slot is not None
                        and filter_slot is not None
                    ):
                        try:
                            contact_point = [
                                float(item)
                                for item in points[env_slot, body_slot, filter_slot].detach().cpu().tolist()
                            ]
                        except Exception:
                            contact_point = None
                    details["static_scene_filter"] = {
                        "filter_prim_paths_expr": ["/World/StaticScene/.*"],
                        "force_matrix_norm_shape": matrix_shape,
                        "max_filtered_normal_force_n": matrix_value,
                        "environment_index": env_slot,
                        "body_index": body_slot,
                        "filter_index": filter_slot,
                        "average_contact_point_w": contact_point,
                        "static_scene_contact_detected": matrix_value > 0.0,
                    }
                else:
                    details["static_scene_filter"] = {
                        "filter_prim_paths_expr": ["/World/StaticScene/.*"],
                        "force_matrix_available": matrix is not None,
                        "static_scene_contact_detected": False,
                    }
            else:
                details["static_scene_filter"] = {
                    "mount_error": self._filtered_static_sensor_mount_error,
                    "static_scene_contact_detected": False,
                }
            nonstatic_paths = list(self._collision_inventory["other_world_collision_prim_paths"])
            if self._filtered_nonstatic_sensor is not None:
                details["nonstatic_world_filter"] = self._filtered_force_details(
                    self._filtered_nonstatic_sensor,
                    nonstatic_paths,
                )
            else:
                details["nonstatic_world_filter"] = {
                    "filter_prim_paths_expr": nonstatic_paths,
                    "mount_error": self._filtered_nonstatic_sensor_mount_error,
                    "filtered_contact_detected": False,
                }
            robot_paths = list(self._collision_inventory["robot_collision_prim_paths"])
            if self._filtered_robot_sensor is not None:
                details["robot_collider_filter"] = self._filtered_force_details(
                    self._filtered_robot_sensor,
                    robot_paths,
                )
            else:
                details["robot_collider_filter"] = {
                    "filter_prim_paths_expr": robot_paths,
                    "mount_error": self._filtered_robot_sensor_mount_error,
                    "filtered_contact_detected": False,
                }
            return details
        except Exception:
            return None

    def _context(self, frame: Any) -> dict[str, Any] | None:
        local = frame.f_locals
        if "update_index" not in local or "inner_step" not in local:
            return None
        robot = local.get("robot")
        before = local.get("last_accepted_inner_root_state")
        if robot is None or before is None:
            return None
        return {
            "policy_update_index": int(local["update_index"]),
            "inner_step_index": int(local["inner_step"]),
            "root_state_before": self._tensor_rows(before),
            "root_state_pre_guard": self._tensor_rows(robot.data.root_state_w),
            "trajectory_blocking_boxes": list(local.get("trajectory_blocking_boxes") or []),
            "trajectory_guard_events": local.get("trajectory_guard_events"),
            "trajectory_guard_enabled": not bool(getattr(self._args, "disable_trajectory_guard", False)),
            "trajectory_guard_clearance_m": float(getattr(self._args, "trajectory_segment_clearance_m", 0.50)),
        }

    def _finalize_pending(self, frame: Any | None) -> None:
        pending = self._pending_step
        if pending is None:
            return
        local = {} if frame is None else frame.f_locals
        final_source = local.get("last_accepted_inner_root_state")
        final_rows = (
            self._tensor_rows(final_source)
            if final_source is not None
            else list(pending["root_state_pre_guard"])
        )
        update_index = int(pending["policy_update_index"])
        inner_step = int(pending["inner_step_index"])
        all_guard_events = list(local.get("trajectory_guard_events") or pending.get("trajectory_guard_events") or [])
        guard_events = [
            dict(event)
            for event in all_guard_events
            if int(event.get("policy_update_index", -1)) == update_index
            and int(event.get("inner_step_index", -1)) == inner_step
        ]
        events = list(pending["physx_contact_events"])
        aggregate_force_details = pending.get("aggregate_force_details") or {}
        aggregate_force = aggregate_force_details.get("max_net_force_n")
        hard = bool(aggregate_force is not None and float(aggregate_force) > HARD_CONTACT_THRESHOLD_N)
        impacted = {
            int(env_id)
            for event in events
            for env_id in list(event.get("robot_environment_ids") or [])
        }
        from scripts.t32_contact_provenance import _nearest_geometry

        agent_states: list[dict[str, Any]] = []
        before_rows = list(pending["root_state_before"])
        raw_rows = list(pending["root_state_pre_guard"])
        boxes = list(pending["trajectory_blocking_boxes"])
        compute_nearest = bool(hard or events or guard_events)
        for agent_id, final_row in enumerate(final_rows):
            before_row = before_rows[agent_id] if agent_id < len(before_rows) else None
            raw_row = raw_rows[agent_id] if agent_id < len(raw_rows) else None
            before_pos = list(before_row[:3]) if isinstance(before_row, list) and len(before_row) >= 3 else None
            raw_pos = list(raw_row[:3]) if isinstance(raw_row, list) and len(raw_row) >= 3 else None
            final_pos = list(final_row[:3]) if isinstance(final_row, list) and len(final_row) >= 3 else None
            nearest = (
                _nearest_geometry(
                    point=raw_pos or final_pos,
                    segment_start=before_pos,
                    segment_end=raw_pos or final_pos,
                    boxes=boxes,
                    limit=4,
                )
                if compute_nearest
                else []
            )
            agent_states.append(
                {
                    "agent_id": int(agent_id),
                    "environment_prim": f"/World/Env_{agent_id}",
                    "contact_involved": agent_id in impacted,
                    "root_pose_before_w": None if before_row is None else list(before_row[:7]),
                    "root_pose_pre_guard_w": None if raw_row is None else list(raw_row[:7]),
                    "root_pose_final_w": None if final_row is None else list(final_row[:7]),
                    "root_linear_velocity_before_w": None if before_row is None else list(before_row[7:10]),
                    "root_linear_velocity_pre_guard_w": None if raw_row is None else list(raw_row[7:10]),
                    "root_linear_velocity_final_w": None if final_row is None else list(final_row[7:10]),
                    "root_angular_velocity_before_w": None if before_row is None else list(before_row[10:13]),
                    "root_angular_velocity_pre_guard_w": None if raw_row is None else list(raw_row[10:13]),
                    "root_angular_velocity_final_w": None if final_row is None else list(final_row[10:13]),
                    "nearest_collision_geometry": nearest,
                }
            )
        global_step = update_index * int(self._args.steps_per_update) + inner_step + 1
        record = {
            "policy_update_index": update_index,
            "inner_step_index": inner_step,
            "global_policy_inner_step": int(global_step),
            "sim_time_s": float(global_step * float(self._args.dt)),
            "time_relative_to_u24_s": float(
                (global_step - 24 * int(self._args.steps_per_update)) * float(self._args.dt)
            ),
            "aggregate_max_net_force_n": aggregate_force,
            "aggregate_force_details": aggregate_force_details,
            "aggregate_hard_contact_over_0_20_n": hard,
            "physx_contact_events": events,
            "exact_contact_event_count": len(events),
            "trajectory_guard": {
                "enabled": bool(pending["trajectory_guard_enabled"]),
                "clearance_m": float(pending["trajectory_guard_clearance_m"]),
                "intervened": bool(guard_events),
                "events": guard_events,
                "motion_box_count": len(boxes),
            },
            "agent_states": agent_states,
        }
        self._total_policy_inner_steps += 1
        self._first_record = self._first_record or record
        self._last_record = record
        interesting = bool(hard or events or guard_events)
        if hard and self._first_hard_contact is None:
            self._first_hard_contact = record
        if interesting:
            while self._prebuffer:
                self._records.append(self._prebuffer.popleft())
            self._records.append(record)
            self._post_event_steps_remaining = 8
        elif self._post_event_steps_remaining > 0:
            self._records.append(record)
            self._post_event_steps_remaining -= 1
        else:
            self._prebuffer.append(record)
        self._pending_step = None

    def reset(self) -> None:
        self._drain_callback_events()
        self._base.reset()
        if self._filtered_static_sensor is not None:
            self._filtered_static_sensor.reset()
        if self._filtered_nonstatic_sensor is not None:
            self._filtered_nonstatic_sensor.reset()
        if self._filtered_robot_sensor is not None:
            self._filtered_robot_sensor.reset()

    def update(self, dt: float) -> Any:
        frame = self._run_frame()
        self._finalize_pending(frame)
        result = self._base.update(dt)
        if self._filtered_static_sensor is not None:
            self._filtered_static_sensor.update(dt)
        if self._filtered_nonstatic_sensor is not None:
            self._filtered_nonstatic_sensor.update(dt)
        if self._filtered_robot_sensor is not None:
            self._filtered_robot_sensor.update(dt)
        frame = self._run_frame()
        context = None if frame is None else self._context(frame)
        events = self._drain_callback_events()
        if context is None:
            return result
        aggregate_force_details = self._aggregate_force_details()
        aggregate_force = (
            None if aggregate_force_details is None else aggregate_force_details.get("max_net_force_n")
        )
        if aggregate_force is not None:
            self._max_aggregate_force_n = max(self._max_aggregate_force_n, float(aggregate_force))
        context["aggregate_force_details"] = aggregate_force_details
        context["physx_contact_events"] = events
        self._pending_step = context
        return result

    def sample(self) -> Any:
        self._finalize_pending(self._run_frame())
        return self._base.sample()

    def summary(self) -> Any:
        self._finalize_pending(self._run_frame())
        return self._base.summary()

    def finalize(self, *, core_gate_path: Path) -> dict[str, Any]:
        if self._finalized:
            return _read_json(self._output_path)
        self._finalize_pending(self._run_frame())
        self._finalized = True
        if self._last_record is not None and self._last_record not in self._records:
            self._records.append(self._last_record)
        exact_hard = bool(
            self._first_hard_contact
            and any(
                bool(event.get("exact_actor_and_collider_paths_from_physx_header"))
                for event in list(self._first_hard_contact.get("physx_contact_events") or [])
            )
        )
        hard_body_identified = bool(
            self._first_hard_contact
            and dict(self._first_hard_contact.get("aggregate_force_details") or {}).get("body_prim")
        )
        core_gate = _read_json(core_gate_path) if core_gate_path.is_file() else {}
        core_contact_force = core_gate.get("contact_force_max_n")
        inner_to_core_ratio = None
        if core_contact_force is not None and float(core_contact_force) > 0.0:
            inner_to_core_ratio = float(self._max_aggregate_force_n / float(core_contact_force))
        payload = {
            "schema": SCHEMA_PROVENANCE,
            "created_utc": _utc_now(),
            "metadata": self._metadata,
            "instrumentation_runner": str(Path(__file__).resolve()),
            "instrumentation_runner_sha256": _sha256(Path(__file__).resolve()),
            "original_e8g_runner": str(FROZEN_E8G),
            "original_e8g_runner_sha256": _sha256(FROZEN_E8G),
            "original_e8g_runner_unchanged": _sha256(FROZEN_E8G) == FROZEN_E8G_SHA256,
            "hard_contact_threshold_n": HARD_CONTACT_THRESHOLD_N,
            "threshold_changed": False,
            "recording_contract": {
                "physx_contact_callback": "subscribe_contact_report_events",
                "exact_path_decoder": "PhysicsSchemaTools.intToSdfPath",
                "aggregate_hard_contact_source": "unchanged_E8g_ContactSensor_net_forces_w",
                "per_inner_step_sensor_body_argmax": True,
                "filtered_static_scene_contact_sensor": self._filtered_static_sensor is not None,
                "filtered_static_scene_mount_error": self._filtered_static_sensor_mount_error,
                "filtered_nonstatic_world_contact_sensor": self._filtered_nonstatic_sensor is not None,
                "filtered_nonstatic_world_mount_error": self._filtered_nonstatic_sensor_mount_error,
                "filtered_robot_collider_contact_sensor": self._filtered_robot_sensor is not None,
                "filtered_robot_collider_mount_error": self._filtered_robot_sensor_mount_error,
                "pre_event_ring_steps": 8,
                "post_event_steps": 8,
                "all_policy_inner_steps_observed": True,
                "only_event_windows_retained_in_full": True,
            },
            "collision_inventory": self._collision_inventory,
            "total_policy_inner_steps_observed": int(self._total_policy_inner_steps),
            "retained_record_count": len(self._records),
            "physx_callback_header_count_all": int(self._callback_header_count),
            "physx_callback_header_count_involving_robot": int(self._callback_robot_header_count),
            "max_aggregate_contact_force_n": float(self._max_aggregate_force_n),
            "first_hard_contact": self._first_hard_contact,
            "exact_hard_contact_identified": exact_hard,
            "hard_contact_sensor_body_identified": hard_body_identified,
            "core_gate_path": str(core_gate_path),
            "core_gate_sha256": _sha256(core_gate_path) if core_gate_path.is_file() else None,
            "core_reported_contact_force_max_n": core_gate.get("contact_force_max_n"),
            "inner_step_peak_to_core_reported_ratio": inner_to_core_ratio,
            "contact_sampling_aliasing_detected": bool(
                core_contact_force is not None
                and self._max_aggregate_force_n > float(core_contact_force) + 1.0e-6
            ),
            "core_quality_safety_rejected": core_gate.get("quality_safety_rejected"),
            "diagnostic_status": (
                "fail_filtered_static_scene_sensor_mount"
                if self._filtered_static_sensor_mount_error is not None
                else (
                    "pass_exact_hard_contact_provenance"
                    if exact_hard
                    else (
                        "partial_hard_contact_body_identified_counterpart_unavailable"
                        if hard_body_identified
                        else "inconclusive_hard_contact_not_reproduced_or_no_exact_header"
                    )
                )
            ),
            "records": self._records,
            "diagnostic_only": True,
            "c2b_retry": False,
            "training_or_oracle_permission": False,
            "retrain_permission": False,
            "paper_main_table_permission": False,
            "api_notes": [
                "PhysX callback impulse is recorded in N*s; force_proxy_n divides by the configured physics dt.",
                "The unchanged aggregate ContactSensor remains the authoritative 0.20 N safety signal.",
                "The E8g core gate samples contact once per policy update; this diagnostic records every inner step and reports temporal aliasing separately.",
                "Nearest motion-box distance is an independent guard proxy and is not the PhysX counterpart identity.",
            ],
        }
        _write_json(self._output_path, payload)
        self._subscription = None
        return payload


_INSTRUMENTED_SUITES: list[_ExactContactInstrumentedSuite] = []


def _child_main() -> int:
    output_path = Path(os.environ[CHILD_OUTPUT_ENV]).resolve()
    metadata = json.loads(os.environ[CHILD_META_ENV])
    from scripts.t32_contact_provenance import assert_diagnostic_output_path

    assert_diagnostic_output_path(output_path)
    if not math.isclose(float(metadata["hard_contact_threshold_n"]), HARD_CONTACT_THRESHOLD_N, abs_tol=1.0e-12):
        raise RuntimeError("child metadata attempted to change the 0.20 N threshold")
    if _sha256(FROZEN_E8G) != FROZEN_E8G_SHA256:
        raise RuntimeError("frozen E8g source hash changed before diagnostic child import")
    spec = importlib.util.spec_from_file_location("t32_frozen_e8g_contact_diagnostic", FROZEN_E8G)
    if spec is None or spec.loader is None:
        raise RuntimeError("unable to load frozen E8g module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original_factory = module.create_city_rescue_sensor_suite

    def instrumented_factory(args: Any) -> _ExactContactInstrumentedSuite:
        base = original_factory(args)
        suite = _ExactContactInstrumentedSuite(base, args=args, output_path=output_path, metadata=metadata)
        _INSTRUMENTED_SUITES.append(suite)
        return suite

    module.create_city_rescue_sensor_suite = instrumented_factory
    sys.argv[0] = str(FROZEN_E8G)
    # Isaac's SimulationApp.close() may tear down the embedded runtime before
    # control reliably returns to this wrapper.  The old implementation called
    # module.main() and attempted to write provenance afterwards, producing a
    # complete core gate but no sidecar.  Defer only the close call in this
    # diagnostic process, finalize while PhysX/Python are still alive, then run
    # the exact original close call.  The frozen E8g source remains unchanged.
    original_close = module.cf2x.simulation_app.close
    deferred_close_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def deferred_close(*args: Any, **kwargs: Any) -> None:
        deferred_close_calls.append((tuple(args), dict(kwargs)))

    module.cf2x.simulation_app.close = deferred_close
    error: BaseException | None = None
    try:
        module.main()
    except BaseException as exc:
        error = exc
    core_gate_path = output_path.parent / "gate_decision.json"
    try:
        if _INSTRUMENTED_SUITES:
            _INSTRUMENTED_SUITES[-1].finalize(core_gate_path=core_gate_path)
        else:
            _write_json(
                output_path,
                {
                    "schema": SCHEMA_PROVENANCE,
                    "created_utc": _utc_now(),
                    "metadata": metadata,
                    "diagnostic_status": "fail_instrumented_sensor_factory_not_reached",
                    "error": None if error is None else repr(error),
                    "diagnostic_only": True,
                    "c2b_retry": False,
                    "training_or_oracle_permission": False,
                },
            )
    except Exception as finalize_error:
        _write_json(
            output_path,
            {
                "schema": SCHEMA_PROVENANCE,
                "created_utc": _utc_now(),
                "metadata": metadata,
                "diagnostic_status": "fail_contact_provenance_finalize",
                "error": repr(finalize_error),
                "traceback": traceback.format_exc(),
                "diagnostic_only": True,
                "c2b_retry": False,
                "training_or_oracle_permission": False,
            },
        )
        if error is None:
            error = finalize_error
    finally:
        module.cf2x.simulation_app.close = original_close
        try:
            if deferred_close_calls:
                close_args, close_kwargs = deferred_close_calls[-1]
                original_close(*close_args, **close_kwargs)
            else:
                original_close(wait_for_replicator=False, skip_cleanup=True)
        except TypeError:
            original_close()
    if error is not None:
        raise error
    return 0


def main() -> int:
    if os.environ.get(CHILD_MODE_ENV) == "1":
        return _child_main()
    return _outer_main()


if __name__ == "__main__":
    raise SystemExit(main())
