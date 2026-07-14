#!/usr/bin/env python3
"""Build and validate the isolated r7 City G1T1 discovery dispatch."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
AUTHORITY = PLAN / "T32_ACTIVE_DOCUMENT_AUTHORITY_2026-07-12.json"
MACHINE = PLAN / "T32_MACHINE_CONTRACT_2026-07-11.json"
REGISTRY = PLAN / "EXPERIMENT_REGISTRY.yaml"
STATUS = PLAN / "CURRENT_STATUS.json"
SCHEMA = "md_qd_swarm_t32_city_only_c3_r7_g1t1_discovery_dispatch_v1"
STATUS_VALUE = "city_only_r7_g1t1_discovery_dispatch_constructed_cpu_gates_pending"
JOB_ID = "city_only_c3_seed2026079701_g1t1"


class G1DispatchError(ValueError):
    """Raised when the isolated G1 discovery contract is stale or unsafe."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise G1DispatchError(f"missing bound file: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise G1DispatchError(f"expected JSON object: {path}")
    return value


def _payload_sha(payload: dict[str, Any]) -> str:
    body = {key: value for key, value in payload.items() if key != "payload_sha256"}
    encoded = json.dumps(body, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise G1DispatchError(f"refusing to overwrite immutable dispatch: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=True, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _bound(row: dict[str, Any]) -> bool:
    path = Path(str(row.get("path") or ""))
    return path.is_file() and str(row.get("sha256") or "") == _sha(path)


def _repo_not_f(path: Path, label: str) -> None:
    resolved = path.resolve()
    if resolved.drive.upper() == "F:" or not resolved.is_relative_to(ROOT.resolve()):
        raise G1DispatchError(f"{label} must be inside the repository and outside F:")


def _source_job(source_dispatch: dict[str, Any]) -> dict[str, Any]:
    rows = [dict(row) for row in list(source_dispatch.get("jobs") or []) if str(row.get("job_id") or "") == JOB_ID]
    if len(rows) != 1:
        raise G1DispatchError("source r7 dispatch does not contain one G1T1 job")
    job = rows[0]
    if (
        job.get("layout_id") != "RIVERMARK_CITY"
        or int(job.get("base_seed", -1)) != 2026079701
        or job.get("scenario_cell_id") != "G1T1"
        or job.get("geometry_owner") != "G1"
        or job.get("runtime_overlay") != "T1_F4_F5"
        or job.get("within_city_only") is not True
        or job.get("map_disjoint") is not False
        or "G1T0=G1T1 exact" not in str(job.get("target_pairing") or "")
    ):
        raise G1DispatchError("source r7 G1T1 identity or target-pairing contract drifted")
    return job


def build(*, source_dispatch_path: Path, g0_slate_audit_path: Path, output: Path) -> dict[str, Any]:
    source_dispatch_path = source_dispatch_path.resolve()
    g0_slate_audit_path = g0_slate_audit_path.resolve()
    output = output.resolve()
    _repo_not_f(source_dispatch_path, "source dispatch")
    _repo_not_f(g0_slate_audit_path, "G0 slate audit")
    _repo_not_f(output, "derived dispatch")
    if output.exists() or output.parent.exists():
        raise G1DispatchError("derived dispatch must use a new immutable output root")
    source_dispatch = _read(source_dispatch_path)
    source_job = _source_job(source_dispatch)
    g0_slate = _read(g0_slate_audit_path)
    if (
        g0_slate.get("schema") != "md_qd_swarm_t32_city_only_c3_r7_g0t1_four_action_slate_audit_v1"
        or g0_slate.get("gate_status") != "pass_city_only_c3_r7_g0t1_four_action_forced_slate"
        or g0_slate.get("strict_execution_and_label_chain_pass") is not True
        or g0_slate.get("nondefault_return_difference_observed") is not True
    ):
        raise G1DispatchError("passing r7 G0T1 four-action slate is required")
    runtime_source = dict(source_dispatch.get("runtime") or {})
    checkpoint_source = dict(source_dispatch.get("checkpoints") or {})
    runtime = {
        "isaac_python": dict(runtime_source.get("isaac_python") or {}),
        "e8g_runner": dict(runtime_source.get("e8g_runner") or {}),
        "candidate_discovery_runner": _binding(ROOT / "scripts" / "run_t32_c3_candidate_discovery.py"),
        "forced_return_runner": _binding(ROOT / "scripts" / "run_t32_c3_forced_return_label.py"),
    }
    checkpoints = {
        name: dict(checkpoint_source.get(name) or {})
        for name in ("c1b_warm_start", "descriptor_cell_ranker", "base_policy", "e8g_gate")
    }
    if not all(_bound(row) for row in runtime.values()) or not all(_bound(row) for row in checkpoints.values()):
        raise G1DispatchError("source runtime or checkpoint binding drifted")
    if _read(Path(str(checkpoints["e8g_gate"]["path"]))).get("gate_status") != "pass":
        raise G1DispatchError("E8g gate is not passing")
    inputs = copy.deepcopy(dict(source_job.get("inputs") or {}))
    required_inputs = ("public_manifest", "hidden_manifest_evaluator_only", "adapter_binding", "adapter_verification")
    if any(not _bound(dict(inputs.get(name) or {})) for name in required_inputs):
        raise G1DispatchError("source G1 target or adapter binding drifted")
    output_root = output.parent
    output_root.mkdir(parents=True, exist_ok=False)
    registry_snapshot = output_root / "experiment_registry_at_dispatch_snapshot.json"
    status_snapshot = output_root / "current_status_at_dispatch_snapshot.json"
    shutil.copyfile(REGISTRY, registry_snapshot)
    shutil.copyfile(STATUS, status_snapshot)
    job = {
        **copy.deepcopy(source_job),
        "layout_split_role": "fresh_city_train_pilot_not_gradient_data",
        "output_dir": str(output_root / "runs" / "seed2026079701" / "g1t1"),
        "inputs": inputs,
    }
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "status": STATUS_VALUE,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_r7_dispatch": _binding(source_dispatch_path),
        "source_r7_dispatch_payload_sha256": source_dispatch.get("payload_sha256"),
        "g0t1_four_action_slate_audit": _binding(g0_slate_audit_path),
        "active_document_authority": _binding(AUTHORITY),
        "machine_contract": _binding(MACHINE),
        "current_status_at_dispatch": _binding(status_snapshot),
        "experiment_registry_at_dispatch": _binding(registry_snapshot),
        "runtime": runtime,
        "checkpoints": checkpoints,
        "candidate_sampling": {
            "k": 4,
            "include_heuristic_default": True,
            "minimum_runtime_opportunity_candidates": 2,
            "minimum_hard_negative_candidates": 1,
            "exploration_count": 0,
            "teacher_score_sampling_allowed": False,
        },
        "runtime_control_contract": copy.deepcopy(dict(source_dispatch.get("runtime_control_contract") or {})),
        "budget": {
            **copy.deepcopy(dict(source_dispatch.get("budget") or {})),
            "maximum_parallel_isaac_processes": 1,
            "maximum_retries_per_row": 0,
        },
        "return_contract": copy.deepcopy(dict(source_dispatch.get("return_contract") or {})),
        "jobs": [job],
        "execution_boundary": {
            "scene": "RIVERMARK_CITY",
            "within_city_only": True,
            "map_disjoint_claim": False,
            "cross_map_claim": False,
            "generalization_claim": False,
            "snapshot_clone": False,
            "replay_mode": "replay_from_episode_start",
            "formal_matched_state_oracle_claim": False,
            "formal_rl_claim": False,
            "formal_qd_claim": False,
            "validation64_allowed": False,
            "blind128_allowed": False,
        },
        "permissions": {
            "g1t1_discovery_after_authorization": False,
            "forced_actions_after_strict_discovery": False,
            "second_seed": False,
            "full_c3_collection": False,
            "c3_training": False,
            "c4": False,
            "c5": False,
            "validation64": False,
            "blind128": False,
        },
        "claim_boundary": "One separately authorized City-only r7 G1T1 discovery dispatch. It does not modify the r7 source dispatch or authorize forced returns, collection, C3 training, RL, QD, validation, blind, map-disjoint, or generalization claims.",
    }
    payload["payload_sha256"] = _payload_sha(payload)
    try:
        _write_new(output, payload)
        return payload
    except BaseException:
        raise


def validate(path: Path) -> dict[str, Any]:
    path = path.resolve()
    value = _read(path)
    if value.get("schema") != SCHEMA or value.get("status") != STATUS_VALUE:
        raise G1DispatchError("wrong r7 G1T1 dispatch schema/status")
    if str(value.get("payload_sha256") or "") != _payload_sha(value):
        raise G1DispatchError("derived G1 dispatch payload hash is stale")
    for name, expected in (("active_document_authority", AUTHORITY), ("machine_contract", MACHINE)):
        if dict(value.get(name) or {}) != _binding(expected):
            raise G1DispatchError(f"{name} binding is stale")
    for name, expected_filename in (("current_status_at_dispatch", "current_status_at_dispatch_snapshot.json"), ("experiment_registry_at_dispatch", "experiment_registry_at_dispatch_snapshot.json")):
        row = dict(value.get(name) or {})
        snapshot_path = Path(str(row.get("path") or ""))
        if not _bound(row) or snapshot_path.resolve() != path.parent / expected_filename:
            raise G1DispatchError(f"{name} snapshot binding is stale or outside the derived dispatch root")
    source_dispatch = dict(value.get("source_r7_dispatch") or {})
    source_path = Path(str(source_dispatch.get("path") or ""))
    if not _bound(source_dispatch) or not source_path.is_file() or _read(source_path).get("payload_sha256") != value.get("source_r7_dispatch_payload_sha256"):
        raise G1DispatchError("immutable source r7 dispatch binding is stale")
    slate = dict(value.get("g0t1_four_action_slate_audit") or {})
    if not _bound(slate):
        raise G1DispatchError("G0 slate audit binding is stale")
    slate_payload = _read(Path(str(slate["path"])))
    if slate_payload.get("gate_status") != "pass_city_only_c3_r7_g0t1_four_action_forced_slate":
        raise G1DispatchError("G0 slate gate no longer passes")
    runtime = dict(value.get("runtime") or {})
    checkpoints = dict(value.get("checkpoints") or {})
    if set(runtime) != {"isaac_python", "e8g_runner", "candidate_discovery_runner", "forced_return_runner"} or not all(_bound(dict(row)) for row in runtime.values()):
        raise G1DispatchError("runtime binding is incomplete or stale")
    if set(checkpoints) != {"c1b_warm_start", "descriptor_cell_ranker", "base_policy", "e8g_gate"} or not all(_bound(dict(row)) for row in checkpoints.values()):
        raise G1DispatchError("checkpoint binding is incomplete or stale")
    jobs = [dict(row) for row in list(value.get("jobs") or [])]
    if len(jobs) != 1:
        raise G1DispatchError("derived dispatch must contain exactly one job")
    job = jobs[0]
    if (
        job.get("job_id") != JOB_ID or job.get("layout_id") != "RIVERMARK_CITY"
        or int(job.get("base_seed", -1)) != 2026079701 or job.get("scenario_cell_id") != "G1T1"
        or job.get("geometry_owner") != "G1" or job.get("runtime_overlay") != "T1_F4_F5"
        or job.get("within_city_only") is not True or job.get("map_disjoint") is not False
        or "G1T0=G1T1 exact" not in str(job.get("target_pairing") or "")
    ):
        raise G1DispatchError("derived G1 job identity or target-pairing contract is invalid")
    if any(f"L{number}" in json.dumps(value) for number in range(10)):
        raise G1DispatchError("retired L0-L9 token leaked into derived G1 dispatch")
    if any(not _bound(dict(dict(job.get("inputs") or {}).get(name) or {})) for name in ("public_manifest", "hidden_manifest_evaluator_only", "adapter_binding", "adapter_verification")):
        raise G1DispatchError("G1 target or adapter binding is stale")
    sampling = dict(value.get("candidate_sampling") or {})
    if sampling != {"k": 4, "include_heuristic_default": True, "minimum_runtime_opportunity_candidates": 2, "minimum_hard_negative_candidates": 1, "exploration_count": 0, "teacher_score_sampling_allowed": False}:
        raise G1DispatchError("fixed four-action CandidateSet contract changed")
    budget = dict(value.get("budget") or {})
    if int(budget.get("candidate_discovery_policy_updates", -1)) != 120 or int(budget.get("steps_per_update", -1)) != 80 or int(budget.get("maximum_parallel_isaac_processes", -1)) != 1 or int(budget.get("maximum_retries_per_row", -1)) != 0:
        raise G1DispatchError("U120/single-lane/no-retry budget changed")
    weights = dict(dict(value.get("return_contract") or {}).get("weights") or {})
    if float(weights.get("qd_score", -1.0)) != 0.0 or float(weights.get("duplicate_coverage", -1.0)) != 0.0:
        raise G1DispatchError("QD/F6 weights must remain zero")
    permissions = dict(value.get("permissions") or {})
    if any(value is not False for value in permissions.values()):
        raise G1DispatchError("derived dispatch may not enable execution or downstream phases")
    output = Path(str(job.get("output_dir") or "")).resolve()
    _repo_not_f(output, "G1 job output")
    if output != path.parent / "runs" / "seed2026079701" / "g1t1":
        raise G1DispatchError("G1 job output is not isolated under the derived dispatch root")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build")
    build_parser.add_argument("--source-dispatch", type=Path, required=True)
    build_parser.add_argument("--g0-slate-audit", type=Path, required=True)
    build_parser.add_argument("--output", type=Path, required=True)
    validate_parser = sub.add_parser("validate")
    validate_parser.add_argument("--job-manifest", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build":
        payload = build(source_dispatch_path=args.source_dispatch, g0_slate_audit_path=args.g0_slate_audit, output=args.output)
        print(json.dumps({"output": str(args.output.resolve()), "payload_sha256": payload["payload_sha256"]}, indent=2))
    else:
        payload = validate(args.job_manifest)
        print(json.dumps({"status": payload["status"], "payload_sha256": payload["payload_sha256"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
