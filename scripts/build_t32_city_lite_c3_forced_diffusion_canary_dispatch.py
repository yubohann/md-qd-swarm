#!/usr/bin/env python3
"""Build or validate the isolated City-Lite forced-diffusion canary dispatch.

The canary is deliberately not a one-seed paired cohort.  It exists only to
prove that the route chain selected during discovery is the exact public route
chain executed by the diffusion forced replay.  Its immutable action order is
discovery, matched fixed default, then diffusion; descriptor and F9 are absent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import shutil
import tempfile
from typing import Any

import build_t32_city_lite_c3_dispatch as paired
import derive_t32_rivermark_city_lite as city_lite
from method.t32_qd_rl.closed_loop_labels import C3_RETURN_WEIGHT_CONTRACT, C3_RETURN_WEIGHTS


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_t32_city_lite_c3_forced_diffusion_canary_dispatch_v1"
SEED_SCHEMA = "md_qd_swarm_t32_city_lite_forced_diffusion_canary_seed_allocation_v1"
CANARY_SCHEMA = "md_qd_swarm_t32_city_lite_forced_diffusion_canary_v1"
ACTION_AUTHORIZATION_SCHEMA = paired.ACTION_AUTHORIZATION_SCHEMA
SCENE_ID = city_lite.SCENE_ID
ALLOWED_ACTIONS = {
    ("candidate_discovery", None): "candidate_discovery",
    ("forced_return", 0): "heuristic_default",
    ("forced_return", 1): "diffusion_opportunity",
}
FORBIDDEN_ACTION_INDICES = (2, 3)
FORBIDDEN_PATH_TOKENS = frozenset({
    *paired.FORBIDDEN_PATH_TOKENS,
    *paired.FORBIDDEN_VERSION_TOKENS,
    "v14", "validation64", "blind128",
})


class CanaryDispatchError(ValueError):
    """Raised when an isolated canary dispatch is stale or over-broad."""


def _read(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CanaryDispatchError(f"cannot read JSON: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise CanaryDispatchError(f"expected JSON object: {path}")
    return value


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path, *, final_path: Path | None = None) -> dict[str, Any]:
    path = path.resolve()
    return {
        "path": str((final_path or path).resolve()),
        "sha256": _sha(path),
        "size_bytes": path.stat().st_size,
    }


def _same(binding: dict[str, Any], path: Path) -> bool:
    path = path.resolve()
    return (
        path.is_file()
        and str(binding.get("path") or "") == str(path)
        and str(binding.get("sha256") or "") == _sha(path)
        and int(binding.get("size_bytes", -1)) == path.stat().st_size
    )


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


def _payload_sha256(payload: dict[str, Any]) -> str:
    normalized = dict(payload)
    normalized.pop("payload_sha256", None)
    return hashlib.sha256(
        json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def _reject(path: Path, label: str, *, project_local: bool = True) -> Path:
    try:
        value = path.resolve()
    except OSError as exc:
        raise CanaryDispatchError(f"cannot resolve {label}: {path}") from exc
    if project_local:
        try:
            value.relative_to(ROOT.resolve())
        except ValueError as exc:
            raise CanaryDispatchError(f"{label} must be inside the project root") from exc
    if value.drive.upper() == "F:" or any(token in str(value).lower() for token in FORBIDDEN_PATH_TOKENS):
        raise CanaryDispatchError(f"{label} contains a forbidden historical token")
    return value


def _validate_seed_allocation(path: Path, seed: int) -> dict[str, Any]:
    path = _reject(path, "canary seed allocation")
    payload = _read(path)
    consumed = [int(value) for value in payload.get("consumed_or_historical_seeds") or []]
    if (
        payload.get("schema") != SEED_SCHEMA
        or str(payload.get("allocation_version") or "") != "city_lite_c3_forced_diffusion_canary_v1"
        or not str(payload.get("canary_id") or "")
        or int(payload.get("canary_seed", -1)) != seed
        or payload.get("formal_paired_cohort") is not False
        or seed in consumed
        or seed in paired.KNOWN_HISTORICAL_SEEDS
    ):
        raise CanaryDispatchError("seed allocation is not a fresh isolated canary allocation")
    return payload


def _action_role(action_kind: str, action_index: int | None) -> str:
    role = ALLOWED_ACTIONS.get((action_kind, action_index))
    if role is None:
        raise CanaryDispatchError("canary allows only discovery, default, and diffusion action 1")
    return role


def _command_plan(*, manifest_path: Path, job_id: str, output: Path, isaac_python: Path) -> dict[str, Any]:
    discovery = [
        str(isaac_python), str(paired.DISCOVERY), "--job-manifest", str(manifest_path),
        "--job-id", job_id, "--output-dir", str(output), "--command-only",
    ]
    default_result = output / "forced_returns" / "action_00" / "c3_forced_return_result.json"
    actions: list[dict[str, Any]] = []
    for index, role in ((0, "heuristic_default"), (1, "diffusion_opportunity")):
        action_output = output / "forced_returns" / f"action_{index:02d}"
        command = [
            str(isaac_python), str(paired.FORCED), "--job-manifest", str(manifest_path),
            "--discovery-result", str(output / "c3_candidate_discovery_result.json"),
            "--action-index", str(index), "--output-dir", str(action_output),
        ]
        if index == 1:
            command.extend(["--baseline-result", str(default_result)])
        command.append("--command-only")
        # The shared forced-return runner validates opportunity lineage from
        # this exact contract field.  Without it the bound diffusion action is
        # incorrectly treated as a non-opportunity action even though
        # discovery correctly attaches its source-family lineage.
        actions.append({
            "action_index": index,
            "expected_role": role,
            "opportunity_family": role if role == "diffusion_opportunity" else None,
            "command_only": command,
        })
    return {
        "discovery_command_only": discovery,
        "forced_action_order": actions,
        "execution_order": ["candidate_discovery", "heuristic_default", "diffusion_opportunity"],
        "execution_stages": [
            {"stage": "candidate_discovery", "action_index": None, "parallelism": 1},
            {"stage": "heuristic_default", "action_index": 0, "parallelism": 1},
            {"stage": "diffusion_opportunity", "action_index": 1, "parallelism": 1},
        ],
        "forbidden_action_indices": list(FORBIDDEN_ACTION_INDICES),
        "fresh_episode_start_for_every_action": True,
        "retry_count": 0,
        "automatic_follow_up": False,
        "semantic_success_requirement": {
            "candidate_set_bound_proposal_route": True,
            "executed_route_hash_equals_bound_proposal_route_hash": True,
            "endpoint_only_substitution": False,
        },
    }


def build(
    *,
    output_root: Path,
    scene_contract: Path,
    runtime_admission: Path,
    target_contract: Path,
    seed_allocation: Path,
    runtime_control_contract: Path,
    seed: int,
    scenario_cell: str,
    isaac_python: Path,
    e8g_runner: Path,
    descriptor_ranker: Path,
    device: str,
) -> dict[str, Any]:
    output_root = _reject(output_root, "canary dispatch output")
    if output_root.exists():
        raise CanaryDispatchError("canary dispatch output must be new")
    if scenario_cell != "G0T1":
        raise CanaryDispatchError("isolated forced-diffusion canary is G0T1 only")
    device = paired._cuda_device(device)
    scene_contract = _reject(scene_contract, "scene contract")
    runtime_admission = _reject(runtime_admission, "runtime admission")
    target_contract = _reject(target_contract, "target contract")
    seed_allocation = _reject(seed_allocation, "seed allocation")
    runtime_control_contract = _reject(runtime_control_contract, "runtime control")
    city_lite.validate_contract(scene_contract)
    paired._validate_admission(runtime_admission, scene_contract)
    allocation = _validate_seed_allocation(seed_allocation, seed)
    _, target_pair = paired._validate_target_contract(
        target_contract, scene_contract_path=scene_contract, admission_path=runtime_admission,
        seed=seed, scenario_cell=scenario_cell,
    )
    runtime_control = paired._validate_runtime_control(runtime_control_contract)
    explicit = {
        "isaac_python": _reject(isaac_python, "Isaac Python", project_local=False),
        "e8g_runner": _reject(e8g_runner, "E8g runner"),
        "descriptor_cell_ranker": _reject(descriptor_ranker, "descriptor ranker"),
    }
    if any(not path.is_file() for path in explicit.values()):
        raise CanaryDispatchError("required canary runtime input is missing")
    runner_cli = paired._runner_cli_contract()
    runner_contract = paired._city_lite_c3_runner_contract(explicit["e8g_runner"])
    staging = output_root.parent / f".{output_root.name}.staging-{os.getpid()}"
    if staging.exists():
        raise CanaryDispatchError("canary dispatch staging path already exists")
    staging.mkdir(parents=True)
    try:
        manifest_path = output_root / "city_lite_c3_forced_diffusion_canary_dispatch.json"
        job_id = f"city_lite_v1_canary_seed{seed}_{scenario_cell.lower()}"
        job_output = output_root / "runs" / f"seed{seed}" / scenario_cell.lower()
        manifest = {
            "schema": SCHEMA,
            "status": "city_lite_forced_diffusion_canary_dispatch_constructed_permissions_closed",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "study_id": "t32_city_lite_public_route_regret_forced_diffusion_semantic_canary",
            "scene_id": SCENE_ID,
            "scene_contract": _binding(scene_contract),
            "runtime_admission": _binding(runtime_admission),
            "target_adapter_contract": _binding(target_contract),
            "seed_allocation": _binding(seed_allocation),
            "canary": {
                "schema": CANARY_SCHEMA,
                "canary_id": str(allocation["canary_id"]),
                "seed": seed,
                "scenario_cell_id": scenario_cell,
                "formal_paired_cohort": False,
                "allowed_actions": [
                    {"kind": kind, "index": index, "role": role}
                    for (kind, index), role in ALLOWED_ACTIONS.items()
                ],
                "forbidden_action_indices": list(FORBIDDEN_ACTION_INDICES),
            },
            "runtime_control_source": _binding(runtime_control_contract),
            "runtime": {
                "isaac_python": _binding(explicit["isaac_python"]),
                "e8g_runner": _binding(explicit["e8g_runner"]),
                "device": device,
                "city_lite_c3_runner_contract": runner_contract,
                "candidate_discovery_runner": _binding(paired.DISCOVERY),
                "forced_return_runner": _binding(paired.FORCED),
                "dispatch_loader": _binding(paired.LOADER),
                "dispatch_builder": _binding(Path(__file__).resolve()),
                "runner_cli_contract": runner_cli,
            },
            "checkpoints": {"descriptor_cell_ranker": _binding(explicit["descriptor_cell_ranker"])},
            "candidate_sampling": paired.candidate_policy(),
            "population_contract": {"uav_count": 8, "target_count": 32},
            "budget": {
                "candidate_discovery_policy_updates": 500,
                "forced_return_policy_updates": 500,
                "steps_per_update": 80,
                "runtime_period_updates": 24,
                "runtime_min_age_updates": 0,
                "runtime_max_decisions": 3,
                "runtime_agent_cooldown_decisions": 2,
                "control_response_max_updates": 5,
                "maximum_parallel_isaac_processes": 1,
                "maximum_parallel_per_block": 1,
                "maximum_retries_per_row": 0,
                "maximum_forced_actions_per_decision": 2,
            },
            "return_contract": {
                "name": C3_RETURN_WEIGHT_CONTRACT,
                "weights": asdict(C3_RETURN_WEIGHTS),
                "primary_metric": "auc_confirmed_u220",
                "primary_horizon_updates": paired.EARLY_EFFICIENCY_HORIZON_UPDATES,
                "terminal_u500_policy": "hard_non_regression_only",
            },
            "runtime_control_contract": runtime_control,
            "jobs": [{
                "job_id": job_id,
                "layout_id": SCENE_ID,
                "layout_split_role": "isolated_forced_diffusion_semantic_canary_not_paired_or_training",
                "within_city_lite_only": True,
                "map_disjoint": False,
                "base_seed": seed,
                "scenario_cell_id": scenario_cell,
                "geometry_owner": "G0",
                "runtime_overlay": "T1_F4_F5",
                "inputs": {
                    "public_manifest": dict(target_pair["public_manifest"]),
                    "hidden_manifest_evaluator_only": dict(target_pair["hidden_manifest_evaluator_only"]),
                },
                "output_dir": str(job_output),
            }],
            "command_plan": _command_plan(
                manifest_path=manifest_path, job_id=job_id, output=job_output,
                isaac_python=explicit["isaac_python"],
            ),
            "execution_boundary": {
                "scene": SCENE_ID,
                "city_lite_only": True,
                "replay_mode": "replay_from_episode_start",
                "snapshot_clone": False,
                "formal_paired_cohort": False,
                "descriptor_or_f9": False,
                "validation64_allowed": False,
                "blind128_allowed": False,
            },
            "permissions": {
                "command_only_preflight": True,
                "paired_block_rollout": False,
                "isolated_semantic_canary_rollout": False,
                "descriptor_forced_return": False,
                "f9_forced_return": False,
                "formal_collection": False,
                "c3_training": False,
                "c4": False,
                "c5": False,
                "validation64": False,
                "blind128": False,
            },
            "claim_boundary": "One fresh City-Lite route-semantic canary only. It may test discovery → same-seed default → bound-route diffusion, but is not paired family headroom, selector data, collection, training, C4/C5, validation, sealed-final or full-City evidence.",
        }
        manifest["payload_sha256"] = _payload_sha256(manifest)
        _atomic(staging / manifest_path.name, manifest)
        _atomic(staging / "dispatch_build_receipt.json", {
            "schema": "md_qd_swarm_t32_city_lite_forced_diffusion_canary_dispatch_receipt_v1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "dispatch": _binding(staging / manifest_path.name, final_path=manifest_path),
            "isaac_started": False,
            "long_rollout_started": False,
        })
        os.replace(staging, output_root)
        return validate(manifest_path)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def validate(path: Path) -> dict[str, Any]:
    path = _reject(path, "canary dispatch")
    manifest = _read(path)
    if (
        manifest.get("schema") != SCHEMA
        or manifest.get("status") != "city_lite_forced_diffusion_canary_dispatch_constructed_permissions_closed"
        or manifest.get("scene_id") != SCENE_ID
        or manifest.get("payload_sha256") != _payload_sha256(manifest)
        or dict(manifest.get("candidate_sampling") or {}) != paired.candidate_policy()
        or dict(manifest.get("runtime_control_contract") or {}) != paired.expected_runtime_control()
        or dict(dict(manifest.get("runtime") or {}).get("runner_cli_contract") or {}) != paired._runner_cli_contract()
    ):
        raise CanaryDispatchError("canary dispatch schema, source, candidate, or controller contract failed")
    runtime = dict(manifest.get("runtime") or {})
    device = paired._cuda_device(str(runtime.get("device") or ""))
    bindings = [
        ("scene contract", manifest.get("scene_contract"), True),
        ("runtime admission", manifest.get("runtime_admission"), True),
        ("target contract", manifest.get("target_adapter_contract"), True),
        ("seed allocation", manifest.get("seed_allocation"), True),
        ("runtime control", manifest.get("runtime_control_source"), True),
        ("Isaac Python", runtime.get("isaac_python"), False),
        ("E8g runner", runtime.get("e8g_runner"), True),
        ("candidate discovery runner", runtime.get("candidate_discovery_runner"), True),
        ("forced return runner", runtime.get("forced_return_runner"), True),
        ("dispatch loader", runtime.get("dispatch_loader"), True),
        *[(f"checkpoint {name}", value, True) for name, value in dict(manifest.get("checkpoints") or {}).items()],
    ]
    for label, binding, project_local in bindings:
        source = _reject(Path(str(dict(binding or {}).get("path") or "")), label, project_local=project_local)
        if not _same(dict(binding or {}), source):
            raise CanaryDispatchError(f"canary source binding drifted: {label}")
    scene_path = Path(str(dict(manifest["scene_contract"])["path"]))
    admission_path = Path(str(dict(manifest["runtime_admission"])["path"]))
    target_path = Path(str(dict(manifest["target_adapter_contract"])["path"]))
    allocation_path = Path(str(dict(manifest["seed_allocation"])["path"]))
    city_lite.validate_contract(scene_path)
    paired._validate_admission(admission_path, scene_path)
    jobs = [dict(row) for row in manifest.get("jobs") or []]
    if len(jobs) != 1:
        raise CanaryDispatchError("canary dispatch must contain exactly one job")
    job = jobs[0]
    seed = int(job.get("base_seed", -1))
    scenario = str(job.get("scenario_cell_id") or "")
    allocation = _validate_seed_allocation(allocation_path, seed)
    paired._validate_target_contract(
        target_path, scene_contract_path=scene_path, admission_path=admission_path,
        seed=seed, scenario_cell=scenario,
    )
    job_id = f"city_lite_v1_canary_seed{seed}_{scenario.lower()}"
    output = _reject(Path(str(job.get("output_dir") or "")), "canary output")
    expected_command = _command_plan(
        manifest_path=path, job_id=job_id, output=output,
        isaac_python=Path(str(dict(runtime["isaac_python"])["path"])),
    )
    expected_canary = {
        "schema": CANARY_SCHEMA,
        "canary_id": str(allocation["canary_id"]),
        "seed": seed,
        "scenario_cell_id": "G0T1",
        "formal_paired_cohort": False,
        "allowed_actions": [
            {"kind": kind, "index": index, "role": role}
            for (kind, index), role in ALLOWED_ACTIONS.items()
        ],
        "forbidden_action_indices": list(FORBIDDEN_ACTION_INDICES),
    }
    expected_permissions = {
        "command_only_preflight": True,
        "paired_block_rollout": False,
        "isolated_semantic_canary_rollout": False,
        "descriptor_forced_return": False,
        "f9_forced_return": False,
        "formal_collection": False,
        "c3_training": False,
        "c4": False,
        "c5": False,
        "validation64": False,
        "blind128": False,
    }
    budget = dict(manifest.get("budget") or {})
    return_contract = dict(manifest.get("return_contract") or {})
    if (
        job.get("job_id") != job_id
        or job.get("layout_id") != SCENE_ID
        or job.get("layout_split_role") != "isolated_forced_diffusion_semantic_canary_not_paired_or_training"
        or scenario != "G0T1"
        or seed in paired.KNOWN_HISTORICAL_SEEDS
        or device != str(runtime.get("device") or "")
        or dict(manifest.get("canary") or {}) != expected_canary
        or dict(manifest.get("permissions") or {}) != expected_permissions
        or dict(manifest.get("command_plan") or {}) != expected_command
        or int(budget.get("maximum_parallel_isaac_processes", -1)) != 1
        or int(budget.get("maximum_parallel_per_block", -1)) != 1
        or int(budget.get("maximum_retries_per_row", -1)) != 0
        or int(budget.get("maximum_forced_actions_per_decision", -1)) != 2
        or str(return_contract.get("name") or "") != C3_RETURN_WEIGHT_CONTRACT
        or dict(return_contract.get("weights") or {}) != asdict(C3_RETURN_WEIGHTS)
        or return_contract.get("primary_metric") != "auc_confirmed_u220"
        or int(return_contract.get("primary_horizon_updates", -1)) != paired.EARLY_EFFICIENCY_HORIZON_UPDATES
        or return_contract.get("terminal_u500_policy") != "hard_non_regression_only"
    ):
        raise CanaryDispatchError("canary execution, action boundary, budget, or return contract failed")
    return manifest


def authorize_action(
    *,
    output_path: Path,
    manifest_path: Path,
    job_id: str,
    action_kind: str,
    action_index: int | None,
    action_output: Path,
    physical_smoke_path: Path,
    current_status_path: Path,
) -> dict[str, Any]:
    manifest_path = _reject(manifest_path, "canary authorization dispatch")
    manifest = validate(manifest_path)
    job = next((dict(row) for row in manifest["jobs"] if row.get("job_id") == job_id), None)
    if job is None:
        raise CanaryDispatchError("canary authorization job is missing")
    role = _action_role(action_kind, action_index)
    action_output = _reject(action_output, "canary action output")
    root = Path(str(job["output_dir"])).resolve()
    expected_output = root if action_kind == "candidate_discovery" else root / "forced_returns" / f"action_{action_index:02d}"
    if action_output != expected_output:
        raise CanaryDispatchError("canary authorization output differs from immutable action shard")
    output_path = _reject(output_path, "canary authorization output")
    if output_path != action_output / "c3_one_action_authorization.json" or output_path.exists():
        raise CanaryDispatchError("canary authorization must be new and live inside its action shard")
    status_path = _reject(current_status_path, "current status")
    smoke_path = _reject(physical_smoke_path, "physical smoke")
    paired._validate_physical_smoke(smoke_path, manifest=manifest)
    permission = dict(_read(status_path).get("current_permission") or {})
    if (
        permission.get("city_lite_paired_g0t1_allowed") is not False
        or permission.get("city_lite_same_contract_physical_smoke_allowed") is not False
    ):
        raise CanaryDispatchError("canary authorization forbids any broad live permission")
    entrypoint = paired.DISCOVERY if action_kind == "candidate_discovery" else paired.FORCED
    payload = {
        "schema": ACTION_AUTHORIZATION_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "pass_city_lite_c3_one_action_authorization",
        "dispatch_manifest": _binding(manifest_path),
        "dispatch_payload_sha256": str(manifest["payload_sha256"]),
        "job_id": job_id,
        "action": {"kind": action_kind, "index": action_index, "role": role, "output_dir": str(action_output)},
        "entrypoint": _binding(entrypoint),
        "physical_smoke": _binding(smoke_path),
        "current_status": _binding(status_path),
        "authorization_scope": {"one_isaac_process": True, "retry": 0, "automatic_follow_up": False},
        "claim_boundary": "Exactly one isolated City-Lite canary action; no retry, automatic follow-up, paired cohort, collection, training, C4/C5, validation, sealed-final or full-City claim.",
    }
    _atomic(output_path, payload)
    # The shared runner validates this exact authorization format after its
    # canary-schema dispatch was accepted by the loader.
    return paired.validate_action_authorization(
        output_path, manifest_path=manifest_path, manifest=manifest, job=job,
        action_kind=action_kind, action_index=action_index, output_dir=action_output,
        entrypoint=entrypoint,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build")
    for name in (
        "output_root", "scene_contract", "runtime_admission", "target_contract",
        "seed_allocation", "runtime_control_contract", "isaac_python", "e8g_runner",
        "descriptor_ranker",
    ):
        build_parser.add_argument(f"--{name.replace('_', '-')}", required=True, type=Path)
    build_parser.add_argument("--seed", required=True, type=int)
    build_parser.add_argument("--scenario-cell", required=True, choices=("G0T1",))
    build_parser.add_argument("--device", required=True)
    validate_parser = sub.add_parser("validate")
    validate_parser.add_argument("--dispatch", required=True, type=Path)
    authorize_parser = sub.add_parser("authorize-action")
    authorize_parser.add_argument("--output", required=True, type=Path)
    authorize_parser.add_argument("--dispatch", required=True, type=Path)
    authorize_parser.add_argument("--job-id", required=True)
    authorize_parser.add_argument("--action-kind", required=True, choices=("candidate_discovery", "forced_return"))
    authorize_parser.add_argument("--action-index", type=int, default=None)
    authorize_parser.add_argument("--action-output", required=True, type=Path)
    authorize_parser.add_argument("--physical-smoke", required=True, type=Path)
    authorize_parser.add_argument("--current-status", required=True, type=Path)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    try:
        if args.command == "validate":
            payload = validate(args.dispatch)
        elif args.command == "authorize-action":
            payload = authorize_action(
                output_path=args.output, manifest_path=args.dispatch, job_id=args.job_id,
                action_kind=args.action_kind, action_index=args.action_index,
                action_output=args.action_output, physical_smoke_path=args.physical_smoke,
                current_status_path=args.current_status,
            )
        else:
            payload = build(
                output_root=args.output_root, scene_contract=args.scene_contract,
                runtime_admission=args.runtime_admission, target_contract=args.target_contract,
                seed_allocation=args.seed_allocation, runtime_control_contract=args.runtime_control_contract,
                seed=args.seed, scenario_cell=args.scenario_cell, isaac_python=args.isaac_python,
                e8g_runner=args.e8g_runner, descriptor_ranker=args.descriptor_ranker, device=args.device,
            )
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0
    except (CanaryDispatchError, paired.DispatchError, ValueError) as exc:
        parser.error(str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
