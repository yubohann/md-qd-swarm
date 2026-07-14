"""Build and validate a fail-closed T32 actor-off micro job manifest.

The manifest is the only supported source of runtime collection parameters.
It binds one eligible behavior-pressure hypothesis to current contracts, an
exact train-side target manifest, seeds, checkpoints, decision contexts, and
resource limits.  Validation re-hashes every bound artifact before a wrapper
is allowed to construct an Isaac command.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN_DIR = ROOT / "T32_SPLIT_PLANS_2026-07-07"
MACHINE_CONTRACT = PLAN_DIR / "T32_MACHINE_CONTRACT_2026-07-11.json"
BEHAVIOR_CONTRACT = PLAN_DIR / "T32_BEHAVIOR_PRESSURE_CONTRACT_2026-07-11.json"
RUNTIME_READINESS = PLAN_DIR / "RUNTIME_BEHAVIOR_PRESSURE_READINESS.json"
SCHEMA = "md_qd_swarm_t32_actoroff_micro_job_v1"
READY_STATUS = "ready_preregistered_train_side_actoroff_micro"
TRAIN_SEED_MIN = 2026079000
TRAIN_SEED_MAX = 2026079271
REQUIRED_CONTEXTS = {"route_start", "runtime_retask", "post_confirm"}


class ContractError(ValueError):
    """Raised when a job cannot satisfy the actor-off execution contract."""


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"Cannot read JSON artifact {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ContractError(f"JSON artifact must contain an object: {path}")
    return payload


def _resolve(path_text: str, *, base: Path = ROOT, must_exist: bool = True) -> Path:
    value = str(path_text or "").strip()
    if not value:
        raise ContractError("A required path is empty")
    path = Path(value)
    if not path.is_absolute():
        path = base / path
    path = path.resolve()
    if must_exist and not path.exists():
        raise ContractError(f"Required path does not exist: {path}")
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _isaac_python_binding(path_text: str) -> dict[str, str]:
    """Bind a tested Isaac interpreter instead of inheriting caller Python."""
    interpreter = _resolve(path_text)
    if interpreter.name.lower() != "python.exe":
        raise ContractError(f"--isaac-python must name python.exe, got {interpreter}")
    probe = subprocess.run(
        [str(interpreter), "-c", "import isaacsim, torch; assert torch.cuda.is_available(); print('isaac_python_ready')"],
        text=True,
        capture_output=True,
        timeout=90,
    )
    if probe.returncode != 0 or "isaac_python_ready" not in probe.stdout:
        detail = (probe.stderr or probe.stdout).strip().replace("\n", " ")[:400]
        raise ContractError(f"bound Isaac interpreter failed import/CUDA probe: {detail}")
    return {"path": str(interpreter), "sha256": _sha256(interpreter)}


def _canonical_sha256(payload: dict[str, Any]) -> str:
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _normalized_seeds(values: list[str | int]) -> list[int]:
    seeds: list[int] = []
    seen: set[int] = set()
    for raw in values:
        for token in re.split(r"[,\s]+", str(raw).strip()):
            if not token:
                continue
            if not token.isdigit():
                raise ContractError(f"Seed must be unsigned integer text, got {token!r}")
            seed = int(token)
            if seed not in seen:
                seen.add(seed)
                seeds.append(seed)
    if not seeds:
        raise ContractError("At least one train-side seed is required")
    return seeds


def _reject_protected_split_text(label: str, value: str) -> None:
    lowered = str(value).lower()
    hits = [token for token in ("validation64", "blind128") if token in lowered]
    if hits:
        raise ContractError(f"{label} references protected split token(s) {hits}: {value}")


def _contract_payloads() -> tuple[dict[str, Any], str, dict[str, Any], str]:
    machine = _read_json(MACHINE_CONTRACT)
    behavior = _read_json(BEHAVIOR_CONTRACT)
    return machine, _sha256(MACHINE_CONTRACT), behavior, _sha256(BEHAVIOR_CONTRACT)


def _runtime_readiness_errors(
    readiness: dict[str, Any],
    *,
    machine_sha256: str,
    behavior_sha256: str,
    runtime_axes: list[str],
) -> list[str]:
    errors: list[str] = []
    if not str(readiness.get("schema", "")).startswith(
        "md_qd_swarm_t32_runtime_behavior_pressure_readiness_v"
    ):
        errors.append("runtime readiness schema is unsupported")
    if readiness.get("passed") is not True:
        errors.append("runtime readiness passed must be true")
    if int(readiness.get("error_count", -1)) != 0 or list(readiness.get("errors") or []):
        errors.append("runtime readiness must contain zero errors")
    if str(readiness.get("machine_contract_sha256", "")) != machine_sha256:
        errors.append("runtime readiness machine contract hash is stale")
    if str(readiness.get("behavior_pressure_contract_sha256", "")) != behavior_sha256:
        errors.append("runtime readiness behavior-pressure contract hash is stale")
    source_readiness = readiness.get("source_readiness") or {}
    if not isinstance(source_readiness, dict):
        errors.append("runtime readiness source_readiness must be an object")
        source_readiness = {}
    for axis in runtime_axes:
        axis_row = source_readiness.get(str(axis)) or {}
        if not isinstance(axis_row, dict) or axis_row.get("source_ready") is not True:
            errors.append(f"runtime axis {axis} is not source_ready")
    return errors


def _runtime_readiness_binding(
    *,
    machine_sha256: str,
    behavior_sha256: str,
    runtime_axes: list[str],
) -> dict[str, Any] | None:
    if not runtime_axes:
        return None
    readiness = _read_json(RUNTIME_READINESS)
    errors = _runtime_readiness_errors(
        readiness,
        machine_sha256=machine_sha256,
        behavior_sha256=behavior_sha256,
        runtime_axes=runtime_axes,
    )
    if errors:
        raise ContractError("Runtime behavior-pressure readiness is invalid: " + "; ".join(errors))
    source = readiness.get("source_readiness") or {}
    return {
        "path": str(RUNTIME_READINESS.resolve()),
        "sha256": _sha256(RUNTIME_READINESS),
        "schema": str(readiness.get("schema", "")),
        "passed": True,
        "error_count": 0,
        "machine_contract_sha256": machine_sha256,
        "behavior_pressure_contract_sha256": behavior_sha256,
        "required_runtime_axes": list(runtime_axes),
        "source_status": {
            axis: str((source.get(axis) or {}).get("source_status", ""))
            for axis in runtime_axes
        },
        "source_readiness_is_mechanism_evidence": False,
    }


def _recorded_profiles(index: dict[str, Any]) -> set[str]:
    profiles: set[str] = set()
    constraints = index.get("constraints") or {}
    if isinstance(constraints, dict):
        value = str(constraints.get("selected_composite_profile", "") or "")
        if value:
            profiles.add(value)
    for entry in list(index.get("entries") or []):
        if not isinstance(entry, dict):
            continue
        audit = entry.get("audit") or {}
        if not isinstance(audit, dict):
            continue
        value = str(audit.get("selected_composite_profile", "") or "")
        if value:
            profiles.add(value)
    return profiles


def _validate_eligibility(
    artifact: dict[str, Any],
    *,
    artifact_path: Path,
    combination_id: str,
    profile_id: str,
    machine_sha256: str,
) -> dict[str, Any]:
    errors: list[str] = []
    if str(artifact.get("schema", "")) != "md_qd_swarm_t32_plan02_profile_static_control_v3":
        errors.append("schema must be md_qd_swarm_t32_plan02_profile_static_control_v3")
    if str(artifact.get("gate_status", "")) != "pass_static_profile_eligibility":
        errors.append("gate_status must be pass_static_profile_eligibility")
    if str(artifact.get("evidence_scope", "")) != "profile_holdout_eligibility":
        errors.append("evidence_scope must be profile_holdout_eligibility")
    if bool(artifact.get("scientific_best_profile_selected", True)):
        errors.append("scientific_best_profile_selected must be false")
    interpretation_hash = str(
        artifact.get("interpretation_contract_sha256")
        or artifact.get("machine_contract_sha256")
        or ""
    )
    if interpretation_hash != machine_sha256:
        errors.append("eligibility artifact is not interpreted under the current machine contract")

    matches = [
        row
        for row in list(artifact.get("profile_reports") or [])
        if isinstance(row, dict)
        and str(row.get("combination_id", "")) == combination_id
        and str(row.get("profile", "")) == profile_id
    ]
    if len(matches) != 1:
        errors.append(
            "eligibility artifact must contain exactly one profile report for "
            f"combination={combination_id}, profile={profile_id}; found {len(matches)}"
        )
        row: dict[str, Any] = {}
    else:
        row = matches[0]
        if str(row.get("profile_role", "")) != "candidate":
            errors.append("eligible profile report must have profile_role=candidate")
        if not bool(row.get("static_sanity_gate_pass", False)):
            errors.append("eligible profile report must pass static_sanity_gate_pass")
        if not bool(row.get("actoroff_micro_probe_allowed", False)):
            errors.append("profile report does not allow an actor-off micro probe")
        if not bool(row.get("eligible_for_train_side_actoroff_micro", False)):
            errors.append("profile report is blocked for train-side actor-off micro collection")
        if list(row.get("eligibility_failure_reasons") or []):
            errors.append("eligible profile report contains eligibility_failure_reasons")

    if errors:
        raise ContractError(f"Invalid eligibility artifact {artifact_path}: " + "; ".join(errors))
    return row


def _base_policy_checkpoint(e8g_gate_path: Path, e8g_gate: dict[str, Any]) -> Path:
    if str(e8g_gate.get("gate_status", "")) != "pass":
        raise ContractError(f"E8G gate_status must be pass: {e8g_gate_path}")
    raw_path = str(e8g_gate.get("trained_checkpoint", "") or "")
    return _resolve(raw_path, base=e8g_gate_path.parent)


def _validate_external_bindings(job: dict[str, Any]) -> None:
    bindings: list[tuple[str, dict[str, Any]]] = [
        ("machine contract", job.get("contracts", {}).get("machine", {})),
        ("behavior-pressure contract", job.get("contracts", {}).get("behavior_pressure", {})),
        ("target manifest index", job.get("target_manifest", {})),
        ("profile eligibility artifact", job.get("profile_eligibility", {})),
        ("descriptor cell-ranker checkpoint", job.get("checkpoints", {}).get("descriptor_cell_ranker", {})),
        ("E8G gate", job.get("checkpoints", {}).get("e8g_gate", {})),
        ("base policy checkpoint", job.get("checkpoints", {}).get("base_policy", {})),
    ]
    runtime_binding = job.get("contracts", {}).get("runtime_behavior_pressure")
    if isinstance(runtime_binding, dict):
        bindings.append(("runtime behavior-pressure readiness", runtime_binding))
    for label, binding in bindings:
        if not isinstance(binding, dict):
            raise ContractError(f"{label} binding must be an object")
        path_text = str(binding.get("index_path") if label == "target manifest index" else binding.get("path", ""))
        expected = str(binding.get("index_sha256") if label == "target manifest index" else binding.get("sha256", ""))
        path = _resolve(path_text)
        actual = _sha256(path)
        if not expected or actual != expected:
            raise ContractError(f"{label} SHA256 mismatch for {path}: expected {expected}, got {actual}")


def _validate_job(job: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if str(job.get("schema", "")) != SCHEMA:
        errors.append(f"schema must be {SCHEMA}")
    if str(job.get("status", "")) != READY_STATUS:
        errors.append(f"status must be {READY_STATUS}")
    stored_payload_hash = str(job.get("payload_sha256", ""))
    unhashed = dict(job)
    unhashed.pop("payload_sha256", None)
    actual_payload_hash = _canonical_sha256(unhashed)
    if stored_payload_hash != actual_payload_hash:
        errors.append("payload_sha256 does not match the canonical job payload")

    machine, machine_sha, behavior, behavior_sha = _contract_payloads()
    contracts = job.get("contracts") or {}
    machine_binding = contracts.get("machine") or {}
    behavior_binding = contracts.get("behavior_pressure") or {}
    if str(machine_binding.get("sha256", "")) != machine_sha:
        errors.append("machine contract binding is stale")
    if str(behavior_binding.get("sha256", "")) != behavior_sha:
        errors.append("behavior-pressure contract binding is stale")
    if str(machine_binding.get("version", "")) != str(machine.get("contract_version", "")):
        errors.append("machine contract version binding is stale")
    if str(behavior_binding.get("version", "")) != str(behavior.get("contract_version", "")):
        errors.append("behavior-pressure contract version binding is stale")
    try:
        if _resolve(str(machine_binding.get("path", ""))) != MACHINE_CONTRACT.resolve():
            errors.append("machine contract path does not bind the authoritative file")
        if _resolve(str(behavior_binding.get("path", ""))) != BEHAVIOR_CONTRACT.resolve():
            errors.append("behavior-pressure contract path does not bind the authoritative file")
    except ContractError as exc:
        errors.append(str(exc))
    try:
        runtime = dict(job.get("runtime") or {})
        bound_python = dict(runtime.get("isaac_python") or {})
        interpreter = _resolve(str(bound_python.get("path", "")))
        if _sha256(interpreter) != str(bound_python.get("sha256", "")):
            errors.append("runtime.isaac_python SHA256 is stale")
        else:
            _isaac_python_binding(str(interpreter))
    except (ContractError, OSError, ValueError) as exc:
        errors.append(f"invalid runtime.isaac_python binding: {exc}")
    try:
        runtime = dict(job.get("runtime") or {})
        bound_runner = dict(runtime.get("e8g_runner") or {})
        runner_path = _resolve(str(bound_runner.get("path", "")))
        if runner_path != (ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py").resolve():
            errors.append("runtime.e8g_runner does not bind the canonical live runner")
        elif _sha256(runner_path) != str(bound_runner.get("sha256", "")):
            errors.append("runtime.e8g_runner SHA256 is stale")
    except (ContractError, OSError, ValueError) as exc:
        errors.append(f"invalid runtime.e8g_runner binding: {exc}")
    if not str(job.get("study_id", "") or "").strip():
        errors.append("study_id is required")

    combination = job.get("combination") or {}
    combination_id = str(combination.get("id", ""))
    profile_id = str(combination.get("profile_id", ""))
    registered = (behavior.get("combination_registry") or {}).get(combination_id)
    static_geometry_owner_profile_id = ""
    if not isinstance(registered, dict):
        errors.append(f"unknown behavior-pressure combination {combination_id!r}")
    else:
        if str(registered.get("profile_id", "")) != profile_id:
            errors.append("combination profile_id differs from the current behavior-pressure contract")
        static_geometry_owner_profile_id = str(
            registered.get("static_geometry_owner_profile_id", "") or ""
        )
        if not static_geometry_owner_profile_id:
            errors.append("combination lacks static_geometry_owner_profile_id")
        if not bool(registered.get("actoroff_micro_probe_allowed", False)):
            errors.append("combination is blocked by actoroff_micro_probe_allowed=false")
        for field in ("hypothesis_axes", "runtime_intervention_axes", "proposal_axes"):
            if list(combination.get(field) or []) != list(registered.get(field) or []):
                errors.append(f"combination.{field} differs from the current behavior-pressure contract")
        runtime_axes = [str(value) for value in list(registered.get("runtime_intervention_axes") or [])]
        runtime_binding = contracts.get("runtime_behavior_pressure")
        if runtime_axes:
            if not isinstance(runtime_binding, dict):
                errors.append("runtime-axis combination lacks runtime readiness binding")
            else:
                try:
                    readiness_path = _resolve(str(runtime_binding.get("path", "")))
                    if readiness_path != RUNTIME_READINESS.resolve():
                        errors.append("runtime readiness path does not bind the authoritative file")
                    readiness = _read_json(readiness_path)
                    errors.extend(
                        _runtime_readiness_errors(
                            readiness,
                            machine_sha256=machine_sha,
                            behavior_sha256=behavior_sha,
                            runtime_axes=runtime_axes,
                        )
                    )
                    if list(runtime_binding.get("required_runtime_axes") or []) != runtime_axes:
                        errors.append("runtime readiness binding axes differ from the combination")
                    if str(runtime_binding.get("sha256", "")) != _sha256(readiness_path):
                        errors.append("runtime readiness binding SHA256 is stale")
                    if bool(runtime_binding.get("source_readiness_is_mechanism_evidence", True)):
                        errors.append("runtime source readiness cannot be marked as mechanism evidence")
                except ContractError as exc:
                    errors.append(str(exc))
        elif runtime_binding not in (None, {}):
            errors.append("non-runtime combination must not bind runtime readiness")

    try:
        seeds = _normalized_seeds(list((job.get("train_side") or {}).get("seeds") or []))
    except ContractError as exc:
        errors.append(str(exc))
        seeds = []
    for seed in seeds:
        if seed < TRAIN_SEED_MIN or seed > TRAIN_SEED_MAX:
            errors.append(f"seed {seed} is outside the train256 block {TRAIN_SEED_MIN}-{TRAIN_SEED_MAX}")

    resource = machine.get("resource_contract") or {}
    row_cap = int(resource.get("actoroff_micro_row_cap", 8))
    parallel_cap = int(resource.get("maximum_parallel_isaac_processes", 4))
    runtime_cap = int(resource.get("actoroff_collection_runtime_decision_cap", 8))
    if len(seeds) > row_cap:
        errors.append(f"job has {len(seeds)} rows, exceeding actoroff_micro_row_cap={row_cap}")
    train_side = job.get("train_side") or {}
    if str(train_side.get("partition", "")) != "train256":
        errors.append("train_side.partition must be train256")
    if list(train_side.get("seed_block") or []) != [TRAIN_SEED_MIN, TRAIN_SEED_MAX]:
        errors.append("train_side.seed_block does not match the registered train256 block")
    if int(train_side.get("row_count", -1)) != len(seeds):
        errors.append("train_side.row_count does not match the seed count")

    execution = job.get("execution") or {}
    parallel_shards = int(execution.get("parallel_shards", 0) or 0)
    if parallel_shards < 1 or parallel_shards > parallel_cap:
        errors.append(f"parallel_shards must be in [1,{parallel_cap}], got {parallel_shards}")
    output_dir = str(execution.get("output_dir", "") or "")
    if not output_dir:
        errors.append("execution.output_dir is required")
    else:
        try:
            _reject_protected_split_text("execution.output_dir", output_dir)
        except ContractError as exc:
            errors.append(str(exc))

    budget = job.get("budget") or {}
    positive_fields = (
        "policy_updates",
        "steps_per_update",
        "control_response_max_updates",
        "runtime_period_updates",
        "runtime_agent_cooldown_decisions",
        "row_timeout_sec",
        "target_count",
    )
    for field in positive_fields:
        if int(budget.get(field, 0) or 0) <= 0:
            errors.append(f"budget.{field} must be explicit and positive")
    runtime_max = int(budget.get("runtime_max_decisions", 0) or 0)
    if runtime_max < 1 or runtime_max > runtime_cap:
        errors.append(f"runtime_max_decisions must be in [1,{runtime_cap}], got {runtime_max}")
    if str(budget.get("runtime_age_source", "")) not in {"waypoint", "route_chain"}:
        errors.append("budget.runtime_age_source must be waypoint or route_chain")
    if int(budget.get("runtime_min_age_updates", -1)) < 0:
        errors.append("budget.runtime_min_age_updates must be explicit and nonnegative")

    candidate_pool = job.get("candidate_pool") or {}
    for field in ("top_k_per_source", "max_candidates", "ranker_top_k_per_agent"):
        if int(candidate_pool.get(field, 0) or 0) <= 0:
            errors.append(f"candidate_pool.{field} must be explicit and positive")
    if int(candidate_pool.get("top_k_per_source", 0) or 0) > int(
        candidate_pool.get("max_candidates", 0) or 0
    ):
        errors.append("candidate_pool.top_k_per_source cannot exceed max_candidates")

    descriptor = job.get("descriptor") or {}
    if str(descriptor.get("mode", "")) not in {"coverage", "adaptive_pool", "token_index"}:
        errors.append("descriptor.mode is missing or invalid")
    if int(descriptor.get("pool_size", 0) or 0) <= 0:
        errors.append("descriptor.pool_size must be explicit and positive")
    if int(descriptor.get("pool_seed", -1)) < 0:
        errors.append("descriptor.pool_seed must be explicit and nonnegative")
    token_index = int(descriptor.get("token_index", -2))
    if str(descriptor.get("mode", "")) == "token_index" and token_index < 0:
        errors.append("descriptor.token_index must be nonnegative in token_index mode")

    decision = job.get("decision_policy") or {}
    contexts = {str(value) for value in list(decision.get("decision_contexts") or [])}
    if contexts != REQUIRED_CONTEXTS:
        errors.append(f"decision_contexts must equal {sorted(REQUIRED_CONTEXTS)}, got {sorted(contexts)}")
    selectors = decision.get("selectors") or {}
    for context in sorted(REQUIRED_CONTEXTS):
        if str(selectors.get(context, "")) != "actor_off":
            errors.append(f"decision_policy.selectors.{context} must be actor_off")
    if str(decision.get("post_confirm_missing_actor_policy", "")) != "fail_closed":
        errors.append("post_confirm_missing_actor_policy must be fail_closed")
    if decision.get("candidate_actor_checkpoint") not in (None, ""):
        errors.append("actor-off job must not bind a candidate Actor checkpoint")
    if decision.get("post_confirm_actor_eligibility_artifact") not in (None, ""):
        errors.append("actor-off job must not bind learned post-confirm Actor eligibility")

    target = job.get("target_manifest") or {}
    target_root = str(target.get("root", "") or "")
    try:
        _reject_protected_split_text("target_manifest.root", target_root)
    except ContractError as exc:
        errors.append(str(exc))
    try:
        target_root_path = _resolve(target_root)
        if not target_root_path.is_dir():
            errors.append("target_manifest.root must be a directory")
        index_path = _resolve(str(target.get("index_path", "")))
        if index_path != (target_root_path / "manifest_index.json").resolve():
            errors.append("target_manifest.index_path must be root/manifest_index.json")
        index = _read_json(index_path)
        available_seeds = {int(value) for value in list(index.get("seeds") or [])}
        missing_seeds = [seed for seed in seeds if seed not in available_seeds]
        if missing_seeds:
            errors.append(f"target manifest lacks requested train seeds {missing_seeds}")
        if int(budget.get("target_count", 0) or 0) not in {
            int(value) for value in list(index.get("target_counts") or [])
        }:
            errors.append("target manifest does not register budget.target_count")
        recorded_profiles = _recorded_profiles(index)
        # T1 is a runtime overlay.  Its target geometry is deliberately owned
        # by the corresponding G0/G1 static profile, so requiring the T1
        # profile itself here would reject the mandated same-manifest design.
        if static_geometry_owner_profile_id not in recorded_profiles:
            errors.append(
                "target manifest does not record the required static geometry owner "
                f"{static_geometry_owner_profile_id!r}"
            )
        if str(target.get("required_static_geometry_owner_profile_id", "")) != static_geometry_owner_profile_id:
            errors.append(
                "target_manifest.required_static_geometry_owner_profile_id differs from the behavior contract"
            )
        if sorted(str(value) for value in list(target.get("recorded_profile_ids") or [])) != sorted(recorded_profiles):
            errors.append("target_manifest.recorded_profile_ids differs from manifest_index.json")
        if str(target.get("schema", "")) != str(index.get("schema", "")):
            errors.append("target_manifest.schema differs from manifest_index.json")
        if bool(index.get("policy_may_load_this_index", True)):
            errors.append("target manifest index must remain evaluator-only")
    except (ContractError, TypeError, ValueError) as exc:
        errors.append(f"invalid target manifest binding: {exc}")

    try:
        eligibility_path = _resolve(str((job.get("profile_eligibility") or {}).get("path", "")))
        eligibility_payload = _read_json(eligibility_path)
        eligibility_row = _validate_eligibility(
            eligibility_payload,
            artifact_path=eligibility_path,
            combination_id=combination_id,
            profile_id=profile_id,
            machine_sha256=machine_sha,
        )
        eligibility_binding = job.get("profile_eligibility") or {}
        if str(eligibility_binding.get("schema", "")) != str(eligibility_payload.get("schema", "")):
            errors.append("profile_eligibility.schema differs from the bound artifact")
        if str(eligibility_binding.get("gate_status", "")) != str(eligibility_payload.get("gate_status", "")):
            errors.append("profile_eligibility.gate_status differs from the bound artifact")
        if str(eligibility_binding.get("eligible_profile_alias", "")) != str(eligibility_row.get("alias", "")):
            errors.append("profile_eligibility.eligible_profile_alias differs from the eligible row")
    except ContractError as exc:
        errors.append(str(exc))

    try:
        e8g_path = _resolve(str((job.get("checkpoints", {}).get("e8g_gate") or {}).get("path", "")))
        e8g_payload = _read_json(e8g_path)
        actual_base = _base_policy_checkpoint(e8g_path, e8g_payload)
        bound_base = _resolve(str((job.get("checkpoints", {}).get("base_policy") or {}).get("path", "")))
        if actual_base != bound_base:
            errors.append("E8G gate trained_checkpoint differs from the bound base policy checkpoint")
        if str((job.get("checkpoints", {}).get("e8g_gate") or {}).get("gate_status", "")) != str(
            e8g_payload.get("gate_status", "")
        ):
            errors.append("checkpoints.e8g_gate.gate_status differs from the bound gate")
    except ContractError as exc:
        errors.append(str(exc))

    if errors:
        raise ContractError("Invalid actor-off micro JobManifest: " + "; ".join(errors))
    _validate_external_bindings(job)
    return job


def _build(args: argparse.Namespace) -> dict[str, Any]:
    machine, machine_sha, behavior, behavior_sha = _contract_payloads()
    combination_id = str(args.combination_id)
    registered = (behavior.get("combination_registry") or {}).get(combination_id)
    if not isinstance(registered, dict):
        raise ContractError(f"Unknown combination_id {combination_id!r}")
    profile_id = str(registered.get("profile_id", "") or "")
    if not bool(registered.get("actoroff_micro_probe_allowed", False)):
        raise ContractError(
            f"Combination {combination_id} is blocked: actoroff_micro_probe_allowed=false"
        )
    runtime_axes = [str(value) for value in list(registered.get("runtime_intervention_axes") or [])]
    static_geometry_owner_profile_id = str(
        registered.get("static_geometry_owner_profile_id", "") or ""
    )
    if not static_geometry_owner_profile_id:
        raise ContractError("Registered runtime combination lacks static_geometry_owner_profile_id")
    runtime_readiness_binding = _runtime_readiness_binding(
        machine_sha256=machine_sha,
        behavior_sha256=behavior_sha,
        runtime_axes=runtime_axes,
    )

    seeds = _normalized_seeds(list(args.seeds))
    target_root = _resolve(args.target_manifest_root)
    if not target_root.is_dir():
        raise ContractError(f"Target manifest root must be a directory: {target_root}")
    _reject_protected_split_text("target manifest root", str(target_root))
    target_index_path = target_root / "manifest_index.json"
    target_index = _read_json(target_index_path)

    eligibility_path = _resolve(args.eligibility_artifact)
    eligibility = _read_json(eligibility_path)
    eligibility_row = _validate_eligibility(
        eligibility,
        artifact_path=eligibility_path,
        combination_id=combination_id,
        profile_id=profile_id,
        machine_sha256=machine_sha,
    )

    descriptor_path = _resolve(args.descriptor_cell_ranker_checkpoint)
    if not descriptor_path.is_file():
        raise ContractError(f"Descriptor cell-ranker checkpoint must be a file: {descriptor_path}")
    e8g_gate_path = _resolve(args.e8g_gate)
    e8g_gate = _read_json(e8g_gate_path)
    base_policy_path = _base_policy_checkpoint(e8g_gate_path, e8g_gate)
    output_dir = _resolve(args.output_dir, must_exist=False)
    _reject_protected_split_text("output directory", str(output_dir))

    decision_contexts = {str(value) for value in list(args.decision_contexts)}
    if decision_contexts != REQUIRED_CONTEXTS:
        raise ContractError(
            f"--decision-contexts must be exactly {sorted(REQUIRED_CONTEXTS)}, got {sorted(decision_contexts)}"
        )
    for selector_name in ("route_start_selector", "runtime_retask_selector", "post_confirm_selector"):
        if str(getattr(args, selector_name)) != "actor_off":
            raise ContractError(f"--{selector_name.replace('_', '-')} must be actor_off")
    if str(args.post_confirm_missing_actor_policy) != "fail_closed":
        raise ContractError("--post-confirm-missing-actor-policy must be fail_closed")

    job: dict[str, Any] = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": READY_STATUS,
        "study_id": str(args.study_id),
        "contracts": {
            "machine": {
                "path": str(MACHINE_CONTRACT.resolve()),
                "sha256": machine_sha,
                "version": str(machine.get("contract_version", "")),
            },
            "behavior_pressure": {
                "path": str(BEHAVIOR_CONTRACT.resolve()),
                "sha256": behavior_sha,
                "version": str(behavior.get("contract_version", "")),
            },
            "runtime_behavior_pressure": runtime_readiness_binding,
        },
        "combination": {
            "id": combination_id,
            "profile_id": profile_id,
            "hypothesis_axes": list(registered.get("hypothesis_axes") or []),
            "runtime_intervention_axes": list(registered.get("runtime_intervention_axes") or []),
            "proposal_axes": list(registered.get("proposal_axes") or []),
        },
        "profile_eligibility": {
            "path": str(eligibility_path),
            "sha256": _sha256(eligibility_path),
            "schema": str(eligibility.get("schema", "")),
            "gate_status": str(eligibility.get("gate_status", "")),
            "eligible_profile_alias": str(eligibility_row.get("alias", "")),
        },
        "target_manifest": {
            "root": str(target_root),
            "index_path": str(target_index_path),
            "index_sha256": _sha256(target_index_path),
            "schema": str(target_index.get("schema", "")),
            "recorded_profile_ids": sorted(_recorded_profiles(target_index)),
            "required_static_geometry_owner_profile_id": static_geometry_owner_profile_id,
        },
        "train_side": {
            "partition": "train256",
            "seed_block": [TRAIN_SEED_MIN, TRAIN_SEED_MAX],
            "seeds": seeds,
            "row_count": len(seeds),
        },
        "budget": {
            "policy_updates": int(args.policy_updates),
            "steps_per_update": int(args.steps_per_update),
            "control_response_max_updates": int(args.control_response_max_updates),
            "runtime_period_updates": int(args.runtime_period_updates),
            "runtime_min_age_updates": int(args.runtime_min_age_updates),
            "runtime_age_source": str(args.runtime_age_source),
            "runtime_agent_cooldown_decisions": int(args.runtime_agent_cooldown_decisions),
            "runtime_max_decisions": int(args.runtime_max_decisions),
            "row_timeout_sec": int(args.row_timeout_sec),
            "target_count": int(args.target_count),
        },
        "runtime": {
            "isaac_python": _isaac_python_binding(str(args.isaac_python)),
            "e8g_runner": {
                "path": str((ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py").resolve()),
                "sha256": _sha256(ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"),
            },
        },
        "descriptor": {
            "mode": str(args.live_descriptor_mode),
            "pool_size": int(args.live_descriptor_pool_size),
            "pool_seed": int(args.live_descriptor_pool_seed),
            "token_index": int(args.live_descriptor_token_index),
        },
        "candidate_pool": {
            "top_k_per_source": int(args.candidate_top_k_per_source),
            "max_candidates": int(args.candidate_max_candidates),
            "ranker_top_k_per_agent": int(args.candidate_ranker_top_k_per_agent),
        },
        "checkpoints": {
            "descriptor_cell_ranker": {
                "path": str(descriptor_path),
                "sha256": _sha256(descriptor_path),
            },
            "e8g_gate": {
                "path": str(e8g_gate_path),
                "sha256": _sha256(e8g_gate_path),
                "gate_status": str(e8g_gate.get("gate_status", "")),
            },
            "base_policy": {
                "path": str(base_policy_path),
                "sha256": _sha256(base_policy_path),
            },
        },
        "decision_policy": {
            "decision_contexts": sorted(decision_contexts),
            "selectors": {
                "route_start": str(args.route_start_selector),
                "runtime_retask": str(args.runtime_retask_selector),
                "post_confirm": str(args.post_confirm_selector),
            },
            "post_confirm_missing_actor_policy": str(args.post_confirm_missing_actor_policy),
            "candidate_actor_checkpoint": None,
            "post_confirm_actor_eligibility_artifact": None,
        },
        "execution": {
            "output_dir": str(output_dir),
            "parallel_shards": int(args.parallel_shards),
            "maximum_retries_per_row": int(
                (machine.get("resource_contract") or {}).get("maximum_retries_per_row", 1)
            ),
        },
        "claim_boundary": [
            "This job authorizes only the bound at-most-8-row train-side actor-off micro probe.",
            "It does not authorize actor-on, forced oracle scaling, retraining, validation64, or blind128.",
            "Static eligibility is not runtime mechanism evidence or a scientifically best-profile selection.",
            "Runtime source readiness only permits the micro probe; it is not paired mechanism evidence.",
        ],
    }
    job["payload_sha256"] = _canonical_sha256(job)
    return _validate_job(job)


def _add_build_parser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    parser = subparsers.add_parser("build", help="Build a new fail-closed actor-off micro JobManifest")
    parser.add_argument("--study-id", required=True)
    parser.add_argument("--isaac-python", required=True)
    parser.add_argument("--combination-id", required=True)
    parser.add_argument("--eligibility-artifact", required=True)
    parser.add_argument("--target-manifest-root", required=True)
    parser.add_argument("--seeds", nargs="+", required=True)
    parser.add_argument("--descriptor-cell-ranker-checkpoint", required=True)
    parser.add_argument("--e8g-gate", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--policy-updates", type=int, required=True)
    parser.add_argument("--steps-per-update", type=int, required=True)
    parser.add_argument("--control-response-max-updates", type=int, required=True)
    parser.add_argument("--runtime-period-updates", type=int, required=True)
    parser.add_argument("--runtime-min-age-updates", type=int, required=True)
    parser.add_argument("--runtime-age-source", choices=["waypoint", "route_chain"], required=True)
    parser.add_argument("--runtime-agent-cooldown-decisions", type=int, required=True)
    parser.add_argument("--runtime-max-decisions", type=int, required=True)
    parser.add_argument("--row-timeout-sec", type=int, required=True)
    parser.add_argument("--target-count", type=int, required=True)
    parser.add_argument("--parallel-shards", type=int, required=True)
    parser.add_argument("--live-descriptor-mode", choices=["coverage", "adaptive_pool", "token_index"], required=True)
    parser.add_argument("--live-descriptor-pool-size", type=int, required=True)
    parser.add_argument("--live-descriptor-pool-seed", type=int, required=True)
    parser.add_argument("--live-descriptor-token-index", type=int, required=True)
    parser.add_argument("--candidate-top-k-per-source", type=int, required=True)
    parser.add_argument("--candidate-max-candidates", type=int, required=True)
    parser.add_argument("--candidate-ranker-top-k-per-agent", type=int, required=True)
    parser.add_argument("--decision-contexts", nargs="+", required=True)
    parser.add_argument("--route-start-selector", choices=["actor_off"], required=True)
    parser.add_argument("--runtime-retask-selector", choices=["actor_off"], required=True)
    parser.add_argument("--post-confirm-selector", choices=["actor_off"], required=True)
    parser.add_argument(
        "--post-confirm-missing-actor-policy",
        choices=["fail_closed"],
        required=True,
    )
    parser.add_argument("--output", required=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_build_parser(subparsers)
    validate = subparsers.add_parser("validate", help="Re-hash and validate an existing JobManifest")
    validate.add_argument("--job-manifest", required=True)
    validate.add_argument("--quiet", action="store_true")
    return parser


def main() -> int:
    args = _parser().parse_args()
    try:
        if args.command == "build":
            job = _build(args)
            output = _resolve(args.output, must_exist=False)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(job, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(json.dumps({"status": "written", "job_manifest": str(output), "payload_sha256": job["payload_sha256"]}, sort_keys=True))
            return 0
        manifest_path = _resolve(args.job_manifest)
        job = _validate_job(_read_json(manifest_path))
        if not bool(args.quiet):
            print(json.dumps(job, sort_keys=True, separators=(",", ":")))
        return 0
    except (ContractError, TypeError, ValueError, AttributeError, OSError) as exc:
        print(f"[actoroff-job-manifest] ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
