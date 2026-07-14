"""Bind one current forced runner to an immutable completed City G0T1/G1T1 discovery."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_t32_city_only_c3_forced_replay_binding_v2"
RUNNER = ROOT / "scripts" / "run_t32_c3_forced_return_label.py"
SCENARIO_OWNERS = {"G0T1": "G0", "G1T1": "G1"}
R13_TRANSFER_ROLE = "fresh_city_transfer_gate_not_gradient_or_development"
CITY_COLLECTION_DISPATCH_SCHEMA = "md_qd_swarm_t32_city_only_c3_collection_dispatch_v1"
CITY_COLLECTION_DISPATCH_STATUS = "city_only_collection_dispatch_constructed_cpu_gates_pending"
R13_TRANSFER_DISPATCH_SCHEMA = "md_qd_swarm_t32_city_u500_r13_c2_to_c3_transfer_dispatch_v1"
R13_TRANSFER_DISPATCH_STATUS = "city_u500_r13_transfer_dispatch_constructed_cpu_gates_pending"
R14_TRANSFER_ROLE = "fresh_city_v14_transfer_gate_not_gradient_or_development"
R14_TRANSFER_DISPATCH_SCHEMA = "md_qd_swarm_t32_city_u500_r14_v14_transfer_dispatch_v2"
R14_TRANSFER_DISPATCH_STATUS = "city_u500_r14_v14_transfer_dispatch_constructed_cpu_gates_pending"
R14_V14_CANDIDATE_POLICY = {
    "selection_policy": "city_u500_c2d_public_cost_diverse_v14",
    "k": 4,
    "include_heuristic_default": True,
    "minimum_runtime_opportunity_candidates": 2,
    "minimum_hard_negative_candidates": 1,
    "exploration_count": 0,
    "teacher_score_sampling_allowed": False,
    "require_distinct_opportunity_public_cells": True,
    "require_distinct_opportunity_source_signatures": True,
    "minimum_opportunity_endpoint_distance_m": 12.0,
    "require_role_exclusive_candidates": True,
    "opportunity_source_groups": [["diffusion_route_proposal"], ["descriptor_cell_ranker_candidate"]],
    "require_opportunity_source_group_coverage": True,
    "opportunity_excluded_sources": ["myopic_confusable_candidate"],
    "opportunity_candidate_start_cost_weight": 0.45,
    "opportunity_base_to_candidate_cost_weight": 0.75,
    "maximum_opportunity_candidate_start_distance_norm": 0.80,
    "maximum_opportunity_base_to_candidate_xy_norm": 0.50,
    "minimum_opportunity_heuristic_default_score_gap": 0.05,
}


class ReplayBindingError(ValueError):
    """Raised when a historical discovery cannot be safely replay-bound."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise ReplayBindingError(f"required artifact is missing: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ReplayBindingError(f"expected JSON object: {path}")
    return payload


def _same(binding: dict[str, Any], path: Path) -> bool:
    return path.is_file() and str(binding.get("sha256") or "") == _sha(path)


def _is_project_output(path: Path) -> bool:
    path = path.resolve()
    return path.drive.upper() != "F:" and path.is_relative_to(ROOT.resolve())


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    try:
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(rendered)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as exc:
        raise ReplayBindingError(f"refusing to overwrite immutable forced replay binding: {path}") from exc


def _payload_sha256(manifest: dict[str, Any]) -> str:
    # The dispatch contract deliberately excludes operator prelaunch review from
    # its semantic payload identity; use that exact historical rule.
    body = {
        key: value for key, value in manifest.items()
        if key not in {"payload_sha256", "prelaunch_review"}
    }
    rendered = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def _expected_city_job_id(*, job: dict[str, Any], base_seed: int, scenario_cell: str) -> str:
    """Return the only job-ID family admitted by the job's frozen split role.

    The original City collection contract used ``city_only_c3_seed...`` IDs.
    R13 is an explicitly non-gradient/non-development C2-to-C3 transfer gate
    and has its own, equally frozen ``city_u500_r13_transfer_seed...`` IDs.
    Do not infer a family from a caller string: select it solely from the
    dispatch job's split role, then require exact equality at both binding
    construction and validation.
    """
    if str(job.get("layout_split_role") or "") == R13_TRANSFER_ROLE:
        return f"city_u500_r13_transfer_seed{base_seed}_{scenario_cell.lower()}"
    if str(job.get("layout_split_role") or "") == R14_TRANSFER_ROLE:
        return f"city_u500_r14_v14_transfer_seed{base_seed}_{scenario_cell.lower()}"
    return f"city_only_c3_seed{base_seed}_{scenario_cell.lower()}"


def _dispatch_contract_matches_job(*, manifest: dict[str, Any], job: dict[str, Any]) -> bool:
    """Fail closed unless the dispatch family agrees with the frozen job role."""
    if str(job.get("layout_split_role") or "") == R13_TRANSFER_ROLE:
        return (
            manifest.get("schema") == R13_TRANSFER_DISPATCH_SCHEMA
            and manifest.get("status") == R13_TRANSFER_DISPATCH_STATUS
        )
    if str(job.get("layout_split_role") or "") == R14_TRANSFER_ROLE:
        return (
            manifest.get("schema") == R14_TRANSFER_DISPATCH_SCHEMA
            and manifest.get("status") == R14_TRANSFER_DISPATCH_STATUS
            and dict(manifest.get("candidate_sampling") or {}) == R14_V14_CANDIDATE_POLICY
        )
    return (
        manifest.get("schema") == CITY_COLLECTION_DISPATCH_SCHEMA
        and manifest.get("status") == CITY_COLLECTION_DISPATCH_STATUS
    )


def _validate(
    binding_path: Path,
    *,
    manifest_path: Path | None = None,
    discovery_path: Path | None = None,
) -> dict[str, Any]:
    binding = _read(binding_path.resolve())
    if binding.get("schema") != SCHEMA or binding.get("gate_status") != "pass_city_only_c3_forced_replay_binding":
        raise ReplayBindingError("forced replay binding is absent, stale, or failed")
    bound_manifest = Path(str(dict(binding.get("historical_dispatch") or {}).get("path") or "")).resolve()
    bound_discovery = Path(str(dict(binding.get("discovery_result") or {}).get("path") or "")).resolve()
    strict_audit = Path(str(dict(binding.get("strict_discovery_audit") or {}).get("path") or "")).resolve()
    if manifest_path is not None and bound_manifest != manifest_path.resolve():
        raise ReplayBindingError("forced replay binding names a different dispatch")
    if discovery_path is not None and bound_discovery != discovery_path.resolve():
        raise ReplayBindingError("forced replay binding names a different discovery")
    if not _same(dict(binding.get("historical_dispatch") or {}), bound_manifest):
        raise ReplayBindingError("historical dispatch binding is stale")
    if not _same(dict(binding.get("discovery_result") or {}), bound_discovery):
        raise ReplayBindingError("discovery result binding is stale")
    if not _same(dict(binding.get("strict_discovery_audit") or {}), strict_audit):
        raise ReplayBindingError("strict discovery audit binding is stale")
    if not _same(dict(binding.get("current_forced_return_runner") or {}), RUNNER):
        raise ReplayBindingError("current forced-return runner binding is stale")
    manifest, discovery, audit = _read(bound_manifest), _read(bound_discovery), _read(strict_audit)
    if (
        str(manifest.get("payload_sha256") or "") != _payload_sha256(manifest)
        or discovery.get("status") != "pass_c3_candidate_discovery"
        or str(dict(discovery.get("dispatch_manifest") or {}).get("sha256") or "") != _sha(bound_manifest)
        or audit.get("gate_status") != "pass_city_only_c3_collection_discovery_strict_lineage_and_runtime_opportunity"
        or dict(audit.get("discovery_result") or {}) != _binding(bound_discovery)
    ):
        raise ReplayBindingError("historical City discovery lineage is not replay-safe")
    job_id = str(binding.get("job_id") or "")
    scenario_cell = str(binding.get("scenario_cell_id") or "G0T1")
    geometry_owner = str(binding.get("geometry_owner") or SCENARIO_OWNERS.get(scenario_cell) or "")
    jobs = [dict(row) for row in manifest.get("jobs") or [] if str(row.get("job_id") or "") == job_id]
    if len(jobs) != 1:
        raise ReplayBindingError("forced replay binding job is missing or ambiguous")
    job = jobs[0]
    base_seed = int(job.get("base_seed", -1))
    if (
        not _dispatch_contract_matches_job(manifest=manifest, job=job)
        or base_seed < 0
        or scenario_cell not in SCENARIO_OWNERS
        or geometry_owner != SCENARIO_OWNERS[scenario_cell]
        or job_id != _expected_city_job_id(job=job, base_seed=base_seed, scenario_cell=scenario_cell)
        or job.get("layout_id") != "RIVERMARK_CITY"
        or job.get("scenario_cell_id") != scenario_cell
        or job.get("geometry_owner") != geometry_owner
        or job.get("runtime_overlay") != "T1_F4_F5"
        or job.get("within_city_only") is not True
        or job.get("map_disjoint") is not False
        or Path(str(job.get("output_dir") or "")).resolve() != bound_discovery.parent.resolve()
    ):
        raise ReplayBindingError("forced replay binding has wrong City seed/cell/output")
    for key in (
        "source_manifest_index",
        "source_public_manifest",
        "source_hidden_manifest_evaluator_only",
        "source_audit_manifest",
        "adapter_binding",
        "adapter_verification",
        "public_manifest",
        "hidden_manifest_evaluator_only",
    ):
        record = dict(dict(job.get("inputs") or {}).get(key) or {})
        if not _same(record, Path(str(record.get("path") or "")).resolve()):
            raise ReplayBindingError(f"historical City job input is stale: {key}")
    if dict(binding.get("permissions") or {}).get("forced_execution") is not False:
        raise ReplayBindingError("replay binding may not self-authorize a rollout")
    return manifest


def validate(binding_path: Path, *, manifest_path: Path, discovery_path: Path) -> dict[str, Any]:
    """Validate a historical dispatch only through a current replay binding."""
    return _validate(binding_path, manifest_path=manifest_path, discovery_path=discovery_path)


def permitted_recovery_output_dir(
    binding_path: Path, *, manifest_path: Path, discovery_path: Path
) -> tuple[Path, int] | None:
    """Return the one alternate output shard explicitly bound for a recovery.

    Normal forced labels are confined below the discovery job.  A pre-launch
    failure has no runner output to reconcile, so a separately authorized
    recovery needs a new immutable output root while still reusing the
    completed discovery.  This exception is opt-in and carried by the replay
    binding itself; it is never inferred from a caller supplied path.
    """
    _validate(binding_path, manifest_path=manifest_path, discovery_path=discovery_path)
    binding = _read(binding_path.resolve())
    recovery = dict(binding.get("recovery_output") or {})
    followup = dict(binding.get("followup_output") or {})
    if recovery and followup:
        raise ReplayBindingError("binding cannot name both recovery and follow-up output")
    alternate = recovery or followup
    if not alternate:
        return None
    action_index = int(alternate.get("action_index", 2 if recovery else -1))
    candidate = Path(str(alternate.get("path") or "")).resolve()
    protocol = str(alternate.get("protocol") or "")
    expected_protocol = "r7_action02_prelaunch_recovery_v1" if recovery else "r7_action03_followup_v1"
    if (
        not _is_project_output(candidate)
        or candidate.name != f"action_{action_index:02d}"
        or action_index not in {2, 3}
        or protocol != expected_protocol
    ):
        raise ReplayBindingError("alternate output binding is malformed")
    return candidate, action_index


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispatch", type=Path, required=True)
    parser.add_argument("--discovery-result", type=Path, required=True)
    parser.add_argument("--strict-discovery-audit", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--scenario-cell", choices=tuple(SCENARIO_OWNERS), default="G0T1")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--recovery-output-dir",
        type=Path,
        default=None,
        help="one separately versioned action_02 output shard after a zero-Isaac prelaunch failure",
    )
    parser.add_argument(
        "--followup-output-dir",
        type=Path,
        default=None,
        help="one separately authorized action_03 output shard after a completed action_02 recovery",
    )
    args = parser.parse_args()
    dispatch, discovery, strict_audit = (
        args.dispatch.resolve(), args.discovery_result.resolve(), args.strict_discovery_audit.resolve()
    )
    manifest, discovery_payload, strict_payload = _read(dispatch), _read(discovery), _read(strict_audit)
    jobs = [dict(row) for row in manifest.get("jobs") or [] if str(row.get("job_id") or "") == args.job_id]
    if len(jobs) != 1:
        raise ReplayBindingError("requested replay job is missing or ambiguous")
    job = jobs[0]
    geometry_owner = SCENARIO_OWNERS[args.scenario_cell]
    checks = {
        "dispatch_contract_matches_job": _dispatch_contract_matches_job(manifest=manifest, job=job),
        "historical_dispatch_payload_integrity": str(manifest.get("payload_sha256") or "") == _payload_sha256(manifest),
        "historical_discovery_bound_to_dispatch": str(dict(discovery_payload.get("dispatch_manifest") or {}).get("sha256") or "") == _sha(dispatch),
        "strict_discovery_lineage_passed": strict_payload.get("gate_status") == "pass_city_only_c3_collection_discovery_strict_lineage_and_runtime_opportunity",
        "strict_audit_binds_discovery": dict(strict_payload.get("discovery_result") or {}) == _binding(discovery),
        "required_city_job": (
            int(job.get("base_seed", -1)) >= 0
            and args.job_id
            == _expected_city_job_id(
                job=job,
                base_seed=int(job.get("base_seed", -1)),
                scenario_cell=args.scenario_cell,
            )
            and job.get("layout_id") == "RIVERMARK_CITY"
            and job.get("scenario_cell_id") == args.scenario_cell
            and job.get("geometry_owner") == geometry_owner
            and job.get("runtime_overlay") == "T1_F4_F5"
            and job.get("within_city_only") is True
            and job.get("map_disjoint") is False
            and Path(str(job.get("output_dir") or "")).resolve() == discovery.parent.resolve()
        ),
        "current_runner_exists": RUNNER.is_file(),
    }
    if not all(checks.values()):
        raise ReplayBindingError(f"replay binding prerequisites failed: {[key for key, value in checks.items() if not value]}")
    if args.recovery_output_dir is not None and args.followup_output_dir is not None:
        raise ReplayBindingError("only one alternate output mode may be requested")
    recovery_output: dict[str, Any] | None = None
    followup_output: dict[str, Any] | None = None
    if args.recovery_output_dir is not None:
        recovery_path = args.recovery_output_dir.resolve()
        if args.job_id != "city_only_c3_seed2026079701_g0t1" or not _is_project_output(recovery_path):
            raise ReplayBindingError("recovery output must be an in-repository r7 G0T1 path")
        if recovery_path.name != "action_02" or recovery_path.exists():
            raise ReplayBindingError("recovery output must be a new action_02 shard")
        recovery_output = {
            "path": str(recovery_path),
            "protocol": "r7_action02_prelaunch_recovery_v1",
            "historical_prelaunch_failure_only": True,
        }
    if args.followup_output_dir is not None:
        followup_path = args.followup_output_dir.resolve()
        if args.job_id != "city_only_c3_seed2026079701_g0t1" or not _is_project_output(followup_path):
            raise ReplayBindingError("follow-up output must be an in-repository r7 G0T1 path")
        if followup_path.name != "action_03" or followup_path.exists():
            raise ReplayBindingError("follow-up output must be a new action_03 shard")
        followup_output = {
            "path": str(followup_path),
            "action_index": 3,
            "protocol": "r7_action03_followup_v1",
            "predecessor": "r7_action02_prelaunch_recovery_completed",
        }
    payload = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "historical_dispatch": _binding(dispatch),
        "historical_dispatch_payload_sha256": str(manifest.get("payload_sha256") or ""),
        "discovery_result": _binding(discovery),
        "strict_discovery_audit": _binding(strict_audit),
        "current_forced_return_runner": _binding(RUNNER),
        "job_id": args.job_id,
        "scenario_cell_id": args.scenario_cell,
        "geometry_owner": geometry_owner,
        "job": job,
        "checks": checks,
        "permissions": {"forced_execution": False, "collection": False, "training": False, "c4": False, "c5": False, "validation64": False, "blind128": False},
        "isaac_started": False,
        "long_rollout_started": False,
        "gate_status": "pass_city_only_c3_forced_replay_binding",
        "historical_current_boundary": "the_completed_city_discovery_is_an_immutable_execution_fact;_the_current_forced_runner_is_bound_only_to_a_new_replay_execution",
        "recovery_output": recovery_output,
        "followup_output": followup_output,
        "claim_boundary": "CPU-only binding for a future one-action replay from episode start. It does not authorize or execute a forced return, collection, training, RL, QD, validation, blind, or generalization claim.",
    }
    _write_new(args.output.resolve(), payload)
    validate(args.output.resolve(), manifest_path=dispatch, discovery_path=discovery)
    print(json.dumps({"output": str(args.output.resolve()), "gate_status": payload["gate_status"], "checks": checks}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
