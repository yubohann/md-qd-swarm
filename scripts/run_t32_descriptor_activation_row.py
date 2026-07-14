"""Run one manifest-bound G1T0 descriptor activation row directly on E8g.

This adapter bypasses the retired E9 matrix orchestrator.  It is train-side
activation evidence only and can never grant formal descriptor causality,
formal QD, validation, blind-test, or paper-table permission.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess
from typing import Any

from run_t32_descriptor_causality_smoke import _load_verified_manifest
from t32_descriptor_causality_contract import (
    ContractError,
    REPO_ROOT,
    file_sha256,
    load_json,
    resolve_repo_path,
    write_json,
)


E8G_RUNNER = (REPO_ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py").resolve()


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--command-only", action="store_true")
    parser.add_argument(
        "--output-dir",
        default="",
        help="Command-only output override. Live execution must use the JobManifest-bound output.",
    )
    return parser.parse_args()


def _manifest_row(index: dict[str, Any], seed: int, target_count: int) -> dict[str, Any]:
    rows = list(index.get("manifests") or index.get("items") or index.get("rows") or [])
    matches = [
        dict(row)
        for row in rows
        if isinstance(row, dict)
        and int(row.get("seed", row.get("layout_seed", -1))) == seed
        and int(row.get("target_count", 0)) == target_count
    ]
    if len(matches) != 1:
        raise ContractError(
            f"Expected one target-manifest row for seed={seed}, T={target_count}; found {len(matches)}"
        )
    return matches[0]


def _bound_manifest_file(row: dict[str, Any], role: str) -> Path:
    path = resolve_repo_path(str(row.get(f"{role}_manifest") or ""))
    expected = str(row.get(f"{role}_manifest_file_sha256") or "").lower()
    if not path.is_file() or not expected or file_sha256(path).lower() != expected:
        raise ContractError(f"Bound {role} manifest is absent or stale: {path}")
    return path


def _build_command(
    manifest: dict[str, Any], job: dict[str, Any], output_dir: Path
) -> tuple[list[str], Path, Path]:
    artifacts = manifest["input_artifacts"]
    execution = manifest["execution"]
    intervention = manifest["descriptor_intervention"]
    index_path = Path(str(artifacts["target_manifest_index"]["path"])).resolve()
    index = load_json(index_path)
    row = _manifest_row(index, int(job["seed"]), int(execution["target_count"]))
    public_manifest = _bound_manifest_file(row, "public")
    hidden_manifest = _bound_manifest_file(row, "hidden")
    isaac_python = Path(str(artifacts["isaac_python"]["path"])).resolve()
    if not isaac_python.is_file():
        raise ContractError(f"Bound Isaac interpreter is missing: {isaac_python}")
    if file_sha256(isaac_python).lower() != str(artifacts["isaac_python"]["sha256"]).lower():
        raise ContractError("Bound Isaac interpreter hash is stale")
    if file_sha256(E8G_RUNNER).lower() != str(manifest["runtime_code_sha256"]["live_runner"]).lower():
        raise ContractError("Canonical E8g runner hash is stale")

    command = [
        str(isaac_python),
        str(E8G_RUNNER),
        "--matrix-row-mode",
        "--live-method",
        "proposed_descriptor_conditioned_qd_rl",
        "--public-manifest",
        str(public_manifest),
        "--hidden-manifest",
        str(hidden_manifest),
        "--e8g-gate",
        str(artifacts["e8g_gate"]["path"]),
        "--output-dir",
        str(output_dir),
        "--smoke-seed",
        str(int(job["seed"])),
        "--coverage-seed-phase-cells",
        "0",
        "--coverage-seed-phase-cap-cells",
        "1",
        "--policy-updates",
        str(int(execution["policy_updates"])),
        "--steps-per-update",
        str(int(execution["steps_per_update"])),
        "--settle-steps",
        str(int(execution["settle_steps"])),
        "--telemetry-stride-updates",
        str(int(execution["telemetry_stride_updates"])),
        "--enable-proposed-neutral-public-sweep-base",
        "--live-descriptor-mode",
        "token_index",
        "--live-descriptor-pool-size",
        str(int(intervention["live_descriptor_pool_size"])),
        "--live-descriptor-pool-seed",
        str(int(intervention["live_descriptor_pool_seed"])),
        "--live-descriptor-token-index",
        str(int(job["descriptor_token_index"])),
        "--enable-t32-candidate-action-actor-route-starts",
        "--t32-candidate-action-selector",
        "actor_on",
        "--t32-candidate-actor-checkpoint",
        str(artifacts["candidate_actor_checkpoint"]["path"]),
        "--t32-descriptor-cell-ranker-checkpoint",
        str(artifacts["descriptor_cell_ranker_checkpoint"]["path"]),
        "--t32-candidate-action-top-k-per-source",
        str(int(execution["candidate_top_k_per_source"])),
        "--t32-candidate-action-max-candidates",
        str(int(execution["candidate_max_candidates"])),
        "--t32-candidate-action-ranker-top-k-per-agent",
        str(int(execution["candidate_ranker_top_k_per_agent"])),
    ]
    return command, public_manifest, hidden_manifest


def run_row(args: argparse.Namespace) -> dict[str, Any]:
    manifest_path = Path(args.job_manifest).resolve()
    manifest = _load_verified_manifest(manifest_path)
    jobs = [job for job in manifest["jobs"] if str(job.get("job_id")) == str(args.job_id)]
    if len(jobs) != 1:
        raise ContractError(f"Expected one JobManifest row for {args.job_id!r}; found {len(jobs)}")
    job = jobs[0]
    bound_output = Path(str(job["output_dir"])).resolve()
    if str(args.output_dir).strip():
        if not args.command_only:
            raise ContractError("Live execution cannot override the JobManifest-bound output directory")
        output_dir = Path(args.output_dir).resolve()
    else:
        output_dir = bound_output
    output_dir.mkdir(parents=True, exist_ok=True)
    command, public_manifest, hidden_manifest = _build_command(manifest, job, output_dir)

    contract = {
        "schema": "md_qd_swarm_t32_descriptor_activation_row_contract_v1",
        "created_at_utc": _timestamp(),
        "evidence_scope": "train_innerdev_g1t0_learned_checkpoint_activation_only",
        "selectors": ["actor_on"],
        "seeds": [int(job["seed"])],
        "descriptor_token_index": int(job["descriptor_token_index"]),
        "target_manifest_root": str(Path(manifest["input_artifacts"]["target_manifest_index"]["path"]).parent),
        "target_manifest_index": str(manifest["input_artifacts"]["target_manifest_index"]["path"]),
        "public_manifest": str(public_manifest),
        "hidden_manifest_evaluator_only": str(hidden_manifest),
        "execution_backend": "direct_manifest_bound_e8g_row_adapter_v1",
        "legacy_e9_matrix_runner_used": False,
        "current_train_side_activation_contract_compatible": True,
        "current_factorial_formal_protocol_compatible": False,
        "runtime_retask_enabled": False,
        "post_confirm_actor_enabled": False,
        "paper_main_table_permission": False,
        "validation64_promotion_unlocked": False,
        "formal_descriptor_causality_established": False,
        "formal_qd_archive_claim_unlocked": False,
    }
    write_json(output_dir / "candidate_actor_contract_manifest.json", contract)
    plan = {
        "schema": "md_qd_swarm_t32_descriptor_activation_row_plan_v1",
        "created_at_utc": _timestamp(),
        "job_manifest_path": str(manifest_path),
        "job_manifest_sha256": file_sha256(manifest_path),
        "job_id": str(job["job_id"]),
        "seed": int(job["seed"]),
        "descriptor_token_index": int(job["descriptor_token_index"]),
        "command": command,
        "launcher_mode": "direct_manifest_bound_isaac_python_argv",
        "legacy_e9_matrix_runner_used": False,
        "command_only": bool(args.command_only),
        "execution_started": False,
        "paper_main_table_permission": False,
        "formal_descriptor_causality_established": False,
    }
    plan_path = output_dir / "descriptor_activation_row_plan.json"
    write_json(plan_path, plan)
    if args.command_only:
        return {**plan, "gate_status": "descriptor_activation_row_planned_only", "passed": True}

    plan["execution_started"] = True
    plan["started_at_utc"] = _timestamp()
    write_json(plan_path, plan)
    result = subprocess.run(command, cwd=REPO_ROOT)
    gate_path = output_dir / "gate_decision.json"
    gate = load_json(gate_path) if gate_path.is_file() else {}
    checks = {
        "returncode_zero": int(result.returncode) == 0,
        "gate_exists": gate_path.is_file(),
        "matrix_row_complete": str(gate.get("gate_status") or "") == "matrix_row_complete",
        "matrix_row_execution_ok": gate.get("matrix_row_execution_ok") is True,
        "initial_route_start": str(gate.get("decision_context") or "") == "initial_route_start",
        "token_mode": str(gate.get("live_descriptor_mode_effective") or "") == "token_index",
        "token_index_match": int(gate.get("live_descriptor_selected_pool_index", -1))
        == int(job["descriptor_token_index"]),
        "runtime_retask_absent": int(gate.get("retask_actor_decision_count", 0) or 0) == 0,
        "post_confirm_absent": int(gate.get("post_confirm_actor_decision_count", 0) or 0) == 0,
    }
    passed = all(checks.values())
    artifact = {
        "schema": "md_qd_swarm_t32_descriptor_activation_row_result_v1",
        "created_at_utc": _timestamp(),
        "job_manifest_path": str(manifest_path),
        "job_manifest_sha256": file_sha256(manifest_path),
        "job_id": str(job["job_id"]),
        "seed": int(job["seed"]),
        "descriptor_token_index": int(job["descriptor_token_index"]),
        "execution_returncode": int(result.returncode),
        "checks": checks,
        "gate_status": "pass_descriptor_activation_row_execution" if passed else "fail_descriptor_activation_row_execution",
        "passed": passed,
        "legacy_e9_matrix_runner_used": False,
        "current_train_side_activation_contract_compatible": True,
        "learned_checkpoint_activation_probe_only": True,
        "policy_independent_descriptor_controllability_established": False,
        "formal_descriptor_causality_established": False,
        "formal_qd_archive_claim_unlocked": False,
        "paper_main_table_permission": False,
    }
    write_json(output_dir / "descriptor_activation_row_result.json", artifact)
    plan["execution_completed"] = True
    plan["finished_at_utc"] = _timestamp()
    plan["run_state"] = "completed_pass" if passed else "completed_fail"
    write_json(plan_path, plan)
    return artifact


def main() -> int:
    try:
        result = run_row(_parse_args())
    except ContractError as exc:
        print(f"descriptor activation row blocked: {exc}")
        return 2
    print(result["gate_status"])
    return 0 if bool(result.get("passed")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
