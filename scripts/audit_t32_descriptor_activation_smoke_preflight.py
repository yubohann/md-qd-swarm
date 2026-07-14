"""Audit a real descriptor activation-smoke JobManifest without launching Isaac."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from build_t32_candidate_action_dataset import _feature_names as current_candidate_feature_names
from run_t32_descriptor_causality_smoke import (
    _command_for_job,
    _load_verified_manifest,
)
from t32_descriptor_causality_contract import ContractError, file_sha256, write_json
from t32_descriptor_causality_smoke_contract_v2 import SMOKE_TOKENS


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", required=True)
    parser.add_argument("--output", default="")
    return parser.parse_args()


def _flag_value(command: list[str], flag: str) -> str:
    indices = [index for index, value in enumerate(command) if value == flag]
    if len(indices) != 1 or indices[0] + 1 >= len(command):
        raise ContractError(f"Command must contain exactly one readable {flag}: {command}")
    return command[indices[0] + 1]


def audit_preflight(manifest_path: Path, output_path: Path | None = None) -> dict[str, Any]:
    manifest_path = manifest_path.resolve()
    manifest = _load_verified_manifest(manifest_path)
    errors: list[str] = []
    commands: list[dict[str, Any]] = []
    pairs: set[tuple[int, int]] = set()
    outputs: set[str] = set()
    forbidden_tokens = {
        "--allow-legacy-diagnostic-runner",
        "run_s4_s5_e9_live_cf2x_formal_matrix.py",
        "validation64",
        "blind128",
    }

    actor_artifact = (manifest.get("input_artifacts") or {}).get("candidate_actor_checkpoint") or {}
    actor_contract = actor_artifact.get("embedded_contract") or {}
    current_feature_names = list(current_candidate_feature_names())
    checkpoint_feature_names = list(actor_contract.get("candidate_feature_names") or [])
    checkpoint_feature_dim = int(actor_contract.get("candidate_feature_dim", -1))
    if actor_artifact.get("feature_abi_compatible") is not True:
        errors.append("candidate_actor_feature_abi_not_marked_compatible")
    if checkpoint_feature_dim != len(current_feature_names):
        errors.append(
            f"candidate_actor_feature_dim_{checkpoint_feature_dim}_expected_{len(current_feature_names)}"
        )
    if checkpoint_feature_names != current_feature_names:
        errors.append("candidate_actor_feature_names_do_not_match_current_candidateset_schema")
    if int(actor_contract.get("desc_dim", -1)) != 8:
        errors.append("candidate_actor_descriptor_dim_must_be_8")
    if bool(actor_contract.get("true_rl_actor_critic")):
        errors.append("activation_smoke_must_not_be_mislabelled_as_true_actor_critic")

    for job in manifest["jobs"]:
        seed = int(job["seed"])
        token = int(job["descriptor_token_index"])
        command = _command_for_job(manifest_path, manifest, job)
        pair = (seed, token)
        output_dir = str(Path(job["output_dir"]).resolve())
        if pair in pairs:
            errors.append(f"duplicate_seed_token:{seed}:{token}")
        if output_dir in outputs:
            errors.append(f"duplicate_output_dir:{output_dir}")
        pairs.add(pair)
        outputs.add(output_dir)
        expected_flags = {
            "--job-manifest": str(manifest_path),
            "--job-id": str(job["job_id"]),
        }
        for flag, expected in expected_flags.items():
            try:
                actual = _flag_value(command, flag)
            except ContractError as exc:
                errors.append(f"{job['job_id']}:{exc}")
                continue
            if actual != expected:
                errors.append(f"{job['job_id']}:{flag}={actual!r}_expected_{expected!r}")
        present_forbidden = sorted(forbidden_tokens.intersection(command))
        if present_forbidden:
            errors.append(f"{job['job_id']}:forbidden_command_tokens:{present_forbidden}")
        adapter_path = Path(command[1]).resolve() if len(command) > 1 else Path("missing")
        if adapter_path.name != "run_t32_descriptor_activation_row.py" or not adapter_path.is_file():
            errors.append(f"{job['job_id']}:noncanonical_row_adapter:{adapter_path}")
            adapter_hash = ""
        else:
            adapter_hash = file_sha256(adapter_path)
            adapter_text = adapter_path.read_text(encoding="utf-8-sig")
            if "run_s4_s5_e9_live_cf2x_formal_matrix.py" in adapter_text:
                errors.append(f"{job['job_id']}:row_adapter_references_legacy_e9")
            if "direct_manifest_bound_e8g_row_adapter_v1" not in adapter_text:
                errors.append(f"{job['job_id']}:row_adapter_lacks_current_backend_marker")
        commands.append(
            {
                "job_id": str(job["job_id"]),
                "seed": seed,
                "descriptor_token_index": token,
                "output_dir": output_dir,
                "row_adapter_sha256": adapter_hash,
            }
        )

    expected_pairs = {
        (int(seed), int(token))
        for seed in manifest["seeds"]
        for token in SMOKE_TOKENS
    }
    if pairs != expected_pairs:
        errors.append("seed_token_grid_mismatch")
    if len(commands) != 32:
        errors.append(f"job_count_{len(commands)}_expected_32")
    if int(manifest["execution"]["max_parallel_isaac_processes"]) != 4:
        errors.append("manifest_parallel_cap_must_be_4")

    passed = not errors
    gate = {
        "schema": "md_qd_swarm_t32_descriptor_activation_smoke_preflight_v1",
        "created_at_utc": _timestamp(),
        "gate_status": (
            "pass_descriptor_activation_smoke_preflight"
            if passed
            else "fail_descriptor_activation_smoke_preflight"
        ),
        "passed": passed,
        "job_manifest_path": str(manifest_path),
        "job_manifest_sha256": file_sha256(manifest_path),
        "seeds": list(manifest["seeds"]),
        "descriptor_token_indices": list(SMOKE_TOKENS),
        "planned_row_count": len(commands),
        "maximum_parallel_isaac_processes": 4,
        "runtime_retask_enabled": False,
        "execution_backend": "direct_manifest_bound_e8g_row_adapter_v1",
        "legacy_e9_matrix_runner_used": False,
        "current_train_side_activation_contract_compatible": True,
        "learned_checkpoint_activation_probe_only": True,
        "candidate_actor_feature_abi_compatible": (
            checkpoint_feature_dim == len(current_feature_names)
            and checkpoint_feature_names == current_feature_names
        ),
        "candidate_actor_feature_dim": checkpoint_feature_dim,
        "current_candidate_feature_dim": len(current_feature_names),
        "policy_independent_descriptor_controllability_established": False,
        "formal_descriptor_causality_established": False,
        "formal_qd_archive_claim_unlocked": False,
        "execution_started": False,
        "errors": errors,
        "commands": commands,
    }
    destination = output_path or manifest_path.parent / "descriptor_activation_smoke_preflight.json"
    write_json(destination, gate)
    return gate


def main() -> int:
    args = _parse_args()
    try:
        gate = audit_preflight(
            Path(args.job_manifest),
            Path(args.output).resolve() if str(args.output).strip() else None,
        )
    except ContractError as exc:
        print(f"descriptor activation preflight blocked: {exc}")
        return 2
    print(gate["gate_status"])
    return 0 if gate["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
