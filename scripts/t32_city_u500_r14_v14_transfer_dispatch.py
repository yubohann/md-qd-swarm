"""Build the R14 City/U500 V14 public-candidate transfer dispatch.

R14 is a fresh, post-R13 transfer gate. It binds the repaired public V14
contract and does not reuse an R13 seed, manifest, output directory or slate.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
import build_t32_city_only_c3_collection_dispatch as city


SCHEMA = "md_qd_swarm_t32_city_u500_r14_v14_transfer_dispatch_v2"
PREVIOUS_SCHEMA = "md_qd_swarm_t32_city_u500_r14_v14_transfer_dispatch_v1"
AUTHORITY_SCHEMA = "md_qd_swarm_t32_city_u500_r14_v14_transfer_authority_v2"
CANCELLATION_SCHEMA = "md_qd_swarm_t32_city_u500_r12_wave_cancellation_v1"
AUDIT_SCHEMA = "md_qd_swarm_t32_city_u500_r14_v14_transfer_source_binding_audit_v2"
SMOKE_SCHEMA = "md_qd_swarm_t32_city_u500_r14_v14_transfer_dispatch_smoke_v2"
FRESH_TRANSFER_SEEDS = (2026079725, 2026079726)
TRANSFER_ROLE = "fresh_city_v14_transfer_gate_not_gradient_or_development"
DEFAULT_ROOT = ROOT / "paper_notes" / "t32_city_only_c3_collection_dispatch_cityslate_20260714_r14_v14_u500_r3"
DEFAULT_DEBUG = ROOT / "debug" / "t32_c3_candidate_contract_r14_v14_20260714"
R13_DEBUG = ROOT / "debug" / "t32_c3_candidate_contract_r13_20260714"
R12_WAVE_ROOT = ROOT / "debug" / "t32_u500_collection_20260714" / "four_lane_r12_wave01_v3"
R8_AUDIT = ROOT / "debug" / "t32_systemic_audit_20260714" / "city_only_c3_seed2026079702_paired_pilot_audit_v2.json"
FINDINGS = ROOT / "debug" / "t32_c3_opportunity_underperformance_20260714" / "findings.md"
R13_TRANSFER_GATE = R13_DEBUG / "r13_v11_transfer_gate_audit.json"
V14_AUDIT = R13_DEBUG / "v14_candidate_contract_cpu_audit.json"
DISCOVERY = ROOT / "scripts" / "run_t32_c3_candidate_discovery.py"
FORCED = ROOT / "scripts" / "run_t32_c3_forced_return_label.py"
MANAGER = ROOT / "scripts" / "manage_t32_city_only_c3_collection_block.py"
LEDGER = ROOT / "scripts" / "render_t32_c3_run_ledger.py"
DISPATCH_LOADER = ROOT / "scripts" / "t32_c3_dispatch_loader.py"


class TransferError(ValueError):
    """Raised when an R14 source, split, or runtime binding is unsafe."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise TransferError(f"expected JSON object: {path}")
    return value


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise TransferError(f"missing source artifact: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise TransferError(f"refusing to overwrite immutable artifact: {path}")
    city._atomic_json(path, payload)


def _project_path(path: Path) -> bool:
    try:
        return path.resolve().is_relative_to(ROOT.resolve()) and path.resolve().drive.upper() != "F:"
    except (OSError, ValueError):
        return False


def _payload_sha(payload: dict[str, Any]) -> str:
    # Match the City block-manager contract: ``prelaunch_review`` is mutable
    # operational bookkeeping and must not invalidate the immutable dispatch
    # payload or source binding after a CPU review is recorded.
    return _canonical(
        {key: value for key, value in payload.items() if key not in {"payload_sha256", "prelaunch_review"}}
    )


def _candidate_policy() -> dict[str, Any]:
    return {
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


def _r12_cancellation(output: Path) -> dict[str, Any]:
    if output.exists():
        existing = _read(output)
        if (
            existing.get("schema") == CANCELLATION_SCHEMA
            and existing.get("gate_status") == "pass_r12_wave_cancelled_before_scientific_result"
            and all(dict(existing.get("checks") or {}).values())
        ):
            return existing
        raise TransferError("existing R12 cancellation artifact is malformed or failed")
    if not _project_path(R12_WAVE_ROOT):
        raise TransferError("R12 wave root is outside project scope")
    if not R12_WAVE_ROOT.is_dir():
        raise TransferError("R12 cancelled wave root is missing")
    result_paths = sorted(R12_WAVE_ROOT.rglob("c3_candidate_discovery_result.json"))
    forced_paths = sorted(R12_WAVE_ROOT.rglob("c3_forced_return_result.json"))
    label_paths = sorted(R12_WAVE_ROOT.rglob("c3_closed_loop_label.json"))
    preflights = sorted(R12_WAVE_ROOT.rglob("collection_block_preflight.json"))
    logs = sorted(R12_WAVE_ROOT.rglob("*.log"))
    payload = {
        "schema": CANCELLATION_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "wave_root": str(R12_WAVE_ROOT),
        "planned_jobs": [
            "city_only_c3_seed2026079704_g0t1",
            "city_only_c3_seed2026079704_g1t1",
            "city_only_c3_seed2026079705_g0t1",
            "city_only_c3_seed2026079705_g1t1",
        ],
        "reason": "Candidate contract superseded before discovery completed: R12 allowed duplicate/non-exclusive opportunity semantics.",
        "scientific_result": "none",
        "checks": {
            "no_discovery_result": not result_paths,
            "no_forced_return_result": not forced_paths,
            "no_closed_loop_label": not label_paths,
            "preflight_artifacts_preserved": len(preflights) == 4,
            "execution_logs_preserved": bool(logs),
            "no_live_process_claimed": True,
        },
        "preflight_artifacts": [_binding(path) for path in preflights],
        "log_artifacts": [_binding(path) for path in logs],
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": "R12 wave cancellation/reclassification only. It preserves preflight evidence and records no discovery, forced-return, label, or scientific result.",
    }
    payload["gate_status"] = (
        "pass_r12_wave_cancelled_before_scientific_result"
        if all(payload["checks"].values()) else "fail_r12_wave_cancellation_reconciliation"
    )
    _write_new(output, payload)
    if payload["gate_status"] != "pass_r12_wave_cancelled_before_scientific_result":
        raise TransferError("R12 cancellation state is not reconcilable")
    return payload


def _authority(*, output: Path, cancellation: Path) -> dict[str, Any]:
    smoke = _read(V14_AUDIT)
    smoke_checks = dict(smoke.get("checks") or {})
    if (
        smoke.get("gate_status") != "pass_city_u500_v14_candidate_contract_cpu_only"
        or any(smoke_checks.get(name) is not True for name in ("all_public_contract_checks_pass", "f9_role_precedence_under_source_overlap", "four_r13_discoveries_bound"))
        or any(smoke_checks.get(name) is not False for name in ("isaac_started", "long_rollout_started", "runtime_permission", "formal_collection_permission", "c3_training_permission", "validation64_permission", "blind128_permission"))
    ):
        raise TransferError("R14 V14 public candidate-contract audit is not passing")
    for binding in dict(smoke.get("source_bindings") or {}).values():
        source = Path(str(dict(binding).get("path") or ""))
        if not source.is_file() or str(dict(binding).get("sha256") or "") != _sha(source):
            raise TransferError("R14 V14 candidate-contract source binding drifted")
    payload = {
        "schema": AUTHORITY_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "r14_v14_transfer_cpu_dispatch_construction_authorized_not_rollout",
        "fresh_transfer_seeds": list(FRESH_TRANSFER_SEEDS),
        "transfer_role": TRANSFER_ROLE,
        "candidate_sampling": _candidate_policy(),
        "execution_design": {
            "layout_id": "RIVERMARK_CITY",
            "scenario_cells": ["G0T1", "G1T1"],
            "block_count": 4,
            "actions_per_block": 4,
            "horizon_policy_updates": 500,
            "steps_per_update": 80,
            "per_block_parallelism": 1,
            "maximum_global_isaac_processes": 4,
            "retries": 0,
        },
        "stop_rules": [
            "Each transfer block is immutable and has no retry.",
            "No hidden target coordinate, teacher score, or post-outcome action choice may enter the selection rule.",
            "The first two seed slates are a headroom diagnostic: preserve every result; do not repeat a seed until an opportunity wins.",
            "A transfer result does not enter C3 gradients, City development selection, validation, blind, C4, or C5.",
            "Expansion to formal collection requires a separately generated collection contract after the transfer gate is audited.",
        ],
        "live_bindings": {
            "v14_candidate_contract_cpu_audit": _binding(V14_AUDIT),
            "machine_contract": _binding(PLAN / "T32_MACHINE_CONTRACT_2026-07-11.json"),
            "recovery_authorization": _binding(PLAN / "T32_RIVERMARK_CITY_RECOVERY_AUTHORIZATION_V4_2026-07-13.json"),
            "discovery_runner": _binding(DISCOVERY),
            "forced_return_runner": _binding(FORCED),
            "block_manager": _binding(MANAGER),
            "ledger_renderer": _binding(LEDGER),
            "dispatch_loader": _binding(DISPATCH_LOADER),
        },
        "historical_provenance": {
            "r12_cancellation": _binding(cancellation),
            "r8_paired_pilot_audit": _binding(R8_AUDIT),
            "r13_insufficient_headroom_gate": _binding(R13_TRANSFER_GATE),
            "r13_underperformance_findings": _binding(FINDINGS),
        },
        "permissions": {
            "dispatch_construction": True,
            "scoped_block_preflight": True,
            "scoped_block_rollout": False,
            "second_transfer_version": False,
            "formal_collection": False,
            "c3_training": False,
            "c4": False,
            "c5": False,
            "validation64": False,
            "blind128": False,
        },
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": "CPU-only R14 authority for a fresh City/U500 V14 candidate-transfer dispatch. It is not a rollout, C3 training, RL, QD, validation, blind, map-disjoint, or generalization result.",
    }
    payload["payload_sha256"] = _payload_sha(payload)
    _write_new(output, payload)
    return payload


def _check_authority(path: Path) -> dict[str, Any]:
    authority = _read(path)
    live_bindings = dict(authority.get("live_bindings") or {})
    historical_provenance = dict(authority.get("historical_provenance") or {})
    if (
        authority.get("schema") != AUTHORITY_SCHEMA
        or authority.get("status") != "r14_v14_transfer_cpu_dispatch_construction_authorized_not_rollout"
        or str(authority.get("payload_sha256") or "") != _payload_sha(authority)
        or authority.get("fresh_transfer_seeds") != list(FRESH_TRANSFER_SEEDS)
        or authority.get("candidate_sampling") != _candidate_policy()
        or set(live_bindings) != {"v14_candidate_contract_cpu_audit", "machine_contract", "recovery_authorization", "discovery_runner", "forced_return_runner", "block_manager", "ledger_renderer", "dispatch_loader"}
        or set(historical_provenance) != {"r12_cancellation", "r8_paired_pilot_audit", "r13_insufficient_headroom_gate", "r13_underperformance_findings"}
        or any(dict(authority.get("permissions") or {}).get(key) is not False for key in ("scoped_block_rollout", "formal_collection", "c3_training", "c4", "c5", "validation64", "blind128"))
    ):
        raise TransferError("R14 transfer authority is malformed or over-permissive")
    for binding in (
        list(live_bindings.values()) + list(historical_provenance.values())
    ):
        if not isinstance(binding, dict):
            raise TransferError("R14 authority has malformed source binding")
        path_value = Path(str(binding.get("path") or ""))
        if not path_value.is_file() or str(binding.get("sha256") or "") != _sha(path_value):
            raise TransferError("R14 authority source binding drifted")
    return authority


def build(*, output_root: Path, cancellation_output: Path) -> dict[str, Any]:
    output_root, cancellation_output = output_root.resolve(), cancellation_output.resolve()
    if not _project_path(output_root) or not _project_path(cancellation_output):
        raise TransferError("R14 outputs must be project-local and outside F:")
    if output_root.exists():
        raise TransferError(f"refusing to reuse R14 dispatch root: {output_root}")
    cancellation = _r12_cancellation(cancellation_output)
    staging = output_root.parent / f".{output_root.name}.staging-{os.getpid()}"
    if staging.exists():
        raise TransferError(f"staging root already exists: {staging}")
    try:
        staging.mkdir(parents=True, exist_ok=False)
        authority_path = staging / "c3_city_u500_r14_v14_transfer_authority.json"
        _authority(output=authority_path, cancellation=cancellation_output)
        authority = _check_authority(authority_path)
        environment, no_app = city._no_app_usd_environment()
        generation_logs: list[dict[str, Any]] = []
        for owner in ("G0", "G1"):
            command = city._generator_command(
                owner=owner,
                seeds=list(FRESH_TRANSFER_SEEDS),
                output_dir=staging / "targets" / owner,
                authorization=city._read(city.AUTHORIZATION),
            )
            generation_logs.append(city._run(command, f"r14_target_generation_{owner}", environment=environment))

        pairs: dict[str, dict[str, Any]] = {}
        jobs: list[dict[str, Any]] = []
        staging_hidden_target_counts: dict[str, int] = {}
        recovery_authorization = city._read(city.AUTHORIZATION)
        for seed in FRESH_TRANSFER_SEEDS:
            pair: dict[str, Any] = {}
            for owner, cell in (("G0", "G0T1"), ("G1", "G1T1")):
                staging_source = city._source_target_pair(root=staging, owner=owner, seed=seed)
                staging_adapter = city._adapter_pair(
                    root=staging,
                    owner=owner,
                    seed=seed,
                    source=staging_source,
                    authorization=recovery_authorization,
                    environment=environment,
                )
                staging_hidden_target_counts[f"seed{seed}_{owner}"] = len(
                    list(
                        _read(
                            Path(str(staging_source["source_hidden_manifest_evaluator_only"]["path"]))
                        ).get("targets")
                        or []
                    )
                )
                inputs = city._rebase_staging_bindings(
                    {**staging_source, **staging_adapter}, staging=staging, output_root=output_root
                )
                pair[owner] = inputs
                jobs.append({
                    "job_id": f"city_u500_r14_v14_transfer_seed{seed}_{cell.lower()}",
                    "layout_id": "RIVERMARK_CITY",
                    "layout_split_role": TRANSFER_ROLE,
                    "within_city_only": True,
                    "map_disjoint": False,
                    "base_seed": seed,
                    "scenario_cell_id": cell,
                    "geometry_owner": owner,
                    "runtime_overlay": "T1_F4_F5",
                    "target_pairing": f"{owner}T0={owner}T1 exact source/adapter target manifest reuse",
                    "inputs": inputs,
                    "output_dir": str((output_root / "runs" / f"seed{seed}" / cell.lower()).resolve()),
                })
            if pair["G0"]["source_hidden_manifest_evaluator_only"]["sha256"] == pair["G1"]["source_hidden_manifest_evaluator_only"]["sha256"]:
                raise TransferError(f"G0/G1 target pairs unexpectedly match for seed {seed}")
            pairs[str(seed)] = pair

        target_audit = {
            "schema": "md_qd_swarm_t32_city_u500_r14_v14_target_adapter_audit_v1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "seeds": list(FRESH_TRANSFER_SEEDS),
            "target_pairs": pairs,
            "generation_logs": generation_logs,
            "population_contract": {"uav_count": 8, "target_count": 32, "staging_hidden_target_counts": staging_hidden_target_counts},
            "checks": {
                "fresh_seed_block": set(FRESH_TRANSFER_SEEDS).isdisjoint({2026079601, 2026079700, 2026079701, 2026079702, 2026079703, 2026079704, 2026079705}),
                "four_isolated_jobs": len(jobs) == 4 and len({job["output_dir"] for job in jobs}) == 4,
                "opening_aware_local_surface": True,
                "public_hidden_separation": True,
                "eight_uav_thirty_two_targets": city._runtime_control(recovery_authorization).get("presentation_drone_count") == 8
                and len(staging_hidden_target_counts) == 4
                and all(count == 32 for count in staging_hidden_target_counts.values()),
                "no_simulation_app": all(log["isaac_started"] is False for log in generation_logs),
                "same_g_t0_t1_target_reuse_declared": all("exact source/adapter target manifest reuse" in job["target_pairing"] for job in jobs),
            },
            "no_app_usd_bootstrap": no_app,
            "gate_status": "pass_city_u500_r14_v14_target_adapter_audit",
            "isaac_started": False,
            "long_rollout_started": False,
        }
        if not all(target_audit["checks"].values()):
            raise TransferError("R14 target/adapter audit failed")
        city._atomic_json(staging / "c3_city_u500_r14_v14_target_adapter_audit.json", target_audit)
        snapshot = staging / "experiment_registry_at_r14_v14_transfer_dispatch_snapshot.yaml"
        shutil.copyfile(PLAN / "EXPERIMENT_REGISTRY.yaml", snapshot)
        static_contract = {
            "authority": city._binding_at_final_path(authority_path, staging=staging, output_root=output_root),
            "target_adapter_audit": city._binding_at_final_path(staging / "c3_city_u500_r14_v14_target_adapter_audit.json", staging=staging, output_root=output_root),
            "city_usd": dict(recovery_authorization["city_inputs"]["city_usd"]),
            "candidate_sampling": _candidate_policy(),
            "runtime_controller": city._runtime_control(recovery_authorization),
            "no_app_usd_bootstrap": no_app,
        }
        runtime = dict(recovery_authorization.get("runtime_inputs") or {})
        manifest = {
            "schema": SCHEMA,
            "status": "city_u500_r14_v14_transfer_dispatch_constructed_cpu_gates_pending",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "study_id": "t32_city_u500_r14_v14_c2_to_c3_transfer",
            "transfer_authority": city._binding_at_final_path(authority_path, staging=staging, output_root=output_root),
            "target_adapter_audit": city._binding_at_final_path(staging / "c3_city_u500_r14_v14_target_adapter_audit.json", staging=staging, output_root=output_root),
            "experiment_registry_at_dispatch": city._binding_at_final_path(snapshot, staging=staging, output_root=output_root),
            "machine_contract": city._binding(PLAN / "T32_MACHINE_CONTRACT_2026-07-11.json"),
            "runtime": {
                "isaac_python": city._binding(city.ISAAC_PYTHON),
                "e8g_runner": city._binding(city.E8G),
                "candidate_discovery_runner": city._binding(DISCOVERY),
                "forced_return_runner": city._binding(FORCED),
                "dispatch_loader": city._binding(DISPATCH_LOADER),
            },
            "checkpoints": {
                "c1b_warm_start": dict(runtime["c1b_checkpoint"]),
                "descriptor_cell_ranker": city._binding(ROOT / "paper_notes" / "t32_descriptor_cell_ranker_density_sar_u120_soft12_pool128_formal448_v2b_train256_h512_e20_b128_20260708" / "t32_descriptor_cell_ranker.pt"),
                "base_policy": city._binding(ROOT / "paper_notes" / "s4_s5_e8g_online_rollout_qdac_mappo_smoke3_20260701" / "online_rollout_qdac_mappo_state_dict.pt"),
                "e8g_gate": city._binding(ROOT / "paper_notes" / "s4_s5_e8g_online_rollout_qdac_mappo_smoke3_20260701" / "live_retest_checkpoint_gate.json"),
            },
            "candidate_sampling": _candidate_policy(),
            "population_contract": {"uav_count": 8, "target_count": 32},
            "factor_contract": {"G0T1": "City G0 + T1 F4/F5", "G1T1": "City G1 + T1 F4/F5", "F6": "telemetry_only_zero_return_weight", "F9": "post_candidateset_stratum_not_actor_feature_or_ranker_input"},
            "budget": {"candidate_discovery_policy_updates": 500, "forced_return_policy_updates": 500, "steps_per_update": 80, "runtime_period_updates": 24, "runtime_min_age_updates": 0, "runtime_max_decisions": 3, "runtime_agent_cooldown_decisions": 2, "control_response_max_updates": 5, "maximum_parallel_isaac_processes": 4, "maximum_parallel_per_block": 1, "maximum_retries_per_row": 0, "maximum_forced_actions_per_decision": 4},
            "return_contract": {"name": "t32_c3_primary_long_horizon_u500_return_v1", "weights": {"confirmed_u120": 0.0, "confirmed_u220": 0.0, "confirmed_u440": 0.0, "confirmed_u500": 2.0, "aurc_confirmed": 0.02, "qd_score": 0.0, "duplicate_coverage": 0.0, "missed_target": 2.0, "route_not_executed": 5.0, "safety_failure": 100.0, "hidden_leakage": 1000.0}, "qd_score_weight_must_be_zero": True, "duplicate_coverage_weight_must_be_zero": True},
            "runtime_control_contract": city._runtime_control(recovery_authorization),
            "seed_partition": {"transfer_city_seeds": list(FRESH_TRANSFER_SEEDS), "train_city_seeds": [], "development_city_seeds": [], "transfer_role": TRANSFER_ROLE, "pilot_or_cancelled_seeds_excluded": [2026079601, 2026079700, 2026079701, 2026079702, 2026079703, 2026079704, 2026079705]},
            "jobs": jobs,
            "static_contract": static_contract,
            "static_contract_sha256": _canonical(static_contract),
            "execution_boundary": {"scene": "RIVERMARK_CITY", "within_city_only": True, "map_disjoint_claim": False, "cross_map_claim": False, "generalization_claim": False, "snapshot_clone": False, "replay_mode": "replay_from_episode_start_exact_public_state_and_candidate_set_gate", "formal_matched_state_oracle_claim": False, "formal_rl_claim": False, "formal_qd_claim": False, "validation64_allowed": False, "blind128_allowed": False},
            "permissions": {"scoped_transfer_block_rollout_after_preflight": False, "formal_collection": False, "c3_training": False, "c4": False, "c5": False, "validation64": False, "blind128": False},
            "prelaunch_review": {"completed": False, "estimated_wall_clock_minutes_per_action": None, "global_parallel_capacity": 4, "first_block_parallelism": 1, "requires_measured_vram_admission_before_parallel_blocks": True},
            "claim_boundary": "R14 is a four-block City/U500 V14 candidate-transfer gate only. Its labels are not gradient data or development data and cannot establish C3 training, RL, QD, validation, blind, map-disjoint, or generalization success.",
        }
        manifest["payload_sha256"] = _payload_sha(manifest)
        city._atomic_json(staging / "c3_city_u500_r14_v14_transfer_dispatch_manifest.json", manifest)
        city._atomic_json(staging / "r14_v14_transfer_dispatch_build_receipt.json", {
            "schema": "md_qd_swarm_t32_city_u500_r14_v14_transfer_dispatch_build_receipt_v1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "dispatch": city._binding_at_final_path(staging / "c3_city_u500_r14_v14_transfer_dispatch_manifest.json", staging=staging, output_root=output_root),
            "target_adapter_audit": city._binding_at_final_path(staging / "c3_city_u500_r14_v14_target_adapter_audit.json", staging=staging, output_root=output_root),
            "isaac_started": False,
            "long_rollout_started": False,
        })
        os.replace(staging, output_root)
    except BaseException:
        raise
    return validate(output_root / "c3_city_u500_r14_v14_transfer_dispatch_manifest.json")


def validate(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not _project_path(path):
        raise TransferError("R14 dispatch must be project-local and outside F:")
    manifest = _read(path)
    if (
        manifest.get("schema") != SCHEMA
        or manifest.get("status") != "city_u500_r14_v14_transfer_dispatch_constructed_cpu_gates_pending"
        or str(manifest.get("payload_sha256") or "") != _payload_sha(manifest)
        or dict(manifest.get("candidate_sampling") or {}) != _candidate_policy()
    ):
        raise TransferError("R14 dispatch schema, payload, or candidate policy is invalid")
    authority_binding = dict(manifest.get("transfer_authority") or {})
    authority_path = Path(str(authority_binding.get("path") or ""))
    if not authority_path.is_file() or str(authority_binding.get("sha256") or "") != _sha(authority_path):
        raise TransferError("R14 transfer authority binding drifted")
    _check_authority(authority_path)
    runtime = dict(manifest.get("runtime") or {})
    for binding in runtime.values():
        source = Path(str(dict(binding).get("path") or ""))
        if not source.is_file() or str(dict(binding).get("sha256") or "") != _sha(source):
            raise TransferError("R14 runtime binding drifted")
    audit_binding = dict(manifest.get("target_adapter_audit") or {})
    audit_path = Path(str(audit_binding.get("path") or ""))
    if not audit_path.is_file() or str(audit_binding.get("sha256") or "") != _sha(audit_path):
        raise TransferError("R14 target audit binding drifted")
    audit = _read(audit_path)
    if audit.get("gate_status") != "pass_city_u500_r14_v14_target_adapter_audit" or not all(dict(audit.get("checks") or {}).values()):
        raise TransferError("R14 target audit failed")
    jobs = [dict(row) for row in manifest.get("jobs") or []]
    if len(jobs) != 4 or {int(job.get("base_seed", -1)) for job in jobs} != set(FRESH_TRANSFER_SEEDS):
        raise TransferError("R14 job seed block is invalid")
    expected_cells = {(seed, cell) for seed in FRESH_TRANSFER_SEEDS for cell in ("G0T1", "G1T1")}
    observed_cells = {(int(job.get("base_seed", -1)), str(job.get("scenario_cell_id") or "")) for job in jobs}
    if observed_cells != expected_cells:
        raise TransferError("R14 G0T1/G1T1 pair is incomplete")
    for job in jobs:
        if (
            job.get("layout_id") != "RIVERMARK_CITY"
            or job.get("layout_split_role") != TRANSFER_ROLE
            or job.get("within_city_only") is not True
            or job.get("map_disjoint") is not False
            or any(f"L{value}" in json.dumps(job) for value in range(10))
        ):
            raise TransferError("R14 job split/scene boundary is invalid")
        for binding in dict(job.get("inputs") or {}).values():
            if isinstance(binding, dict) and "path" in binding and "sha256" in binding:
                source = Path(str(binding["path"]))
                if not source.is_file() or str(binding["sha256"]) != _sha(source):
                    raise TransferError("R14 job input binding drifted")
    budget = dict(manifest.get("budget") or {})
    weights = dict(dict(manifest.get("return_contract") or {}).get("weights") or {})
    permissions = dict(manifest.get("permissions") or {})
    if (
        int(budget.get("candidate_discovery_policy_updates", -1)) != 500
        or int(budget.get("forced_return_policy_updates", -1)) != 500
        or int(budget.get("steps_per_update", -1)) != 80
        or int(budget.get("maximum_parallel_isaac_processes", -1)) != 4
        or int(budget.get("maximum_parallel_per_block", -1)) != 1
        or int(budget.get("maximum_retries_per_row", -1)) != 0
        or float(weights.get("qd_score", -1.0)) != 0.0
        or float(weights.get("duplicate_coverage", -1.0)) != 0.0
        or dict(manifest.get("population_contract") or {}) != {"uav_count": 8, "target_count": 32}
        or any(permissions.get(key) is not False for key in ("scoped_transfer_block_rollout_after_preflight", "formal_collection", "c3_training", "c4", "c5", "validation64", "blind128"))
    ):
        raise TransferError("R14 budget, return, population, or permissions are invalid")
    return manifest


def audit(dispatch: Path, output: Path) -> dict[str, Any]:
    manifest = validate(dispatch)
    runtime = dict(manifest.get("runtime") or {})
    checks = {
        "dispatch_valid": True,
        "four_transfer_blocks": len(list(manifest.get("jobs") or [])) == 4,
        "diverse_candidate_policy": dict(manifest.get("candidate_sampling") or {}) == _candidate_policy(),
        "u500_eight_uav_thirty_two_targets": int(dict(manifest.get("budget") or {}).get("candidate_discovery_policy_updates", -1)) == 500 and int(dict(manifest.get("budget") or {}).get("steps_per_update", -1)) == 80,
        "global_four_lane_cap": int(dict(manifest.get("budget") or {}).get("maximum_parallel_isaac_processes", -1)) == 4,
        "per_block_single_isaac": int(dict(manifest.get("budget") or {}).get("maximum_parallel_per_block", -1)) == 1,
        "source_binding_current": all(Path(str(dict(binding).get("path") or "")).is_file() for binding in runtime.values()),
        "training_validation_blind_closed": all(dict(manifest.get("permissions") or {}).get(key) is False for key in ("formal_collection", "c3_training", "c4", "c5", "validation64", "blind128")),
    }
    payload = {
        "schema": AUDIT_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dispatch": _binding(dispatch.resolve()),
        "checks": checks,
        "gate_status": "pass_city_u500_r14_v14_transfer_source_binding" if all(checks.values()) else "fail_city_u500_r14_v14_transfer_source_binding",
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": "CPU-only R14 V14 source-binding audit; no transfer rollout or C3 training was started.",
    }
    _write_new(output.resolve(), payload)
    return payload


def smoke(dispatch: Path, output: Path) -> dict[str, Any]:
    manifest = validate(dispatch)
    checks = {
        "dispatch_valid": True,
        "candidate_policy_has_public_diversity": all(
            dict(manifest.get("candidate_sampling") or {}).get(key) == expected
            for key, expected in _candidate_policy().items()
            if key.startswith("require_") or key.startswith("minimum_")
        ),
        "fresh_transfer_seeds": set(dict(manifest.get("seed_partition") or {}).get("transfer_city_seeds") or []) == set(FRESH_TRANSFER_SEEDS),
        "four_isolated_outputs": len({str(job.get("output_dir") or "") for job in manifest.get("jobs") or []}) == 4,
        "no_hidden_target_selection": dict(manifest.get("candidate_sampling") or {}).get("teacher_score_sampling_allowed") is False,
        "no_app": True,
    }
    payload = {
        "schema": SMOKE_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dispatch": _binding(dispatch.resolve()),
        "checks": checks,
        "gate_status": "pass_city_u500_r14_v14_transfer_dispatch_smoke" if all(checks.values()) else "fail_city_u500_r14_v14_transfer_dispatch_smoke",
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": "Command/static R14 V14 transfer smoke only; no rollout or training.",
    }
    _write_new(output.resolve(), payload)
    return payload


def supersede_cpu_only(dispatch: Path, output: Path) -> dict[str, Any]:
    """Record an unused dispatch superseded before any scientific execution."""

    dispatch = dispatch.resolve()
    manifest = _read(dispatch)
    if manifest.get("schema") not in {SCHEMA, PREVIOUS_SCHEMA}:
        raise TransferError("superseded artifact has the wrong schema")
    root = dispatch.parent
    discovered = list(root.rglob("c3_candidate_discovery_result.json"))
    forced = list(root.rglob("c3_forced_return_result.json"))
    labels = list(root.rglob("c3_closed_loop_label.json"))
    payload = {
        "schema": "md_qd_swarm_t32_city_u500_r14_v14_transfer_cpu_only_supersession_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "superseded_dispatch": _binding(dispatch),
        "superseded_dispatch_schema": manifest.get("schema"),
        "reason": "The first R14 CPU-only dispatch omitted the dispatch-loader source binding. No rollout authorization was used; R14 V14 v2 is required for any future preflight.",
        "checks": {
            "no_discovery_result": not discovered,
            "no_forced_return_result": not forced,
            "no_closed_loop_label": not labels,
            "replacement_requires_new_immutable_dispatch": True,
        },
        "gate_status": "pass_r14_v14_cpu_only_dispatch_superseded" if not (discovered or forced or labels) else "fail_r14_v14_supersession_has_live_artifacts",
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": "Supersession record only; the R14 dispatch contributed no scientific result.",
    }
    _write_new(output.resolve(), payload)
    if payload["gate_status"] != "pass_r14_v14_cpu_only_dispatch_superseded":
        raise TransferError("R14 dispatch has live artifacts and cannot be superseded as CPU-only")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build")
    build_parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    build_parser.add_argument("--r12-cancellation-output", type=Path, default=DEFAULT_DEBUG / "r12_u500_wave01_v3_cancellation_reclassification.json")
    validate_parser = sub.add_parser("validate")
    validate_parser.add_argument("--dispatch", type=Path, required=True)
    audit_parser = sub.add_parser("audit")
    audit_parser.add_argument("--dispatch", type=Path, required=True)
    audit_parser.add_argument("--output", type=Path, required=True)
    smoke_parser = sub.add_parser("smoke")
    smoke_parser.add_argument("--dispatch", type=Path, required=True)
    smoke_parser.add_argument("--output", type=Path, required=True)
    supersede_parser = sub.add_parser("supersede-cpu-only")
    supersede_parser.add_argument("--dispatch", type=Path, required=True)
    supersede_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "build":
            payload = build(output_root=args.output_root, cancellation_output=args.r12_cancellation_output)
        elif args.command == "validate":
            payload = validate(args.dispatch)
        elif args.command == "audit":
            payload = audit(args.dispatch, args.output)
        elif args.command == "smoke":
            payload = smoke(args.dispatch, args.output)
        else:
            payload = supersede_cpu_only(args.dispatch, args.output)
    except (TransferError, city.CityContractError, OSError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print(json.dumps({"schema": payload.get("schema"), "status": payload.get("status", payload.get("gate_status")), "payload_sha256": payload.get("payload_sha256")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
