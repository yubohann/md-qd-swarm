#!/usr/bin/env python3
"""Build and validate the City-only C3 collection-scale contract without Isaac."""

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
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
MACHINE = PLAN / "T32_MACHINE_CONTRACT_2026-07-11.json"
AUTHORITY = PLAN / "T32_ACTIVE_DOCUMENT_AUTHORITY_2026-07-12.json"
RECOVERY_AUTHORIZATION = PLAN / "T32_RIVERMARK_CITY_RECOVERY_AUTHORIZATION_V4_2026-07-13.json"
RECOVERY_ROOT = (
    ROOT
    / "paper_notes"
    / "t32_rivermark_city_recovery_v10_20260713"
    / "execution_bundle_r4"
)
HISTORICAL_LOCAL_GROUND_CACHE = (
    ROOT
    / "paper_notes"
    / "t32_city_historical_ground_support_cache_20260713_r1"
    / "city_historical_ground_support_cache.json"
)
DEFAULT_OUTPUT_ROOT = ROOT / "paper_notes" / "t32_city_only_c3_collection_contract_cityslate_20260714_r11_u500"
REVIEW_SCHEMA = "md_qd_swarm_t32_city_only_c3_collection_scale_review_v1"
CONTRACT_SCHEMA = "md_qd_swarm_t32_city_only_c3_collection_contract_v1"
# r8 consumed 9702 as a live four-action pilot. Preserve it as evidence, but
# never feed an executed pilot seed into formal collection or gradients.
TRAIN_SEEDS = tuple(range(2026079703, 2026079719))
DEVELOPMENT_SEEDS = tuple(range(2026079719, 2026079723))
PILOT_SEEDS = (2026079601, 2026079700, 2026079701, 2026079702)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _relative(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")


def _binding(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"required file missing: {path}")
    return {
        "path": _relative(path),
        "sha256": _sha(path),
        "size_bytes": path.stat().st_size,
    }


def _bound_path(row: dict[str, Any]) -> Path:
    raw = Path(str(row.get("path") or ""))
    path = raw if raw.is_absolute() else ROOT / raw
    if not path.is_file() or str(row.get("sha256") or "") != _sha(path):
        raise ValueError(f"stale or missing binding: {raw}")
    return path.resolve()


def _evidence_path(path: Path) -> Path:
    path = path.resolve()
    if (
        not path.is_file()
        or not path.is_relative_to(ROOT.resolve())
        or path.drive.lower() == "f:"
    ):
        raise ValueError(f"evidence path must be project-local and readable: {path}")
    return path


def _historical_local_ground_cache_binding() -> dict[str, Any]:
    path = HISTORICAL_LOCAL_GROUND_CACHE.resolve()
    if not path.is_file() or not path.is_relative_to(ROOT.resolve()) or path.drive.lower() == "f:":
        raise ValueError("historical local-ground cache must be a project-local non-F file")
    payload = _read(path)
    checks = dict(payload.get("checks") or {})
    canonical_payload = {key: value for key, value in payload.items() if key != "payload_sha256"}
    if (
        payload.get("schema") != "md_qd_swarm_t32_city_historical_ground_support_cache_v1"
        or payload.get("gate_status") != "pass_city_historical_local_ground_support_cache"
        or str(payload.get("payload_sha256") or "") != _canonical(canonical_payload)
        or int(payload.get("candidate_count", -1)) != 129
        or int(payload.get("sample_count", -1)) != 8192
        or not all(
            checks.get(key) is True
            for key in (
                "exact_fixed_source_manifest_count",
                "exact_expected_sample_count",
                "exact_expected_unique_xy_count",
                "xy_ground_height_consistent",
                "no_current_city_collection_seed_present",
                "contains_no_return_action_policy_or_current_target_fields",
            )
        )
    ):
        raise ValueError("historical local-ground cache provenance is not valid")
    return {
        **_binding(path),
        "payload_sha256": str(payload["payload_sha256"]),
        "candidate_count": int(payload["candidate_count"]),
        "sample_count": int(payload["sample_count"]),
    }


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _recovery_paths(root: Path) -> dict[str, Path]:
    return {
        "dispatch": root / "c3_rivermark_city_recovery_dispatch_manifest.json",
        "dispatch_time_registry_snapshot": root / "experiment_registry_at_recovery_dispatch_snapshot.json",
        "paired_pilot_audit": root / "c3_bounded_paired_pilot_audit.json",
        "source_binding": root / "rivermark_city_recovery_source_binding_reconciliation_audit.json",
        "post_pilot_executor_smoke": root / "c3_recovery_post_pilot_executor_contract_smoke.json",
    }


def _seed_partition() -> dict[str, Any]:
    train = list(TRAIN_SEEDS)
    development = list(DEVELOPMENT_SEEDS)
    return {
        "train_city_seeds": train,
        "development_city_seeds": development,
        "all_city_seeds": train + development,
        "pilot_seeds_excluded": list(PILOT_SEEDS),
        "train_group_count": len(train),
        "development_group_count": len(development),
        "paired_target_group_count": len(train) + len(development),
        "collection_block_count": 2 * (len(train) + len(development)),
        "expected_forced_return_label_count": 4 * 2 * (len(train) + len(development)),
        "split_boundary": (
            "City development seeds are disjoint fresh seeds used only for within-city checkpoint "
            "selection and evaluation; they never enter gradient updates and are not map-disjoint."
        ),
    }


def _strict_rollout_evidence(seed: int) -> list[str]:
    """Return immutable strict labels that prove a seed was already executed."""

    marker = f"seed{seed}"
    return sorted(
        _relative(path)
        for path in (ROOT / "paper_notes").rglob("c3_closed_loop_label.json")
        if marker in str(path)
    )


def _checks(
    recovery_root: Path,
    *,
    r7_g0_slate_path: Path,
    r7_g1_slate_path: Path,
    r8_pilot_path: Path,
) -> tuple[dict[str, bool], dict[str, Any]]:
    paths = _recovery_paths(recovery_root)
    machine = _read(MACHINE)
    historical_dispatch = _read(paths["dispatch"])
    snapshot = _read(paths["dispatch_time_registry_snapshot"])
    pilot = _read(paths["paired_pilot_audit"])
    source_binding = _read(paths["source_binding"])
    post_smoke = _read(paths["post_pilot_executor_smoke"])
    recovery_authorization = _read(RECOVERY_AUTHORIZATION)
    r7_g0_slate_path = _evidence_path(r7_g0_slate_path)
    r7_g1_slate_path = _evidence_path(r7_g1_slate_path)
    r8_pilot_path = _evidence_path(r8_pilot_path)
    r7_g0_slate_payload = _read(r7_g0_slate_path)
    r7_g1_slate_payload = _read(r7_g1_slate_path)
    r8_pilot_payload = _read(r8_pilot_path)
    dispatch_path = _bound_path(dict(r7_g0_slate_payload.get("dispatch") or {}))
    dispatch = _read(dispatch_path)
    sampling = dict(dispatch.get("candidate_sampling") or {})
    budget = dict(dispatch.get("budget") or {})
    weights = dict(dict(dispatch.get("return_contract") or {}).get("weights") or {})
    factor = dict(dispatch.get("factor_contract") or {})
    runtime_control = dict(dispatch.get("runtime_control_contract") or {})
    execution_boundary = dict(dispatch.get("execution_boundary") or {})
    protected = dict(dispatch.get("permissions") or {})
    jobs = [dict(row) for row in list(dispatch.get("jobs") or [])]
    partition = _seed_partition()
    ground_cache = _historical_local_ground_cache_binding()
    all_seeds = list(partition["all_city_seeds"])
    prior_strict_rollout_evidence = {
        str(seed): _strict_rollout_evidence(seed) for seed in all_seeds
    }
    checks = {
        "r7_paired_city_four_action_slates": r7_g0_slate_payload.get("schema")
        == "md_qd_swarm_t32_city_only_c3_r7_g0t1_four_action_slate_audit_v1"
        and r7_g0_slate_payload.get("gate_status")
        == "pass_city_only_c3_r7_g0t1_four_action_forced_slate"
        and r7_g0_slate_payload.get("strict_execution_and_label_chain_pass") is True
        and r7_g0_slate_payload.get("nondefault_return_difference_observed") is True
        and r7_g1_slate_payload.get("schema")
        == "md_qd_swarm_t32_city_only_c3_r7_g1t1_four_action_slate_audit_v1"
        and r7_g1_slate_payload.get("gate_status")
        == "pass_city_only_c3_r7_g1t1_four_action_forced_slate"
        and r7_g1_slate_payload.get("strict_execution_and_label_chain_pass") is True
        and r7_g1_slate_payload.get("nondefault_return_difference_observed") is True,
        "r8_current_paired_city_four_action_slate": r8_pilot_payload.get("schema") == "md_qd_swarm_t32_city_only_c3_r8_paired_pilot_audit_v1"
        and r8_pilot_payload.get("gate_status")
        == "pass_city_only_c3_r8_paired_pilot_collection_block_preflight_only"
        and r8_pilot_payload.get("strict_execution_and_label_chain_pass") is True
        and r8_pilot_payload.get("nondefault_return_difference_observed") is True
        and r8_pilot_payload.get("within_city_only") is True
        and r8_pilot_payload.get("map_disjoint") is False,
        "historical_v10_recovery_gate": pilot.get("gate_status") == "pass_bounded_c3_paired_pilot"
        and pilot.get("strict_execution_and_label_chain_pass") is True
        and pilot.get("nondefault_return_difference_observed") is True,
        "r7_g0t1_pilot_dispatch_bound": _sha(dispatch_path)
        == str(dict(r7_g0_slate_payload.get("dispatch") or {}).get("sha256") or ""),
        "historical_v10_strict_nondefault_variation": pilot.get("gate_status")
        == "pass_bounded_c3_paired_pilot"
        and pilot.get("strict_execution_and_label_chain_pass") is True
        and pilot.get("nondefault_return_difference_observed") is True,
        "current_runtime_sources_present": all(
            path.is_file()
            for path in (
                ROOT / "scripts" / "run_t32_c3_candidate_discovery.py",
                ROOT / "scripts" / "run_t32_c3_forced_return_label.py",
                ROOT / "scripts" / "build_t32_city_only_c3_collection_dispatch.py",
            )
        ),
        "historical_v10_source_binding": source_binding.get("gate_status")
        == "pass_rivermark_city_recovery_current_executor_source_binding"
        and source_binding.get("isaac_started") is False and source_binding.get("long_rollout_started") is False,
        "historical_v10_post_pilot_smoke": post_smoke.get("gate_status")
        == "pass_c3_recovery_post_pilot_executor_contract_smoke"
        and post_smoke.get("isaac_started") is False
        and post_smoke.get("long_rollout_started") is False,
        "c1b_warm_start_bound": bool(dict(dispatch.get("checkpoints") or {}).get("c1b_warm_start")),
        "legacy_hover_pd_bound": runtime_control.get("low_level_controller") == "legacy_hover_pd",
        "opening_aware_local_surface_bound": dict(
            recovery_authorization.get("target_generation") or {}
        ).get("geometry_source") == "opening_aware"
        and dict(recovery_authorization.get("target_generation") or {}).get("target_ground_mode")
        == "local_drivable_surface"
        and dict(recovery_authorization.get("runtime_control") or {}).get("low_level_controller")
        == "legacy_hover_pd",
        "historical_local_ground_cache_bound": bool(ground_cache)
        and int(ground_cache["candidate_count"]) == 129
        and int(ground_cache["sample_count"]) == 8192,
        "r7_pilot_slates_city_g0t1_and_g1t1": r7_g0_slate_payload.get("bounded_scope")
        == "RIVERMARK_CITY / G0T1 / seed2026079701 / one fixed four-action forced slate"
        and "G1T1" in str(r7_g1_slate_payload.get("claim_boundary") or ""),
        "strict_four_action_slate": int(sampling.get("k", -1)) == 4
        and sampling.get("include_heuristic_default") is True
        and int(sampling.get("minimum_runtime_opportunity_candidates", -1)) == 2
        and int(sampling.get("minimum_hard_negative_candidates", -1)) == 1
        and sampling.get("teacher_score_sampling_allowed") is False,
        "u120_strict_forced_label_chain_bound": all(
            dict(action.get("checks") or {}).get("u120_completion") is True
            for action in list(r7_g0_slate_payload.get("actions") or [])
        ) and len(list(r7_g0_slate_payload.get("actions") or [])) == 4
        and all(
            action.get("confirmed_u120") is not None
            for action in list(r7_g1_slate_payload.get("actions") or [])
        ) and len(list(r7_g1_slate_payload.get("actions") or [])) == 4
        and all(
            dict(r7_g1_slate_payload.get("checks") or {}).get(name) is True
            for name in ("action00_strict", "action01_strict", "action02_strict", "action03_strict")
        ),
        "qd_f6_zero_weight": float(weights.get("qd_score", -1.0)) == 0.0
        and float(weights.get("duplicate_coverage", -1.0)) == 0.0,
        "f9_excluded_from_actor_ranker": len(list(r7_g0_slate_payload.get("actions") or [])) == 4
        and list(r7_g0_slate_payload.get("actions") or [])[3].get("role") == "f9_hard_negative"
        and dict(list(r7_g0_slate_payload.get("actions") or [])[3].get("checks") or {}).get("f9_actor_exclusion") is True
        and len(list(r7_g1_slate_payload.get("actions") or [])) == 4
        and list(r7_g1_slate_payload.get("actions") or [])[3].get("role") == "f9_hard_negative"
        and dict(r7_g1_slate_payload.get("checks") or {}).get("f9_excluded_from_actor_and_return") is True,
        "validation_blind_closed": execution_boundary.get("validation64_allowed") is False
        and execution_boundary.get("blind128_allowed") is False
        and protected.get("validation64") is False
        and protected.get("blind128") is False,
        "fresh_seed_partition_disjoint": not (set(TRAIN_SEEDS) & set(DEVELOPMENT_SEEDS))
        and not (set(PILOT_SEEDS) & set(all_seeds))
        and len(all_seeds) == len(set(all_seeds)),
        # A status may name a planned seed. Only a strict closed-loop label
        # consumes a seed and prevents it from entering this split.
        "fresh_seed_block_has_no_prior_strict_rollout": not any(
            prior_strict_rollout_evidence.values()
        ),
        "city_only_claim_boundary": "map-disjoint" not in str(partition["split_boundary"])
        .replace("not map-disjoint", "")
        and "RIVERMARK_CITY" in str(r7_g0_slate_payload.get("bounded_scope") or "")
        and "Within-city" in str(r7_g0_slate_payload.get("claim_boundary") or "")
        and "map-disjoint" in str(r7_g0_slate_payload.get("claim_boundary") or "")
        and r7_g1_slate_payload.get("within_city_only") is True
        and r7_g1_slate_payload.get("map_disjoint") is False,
        "machine_recovery_authority_intact": dict(machine.get("rivermark_city_recovery_contract") or {}).get("decision")
        == "restore_original_rivermark_city_as_active_c3_recovery_scene",
    }
    return checks, {
        "machine_contract": _binding(MACHINE),
        "active_document_authority": _binding(AUTHORITY),
        "r7_g0t1_four_action_slate_audit": _binding(r7_g0_slate_path),
        "r7_g1t1_four_action_slate_audit": _binding(r7_g1_slate_path),
        "r8_paired_pilot_audit": _binding(r8_pilot_path),
        "r7_g0t1_pilot_dispatch": _binding(dispatch_path),
        "recovery_authorization": _binding(RECOVERY_AUTHORIZATION),
        **{name: _binding(path) for name, path in paths.items()},
        "seed_partition": partition,
        "prior_strict_rollout_evidence": prior_strict_rollout_evidence,
        "generator": _binding(ROOT / "scripts" / "generate_s4_s5_city_target_density_manifolds.py"),
        "adapter_builder": _binding(ROOT / "scripts" / "build_t32_rivermark_city_e8g_target_adapter.py"),
        "candidate_discovery_runner": _binding(ROOT / "scripts" / "run_t32_c3_candidate_discovery.py"),
        "forced_return_runner": _binding(ROOT / "scripts" / "run_t32_c3_forced_return_label.py"),
        "historical_local_ground_cache": ground_cache,
    }


def build_review(
    recovery_root: Path,
    output: Path,
    *,
    policy_updates: int,
    r7_g0_slate_path: Path,
    r7_g1_slate_path: Path,
    r8_pilot_path: Path,
) -> dict[str, Any]:
    if policy_updates not in {120, 500}:
        raise ValueError("City-only collection supports only preregistered U120 or U500 horizons")
    checks, bindings = _checks(
        recovery_root,
        r7_g0_slate_path=r7_g0_slate_path,
        r7_g1_slate_path=r7_g1_slate_path,
        r8_pilot_path=r8_pilot_path,
    )
    failed = sorted(name for name, passed in checks.items() if passed is not True)
    payload = {
        "schema": REVIEW_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "passed": not failed,
        "gate_status": (
            "pass_c3_city_only_collection_scale_review_dispatch_construction_allowed"
            if not failed
            else "fail_c3_city_only_collection_scale_review"
        ),
        "next_gate": (
            "construct_city_only_collection_dispatch_and_preflight_not_rollout"
            if not failed
            else "blocked_city_only_collection_scale_review"
        ),
        "checks": checks,
        "failed_checks": failed,
        "bindings": bindings,
        "collection_design": {
            "scene": "RIVERMARK_CITY",
            "scenario_cells": ["G0T1", "G1T1"],
            "collection_block_count": 40,
            "paired_target_group_count": 20,
            "forced_actions_per_discovery": 4,
            "expected_strict_label_count": 160,
            "horizon_policy_updates": policy_updates,
            "initial_parallel_isaac_processes": 1,
            "maximum_parallel_isaac_processes": 2,
            "retry_policy": "maximum_one_retry_per_row",
            "target_generator": "opening_aware_nearest_challenge_local_drivable_surface_with_historical_city_ground_support",
            "city_development_boundary": "within_city_only_not_map_disjoint_cross_map_or_generalization",
            "pilot_seeds_excluded": list(PILOT_SEEDS),
        },
        "permissions": {
            "dispatch_construction_and_preflight": not failed,
            "collection_rollout": False,
            "c3_training": False,
            "c4": False,
            "c5": False,
            "validation64": False,
            "blind128": False,
        },
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": (
            "CPU-only City-only collection-scale review. It authorizes only construction and audit of a "
            "new dispatch/preflight contract. It is not a rollout, collection, training, RL, QD, "
            "map-disjoint, validation, or blind result."
        ),
    }
    _atomic_json(output, payload)
    return payload


def build_contract(review_path: Path, output: Path, *, policy_updates: int) -> dict[str, Any]:
    if policy_updates not in {120, 500}:
        raise ValueError("City-only collection supports only preregistered U120 or U500 horizons")
    review = _read(review_path)
    if (
        review.get("schema") != REVIEW_SCHEMA
        or review.get("gate_status")
        != "pass_c3_city_only_collection_scale_review_dispatch_construction_allowed"
        or review.get("isaac_started") is not False
        or review.get("long_rollout_started") is not False
    ):
        raise ValueError("City-only collection contract requires a passing CPU-only scale review")
    partition = dict(dict(review.get("bindings") or {}).get("seed_partition") or {})
    if partition != _seed_partition():
        raise ValueError("City-only collection review seed partition is stale or altered")
    if int(dict(review.get("collection_design") or {}).get("horizon_policy_updates", -1)) != policy_updates:
        raise ValueError("City-only collection review horizon is stale or altered")
    payload = {
        "schema": CONTRACT_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "city_only_collection_dispatch_construction_and_preflight_allowed_not_rollout",
        "review": _binding(review_path),
        "bindings": dict(review.get("bindings") or {}),
        "seed_partition": partition,
        "scene": {
            "layout_id": "RIVERMARK_CITY",
            "claim_boundary": "within_city_only_not_map_disjoint_cross_map_or_generalization",
        },
        "scenario_contract": {
            "cells": ["G0T1", "G1T1"],
            "within_g_target_manifest_reuse": "G0T0=G0T1 and G1T0=G1T1",
            "runtime_overlay": "T1_F4_F5_only",
        },
        "collection_contract": {
            "collection_block_count": 40,
            "paired_target_group_count": 20,
            "forced_actions_per_discovery": 4,
            "expected_strict_label_count": 160,
            "candidate_sampling": "default_plus_two_public_runtime_opportunities_plus_one_f9_hard_negative",
            "teacher_score_sampling_allowed": False,
            "horizon_policy_updates": policy_updates,
            "steps_per_update": 80,
            "initial_parallel_isaac_processes": 1,
            "maximum_parallel_isaac_processes": 2,
            "maximum_retries_per_row": 1,
            "runtime_controller": "legacy_hover_pd",
            "target_generation": "opening_aware_nearest_challenge_local_drivable_surface_with_historical_city_ground_support",
            "historical_local_ground_support": "source_bound_static_geometry_only_not_policy_or_target_input",
        },
        "label_contract": {
            "strict_join_required": True,
            "route_executed_required": True,
            "hidden_leakage_required_false": True,
            "qd_score_weight": 0.0,
            "duplicate_coverage_weight": 0.0,
        },
        "permissions": {
            "target_manifest_generation": True,
            "dispatch_construction": True,
            "preflight": True,
            "collection_rollout": False,
            "c3_training": False,
            "c4": False,
            "c5": False,
            "validation64": False,
            "blind128": False,
        },
        "stop_rules": [
            "First fresh G0T1 discovery must pass target opportunity, strict CandidateSet and lineage before forced actions.",
            "First fresh G0T1 complete forced-label chain must pass before paired G1T1.",
            "No seed expansion follows an execution, opportunity, route, label, or safety failure before diagnosis.",
            "City development seeds never enter gradients and cannot support a map-disjoint claim.",
        ],
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": (
            "This is a source-bound City-only collection contract. It does not authorize rollout or training "
            "until a new dispatch, command-only smoke, smoke-field audit, source-binding audit and long-budget "
            "preflight pass."
        ),
    }
    _atomic_json(output, payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("review", "contract", "validate"), required=True)
    parser.add_argument("--policy-updates", type=int, choices=(120, 500), default=120)
    parser.add_argument("--recovery-root", type=Path, default=RECOVERY_ROOT)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--r7-g0-slate-audit", type=Path)
    parser.add_argument("--r7-g1-slate-audit", type=Path)
    parser.add_argument("--r8-paired-pilot-audit", type=Path)
    args = parser.parse_args()
    root = args.recovery_root.resolve()
    if not root.is_relative_to(ROOT.resolve()) or root.drive.lower() == "f:":
        parser.error("--recovery-root must be under the project root and never F drive")
    output_root = DEFAULT_OUTPUT_ROOT.resolve()
    review_path = (args.review or output_root / "c3_city_only_collection_scale_review.json").resolve()
    output = (args.output or (
        review_path if args.phase == "review" else output_root / "c3_city_only_collection_contract.json"
    )).resolve()
    if not output.is_relative_to(ROOT.resolve()) or output.drive.lower() == "f:":
        parser.error("--output must be under the project root and never F drive")
    if args.phase == "review":
        evidence = (args.r7_g0_slate_audit, args.r7_g1_slate_audit, args.r8_paired_pilot_audit)
        if any(path is None for path in evidence):
            parser.error("review requires all three explicit r7/r8 evidence paths")
        payload = build_review(
            root,
            output,
            policy_updates=args.policy_updates,
            r7_g0_slate_path=args.r7_g0_slate_audit,
            r7_g1_slate_path=args.r7_g1_slate_audit,
            r8_pilot_path=args.r8_paired_pilot_audit,
        )
    elif args.phase == "contract":
        payload = build_contract(review_path, output, policy_updates=args.policy_updates)
    else:
        payload = _read(output)
        expected_schema = REVIEW_SCHEMA if output.name.endswith("review.json") else CONTRACT_SCHEMA
        if payload.get("schema") != expected_schema:
            raise ValueError("unexpected City-only collection artifact schema")
        if payload.get("isaac_started") is not False or payload.get("long_rollout_started") is not False:
            raise ValueError("City-only collection artifact is not CPU-only")
    print(json.dumps({
        "output": str(output),
        "schema": payload.get("schema"),
        "gate_status": payload.get("gate_status", payload.get("status")),
        "isaac_started": payload.get("isaac_started"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
