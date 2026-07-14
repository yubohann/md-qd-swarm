"""Build a non-formal, train-side-only C3 development collection contract.

This contract is intentionally separate from the formal C3 evidence manifest.
It consumes the explicit operator authorization for bounded development, fixes
fresh L0-L3 seed blocks and refuses held-out layouts before any rollout is
launched.  It never converts that authorization into a formal C2/C3 claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
AUTHORIZATION = PLAN / "T32_C3_DEVELOPMENT_AUTHORIZATION_2026-07-12.json"
MACHINE_CONTRACT = PLAN / "T32_MACHINE_CONTRACT_2026-07-11.json"
LAYOUT_CONTRACT = PLAN / "T32_LAYOUT_SPLIT_AND_BUDGET_CONTRACT_2026-07-12.json"
LAYOUT_SUMMARY = ROOT / "paper_notes" / "t32_rivermark_layout_family_20260712" / "rivermark_layout_family.json"
TARGET_GENERATOR = ROOT / "scripts" / "build_t32_rivermark_layout_target_pair_smoke.py"
PHASE1_SUMMARY = (
    ROOT
    / "paper_notes"
    / "t32_rivermark_layout_live_target_guard_phase1_20260712"
    / "six_cell_phase1_physical_video_summary_v3.json"
)
PHASE1_EXTENSION_SUMMARY = (
    ROOT
    / "paper_notes"
    / "t32_rivermark_layout_live_target_guard_required_l1_l2_l5_v3_20260712"
    / "phase0_l1_l2_l5_physical_video_summary_v1.json"
)
DEFAULT_OUTPUT = (
    ROOT / "paper_notes" / "t32_plan19_c3_development_collection_20260712" / "c3_development_job_manifest_v5.json"
)
WARM_START_CHECKPOINT = (
    ROOT
    / "paper_notes"
    / "t32_descriptor_candidate_actor_c1b_actoroff_fixedslate_balanced_g1t1_h384_e60_b16_20260711"
    / "t32_descriptor_candidate_actor.pt"
)
WARM_START_COMPAT = (
    ROOT / "paper_notes" / "t32_c3_warmstart_compat_audit_20260712" / "gate_decision.json"
)
SCHEMA = "md_qd_swarm_t32_c3_development_job_manifest_v2"
PHASE1_CERTIFIED_CELLS = {
    ("L0", "G0"),
    ("L0", "G1"),
    ("L3", "G0"),
    ("L3", "G1"),
    ("L4", "G0"),
    ("L4", "G1"),
}
PHASE1_EXTENSION_CERTIFIED_CELLS = {
    ("L1", "G0"),
    ("L1", "G1"),
    ("L2", "G0"),
    ("L2", "G1"),
    ("L5", "G0"),
    ("L5", "G1"),
}
ALL_DEVELOPMENT_CERTIFIED_CELLS = PHASE1_CERTIFIED_CELLS | PHASE1_EXTENSION_CERTIFIED_CELLS
TRAIN_LAYOUTS = ("L0", "L1", "L2", "L3")
INNER_DEV_LAYOUTS = ("L4", "L5")
HELDOUT_LAYOUTS = ("L6", "L7", "L8", "L9")


class ContractError(ValueError):
    """Raised when a C3 development collection contract is unsafe."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ContractError(f"expected JSON object: {path}")
    return value


def _write(path: Path, value: dict[str, Any]) -> None:
    if path.exists():
        raise ContractError(
            f"refusing to overwrite existing C3 JobManifest: {path}; choose a new explicit output path"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as handle:
        handle.write(json.dumps(value, indent=2, sort_keys=True) + "\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def _binding(path: Path, *, optional_pending: bool = False) -> dict[str, Any]:
    if path.is_file():
        return {"path": str(path), "exists": True, "sha256": _sha256(path)}
    if optional_pending:
        return {"path": str(path), "exists": False, "optional_pending": True}
    raise ContractError(f"missing bound file: {path}")


def _validate_bound_source(manifest: dict[str, Any], key: str, expected_path: Path) -> None:
    binding = dict(manifest.get(key) or {})
    bound_path = Path(str(binding.get("path") or ""))
    if bound_path.resolve() != expected_path.resolve():
        raise ContractError(f"C3 JobManifest {key} points to an unexpected source")
    if not bound_path.is_file() or str(binding.get("sha256") or "") != _sha256(bound_path):
        raise ContractError(f"C3 JobManifest {key} binding is missing or stale")


def _validate_authorization(payload: dict[str, Any]) -> None:
    if str(payload.get("schema")) != "md_qd_swarm_t32_c3_development_authorization_v1":
        raise ContractError("C3 development authorization has wrong schema")
    if str(payload.get("status")) != "pass_operator_authorized_c3_development":
        raise ContractError("C3 development authorization is not active")
    if str(payload.get("authorization_scope")) != "train256_innerdev_only":
        raise ContractError("C3 development authorization scope is not train/inner-dev only")
    allows = set(str(value) for value in list(payload.get("allows") or []))
    forbids = set(str(value) for value in list(payload.get("forbids") or []))
    required_allows = {"C3_development_data_collection", "C3_development_return_supervised_training"}
    required_forbids = {"validation64_access", "blind128_access", "formal_C3_or_C4_main_table_promotion"}
    if not required_allows.issubset(allows) or not required_forbids.issubset(forbids):
        raise ContractError("C3 development authorization permissions are incomplete")
    if payload.get("historical_runtime_headroom_evidence_accepted_for_development") is not True:
        raise ContractError("development authorization does not accept the bounded headroom evidence")


def _validate_phase1_summary(
    path: Path,
    expected_cells: set[tuple[str, str]] = PHASE1_CERTIFIED_CELLS,
    *,
    label: str = "Phase-1",
) -> dict[str, Any]:
    """Read the immutable Phase-1 result and verify its physical replay facts.

    The summary intentionally has separate ``jobs`` (static guard records) and
    ``physical_jobs`` (durably finalized live executions).  C3 must inspect
    the latter; treating the static records as a physical pass was the source
    of an earlier false-ready risk.
    """

    summary = _read(path)
    if str(summary.get("schema")) != "md_qd_swarm_t32_rivermark_layout_live_target_guard_summary_v1":
        raise ContractError(f"{label} summary has the wrong schema")
    if str(summary.get("gate_status")) != "pass_phase1_layout_target_live_guard":
        raise ContractError(f"{label} layout target live guard has not passed")
    expected_count = len(expected_cells)
    if (
        int(summary.get("completed_job_count", -1)) != expected_count
        or int(summary.get("expected_job_count", -1)) != expected_count
    ):
        raise ContractError(f"{label} summary does not contain exactly {expected_count} completed jobs")
    if summary.get("physical_contact_trajectory_video_guard_passed") is not True:
        raise ContractError(f"{label} summary does not declare its physical/video aggregate pass")

    static_jobs = {
        (str(row.get("layout_id")), str(row.get("geometry_owner"))): row
        for row in list(summary.get("jobs") or [])
        if isinstance(row, dict)
    }
    physical_jobs = {
        (str(row.get("layout_id")), str(row.get("geometry_owner"))): row
        for row in list(summary.get("physical_jobs") or [])
        if isinstance(row, dict)
    }
    if set(static_jobs) != expected_cells or set(physical_jobs) != expected_cells:
        raise ContractError(f"{label} summary does not contain its exact certified cells")

    for cell, row in physical_jobs.items():
        static_row = static_jobs[cell]
        if row.get("physical_execution_guard_passed") is not True:
            raise ContractError(f"{label} physical execution did not pass for {cell}")
        if row.get("physical_contact_trajectory_video_guard_passed") is not True:
            raise ContractError(f"{label} replay/video did not pass for {cell}")
        checks = dict(row.get("checks") or {})
        required_checks = {
            "aggregate_contact_never_exceeds_0_20_n",
            "all_positions_finite",
            "all_segments_reached",
            "frozen_static_guard_bound",
            "no_live_safety_termination",
            "per_step_trace_complete",
            "physical_proxy_clearance_at_least_0_75_m",
            "physical_trace_video_nonblank",
            "physical_video_has_three_keyframes",
            "static_contract_bound",
        }
        if not all(checks.get(name) is True for name in required_checks):
            raise ContractError(f"{label} physical checks are incomplete for {cell}")
        observed = dict(row.get("observed") or {})
        if int(observed.get("physics_steps", 0)) <= 0:
            raise ContractError(f"{label} trace has no physics steps for {cell}")
        if float(observed.get("max_aggregate_contact_force_n", float("inf"))) > 0.2:
            raise ContractError(f"{label} contact threshold exceeded for {cell}")
        if float(observed.get("min_proxy_clearance_m", -1.0)) < 0.75:
            raise ContractError(f"{label} clearance threshold failed for {cell}")
        video = dict(row.get("video") or {})
        if int(video.get("nonblank_frame_count", 0)) != 16 or len(list(video.get("keyframes") or [])) != 3:
            raise ContractError(f"{label} replay frames/keyframes are incomplete for {cell}")
        segments = list(row.get("segments") or [])
        if len(segments) != 3 or any(
            not isinstance(segment, dict)
            or segment.get("reached") is not True
            or int(segment.get("physics_steps", 0)) <= 0
            for segment in segments
        ):
            raise ContractError(f"{label} segment reports are incomplete for {cell}")
        if str(row.get("static_contract_sha256") or "") != str(static_row.get("static_contract_sha256") or ""):
            raise ContractError(f"{label} static-contract binding differs for {cell}")
        for name in ("physical_execution_result", "trace"):
            binding = dict(row.get(name) or {})
            bound = Path(str(binding.get("path") or ""))
            if not bound.is_file() or str(binding.get("sha256") or "") != _sha256(bound):
                raise ContractError(f"{label} {name} binding is stale for {cell}")
    return summary


def _fresh_seed_blocks(start_seed: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for layout_offset, layout_id in enumerate(TRAIN_LAYOUTS + INNER_DEV_LAYOUTS):
        split_role = "train" if layout_id in TRAIN_LAYOUTS else "inner_dev"
        seed_count = 4 if split_role == "train" else 2
        for seed_offset in range(seed_count):
            base_seed = int(start_seed) + layout_offset * 10 + seed_offset
            for geometry_owner in ("G0", "G1"):
                rows.append({
                    "collection_id": f"c3dev_{layout_id.lower()}_{geometry_owner.lower()}_seed{base_seed}",
                    "layout_id": layout_id,
                    "layout_split_role": split_role,
                    "base_seed": base_seed,
                    "geometry_owner": geometry_owner,
                    "scenario_cell_id": f"{geometry_owner}T1",
                    "runtime_overlay": "T1_f4_f5_only_target_manifest_reused_from_same_G",
                    "target_generation_group_id": f"c3dev_{layout_id.lower()}_seed{base_seed}_target_pair",
                    "required_target_pairing": f"{geometry_owner}T0={geometry_owner}T1",
                    "required_decision_lineage": [
                        "layout_id",
                        "base_seed",
                        "candidate_set_hash",
                        "selected_action_id",
                        "route_hash",
                        "executed_route_hash",
                        "event_context",
                        "realized_return",
                        "safety_result",
                    ],
                })
    return rows


def _target_generation_groups(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Create exactly one G0/G1 target-manifest job per layout/seed pair.

    The target builder emits both geometry arms in one invocation.  Launching
    it once for each C3 block would make G0 and G1 concurrently overwrite the
    same target files, so collection rows can only reference these grouped,
    isolated generator jobs.
    """

    groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((str(row["layout_id"]), int(row["base_seed"])), []).append(row)
    payload: list[dict[str, Any]] = []
    for (layout_id, base_seed), group_rows in sorted(groups.items()):
        owners = {str(row["geometry_owner"]) for row in group_rows}
        if owners != {"G0", "G1"} or len(group_rows) != 2:
            raise ContractError(f"C3 target group is not a paired G0/G1 block: {layout_id} seed {base_seed}")
        group_id = f"c3dev_{layout_id.lower()}_seed{base_seed}_target_pair"
        if {str(row["target_generation_group_id"]) for row in group_rows} != {group_id}:
            raise ContractError(f"C3 target group id mismatch: {layout_id} seed {base_seed}")
        output_dir = f"paper_notes/t32_plan19_c3_development_collection_20260712/targets/{layout_id}/seed{base_seed}"
        payload.append({
            "target_generation_group_id": group_id,
            "layout_id": layout_id,
            "base_seed": base_seed,
            "output_dir": output_dir,
            "generator_cli": [
                "python",
                "scripts/build_t32_rivermark_layout_target_pair_smoke.py",
                "--layout-ids",
                layout_id,
                "--base-seed",
                str(base_seed),
                "--output-dir",
                output_dir,
            ],
            "emitted_geometry_owners": ["G0", "G1"],
            "public_hidden_audit_triplet_required": True,
            "required_pairings": ["G0T0=G0T1", "G1T0=G1T1"],
        })
    return payload


def build(output_path: Path, start_seed: int) -> dict[str, Any]:
    authorization = _read(AUTHORIZATION)
    _validate_authorization(authorization)
    layout_contract = _read(LAYOUT_CONTRACT)
    if str(layout_contract.get("gate_status")) != "pass_layout_split_budget_contract":
        raise ContractError("layout split/budget contract is not valid")
    if str(layout_contract.get("layout_version")) != "t32_rivermark_layout_family_v3_20260712":
        raise ContractError("unexpected layout family version")
    summary = _read(LAYOUT_SUMMARY)
    layouts = {str(row.get("layout_id")): dict(row) for row in list(summary.get("layouts") or [])}
    train_layouts = {layout_id for layout_id, row in layouts.items() if str(row.get("split_role")) == "train"}
    if train_layouts != set(TRAIN_LAYOUTS):
        raise ContractError("layout family no longer exposes exactly L0-L3 as train")
    rows = _fresh_seed_blocks(start_seed)
    expected_collection_layouts = train_layouts | set(INNER_DEV_LAYOUTS)
    if len(rows) != 40 or {str(row["layout_id"]) for row in rows} != expected_collection_layouts:
        raise ContractError("C3 development collection must contain 32 train and 8 map-disjoint inner-dev T1 blocks")
    target_generation_groups = _target_generation_groups(rows)
    if len(target_generation_groups) != 20:
        raise ContractError("C3 development collection must contain exactly 20 isolated target-generation groups")
    _validate_phase1_summary(PHASE1_SUMMARY)
    _validate_phase1_summary(
        PHASE1_EXTENSION_SUMMARY,
        PHASE1_EXTENSION_CERTIFIED_CELLS,
        label="Phase-1 extension",
    )
    phase1_certified_layout_ids = sorted(
        {layout_id for layout_id, _ in ALL_DEVELOPMENT_CERTIFIED_CELLS}
    )
    unguarded_required_layout_ids = sorted(
        set(TRAIN_LAYOUTS + INNER_DEV_LAYOUTS) - set(phase1_certified_layout_ids)
    )
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "study_id": "t32_plan19_c3_return_supervised_development_collection_20260712",
        "status": "ready_for_bounded_c3_development_collection",
        "authorization": _binding(AUTHORIZATION),
        "machine_contract": _binding(MACHINE_CONTRACT),
        "layout_split_contract": _binding(LAYOUT_CONTRACT),
        "layout_summary": _binding(LAYOUT_SUMMARY),
        "target_generator": _binding(TARGET_GENERATOR),
        "warm_start_checkpoint": _binding(WARM_START_CHECKPOINT),
        "warm_start_feature_compat": _binding(WARM_START_COMPAT),
        "phase1_live_guard": _binding(PHASE1_SUMMARY),
        "phase1_extension_live_guard": _binding(PHASE1_EXTENSION_SUMMARY),
        "phase1_certified_layout_cells": [
            {"layout_id": layout_id, "geometry_owner": geometry_owner}
            for layout_id, geometry_owner in sorted(ALL_DEVELOPMENT_CERTIFIED_CELLS)
        ],
        "phase1_certified_layout_ids": phase1_certified_layout_ids,
        "unguarded_required_layout_ids": unguarded_required_layout_ids,
        "train_layout_ids": list(TRAIN_LAYOUTS),
        "inner_dev_layout_ids": list(INNER_DEV_LAYOUTS),
        "heldout_layout_ids": list(HELDOUT_LAYOUTS),
        "fresh_seed_start": int(start_seed),
        "target_generation_groups": target_generation_groups,
        "collection_blocks": rows,
        "scenario_factor_contract": {
            "allowed_cells": ["G0T1", "G1T1"],
            "G0T1": "F4+F5 runtime opportunity with G0 geometry control",
            "G1T1": "F1+F3 geometry pressure plus F4+F5 runtime opportunity",
            "F6": "outcome_telemetry_only_zero_label_and_ranking_weight",
            "F9": "post_candidate_set_detector_and_evaluation_stratum_only",
            "F2_F7_F8": "diagnostic_only_not_target_sorting_or_return_label",
        },
        "selector_initialization_contract": {
            "mode": "mandatory_c1b_warm_start_then_staged_finetune",
            "checkpoint_sha256": _sha256(WARM_START_CHECKPOINT),
            "candidate_feature_dim": 106,
            "descriptor_dim": 8,
            "hidden_dim": 384,
            "pool_context": True,
            "scratch_primary_run_allowed": False,
            "freeze_trunk_epochs": 8,
            "unfrozen_trunk_learning_rate_scale": 0.25,
        },
        "closed_loop_candidate_sampling_contract": {
            "k": 4,
            "include_heuristic_default": True,
            "minimum_runtime_opportunity_candidates": 2,
            "minimum_hard_negative_candidates": 1,
            "exploration_count": 0,
            "teacher_score_sampling_allowed": False,
            "ranking_inputs": "public_heuristic_score_plus_source_diversity_only",
        },
        "execution": {
            "maximum_parallel_nonrendering_isaac_processes": 4,
            "maximum_retries_per_row": 1,
            "target_count": 32,
            "scenario_cells": ["G0T1", "G1T1"],
            "expected_collection_block_count": 40,
            "expected_target_generation_group_count": 20,
            "label_contract": "new_closed_loop_realized_return_labels_only",
        },
        "permissions": {
            "train_side_collection": True,
            "return_supervised_development": True,
            "formal_runtime_oracle_claim": False,
            "formal_c3_claim": False,
            "c4_actor_critic": False,
            "c5_online_qd": False,
            "validation64": False,
            "blind128": False,
        },
        "promotion_rule": (
            "The bound core and extension summaries certify L0-L5 x G0/G1 for scene feasibility. "
            "This admits only the bounded 40-block train plus map-disjoint inner-dev C3 collection. "
            "It remains non-formal and grants no validation, blind, C4, C5, RL, or QD claim."
        ),
        "claim_boundary": (
            "Operator authorization allows fresh train-side C3 development only. Historical forced-action labels, proxy teacher scores, "
            "validation64, blind128 and formal oracle/C3 claims are forbidden."
        ),
    }
    payload["payload_sha256"] = _canonical_sha256(payload)
    _write(output_path, payload)
    return payload


def validate(path: Path, *, require_phase1_pass: bool) -> dict[str, Any]:
    manifest = _read(path)
    if str(manifest.get("schema")) != SCHEMA:
        raise ContractError("wrong C3 development JobManifest schema")
    unsigned = dict(manifest)
    recorded_hash = str(unsigned.pop("payload_sha256", ""))
    if recorded_hash != _canonical_sha256(unsigned):
        raise ContractError("C3 development JobManifest payload hash is stale")
    for key, expected_path in {
        "authorization": AUTHORIZATION,
        "machine_contract": MACHINE_CONTRACT,
        "layout_split_contract": LAYOUT_CONTRACT,
        "layout_summary": LAYOUT_SUMMARY,
        "target_generator": TARGET_GENERATOR,
        "warm_start_checkpoint": WARM_START_CHECKPOINT,
        "warm_start_feature_compat": WARM_START_COMPAT,
        "phase1_live_guard": PHASE1_SUMMARY,
        "phase1_extension_live_guard": PHASE1_EXTENSION_SUMMARY,
    }.items():
        _validate_bound_source(manifest, key, expected_path)
    authorization_path = Path(str(dict(manifest["authorization"])["path"]))
    authorization = _read(authorization_path)
    _validate_authorization(authorization)
    permissions = dict(manifest.get("permissions") or {})
    if any(bool(permissions.get(key)) for key in ("formal_runtime_oracle_claim", "formal_c3_claim", "c4_actor_critic", "c5_online_qd", "validation64", "blind128")):
        raise ContractError("development manifest grants a forbidden promotion")
    if list(manifest.get("train_layout_ids") or []) != list(TRAIN_LAYOUTS):
        raise ContractError("train layouts differ from frozen L0-L3")
    if list(manifest.get("inner_dev_layout_ids") or []) != list(INNER_DEV_LAYOUTS):
        raise ContractError("inner-dev layouts differ from frozen L4-L5")
    if list(manifest.get("heldout_layout_ids") or []) != list(HELDOUT_LAYOUTS):
        raise ContractError("held-out layouts differ from frozen L6-L9")
    blocks = list(manifest.get("collection_blocks") or [])
    if len(blocks) != 40:
        raise ContractError("C3 development collection requires exactly 40 blocks")
    observed_ids = {(str(row.get("layout_id")), int(row.get("base_seed", -1)), str(row.get("scenario_cell_id"))) for row in blocks}
    if len(observed_ids) != 40 or any(
        str(row.get("layout_id")) not in set(TRAIN_LAYOUTS + INNER_DEV_LAYOUTS) for row in blocks
    ):
        raise ContractError("C3 development collection has duplicate or out-of-scope layout blocks")
    for row in blocks:
        layout_id = str(row.get("layout_id"))
        expected_role = "train" if layout_id in TRAIN_LAYOUTS else "inner_dev"
        if str(row.get("layout_split_role")) != expected_role:
            raise ContractError("C3 development block has a stale layout split role")
    if {str(row.get("scenario_cell_id")) for row in blocks} != {"G0T1", "G1T1"}:
        raise ContractError("C3 development may collect only the frozen runtime T1 cells")
    groups = list(manifest.get("target_generation_groups") or [])
    if len(groups) != 20:
        raise ContractError("C3 development requires exactly 20 isolated target-generation groups")
    group_ids = {str(row.get("target_generation_group_id") or "") for row in groups if isinstance(row, dict)}
    block_group_ids = {str(row.get("target_generation_group_id") or "") for row in blocks}
    if len(group_ids) != 20 or group_ids != block_group_ids:
        raise ContractError("C3 target-generation groups do not exactly cover collection blocks")
    output_dirs: set[str] = set()
    for group in groups:
        if not isinstance(group, dict):
            raise ContractError("C3 target-generation group is not an object")
        if list(group.get("emitted_geometry_owners") or []) != ["G0", "G1"]:
            raise ContractError("C3 target-generation group does not emit a paired G0/G1 manifest")
        if list(group.get("required_pairings") or []) != ["G0T0=G0T1", "G1T0=G1T1"]:
            raise ContractError("C3 target-generation group has an invalid T0/T1 pairing contract")
        output_dir = str(group.get("output_dir") or "")
        if not output_dir or output_dir in output_dirs or "unresolved" in output_dir.lower():
            raise ContractError("C3 target-generation output directories are missing, conflicting, or unresolved")
        output_dirs.add(output_dir)
    phase1_binding = dict(manifest.get("phase1_live_guard") or {})
    phase1_path = Path(str(phase1_binding.get("path") or ""))
    if not phase1_path.is_file() or str(phase1_binding.get("sha256") or "") != _sha256(phase1_path):
        raise ContractError("C3 JobManifest Phase-1 summary binding is missing or stale")
    _validate_phase1_summary(phase1_path)
    extension_binding = dict(manifest.get("phase1_extension_live_guard") or {})
    extension_path = Path(str(extension_binding.get("path") or ""))
    if (
        not extension_path.is_file()
        or str(extension_binding.get("sha256") or "") != _sha256(extension_path)
    ):
        raise ContractError("C3 JobManifest Phase-1 extension binding is missing or stale")
    _validate_phase1_summary(
        extension_path,
        PHASE1_EXTENSION_CERTIFIED_CELLS,
        label="Phase-1 extension",
    )
    expected_certified_cells = [
        {"layout_id": layout_id, "geometry_owner": geometry_owner}
        for layout_id, geometry_owner in sorted(ALL_DEVELOPMENT_CERTIFIED_CELLS)
    ]
    if list(manifest.get("phase1_certified_layout_cells") or []) != expected_certified_cells:
        raise ContractError("C3 JobManifest does not preserve the Phase-1 certified cell scope")
    if list(manifest.get("unguarded_required_layout_ids") or []):
        raise ContractError("C3 JobManifest has unresolved development-layout live guards")
    factor_contract = dict(manifest.get("scenario_factor_contract") or {})
    if (
        list(factor_contract.get("allowed_cells") or []) != ["G0T1", "G1T1"]
        or "telemetry_only" not in str(factor_contract.get("F6", ""))
        or "detector" not in str(factor_contract.get("F9", ""))
        or "diagnostic_only" not in str(factor_contract.get("F2_F7_F8", ""))
    ):
        raise ContractError("C3 scenario factor roles are missing or stale")
    init_contract = dict(manifest.get("selector_initialization_contract") or {})
    if (
        str(init_contract.get("mode")) != "mandatory_c1b_warm_start_then_staged_finetune"
        or str(init_contract.get("checkpoint_sha256")) != _sha256(WARM_START_CHECKPOINT)
        or int(init_contract.get("candidate_feature_dim", -1)) != 106
        or int(init_contract.get("hidden_dim", -1)) != 384
        or init_contract.get("pool_context") is not True
        or init_contract.get("scratch_primary_run_allowed") is not False
    ):
        raise ContractError("C3 selector initialization contract is missing or stale")
    sampling = dict(manifest.get("closed_loop_candidate_sampling_contract") or {})
    if (
        int(sampling.get("k", -1)) != 4
        or sampling.get("include_heuristic_default") is not True
        or int(sampling.get("minimum_runtime_opportunity_candidates", -1)) != 2
        or int(sampling.get("minimum_hard_negative_candidates", -1)) != 1
        or int(sampling.get("exploration_count", -1)) != 0
        or sampling.get("teacher_score_sampling_allowed") is not False
    ):
        raise ContractError("C3 closed-loop candidate sampling contract is missing or stale")
    if require_phase1_pass and str(manifest.get("status")) != "ready_for_bounded_c3_development_collection":
        raise ContractError("C3 collection is not marked ready after full development-layout guards")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build_parser = commands.add_parser("build")
    build_parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    build_parser.add_argument("--fresh-seed-start", type=int, default=2026079400)
    validate_parser = commands.add_parser("validate")
    validate_parser.add_argument("--job-manifest", type=Path, required=True)
    validate_parser.add_argument("--require-phase1-pass", action="store_true")
    args = parser.parse_args()
    try:
        result = (
            build(args.output.resolve(), int(args.fresh_seed_start))
            if args.command == "build"
            else validate(args.job_manifest.resolve(), require_phase1_pass=bool(args.require_phase1_pass))
        )
    except ContractError as exc:
        parser.error(str(exc))
    print(json.dumps({
        "schema": result.get("schema"),
        "status": result.get("status", "valid"),
        "collection_block_count": len(result.get("collection_blocks") or []),
        "formal_c3_claim": bool(dict(result.get("permissions") or {}).get("formal_c3_claim")),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
