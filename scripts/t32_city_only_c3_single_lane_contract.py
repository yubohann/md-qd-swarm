"""Immutable contract for the fresh City G0T1 clean-episode C3 discovery."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
SCHEMA = "md_qd_swarm_t32_city_only_c3_g0t1_clean_episode_dispatch_v1"
STATUS = "ready_for_city_only_c3_g0t1_clean_episode_pilot"
JOB_ID = "city_only_c3_seed2026079700_g0t1_clean_episode"


class CityPilotContractError(ValueError):
    """Raised for a City pilot manifest that crosses an immutable boundary."""


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise CityPilotContractError(f"missing bound file: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise CityPilotContractError(f"expected JSON object: {path}")
    return value


def _payload_sha(payload: dict[str, Any]) -> str:
    clone = {key: value for key, value in payload.items() if key != "payload_sha256"}
    return hashlib.sha256(json.dumps(clone, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise CityPilotContractError(f"refusing to overwrite immutable artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", delete=False, dir=path.parent) as stream:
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


def _assert_repo_path(path: Path, label: str) -> None:
    if path.resolve().drive.upper() == "F:" or not path.resolve().is_relative_to(ROOT.resolve()):
        raise CityPilotContractError(f"{label} must be inside the repository and outside F:")


def build(*, target_audit_path: Path, output: Path) -> dict[str, Any]:
    target_audit_path = target_audit_path.resolve()
    output = output.resolve()
    _assert_repo_path(output, "dispatch output")
    _assert_repo_path(target_audit_path, "target admission audit")
    if output.exists() or output.parent.exists():
        raise CityPilotContractError("City pilot root must be a new immutable directory")
    target_audit = _read(target_audit_path)
    if target_audit.get("gate_status") != "pass_city_only_g0_target_adapter_static_admission":
        raise CityPilotContractError("fresh City G0 target admission is not a pass")
    if int(target_audit.get("seed", -1)) != 2026079700:
        raise CityPilotContractError("City pilot must bind fresh seed 2026079700")
    runtime = {
        "isaac_python": _binding(Path(sys.executable)),
        "e8g_runner": _binding(ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"),
        "candidate_discovery_runner": _binding(ROOT / "scripts" / "run_t32_c3_candidate_discovery.py"),
        "forced_return_runner": _binding(ROOT / "scripts" / "run_t32_c3_forced_return_label.py"),
    }
    checkpoints = {
        "c1b_warm_start": _binding(ROOT / "paper_notes" / "t32_descriptor_candidate_actor_c1b_actoroff_fixedslate_balanced_g1t1_h384_e60_b16_20260711" / "t32_descriptor_candidate_actor.pt"),
        "descriptor_cell_ranker": _binding(ROOT / "paper_notes" / "t32_descriptor_cell_ranker_density_sar_u120_soft12_pool128_formal448_v2b_train256_h512_e20_b128_20260708" / "t32_descriptor_cell_ranker.pt"),
        "base_policy": _binding(ROOT / "paper_notes" / "s4_s5_e8g_online_rollout_qdac_mappo_smoke3_20260701" / "online_rollout_qdac_mappo_state_dict.pt"),
        "e8g_gate": _binding(ROOT / "paper_notes" / "s4_s5_e8g_online_rollout_qdac_mappo_smoke3_20260701" / "live_retest_checkpoint_gate.json"),
    }
    if _read(Path(str(checkpoints["e8g_gate"]["path"]))).get("gate_status") != "pass":
        raise CityPilotContractError("bound E8g gate is not pass")
    root = output.parent
    output_dir = root / "runs" / "g0t1"
    public = dict(target_audit["executor_public_manifest"])
    hidden = dict(target_audit["executor_hidden_manifest_evaluator_only"])
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "status": STATUS,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "target_admission_audit": _binding(target_audit_path),
        "machine_contract": _binding(PLAN / "T32_MACHINE_CONTRACT_2026-07-11.json"),
        "behavior_pressure_contract": _binding(PLAN / "T32_BEHAVIOR_PRESSURE_CONTRACT_2026-07-11.json"),
        "layout_budget_contract": _binding(PLAN / "T32_LAYOUT_SPLIT_AND_BUDGET_CONTRACT_2026-07-12.json"),
        "current_status_at_dispatch": _binding(PLAN / "CURRENT_STATUS.json"),
        "experiment_registry_at_dispatch": _binding(PLAN / "EXPERIMENT_REGISTRY.yaml"),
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
        "runtime_control_contract": {
            "low_level_controller": "legacy_hover_pd",
            "reset_public_start_pose_after_sim_reset": True,
            "disable_static_presentation_drone_collisions": True,
            "presentation_drone_count": 8,
            "presentation_collision_path_count": 8,
            "layout_collision_proxy_paths_modified": 0,
            "source_usd_modified": False,
            "phase0_parameters": {
                "base_thrust_per_rotor_n": 0.06935,
                "horizontal_max_speed_m_s": 4.50,
                "horizontal_position_to_velocity_gain": 0.35,
                "horizontal_velocity_gain": 1.80,
                "max_tilt_rad": 0.23,
            },
        },
        "budget": {
            "candidate_discovery_policy_updates": 120,
            "forced_return_policy_updates": 120,
            "steps_per_update": 80,
            "runtime_period_updates": 24,
            "runtime_min_age_updates": 0,
            "runtime_max_decisions": 3,
            "runtime_agent_cooldown_decisions": 2,
            "control_response_max_updates": 5,
            "maximum_parallel_isaac_processes": 1,
            "maximum_retries_per_row": 0,
            "maximum_forced_actions_per_decision": 4,
        },
        "return_contract": {
            "name": "t32_c3_primary_task_return_v1",
            "weights": {
                "confirmed_u120": 2.0, "confirmed_u220": 3.0, "confirmed_u440": 2.0,
                "aurc_confirmed": 0.02, "qd_score": 0.0, "duplicate_coverage": 0.0,
                "missed_target": 2.0, "route_not_executed": 5.0, "safety_failure": 100.0,
                "hidden_leakage": 1000.0,
            },
            "qd_score_weight_must_be_zero": True,
            "duplicate_coverage_weight_must_be_zero": True,
        },
        "jobs": [{
            "job_id": JOB_ID,
            "layout_id": "RIVERMARK_CITY",
            "layout_split_role": "fresh_city_train_pilot_not_gradient_data",
            "within_city_only": True,
            "map_disjoint": False,
            "base_seed": 2026079700,
            "scenario_cell_id": "G0T1",
            "geometry_owner": "G0",
            "runtime_overlay": "T1_F4_F5",
            "target_pairing": "G0T0=G0T1 exact target-manifest reuse; this pilot executes G0T1 only",
            "inputs": {
                "public_manifest": public,
                "hidden_manifest_evaluator_only": hidden,
                "source_target_admission": _binding(target_audit_path),
            },
            "output_dir": str(output_dir),
        }],
        "execution_boundary": {
            "scene": "RIVERMARK_CITY",
            "within_city_only": True,
            "map_disjoint_claim": False,
            "cross_map_claim": False,
            "generalization_claim": False,
            "scene_lifecycle": "fresh_clean_dynamic_city_episode_per_discovery_or_forced_replay",
            "snapshot_clone": False,
            "replay_mode": "replay_from_episode_start_exact_public_state_and_candidate_set_gate",
            "formal_matched_state_oracle_claim": False,
            "formal_rl_claim": False,
            "formal_qd_claim": False,
            "validation64_allowed": False,
            "blind128_allowed": False,
        },
        "permissions": {
            "discovery_after_all_preflight_gates": False,
            "forced_actions_after_strict_discovery": True,
            "full_c3_collection": False,
            "c3_training": False,
            "c4": False,
            "c5": False,
            "validation64": False,
            "blind128": False,
        },
        "prelaunch_review": {"completed": False, "operator_time_notice_given": False, "estimated_wall_clock_minutes": 60},
        "claim_boundary": "One fresh City G0T1 U120 clean-episode pilot dispatch only. It is not map-disjoint, C3 training, true RL, QD, validation, or blind evidence.",
    }
    payload["payload_sha256"] = _payload_sha(payload)
    root.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(PLAN / "EXPERIMENT_REGISTRY.yaml", root / "experiment_registry_at_dispatch_snapshot.yaml")
    shutil.copyfile(PLAN / "CURRENT_STATUS.json", root / "current_status_at_dispatch_snapshot.json")
    _write_new(output, payload)
    return payload


def validate(path: Path) -> dict[str, Any]:
    manifest_path = path.resolve()
    value = _read(manifest_path)
    if value.get("schema") != SCHEMA or value.get("status") != STATUS:
        raise CityPilotContractError("wrong City G0T1 dispatch schema/status")
    if str(value.get("payload_sha256") or "") != _payload_sha(value):
        raise CityPilotContractError("City G0T1 dispatch payload hash is stale")
    job_rows = [dict(row) for row in list(value.get("jobs") or [])]
    if len(job_rows) != 1:
        raise CityPilotContractError("City pilot must contain exactly one G0T1 job")
    job = job_rows[0]
    if (
        job.get("job_id") != JOB_ID or job.get("layout_id") != "RIVERMARK_CITY" or job.get("scenario_cell_id") != "G0T1"
        or int(job.get("base_seed", -1)) != 2026079700 or job.get("within_city_only") is not True or job.get("map_disjoint") is not False
    ):
        raise CityPilotContractError("City pilot job identity/split is invalid")
    if any(f"L{number}" in json.dumps(job) for number in range(10)):
        raise CityPilotContractError("retired L0-L9 split leaked into City pilot")
    for binding in (dict(value.get("target_admission_audit") or {}), *[dict(item) for item in dict(value.get("runtime") or {}).values()], *[dict(item) for item in dict(value.get("checkpoints") or {}).values()]):
        bound = Path(str(binding.get("path") or ""))
        if not bound.is_file() or str(binding.get("sha256") or "") != _sha(bound):
            raise CityPilotContractError("a source/runtime/checkpoint binding is stale")
    target_audit = _read(Path(str(dict(value.get("target_admission_audit") or {}).get("path") or "")))
    if target_audit.get("gate_status") != "pass_city_only_g0_target_adapter_static_admission":
        raise CityPilotContractError("target admission gate is no longer pass")
    inputs = dict(job.get("inputs") or {})
    for key in ("public_manifest", "hidden_manifest_evaluator_only"):
        bound = dict(inputs.get(key) or {})
        target = Path(str(bound.get("path") or ""))
        if not target.is_file() or str(bound.get("sha256") or "") != _sha(target):
            raise CityPilotContractError(f"job {key} binding is stale")
    sampling = dict(value.get("candidate_sampling") or {})
    if sampling != {"k": 4, "include_heuristic_default": True, "minimum_runtime_opportunity_candidates": 2, "minimum_hard_negative_candidates": 1, "exploration_count": 0, "teacher_score_sampling_allowed": False}:
        raise CityPilotContractError("fixed four-action CandidateSet contract changed")
    budget = dict(value.get("budget") or {})
    if int(budget.get("candidate_discovery_policy_updates", -1)) != 120 or int(budget.get("steps_per_update", -1)) != 80 or int(budget.get("maximum_parallel_isaac_processes", -1)) != 1:
        raise CityPilotContractError("U120/single-lane budget changed")
    weights = dict(dict(value.get("return_contract") or {}).get("weights") or {})
    if float(weights.get("qd_score", -1)) != 0.0 or float(weights.get("duplicate_coverage", -1)) != 0.0:
        raise CityPilotContractError("QD/F6 weights must remain zero")
    permissions = dict(value.get("permissions") or {})
    if any(permissions.get(name) is not False for name in ("full_c3_collection", "c3_training", "c4", "c5", "validation64", "blind128")):
        raise CityPilotContractError("blocked stage was enabled in City pilot")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build")
    build_parser.add_argument("--target-admission", type=Path, required=True)
    build_parser.add_argument("--output", type=Path, required=True)
    validate_parser = sub.add_parser("validate")
    validate_parser.add_argument("--job-manifest", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build":
        payload = build(target_audit_path=args.target_admission, output=args.output)
        print(json.dumps({"payload_sha256": payload["payload_sha256"], "output": str(args.output.resolve())}, indent=2))
    else:
        payload = validate(args.job_manifest)
        print(json.dumps({"payload_sha256": payload["payload_sha256"], "status": payload["status"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
