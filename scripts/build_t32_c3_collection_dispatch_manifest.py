"""Build and validate the executable C3 collection dispatch contract."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import build_t32_c3_development_job_manifest as research_contract
from method.t32_qd_rl.closed_loop_labels import C3_RETURN_WEIGHT_CONTRACT, C3_RETURN_WEIGHTS
from method.t32_qd_rl.e8g_active_helpers import normalize_evaluator_hidden_targets


PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
RESEARCH_MANIFEST = (
    ROOT / "paper_notes" / "t32_plan19_c3_development_collection_20260712"
    / "c3_development_job_manifest_v5.json"
)
REGISTRY = PLAN / "EXPERIMENT_REGISTRY.yaml"
AUTHORIZATION = PLAN / "T32_C3_DEVELOPMENT_AUTHORIZATION_2026-07-12.json"
MACHINE_CONTRACT = PLAN / "T32_MACHINE_CONTRACT_2026-07-11.json"
E8G_RUNNER = ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"
E8G_CONTROLLER_BRIDGE = ROOT / "scripts" / "t32_phase0_controller_bridge.py"
E8G_GEOMETRY_MODULE = ROOT / "method" / "t32_qd_rl" / "rivermark_full_city_geometry.py"
E8G_HELPER_MODULE = ROOT / "method" / "t32_qd_rl" / "e8g_active_helpers.py"
E8G_IMPORT_CLOSURE_SMOKE = (
    ROOT / "paper_notes" / "t32_plan19_c3_development_collection_20260712"
    / "e8g_runtime_import_closure_smoke_v2.json"
)
E8G_HIDDEN_TARGET_SCHEMA_SMOKE = (
    ROOT / "paper_notes" / "t32_plan19_c3_development_collection_20260712"
    / "e8g_hidden_target_manifest_schema_smoke_v2.json"
)
E8G_LAYOUT_AGGREGATE_LIVE_SMOKE_SCRIPT = ROOT / "scripts" / "smoke_t32_e8g_layout_aggregate_live.py"
E8G_LAYOUT_AGGREGATE_DURABLE_SMOKE = (
    ROOT / "paper_notes" / "t32_plan19_c3_development_collection_20260712"
    / "e8g_layout_aggregate_durable_contract_smoke_v2.json"
)
CITY_TARGET_ADAPTER_BUILDER = ROOT / "scripts" / "build_t32_rivermark_city_e8g_target_adapter.py"
DISCOVERY_RUNNER = ROOT / "scripts" / "run_t32_c3_candidate_discovery.py"
FORCED_RUNNER = ROOT / "scripts" / "run_t32_c3_forced_return_label.py"
C1B_CHECKPOINT = research_contract.WARM_START_CHECKPOINT
DESCRIPTOR_RANKER = (
    ROOT / "paper_notes"
    / "t32_descriptor_cell_ranker_density_sar_u120_soft12_pool128_formal448_v2b_train256_h512_e20_b128_20260708"
    / "t32_descriptor_cell_ranker.pt"
)
BASE_POLICY = (
    ROOT / "paper_notes" / "s4_s5_e8g_online_rollout_qdac_mappo_smoke3_20260701"
    / "online_rollout_qdac_mappo_state_dict.pt"
)
E8G_GATE = BASE_POLICY.parent / "live_retest_checkpoint_gate.json"
ISAAC_PYTHON = Path(r"C:\Users\Administrator\anaconda3\envs\env_isaaclab\python.exe")
SCHEMA = "md_qd_swarm_t32_c3_collection_dispatch_manifest_v1"
READY_STATUS = "ready_for_bounded_c3_collection_pilot"
RECOVERY_SCHEMA = "md_qd_swarm_t32_c3_rivermark_city_recovery_dispatch_manifest_v1"
RECOVERY_READY_STATUS = "ready_for_rivermark_city_recovery_bounded_pilot"
RECOVERY_AUTHORIZATION = PLAN / "T32_RIVERMARK_CITY_RECOVERY_AUTHORIZATION_V4_2026-07-13.json"
ALLOWED_LAYOUTS = {"L0", "L1", "L2", "L3", "L4", "L5"}
FORBIDDEN_SPLIT_TOKENS = ("validation64", "blind128")
SEALED_LAYOUT_IDS = frozenset({"l6", "l7", "l8", "l9"})
DEFAULT_OUTPUT = (
    ROOT / "paper_notes" / "t32_c3_collection_pilot_l0_seed2026079400_20260713"
    / "c3_collection_dispatch_manifest.json"
)
DEFAULT_TARGET_INDEX = (
    ROOT / "paper_notes" / "t32_plan19_c3_development_collection_20260712"
    / "targets" / "L0" / "seed2026079400" / "target_pair_smoke_index.json"
)


class ContractError(ValueError):
    """Raised when a C3 dispatch could misrun or cross a claim boundary."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def _payload_sha256(manifest: dict[str, Any]) -> str:
    """Hash immutable dispatch inputs, excluding the post-smoke review record."""

    return _canonical({
        key: value for key, value in manifest.items()
        if key not in {"payload_sha256", "prelaunch_review"}
    })


def _read(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ContractError(f"expected JSON object: {path}")
    return payload


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise ContractError(f"missing bound file: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _validate_binding(binding: dict[str, Any], expected: Path, role: str) -> None:
    raw = str(binding.get("path") or "")
    path = Path(raw).resolve() if raw else Path()
    if not raw or path != expected.resolve():
        raise ContractError(f"{role} points to an unexpected path")
    if not path.is_file() or str(binding.get("sha256") or "") != _sha(path):
        raise ContractError(f"{role} binding is missing or stale")


def _validate_live_stage_smoke(path: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    path = path.resolve()
    smoke = _read(path)
    jobs = [dict(row) for row in list(manifest.get("jobs") or [])]
    g0_jobs = [row for row in jobs if str(row.get("scenario_cell_id") or "") == "G0T1"]
    if len(g0_jobs) != 1:
        raise ContractError("live-stage smoke requires one unique G0T1 dispatch job")
    public_binding = dict(dict(g0_jobs[0].get("inputs") or {}).get("public_manifest") or {})
    public_smoke = dict(smoke.get("public_manifest") or {})
    sources = dict(smoke.get("source_hashes") or {})
    aggregate = dict(smoke.get("aggregate_report") or {})
    presentation = dict(smoke.get("presentation_drone_collision_isolation") or {})
    if (
        smoke.get("schema") != "md_qd_swarm_t32_e8g_layout_aggregate_live_smoke_v1"
        or smoke.get("gate_status") != "pass_e8g_layout_aggregate_live_smoke"
        or smoke.get("isaac_started") is not True
        or smoke.get("rollout_started") is not False
        or smoke.get("target_coordinates_loaded") is not False
        or smoke.get("artifact_committed_before_app_close") is not True
        or public_smoke.get("path") != public_binding.get("path")
        or public_smoke.get("sha256") != public_binding.get("sha256")
        or sources.get("live_stage_smoke") != _sha(E8G_LAYOUT_AGGREGATE_LIVE_SMOKE_SCRIPT)
        or sources.get("geometry_module") != _sha(E8G_GEOMETRY_MODULE)
        or sources.get("helper_module") != _sha(E8G_HELPER_MODULE)
        or sources.get("e8g_runner") != _sha(E8G_RUNNER)
        or sources.get("controller_bridge") != _sha(E8G_CONTROLLER_BRIDGE)
        or presentation.get("applied") is not True
        or int(presentation.get("presentation_drone_count", 0)) != 8
        or int(presentation.get("collision_path_count", 0)) != 8
        or bool(presentation.get("layout_collision_proxy_paths_modified"))
        or presentation.get("source_usd_modified") is not False
        or int(aggregate.get("aggregate_source_box_count", 0)) <= 0
        or int(aggregate.get("aggregate_rivermark_box_count", 0)) <= 0
        or int(aggregate.get("aggregate_vertex_count", 0))
        != 8 * int(aggregate.get("aggregate_source_box_count", 0))
        or int(aggregate.get("aggregate_triangle_count", 0))
        != 12 * int(aggregate.get("aggregate_source_box_count", 0))
    ):
        raise ContractError("E8g live-stage aggregate smoke is missing, stale, empty, or crossed its claim boundary")
    return _binding(path)


def _atomic_write_new(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise ContractError(f"refusing to overwrite immutable C3 dispatch: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="\n", delete=False, dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp",
        ) as handle:
            temporary = Path(handle.name)
            handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _atomic_replace(path: Path, payload: dict[str, Any]) -> None:
    """Atomically attach the non-payload prelaunch review to a bound dispatch."""

    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="\n", delete=False, dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp",
        ) as handle:
            temporary = Path(handle.name)
            handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _reject_protected_text(label: str, value: str) -> None:
    lowered = str(value).lower()
    hits = [
        token for token in FORBIDDEN_SPLIT_TOKENS
        if re.search(rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])", lowered)
    ]
    path_segments = {segment for segment in re.split(r"[\\/]+", lowered) if segment}
    hits.extend(sorted(SEALED_LAYOUT_IDS.intersection(path_segments)))
    if hits or "unresolved" in lowered:
        raise ContractError(f"{label} contains protected or unresolved token(s): {hits or ['unresolved']}")


def _target_pair(index_path: Path, *, layout_id: str, base_seed: int) -> dict[str, Any]:
    index = _read(index_path)
    if (
        index.get("schema") != "md_qd_swarm_t32_rivermark_layout_target_pair_smoke_v1"
        or index.get("gate_status") != "pass_layout_local_g0_g1_target_pair_construction"
        or list(index.get("errors") or [])
    ):
        raise ContractError("target-pair index did not pass its construction gate")
    matches = [
        dict(row) for row in index.get("layouts") or []
        if str(row.get("layout_id") or "").upper() == layout_id
        and int(row.get("base_seed", -1)) == int(base_seed)
    ]
    if len(matches) != 1:
        raise ContractError("target-pair index lacks the exact layout/seed row")
    row = matches[0]
    pairing = dict(row.get("scenario_manifest_pairing") or {})
    if not (
        pairing.get("G0T0") == pairing.get("G0T1")
        and pairing.get("G1T0") == pairing.get("G1T1")
        and pairing.get("G0T0") != pairing.get("G1T0")
        and row.get("pairing_passed") is True
    ):
        raise ContractError("target-pair index violates frozen G/T pairing")

    result: dict[str, Any] = {"index": _binding(index_path), "layout_hash": row.get("layout_hash")}
    for geometry_owner in ("G0", "G1"):
        source = dict(row.get(geometry_owner) or {})
        paths: dict[str, Path] = {}
        for key in ("public_manifest", "hidden_manifest", "audit_manifest"):
            path = (ROOT / str(source.get(key) or "")).resolve()
            expected_hash = str(source.get(f"{key}_sha256") or "")
            if not path.is_file() or _sha(path) != expected_hash:
                raise ContractError(f"{geometry_owner} {key} binding is missing or stale")
            paths[key] = path
        public = _read(paths["public_manifest"])
        hidden = _read(paths["hidden_manifest"])
        audit = _read(paths["audit_manifest"])
        if (
            str(public.get("layout_id") or "").upper() != layout_id
            or int(public.get("base_seed", -1)) != base_seed
            or public.get("geometry_owner") != geometry_owner
            or public.get("target_coordinates_present") is not False
            or public.get("policy_loadable") is not True
            or "targets" in public
            or hidden.get("policy_loadable") is not False
            or hidden.get("audit_only") is not True
            or len(list(hidden.get("targets") or [])) != 32
            or not all(bool(value) for value in dict(audit.get("legality") or {}).values())
            or not all(bool(value) for value in dict(audit.get("runtime_manifest_contract") or {}).values())
        ):
            raise ContractError(f"{geometry_owner} public/hidden/audit contract failed")
        try:
            normalized_targets = normalize_evaluator_hidden_targets(
                hidden,
                expected_target_ids=[str(value) for value in list(public.get("target_ids") or [])],
                expected_layout_id=str(public.get("layout_id") or ""),
                expected_geometry_owner=str(public.get("geometry_owner") or ""),
            )
        except ValueError as exc:
            raise ContractError(f"{geometry_owner} hidden evaluator target schema failed: {exc}") from exc
        if len(normalized_targets) != int(public.get("target_count", -1)):
            raise ContractError(f"{geometry_owner} hidden evaluator target count differs from public target_count")
        usd = Path(str(public.get("usd_path") or "")).resolve()
        if not usd.is_file() or _sha(usd) != str(public.get("usd_sha256") or ""):
            raise ContractError(f"{geometry_owner} layout USD binding is stale")
        result[geometry_owner] = {
            "public_manifest": _binding(paths["public_manifest"]),
            "hidden_manifest_evaluator_only": _binding(paths["hidden_manifest"]),
            "audit_manifest": _binding(paths["audit_manifest"]),
            "layout_usd": _binding(usd),
        }
    return result


def _recovery_authorization(path: Path) -> dict[str, Any]:
    authorization = _read(path)
    permissions = dict(authorization.get("permissions") or {})
    target_generation = dict(authorization.get("target_generation") or {})
    runtime_control = dict(authorization.get("runtime_control") or {})
    budget = dict(authorization.get("budget") or {})
    if (
        authorization.get("schema") != "md_qd_swarm_t32_rivermark_city_recovery_authorization_v1"
        or authorization.get("decision") != "restore_original_rivermark_city_as_active_c3_recovery_scene"
        or permissions.get("single_lane_g0t1_discovery_after_static_gate") is not True
        or permissions.get("full_c3_collection") is not False
        or permissions.get("c3_training") is not False
        or permissions.get("c4") is not False
        or permissions.get("c5") is not False
        or permissions.get("validation64") is not False
        or permissions.get("blind128") is not False
        or int(authorization.get("fresh_train_side_seed", -1)) < 2026079600
        or int(target_generation.get("target_count", -1)) != 32
        or target_generation.get("target_distribution_mode") != "nearest_challenge"
        or target_generation.get("target_ground_mode") != "local_drivable_surface"
        or target_generation.get("selected_composite_profile")
        != "v4_g0_generator_neutral_base_diag_f1_f2_f3_f4_f5_f6"
        or dict(target_generation.get("geometry_owner_profiles") or {}) != {
            "G0": "v4_g0_generator_neutral_base_diag_f1_f2_f3_f4_f5_f6",
            "G1": "v4_qd_hypothesis_f1_f3_diag_f2_f6",
        }
        or runtime_control.get("low_level_controller") != "legacy_hover_pd"
        or runtime_control.get("historical_runner_fallback") is not False
        or runtime_control.get("current_e8g_runner_required") is not True
        or int(budget.get("policy_updates", -1)) != 120
        or int(budget.get("steps_per_update", -1)) != 80
        or int(budget.get("initial_parallel_isaac_processes", -1)) != 1
        or int(budget.get("maximum_parallel_isaac_processes", -1)) > 2
    ):
        raise ContractError("Rivermark city recovery authorization is missing or permissive")
    return authorization


def _recovery_target_pair(audit_path: Path, authorization_path: Path) -> dict[str, Any]:
    audit = _read(audit_path)
    authorization_binding = _binding(authorization_path)
    authorization = _recovery_authorization(authorization_path)
    if (
        audit.get("schema") != "md_qd_swarm_t32_rivermark_city_recovery_target_pair_audit_v2"
        or audit.get("gate_status") != "pass_rivermark_city_recovery_target_pair_static_support"
        or audit.get("passed") is not True
        or list(audit.get("errors") or [])
        or dict(audit.get("authorization") or {}).get("sha256") != authorization_binding["sha256"]
    ):
        raise ContractError("Rivermark city recovery target-pair static gate is missing or failed")
    result: dict[str, Any] = {"audit": _binding(audit_path)}
    for owner in ("G0", "G1"):
        row = dict(audit.get(owner) or {})
        public = dict(row.get("public_manifest") or {})
        hidden = dict(row.get("hidden_manifest_evaluator_only") or {})
        audit_manifest = dict(row.get("audit_manifest") or {})
        adapter_binding = dict(row.get("adapter_binding") or {})
        for role, binding in (
            ("public manifest", public),
            ("hidden manifest", hidden),
            ("audit manifest", audit_manifest),
            ("adapter binding", adapter_binding),
        ):
            raw = str(binding.get("path") or "")
            candidate = Path(raw)
            if not raw or not candidate.is_file() or str(binding.get("sha256") or "") != _sha(candidate):
                raise ContractError(f"Rivermark city recovery {owner} {role} binding is stale")
        public_payload = _read(Path(str(public["path"])))
        hidden_payload = _read(Path(str(hidden["path"])))
        if (
            public_payload.get("schema") != "md_qd_swarm_t32_rivermark_layout_public_target_manifest_v1"
            or str(public_payload.get("layout_id") or "") != "RIVERMARK_CITY"
            or str(public_payload.get("geometry_owner") or "") != owner
            or int(public_payload.get("base_seed", -1)) != int(authorization["fresh_train_side_seed"])
            or int(public_payload.get("target_count", -1)) != 32
            or public_payload.get("target_coordinates_present") is not False
            or public_payload.get("policy_loadable") is not True
            or "targets" in public_payload
        ):
            raise ContractError(f"Rivermark city recovery {owner} target manifests violate public/hidden separation")
        try:
            normalized_targets = normalize_evaluator_hidden_targets(
                hidden_payload,
                expected_target_ids=[str(value) for value in list(public_payload.get("target_ids") or [])],
                expected_layout_id="RIVERMARK_CITY",
                expected_geometry_owner=owner,
            )
        except ValueError as exc:
            raise ContractError(f"Rivermark city recovery {owner} active hidden-target schema failed: {exc}") from exc
        if len(normalized_targets) != 32:
            raise ContractError(f"Rivermark city recovery {owner} active hidden-target count is not 32")
        adapter_payload = _read(Path(str(adapter_binding["path"])))
        city_inputs = dict(authorization.get("city_inputs") or {})
        for role, expected in (
            ("city_usd", dict(city_inputs.get("city_usd") or {})),
            ("city_scene_manifest", dict(city_inputs.get("city_scene_manifest") or {})),
        ):
            actual = dict(adapter_payload.get(role) or {})
            if str(actual.get("sha256") or "") != str(expected.get("sha256") or ""):
                raise ContractError(f"Rivermark city recovery {owner} adapter {role} disagrees with authorization")
        result[owner] = {
            "public_manifest": public,
            "hidden_manifest_evaluator_only": hidden,
            "audit_manifest": audit_manifest,
            "adapter_binding": adapter_binding,
        }
    if result["G0"]["hidden_manifest_evaluator_only"]["sha256"] == result["G1"]["hidden_manifest_evaluator_only"]["sha256"]:
        raise ContractError("Rivermark city recovery G0/G1 target manifests are not distinct")
    return result


def build_rivermark_city_recovery(
    output: Path,
    *,
    authorization_path: Path,
    target_audit: Path,
    run_root: Path,
) -> dict[str, Any]:
    authorization_path = authorization_path.resolve()
    authorization = _recovery_authorization(authorization_path)
    _reject_protected_text("recovery run root", str(run_root))
    target_pair = _recovery_target_pair(target_audit.resolve(), authorization_path)
    city_inputs = dict(authorization.get("city_inputs") or {})
    runtime_inputs = dict(authorization.get("runtime_inputs") or {})
    city_usd = dict(city_inputs.get("city_usd") or {})
    for role, binding in (("city USD", city_usd), ("C1b checkpoint", dict(runtime_inputs.get("c1b_checkpoint") or {}))):
        raw = str(binding.get("path") or "")
        candidate = Path(raw)
        if not raw or not candidate.is_file() or str(binding.get("sha256") or "") != _sha(candidate):
            raise ContractError(f"Rivermark city recovery {role} binding is stale")
    seed = int(authorization["fresh_train_side_seed"])
    outputs: set[str] = set()
    jobs: list[dict[str, Any]] = []
    for cell, owner in (("G0T1", "G0"), ("G1T1", "G1")):
        job_output = (run_root / cell.lower()).resolve()
        _reject_protected_text("recovery job output", str(job_output))
        if str(job_output) in outputs:
            raise ContractError("Rivermark city recovery output directories collide")
        outputs.add(str(job_output))
        inputs = dict(target_pair[owner])
        inputs["city_usd"] = city_usd
        jobs.append({
            "job_id": f"rivermark_city_recovery_seed{seed}_{cell.lower()}",
            "layout_id": "RIVERMARK_CITY",
            "layout_split_role": "fresh_train_side_city_recovery",
            "base_seed": seed,
            "scenario_cell_id": cell,
            "geometry_owner": owner,
            "runtime_overlay": "T1_F4_F5",
            "target_pairing": f"{owner}T0={owner}T1 within recovery version",
            "inputs": inputs,
            "output_dir": str(job_output),
        })
    payload: dict[str, Any] = {
        "schema": RECOVERY_SCHEMA,
        "status": RECOVERY_READY_STATUS,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "study_id": f"t32_rivermark_city_recovery_seed{seed}",
        "recovery_authorization": _binding(authorization_path),
        "machine_contract": _binding(MACHINE_CONTRACT),
        "experiment_registry": _binding(REGISTRY),
        "target_pair": target_pair,
        "runtime": {
            "isaac_python": _binding(ISAAC_PYTHON),
            "e8g_runner": _binding(E8G_RUNNER),
            "e8g_controller_bridge": _binding(E8G_CONTROLLER_BRIDGE),
            "e8g_geometry_module": _binding(E8G_GEOMETRY_MODULE),
            "e8g_helper_module": _binding(E8G_HELPER_MODULE),
            "city_target_adapter_builder": _binding(CITY_TARGET_ADAPTER_BUILDER),
            "candidate_discovery_runner": _binding(DISCOVERY_RUNNER),
            "forced_return_runner": _binding(FORCED_RUNNER),
        },
        "runtime_control_contract": {
            "low_level_controller": str(dict(authorization.get("runtime_control") or {})["low_level_controller"]),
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
        "checkpoints": {
            "c1b_warm_start": dict(runtime_inputs["c1b_checkpoint"]),
            "descriptor_cell_ranker": _binding(DESCRIPTOR_RANKER),
            "base_policy": _binding(BASE_POLICY),
            "e8g_gate": _binding(E8G_GATE),
        },
        "candidate_sampling": {
            "k": 4,
            "include_heuristic_default": True,
            "minimum_runtime_opportunity_candidates": 2,
            "minimum_hard_negative_candidates": 1,
            "exploration_count": 0,
            "teacher_score_sampling_allowed": False,
        },
        "factor_contract": {
            "G0T1": "G0 neutral city target geometry plus T1 F4/F5 runtime overlay",
            "G1T1": "G1 city target geometry plus the same T1 F4/F5 runtime overlay",
            "F6": "telemetry_only_zero_return_weight",
            "F9": "post_candidateset_detector_stratum_not_actor_feature_or_ranker_input",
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
            "maximum_parallel_isaac_processes": 2,
            "maximum_retries_per_row": 1,
            "maximum_forced_actions_per_decision": 4,
        },
        "return_contract": {
            "name": C3_RETURN_WEIGHT_CONTRACT,
            "weights": asdict(C3_RETURN_WEIGHTS),
            "qd_score_weight_must_be_zero": True,
            "duplicate_coverage_weight_must_be_zero": True,
        },
        "jobs": jobs,
        "execution_boundary": {
            "snapshot_clone": False,
            "replay_mode": "replay_from_episode_start_exact_public_state_and_candidate_set_gate",
            "formal_matched_state_oracle_claim": False,
            "formal_rl_claim": False,
            "formal_qd_claim": False,
            "map_disjoint_claim": False,
            "validation64_allowed": False,
            "blind128_allowed": False,
        },
        "permissions": {
            "bounded_c3_paired_pilot": True,
            "full_c3_collection": False,
            "c3_training": False,
            "c4": False,
            "c5": False,
            "validation64": False,
            "blind128": False,
        },
        "execution": {
            "stage": "single_lane_g0t1_discovery_first",
            "initial_parallel_isaac_processes": 1,
            "maximum_parallel_isaac_processes": 2,
            "preflight_allowed_output_artifacts": ["c3_candidate_discovery_plan.json"],
        },
        "prelaunch_review": {
            "completed": False,
            "operator_time_notice_given": False,
            "parameter_bridge_checked": False,
            "output_isolation_checked": False,
            "smoke_fields_read": False,
            "estimated_wall_clock_minutes": None,
            "estimate_basis": "pending recovery command-only smoke and preflight",
            "reviewed_sources": [],
            "smoke_field_audit": {},
        },
    }
    payload["payload_sha256"] = _payload_sha256(payload)
    _atomic_write_new(output.resolve(), payload)
    return payload


def _validate_rivermark_city_recovery(manifest: dict[str, Any]) -> dict[str, Any]:
    if manifest.get("schema") != RECOVERY_SCHEMA or manifest.get("status") != RECOVERY_READY_STATUS:
        raise ContractError("wrong Rivermark city recovery dispatch schema or status")
    unsigned = dict(manifest)
    stored = str(unsigned.pop("payload_sha256", ""))
    if stored != _payload_sha256(unsigned):
        raise ContractError("Rivermark city recovery dispatch payload hash is stale")
    authorization_binding = dict(manifest.get("recovery_authorization") or {})
    _validate_binding(authorization_binding, RECOVERY_AUTHORIZATION, "recovery authorization")
    authorization = _recovery_authorization(RECOVERY_AUTHORIZATION)
    for key, expected in (("machine_contract", MACHINE_CONTRACT), ("experiment_registry", REGISTRY)):
        _validate_binding(dict(manifest.get(key) or {}), expected, key)
    target_audit = Path(str(dict(dict(manifest.get("target_pair") or {}).get("audit") or {}).get("path") or ""))
    rebuilt = _recovery_target_pair(target_audit, RECOVERY_AUTHORIZATION)
    if _canonical(rebuilt) != _canonical(dict(manifest.get("target_pair") or {})):
        raise ContractError("Rivermark city recovery target-pair binding is stale")
    runtime_paths = {
        "isaac_python": ISAAC_PYTHON,
        "e8g_runner": E8G_RUNNER,
        "e8g_controller_bridge": E8G_CONTROLLER_BRIDGE,
        "e8g_geometry_module": E8G_GEOMETRY_MODULE,
        "e8g_helper_module": E8G_HELPER_MODULE,
        "city_target_adapter_builder": CITY_TARGET_ADAPTER_BUILDER,
        "candidate_discovery_runner": DISCOVERY_RUNNER,
        "forced_return_runner": FORCED_RUNNER,
    }
    for key, expected in runtime_paths.items():
        _validate_binding(dict(dict(manifest.get("runtime") or {}).get(key) or {}), expected, f"runtime.{key}")
    expected_recovery_control = {
        "low_level_controller": str(dict(authorization.get("runtime_control") or {})["low_level_controller"]),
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
    }
    if _canonical(dict(manifest.get("runtime_control_contract") or {})) != _canonical(expected_recovery_control):
        raise ContractError("Rivermark city recovery runtime control contract disagrees with authorization")
    expected_c1b = Path(str(dict(dict(authorization.get("runtime_inputs") or {}).get("c1b_checkpoint") or {}).get("path") or ""))
    checkpoint_paths = {
        "c1b_warm_start": expected_c1b,
        "descriptor_cell_ranker": DESCRIPTOR_RANKER,
        "base_policy": BASE_POLICY,
        "e8g_gate": E8G_GATE,
    }
    for key, expected in checkpoint_paths.items():
        _validate_binding(dict(dict(manifest.get("checkpoints") or {}).get(key) or {}), expected, f"checkpoints.{key}")
    jobs = [dict(row) for row in list(manifest.get("jobs") or [])]
    if len(jobs) != 2 or {str(row.get("scenario_cell_id") or "") for row in jobs} != {"G0T1", "G1T1"}:
        raise ContractError("Rivermark city recovery dispatch must contain paired G0T1/G1T1 jobs")
    if any(str(row.get("layout_id") or "") != "RIVERMARK_CITY" for row in jobs):
        raise ContractError("Rivermark city recovery dispatch has an unexpected scene family")
    if any(int(row.get("base_seed", -1)) != int(authorization["fresh_train_side_seed"]) for row in jobs):
        raise ContractError("Rivermark city recovery dispatch seed is stale or non-fresh")
    if any(str(row.get("layout_split_role") or "") != "fresh_train_side_city_recovery" for row in jobs):
        raise ContractError("Rivermark city recovery split role is invalid")
    outputs = [str(row.get("output_dir") or "") for row in jobs]
    if len(set(outputs)) != 2 or any(not value for value in outputs):
        raise ContractError("Rivermark city recovery outputs are missing or conflicting")
    for output in outputs:
        _reject_protected_text("recovery job output", output)
    for job in jobs:
        owner = str(job.get("geometry_owner") or "")
        if owner not in {"G0", "G1"} or str(job.get("scenario_cell_id") or "")[:2] != owner:
            raise ContractError("Rivermark city recovery job owner/cell mismatch")
        expected_inputs = dict(rebuilt[owner])
        actual_inputs = dict(job.get("inputs") or {})
        for key in ("public_manifest", "hidden_manifest_evaluator_only", "audit_manifest"):
            if _canonical(dict(actual_inputs.get(key) or {})) != _canonical(dict(expected_inputs.get(key) or {})):
                raise ContractError(f"Rivermark city recovery {owner} {key} binding is stale")
    sampling = dict(manifest.get("candidate_sampling") or {})
    if (
        int(sampling.get("k", -1)) != 4
        or sampling.get("include_heuristic_default") is not True
        or int(sampling.get("minimum_runtime_opportunity_candidates", -1)) != 2
        or int(sampling.get("minimum_hard_negative_candidates", -1)) != 1
        or sampling.get("teacher_score_sampling_allowed") is not False
    ):
        raise ContractError("Rivermark city recovery candidate sampling contract is stale")
    budget = dict(manifest.get("budget") or {})
    if (
        int(budget.get("candidate_discovery_policy_updates", -1)) != 120
        or int(budget.get("forced_return_policy_updates", -1)) != 120
        or int(budget.get("steps_per_update", -1)) != 80
        or int(budget.get("maximum_parallel_isaac_processes", -1)) > 2
    ):
        raise ContractError("Rivermark city recovery budget is stale or expanded")
    weights = dict(dict(manifest.get("return_contract") or {}).get("weights") or {})
    if float(weights.get("qd_score", -1)) != 0.0 or float(weights.get("duplicate_coverage", -1)) != 0.0:
        raise ContractError("Rivermark city recovery return contract gives QD/F6 nonzero weight")
    boundary = dict(manifest.get("execution_boundary") or {})
    permissions = dict(manifest.get("permissions") or {})
    if (
        boundary.get("snapshot_clone") is not False
        or boundary.get("formal_matched_state_oracle_claim") is not False
        or boundary.get("map_disjoint_claim") is not False
        or boundary.get("validation64_allowed") is not False
        or boundary.get("blind128_allowed") is not False
        or permissions.get("full_c3_collection") is not False
        or permissions.get("c3_training") is not False
        or permissions.get("c4") is not False
        or permissions.get("c5") is not False
    ):
        raise ContractError("Rivermark city recovery dispatch crossed a claim or stage boundary")
    return manifest


def build(
    output: Path,
    *,
    target_index: Path,
    layout_id: str,
    base_seed: int,
    run_root: Path,
) -> dict[str, Any]:
    layout_id = str(layout_id).upper()
    if layout_id not in ALLOWED_LAYOUTS:
        raise ContractError(f"layout {layout_id} is not train/inner-dev eligible")
    _reject_protected_text("run root", str(run_root))
    research = research_contract.validate(RESEARCH_MANIFEST, require_phase1_pass=True)
    blocks = [
        dict(row) for row in research.get("collection_blocks") or []
        if str(row.get("layout_id") or "").upper() == layout_id
        and int(row.get("base_seed", -1)) == int(base_seed)
    ]
    if {str(row.get("scenario_cell_id")) for row in blocks} != {"G0T1", "G1T1"}:
        raise ContractError("research manifest lacks the paired G0T1/G1T1 block")
    target_pair = _target_pair(target_index.resolve(), layout_id=layout_id, base_seed=base_seed)
    jobs = []
    output_dirs: set[str] = set()
    for block in sorted(blocks, key=lambda row: str(row["scenario_cell_id"])):
        owner = str(block["geometry_owner"])
        job_output = (run_root / str(block["collection_id"])).resolve()
        output_text = str(job_output)
        _reject_protected_text("job output", output_text)
        if output_text in output_dirs:
            raise ContractError("dispatch output directories are not isolated")
        output_dirs.add(output_text)
        jobs.append({
            "job_id": str(block["collection_id"]),
            "layout_id": layout_id,
            "layout_split_role": str(block["layout_split_role"]),
            "base_seed": int(base_seed),
            "scenario_cell_id": str(block["scenario_cell_id"]),
            "geometry_owner": owner,
            "runtime_overlay": "T1_F4_F5",
            "target_pairing": str(block["required_target_pairing"]),
            "inputs": dict(target_pair[owner]),
            "output_dir": output_text,
        })

    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "status": READY_STATUS,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "study_id": f"t32_c3_collection_pilot_{layout_id.lower()}_seed{base_seed}",
        "research_manifest": _binding(RESEARCH_MANIFEST),
        "research_payload_sha256": str(research.get("payload_sha256") or ""),
        "machine_contract": _binding(MACHINE_CONTRACT),
        "experiment_registry": _binding(REGISTRY),
        "c3_authorization": _binding(AUTHORIZATION),
        "target_pair": target_pair,
        "runtime": {
            "isaac_python": _binding(ISAAC_PYTHON),
            "e8g_runner": _binding(E8G_RUNNER),
            "e8g_controller_bridge": _binding(E8G_CONTROLLER_BRIDGE),
            "e8g_geometry_module": _binding(E8G_GEOMETRY_MODULE),
            "e8g_helper_module": _binding(E8G_HELPER_MODULE),
            "e8g_import_closure_smoke": _binding(E8G_IMPORT_CLOSURE_SMOKE),
            "e8g_hidden_target_schema_smoke": _binding(E8G_HIDDEN_TARGET_SCHEMA_SMOKE),
            "e8g_layout_aggregate_live_smoke_script": _binding(E8G_LAYOUT_AGGREGATE_LIVE_SMOKE_SCRIPT),
            "e8g_layout_aggregate_durable_smoke": _binding(E8G_LAYOUT_AGGREGATE_DURABLE_SMOKE),
            "candidate_discovery_runner": _binding(DISCOVERY_RUNNER),
            "forced_return_runner": _binding(FORCED_RUNNER),
        },
        "runtime_control_contract": {
            "low_level_controller": "phase0_velocity_limited_position_pd_v2",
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
        "checkpoints": {
            "c1b_warm_start": _binding(C1B_CHECKPOINT),
            "descriptor_cell_ranker": _binding(DESCRIPTOR_RANKER),
            "base_policy": _binding(BASE_POLICY),
            "e8g_gate": _binding(E8G_GATE),
        },
        "candidate_sampling": dict(research["closed_loop_candidate_sampling_contract"]),
        "factor_contract": dict(research["scenario_factor_contract"]),
        "budget": {
            "candidate_discovery_policy_updates": 120,
            "forced_return_policy_updates": 120,
            "steps_per_update": 80,
            "runtime_period_updates": 24,
            "runtime_min_age_updates": 0,
            "runtime_max_decisions": 3,
            "runtime_agent_cooldown_decisions": 2,
            "control_response_max_updates": 5,
            "maximum_parallel_isaac_processes": 2,
            "maximum_retries_per_row": 1,
            "maximum_forced_actions_per_decision": 4,
        },
        "return_contract": {
            "name": C3_RETURN_WEIGHT_CONTRACT,
            "weights": asdict(C3_RETURN_WEIGHTS),
            "qd_score_weight_must_be_zero": True,
            "duplicate_coverage_weight_must_be_zero": True,
        },
        "jobs": jobs,
        "execution_boundary": {
            "snapshot_clone": False,
            "replay_mode": "replay_from_episode_start_exact_public_state_and_candidate_set_gate",
            "formal_matched_state_oracle_claim": False,
            "formal_rl_claim": False,
            "formal_qd_claim": False,
            "validation64_allowed": False,
            "blind128_allowed": False,
        },
        "permissions": {
            "bounded_c3_paired_pilot": True,
            "full_c3_collection": False,
            "c3_training": False,
            "c4": False,
            "c5": False,
            "validation64": False,
            "blind128": False,
        },
        "execution": {
            "stage": "single_lane_candidate_discovery_first",
            "initial_parallel_isaac_processes": 1,
            "maximum_parallel_isaac_processes": 2,
            "preflight_allowed_output_artifacts": ["c3_candidate_discovery_plan.json"],
        },
        "prelaunch_review": {
            "completed": False,
            "operator_time_notice_given": False,
            "parameter_bridge_checked": False,
            "output_isolation_checked": False,
            "smoke_fields_read": False,
            "estimated_wall_clock_minutes": None,
            "estimate_basis": "pending command-only smoke and preflight",
            "reviewed_sources": [],
            "smoke_field_audit": {},
            "live_stage_smoke": {},
        },
    }
    payload["payload_sha256"] = _payload_sha256(payload)
    _atomic_write_new(output.resolve(), payload)
    return payload


def validate(path: Path) -> dict[str, Any]:
    manifest = _read(path.resolve())
    # City-only dispatches live in a separate builder so the historical L0 and
    # V10 schemas cannot acquire new semantics through a retrofit.
    if manifest.get("schema") == "md_qd_swarm_t32_city_only_c3_collection_dispatch_v1":
        import build_t32_city_only_c3_collection_dispatch as city_only

        return city_only.validate(path.resolve())
    if manifest.get("schema") == RECOVERY_SCHEMA:
        return _validate_rivermark_city_recovery(manifest)
    if manifest.get("schema") != SCHEMA or manifest.get("status") != READY_STATUS:
        raise ContractError("wrong C3 dispatch schema or status")
    unsigned = dict(manifest)
    stored = str(unsigned.pop("payload_sha256", ""))
    if stored != _payload_sha256(unsigned):
        raise ContractError("C3 dispatch payload hash is stale")
    for key, expected in (
        ("research_manifest", RESEARCH_MANIFEST),
        ("machine_contract", MACHINE_CONTRACT),
        ("experiment_registry", REGISTRY),
        ("c3_authorization", AUTHORIZATION),
    ):
        _validate_binding(dict(manifest.get(key) or {}), expected, key)
    research = research_contract.validate(RESEARCH_MANIFEST, require_phase1_pass=True)
    if str(manifest.get("research_payload_sha256") or "") != str(research.get("payload_sha256") or ""):
        raise ContractError("research payload binding is stale")
    for group, expected_paths in (
        ("runtime", {
            "isaac_python": ISAAC_PYTHON,
            "e8g_runner": E8G_RUNNER,
            "e8g_controller_bridge": E8G_CONTROLLER_BRIDGE,
            "e8g_geometry_module": E8G_GEOMETRY_MODULE,
            "e8g_helper_module": E8G_HELPER_MODULE,
            "e8g_import_closure_smoke": E8G_IMPORT_CLOSURE_SMOKE,
            "e8g_hidden_target_schema_smoke": E8G_HIDDEN_TARGET_SCHEMA_SMOKE,
            "e8g_layout_aggregate_live_smoke_script": E8G_LAYOUT_AGGREGATE_LIVE_SMOKE_SCRIPT,
            "e8g_layout_aggregate_durable_smoke": E8G_LAYOUT_AGGREGATE_DURABLE_SMOKE,
            "candidate_discovery_runner": DISCOVERY_RUNNER,
            "forced_return_runner": FORCED_RUNNER,
        }),
        ("checkpoints", {
            "c1b_warm_start": C1B_CHECKPOINT,
            "descriptor_cell_ranker": DESCRIPTOR_RANKER,
            "base_policy": BASE_POLICY,
            "e8g_gate": E8G_GATE,
        }),
    ):
        values = dict(manifest.get(group) or {})
        for key, expected in expected_paths.items():
            _validate_binding(dict(values.get(key) or {}), expected, f"{group}.{key}")
    expected_control = {
        "low_level_controller": "phase0_velocity_limited_position_pd_v2",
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
    }
    if _canonical(dict(manifest.get("runtime_control_contract") or {})) != _canonical(expected_control):
        raise ContractError("C3 runtime control contract is stale")
    import_smoke = _read(E8G_IMPORT_CLOSURE_SMOKE)
    import_hashes = dict(import_smoke.get("source_hashes") or {})
    if (
        import_smoke.get("schema") != "md_qd_swarm_t32_e8g_runtime_import_closure_smoke_v1"
        or import_smoke.get("gate_status") != "pass_e8g_runtime_import_closure"
        or import_smoke.get("passed") is not True
        or import_smoke.get("isaac_started") is not False
        or import_hashes.get("e8g_runner") != _sha(E8G_RUNNER)
        or import_hashes.get("geometry_module") != _sha(E8G_GEOMETRY_MODULE)
        or import_hashes.get("helper_module") != _sha(E8G_HELPER_MODULE)
    ):
        raise ContractError("E8g runtime import-closure smoke is missing, stale, or failed")
    hidden_schema_smoke = _read(E8G_HIDDEN_TARGET_SCHEMA_SMOKE)
    hidden_schema_hashes = dict(hidden_schema_smoke.get("source_hashes") or {})
    if (
        hidden_schema_smoke.get("schema") != "md_qd_swarm_t32_e8g_hidden_target_manifest_schema_smoke_v1"
        or hidden_schema_smoke.get("gate_status") != "pass_e8g_hidden_target_manifest_schema"
        or hidden_schema_smoke.get("passed") is not True
        or hidden_schema_smoke.get("isaac_started") is not False
        or hidden_schema_hashes.get("normalizer_module") != _sha(E8G_HELPER_MODULE)
    ):
        raise ContractError("E8g hidden-target schema smoke is missing, stale, or failed")
    durable_smoke = _read(E8G_LAYOUT_AGGREGATE_DURABLE_SMOKE)
    durable_live_binding = dict(durable_smoke.get("live_smoke") or {})
    if (
        durable_smoke.get("schema")
        != "md_qd_swarm_t32_e8g_layout_aggregate_durable_contract_smoke_v1"
        or durable_smoke.get("gate_status") != "pass_e8g_layout_aggregate_durable_contract"
        or durable_smoke.get("passed") is not True
        or durable_smoke.get("isaac_started") is not False
        or durable_smoke.get("primary_commit_before_close") is not True
        or durable_live_binding.get("path") != str(E8G_LAYOUT_AGGREGATE_LIVE_SMOKE_SCRIPT)
        or durable_live_binding.get("sha256") != _sha(E8G_LAYOUT_AGGREGATE_LIVE_SMOKE_SCRIPT)
    ):
        raise ContractError("E8g live-stage durable-output smoke is missing, stale, or failed")
    jobs = [dict(row) for row in manifest.get("jobs") or []]
    if len(jobs) != 2 or {row.get("scenario_cell_id") for row in jobs} != {"G0T1", "G1T1"}:
        raise ContractError("C3 pilot dispatch must contain one paired G0T1/G1T1 group")
    if any(str(row.get("layout_id")) not in ALLOWED_LAYOUTS for row in jobs):
        raise ContractError("C3 dispatch includes a protected layout")
    outputs = [str(row.get("output_dir") or "") for row in jobs]
    if len(set(outputs)) != len(outputs) or any(not value for value in outputs):
        raise ContractError("C3 dispatch outputs are missing or conflicting")
    for output in outputs:
        _reject_protected_text("job output", output)
    target_index = Path(str(dict(manifest.get("target_pair") or {}).get("index", {}).get("path") or ""))
    layout_id = str(jobs[0]["layout_id"])
    seed = int(jobs[0]["base_seed"])
    rebuilt = _target_pair(target_index, layout_id=layout_id, base_seed=seed)
    if _canonical(rebuilt) != _canonical(dict(manifest.get("target_pair") or {})):
        raise ContractError("target-pair dispatch binding is stale")
    sampling = dict(manifest.get("candidate_sampling") or {})
    if (
        int(sampling.get("k", -1)) != 4
        or sampling.get("include_heuristic_default") is not True
        or int(sampling.get("minimum_runtime_opportunity_candidates", -1)) != 2
        or int(sampling.get("minimum_hard_negative_candidates", -1)) != 1
        or sampling.get("teacher_score_sampling_allowed") is not False
    ):
        raise ContractError("C3 candidate sampling contract is stale")
    weights = dict(dict(manifest.get("return_contract") or {}).get("weights") or {})
    if float(weights.get("qd_score", -1)) != 0.0 or float(weights.get("duplicate_coverage", -1)) != 0.0:
        raise ContractError("C3 return contract gives QD/F6 nonzero weight")
    boundary = dict(manifest.get("execution_boundary") or {})
    if (
        boundary.get("snapshot_clone") is not False
        or boundary.get("formal_matched_state_oracle_claim") is not False
        or boundary.get("validation64_allowed") is not False
        or boundary.get("blind128_allowed") is not False
    ):
        raise ContractError("C3 dispatch overstates replay or protected-split permission")
    review = dict(manifest.get("prelaunch_review") or {})
    if review.get("completed") is True:
        raw_live_stage = dict(review.get("live_stage_smoke") or {})
        live_stage_path = Path(str(raw_live_stage.get("path") or "")).resolve()
        if not live_stage_path.is_file() or raw_live_stage.get("sha256") != _sha(live_stage_path):
            raise ContractError("prelaunch live-stage smoke binding is missing or stale")
        _validate_live_stage_smoke(live_stage_path, manifest)
    return manifest


def attach_prelaunch_review(
    path: Path,
    *,
    smoke_field_audit: Path,
    live_stage_smoke: Path,
    estimated_wall_clock_minutes: int,
    estimate_basis: str,
) -> dict[str, Any]:
    """Attach a one-time human/code review after a matching command-only smoke."""

    manifest = validate(path)
    review = dict(manifest.get("prelaunch_review") or {})
    if review.get("completed") is True:
        raise ContractError("prelaunch review is already immutable")
    if not 0 < int(estimated_wall_clock_minutes) <= 1440 or not str(estimate_basis).strip():
        raise ContractError("prelaunch review estimate is invalid")
    smoke_field_audit = smoke_field_audit.resolve()
    smoke = _read(smoke_field_audit)
    if (
        smoke.get("schema") != "md_qd_swarm_t32_long_budget_smoke_field_audit_v1"
        or smoke.get("gate_status") != "pass_long_budget_smoke_field_audit"
        or str(dict(smoke.get("job_manifest") or {}).get("payload_sha256") or "")
        != str(manifest.get("payload_sha256") or "")
    ):
        raise ContractError("smoke-field audit is missing, failed, or binds another payload")
    expected_entrypoint = DISCOVERY_RUNNER.resolve()
    entrypoint = dict(smoke.get("entrypoint") or {})
    if (
        Path(str(entrypoint.get("path") or "")).resolve() != expected_entrypoint
        or str(entrypoint.get("sha256") or "") != _sha(expected_entrypoint)
    ):
        raise ContractError("smoke-field audit does not bind the candidate discovery entrypoint")
    live_stage_binding = _validate_live_stage_smoke(live_stage_smoke.resolve(), manifest)
    reviewed = [
        _binding(path)
        for path in (
            E8G_RUNNER, E8G_CONTROLLER_BRIDGE, E8G_GEOMETRY_MODULE, E8G_HELPER_MODULE,
            E8G_LAYOUT_AGGREGATE_LIVE_SMOKE_SCRIPT,
            DISCOVERY_RUNNER, FORCED_RUNNER,
        )
    ]
    manifest["prelaunch_review"] = {
        "completed": True,
        "operator_time_notice_given": True,
        "parameter_bridge_checked": True,
        "output_isolation_checked": True,
        "smoke_fields_read": True,
        "estimated_wall_clock_minutes": int(estimated_wall_clock_minutes),
        "estimate_basis": str(estimate_basis),
        "reviewed_sources": reviewed,
        "smoke_field_audit": _binding(smoke_field_audit),
        "live_stage_smoke": live_stage_binding,
    }
    if str(manifest.get("payload_sha256") or "") != _payload_sha256(manifest):
        raise ContractError("prelaunch review altered immutable dispatch payload")
    _atomic_replace(path.resolve(), manifest)
    return validate(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build")
    build_parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    build_parser.add_argument("--target-index", type=Path, default=DEFAULT_TARGET_INDEX)
    build_parser.add_argument("--layout-id", default="L0")
    build_parser.add_argument("--base-seed", type=int, default=2026079400)
    build_parser.add_argument(
        "--run-root", type=Path,
        default=ROOT / "paper_notes" / "t32_c3_collection_pilot_l0_seed2026079400_20260713" / "runs",
    )
    recovery_parser = sub.add_parser("build-rivermark-city-recovery")
    recovery_parser.add_argument("--output", type=Path, required=True)
    recovery_parser.add_argument("--authorization", type=Path, default=RECOVERY_AUTHORIZATION)
    recovery_parser.add_argument("--target-audit", type=Path, required=True)
    recovery_parser.add_argument("--run-root", type=Path, required=True)
    validate_parser = sub.add_parser("validate")
    validate_parser.add_argument("--job-manifest", type=Path, required=True)
    review_parser = sub.add_parser("attach-prelaunch-review")
    review_parser.add_argument("--job-manifest", type=Path, required=True)
    review_parser.add_argument("--smoke-field-audit", type=Path, required=True)
    review_parser.add_argument("--live-stage-smoke", type=Path, required=True)
    review_parser.add_argument("--estimated-wall-clock-minutes", type=int, required=True)
    review_parser.add_argument("--estimate-basis", required=True)
    args = parser.parse_args()
    try:
        result = (
            build_rivermark_city_recovery(
                args.output,
                authorization_path=args.authorization.resolve(),
                target_audit=args.target_audit.resolve(),
                run_root=args.run_root.resolve(),
            )
            if args.command == "build-rivermark-city-recovery"
            else build(
                args.output,
                target_index=args.target_index.resolve(),
                layout_id=args.layout_id,
                base_seed=args.base_seed,
                run_root=args.run_root.resolve(),
            )
            if args.command == "build"
            else validate(args.job_manifest)
            if args.command == "validate"
            else attach_prelaunch_review(
                args.job_manifest,
                smoke_field_audit=args.smoke_field_audit,
                live_stage_smoke=args.live_stage_smoke,
                estimated_wall_clock_minutes=args.estimated_wall_clock_minutes,
                estimate_basis=args.estimate_basis,
            )
        )
    except ContractError as exc:
        parser.error(str(exc))
    print(json.dumps({
        "schema": result.get("schema"),
        "status": result.get("status"),
        "job_count": len(result.get("jobs") or []),
        "payload_sha256": result.get("payload_sha256"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
