"""Register and audit the bounded Phase-1 Rivermark target-live guard.

The manifest binds the final USD, target-private G0/G1 construction artifacts,
and the frozen route/visibility rules.  It is deliberately a scene-feasibility
study: it cannot authorize C3/C4, validation64, blind128, or a method claim.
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
LAYOUT_ROOT = ROOT / "paper_notes" / "t32_rivermark_layout_family_20260712" / "layouts"
DEFAULT_PAIR_INDEX = (
    ROOT
    / "paper_notes"
    / "t32_rivermark_layout_target_pair_smoke_20260712"
    / "phase1_command_smoke"
    / "target_pair_smoke_index.json"
)
DEFAULT_OUTPUT = (
    ROOT / "paper_notes" / "t32_rivermark_layout_live_target_guard_phase1_20260712"
)
RUNNER = ROOT / "scripts" / "run_t32_rivermark_layout_live_target_guard.py"
STATIC_BATCH_DISPATCH_RUNNER = ROOT / "scripts" / "run_t32_phase0_static_guard_batch.ps1"
PHYSICAL_RUNNER = ROOT / "scripts" / "run_t32_rivermark_layout_live_flight_guard.py"
TRACE_REPLAY_RUNNER = ROOT / "scripts" / "run_t32_rivermark_layout_physical_trace_replay.py"
PHYSICAL_DISPATCH_RUNNER = ROOT / "scripts" / "run_t32_rivermark_layout_physical_guard_dispatch.ps1"
PHYSICAL_FINALIZER = ROOT / "scripts" / "finalize_t32_rivermark_layout_physical_execution.py"
MANIFEST_BUILDER = Path(__file__).resolve()
MACHINE_CONTRACT = PLAN / "T32_MACHINE_CONTRACT_2026-07-11.json"
SCHEMA = "md_qd_swarm_t32_rivermark_layout_live_target_guard_job_manifest_v1"
RESULT_SCHEMA = "md_qd_swarm_t32_rivermark_layout_live_target_guard_result_v1"
INNER_DEV_ROLE_ALIASES = {"inner_dev", "inner-dev", "innerdev", "map_disjoint_inner_dev"}
CORE_LAYOUT_IDS = ("L0", "L3", "L4")
TRAIN_EXTENSION_LAYOUT_IDS = ("L1", "L2")
REQUIRED_EXTENSION_LAYOUT_IDS = ("L1", "L2", "L5")


class ManifestError(ValueError):
    """Raised when an immutable Phase-1 input is absent or inconsistent."""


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


def _static_contract_sha256(manifest: dict[str, Any]) -> str:
    """Hash only the inputs that determine a static geometry/render result."""

    excluded = {"created_utc", "physical_execution", "prelaunch_review", "payload_sha256", "static_contract_sha256"}
    return _canonical_sha256({key: value for key, value in manifest.items() if key not in excluded})


def _payload_sha256(manifest: dict[str, Any]) -> str:
    """Hash the executable payload, excluding the post-smoke dispatch record.

    A dispatch review records a smoke artifact that is itself bound to this
    payload. Including that review in the payload would create an impossible
    manifest -> smoke -> review -> manifest hash cycle.
    """

    excluded = {"payload_sha256", "prelaunch_review"}
    return _canonical_sha256({key: value for key, value in manifest.items() if key not in excluded})


def _read(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ManifestError(f"expected JSON object: {path}")
    return value


def _write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as handle:
        handle.write(json.dumps(value, indent=2, sort_keys=True) + "\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def _write_new(path: Path, value: dict[str, Any]) -> None:
    if path.exists():
        raise ManifestError(f"refusing to overwrite existing Phase-1 manifest: {path}")
    _write(path, value)


def _resolve(text: str | Path) -> Path:
    path = Path(text)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _binding(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise ManifestError(f"missing bound file: {path}")
    return {"path": str(path), "sha256": _sha256(path)}


def _scene_path(layout_id: str) -> Path:
    title = f"hi_fi_search_rescue_rivermark_layout_{layout_id.lower()}"
    return ROOT / "isaaclab_high_fidelity_scenes" / title / f"{title}.usda"


def _canonical_layout_role(role: Any) -> str:
    value = str(role or "")
    if value == "train":
        return "train"
    if value in INNER_DEV_ROLE_ALIASES:
        return "inner_dev"
    raise ManifestError(f"Phase-1 layout role is not train/inner-dev: {value}")


def _stage_audit_path(layout_id: str) -> Path:
    return ROOT / "paper_notes" / "t32_rivermark_layout_family_20260712" / f"{layout_id}_final_stage_collision_bounds_audit.json"


def _source_path(index_path: Path, path_text: str) -> Path:
    candidate = Path(path_text)
    if candidate.is_absolute():
        return candidate.resolve()
    return (ROOT / candidate).resolve()


def _assert_target_triplet(
    *,
    layout: dict[str, Any],
    geometry_owner: str,
    group: dict[str, Any],
) -> dict[str, Any]:
    public_path = _source_path(Path(), str(group.get("public_manifest") or ""))
    hidden_path = _source_path(Path(), str(group.get("hidden_manifest") or ""))
    audit_path = _source_path(Path(), str(group.get("audit_manifest") or ""))
    for label, path, expected_hash in (
        ("public", public_path, str(group.get("public_manifest_sha256") or "")),
        ("hidden", hidden_path, str(group.get("hidden_manifest_sha256") or "")),
        ("audit", audit_path, str(group.get("audit_manifest_sha256") or "")),
    ):
        if not path.is_file() or _sha256(path) != expected_hash:
            raise ManifestError(f"{layout['layout_id']} {geometry_owner}: stale or missing {label} target manifest")
    public, hidden, audit = _read(public_path), _read(hidden_path), _read(audit_path)
    layout_id = str(layout.get("layout_id"))
    layout_hash = str(layout.get("layout_hash"))
    for label, payload in (("public", public), ("hidden", hidden), ("audit", audit)):
        if str(payload.get("layout_id")) != layout_id or str(payload.get("layout_hash")) != layout_hash:
            raise ManifestError(f"{layout_id} {geometry_owner}: {label} manifest layout binding differs")
        if str(payload.get("geometry_owner")) != geometry_owner:
            raise ManifestError(f"{layout_id} {geometry_owner}: {label} manifest geometry owner differs")
    if int(public.get("target_count", 0)) != 32 or public.get("target_coordinates_present") is not False:
        raise ManifestError(f"{layout_id} {geometry_owner}: public manifest leaks or has wrong target count")
    if public.get("policy_loadable") is not True or hidden.get("policy_loadable") is not False:
        raise ManifestError(f"{layout_id} {geometry_owner}: public/hidden policy permissions are invalid")
    if hidden.get("audit_only") is not True or len(list(hidden.get("targets") or [])) != 32:
        raise ManifestError(f"{layout_id} {geometry_owner}: hidden target contract is invalid")
    legality = dict(audit.get("legality") or {})
    required_legality = {
        "all_target_ids_unique",
        "all_approach_points_clear",
        "all_targets_have_approach",
        "all_canonical_aabb_routes_clear",
        "all_approach_target_los_clear",
    }
    if set(legality) != required_legality or not all(legality.values()):
        raise ManifestError(f"{layout_id} {geometry_owner}: static target legality is incomplete or failed")
    return {
        "public_manifest": _binding(public_path),
        "hidden_manifest_evaluator_only": _binding(hidden_path),
        "audit_manifest": _binding(audit_path),
        "base_seed": int(public.get("base_seed")),
        "target_count": 32,
    }


def _scope_for_layouts(layout_ids: tuple[str, ...]) -> tuple[str, str]:
    if layout_ids == CORE_LAYOUT_IDS:
        return (
            "phase1_core_l0_l3_l4_scene_feasibility_only",
            "t32_plan19_phase1_layout_target_live_guard_20260712",
        )
    if layout_ids == TRAIN_EXTENSION_LAYOUT_IDS:
        return (
            "phase1_train_extension_l1_l2_scene_feasibility_only",
            "t32_plan19_phase1_train_extension_live_guard_20260712",
        )
    if layout_ids == REQUIRED_EXTENSION_LAYOUT_IDS:
        return (
            "phase0_required_l1_l2_l5_scene_feasibility_only",
            "t32_phase0_required_layouts_live_guard_20260712",
        )
    raise ManifestError("Phase-0 layout scope must be exactly L0/L3/L4, legacy L1/L2, or required L1/L2/L5")


def build(pair_index_path: Path, output_path: Path, layout_ids: tuple[str, ...]) -> dict[str, Any]:
    if not RUNNER.is_file():
        raise ManifestError(f"Phase-1 runner is absent: {RUNNER}")
    if not STATIC_BATCH_DISPATCH_RUNNER.is_file():
        raise ManifestError(f"Phase-0 static batch dispatcher is absent: {STATIC_BATCH_DISPATCH_RUNNER}")
    if not PHYSICAL_RUNNER.is_file():
        raise ManifestError(f"Phase-1 physical runner is absent: {PHYSICAL_RUNNER}")
    if not TRACE_REPLAY_RUNNER.is_file():
        raise ManifestError(f"Phase-1 trace replay runner is absent: {TRACE_REPLAY_RUNNER}")
    if not PHYSICAL_DISPATCH_RUNNER.is_file():
        raise ManifestError(f"Phase-1 physical dispatch runner is absent: {PHYSICAL_DISPATCH_RUNNER}")
    if not PHYSICAL_FINALIZER.is_file():
        raise ManifestError(f"Phase-1 physical finalizer is absent: {PHYSICAL_FINALIZER}")
    index = _read(pair_index_path)
    if str(index.get("schema")) != "md_qd_swarm_t32_rivermark_layout_target_pair_smoke_v1":
        raise ManifestError("target-pair artifact has unexpected schema")
    if str(index.get("gate_status")) != "pass_layout_local_g0_g1_target_pair_construction":
        raise ManifestError("target-pair construction did not pass")
    scope, study_id = _scope_for_layouts(layout_ids)
    expected_layouts = set(layout_ids)
    rows = [dict(row) for row in list(index.get("layouts") or [])]
    rows_by_layout = {str(row.get("layout_id")): row for row in rows}
    if len(rows_by_layout) != len(rows) or not expected_layouts.issubset(rows_by_layout):
        raise ManifestError("target-pair index does not contain every requested Phase-1 layout")
    selected_rows = [rows_by_layout[layout_id] for layout_id in layout_ids]
    jobs: list[dict[str, Any]] = []
    for row in selected_rows:
        layout_id = str(row["layout_id"])
        layout_path = LAYOUT_ROOT / f"{layout_id}.json"
        layout = _read(layout_path)
        if str(layout.get("layout_hash")) != str(row.get("layout_hash")):
            raise ManifestError(f"{layout_id}: pair index layout hash is stale")
        canonical_role = _canonical_layout_role(layout.get("split_role"))
        scene_path, audit_path = _scene_path(layout_id), _stage_audit_path(layout_id)
        audit = _read(audit_path)
        if (
            str(audit.get("gate_status")) != "pass_final_stage_geometry_bounds_live_guard_pending"
            or audit.get("final_stage_bounds_extracted") is not True
            or list(audit.get("errors") or [])
        ):
            raise ManifestError(f"{layout_id}: final-stage collision audit did not pass")
        for geometry_owner in ("G0", "G1"):
            target = _assert_target_triplet(layout=layout, geometry_owner=geometry_owner, group=dict(row[geometry_owner]))
            jobs.append(
                {
                    "job_id": f"phase1_{layout_id.lower()}_{geometry_owner.lower()}_seed{target['base_seed']}",
                    "layout_id": layout_id,
                    "layout_split_role": canonical_role,
                    "layout_split_role_source": str(layout["split_role"]),
                    "geometry_owner": geometry_owner,
                    "scenario_cells": [f"{geometry_owner}T0", f"{geometry_owner}T1"],
                    "runtime_overlay_applied": False,
                    "layout": _binding(layout_path),
                    "scene_usda": _binding(scene_path),
                    "final_stage_audit": _binding(audit_path),
                    "target": target,
                    "output_dir": str(output_path.parent / "jobs" / f"{layout_id.lower()}_{geometry_owner.lower()}_seed{target['base_seed']}"),
                }
            )
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "study_id": study_id,
        "scope": scope,
        "artifact_root": str(output_path.parent.resolve()),
        "manifest_builder": _binding(MANIFEST_BUILDER),
        "target_pair_index": _binding(pair_index_path),
        "machine_contract": _binding(MACHINE_CONTRACT),
        "runner": _binding(RUNNER),
        "static_batch_dispatch_runner": _binding(STATIC_BATCH_DISPATCH_RUNNER),
        "physical_execution": {
            "runner": _binding(PHYSICAL_RUNNER),
            "dispatch_runner": _binding(PHYSICAL_DISPATCH_RUNNER),
            "finalizer": _binding(PHYSICAL_FINALIZER),
            "trace_replay_runner": _binding(TRACE_REPLAY_RUNNER),
            "controller": "deterministic_position_pd_not_learned",
            "representative_route_selection": "sha256(job_id) modulo 32 unless explicitly requested",
            "record_every_physics_step": True,
            "agent_clearance_radius_m": 0.75,
            "hard_contact_threshold_n": 0.20,
            "physics_dt_s": 0.01,
            "max_steps_per_segment": 3000,
            "waypoint_tolerance_m": 1.00,
            "waypoint_stable_steps": 20,
            "video": {
                "width": 640,
                "height": 360,
                "frame_count": 16,
                "fps": 12,
                "warmup_frames": 1,
                "rt_subframes": 1,
            },
            "required_outputs": [
                "physical_live_flight_trace.json",
                "physical_route_trace_replay.mp4",
                "three_nonblank_physical_trace_keyframes",
            ],
            "claim_boundary": "A deterministic CF2X scene-feasibility route guard, not learned flight or RL/QD evidence.",
            # Replay is a new render budget. Its outputs must not share the
            # static/physics input directories or overwrite their artifacts.
            "replay_output_dirs": {
                str(job["job_id"]): str(output_path.parent / "trace_replay_runs" / str(job["job_id"]))
                for job in jobs
            },
        },
        "execution": {
            "maximum_parallel_isaac_processes": 3,
            "maximum_retries_per_row": 1,
            "agent_clearance_radius_m": 0.75,
            "expected_job_count": len(jobs),
            "expected_target_block_count": len(jobs),
        },
        "jobs": jobs,
        "permissions": {
            "phase1_scene_feasibility": True,
            "c3_data_collection": False,
            "c3_training": False,
            "c4": False,
            "c5": False,
            "validation64": False,
            "blind128": False,
            "paper_method_claim": False,
        },
        "prelaunch_review": {
            "operator_time_notice_given": False,
            "parameter_bridge_checked": False,
            "output_isolation_checked": False,
            "smoke_fields_read": False,
            "estimated_wall_clock_minutes": None,
            "estimate_basis": "",
            "reviewed_sources": [],
            "smoke_field_audit": {},
        },
        "claim_boundary": (
            "A guard can establish final-stage target geometry, rendered visibility, and route-envelope evidence. "
            "A physical contact/trajectory/video pass additionally requires a layout-bound live flight executor; "
            "static CF2X scene references must not be treated as that executor."
        ),
    }
    payload["static_contract_sha256"] = _static_contract_sha256(payload)
    payload["payload_sha256"] = _payload_sha256(payload)
    _write_new(output_path, payload)
    return payload


def validate(path: Path) -> dict[str, Any]:
    manifest = _read(path)
    if str(manifest.get("schema")) != SCHEMA:
        raise ManifestError("wrong Phase-1 target guard manifest schema")
    recorded_hash = str(manifest.get("payload_sha256", ""))
    if not recorded_hash or recorded_hash != _payload_sha256(manifest):
        raise ManifestError("target-guard JobManifest payload hash is stale")
    if str(manifest.get("static_contract_sha256") or "") != _static_contract_sha256(manifest):
        raise ManifestError("target-guard static-contract hash is stale")
    if bool(dict(manifest.get("permissions") or {}).get("validation64")) or bool(
        dict(manifest.get("permissions") or {}).get("blind128")
    ):
        raise ManifestError("Phase-1 target guard may not access validation64/blind128")
    physical = dict(manifest.get("physical_execution") or {})
    physical_runner = dict(physical.get("runner") or {})
    physical_path = Path(str(physical_runner.get("path") or ""))
    dispatch_runner = dict(physical.get("dispatch_runner") or {})
    dispatch_path = Path(str(dispatch_runner.get("path") or ""))
    finalizer_runner = dict(physical.get("finalizer") or {})
    finalizer_path = Path(str(finalizer_runner.get("path") or ""))
    replay_runner = dict(physical.get("trace_replay_runner") or {})
    replay_path = Path(str(replay_runner.get("path") or ""))
    if (
        not physical_path.is_file()
        or str(physical_runner.get("sha256") or "") != _sha256(physical_path)
        or not dispatch_path.is_file()
        or str(dispatch_runner.get("sha256") or "") != _sha256(dispatch_path)
        or not finalizer_path.is_file()
        or str(finalizer_runner.get("sha256") or "") != _sha256(finalizer_path)
        or not replay_path.is_file()
        or str(replay_runner.get("sha256") or "") != _sha256(replay_path)
        or str(physical.get("controller")) != "deterministic_position_pd_not_learned"
        or float(physical.get("agent_clearance_radius_m", 0.0)) != 0.75
        or float(physical.get("hard_contact_threshold_n", 0.0)) != 0.20
        or float(physical.get("physics_dt_s", 0.0)) != 0.01
        or int(physical.get("max_steps_per_segment", 0)) != 3000
        or float(physical.get("waypoint_tolerance_m", 0.0)) != 1.00
        or int(physical.get("waypoint_stable_steps", 0)) != 20
        or dict(physical.get("video") or {})
        != {"width": 640, "height": 360, "frame_count": 16, "fps": 12, "warmup_frames": 1, "rt_subframes": 1}
        or physical.get("record_every_physics_step") is not True
    ):
        raise ManifestError("Phase-1 physical execution contract is absent or stale")
    scope = str(manifest.get("scope") or "")
    if scope == "phase0_required_l1_l2_l5_scene_feasibility_only":
        if dict(manifest.get("manifest_builder") or {}) != _binding(MANIFEST_BUILDER):
            raise ManifestError("required-layout JobManifest builder source binding is absent or stale")
        if dict(manifest.get("static_batch_dispatch_runner") or {}) != _binding(STATIC_BATCH_DISPATCH_RUNNER):
            raise ManifestError("required-layout static batch dispatcher binding is absent or stale")
    expected_layout_ids = (
        CORE_LAYOUT_IDS
        if scope == "phase1_core_l0_l3_l4_scene_feasibility_only"
        else TRAIN_EXTENSION_LAYOUT_IDS
        if scope == "phase1_train_extension_l1_l2_scene_feasibility_only"
        else REQUIRED_EXTENSION_LAYOUT_IDS
        if scope == "phase0_required_l1_l2_l5_scene_feasibility_only"
        else ()
    )
    if not expected_layout_ids:
        raise ManifestError("Phase-1 JobManifest has an unsupported layout scope")
    expected_study_id = (
        "t32_plan19_phase1_layout_target_live_guard_20260712"
        if expected_layout_ids == CORE_LAYOUT_IDS
        else "t32_plan19_phase1_train_extension_live_guard_20260712"
        if expected_layout_ids == TRAIN_EXTENSION_LAYOUT_IDS
        else "t32_phase0_required_layouts_live_guard_20260712"
    )
    if str(manifest.get("study_id") or "") != expected_study_id:
        raise ManifestError("Phase-1 JobManifest study id does not match its layout scope")
    artifact_root = Path(str(manifest.get("artifact_root") or "")).resolve()
    approved_root = (ROOT / "paper_notes").resolve()
    if not str(artifact_root).startswith(str(approved_root)):
        raise ManifestError("Phase-1 artifact root is outside the approved paper_notes tree")
    execution = dict(manifest.get("execution") or {})
    jobs = list(manifest.get("jobs") or [])
    expected_job_count = 2 * len(expected_layout_ids)
    if int(execution.get("expected_job_count", 0)) != expected_job_count or len(jobs) != expected_job_count:
        raise ManifestError("Phase-1 target-block count does not match its frozen layout scope")
    observed_layouts = {str(job.get("layout_id")) for job in jobs}
    if observed_layouts != set(expected_layout_ids):
        raise ManifestError("Phase-1 contains a layout outside its frozen scope")
    replay_outputs = dict(physical.get("replay_output_dirs") or {})
    if set(replay_outputs) != {str(job.get("job_id")) for job in jobs}:
        raise ManifestError("Phase-1 replay output mapping does not cover exactly the manifest jobs")
    for job_id, raw_output in replay_outputs.items():
        replay_output = Path(str(raw_output)).resolve()
        if not str(replay_output).startswith(str(artifact_root / "trace_replay_runs")):
            raise ManifestError(f"Phase-1 replay output is outside the approved paper_notes root: {job_id}")
    for job in jobs:
        if str(job.get("layout_split_role")) not in {"train", "inner_dev"}:
            raise ManifestError("Phase-1 JobManifest leaks a held-out layout")
        if str(job.get("geometry_owner")) not in {"G0", "G1"}:
            raise ManifestError("invalid geometry owner")
        output_dir = Path(str(job.get("output_dir") or "")).resolve()
        if not str(output_dir).startswith(str(artifact_root / "jobs")):
            raise ManifestError("Phase-1 job output is outside its isolated artifact root")
        for key in ("layout", "scene_usda", "final_stage_audit"):
            binding = dict(job.get(key) or {})
            bound = Path(str(binding.get("path") or ""))
            if not bound.is_file() or str(binding.get("sha256")) != _sha256(bound):
                raise ManifestError(f"job {job.get('job_id')}: stale {key} binding")
        target = dict(job.get("target") or {})
        if int(target.get("target_count", 0)) != 32:
            raise ManifestError("target count differs from 32")
        for key in ("public_manifest", "hidden_manifest_evaluator_only", "audit_manifest"):
            binding = dict(target.get(key) or {})
            bound = Path(str(binding.get("path") or ""))
            if not bound.is_file() or str(binding.get("sha256")) != _sha256(bound):
                raise ManifestError(f"job {job.get('job_id')}: stale {key} binding")
    return manifest


def summarize(manifest_path: Path, output_path: Path) -> dict[str, Any]:
    manifest = validate(manifest_path)
    rows: list[dict[str, Any]] = []
    physical_rows: list[dict[str, Any]] = []
    missing_static: list[str] = []
    missing_physical: list[str] = []
    replay_outputs = dict(dict(manifest.get("physical_execution") or {}).get("replay_output_dirs") or {})
    for job in list(manifest["jobs"]):
        result_path = Path(str(job["output_dir"])) / "target_live_guard_result.json"
        if not result_path.is_file():
            missing_static.append(str(result_path))
        else:
            rows.append(_read(result_path))
        physical_path = Path(str(replay_outputs[str(job["job_id"])])) / "physical_live_flight_guard_result.json"
        if not physical_path.is_file():
            missing_physical.append(str(physical_path))
        else:
            physical_rows.append(_read(physical_path))
    manifest_hash = _sha256(manifest_path)
    static_contract_hash = str(manifest["static_contract_sha256"])
    stage_render_pass = len(rows) == len(manifest["jobs"]) and all(
        str(row.get("gate_status")) == "pass_final_stage_target_geometry_render_guard_contact_pending"
        and str(row.get("static_contract_sha256") or "") == static_contract_hash
        for row in rows
    )
    physical_flight_pass = (
        stage_render_pass
        and len(physical_rows) == len(manifest["jobs"])
        and all(
            str(row.get("schema")) == "md_qd_swarm_t32_rivermark_layout_live_flight_guard_result_v1"
            and str(row.get("gate_status")) == "pass_phase1_physical_layout_flight_guard"
            and bool(row.get("physical_contact_trajectory_video_guard_passed"))
            and str(dict(row.get("job_manifest") or {}).get("sha256") or "") == manifest_hash
            and str(row.get("static_contract_sha256") or "") == static_contract_hash
            for row in physical_rows
        )
    )
    physical_failed = any(
        str(row.get("gate_status")) == "fail_phase1_physical_layout_flight_guard"
        for row in physical_rows
    )
    payload = {
        "schema": "md_qd_swarm_t32_rivermark_layout_live_target_guard_summary_v1",
        "job_manifest": _binding(manifest_path),
        "expected_job_count": len(manifest["jobs"]),
        "completed_job_count": len(rows),
        "missing_static_results": missing_static,
        "missing_physical_results": missing_physical,
        "jobs": rows,
        "physical_jobs": physical_rows,
        "final_stage_target_geometry_render_passed": stage_render_pass,
        "physical_contact_trajectory_video_guard_passed": physical_flight_pass,
        "gate_status": (
            "pass_phase1_layout_target_live_guard"
            if physical_flight_pass
            else "fail_phase1_physical_layout_flight_guard"
            if physical_failed
            else "blocked_phase1_physical_execution_pending"
            if stage_render_pass
            else "fail_or_incomplete_phase1_layout_target_guard"
        ),
        "claim_boundary": (
            "Final-stage geometry/render evidence is not a physical flight/contact/video pass. "
            "No C3 collection or training is allowed from this summary unless every manifest-bound physical guard is true."
        ),
    }
    _write(output_path, payload)
    return payload


def attach_prelaunch_review(
    manifest_path: Path,
    smoke_field_audit_paths: list[Path],
    estimated_wall_clock_minutes: float,
    estimate_basis: str,
) -> dict[str, Any]:
    """Attach a post-smoke review without changing the frozen payload hash."""

    if manifest_path.parent.name != "dispatch_manifests":
        raise ManifestError("prelaunch review must target a new job-scoped dispatch manifest snapshot, never the mutable primary manifest")
    manifest = validate(manifest_path)
    if estimated_wall_clock_minutes <= 0 or not estimate_basis.strip():
        raise ManifestError("prelaunch review requires a positive estimate and a nonempty estimate basis")
    if not smoke_field_audit_paths:
        raise ManifestError("prelaunch review requires at least one smoke-field audit")
    smoke_audits: list[dict[str, Any]] = []
    for smoke_field_audit_path in smoke_field_audit_paths:
        smoke_audit = _read(smoke_field_audit_path)
        if str(smoke_audit.get("gate_status")) != "pass_long_budget_smoke_field_audit":
            raise ManifestError(f"cannot attach a failing smoke-field audit: {smoke_field_audit_path}")
        if str(dict(smoke_audit.get("job_manifest") or {}).get("payload_sha256") or "") != str(manifest["payload_sha256"]):
            raise ManifestError(f"smoke-field audit is bound to another executable payload: {smoke_field_audit_path}")
        smoke_audits.append(_binding(smoke_field_audit_path))
    reviewed_sources: list[dict[str, str]] = []
    source_bindings = [
        dict(manifest["runner"]),
        dict(manifest["physical_execution"]["runner"]),
        dict(manifest["physical_execution"]["dispatch_runner"]),
        dict(manifest["physical_execution"]["finalizer"]),
        dict(manifest["physical_execution"]["trace_replay_runner"]),
    ]
    if manifest.get("manifest_builder"):
        source_bindings.append(dict(manifest["manifest_builder"]))
    if manifest.get("static_batch_dispatch_runner"):
        source_bindings.append(dict(manifest["static_batch_dispatch_runner"]))
    for binding in source_bindings:
        if binding not in reviewed_sources:
            reviewed_sources.append(binding)
    manifest["prelaunch_review"] = {
        "operator_time_notice_given": True,
        "parameter_bridge_checked": True,
        "output_isolation_checked": True,
        "smoke_fields_read": True,
        "estimated_wall_clock_minutes": float(estimated_wall_clock_minutes),
        "estimate_basis": estimate_basis.strip(),
        "reviewed_sources": reviewed_sources,
        "smoke_field_audit": smoke_audits[0],
        "smoke_field_audits": smoke_audits,
    }
    if str(manifest["payload_sha256"]) != _payload_sha256(manifest):
        raise ManifestError("attaching prelaunch review unexpectedly changed the executable payload")
    _write(manifest_path, manifest)
    return manifest


def freeze_dispatch_manifest(manifest_path: Path, output_path: Path) -> dict[str, Any]:
    """Create a once-writable job-scoped manifest before prelaunch review."""

    manifest = validate(manifest_path)
    output_path = output_path.resolve()
    if output_path.exists():
        raise ManifestError(f"dispatch manifest snapshot already exists: {output_path}")
    _write(output_path, manifest)
    return {
        "schema": "md_qd_swarm_t32_rivermark_dispatch_manifest_freeze_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_manifest": _binding(manifest_path),
        "dispatch_manifest": _binding(output_path),
        "payload_sha256": str(manifest["payload_sha256"]),
        "static_contract_sha256": str(manifest["static_contract_sha256"]),
        "gate_status": "pass_phase1_dispatch_manifest_frozen",
        "claim_boundary": "Manifest snapshot only; it neither executes Isaac physics nor establishes scene or method evidence.",
    }


def refresh_replay_runner_binding(manifest_path: Path) -> dict[str, Any]:
    """Refresh only a snapshot's replay source binding after replay-only code changes."""

    if manifest_path.name == "target_live_guard_job_manifest.json":
        raise ManifestError("replay source refresh must target a dispatch manifest snapshot, never the primary manifest")
    manifest = _read(manifest_path)
    if str(manifest.get("schema")) != SCHEMA:
        raise ManifestError("wrong Phase-1 target guard manifest schema")
    if str(manifest.get("static_contract_sha256") or "") != _static_contract_sha256(manifest):
        raise ManifestError("dispatch manifest static contract is stale")
    physical = dict(manifest.get("physical_execution") or {})
    required = (
        ("runner", PHYSICAL_RUNNER),
        ("dispatch_runner", PHYSICAL_DISPATCH_RUNNER),
        ("finalizer", PHYSICAL_FINALIZER),
    )
    for key, path in required:
        recorded = dict(physical.get(key) or {})
        if recorded != _binding(path):
            raise ManifestError(f"cannot refresh replay source because physical {key} binding is stale")
    if dict(manifest.get("runner") or {}) != _binding(RUNNER):
        raise ManifestError("cannot refresh replay source because static runner binding is stale")
    physical["trace_replay_runner"] = _binding(TRACE_REPLAY_RUNNER)
    manifest["physical_execution"] = physical
    manifest["payload_sha256"] = _payload_sha256(manifest)
    _write(manifest_path, manifest)
    return {
        "schema": "md_qd_swarm_t32_rivermark_replay_runner_binding_refresh_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dispatch_manifest": _binding(manifest_path),
        "payload_sha256": str(manifest["payload_sha256"]),
        "trace_replay_runner": dict(physical["trace_replay_runner"]),
        "gate_status": "pass_phase1_replay_runner_binding_refreshed",
        "claim_boundary": "Replay source binding refresh only; no Isaac render, physical execution, or method result is produced.",
    }


def summarize_physical_execution(manifest_path: Path, output_path: Path) -> dict[str, Any]:
    """Summarize physical execution separately from the mandatory video replay."""

    manifest = validate(manifest_path)
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    static_contract = str(manifest["static_contract_sha256"])
    for job_raw in list(manifest["jobs"]):
        job = dict(job_raw)
        job_id = str(job["job_id"])
        output_dir = Path(str(job["output_dir"]))
        static_path = output_dir / "target_live_guard_result.json"
        execution_path = output_dir / "physical_live_flight_execution_result.json"
        row_errors: list[str] = []
        static: dict[str, Any] = {}
        execution: dict[str, Any] = {}
        if not static_path.is_file():
            row_errors.append("static guard result is missing")
        else:
            static = _read(static_path)
            if (
                str(static.get("gate_status")) != "pass_final_stage_target_geometry_render_guard_contact_pending"
                or str(static.get("job_id")) != job_id
                or str(static.get("static_contract_sha256") or "") != static_contract
            ):
                row_errors.append("static guard is not current and passing")
        if not execution_path.is_file():
            row_errors.append("physical execution result is missing")
        else:
            execution = _read(execution_path)
            checks = dict(execution.get("checks") or {})
            trace_binding = dict(execution.get("trace") or {})
            trace_path = Path(str(trace_binding.get("path") or ""))
            trace_current = trace_path.is_file() and str(trace_binding.get("sha256") or "") == _sha256(trace_path)
            if (
                str(execution.get("schema")) != "md_qd_swarm_t32_rivermark_layout_live_flight_execution_result_v1"
                or str(execution.get("gate_status")) != "pass_phase1_physical_execution_guard_video_pending"
                or execution.get("physical_execution_guard_passed") is not True
                or str(execution.get("job_id")) != job_id
                or str(execution.get("layout_id")) != str(job["layout_id"])
                or str(execution.get("geometry_owner")) != str(job["geometry_owner"])
                or str(execution.get("static_contract_sha256") or "") != static_contract
                or not checks
                or not all(value is True for value in checks.values())
                or not trace_current
            ):
                row_errors.append("physical execution result is stale, incomplete, or non-passing")
        checkpoint_path = output_dir / "physical_live_flight_completion_checkpoint.json"
        finalization_path = output_dir / "physical_execution_finalization_audit.json"
        durable = checkpoint_path.is_file() and finalization_path.is_file()
        if durable:
            finalization = _read(finalization_path)
            if str(finalization.get("gate_status")) != "pass_physical_execution_checkpoint_finalization":
                row_errors.append("durable execution finalization is non-passing")
        rows.append({
            "job_id": job_id,
            "layout_id": str(job["layout_id"]),
            "geometry_owner": str(job["geometry_owner"]),
            "static_guard_result": _binding(static_path) if static_path.is_file() else {"path": str(static_path)},
            "physical_execution_result": _binding(execution_path) if execution_path.is_file() else {"path": str(execution_path)},
            "durability_class": "durable_checkpoint_finalized" if durable else "legacy_execution_pre_durable_checkpoint",
            "execution_passed": not row_errors,
            "errors": row_errors,
            "replay_status": "pending_fresh_process_replay",
        })
        errors.extend(f"{job_id}: {error}" for error in row_errors)
    passed = not errors and len(rows) == len(list(manifest["jobs"]))
    payload = {
        "schema": "md_qd_swarm_t32_rivermark_physical_execution_summary_v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "job_manifest": _binding(manifest_path),
        "job_manifest_payload_sha256": str(manifest["payload_sha256"]),
        "static_contract_sha256": static_contract,
        "expected_job_count": len(list(manifest["jobs"])),
        "completed_execution_count": sum(bool(row["execution_passed"]) for row in rows),
        "rows": rows,
        "errors": errors,
        "physical_execution_guard_passed": passed,
        "fresh_process_replay_required": True,
        "training_or_oracle_permission": False,
        "gate_status": "pass_phase1_physical_execution_video_pending" if passed else "fail_phase1_physical_execution",
        "claim_boundary": "Execution-only scene-feasibility summary. It is not a fresh-process replay/video pass and grants no C3/C4/C5/formal-QD permission.",
    }
    _write(output_path, payload)
    return payload


def summarize_replay_command_smokes(manifest_path: Path, smoke_dir: Path, output_path: Path) -> dict[str, Any]:
    """Fail closed unless every phase-1 replay job passed the same-contract smoke."""

    manifest = validate(manifest_path)
    replay_binding = dict(manifest["physical_execution"]["trace_replay_runner"])
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    expected_jobs = [str(job["job_id"]) for job in list(manifest["jobs"])]
    for job_id in expected_jobs:
        path = smoke_dir / f"{job_id}.json"
        if not path.is_file():
            errors.append(f"missing command smoke: {path}")
            continue
        smoke = _read(path)
        checks = dict(smoke.get("checks") or {})
        if (
            str(smoke.get("gate_status")) != "pass_phase1_trace_replay_command_smoke"
            or str(smoke.get("job_id")) != job_id
            or str(smoke.get("job_manifest_payload_sha256") or "") != str(manifest["payload_sha256"])
            or str(smoke.get("runner") or "") != str(replay_binding["path"])
            or str(smoke.get("runner_sha256") or "") != str(replay_binding["sha256"])
            or not checks
            or not all(value is True for value in checks.values())
        ):
            errors.append(f"invalid command smoke: {path}")
            continue
        rows.append(_binding(path))
    payload = {
        "schema": "md_qd_swarm_t32_rivermark_trace_replay_command_smoke_summary_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "job_manifest": {**_binding(manifest_path), "payload_sha256": str(manifest["payload_sha256"])},
        "job_manifest_payload_sha256": str(manifest["payload_sha256"]),
        "runner": dict(replay_binding),
        "expected_job_ids": expected_jobs,
        "smoke_rows": rows,
        "errors": errors,
        "gate_status": "pass_phase1_trace_replay_command_smoke_summary" if not errors and len(rows) == len(expected_jobs) else "fail_phase1_trace_replay_command_smoke_summary",
        "claim_boundary": "A dispatch smoke summary only; it records no Isaac render, physical replay, or method performance.",
    }
    _write(output_path, payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build_parser = commands.add_parser("build")
    build_parser.add_argument("--target-pair-index", type=Path, default=DEFAULT_PAIR_INDEX)
    build_parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "target_live_guard_job_manifest.json")
    build_parser.add_argument("--layout-ids", nargs="+", default=list(CORE_LAYOUT_IDS))
    validate_parser = commands.add_parser("validate")
    validate_parser.add_argument("--job-manifest", type=Path, required=True)
    summary_parser = commands.add_parser("summarize")
    summary_parser.add_argument("--job-manifest", type=Path, required=True)
    summary_parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "target_live_guard_summary.json")
    review_parser = commands.add_parser("attach-prelaunch-review")
    review_parser.add_argument("--job-manifest", type=Path, required=True)
    review_parser.add_argument("--smoke-field-audit", type=Path, action="append", required=True)
    review_parser.add_argument("--estimated-wall-clock-minutes", type=float, required=True)
    review_parser.add_argument("--estimate-basis", required=True)
    freeze_parser = commands.add_parser("freeze-dispatch-manifest")
    freeze_parser.add_argument("--job-manifest", type=Path, required=True)
    freeze_parser.add_argument("--output", type=Path, required=True)
    replay_refresh_parser = commands.add_parser("refresh-replay-runner-binding")
    replay_refresh_parser.add_argument("--job-manifest", type=Path, required=True)
    execution_summary_parser = commands.add_parser("summarize-physical-execution")
    execution_summary_parser.add_argument("--job-manifest", type=Path, required=True)
    execution_summary_parser.add_argument("--output", type=Path, required=True)
    smoke_summary_parser = commands.add_parser("summarize-replay-command-smokes")
    smoke_summary_parser.add_argument("--job-manifest", type=Path, required=True)
    smoke_summary_parser.add_argument("--smoke-dir", type=Path, required=True)
    smoke_summary_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "build":
            result = build(
                args.target_pair_index.resolve(),
                args.output.resolve(),
                tuple(str(value) for value in args.layout_ids),
            )
        elif args.command == "validate":
            result = validate(args.job_manifest.resolve())
        elif args.command == "attach-prelaunch-review":
            result = attach_prelaunch_review(
                args.job_manifest.resolve(),
                [path.resolve() for path in args.smoke_field_audit],
                args.estimated_wall_clock_minutes,
                args.estimate_basis,
            )
        elif args.command == "freeze-dispatch-manifest":
            result = freeze_dispatch_manifest(args.job_manifest.resolve(), args.output.resolve())
        elif args.command == "refresh-replay-runner-binding":
            result = refresh_replay_runner_binding(args.job_manifest.resolve())
        elif args.command == "summarize-physical-execution":
            result = summarize_physical_execution(args.job_manifest.resolve(), args.output.resolve())
        elif args.command == "summarize-replay-command-smokes":
            result = summarize_replay_command_smokes(
                args.job_manifest.resolve(), args.smoke_dir.resolve(), args.output.resolve()
            )
        else:
            result = summarize(args.job_manifest.resolve(), args.output.resolve())
    except ManifestError as exc:
        parser.error(str(exc))
    print(json.dumps({
        "schema": result.get("schema"),
        "gate_status": result.get("gate_status", "registered"),
        "job_count": len(result.get("jobs") or []),
        "output": str(getattr(args, "output", getattr(args, "job_manifest", ""))),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
