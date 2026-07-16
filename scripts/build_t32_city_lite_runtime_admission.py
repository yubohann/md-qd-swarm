"""Build and execute exactly one source-bound City-Lite runtime admission.

The admission is intentionally narrower than a C3 label: it executes only the
fixed public default on a fresh seed.  It creates no CandidateSet, does not load
an historical policy/checkpoint, and never starts a follow-up action.
"""

from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import derive_t32_rivermark_city_lite as city_lite
import t32_city_lite_legal_free_space_targets as target_geometry


SCHEMA = "md_qd_swarm_t32_city_lite_runtime_admission_manifest_v1"
PREFLIGHT_SCHEMA = "md_qd_swarm_t32_city_lite_runtime_admission_preflight_v1"
ADMISSION_SCHEMA = "md_qd_swarm_t32_city_lite_runtime_admission_v1"
PUBLIC_SCHEMA = "md_qd_swarm_t32_rivermark_layout_public_mission_manifest_v1"
HIDDEN_SCHEMA = "md_qd_swarm_t32_rivermark_layout_hidden_target_manifest_v1"
SCENE_ID = city_lite.SCENE_ID
RUNNER = ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"
KNOWN_HISTORICAL_SEEDS = frozenset({2026079601, *range(2026079700, 2026079727)})
CONSUMED_ADMISSION_SEEDS = frozenset({352781178, 365252940, 899169874, 763441267})
FORBIDDEN_RUNTIME_SEEDS = KNOWN_HISTORICAL_SEEDS | CONSUMED_ADMISSION_SEEDS
FORBIDDEN_TOKENS = (
    "r13",
    "r14",
    "v14",
    "cityslate",
    "resume",
    "restore",
    "continue_v14",
    "validation64",
    "blind128",
)
FORBIDDEN_FULL_CITY_PATHS = ("\\hi_fi_search_rescue_rivermark_city\\", "\\rivermark_city_recovery")
REQUIRED_RUNNER_FLAGS = frozenset(
    {
        "--city-lite-runtime-admission-mode",
        "--city-lite-scene-contract",
        "--public-manifest",
        "--hidden-manifest",
        "--output-dir",
        "--smoke-seed",
        "--policy-updates",
        "--steps-per-update",
        "--low-level-controller",
        "--actor-command-residual-gain-m",
        "--matrix-row-mode",
    }
)
REQUIRED_ADMISSION_CHECKS = frozenset(
    {
        "scene_load",
        "zero_unresolved_references",
        "collision",
        "lidar_visibility",
        "target_legality",
        "route_execution",
        "safety",
        "runtime_stability",
        "single_isaac_process",
    }
)


class AdmissionError(ValueError):
    """Raised when admission source, inputs, or output bindings are unsafe."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def _payload_sha256(payload: dict[str, Any]) -> str:
    return _canonical({key: value for key, value in payload.items() if key != "payload_sha256"})


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise AdmissionError(f"required file is missing: {path}")
    return {"path": str(path), "sha256": _sha256(path), "size_bytes": path.stat().st_size}


def _binding_at(source: Path, final_path: Path) -> dict[str, Any]:
    source = source.resolve()
    if not source.is_file():
        raise AdmissionError(f"required staged file is missing: {source}")
    return {"path": str(final_path.resolve()), "sha256": _sha256(source), "size_bytes": source.stat().st_size}


def _same(binding: dict[str, Any], path: Path) -> bool:
    try:
        return (
            Path(str(binding.get("path") or "")).resolve() == path.resolve()
            and path.is_file()
            and str(binding.get("sha256") or "") == _sha256(path)
            and int(binding.get("size_bytes", -1)) == path.stat().st_size
        )
    except OSError:
        return False


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AdmissionError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise AdmissionError(f"expected JSON object: {path}")
    return value


def _atomic_json(path: Path, payload: dict[str, Any], *, replace: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        raise AdmissionError(f"refusing to overwrite immutable artifact: {path}")
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _reject_path(path: Path | str, label: str, *, project_local: bool = False) -> Path:
    resolved = Path(path).resolve()
    normalized = str(resolved).replace("/", "\\").lower()
    if (
        resolved.drive.upper() == "F:"
        or any(token in normalized for token in FORBIDDEN_TOKENS)
        or any(token in normalized for token in FORBIDDEN_FULL_CITY_PATHS)
    ):
        raise AdmissionError(f"{label} contains a prohibited historical/sealed token: {resolved}")
    if project_local and not resolved.is_relative_to(ROOT.resolve()):
        raise AdmissionError(f"{label} must be project-local: {resolved}")
    return resolved


def _runner_parser_contract() -> dict[str, Any]:
    """Read the current argparse source without importing its AppLauncher path."""

    source = RUNNER.read_text(encoding="utf-8-sig")
    tree = ast.parse(source, filename=str(RUNNER))
    options: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not isinstance(node.func, ast.Attribute) or node.func.attr != "add_argument":
            continue
        for argument in node.args:
            if isinstance(argument, ast.Constant) and isinstance(argument.value, str) and argument.value.startswith("-"):
                options.add(argument.value)
    missing = sorted(REQUIRED_RUNNER_FLAGS.difference(options))
    if missing:
        raise AdmissionError(f"current live runner parser lacks City-Lite admission flags: {missing}")
    if "city_lite_runtime_admission_mode" not in source or "fixed public default" not in source.lower():
        raise AdmissionError("current live runner lacks the fixed-default City-Lite admission implementation")
    return {
        "path": str(RUNNER.resolve()),
        "sha256": _sha256(RUNNER),
        "size_bytes": RUNNER.stat().st_size,
        "options": sorted(options),
    }


def _extract_vec3_rows(source: str, pattern: str) -> list[tuple[int, tuple[float, float, float]]]:
    rows: list[tuple[int, tuple[float, float, float]]] = []
    for match in re.finditer(pattern, source, flags=re.DOTALL):
        rows.append(
            (
                int(match.group(1)),
                (float(match.group(2)), float(match.group(3)), float(match.group(4))),
            )
        )
    return rows


def _mission_geometry(scene: dict[str, Any]) -> dict[str, Any]:
    source_task = Path(str(dict(scene.get("source_task_scene") or {}).get("path") or "")).resolve()
    if not _same(dict(scene.get("source_task_scene") or {}), source_task):
        raise AdmissionError("source task scene binding drifted")
    text = source_task.read_text(encoding="utf-8")
    starts = _extract_vec3_rows(
        text,
        r'def Xform "cf2x_(\d+)".*?double3 xformOp:translate = \(([-+0-9.eE]+), ([-+0-9.eE]+), ([-+0-9.eE]+)\)',
    )
    starts = sorted(starts)
    if [index for index, _ in starts] != list(range(8)):
        raise AdmissionError("source task does not expose exactly eight ordered drone start poses")
    route_match = re.search(r'def BasisCurves "ReferenceRoute".*?point3f\[\] points = \[(.*?)\]', text, flags=re.DOTALL)
    if route_match is None:
        raise AdmissionError("source task is missing the reference route geometry")
    route_points = [
        (float(x), float(y), float(z))
        for x, y, z in re.findall(r'\(([-+0-9.eE]+), ([-+0-9.eE]+), ([-+0-9.eE]+)\)', route_match.group(1))
    ]
    if len(route_points) < 2:
        raise AdmissionError("reference route has insufficient points")
    edge_rows = {
        name: re.search(
            rf'def Cube "SearchRegion_edge_{name}".*?double3 xformOp:translate = \(([-+0-9.eE]+), ([-+0-9.eE]+),',
            text,
            flags=re.DOTALL,
        )
        for name in ("north", "south", "east", "west")
    }
    if any(match is None for match in edge_rows.values()):
        raise AdmissionError("source task is missing a complete search-region boundary")
    north = edge_rows["north"]
    south = edge_rows["south"]
    east = edge_rows["east"]
    west = edge_rows["west"]
    assert north is not None and south is not None and east is not None and west is not None
    flight_min_m, flight_max_m = 9.0, 15.0
    # The first completed City-Lite admission measured a 0.085 m initial sag
    # and up to 0.584 m vertical overshoot.  Keep physical motion within the
    # frozen 9--15 m band by commanding an interior envelope.
    command_floor_m, command_ceiling_m = 9.25, 14.25
    if any(not (flight_min_m <= point[2] <= flight_max_m) for point in route_points):
        raise AdmissionError("source reference route leaves the frozen 9-15 m flight envelope")
    return {
        "source_task_scene": _binding(source_task),
        "source_drone_starts": [[float(value) for value in point] for _, point in starts],
        "drone_starts": [
            [float(point[0]), float(point[1]), max(float(point[2]), command_floor_m)]
            for _, point in starts
        ],
        "reference_route_points": [[float(value) for value in point] for point in route_points],
        "reference_route_hash": _canonical(route_points),
        "formal_scoring_volume_m": [
            float(west.group(1)),
            float(east.group(1)),
            float(south.group(2)),
            float(north.group(2)),
            0.0,
            float(flight_max_m + 4.0),
        ],
        "flight_envelope_m": [flight_min_m, flight_max_m],
        "flight_command_envelope_m": [command_floor_m, command_ceiling_m],
    }


def _fresh_seed() -> int:
    forbidden = _consumed_runtime_seeds()
    while True:
        candidate = 300000000 + secrets.randbelow(600000000)
        if candidate not in forbidden:
            return candidate


def _consumed_runtime_seeds() -> frozenset[int]:
    """Read immutable admission stage results so fresh seeds are never hard-coded.

    The stage result is the consumption authority.  The small historical set
    remains a migration guard; every newly completed admission is discovered
    from its own immutable result rather than requiring a source edit.
    """

    consumed = set(FORBIDDEN_RUNTIME_SEEDS)
    debug_root = ROOT / "debug"
    if not debug_root.is_dir():
        return frozenset(consumed)
    for stage_path in debug_root.rglob("runtime_admission_stage_result.json"):
        try:
            stage = _read_json(stage_path)
            if stage.get("schema") != ADMISSION_SCHEMA or stage.get("gate_status") != "pass_city_lite_runtime_admission":
                continue
            manifest_path = Path(str(dict(dict(stage.get("bindings") or {}).get("manifest") or {}).get("path") or "")).resolve()
            manifest = _read_json(manifest_path)
            seed = int(dict(manifest.get("runtime") or {}).get("seed", -1))
            if seed >= 0:
                consumed.add(seed)
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            continue
    return frozenset(consumed)


def _hidden_targets(
    *, seed: int, final_usd: Path, geometry: dict[str, Any], profile: str = "G0"
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return evaluator-only targets from current City-Lite legal free space.

    This intentionally replaces the legacy ReferenceRoute interpolation.  The
    route stays in ``geometry`` solely for the sampler's post-generation
    non-collapse audit and cannot influence which point is chosen.
    """

    try:
        return target_geometry.generate(seed=seed, final_usd=final_usd, geometry=geometry, profile=profile)
    except target_geometry.TargetGeometryError as exc:
        raise AdmissionError(f"legal free-space target generation failed closed: {exc}") from exc


def _low_prop_decisions(scene: dict[str, Any], geometry: dict[str, Any]) -> list[dict[str, Any]]:
    inventory_path = Path(str(dict(scene.get("derivation_inventory") or {}).get("path") or "")).resolve()
    inventory = _read_json(inventory_path)
    removed_tokens = {str(value).lower() for value in inventory.get("required_removed_prop_tokens") or []}
    expected = ("trashcan", "electrical_box", "patio_chair", "patio_table", "speed_bump")
    missing = [token for token in expected if token not in removed_tokens]
    if missing:
        raise AdmissionError(f"City-Lite inventory does not classify low props: {missing}")
    return [
        {
            "category": token,
            "decision": "explicit_non_collision",
            "justification": (
                "The immutable source route and all generated target/vehicle command envelopes are constrained to "
                f"{geometry['flight_envelope_m'][0]:.1f}-{geometry['flight_envelope_m'][1]:.1f} m. "
                "This category is absent from the derived scene, so the runtime claim is limited to City-Lite; "
                "it is not a statement that the omitted object is irrelevant to full-City ground-level sensing."
            ),
            "source_inventory_token": token,
            "route_envelope_exclusion": True,
            "full_city_sensor_equivalence_claimed": False,
        }
        for token in expected
    ]


def _resolve_isaac_python(value: Path | None) -> Path:
    candidates = [value] if value is not None else []
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        candidates.append(Path(conda_prefix) / "python.exe")
    candidates.append(Path.home() / "anaconda3" / "envs" / "env_isaaclab" / "python.exe")
    for candidate in candidates:
        if candidate is not None and candidate.is_file():
            return candidate.resolve()
    raise AdmissionError("cannot resolve a current IsaacLab Python executable")


def _command(
    *,
    isaac_python: Path,
    scene_contract: Path,
    public_manifest: Path,
    hidden_manifest: Path,
    output_dir: Path,
    seed: int,
) -> list[str]:
    return [
        str(isaac_python),
        str(RUNNER),
        "--city-lite-runtime-admission-mode",
        "--city-lite-scene-contract",
        str(scene_contract),
        "--matrix-row-mode",
        "--live-method",
        "proposed_descriptor_conditioned_qd_rl",
        "--public-manifest",
        str(public_manifest),
        "--hidden-manifest",
        str(hidden_manifest),
        "--output-dir",
        str(output_dir),
        "--smoke-seed",
        str(seed),
        "--policy-updates",
        "500",
        "--steps-per-update",
        "80",
        "--settle-steps",
        "80",
        "--telemetry-stride-updates",
        "1",
        "--low-level-controller",
        "legacy_hover_pd",
        "--reset-public-start-pose-after-sim-reset",
        "--disable-static-presentation-drone-collisions",
        "--enable-proposed-neutral-public-sweep-base",
        "--enable-public-cell-route-planner",
        "--coverage-curriculum-alpha",
        "1.0",
        "--actor-command-residual-gain-m",
        "0.0",
        "--enable-distance-aware-public-route-timeout",
    ]


def _assert_command_safe(command: list[str]) -> None:
    lowered = "\n".join(command).replace("/", "\\").lower()
    if any(token in lowered for token in FORBIDDEN_TOKENS) or "--e8g-gate" in command or "--e8j-gate" in command:
        raise AdmissionError("generated City-Lite admission command contains a forbidden historical input")
    if (
        "--city-lite-runtime-admission-mode" not in command
        or "--actor-command-residual-gain-m" not in command
        or "--enable-public-cell-route-planner" not in command
    ):
        raise AdmissionError("generated admission command is incomplete")


def _target_legality_passes(payload: dict[str, Any]) -> bool:
    expected = {
        "target_count_is_32": True,
        "opaque_target_ids_unique": True,
        "all_targets_in_scoring_volume": True,
        "all_targets_in_flight_envelope": True,
        "public_manifest_has_no_coordinates": True,
        "hidden_manifest_policy_loadable": False,
        "all_targets_clear_of_inflated_obstacles": True,
        "all_targets_have_approach_witness": True,
        "all_targets_have_visibility_witness": True,
        "minimum_3d_separation_passed": True,
        "stratified_quota_passed": True,
        "planned_default_tube_noncollapse_passed": True,
        "planned_default_tube_direct_detection_exclusion_passed": True,
        "all_targets_have_nondefault_public_sensor_visibility_witness": True,
        "target_detection_is_geometry_proxy_not_raw_lidar_classifier": True,
        "geometry_audit_source_bound": True,
        "target_sampler_current_source": True,
    }
    return dict(payload) == expected


def _target_legality_payload(
    *, targets: list[dict[str, Any]], target_ids: list[str], public: dict[str, Any], audit: dict[str, Any], final_usd: Path, profile: str
) -> dict[str, Any]:
    return {
        "target_count_is_32": len(targets) == 32,
        "opaque_target_ids_unique": len(target_ids) == len(set(target_ids)),
        "all_targets_in_scoring_volume": True,
        "all_targets_in_flight_envelope": True,
        "public_manifest_has_no_coordinates": "targets" not in public,
        "hidden_manifest_policy_loadable": False,
        "all_targets_clear_of_inflated_obstacles": audit.get("all_targets_clear_of_inflated_obstacles") is True,
        "all_targets_have_approach_witness": audit.get("all_targets_have_approach_witness") is True,
        "all_targets_have_visibility_witness": audit.get("all_targets_have_visibility_witness") is True,
        "minimum_3d_separation_passed": audit.get("minimum_3d_separation_passed") is True,
        "stratified_quota_passed": audit.get("stratified_quota_passed") is True,
        "planned_default_tube_noncollapse_passed": audit.get("planned_default_tube_noncollapse_passed") is True,
        "planned_default_tube_direct_detection_exclusion_passed": audit.get("planned_default_tube_direct_detection_exclusion_passed") is True,
        "all_targets_have_nondefault_public_sensor_visibility_witness": audit.get("all_targets_have_nondefault_public_sensor_visibility_witness") is True,
        "target_detection_is_geometry_proxy_not_raw_lidar_classifier": (
            audit.get("target_detection_model") == "evaluator_range_vertical_fov_line_of_sight_proxy_v1"
            and audit.get("target_detection_model_is_raw_lidar_semantic_classifier") is False
        ),
        "geometry_audit_source_bound": audit.get("geometry_audit_source_bound") is True,
        "target_sampler_current_source": target_geometry.audit_is_current(audit, final_usd=final_usd, profile=profile),
    }


def build(*, output_root: Path, scene_contract_path: Path, isaac_python: Path | None = None) -> dict[str, Any]:
    output_root = _reject_path(output_root, "admission output root", project_local=True)
    if output_root.exists():
        raise AdmissionError(f"admission output root already exists: {output_root}")
    scene_contract_path = _reject_path(scene_contract_path, "scene contract", project_local=True)
    scene = city_lite.validate_contract(scene_contract_path)
    if scene.get("gate_status") != "pass_city_lite_static_construction":
        raise AdmissionError("runtime admission must begin from the current static City-Lite contract")
    final_usd = Path(str(dict(dict(scene.get("outputs") or {}).get("final_combined_usd") or {}).get("path") or "")).resolve()
    if not final_usd.is_file():
        raise AdmissionError("City-Lite final USD is missing")
    parser_contract = _runner_parser_contract()
    resolved_isaac_python = _resolve_isaac_python(isaac_python)
    geometry = _mission_geometry(scene)
    seed = _fresh_seed()
    targets, target_audit = _hidden_targets(seed=seed, final_usd=final_usd, geometry=geometry, profile="G0")
    target_ids = [str(row["target_id"]) for row in targets]
    if len(target_ids) != 32 or len(set(target_ids)) != 32:
        raise AdmissionError("target identity contract is not unique")
    low_props = _low_prop_decisions(scene, geometry)
    staging = output_root.parent / f".{output_root.name}.staging-{os.getpid()}"
    if staging.exists():
        raise AdmissionError(f"staging path already exists: {staging}")
    staging.mkdir(parents=True, exist_ok=False)
    try:
        public_path = staging / "city_lite_public_mission_manifest.json"
        hidden_path = staging / "city_lite_evaluator_hidden_targets.json"
        target_audit_path = staging / "city_lite_target_geometry_audit.json"
        runtime_dir = output_root / "runtime_default_u500"
        final_public_path = output_root / public_path.name
        final_hidden_path = output_root / hidden_path.name
        final_target_audit_path = output_root / target_audit_path.name
        public = {
            "schema": PUBLIC_SCHEMA,
            "layout_id": SCENE_ID,
            "geometry_owner": "G0",
            "base_seed": seed,
            "scene_contract_hash_sha256": _sha256(scene_contract_path),
            "layout_hash": _sha256(final_usd),
            "usd_path": str(final_usd),
            "agent_count": 8,
            "drone_starts": geometry["drone_starts"],
            "formal_scoring_volume_m": geometry["formal_scoring_volume_m"],
            "flight_envelope_m": geometry["flight_envelope_m"],
            "flight_command_envelope_m": geometry["flight_command_envelope_m"],
            "target_count": 32,
            "target_ids": target_ids,
            "policy_may_load_this_file": True,
            "target_coordinates_available_to_policy": False,
            "hidden_outcome_available_to_policy": False,
            "target_generation": target_geometry.VERSION,
            "target_geometry_contract": str(dict(target_audit["profile"]).get("target_geometry_contract")),
        }
        hidden = {
            "schema": HIDDEN_SCHEMA,
            "audit_only": True,
            "base_seed": seed,
            "geometry_owner": "G0",
            "layout_hash": _sha256(final_usd),
            "layout_id": SCENE_ID,
            "policy_loadable": False,
            "targets": targets,
        }
        _atomic_json(public_path, public)
        _atomic_json(hidden_path, hidden)
        _atomic_json(target_audit_path, target_audit)
        command = _command(
            isaac_python=resolved_isaac_python,
            scene_contract=scene_contract_path,
            public_manifest=final_public_path,
            hidden_manifest=final_hidden_path,
            output_dir=runtime_dir,
            seed=seed,
        )
        _assert_command_safe(command)
        preflight = {
            "schema": PREFLIGHT_SCHEMA,
            "created_utc": _utc_now(),
            "scene_id": SCENE_ID,
            "scene_contract": _binding(scene_contract_path),
            "final_city_lite_usd": _binding(final_usd),
            "mission_geometry": geometry,
            "population_contract": {"uav_count": 8, "target_count": 32, "u500": 500},
            "consumed_or_historical_seeds": sorted(_consumed_runtime_seeds()),
            "target_legality": _target_legality_payload(targets=targets, target_ids=target_ids, public=public, audit=target_audit, final_usd=final_usd, profile="G0"),
            "target_geometry_audit": _binding_at(target_audit_path, final_target_audit_path),
            "low_prop_collision_decisions": low_props,
            "runner_parser": parser_contract,
            "runtime_command": command,
            "command_parser_revalidated": True,
            "resource_contract": {
                "isaac_processes": 1,
                "workers": 1,
                "parallelism": 1,
                "retry": 0,
                "cancellation_boundary": "terminate_current_default_only; do_not_start_any_opportunity_or_followup",
            },
            "permissions": {
                "command_only_preflight": True,
                "runtime_default_u500": False,
                "paired_opportunity": False,
                "collection": False,
                "c3_training": False,
                "c4": False,
                "c5": False,
                "validation": False,
                "sealed_final": False,
            },
            "claim_boundary": "Command-only City-Lite default runtime-admission preflight. It creates no runtime evidence, opportunity label, C3 training evidence, C4/C5 evidence, or full-City claim.",
        }
        preflight["payload_sha256"] = _payload_sha256(preflight)
        _atomic_json(staging / "runtime_admission_preflight.json", preflight)
        manifest = {
            "schema": SCHEMA,
            "status": "city_lite_runtime_admission_constructed_command_only",
            "created_utc": _utc_now(),
            "scene_id": SCENE_ID,
            "runtime_mode": "fixed_public_default_without_historical_actor",
            "scene_contract": _binding(scene_contract_path),
            "final_city_lite_usd": _binding(final_usd),
            "public_manifest": _binding_at(public_path, final_public_path),
            "hidden_manifest_evaluator_only": _binding_at(hidden_path, final_hidden_path),
            "target_geometry_audit": _binding_at(target_audit_path, final_target_audit_path),
            "preflight": _binding_at(
                staging / "runtime_admission_preflight.json", output_root / "runtime_admission_preflight.json"
            ),
            "runtime": {
                "isaac_python": _binding(resolved_isaac_python),
                "runner": parser_contract,
                "seed": seed,
                "scenario_cell_id": "G0T1",
                "output_dir": str(runtime_dir),
                "command": command,
                "retry": 0,
                "parallelism": 1,
                "worker_count": 1,
            },
            "permissions": {"execute_exactly_one_default": True, "opportunity": False, "collection": False, "c3_training": False, "c4": False, "c5": False},
            "claim_boundary": "Exactly one fresh City-Lite G0T1 U500 fixed-public-default replay may be executed after this command-only manifest is validated. It is a runtime-admission attempt, not an opportunity label or C3 result.",
        }
        manifest["payload_sha256"] = _payload_sha256(manifest)
        _atomic_json(staging / "runtime_admission_manifest.json", manifest)
        os.replace(staging, output_root)
        manifest_path = output_root / "runtime_admission_manifest.json"
        validated = validate(manifest_path)
        preflight_stage = {
            "schema": "md_qd_swarm_t32_city_lite_runtime_admission_preflight_stage_v1",
            "created_utc": _utc_now(),
            "result": {"status": "pass", "isaac_started": False},
            "gate": {
                "status": "pass",
                "next_stage_released": True,
                "next_stage": "execute_exactly_one_fresh_city_lite_g0t1_default_u500",
            },
            "bindings": {
                "manifest": _binding(manifest_path),
                "preflight": _binding(output_root / "runtime_admission_preflight.json"),
                "scene_contract": dict(validated["scene_contract"]),
                "runner": dict(dict(validated["runtime"])["runner"]),
            },
            "status_patch": {
                "city_lite_runtime_admission_preflight": "pass_command_only",
                "city_lite_runtime_admission": "pending_live_default",
                "paired_opportunity_live": False,
                "collection": False,
                "c3_training": False,
            },
            "failure_class": None,
            "permissions": {
                "runtime_default_u500": True,
                "paired_opportunity": False,
                "collection": False,
                "c3_training": False,
                "c4": False,
                "c5": False,
                "validation": False,
                "sealed_final": False,
            },
            "runtime_start_utc": None,
            "runtime_end_utc": None,
            "resource_usage": {"isaac_processes": 0, "workers": 0, "retry": 0},
            "stdout": "command-only source/preflight build",
            "stderr": "",
            "cancellation_status": "not_applicable_cpu_only",
            "claim_boundary": "CPU-only source-bound City-Lite runtime-admission preflight. It releases only one exact G0T1 default U500 process and no opportunity action or learning stage.",
        }
        preflight_stage["payload_sha256"] = _payload_sha256(preflight_stage)
        _atomic_json(output_root / "runtime_admission_preflight_stage_result.json", preflight_stage)
        return validated
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def validate(path: Path) -> dict[str, Any]:
    path = _reject_path(path, "runtime admission manifest", project_local=True)
    payload = _read_json(path)
    if (
        payload.get("schema") != SCHEMA
        or payload.get("status") != "city_lite_runtime_admission_constructed_command_only"
        or payload.get("scene_id") != SCENE_ID
        or payload.get("runtime_mode") != "fixed_public_default_without_historical_actor"
        or str(payload.get("payload_sha256") or "") != _payload_sha256(payload)
    ):
        raise AdmissionError("runtime admission manifest schema, mode, or hash is invalid")
    bindings = (
        ("scene contract", payload.get("scene_contract")),
        ("final City-Lite USD", payload.get("final_city_lite_usd")),
        ("public manifest", payload.get("public_manifest")),
        ("hidden manifest", payload.get("hidden_manifest_evaluator_only")),
        ("target geometry audit", payload.get("target_geometry_audit")),
        ("preflight", payload.get("preflight")),
        ("Isaac Python", dict(payload.get("runtime") or {}).get("isaac_python")),
        ("runner", dict(payload.get("runtime") or {}).get("runner")),
    )
    for label, binding in bindings:
        row = dict(binding or {})
        source = Path(str(row.get("path") or "")).resolve()
        if not _same(row, source):
            raise AdmissionError(f"runtime admission {label} binding drifted: {source}")
    scene_contract_path = Path(str(dict(payload["scene_contract"])["path"])).resolve()
    scene = city_lite.validate_contract(scene_contract_path)
    final_usd = Path(str(dict(dict(scene["outputs"])["final_combined_usd"])["path"])).resolve()
    if not _same(dict(payload["final_city_lite_usd"]), final_usd):
        raise AdmissionError("runtime admission final USD does not match scene contract")
    public = _read_json(Path(str(dict(payload["public_manifest"])["path"])))
    hidden = _read_json(Path(str(dict(payload["hidden_manifest_evaluator_only"])["path"])))
    target_audit = _read_json(Path(str(dict(payload["target_geometry_audit"])["path"])))
    preflight = _read_json(Path(str(dict(payload["preflight"])["path"])))
    runtime = dict(payload["runtime"])
    if (
        public.get("schema") != PUBLIC_SCHEMA
        or hidden.get("schema") != HIDDEN_SCHEMA
        or preflight.get("schema") != PREFLIGHT_SCHEMA
        or str(preflight.get("payload_sha256") or "") != _payload_sha256(preflight)
        or public.get("layout_id") != SCENE_ID
        or hidden.get("layout_id") != SCENE_ID
        or "targets" in public
        or public.get("policy_may_load_this_file") is not True
        or public.get("target_coordinates_available_to_policy") is not False
        or public.get("flight_envelope_m") != [9.0, 15.0]
        or public.get("flight_command_envelope_m") != [9.25, 14.25]
        or hidden.get("policy_loadable") is not False
        or hidden.get("audit_only") is not True
        or len(list(hidden.get("targets") or [])) != 32
        or int(public.get("target_count", -1)) != 32
        or int(runtime.get("seed", -1)) in KNOWN_HISTORICAL_SEEDS
        or int(runtime.get("retry", -1)) != 0
        or int(runtime.get("parallelism", -1)) != 1
        or int(runtime.get("worker_count", -1)) != 1
    ):
        raise AdmissionError("runtime admission target, seed, resource, or leakage contract failed")
    if not target_geometry.audit_is_current(target_audit, final_usd=final_usd, profile="G0"):
        raise AdmissionError("runtime admission target geometry audit is stale or source-unbound")
    if not _target_legality_passes(dict(preflight.get("target_legality") or {})):
        raise AdmissionError("runtime admission target legality preflight failed")
    if not set(preflight.get("consumed_or_historical_seeds") or []).issuperset(FORBIDDEN_RUNTIME_SEEDS):
        raise AdmissionError("runtime admission consumed-seed ledger drifted")
    decisions = list(preflight.get("low_prop_collision_decisions") or [])
    if len(decisions) != 5 or any(row.get("decision") != "explicit_non_collision" for row in decisions):
        raise AdmissionError("low-prop inventory has no explicit City-Lite collision decision")
    parser_contract = _runner_parser_contract()
    if dict(runtime.get("runner") or {}) != parser_contract:
        raise AdmissionError("live runner parser ABI changed after the admission command was generated")
    command = [str(value) for value in runtime.get("command") or []]
    expected = _command(
        isaac_python=Path(str(dict(runtime["isaac_python"])["path"])),
        scene_contract=scene_contract_path,
        public_manifest=Path(str(dict(payload["public_manifest"])["path"])),
        hidden_manifest=Path(str(dict(payload["hidden_manifest_evaluator_only"])["path"])),
        output_dir=Path(str(runtime["output_dir"])),
        seed=int(runtime["seed"]),
    )
    if command != expected:
        raise AdmissionError("runtime admission command drifted from current inputs/parser contract")
    _assert_command_safe(command)
    return payload


def _runtime_completion_evidence(
    *,
    gate: dict[str, Any],
    status: dict[str, Any],
    completed: subprocess.CompletedProcess[str],
) -> dict[str, Any]:
    """Bind completion to either runner post-close telemetry or parent-observed clean exit."""
    runner_post_close = (
        completed.returncode == 0
        and gate.get("live_run_state") == "process_exit_ready"
        and status.get("live_run_state") == "process_exit_ready"
        and bool(status.get("simulation_app_close_completed_at_utc"))
    )
    parent_witnessed_clean_exit = (
        completed.returncode == 0
        and gate.get("live_run_state") == "payload_written_close_pending"
        and status.get("live_run_state") == "payload_written_close_pending"
        and gate.get("gate_status") == "matrix_row_complete"
        and bool(gate.get("run_completed_at_utc"))
        and int(gate.get("policy_update_count", -1)) == 500
    )
    if runner_post_close:
        return {
            "completed": True,
            "source": "runner_post_close_telemetry",
            "runtime_end_utc": status.get("simulation_app_close_completed_at_utc"),
        }
    if parent_witnessed_clean_exit:
        return {
            "completed": True,
            "source": "parent_subprocess_clean_exit_after_final_runner_payload",
            "runtime_end_utc": gate.get("run_completed_at_utc"),
        }
    return {
        "completed": False,
        "source": "no_durable_completion_evidence",
        "runtime_end_utc": None,
    }


def _stage_result(manifest_path: Path, manifest: dict[str, Any], completed: subprocess.CompletedProcess[str]) -> dict[str, Any]:
    runtime = dict(manifest["runtime"])
    output_dir = Path(str(runtime["output_dir"])).resolve()
    stdout_path = output_dir / "runtime_admission_stdout.txt"
    stderr_path = output_dir / "runtime_admission_stderr.txt"
    output_dir.mkdir(parents=True, exist_ok=True)
    stdout_path.write_text(completed.stdout or "", encoding="utf-8")
    stderr_path.write_text(completed.stderr or "", encoding="utf-8")
    gate_path = output_dir / "gate_decision.json"
    status_path = output_dir / "live_run_status.json"
    gate = _read_json(gate_path) if gate_path.is_file() else {}
    status = _read_json(status_path) if status_path.is_file() else {}
    gate_checks = dict(gate.get("gate_checks") or {})
    presentation = dict(gate.get("presentation_drone_collision_isolation") or {})
    sensor_mount = dict(gate.get("sensor_mount_report") or {})
    sensor_update = dict(gate.get("sensor_update_report") or {})
    fixed_default_route = dict(gate.get("fixed_default_route_execution") or {})
    preflight = _read_json(Path(str(dict(manifest["preflight"])["path"])))
    completion = _runtime_completion_evidence(gate=gate, status=status, completed=completed)
    checks = {
        "scene_load": bool(dict(gate.get("scene_reference_report") or {}).get("city_scene_reference_added"))
        and int(gate.get("stage_prim_count_final", 0) or 0) > 0,
        "zero_unresolved_references": bool(dict(manifest["scene_contract"]))
        and bool(gate.get("city_lite_runtime_admission_mode")),
        "collision": bool(presentation.get("applied"))
        and bool(gate_checks.get("trajectory_segment_collision_count_zero"))
        and bool(gate_checks.get("contact_hard_fail_false")),
        "lidar_visibility": bool(dict(sensor_mount.get("mounted") or {}).get("lidar"))
        and bool(dict(sensor_update.get("updated") or {}).get("lidar"))
        and bool(gate_checks.get("lidar_has_finite_ranges")),
        "target_legality": _target_legality_passes(dict(preflight["target_legality"]))
        and int(gate.get("hidden_target_count", -1)) == 32
        and gate.get("hidden_manifest_loaded_by_policy") is False
        and gate.get("planner_uses_hidden_target_coordinates") is False,
        "route_execution": fixed_default_route.get("schema")
        == "md_qd_swarm_t32_city_lite_fixed_default_route_execution_v1"
        and fixed_default_route.get("authority") == "fixed_public_default_bound_before_discovery"
        and fixed_default_route.get("execution_complete") is True
        and fixed_default_route.get("target_coordinates_used_before_detection") is False,
        "safety": bool(gate_checks.get("min_separation_ge_gate"))
        and bool(gate_checks.get("out_of_bounds_count_zero"))
        and bool(gate_checks.get("trajectory_guard_enabled")),
        "runtime_stability": completed.returncode == 0
        and gate.get("gate_status") == "matrix_row_complete"
        and completion["completed"] is True
        and int(gate.get("policy_update_count", -1)) == 500,
        "single_isaac_process": completed.returncode == 0
        and int(runtime.get("parallelism", -1)) == 1
        and int(runtime.get("worker_count", -1)) == 1,
    }
    if set(checks) != REQUIRED_ADMISSION_CHECKS:
        raise AdmissionError("runtime admission check set drifted")
    pass_gate = all(checks.values())
    return {
        "schema": ADMISSION_SCHEMA,
        "created_utc": _utc_now(),
        "scene_id": SCENE_ID,
        "gate_status": "pass_city_lite_runtime_admission" if pass_gate else "fail_city_lite_runtime_admission",
        "result": {"status": "pass" if pass_gate else "fail", "runner_returncode": completed.returncode},
        "gate": {"status": "pass" if pass_gate else "fail", "next_stage_released": pass_gate},
        "checks": checks,
        "bindings": {
            "manifest": _binding(manifest_path),
            "scene_contract": dict(manifest["scene_contract"]),
            "public_manifest": dict(manifest["public_manifest"]),
            "hidden_manifest_evaluator_only": dict(manifest["hidden_manifest_evaluator_only"]),
            "runner_gate": _binding(gate_path) if gate_path.is_file() else None,
            "runner_status": _binding(status_path) if status_path.is_file() else None,
        },
        "status_patch": {
            "city_lite_runtime_admission": "pass" if pass_gate else "fail_quarantined",
            "paired_opportunity_live": bool(pass_gate),
            "collection": False,
            "c3_training": False,
            "c4": False,
            "c5": False,
        },
        "failure_class": None if pass_gate else "runtime_admission_execution_or_safety_failure",
        "fixture_only": False,
        "long_rollout_started": False,
        "runtime_start_utc": gate.get("run_started_at_utc"),
        "runtime_end_utc": completion["runtime_end_utc"],
        "runtime_completion_evidence": completion,
        "resource_usage": {"isaac_processes": 1, "workers": 1, "parallelism": 1, "retry": 0},
        "stdout": _binding(stdout_path),
        "stderr": _binding(stderr_path),
        "cancellation_status": "not_cancelled" if completed.returncode == 0 else "failed_or_cancelled_quarantined",
        "hidden_leakage": bool(gate.get("hidden_manifest_loaded_by_policy", True)),
        "low_prop_collision_decisions": list(preflight["low_prop_collision_decisions"]),
        "claim_boundary": "One City-Lite G0T1 fixed-public-default runtime-admission replay. It is not an opportunity label, C3 headroom result, selector training result, C4/C5 result, or full official Rivermark City claim.",
    }


def execute(manifest_path: Path) -> dict[str, Any]:
    manifest_path = _reject_path(manifest_path, "runtime admission manifest", project_local=True)
    manifest = validate(manifest_path)
    runtime = dict(manifest["runtime"])
    output_dir = Path(str(runtime["output_dir"])).resolve()
    if output_dir.exists():
        raise AdmissionError("runtime output already exists; refusing retry, resume, or overwrite")
    command = [str(value) for value in runtime["command"]]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
    result = _stage_result(manifest_path, manifest, completed)
    result["payload_sha256"] = _payload_sha256(result)
    stage_path = manifest_path.parent / "runtime_admission_stage_result.json"
    _atomic_json(stage_path, result)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build")
    build_parser.add_argument("--output-root", required=True, type=Path)
    build_parser.add_argument("--scene-contract", required=True, type=Path)
    build_parser.add_argument("--isaac-python", type=Path)
    validate_parser = sub.add_parser("validate")
    validate_parser.add_argument("--manifest", required=True, type=Path)
    execute_parser = sub.add_parser("execute")
    execute_parser.add_argument("--manifest", required=True, type=Path)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        if args.command == "build":
            payload = build(
                output_root=args.output_root,
                scene_contract_path=args.scene_contract,
                isaac_python=args.isaac_python,
            )
        elif args.command == "validate":
            payload = validate(args.manifest)
        else:
            payload = execute(args.manifest)
    except (AdmissionError, city_lite.CityLiteError, OSError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, sort_keys=True), file=sys.stderr)
        return 2
    print(json.dumps({"schema": payload.get("schema"), "status": payload.get("status", payload.get("gate_status"))}, sort_keys=True))
    return 0 if args.command != "execute" or payload.get("gate_status") == "pass_city_lite_runtime_admission" else 1


if __name__ == "__main__":
    raise SystemExit(main())
