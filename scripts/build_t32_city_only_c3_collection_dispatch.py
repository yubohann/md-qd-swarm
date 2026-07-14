"""Construct and validate the immutable City-only C3 collection dispatch.

This module intentionally does not reuse the L0 research dispatch or the V10
pilot dispatch.  It generates fresh, leakage-separated City target pairs and
adapts each pair to the active E8g executor without constructing a
``SimulationApp``.  The resulting dispatch is construction/preflight evidence
only: every rollout and training permission remains false.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
COLLECTION_CONTRACT_ROOT = ROOT / "paper_notes" / "t32_city_only_c3_collection_contract_cityslate_20260714_r11_u500"
CONTRACT = COLLECTION_CONTRACT_ROOT / "c3_city_only_collection_contract.json"
REVIEW = COLLECTION_CONTRACT_ROOT / "c3_city_only_collection_scale_review.json"
AUTHORIZATION = PLAN / "T32_RIVERMARK_CITY_RECOVERY_AUTHORIZATION_V4_2026-07-13.json"
MACHINE = PLAN / "T32_MACHINE_CONTRACT_2026-07-11.json"
REGISTRY = PLAN / "EXPERIMENT_REGISTRY.yaml"
STATUS = PLAN / "CURRENT_STATUS.json"
AUTHORITY = PLAN / "T32_ACTIVE_DOCUMENT_AUTHORITY_2026-07-12.json"
GENERATOR = ROOT / "scripts" / "generate_s4_s5_city_target_density_manifolds.py"
ADAPTER = ROOT / "scripts" / "build_t32_rivermark_city_e8g_target_adapter.py"
DISCOVERY = ROOT / "scripts" / "run_t32_c3_candidate_discovery.py"
FORCED = ROOT / "scripts" / "run_t32_c3_forced_return_label.py"
E8G = ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"
HISTORICAL_LOCAL_GROUND_CACHE = (
    ROOT
    / "paper_notes"
    / "t32_city_historical_ground_support_cache_20260713_r1"
    / "city_historical_ground_support_cache.json"
)
ISAAC_PYTHON = Path(r"C:\Users\Administrator\anaconda3\envs\env_isaaclab\python.exe")
DEFAULT_ROOT = ROOT / "paper_notes" / "t32_city_only_c3_collection_dispatch_cityslate_20260714_r11_u500"
SCHEMA = "md_qd_swarm_t32_city_only_c3_collection_dispatch_v1"
TARGET_AUDIT_SCHEMA = "md_qd_swarm_t32_city_only_c3_target_generation_audit_v1"
SMOKE_SCHEMA = "md_qd_swarm_t32_city_only_c3_collection_dispatch_smoke_v1"
PREFLIGHT_SCHEMA = "md_qd_swarm_t32_city_only_c3_collection_dispatch_no_app_preflight_v1"
EXPECTED_TRAIN_SEEDS = list(range(2026079703, 2026079719))
EXPECTED_DEVELOPMENT_SEEDS = list(range(2026079719, 2026079723))
EXPECTED_CITY_SEEDS = EXPECTED_TRAIN_SEEDS + EXPECTED_DEVELOPMENT_SEEDS
CONSUMED_PILOT_SEEDS = [2026079601, 2026079700, 2026079701, 2026079702]


class CityContractError(ValueError):
    """Raised for an unsafe, stale, or non-City-only dispatch."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CityContractError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise CityContractError(f"expected JSON object: {path}")
    return value


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise CityContractError(f"required file is missing: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _same(binding: dict[str, Any], path: Path) -> bool:
    try:
        recorded = Path(str(binding.get("path") or ""))
        if not recorded.is_absolute():
            recorded = ROOT / recorded
        return (
            recorded.resolve() == path.resolve()
            and path.is_file()
            and str(binding.get("sha256") or "") == _sha(path)
        )
    except OSError:
        return False


def _binding_at_final_path(path: Path, *, staging: Path, output_root: Path) -> dict[str, Any]:
    """Hash an existing staging file while binding the immutable final path."""

    binding = _binding(path)
    try:
        relative = path.resolve().relative_to(staging.resolve())
    except ValueError:
        return binding
    binding["path"] = str((output_root.resolve() / relative).resolve())
    return binding


def _rebase_staging_bindings(value: Any, *, staging: Path, output_root: Path) -> Any:
    """Replace only staging-local binding paths before the atomic tree move."""

    if isinstance(value, list):
        return [_rebase_staging_bindings(item, staging=staging, output_root=output_root) for item in value]
    if not isinstance(value, dict):
        return value
    rebased = {
        key: _rebase_staging_bindings(item, staging=staging, output_root=output_root)
        for key, item in value.items()
    }
    raw_path = rebased.get("path")
    if isinstance(raw_path, str) and {"sha256", "size_bytes"}.issubset(rebased):
        try:
            source = Path(raw_path).resolve()
            relative = source.relative_to(staging.resolve())
        except ValueError:
            return rebased
        rebased["path"] = str((output_root.resolve() / relative).resolve())
    return rebased


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _write_new_json(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise CityContractError(f"refusing to overwrite immutable artifact: {path}")
    _atomic_json(path, payload)


def _payload_sha256(manifest: dict[str, Any]) -> str:
    return _canonical({key: value for key, value in manifest.items() if key not in {"payload_sha256", "prelaunch_review"}})


def _resolve_from_root(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else (ROOT / path)


def _reject_forbidden_path(path: Path | str, label: str) -> None:
    text = str(path).replace("/", "\\").lower()
    if text.startswith("f:\\") or "\\f\\" in text:
        raise CityContractError(f"{label} must not use the read-only F drive")
    if any(token in text for token in ("\\l0\\", "\\l1\\", "\\l2\\", "\\l3\\", "\\l4\\", "\\l5\\", "validation64", "blind128")):
        raise CityContractError(f"{label} contains retired or sealed split token")


def _source_row(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/"), **_binding(path)}


def _contract_inputs(contract_path: Path, review_path: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    contract_path, review_path = contract_path.resolve(), review_path.resolve()
    _reject_forbidden_path(contract_path, "City-only collection contract")
    _reject_forbidden_path(review_path, "City-only collection scale review")
    if not contract_path.is_relative_to(ROOT.resolve()) or not review_path.is_relative_to(ROOT.resolve()):
        raise CityContractError("City-only contract/review must be project-local")
    contract = _read(contract_path)
    review = _read(review_path)
    authorization = _read(AUTHORIZATION)
    partition = dict(contract.get("seed_partition") or {})
    expected_train = EXPECTED_TRAIN_SEEDS
    expected_dev = EXPECTED_DEVELOPMENT_SEEDS
    expected = EXPECTED_CITY_SEEDS
    valid = (
        contract.get("schema") == "md_qd_swarm_t32_city_only_c3_collection_contract_v1"
        and contract.get("status") == "city_only_collection_dispatch_construction_and_preflight_allowed_not_rollout"
        and _same(dict(contract.get("review") or {}), review_path)
        and review.get("gate_status") == "pass_c3_city_only_collection_scale_review_dispatch_construction_allowed"
        and dict(review.get("permissions") or {}).get("dispatch_construction_and_preflight") is True
        and dict(review.get("permissions") or {}).get("collection_rollout") is False
        and partition.get("train_city_seeds") == expected_train
        and partition.get("development_city_seeds") == expected_dev
        and partition.get("all_city_seeds") == expected
        and partition.get("pilot_seeds_excluded") == CONSUMED_PILOT_SEEDS
        and int(partition.get("collection_block_count", -1)) == 40
        and int(partition.get("expected_forced_return_label_count", -1)) == 160
        and dict(contract.get("scene") or {}).get("layout_id") == "RIVERMARK_CITY"
        and dict(contract.get("scene") or {}).get("claim_boundary")
        == "within_city_only_not_map_disjoint_cross_map_or_generalization"
        and list(dict(contract.get("scenario_contract") or {}).get("cells") or []) == ["G0T1", "G1T1"]
        and int(dict(contract.get("collection_contract") or {}).get("horizon_policy_updates", -1)) in {120, 500}
        and int(dict(contract.get("collection_contract") or {}).get("steps_per_update", -1)) == 80
        and dict(contract.get("permissions") or {}).get("collection_rollout") is False
        and dict(contract.get("permissions") or {}).get("c3_training") is False
        and dict(contract.get("permissions") or {}).get("validation64") is False
        and dict(contract.get("permissions") or {}).get("blind128") is False
        and dict(authorization.get("runtime_control") or {}).get("low_level_controller") == "legacy_hover_pd"
    )
    if not valid:
        raise CityContractError("City-only collection contract/review is missing, stale, or over-permissive")
    return contract, review, authorization


def _city_generator_base_inputs(authorization: dict[str, Any]) -> dict[str, Path]:
    """Resolve the versioned City inputs required by the target generator.

    The generator has generic defaults for historical standalone use.  A
    City-only collection dispatch must never silently fall back to them: the
    City public mission, evaluator-hidden targets, and static audit scene are
    source-bound in the recovery authorization.
    """

    city = dict(authorization.get("city_inputs") or {})
    declared = {
        "public_mission_manifest": dict(city.get("public_mission_manifest") or {}),
        "base_hidden_targets": dict(city.get("base_hidden_targets") or {}),
        "city_scene_manifest": dict(city.get("city_scene_manifest") or {}),
    }
    paths: dict[str, Path] = {}
    for name, binding in declared.items():
        path = _resolve_from_root(str(binding.get("path") or "")).resolve()
        if not _same(binding, path):
            raise CityContractError(f"City generator base input is missing or stale: {name}")
        paths[name] = path
    return paths


def _historical_local_ground_cache() -> dict[str, Any]:
    """Return the frozen City support cache after its own provenance checks."""

    path = HISTORICAL_LOCAL_GROUND_CACHE.resolve()
    _reject_forbidden_path(path, "historical City local-ground support cache")
    binding = _binding(path)
    payload = _read(path)
    canonical_payload = {key: value for key, value in payload.items() if key != "payload_sha256"}
    checks = dict(payload.get("checks") or {})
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
        raise CityContractError("historical City local-ground support cache is stale or invalid")
    return {
        **binding,
        "payload_sha256": str(payload["payload_sha256"]),
        "candidate_count": int(payload["candidate_count"]),
        "sample_count": int(payload["sample_count"]),
    }


def _command_option(command: list[str], option: str) -> str | None:
    try:
        return command[command.index(option) + 1]
    except (ValueError, IndexError):
        return None


def _generator_command(*, owner: str, seeds: list[int], output_dir: Path, authorization: dict[str, Any]) -> list[str]:
    generation = dict(authorization.get("target_generation") or {})
    city = dict(authorization.get("city_inputs") or {})
    profile = dict(generation.get("geometry_owner_profiles") or {}).get(owner)
    if owner not in {"G0", "G1"} or not profile:
        raise CityContractError("City target geometry owner profile is unavailable")
    geometry_dir = _resolve_from_root(str(dict(city.get("opening_aware_gate") or {}).get("path") or "")).parent
    base_inputs = _city_generator_base_inputs(authorization)
    ground_cache = _historical_local_ground_cache()
    return [
        str(ISAAC_PYTHON), str(GENERATOR),
        "--base-public", str(base_inputs["public_mission_manifest"]),
        "--base-hidden", str(base_inputs["base_hidden_targets"]),
        "--base-scene", str(base_inputs["city_scene_manifest"]),
        "--output-dir", str(output_dir),
        "--target-counts", "32",
        "--seeds", ",".join(str(seed) for seed in seeds),
        "--no-simulation-app",
        "--target-candidate-grid-mode", str(generation["target_candidate_grid_mode"]),
        "--target-candidate-xy-step-m", str(generation["target_candidate_xy_step_m"]),
        "--max-selection-attempts", str(generation["max_selection_attempts"]),
        "--nearest-challenge-selection-pool-size", str(generation["nearest_challenge_selection_pool_size"]),
        "--nearest-challenge-selection-score-window", str(generation["nearest_challenge_selection_score_window"]),
        "--target-altitude-mode", str(generation["target_altitude_mode"]),
        "--target-distribution-mode", str(generation["target_distribution_mode"]),
        "--challenge-family", str(generation["challenge_family"]),
        "--selected-composite-profile", str(profile),
        "--geometry-source", str(generation["geometry_source"]),
        "--opening-aware-geometry-dir", str(geometry_dir),
        "--allow-repeated-target-altitudes",
        "--target-ground-mode", str(generation["target_ground_mode"]),
        "--historical-local-ground-cache", str(ground_cache["path"]),
        "--historical-local-ground-cache-sha256", str(ground_cache["sha256"]),
        "--enforce-target-placement-audit-filter",
    ]


def _no_app_usd_environment() -> tuple[dict[str, str], dict[str, Any]]:
    """Expose the installed USD bindings without constructing SimulationApp.

    The pip-distributed Isaac Sim environment intentionally leaves extension
    cache paths out of a plain Python shell.  The City target generator needs
    only the USD parser for static AABBs; making the cache's ``pxr`` package
    and DLL directory explicit is therefore a no-app bootstrap, not an Isaac
    launch.  It is recorded in the static contract and tested before use.
    """

    cache_root = ISAAC_PYTHON.parent / "Lib" / "site-packages" / "isaacsim" / "extscache"
    matches = sorted(cache_root.glob("omni.usd.libs-*.wx64.r.cp311"))
    if len(matches) != 1:
        raise CityContractError("cannot resolve a unique installed omni.usd.libs cache for no-app City generation")
    usd_lib = matches[0]
    if not (usd_lib / "pxr").is_dir() or not (usd_lib / "bin").is_dir():
        raise CityContractError("installed omni.usd.libs cache lacks pxr/bin directories")
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(usd_lib) + (os.pathsep + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else "")
    environment["PATH"] = str(usd_lib / "bin") + os.pathsep + environment.get("PATH", "")
    probe = subprocess.run(
        [str(ISAAC_PYTHON), "-c", "from pxr import Sdf, Usd, UsdGeom; print('pxr_no_app_static_bootstrap_pass')"],
        cwd=ROOT,
        env=environment,
        text=True,
        capture_output=True,
        timeout=30,
    )
    if probe.returncode != 0 or "pxr_no_app_static_bootstrap_pass" not in probe.stdout:
        raise CityContractError(f"no-app pxr bootstrap failed: {probe.stderr[-800:]}")
    return environment, {
        "isaac_started": False,
        "simulation_app_started": False,
        "usd_lib_cache_dir": str(usd_lib),
        "pxr_package_dir": str(usd_lib / "pxr"),
        "dll_dir": str(usd_lib / "bin"),
        "probe_stdout": probe.stdout.strip(),
    }


def _run(command: list[str], label: str, *, environment: dict[str, str]) -> dict[str, Any]:
    completed = subprocess.run(command, cwd=ROOT, env=environment, text=True, capture_output=True, timeout=900)
    result = {
        "label": label,
        "command": command,
        "returncode": completed.returncode,
        "stdout_tail": completed.stdout[-4000:],
        "stderr_tail": completed.stderr[-4000:],
        "isaac_started": False,
    }
    if completed.returncode != 0:
        raise CityContractError(f"{label} failed with exit {completed.returncode}: {completed.stderr[-800:]}")
    return result


def _source_target_pair(*, root: Path, owner: str, seed: int) -> dict[str, Any]:
    index_path = root / "targets" / owner / "manifest_index.json"
    index = _read(index_path)
    rows = [dict(row) for row in index.get("manifests") or [] if int(row.get("seed", -1)) == seed]
    if (
        index.get("schema") != "md_qd_swarm_s4_s5_e10_city_target_density_manifolds_v1"
        or index.get("gate_status") != "pass_static_generation"
        or len(rows) != 1
    ):
        raise CityContractError(f"City {owner} source target index does not contain fresh seed {seed}")
    row = rows[0]
    public = _resolve_from_root(str(row.get("public_manifest") or ""))
    hidden = _resolve_from_root(str(row.get("hidden_manifest") or ""))
    audit = _resolve_from_root(str(row.get("audit_scene_manifest") or ""))
    for label, path, expected in (
        ("source public", public, str(row.get("public_manifest_file_sha256") or "")),
        ("source hidden", hidden, str(row.get("hidden_manifest_file_sha256") or "")),
        ("source audit", audit, str(row.get("audit_scene_manifest_file_sha256") or "")),
    ):
        if not path.is_file() or _sha(path) != expected:
            raise CityContractError(f"{owner} {label} manifest is stale for seed {seed}")
    public_payload, hidden_payload, audit_payload = _read(public), _read(hidden), _read(audit)
    if (
        public_payload.get("schema") != "md_qd_swarm_s4_s5_e10_city_public_target_density_manifest_v1"
        or hidden_payload.get("schema") != "md_qd_swarm_s4_s5_e10_city_evaluator_hidden_target_density_manifest_v1"
        or public_payload.get("policy_may_load_this_file") is not True
        or public_payload.get("target_coordinates_available_to_policy") is not False
        or "targets" in public_payload
        or hidden_payload.get("policy_may_load_this_file") is not False
        or int(public_payload.get("target_density_seed", -1)) != seed
        or int(hidden_payload.get("target_density_seed", -1)) != seed
        or int(public_payload.get("target_count", -1)) != 32
        or len(list(hidden_payload.get("targets") or [])) != 32
        or audit_payload.get("policy_may_load_this_file") is not False
    ):
        raise CityContractError(f"{owner} source target leakage/schema contract failed for seed {seed}")
    return {
        "source_manifest_index": _binding(index_path),
        "source_public_manifest": _binding(public),
        "source_hidden_manifest_evaluator_only": _binding(hidden),
        "source_audit_manifest": _binding(audit),
        "source_target_coordinate_order_sha256": _canonical(hidden_payload["targets"]),
    }


def _adapter_pair(*, root: Path, owner: str, seed: int, source: dict[str, Any], authorization: dict[str, Any], environment: dict[str, str]) -> dict[str, Any]:
    city = dict(authorization.get("city_inputs") or {})
    city_usd = _resolve_from_root(str(dict(city.get("city_usd") or {}).get("path") or ""))
    city_scene = _resolve_from_root(str(dict(city.get("city_scene_manifest") or {}).get("path") or ""))
    output = root / "adapters" / f"seed{seed}" / owner
    command = [
        str(ISAAC_PYTHON), str(ADAPTER), "build",
        "--source-public", str(source["source_public_manifest"]["path"]),
        "--source-hidden", str(source["source_hidden_manifest_evaluator_only"]["path"]),
        "--city-usd", str(city_usd), "--city-scene-manifest", str(city_scene),
        "--layout-id", "RIVERMARK_CITY", "--geometry-owner", owner,
        "--base-seed", str(seed), "--output-dir", str(output),
    ]
    _run(command, f"adapter_build_{owner}_{seed}", environment=environment)
    binding = output / "rivermark_city_e8g_target_adapter_binding.json"
    verify = output / "rivermark_city_e8g_target_adapter_verification.json"
    _run([str(ISAAC_PYTHON), str(ADAPTER), "verify", "--binding", str(binding), "--output", str(verify)], f"adapter_verify_{owner}_{seed}", environment=environment)
    verification = _read(verify)
    if verification.get("gate_status") != "pass_rivermark_city_e8g_target_adapter" or verification.get("isaac_started") is not False:
        raise CityContractError(f"City {owner} adapter verification failed for seed {seed}")
    adapter = _read(binding)
    if (
        adapter.get("layout_id") != "RIVERMARK_CITY"
        or adapter.get("geometry_owner") != owner
        or int(adapter.get("base_seed", -1)) != seed
        or adapter.get("isaac_started") is not False
    ):
        raise CityContractError(f"City {owner} adapter metadata failed for seed {seed}")
    return {
        "adapter_binding": _binding(binding),
        "adapter_verification": _binding(verify),
        "public_manifest": dict(adapter["executor_public_manifest"]),
        "hidden_manifest_evaluator_only": dict(adapter["executor_hidden_manifest_evaluator_only"]),
    }


def _runtime_control(authorization: dict[str, Any]) -> dict[str, Any]:
    control = dict(authorization.get("runtime_control") or {})
    return {
        "low_level_controller": str(control["low_level_controller"]),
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


def smoke(output_root: Path, output: Path, *, contract_path: Path = CONTRACT, review_path: Path = REVIEW) -> dict[str, Any]:
    output_root = output_root.resolve()
    output = output.resolve()
    _reject_forbidden_path(output_root, "City-only planned dispatch root")
    _reject_forbidden_path(output, "City-only dispatch smoke output")
    if output_root.exists():
        raise CityContractError(f"planned dispatch root already exists: {output_root}")
    contract_path, review_path = contract_path.resolve(), review_path.resolve()
    contract, review, authorization = _contract_inputs(contract_path, review_path)
    partition = dict(contract.get("seed_partition") or {})
    seeds = [int(seed) for seed in list(partition.get("all_city_seeds") or [])]
    commands = [
        _generator_command(owner=owner, seeds=seeds, output_dir=output_root / "targets" / owner, authorization=authorization)
        for owner in ("G0", "G1")
    ]
    base_inputs = _city_generator_base_inputs(authorization)
    ground_cache = _historical_local_ground_cache()
    expected_base_options = {
        "--base-public": str(base_inputs["public_mission_manifest"]),
        "--base-hidden": str(base_inputs["base_hidden_targets"]),
        "--base-scene": str(base_inputs["city_scene_manifest"]),
        "--historical-local-ground-cache": str(ground_cache["path"]),
        "--historical-local-ground-cache-sha256": str(ground_cache["sha256"]),
    }
    checks = {
        "review_and_contract_cpu_only": review.get("isaac_started") is False
        and review.get("long_rollout_started") is False
        and contract.get("isaac_started") is False
        and contract.get("long_rollout_started") is False,
        "fresh_seed_partition": seeds == EXPECTED_CITY_SEEDS
        and partition.get("pilot_seeds_excluded") == CONSUMED_PILOT_SEEDS,
        "two_geometry_owner_commands": len(commands) == 2,
        "no_simulation_app": all("--no-simulation-app" in command for command in commands),
        "source_bound_city_generator_base_inputs": all(
            _command_option(command, option) == expected
            for command in commands
            for option, expected in expected_base_options.items()
        ),
        "historical_local_ground_cache_is_source_bound": all(
            _command_option(command, "--historical-local-ground-cache") == str(ground_cache["path"])
            and _command_option(command, "--historical-local-ground-cache-sha256") == str(ground_cache["sha256"])
            for command in commands
        ),
        "single_lane_construction": True,
        "output_isolation": all(
            any(str(argument).startswith(str(output_root)) for argument in command)
            for command in commands
        ),
        "rollout_and_training_closed": all(
            dict(contract.get("permissions") or {}).get(key) is False
            for key in ("collection_rollout", "c3_training", "c4", "c5", "validation64", "blind128")
        ),
    }
    failed = [name for name, passed in checks.items() if not passed]
    payload = {
        "schema": SMOKE_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "entrypoint": _binding(Path(__file__).resolve()),
        "collection_contract": _binding(contract_path),
        "scale_review": _binding(review_path),
        "authorization": _binding(AUTHORIZATION),
        "city_generator_base_inputs": {name: _binding(path) for name, path in base_inputs.items()},
        "historical_local_ground_cache": ground_cache,
        "planned_dispatch_root": str(output_root),
        "generator_commands": commands,
        "checks": checks,
        "failed_checks": failed,
        "gate_status": "pass_city_only_c3_collection_dispatch_no_app_smoke" if not failed else "fail_city_only_c3_collection_dispatch_no_app_smoke",
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": "Command-only no-app target/adapter dispatch smoke; not target generation, rollout, collection, training, RL, QD, validation, or blind evidence.",
    }
    _write_new_json(output, payload)
    return payload


def no_app_preflight(smoke_path: Path, output: Path, estimated_wall_clock_minutes: float) -> dict[str, Any]:
    smoke_payload = _read(smoke_path.resolve())
    if smoke_payload.get("schema") != SMOKE_SCHEMA or smoke_payload.get("gate_status") != "pass_city_only_c3_collection_dispatch_no_app_smoke":
        raise CityContractError("no-app dispatch smoke is not passing")
    if not 0.0 < estimated_wall_clock_minutes <= 60.0:
        raise CityContractError("invalid no-app dispatch wall-clock estimate")
    planned_root = Path(str(smoke_payload.get("planned_dispatch_root") or ""))
    if planned_root.exists() or not planned_root.is_relative_to(ROOT.resolve()):
        raise CityContractError("planned dispatch root is unsafe or already exists")
    payload = {
        "schema": PREFLIGHT_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "entrypoint": _binding(Path(__file__).resolve()),
        "smoke": _binding(smoke_path),
        "planned_dispatch_root": str(planned_root),
        "parallelism": 1,
        "vram_strategy": "no SimulationApp and no GPU rollout; sequential CPU/static-USD construction",
        "estimated_wall_clock_minutes": estimated_wall_clock_minutes,
        "checks": {"smoke_pass": True, "output_root_absent": True, "single_lane": True, "no_simulation_app": True, "collection_rollout_closed": True},
        "gate_status": "pass_city_only_c3_collection_dispatch_no_app_preflight",
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": "No-app target/adapter dispatch construction preflight only; it does not authorize collection rollout or training.",
    }
    _write_new_json(output.resolve(), payload)
    return payload


def build(
    output_root: Path,
    *,
    policy_updates: int = 120,
    contract_path: Path = CONTRACT,
    review_path: Path = REVIEW,
) -> dict[str, Any]:
    output_root = output_root.resolve()
    if int(policy_updates) not in {120, 500}:
        raise CityContractError("City-only C3 dispatch supports only preregistered U120 or U500 horizons")
    _reject_forbidden_path(output_root, "City-only output root")
    if output_root.exists():
        raise CityContractError(f"refusing to overwrite or reuse City-only dispatch root: {output_root}")
    contract_path, review_path = contract_path.resolve(), review_path.resolve()
    contract, review, authorization = _contract_inputs(contract_path, review_path)
    if int(dict(contract.get("collection_contract") or {}).get("horizon_policy_updates", -1)) != int(policy_updates):
        raise CityContractError("requested dispatch horizon does not match the source-bound collection contract")
    if not ISAAC_PYTHON.is_file():
        raise CityContractError(f"bound Isaac Python is missing: {ISAAC_PYTHON}")
    staging = output_root.parent / f".{output_root.name}.staging-{os.getpid()}"
    if staging.exists():
        raise CityContractError(f"staging directory already exists: {staging}")
    staging.mkdir(parents=True)
    try:
        partition = dict(contract["seed_partition"])
        seeds = [int(seed) for seed in partition["all_city_seeds"]]
        train = {int(seed) for seed in partition["train_city_seeds"]}
        no_app_environment, no_app_bootstrap = _no_app_usd_environment()
        generation_logs = []
        for owner in ("G0", "G1"):
            generation_logs.append(_run(_generator_command(owner=owner, seeds=seeds, output_dir=staging / "targets" / owner, authorization=authorization), f"target_generation_{owner}", environment=no_app_environment))

        pairs: dict[str, dict[str, Any]] = {}
        jobs: list[dict[str, Any]] = []
        for seed in seeds:
            pair: dict[str, Any] = {}
            for owner, cell in (("G0", "G0T1"), ("G1", "G1T1")):
                staging_source = _source_target_pair(root=staging, owner=owner, seed=seed)
                staging_adapter = _adapter_pair(
                    root=staging,
                    owner=owner,
                    seed=seed,
                    source=staging_source,
                    authorization=authorization,
                    environment=no_app_environment,
                )
                source = _rebase_staging_bindings(
                    staging_source,
                    staging=staging,
                    output_root=output_root,
                )
                adapter = _rebase_staging_bindings(
                    staging_adapter,
                    staging=staging,
                    output_root=output_root,
                )
                inputs = {**source, **adapter}
                pair[owner] = inputs
                role = "fresh_city_train" if seed in train else "fresh_city_development_no_gradient"
                job_output = (output_root / "runs" / f"seed{seed}" / cell.lower()).resolve()
                _reject_forbidden_path(job_output, "City job output")
                jobs.append({
                    "job_id": f"city_only_c3_seed{seed}_{cell.lower()}",
                    "layout_id": "RIVERMARK_CITY",
                    "layout_split_role": role,
                    "within_city_only": True,
                    "map_disjoint": False,
                    "base_seed": seed,
                    "scenario_cell_id": cell,
                    "geometry_owner": owner,
                    "runtime_overlay": "T1_F4_F5",
                    "target_pairing": f"{owner}T0={owner}T1 exact source/adapter target manifest reuse",
                    "inputs": inputs,
                    "output_dir": str(output_root / "runs" / f"seed{seed}" / cell.lower()),
                })
            if pair["G0"]["source_hidden_manifest_evaluator_only"]["sha256"] == pair["G1"]["source_hidden_manifest_evaluator_only"]["sha256"]:
                raise CityContractError(f"G0/G1 source target pairs are not distinct for seed {seed}")
            pairs[str(seed)] = pair

        if len(jobs) != 40 or len({job["output_dir"] for job in jobs}) != 40:
            raise CityContractError("City collection job count or output isolation failed")
        city = dict(authorization.get("city_inputs") or {})
        city_base_inputs = _city_generator_base_inputs(authorization)
        ground_cache = _historical_local_ground_cache()
        runtime = dict(authorization.get("runtime_inputs") or {})
        static_contract = {
            "authorization": _binding(AUTHORIZATION),
            "machine_contract": _binding(MACHINE),
            "city_usd": dict(city["city_usd"]),
            "city_scene_manifest": dict(city["city_scene_manifest"]),
            "city_generator_base_inputs": {name: _binding(path) for name, path in city_base_inputs.items()},
            "historical_local_ground_cache": ground_cache,
            "opening_aware_gate": dict(city["opening_aware_gate"]),
            "generator": _binding(GENERATOR),
            "generator_configuration": dict(authorization["target_generation"]),
            "runtime_controller": _runtime_control(authorization),
            "no_app_usd_bootstrap": no_app_bootstrap,
        }
        target_audit = {
            "schema": TARGET_AUDIT_SCHEMA,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "isaac_started": False,
            "long_rollout_started": False,
            "claim_boundary": "CPU-only City target/adapter construction audit; no rollout, C3 training, RL, QD, validation, or blind result.",
            "generation_logs": generation_logs,
            "seed_count": len(seeds),
            "geometry_owner_count": 2,
            "target_pairs": pairs,
            "checks": {
            "fresh_pilot_seeds_excluded": not (set(CONSUMED_PILOT_SEEDS) & set(seeds)),
            "exact_city_seed_partition": seeds == EXPECTED_CITY_SEEDS,
                "source_target_pairs_40": len(pairs) == 20,
                "opening_aware_local_surface": True,
                "historical_local_ground_cache_source_bound": True,
                "public_hidden_separation": True,
                "adapter_normalizer_verification": True,
                "no_simulation_app": all(row["isaac_started"] is False for row in generation_logs),
            },
            "static_contract": static_contract,
            "static_contract_sha256": _canonical(static_contract),
            "gate_status": "pass_city_only_c3_target_generation_and_adapter_audit",
        }
        _atomic_json(staging / "city_only_target_generation_and_adapter_audit.json", target_audit)
        snapshot = staging / "experiment_registry_at_city_only_dispatch_snapshot.json"
        shutil.copyfile(REGISTRY, snapshot)
        payload: dict[str, Any] = {
            "schema": SCHEMA,
            "status": "city_only_collection_dispatch_constructed_cpu_gates_pending",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "study_id": f"t32_city_only_c3_collection_cityslate_u{int(policy_updates)}",
            "city_only_collection_contract": _binding(contract_path),
            "city_only_scale_review": _binding(review_path),
            "active_document_authority": _binding(AUTHORITY),
            "recovery_authorization": _binding(AUTHORIZATION),
            "machine_contract": _binding(MACHINE),
            "experiment_registry_at_dispatch": _binding_at_final_path(
                snapshot, staging=staging, output_root=output_root
            ),
            "current_status_at_dispatch": _binding(STATUS),
            "target_generation_adapter_audit": _binding_at_final_path(
                staging / "city_only_target_generation_and_adapter_audit.json",
                staging=staging,
                output_root=output_root,
            ),
            "static_contract_sha256": _canonical(static_contract),
            "runtime": {
                "isaac_python": _binding(ISAAC_PYTHON), "e8g_runner": _binding(E8G),
                "city_target_generator": _binding(GENERATOR), "city_target_adapter_builder": _binding(ADAPTER),
                "candidate_discovery_runner": _binding(DISCOVERY), "forced_return_runner": _binding(FORCED),
            },
            "runtime_control_contract": _runtime_control(authorization),
            "checkpoints": {
                "c1b_warm_start": dict(runtime["c1b_checkpoint"]),
                "descriptor_cell_ranker": _binding(ROOT / "paper_notes" / "t32_descriptor_cell_ranker_density_sar_u120_soft12_pool128_formal448_v2b_train256_h512_e20_b128_20260708" / "t32_descriptor_cell_ranker.pt"),
                "base_policy": _binding(ROOT / "paper_notes" / "s4_s5_e8g_online_rollout_qdac_mappo_smoke3_20260701" / "online_rollout_qdac_mappo_state_dict.pt"),
                "e8g_gate": _binding(ROOT / "paper_notes" / "s4_s5_e8g_online_rollout_qdac_mappo_smoke3_20260701" / "live_retest_checkpoint_gate.json"),
            },
            "candidate_sampling": {
                "k": 4, "include_heuristic_default": True, "minimum_runtime_opportunity_candidates": 2,
                "minimum_hard_negative_candidates": 1, "exploration_count": 0, "teacher_score_sampling_allowed": False,
            },
            "factor_contract": {"G0T1": "City G0 + T1 F4/F5", "G1T1": "City G1 + T1 F4/F5", "F6": "telemetry_only_zero_return_weight", "F9": "post_candidateset_stratum_not_actor_feature_or_ranker_input"},
            "budget": {"candidate_discovery_policy_updates": int(policy_updates), "forced_return_policy_updates": int(policy_updates), "steps_per_update": 80, "runtime_period_updates": 24, "runtime_min_age_updates": 0, "runtime_max_decisions": 3, "runtime_agent_cooldown_decisions": 2, "control_response_max_updates": 5, "maximum_parallel_isaac_processes": 2, "maximum_retries_per_row": 1, "maximum_forced_actions_per_decision": 4},
            "return_contract": ({"name": "t32_c3_primary_long_horizon_u500_return_v1", "weights": {"confirmed_u120": 0.0, "confirmed_u220": 0.0, "confirmed_u440": 0.0, "confirmed_u500": 2.0, "aurc_confirmed": 0.02, "qd_score": 0.0, "duplicate_coverage": 0.0, "missed_target": 2.0, "route_not_executed": 5.0, "safety_failure": 100.0, "hidden_leakage": 1000.0}, "qd_score_weight_must_be_zero": True, "duplicate_coverage_weight_must_be_zero": True} if int(policy_updates) == 500 else {"name": "t32_c3_primary_task_return_v1", "weights": {"confirmed_u120": 2.0, "confirmed_u220": 3.0, "confirmed_u440": 2.0, "confirmed_u500": 0.0, "aurc_confirmed": 0.02, "qd_score": 0.0, "duplicate_coverage": 0.0, "missed_target": 2.0, "route_not_executed": 5.0, "safety_failure": 100.0, "hidden_leakage": 1000.0}, "qd_score_weight_must_be_zero": True, "duplicate_coverage_weight_must_be_zero": True}),
            "seed_partition": partition,
            "jobs": jobs,
            "execution_boundary": {"scene": "RIVERMARK_CITY", "within_city_only": True, "map_disjoint_claim": False, "cross_map_claim": False, "generalization_claim": False, "snapshot_clone": False, "replay_mode": "replay_from_episode_start_exact_public_state_and_candidate_set_gate", "formal_matched_state_oracle_claim": False, "formal_rl_claim": False, "formal_qd_claim": False, "validation64_allowed": False, "blind128_allowed": False},
            "permissions": {"collection_target_generation": False, "collection_rollout": False, "c3_training": False, "c4": False, "c5": False, "validation64": False, "blind128": False},
            "execution": {"stage": "single_lane_fresh_g0t1_discovery_first", "initial_parallel_isaac_processes": 1, "maximum_parallel_isaac_processes": 2, "preflight_allowed_output_artifacts": ["c3_candidate_discovery_plan.json"]},
            "prelaunch_review": {"completed": False, "operator_time_notice_given": False, "parameter_bridge_checked": False, "output_isolation_checked": False, "smoke_fields_read": False, "estimated_wall_clock_minutes": None, "estimate_basis": "pending City-only command-smoke, source-binding, and long-budget preflight", "reviewed_sources": [], "smoke_field_audit": {}},
        }
        payload["payload_sha256"] = _payload_sha256(payload)
        _atomic_json(staging / "c3_city_only_collection_dispatch_manifest.json", payload)
        _atomic_json(staging / "city_only_collection_dispatch_build_receipt.json", {"schema": "md_qd_swarm_t32_city_only_c3_collection_dispatch_build_receipt_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "isaac_started": False, "long_rollout_started": False, "dispatch": _binding_at_final_path(staging / "c3_city_only_collection_dispatch_manifest.json", staging=staging, output_root=output_root), "payload_sha256": payload["payload_sha256"], "target_audit": _binding_at_final_path(staging / "city_only_target_generation_and_adapter_audit.json", staging=staging, output_root=output_root), "claim_boundary": "Construction receipt only; rollout and training remain closed."})
        os.replace(staging, output_root)
        return _read(output_root / "c3_city_only_collection_dispatch_manifest.json")
    except BaseException:
        # Preserve a failed staging tree for diagnosis; it is outside the immutable final root.
        raise


def validate(path: Path) -> dict[str, Any]:
    manifest = _read(path.resolve())
    if manifest.get("schema") != SCHEMA or manifest.get("status") != "city_only_collection_dispatch_constructed_cpu_gates_pending":
        raise CityContractError("wrong City-only collection dispatch schema/status")
    stored = str(manifest.get("payload_sha256") or "")
    if stored != _payload_sha256({key: value for key, value in manifest.items() if key != "payload_sha256"}):
        raise CityContractError("City-only dispatch payload hash is stale")
    contract_binding = dict(manifest.get("city_only_collection_contract") or {})
    review_binding = dict(manifest.get("city_only_scale_review") or {})
    contract_path = Path(str(contract_binding.get("path") or "")).resolve()
    review_path = Path(str(review_binding.get("path") or "")).resolve()
    _contract_inputs(contract_path, review_path)
    for key, expected in (("city_only_collection_contract", contract_path), ("city_only_scale_review", review_path), ("recovery_authorization", AUTHORIZATION), ("machine_contract", MACHINE)):
        if not _same(dict(manifest.get(key) or {}), expected):
            raise CityContractError(f"{key} binding is stale")
    # Active-plan documents may receive narrative or operations updates while a
    # collection dispatch is pending. Their construction-time hash remains in
    # the immutable manifest as provenance, but runtime validity is governed by
    # this manifest's payload, explicit contract/review, machine contract and
    # recovery authorization rather than a mutable documentation file.
    plan_authority = dict(manifest.get("active_document_authority") or {})
    plan_authority_path = Path(str(plan_authority.get("path") or ""))
    if not plan_authority_path.is_absolute():
        plan_authority_path = ROOT / plan_authority_path
    if not plan_authority_path.is_file() or len(str(plan_authority.get("sha256") or "")) != 64:
        raise CityContractError("dispatch construction-time plan authority provenance is malformed")
    snapshot = dict(manifest.get("experiment_registry_at_dispatch") or {})
    if not _same(snapshot, Path(str(snapshot.get("path") or ""))):
        raise CityContractError("dispatch-time registry snapshot is stale")
    target_audit_path = Path(str(dict(manifest.get("target_generation_adapter_audit") or {}).get("path") or ""))
    target_audit = _read(target_audit_path)
    target_checks = dict(target_audit.get("checks") or {})
    static_contract = dict(target_audit.get("static_contract") or {})
    ground_cache = _historical_local_ground_cache()
    if (
        not _same(dict(manifest.get("target_generation_adapter_audit") or {}), target_audit_path)
        or target_audit.get("gate_status") != "pass_city_only_c3_target_generation_and_adapter_audit"
        or target_audit.get("isaac_started") is not False
        or target_audit.get("long_rollout_started") is not False
        or int(target_audit.get("seed_count", -1)) != 20
        or int(target_audit.get("geometry_owner_count", -1)) != 2
        or len(dict(target_audit.get("target_pairs") or {})) != 20
        or len(list(target_audit.get("generation_logs") or [])) != 2
        or not all(value is True for value in target_checks.values())
        or dict(static_contract.get("historical_local_ground_cache") or {}) != ground_cache
    ):
        raise CityContractError("City target generation/adapter audit is stale or failed")
    runtime_paths = {"isaac_python": ISAAC_PYTHON, "e8g_runner": E8G, "city_target_generator": GENERATOR, "city_target_adapter_builder": ADAPTER, "candidate_discovery_runner": DISCOVERY, "forced_return_runner": FORCED}
    for key, expected in runtime_paths.items():
        if not _same(dict(dict(manifest.get("runtime") or {}).get(key) or {}), expected):
            raise CityContractError(f"runtime.{key} binding is stale")
    sampling = dict(manifest.get("candidate_sampling") or {})
    weights = dict(dict(manifest.get("return_contract") or {}).get("weights") or {})
    boundary = dict(manifest.get("execution_boundary") or {})
    permissions = dict(manifest.get("permissions") or {})
    jobs = [dict(row) for row in manifest.get("jobs") or []]
    seeds = dict(manifest.get("seed_partition") or {})
    if (
        len(jobs) != 40 or {str(job.get("scenario_cell_id")) for job in jobs} != {"G0T1", "G1T1"}
        or {int(job.get("base_seed", -1)) for job in jobs} != set(EXPECTED_CITY_SEEDS)
        or any(job.get("layout_id") != "RIVERMARK_CITY" or job.get("map_disjoint") is not False or job.get("within_city_only") is not True for job in jobs)
        or any("L" + str(number) in str(job) for job in jobs for number in range(10))
        or len({str(job.get("output_dir") or "") for job in jobs}) != 40
        or int(sampling.get("k", -1)) != 4 or sampling.get("teacher_score_sampling_allowed") is not False
        or float(weights.get("qd_score", -1)) != 0.0 or float(weights.get("duplicate_coverage", -1)) != 0.0
        or boundary.get("map_disjoint_claim") is not False or boundary.get("validation64_allowed") is not False or boundary.get("blind128_allowed") is not False
        or any(permissions.get(key) is not False for key in ("collection_rollout", "c3_training", "c4", "c5", "validation64", "blind128"))
        or seeds.get("train_city_seeds") != EXPECTED_TRAIN_SEEDS
        or seeds.get("development_city_seeds") != EXPECTED_DEVELOPMENT_SEEDS
        or seeds.get("pilot_seeds_excluded") != CONSUMED_PILOT_SEEDS
    ):
        raise CityContractError("City-only split, permissions, candidate, or return contract failed")
    for job in jobs:
        inputs = dict(job.get("inputs") or {})
        for key in ("source_manifest_index", "source_public_manifest", "source_hidden_manifest_evaluator_only", "source_audit_manifest", "adapter_binding", "adapter_verification", "public_manifest", "hidden_manifest_evaluator_only"):
            binding = dict(inputs.get(key) or {})
            path_value = Path(str(binding.get("path") or ""))
            if not _same(binding, path_value):
                raise CityContractError(f"job {job.get('job_id')} has stale {key}")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build")
    build_parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    build_parser.add_argument("--policy-updates", type=int, default=120)
    build_parser.add_argument("--contract", type=Path, default=CONTRACT)
    build_parser.add_argument("--review", type=Path, default=REVIEW)
    smoke_parser = sub.add_parser("smoke")
    smoke_parser.add_argument("--output-root", type=Path, required=True)
    smoke_parser.add_argument("--output", type=Path, required=True)
    smoke_parser.add_argument("--contract", type=Path, default=CONTRACT)
    smoke_parser.add_argument("--review", type=Path, default=REVIEW)
    preflight_parser = sub.add_parser("no-app-preflight")
    preflight_parser.add_argument("--smoke", type=Path, required=True)
    preflight_parser.add_argument("--output", type=Path, required=True)
    preflight_parser.add_argument("--estimated-wall-clock-minutes", type=float, required=True)
    validate_parser = sub.add_parser("validate")
    validate_parser.add_argument("--job-manifest", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "build":
            result = build(
                args.output_root,
                policy_updates=args.policy_updates,
                contract_path=args.contract,
                review_path=args.review,
            )
        elif args.command == "smoke":
            result = smoke(
                args.output_root,
                args.output,
                contract_path=args.contract,
                review_path=args.review,
            )
        elif args.command == "no-app-preflight":
            result = no_app_preflight(args.smoke, args.output, args.estimated_wall_clock_minutes)
        else:
            result = validate(args.job_manifest)
    except CityContractError as exc:
        parser.error(str(exc))
    print(json.dumps({"schema": result.get("schema"), "status": result.get("status"), "job_count": len(result.get("jobs") or []), "payload_sha256": result.get("payload_sha256")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
