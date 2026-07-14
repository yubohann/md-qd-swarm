"""Fail-closed static admission audit for an old-Rivermark-city C3 target pair."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_t32_rivermark_city_e8g_target_adapter import verify as verify_adapter


SCHEMA = "md_qd_swarm_t32_rivermark_city_recovery_target_pair_audit_v2"
SEARCH_LAYERS_M = (9.0, 11.0, 13.0, 15.0)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _atomic_write_new(path: Path, value: dict[str, Any]) -> None:
    if path.exists():
        raise ValueError(f"refusing to overwrite immutable target audit: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", delete=False, dir=path.parent) as handle:
            temp = Path(handle.name)
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
        temp = None
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def _target_row(
    name: str,
    index_path: Path,
    public_path: Path,
    hidden_path: Path,
    audit_path: Path,
    adapter_binding_path: Path,
    authorization: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    index = _read(index_path)
    public, hidden, audit = _read(public_path), _read(hidden_path), _read(audit_path)
    errors: list[str] = []
    targets = [[float(v) for v in row[:3]] for row in list(hidden.get("targets") or []) if isinstance(row, list) and len(row) >= 3]
    audit_targets = list(dict(audit.get("mission_semantics") or {}).get("targets") or [])
    if public.get("schema") != "md_qd_swarm_s4_s5_e10_city_public_target_density_manifest_v1":
        errors.append(f"{name}: public schema mismatch")
    if hidden.get("schema") != "md_qd_swarm_s4_s5_e10_city_evaluator_hidden_target_density_manifest_v1":
        errors.append(f"{name}: hidden schema mismatch")
    if public.get("policy_may_load_this_file") is not True or public.get("target_coordinates_available_to_policy") is not False or "targets" in public:
        errors.append(f"{name}: public leakage contract failed")
    if hidden.get("policy_may_load_this_file") is not False or hidden.get("planner_may_load_this_file") is not False:
        errors.append(f"{name}: hidden leakage contract failed")
    if int(public.get("target_count", -1)) != 32 or int(hidden.get("target_count", -1)) != 32 or len(targets) != 32:
        errors.append(f"{name}: target count is not 32")
    generation = dict(authorization.get("target_generation") or {})
    constraints = dict(index.get("constraints") or {})
    expected_profile = str(dict(generation.get("geometry_owner_profiles") or {}).get(name) or "")
    required_generation = {
        "geometry_source": "opening_aware",
        "target_distribution_mode": "nearest_challenge",
        "target_ground_mode": "local_drivable_surface",
        "target_candidate_grid_mode": "dense",
        "target_candidate_xy_step_m": 4.0,
        "challenge_family": "f1_f6_composite",
        "selected_composite_profile": expected_profile,
        "allow_repeated_target_altitudes": True,
        "max_selection_attempts": 8,
    }
    for key, expected in required_generation.items():
        if constraints.get(key) != expected:
            errors.append(f"{name}: generator constraint {key} is {constraints.get(key)!r}, expected {expected!r}")
    if index.get("gate_status") != "pass_static_generation" or len(list(index.get("manifests") or [])) != 1:
        errors.append(f"{name}: generator index is missing a single passing layout")
    else:
        generated = dict(list(index.get("manifests") or [])[0])
        if (
            int(generated.get("seed", -1)) != int(hidden.get("target_density_seed", -1))
            or str(generated.get("public_manifest_file_sha256") or "") != _sha(public_path)
            or str(generated.get("hidden_manifest_file_sha256") or "") != _sha(hidden_path)
            or str(generated.get("audit_scene_manifest_file_sha256") or "") != _sha(audit_path)
        ):
            errors.append(f"{name}: generator index does not bind the audited target files")
    if len(audit_targets) != len(targets) or audit_targets != list(hidden.get("targets") or []):
        errors.append(f"{name}: audit and hidden target coordinates differ")
    z_values = [row[2] for row in targets]
    compatible = [min(abs(z - layer) for layer in SEARCH_LAYERS_M) <= 3.0 for z in z_values]
    if not z_values or min(z_values) < 6.5:
        errors.append(f"{name}: ground-heavy target distribution")
    if len(set(round(z, 3) for z in z_values)) < 4 or max(z_values, default=0.0) - min(z_values, default=0.0) < 5.0:
        errors.append(f"{name}: insufficient target altitude diversity")
    if sum(compatible) != 32:
        errors.append(f"{name}: a target lacks elevated search-layer support")
    adapter_verification = verify_adapter(adapter_binding_path.resolve())
    if adapter_verification.get("passed") is not True:
        errors.append(f"{name}: active E8g adapter verification failed: {list(adapter_verification.get('errors') or [])}")
    adapter_binding = _read(adapter_binding_path.resolve())
    if (
        str(adapter_binding.get("geometry_owner") or "") != name
        or int(adapter_binding.get("base_seed", -1)) != int(hidden.get("target_density_seed", -1))
        or str(adapter_binding.get("layout_id") or "") != "RIVERMARK_CITY"
    ):
        errors.append(f"{name}: adapter identity differs from City source target pair")
    adapter_source_hidden = dict(adapter_binding.get("source_hidden_manifest_evaluator_only") or {})
    adapter_source_public = dict(adapter_binding.get("source_public_manifest") or {})
    if (
        str(adapter_source_hidden.get("sha256") or "") != _sha(hidden_path)
        or str(adapter_source_public.get("sha256") or "") != _sha(public_path)
    ):
        errors.append(f"{name}: adapter does not bind the audited City source target pair")
    executor_public = dict(adapter_binding.get("executor_public_manifest") or {})
    executor_hidden = dict(adapter_binding.get("executor_hidden_manifest_evaluator_only") or {})
    return ({
        "generator_manifest_index": _binding(index_path),
        "source_public_manifest": _binding(public_path),
        "source_hidden_manifest_evaluator_only": _binding(hidden_path),
        "public_manifest": executor_public,
        "hidden_manifest_evaluator_only": executor_hidden,
        "audit_manifest": _binding(audit_path),
        "adapter_binding": _binding(adapter_binding_path),
        "adapter_verification": adapter_verification,
        "target_count": len(targets),
        "target_z_min_m": min(z_values) if z_values else None,
        "target_z_max_m": max(z_values) if z_values else None,
        "target_z_mean_m": sum(z_values) / len(z_values) if z_values else None,
        "target_unique_z_values_m": sorted(set(round(z, 3) for z in z_values)),
        "elevated_search_layer_support_count": sum(compatible),
        "search_layers_m": list(SEARCH_LAYERS_M),
    }, errors)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorization", type=Path, required=True)
    parser.add_argument("--g0-index", type=Path, required=True)
    parser.add_argument("--g0-public", type=Path, required=True)
    parser.add_argument("--g0-hidden", type=Path, required=True)
    parser.add_argument("--g0-audit", type=Path, required=True)
    parser.add_argument("--g0-adapter-binding", type=Path, required=True)
    parser.add_argument("--g1-public", type=Path, required=True)
    parser.add_argument("--g1-index", type=Path, required=True)
    parser.add_argument("--g1-hidden", type=Path, required=True)
    parser.add_argument("--g1-audit", type=Path, required=True)
    parser.add_argument("--g1-adapter-binding", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    authorization = _read(args.authorization.resolve())
    errors: list[str] = []
    if authorization.get("schema") != "md_qd_swarm_t32_rivermark_city_recovery_authorization_v1":
        errors.append("recovery authorization schema mismatch")
    if not bool(dict(authorization.get("permissions") or {}).get("static_target_generation")):
        errors.append("recovery authorization denies target generation")
    g0, g0_errors = _target_row(
        "G0",
        args.g0_index.resolve(),
        args.g0_public.resolve(),
        args.g0_hidden.resolve(),
        args.g0_audit.resolve(),
        args.g0_adapter_binding.resolve(),
        authorization,
    )
    g1, g1_errors = _target_row(
        "G1",
        args.g1_index.resolve(),
        args.g1_public.resolve(),
        args.g1_hidden.resolve(),
        args.g1_audit.resolve(),
        args.g1_adapter_binding.resolve(),
        authorization,
    )
    errors.extend(g0_errors)
    errors.extend(g1_errors)
    if g0["hidden_manifest_evaluator_only"]["sha256"] == g1["hidden_manifest_evaluator_only"]["sha256"]:
        errors.append("G0 and G1 recovery manifests must be distinct")
    payload = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "authorization": _binding(args.authorization.resolve()),
        "G0": g0,
        "G1": g1,
        "checks": {
            "target_count_32": not any("target count" in item for item in errors),
            "public_hidden_separation": not any("leakage" in item for item in errors),
            "elevated_search_layer_support": not any("elevated search-layer" in item or "ground-heavy" in item for item in errors),
            "distinct_g0_g1_manifests": not any("distinct" in item for item in errors),
            "active_e8g_adapter_schema": not any("adapter" in item for item in errors),
            "generator_profile_and_source_bound": not any("generator" in item for item in errors),
        },
        "errors": errors,
        "passed": not errors,
        "gate_status": "pass_rivermark_city_recovery_target_pair_static_support" if not errors else "fail_rivermark_city_recovery_target_pair_static_support",
        "claim_boundary": "Static target/search-layer compatibility only; no Isaac rollout, C3, RL, QD, validation, or blind evidence.",
        "isaac_started": False,
    }
    _atomic_write_new(args.output.resolve(), payload)
    print(json.dumps({"output": str(args.output.resolve()), "gate_status": payload["gate_status"], "errors": errors}, indent=2))
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
