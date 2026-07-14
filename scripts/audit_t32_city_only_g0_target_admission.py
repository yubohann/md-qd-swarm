"""Fail-closed static admission audit for the fresh City G0T1 C3 pilot."""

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
AUTHORIZATION = ROOT / "T32_SPLIT_PLANS_2026-07-07" / "T32_RIVERMARK_CITY_RECOVERY_AUTHORIZATION_V4_2026-07-13.json"
SEARCH_LAYERS_M = (9.0, 11.0, 13.0, 15.0)
SCHEMA = "md_qd_swarm_t32_city_only_g0_target_admission_audit_v1"


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"missing artifact: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise ValueError(f"refusing to overwrite immutable admission audit: {path}")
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


def audit(
    *,
    index_path: Path,
    public_path: Path,
    hidden_path: Path,
    audit_path: Path,
    adapter_binding_path: Path,
) -> dict[str, Any]:
    from scripts.build_t32_rivermark_city_e8g_target_adapter import verify as verify_adapter

    authorization = _read(AUTHORIZATION)
    index, public, hidden, audit_manifest, adapter = (
        _read(index_path.resolve()),
        _read(public_path.resolve()),
        _read(hidden_path.resolve()),
        _read(audit_path.resolve()),
        _read(adapter_binding_path.resolve()),
    )
    errors: list[str] = []
    targets = list(hidden.get("targets") or [])
    if authorization.get("schema") != "md_qd_swarm_t32_rivermark_city_recovery_authorization_v1":
        errors.append("base City authorization schema mismatch")
    if public.get("schema") != "md_qd_swarm_s4_s5_e10_city_public_target_density_manifest_v1":
        errors.append("source public schema mismatch")
    if hidden.get("schema") != "md_qd_swarm_s4_s5_e10_city_evaluator_hidden_target_density_manifest_v1":
        errors.append("source hidden schema mismatch")
    if public.get("policy_may_load_this_file") is not True or public.get("target_coordinates_available_to_policy") is not False or "targets" in public:
        errors.append("source public manifest leaks target coordinates")
    if hidden.get("policy_may_load_this_file") is not False or hidden.get("planner_may_load_this_file") is not False:
        errors.append("source hidden manifest leakage contract failed")
    if int(public.get("target_count", -1)) != 32 or int(hidden.get("target_count", -1)) != 32 or len(targets) != 32:
        errors.append("target count is not exactly 32")
    seed = int(hidden.get("target_density_seed", -1))
    if seed != 2026079700:
        errors.append("fresh G0 admission must bind target seed 2026079700")
    rows = [dict(row) for row in list(index.get("manifests") or []) if int(row.get("seed", -1)) == seed]
    if index.get("gate_status") != "pass_static_generation" or len(rows) != 1:
        errors.append("generator index does not contain one passing fresh G0 row")
    else:
        row = rows[0]
        for key, path in (
            ("public_manifest_file_sha256", public_path),
            ("hidden_manifest_file_sha256", hidden_path),
            ("audit_scene_manifest_file_sha256", audit_path),
        ):
            if str(row.get(key) or "") != _sha(path.resolve()):
                errors.append(f"generator index has stale {key}")
    constraints = dict(index.get("constraints") or {})
    expected_constraints = {
        "geometry_source": "opening_aware",
        "target_distribution_mode": "nearest_challenge",
        "target_ground_mode": "local_drivable_surface",
        "target_candidate_grid_mode": "dense",
        "target_candidate_xy_step_m": 4.0,
        "challenge_family": "f1_f6_composite",
        "selected_composite_profile": "v4_g0_generator_neutral_base_diag_f1_f2_f3_f4_f5_f6",
        "allow_repeated_target_altitudes": True,
        "max_selection_attempts": 8,
    }
    for key, expected in expected_constraints.items():
        if constraints.get(key) != expected:
            errors.append(f"generator constraint {key} mismatches current City G0 contract")
    audit_targets = list(dict(audit_manifest.get("mission_semantics") or {}).get("targets") or [])
    if audit_targets != targets:
        errors.append("audit-only target coordinates differ from evaluator hidden manifest")
    z_values = [float(row[2]) for row in targets if isinstance(row, list) and len(row) == 3]
    compatible_count = sum(min(abs(value - layer) for layer in SEARCH_LAYERS_M) <= 3.0 for value in z_values)
    if len(z_values) != 32 or compatible_count != 32 or min(z_values, default=0.0) < 6.5:
        errors.append("target-height distribution lacks executable City search-layer support")
    adapter_verification = verify_adapter(adapter_binding_path.resolve())
    if adapter_verification.get("passed") is not True:
        errors.append("active E8g adapter verification failed")
    if (
        adapter.get("layout_id") != "RIVERMARK_CITY"
        or adapter.get("geometry_owner") != "G0"
        or int(adapter.get("base_seed", -1)) != seed
    ):
        errors.append("adapter identity does not match fresh City G0 input")
    if str(dict(adapter.get("source_public_manifest") or {}).get("sha256") or "") != _sha(public_path.resolve()):
        errors.append("adapter source public binding is stale")
    if str(dict(adapter.get("source_hidden_manifest_evaluator_only") or {}).get("sha256") or "") != _sha(hidden_path.resolve()):
        errors.append("adapter source hidden binding is stale")
    public_executor = dict(adapter.get("executor_public_manifest") or {})
    hidden_executor = dict(adapter.get("executor_hidden_manifest_evaluator_only") or {})
    for label, binding in (("executor public", public_executor), ("executor hidden", hidden_executor)):
        bound = Path(str(binding.get("path") or ""))
        if not bound.is_file() or str(binding.get("sha256") or "") != _sha(bound):
            errors.append(f"{label} binding is stale")
    passed = not errors
    return {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "authorization": _binding(AUTHORIZATION),
        "seed": seed,
        "layout_id": "RIVERMARK_CITY",
        "scenario_cell_id": "G0T1",
        "generator_manifest_index": _binding(index_path),
        "source_public_manifest": _binding(public_path),
        "source_hidden_manifest_evaluator_only": _binding(hidden_path),
        "audit_manifest": _binding(audit_path),
        "adapter_binding": _binding(adapter_binding_path),
        "adapter_verification": adapter_verification,
        "executor_public_manifest": public_executor,
        "executor_hidden_manifest_evaluator_only": hidden_executor,
        "checks": {
            "target_count_32": len(targets) == 32,
            "public_hidden_separation": not any("leak" in error for error in errors),
            "opening_aware_local_drivable_source": not any("generator constraint" in error for error in errors),
            "elevated_search_layer_support_32_of_32": compatible_count == 32,
            "active_e8g_adapter": adapter_verification.get("passed") is True,
            "fresh_seed_not_v10": seed != 2026079601,
        },
        "errors": errors,
        "passed": passed,
        "gate_status": "pass_city_only_g0_target_adapter_static_admission" if passed else "fail_city_only_g0_target_adapter_static_admission",
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": "Static G0 target and adapter admission only. It does not start Isaac or establish discovery, forced return, C3, RL, QD, validation, or blind evidence.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--hidden", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--adapter-binding", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = audit(
        index_path=args.index.resolve(), public_path=args.public.resolve(), hidden_path=args.hidden.resolve(),
        audit_path=args.audit.resolve(), adapter_binding_path=args.adapter_binding.resolve(),
    )
    _write_new(args.output.resolve(), payload)
    print(json.dumps({"output": str(args.output.resolve()), "gate_status": payload["gate_status"], "errors": payload["errors"]}, indent=2))
    return 0 if payload["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
