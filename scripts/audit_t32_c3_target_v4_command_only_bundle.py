#!/usr/bin/env python3
"""Fail-closed audit for the fresh City-Lite v4 C3 command-only bundle.

This is deliberately an input/dispatch audit: it never starts Isaac, never
opens a one-action authorization, and never reads target coordinates from an
evaluator-hidden manifest.  Its result binds the new target/observation
contract, the fresh non-cohort physical smoke, and all sixteen G0/G1 command
only dispatch shards before discovery may be authorized.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
import sys
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import build_t32_city_lite_c3_dispatch as dispatch


SCHEMA = "md_qd_swarm_t32_c3_target_v4_command_only_bundle_stage_result_v1"
TARGET_VERSION = "city_lite_c3_opportunity_visibility_targets_v4"
TARGET_STAGE_SCHEMA = "md_qd_swarm_t32_c3_target_observation_contract_v4_stage_result_v1"
TARGET_STAGE_GATE = "pass_planned_default_sensor_tube_and_observation_contract_cpu_revision"
CURVE_STAGE_SCHEMA = "md_qd_swarm_t32_c3_target_observation_label_curve_v4_stage_result_v1"
CURVE_STAGE_GATE = "pass_u10_to_u500_strict_label_curve_propagation_cpu_revision"


class BundleAuditError(ValueError):
    pass


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BundleAuditError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise BundleAuditError(f"expected JSON object: {path}")
    return value


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise BundleAuditError(f"missing required file: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _bound(binding: object) -> Path:
    row = dict(binding or {})
    path = Path(str(row.get("path") or "")).resolve()
    if not path.is_file() or row != _binding(path):
        raise BundleAuditError(f"stale or incomplete binding: {path}")
    return path


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(rendered)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _stage_is_current(
    path: Path, *, schema: str, gate: str, allowed_predecessor_drift: set[str] | None = None
) -> bool:
    stage = _read(path)
    sources = dict(dict(stage.get("bindings") or {}).get("source_files") or {})
    allowed_predecessor_drift = allowed_predecessor_drift or set()
    source_current = bool(sources) and all(
        name in allowed_predecessor_drift
        or ((candidate := SCRIPTS / name).is_file() and str(digest or "") == _sha(candidate))
        for name, digest in sources.items()
    )
    permissions = dict(stage.get("permissions") or {})
    return (
        stage.get("schema") == schema
        and stage.get("result") == "pass_cpu_only"
        and dict(stage.get("gate") or {}).get("status") == gate
        and source_current
        and all(permissions.get(name) is False for name in (
            "g0_live", "g1_live", "collection", "c3_training", "c4", "c5", "validation", "sealed_final",
        ))
    )


def audit(*, bundle_path: Path, physical_stage_path: Path, target_stage_path: Path, curve_stage_path: Path) -> dict[str, Any]:
    bundle_path = bundle_path.resolve()
    bundle = _read(bundle_path)
    physical_stage = _read(physical_stage_path.resolve())
    target_stage = _read(target_stage_path.resolve())
    curve_stage = _read(curve_stage_path.resolve())
    checks: dict[str, bool] = {}

    checks["target_and_curve_predecessors_current"] = (
        # The target-observation revision predates the curve-label revision.
        # Only the forced-label runner changed between them; the current
        # label-curve stage below rebinds that exact successor source.
        _stage_is_current(
            target_stage_path.resolve(),
            schema=TARGET_STAGE_SCHEMA,
            gate=TARGET_STAGE_GATE,
            allowed_predecessor_drift={"run_t32_c3_forced_return_label.py"},
        )
        and _stage_is_current(curve_stage_path.resolve(), schema=CURVE_STAGE_SCHEMA, gate=CURVE_STAGE_GATE)
    )
    checks["fresh_v4_physical_smoke_passed"] = (
        physical_stage.get("schema") == dispatch.PHYSICAL_SMOKE_SCHEMA
        and physical_stage.get("gate_status") == "pass_city_lite_same_contract_physical_smoke"
        and all(value is True for value in dict(physical_stage.get("checks") or {}).values())
        and physical_stage.get("hidden_leakage") is False
        and physical_stage.get("parallel_block_authorized") is True
        and dict(physical_stage.get("same_contract") or {}).get("e8g_runner") == _binding(dispatch.E8G_DEFAULT)
    )

    target_contract_path = _bound(bundle.get("target_adapter_contract"))
    seeds_path = _bound(bundle.get("seed_allocation"))
    target_contract = _read(target_contract_path)
    allocation = _read(seeds_path)
    paired = [int(value) for value in bundle.get("paired_gate_seeds") or []]
    pairs = [dict(row) for row in target_contract.get("pairs") or []]
    expected_pairs = {(seed, cell) for seed in paired for cell in ("G0T1", "G1T1")}
    found_pairs = {(int(row.get("base_seed", -1)), str(row.get("scenario_cell_id") or "")) for row in pairs}
    checks["fresh_eight_seed_v4_target_contract"] = (
        bundle.get("schema") == "md_qd_swarm_t32_city_lite_paired_input_bundle_v1"
        and len(paired) == 8
        and len(set(paired)) == 8
        and target_contract.get("target_version") == TARGET_VERSION
        and expected_pairs.issubset(found_pairs)
        and [int(value) for value in allocation.get("paired_gate_seeds") or []] == paired
        and not set(paired).intersection({int(value) for value in allocation.get("consumed_or_historical_seeds") or []})
        and dict(bundle.get("permissions") or {}).get("paired_live_action") is False
    )
    public_contract_ok = True
    for row in pairs:
        if (int(row.get("base_seed", -1)), str(row.get("scenario_cell_id") or "")) not in expected_pairs:
            continue
        public_path = _bound(row.get("public_manifest"))
        # Public manifests are explicitly checked for coordinate non-disclosure.
        public = _read(public_path)
        public_contract_ok &= (
            public.get("target_coordinates_available_to_policy") is False
            and public.get("policy_may_load_this_file") is True
            and "targets" not in public
            and int(public.get("target_count", -1)) == 32
            and public.get("target_geometry_contract")
            == f"city_lite_{str(row.get('scenario_cell_id'))[:2].lower()}_opportunity_visibility_pressure_v4"
        )
        # Only validate the hidden binding/path.  The audit never parses its payload.
        _bound(row.get("hidden_manifest_evaluator_only"))
    checks["public_manifest_nonleakage_and_hidden_payload_unread"] = public_contract_ok

    plans = [dict(row) for row in bundle.get("command_only_dispatch_plan") or []]
    plan_pairs = {(int(row.get("seed", -1)), str(row.get("scenario_cell") or "")) for row in plans}
    manifests: list[dict[str, Any]] = []
    no_live_artifacts = True
    dispatch_current = True
    for plan in plans:
        root = Path(str(plan.get("output_root") or "")).resolve()
        manifest_path = root / "city_lite_c3_paired_dispatch_manifest.json"
        receipt_path = root / "dispatch_build_receipt.json"
        try:
            manifest = dispatch.validate(manifest_path)
            receipt = _read(receipt_path)
        except (dispatch.DispatchError, BundleAuditError, OSError, ValueError):
            dispatch_current = False
            continue
        manifests.append(manifest)
        no_live_artifacts &= (
            receipt.get("isaac_started") is False
            and receipt.get("long_rollout_started") is False
            and not (root / "runs").exists()
            and not list(root.rglob("c3_one_action_authorization.json"))
        )
    checks["sixteen_unique_current_command_only_dispatches"] = (
        len(plans) == 16
        and plan_pairs == expected_pairs
        and len({str(row.get("output_root") or "") for row in plans}) == 16
        and len(manifests) == 16
        and dispatch_current
        and all(
            dict(manifest.get("permissions") or {}).get("command_only_preflight") is True
            and dict(manifest.get("permissions") or {}).get("paired_block_rollout") is False
            and dict(manifest.get("runtime") or {}).get("device") == "cuda:0"
            and int(dict(manifest.get("budget") or {}).get("maximum_retries_per_row", -1)) == 0
            and dict(manifest.get("return_contract") or {}).get("primary_metric") == "auc_confirmed_u220"
            and dict(manifest.get("return_contract") or {}).get("terminal_u500_policy") == "hard_non_regression_only"
            for manifest in manifests
        )
    )
    checks["no_live_authorization_or_rollout_exists"] = no_live_artifacts
    checks["all_checks"] = all(checks.values())
    if not checks["all_checks"]:
        failed = [name for name, value in checks.items() if not value]
        raise BundleAuditError(f"target-v4 command-only bundle audit failed: {failed}")
    return {
        "schema": SCHEMA,
        "result": "pass_cpu_only",
        "gate": {
            "status": "pass_target_v4_command_only_paired_bundle_construction",
            "next_stage": "authorize_one_fresh_g0t1_discovery_action_only",
            "live_permission_released": False,
        },
        "checks": checks,
        "bindings": {
            "paired_input_bundle": _binding(bundle_path),
            "v4_physical_smoke_stage": _binding(physical_stage_path.resolve()),
            "target_observation_stage": _binding(target_stage_path.resolve()),
            "label_curve_stage": _binding(curve_stage_path.resolve()),
            "source_files": {
                Path(__file__).name: _sha(Path(__file__)),
                "build_t32_city_lite_c3_paired_inputs.py": _sha(SCRIPTS / "build_t32_city_lite_c3_paired_inputs.py"),
                "build_t32_city_lite_c3_dispatch.py": _sha(SCRIPTS / "build_t32_city_lite_c3_dispatch.py"),
                "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py": _sha(dispatch.E8G_DEFAULT),
                "run_t32_c3_forced_return_label.py": _sha(dispatch.FORCED),
            },
            "dispatch_count": len(manifests),
            "paired_gate_seeds": paired,
        },
        "mechanism": {
            "target_contract": TARGET_VERSION,
            "observation_contract": "u10_to_u500_unique_confirmation_curve_v1",
            "route_contract": "public_counterfactual_team_route_regret_v1",
            "target_coordinates_consumed": False,
            "hidden_manifest_payload_read": False,
        },
        "resource_usage": {"isaac_processes": 0, "workers": 0, "retry": 0},
        "permissions": {
            "g0_live": False, "g1_live": False, "collection": False, "c3_training": False,
            "c4": False, "c5": False, "validation": False, "sealed_final": False,
        },
        "claim_boundary": "Fresh City-Lite v4 paired inputs and all sixteen command-only dispatches are source-bound. No discovery, default, opportunity, authorization, Isaac rollout, label, collection, training, C4/C5, validation, sealed-final, or full-City result has occurred.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--physical-smoke-stage", required=True, type=Path)
    parser.add_argument("--target-observation-stage", required=True, type=Path)
    parser.add_argument("--label-curve-stage", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"refusing to overwrite immutable stage result: {args.output}")
    try:
        payload = audit(
            bundle_path=args.bundle,
            physical_stage_path=args.physical_smoke_stage,
            target_stage_path=args.target_observation_stage,
            curve_stage_path=args.label_curve_stage,
        )
    except BundleAuditError as exc:
        raise SystemExit(str(exc)) from exc
    payload["created_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(args.output, payload)
    print(json.dumps({"schema": payload["schema"], "result": payload["result"], "gate": payload["gate"]["status"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
