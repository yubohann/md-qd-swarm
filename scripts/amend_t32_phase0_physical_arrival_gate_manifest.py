#!/usr/bin/env python3
"""Create a physical-only manifest amendment with a velocity-aware arrival gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import build_t32_rivermark_layout_live_target_guard_manifest as manifest_module


PHYSICAL_RUNNER = ROOT / "scripts" / "run_t32_rivermark_layout_live_flight_guard.py"
PHYSICAL_DISPATCH_RUNNER = ROOT / "scripts" / "run_t32_rivermark_layout_physical_guard_dispatch.ps1"
FINALIZER = ROOT / "scripts" / "finalize_t32_rivermark_layout_physical_execution.py"
CONTROLLER = "deterministic_velocity_limited_position_pd_v2_not_learned"
AMENDMENT_BUILDER = Path(__file__).resolve()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite amended manifest: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as handle:
        handle.write(json.dumps(value, indent=2, sort_keys=True) + "\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def validate(path: Path) -> dict[str, Any]:
    """Validate a physical overlay without changing the frozen static contract."""

    manifest = json.loads(path.resolve().read_text(encoding="utf-8-sig"))
    if not isinstance(manifest, dict):
        raise ValueError("physical overlay must be a JSON object")
    if str(manifest.get("payload_sha256") or "") != manifest_module._payload_sha256(manifest):
        raise ValueError("physical overlay payload hash is stale")
    if str(manifest.get("static_contract_sha256") or "") != manifest_module._static_contract_sha256(manifest):
        raise ValueError("physical overlay static contract is stale")
    physical = dict(manifest.get("physical_execution") or {})
    source_binding = dict(physical.get("source_static_manifest") or {})
    source_path = Path(str(source_binding.get("path") or "")).resolve()
    if not source_path.is_file() or str(source_binding.get("sha256") or "") != sha256(source_path):
        raise ValueError("physical overlay source static manifest binding is stale")
    source = json.loads(source_path.read_text(encoding="utf-8-sig"))
    if not isinstance(source, dict):
        raise ValueError("source static manifest must be a JSON object")
    if str(source.get("payload_sha256") or "") != manifest_module._payload_sha256(source):
        raise ValueError("source static manifest payload hash is stale")
    if str(source.get("static_contract_sha256") or "") != manifest_module._static_contract_sha256(source):
        raise ValueError("source static manifest contract hash is stale")
    if str(manifest.get("static_contract_sha256") or "") != str(source.get("static_contract_sha256") or ""):
        raise ValueError("physical overlay changed the static contract")
    static_excluded = {"created_utc", "physical_execution", "prelaunch_review", "payload_sha256", "static_contract_sha256"}
    overlay_static = {key: value for key, value in manifest.items() if key not in static_excluded}
    source_static = {key: value for key, value in source.items() if key not in static_excluded}
    if overlay_static != source_static:
        raise ValueError("physical overlay changed a static scene/target field")
    expected_bindings = {
        "amendment_builder": AMENDMENT_BUILDER,
        "runner": PHYSICAL_RUNNER,
        "dispatch_runner": PHYSICAL_DISPATCH_RUNNER,
        "finalizer": FINALIZER,
    }
    for key, expected_path in expected_bindings.items():
        if dict(physical.get(key) or {}) != manifest_module._binding(expected_path):
            raise ValueError(f"physical overlay {key} binding is stale")
    expected_scalars = {
        "controller": CONTROLLER,
        "arrival_gate": "position_and_total_linear_speed_stable_v2",
        "waypoint_max_speed_m_s": 1.00,
        "horizontal_max_speed_m_s": 4.50,
        "horizontal_position_to_velocity_gain": 0.35,
        "horizontal_velocity_gain": 1.80,
        "max_tilt_rad": 0.23,
        "max_steps_per_segment": 3000,
        "waypoint_tolerance_m": 1.00,
        "waypoint_stable_steps": 20,
    }
    for key, expected in expected_scalars.items():
        observed = physical.get(key)
        if isinstance(expected, float):
            matches = float(observed) == expected
        else:
            matches = observed == expected
        if not matches:
            raise ValueError(f"physical overlay field {key} is stale")
    jobs = [dict(row) for row in list(manifest.get("jobs") or [])]
    output_dirs = dict(physical.get("output_dirs") or {})
    expected_job_ids = {str(job.get("job_id") or "") for job in jobs}
    if set(output_dirs) != expected_job_ids or len(set(str(value) for value in output_dirs.values())) != len(jobs):
        raise ValueError("physical overlay output directories are absent, extra, or shared")
    for path_text in output_dirs.values():
        candidate = Path(str(path_text)).resolve()
        if ROOT not in candidate.parents or candidate == Path(str(manifest.get("artifact_root") or "")).resolve():
            raise ValueError(f"physical overlay output directory is outside the project artifact tree: {candidate}")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--physical-run-root", type=Path, required=True)
    parser.add_argument("--waypoint-max-speed-m-s", type=float, default=1.0)
    args = parser.parse_args()
    source_path = args.source_manifest.resolve()
    output = args.output.resolve()
    physical_run_root = args.physical_run_root.resolve()
    if ROOT not in physical_run_root.parents:
        raise ValueError("physical run root must remain inside the project")
    if not 0.1 <= args.waypoint_max_speed_m_s <= 2.0:
        raise ValueError("waypoint max speed must remain in the preflight safety range [0.1, 2.0] m/s")
    source = json.loads(source_path.read_text(encoding="utf-8-sig"))
    if str(source.get("scope")) != "phase0_required_l1_l2_l5_scene_feasibility_only":
        raise ValueError("source is not the required-layout Phase-0 manifest")
    old_static_contract = str(source.get("static_contract_sha256") or "")
    if not old_static_contract or old_static_contract != manifest_module._static_contract_sha256(source):
        raise ValueError("source static contract is stale")

    physical = dict(source.get("physical_execution") or {})
    physical["amendment_builder"] = manifest_module._binding(AMENDMENT_BUILDER)
    physical["runner"] = manifest_module._binding(PHYSICAL_RUNNER)
    physical["dispatch_runner"] = manifest_module._binding(PHYSICAL_DISPATCH_RUNNER)
    physical["finalizer"] = manifest_module._binding(FINALIZER)
    physical["arrival_gate"] = "position_and_total_linear_speed_stable_v2"
    physical["waypoint_max_speed_m_s"] = float(args.waypoint_max_speed_m_s)
    physical["controller"] = CONTROLLER
    physical["horizontal_max_speed_m_s"] = 4.50
    physical["horizontal_position_to_velocity_gain"] = 0.35
    physical["horizontal_velocity_gain"] = 1.80
    physical["max_tilt_rad"] = 0.23
    physical["source_static_manifest"] = {
        "path": str(source_path),
        "sha256": sha256(source_path),
        "payload_sha256": str(source.get("payload_sha256") or ""),
    }
    physical["output_dirs"] = {
        str(job["job_id"]): str(physical_run_root / str(job["job_id"]))
        for job in list(source.get("jobs") or [])
    }
    source["physical_execution"] = physical
    source["prelaunch_review"] = {
        "operator_time_notice_given": False,
        "parameter_bridge_checked": False,
        "output_isolation_checked": False,
        "smoke_fields_read": False,
        "estimated_wall_clock_minutes": None,
        "estimate_basis": "",
        "reviewed_sources": [],
        "smoke_field_audit": {},
    }
    if manifest_module._static_contract_sha256(source) != old_static_contract:
        raise ValueError("physical-only amendment unexpectedly changed the static contract")
    source["payload_sha256"] = manifest_module._payload_sha256(source)
    write_json(output, source)
    validated = validate(output)
    result = {
        "schema": "md_qd_swarm_t32_phase0_physical_arrival_gate_amendment_v1",
        "source_manifest": {"path": str(source_path), "sha256": sha256(source_path)},
        "amended_manifest": {"path": str(output), "sha256": sha256(output), "payload_sha256": str(validated["payload_sha256"])},
        "static_contract_sha256": old_static_contract,
        "static_contract_unchanged": True,
        "arrival_gate": physical["arrival_gate"],
        "waypoint_max_speed_m_s": float(args.waypoint_max_speed_m_s),
        "gate_status": "pass_phase0_physical_arrival_gate_manifest_amendment",
        "claim_boundary": "Physical-controller contract amendment only; it does not alter scene, targets, static evidence, C3, RL or QD.",
    }
    write_json(output.with_name("physical_arrival_gate_amendment.json"), result)
    print(json.dumps({"gate_status": result["gate_status"], "output": str(output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
