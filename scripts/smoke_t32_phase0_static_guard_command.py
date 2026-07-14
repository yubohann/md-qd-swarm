#!/usr/bin/env python3
"""CPU-only same-contract command smoke for a Phase-0 static scene guard."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import build_t32_rivermark_layout_live_target_guard_manifest as manifest_module


STATIC_RUNNER = ROOT / "scripts" / "run_t32_rivermark_layout_live_target_guard.py"
STATIC_BATCH_DISPATCH_RUNNER = ROOT / "scripts" / "run_t32_phase0_static_guard_batch.ps1"


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as handle:
        handle.write(json.dumps(value, indent=2, sort_keys=True) + "\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest_path = args.job_manifest.resolve()
    output = args.output.resolve()
    manifest = manifest_module.validate(manifest_path)
    jobs = list(manifest.get("jobs") or [])
    errors: list[str] = []

    if str(manifest.get("scope")) != "phase0_required_l1_l2_l5_scene_feasibility_only":
        errors.append("wrong required-layout scope")
    if dict(manifest.get("runner") or {}) != manifest_module._binding(STATIC_RUNNER):
        errors.append("static runner binding is stale")
    if dict(manifest.get("static_batch_dispatch_runner") or {}) != manifest_module._binding(STATIC_BATCH_DISPATCH_RUNNER):
        errors.append("static batch dispatcher binding is stale")
    expected = {(layout, owner) for layout in ("L1", "L2", "L5") for owner in ("G0", "G1")}
    observed = {(str(row.get("layout_id")), str(row.get("geometry_owner"))) for row in jobs}
    if observed != expected or len(jobs) != 6:
        errors.append("job inventory is not exact L1/L2/L5 x G0/G1")

    output_dirs: list[str] = []
    for row in jobs:
        output_dir = Path(str(row.get("output_dir") or "")).resolve()
        output_dirs.append(str(output_dir))
        try:
            output_dir.relative_to(Path(str(manifest["artifact_root"])).resolve() / "jobs")
        except ValueError:
            errors.append(f"job output is outside isolated jobs root: {row.get('job_id')}")
        if output_dir.exists() and any(output_dir.iterdir()):
            errors.append(f"job output is already nonempty: {row.get('job_id')}")
        if row.get("runtime_overlay_applied") is not False:
            errors.append(f"static guard unexpectedly applies runtime overlay: {row.get('job_id')}")

    payload = {
        "schema": "md_qd_swarm_t32_phase0_static_guard_command_smoke_v1",
        "job_manifest": {
            **manifest_module._binding(manifest_path),
            "payload_sha256": str(manifest.get("payload_sha256")),
        },
        "job_manifest_payload_sha256": str(manifest.get("payload_sha256")),
        "runner": manifest_module._binding(STATIC_RUNNER),
        "batch_dispatch_runner": manifest_module._binding(STATIC_BATCH_DISPATCH_RUNNER),
        "manifest_builder": manifest_module._binding(manifest_module.MANIFEST_BUILDER),
        "job_ids": [str(row.get("job_id")) for row in jobs],
        "output_dirs": output_dirs,
        "parallel_limit": int(dict(manifest.get("execution") or {}).get("maximum_parallel_isaac_processes", 0)),
        "permissions": dict(manifest.get("permissions") or {}),
        "errors": errors,
        "gate_status": "pass_phase0_static_guard_command_smoke" if not errors else "fail_phase0_static_guard_command_smoke",
        "claim_boundary": "CPU command/schema smoke only; no Isaac scene, rendering, physical flight, C3, RL or QD execution occurred.",
    }
    write_json(output, payload)
    print(json.dumps({"gate_status": payload["gate_status"], "output": str(output), "job_count": len(jobs)}, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
