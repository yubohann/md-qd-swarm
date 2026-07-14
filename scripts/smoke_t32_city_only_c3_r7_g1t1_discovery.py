#!/usr/bin/env python3
"""CPU-only smoke for the isolated r7 G1T1 discovery dispatch."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from t32_city_only_c3_r7_g1t1_dispatch import JOB_ID, ROOT, validate


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"missing artifact: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _matches_source_binding(record: dict[str, Any], path: Path) -> bool:
    """Compare the immutable source fields represented by a command plan.

    Command plans intentionally record only path and SHA-256.  Runtime audit
    bindings add size_bytes for diagnostics, so comparing the full objects
    would turn a valid source binding into a false failure.
    """
    resolved = path.resolve()
    return (
        str(record.get("path") or "") == str(resolved)
        and str(record.get("sha256") or "") == _sha(resolved)
    )


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    path = path.resolve()
    if path.exists():
        raise ValueError(f"refusing to overwrite immutable smoke artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=path.parent, delete=False) as stream:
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispatch", required=True, type=Path)
    parser.add_argument("--command-plan", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    dispatch_path, plan_path = args.dispatch.resolve(), args.command_plan.resolve()
    manifest, plan = validate(dispatch_path), _read(plan_path)
    job = dict(list(manifest.get("jobs") or [])[0])
    command = list(plan.get("e8g_command") or [])
    output_dir = Path(str(job.get("output_dir") or "")).resolve()
    checks = {
        "single_g1_job": job.get("job_id") == JOB_ID and job.get("layout_id") == "RIVERMARK_CITY" and job.get("scenario_cell_id") == "G1T1" and job.get("geometry_owner") == "G1" and int(job.get("base_seed", -1)) == 2026079701,
        "command_only_plan": plan.get("command_only") is True and plan.get("gate_status") == "pass_c3_candidate_discovery_command_only" and plan.get("job_id") == JOB_ID,
        "dispatch_payload_binding": dict(plan.get("dispatch_manifest") or {}).get("sha256") == _sha(dispatch_path) and dict(plan.get("dispatch_manifest") or {}).get("payload_sha256") == manifest.get("payload_sha256"),
        "runner_source_binding": _matches_source_binding(
            dict(plan.get("entrypoint") or {}),
            ROOT / "scripts" / "run_t32_c3_candidate_discovery.py",
        ),
        "u120_legacy_hover": "--policy-updates" in command and command[command.index("--policy-updates") + 1] == "120" and "--steps-per-update" in command and command[command.index("--steps-per-update") + 1] == "80" and "legacy_hover_pd" in command,
        "output_isolation": plan_path == output_dir / "c3_candidate_discovery_plan.json" and output_dir.is_relative_to(dispatch_path.parent) and not str(output_dir).lower().startswith("f:\\"),
        "no_execution_artifacts": not any((output_dir / name).exists() for name in ("c3_candidate_discovery_execution_plan.json", "c3_candidate_discovery_result.json", "gate_decision.json", "live_run_status.json")),
        "blocked_permissions": all(value is False for value in dict(manifest.get("permissions") or {}).values()),
    }
    payload = {
        "schema": "md_qd_swarm_t32_city_only_c3_r7_g1t1_discovery_cpu_smoke_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dispatch": {**_binding(dispatch_path), "payload_sha256": manifest.get("payload_sha256")},
        "command_plan": _binding(plan_path),
        "checks": checks,
        "positive_check_count": sum(checks.values()),
        "failed_checks": [name for name, passed in checks.items() if not passed],
        "isaac_started": False,
        "long_rollout_started": False,
        "gate_status": "pass_city_only_c3_r7_g1t1_discovery_cpu_smoke" if all(checks.values()) else "fail_city_only_c3_r7_g1t1_discovery_cpu_smoke",
        "claim_boundary": "CPU-only exact G1 discovery contract smoke. It does not start Isaac or authorize a rollout.",
    }
    _write_new(args.output, payload)
    print(json.dumps({"output": str(args.output.resolve()), "gate_status": payload["gate_status"], "failed_checks": payload["failed_checks"]}, indent=2))
    return 0 if all(checks.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
