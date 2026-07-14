#!/usr/bin/env python3
"""Fail-closed, no-app Isaac 5.1 binding audit for Rivermark city recovery."""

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
RECOVERY_ROOT = ROOT / "paper_notes" / "t32_rivermark_city_recovery_v5_20260713"
CITY_USD = (
    ROOT
    / "isaaclab_high_fidelity_scenes"
    / "hi_fi_search_rescue_rivermark_city"
    / "hi_fi_search_rescue_rivermark_city.usda"
)
DEFAULT_OUTPUT = RECOVERY_ROOT / "isaac_runtime_binding_preflight.json"
DEFAULT_ASSET_ROOT = Path(r"E:\md_qd_swarm_assets\official_isaacsim_assets_5_1")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, object]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise ValueError(f"missing required file: {resolved}")
    return {
        "path": str(resolved),
        "sha256": _sha256(resolved),
        "size_bytes": resolved.stat().st_size,
    }


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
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


def audit(asset_root: Path) -> dict[str, Any]:
    checks: dict[str, bool] = {}
    errors: list[str] = []
    runtime: dict[str, Any] = {
        "python_executable": str(Path(sys.executable).resolve()),
        "python_executable_sha256": _sha256(Path(sys.executable)),
        "simulation_app_instantiated": False,
        "isaac_started": False,
        "long_rollout_started": False,
    }
    try:
        from isaacsim import SimulationApp  # noqa: PLC0415

        checks["isaacsim_kernel_bootstrap"] = SimulationApp is not None
        runtime["simulation_app_api_exposed"] = SimulationApp is not None
        runtime["isaac_path"] = os.environ.get("ISAAC_PATH")
        runtime["carb_app_path"] = os.environ.get("CARB_APP_PATH")
        runtime["experience_path"] = os.environ.get("EXP_PATH")
        checks["isaac_path_exists"] = bool(runtime["isaac_path"]) and Path(str(runtime["isaac_path"])).is_dir()
        checks["carb_app_path_exists"] = bool(runtime["carb_app_path"]) and Path(str(runtime["carb_app_path"])).is_dir()
        checks["experience_path_exists"] = bool(runtime["experience_path"]) and Path(str(runtime["experience_path"])).is_dir()
    except BaseException as exc:  # The import itself is the fail-closed runtime boundary.
        checks["isaacsim_kernel_bootstrap"] = False
        errors.append(f"Isaac Sim kernel/API bootstrap failed: {exc!r}")

    checks["city_usd_exists"] = CITY_USD.is_file()
    checks["asset_root_exists"] = asset_root.resolve().is_dir()
    checks["asset_root_not_f_drive"] = asset_root.resolve().drive.upper() != "F:"
    checks["no_simulation_app_instantiation"] = runtime["simulation_app_instantiated"] is False
    passed = all(checks.values()) and not errors
    return {
        "schema": "md_qd_swarm_t32_rivermark_city_recovery_runtime_binding_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "passed": passed,
        "gate_status": (
            "pass_rivermark_city_recovery_runtime_binding_preflight"
            if passed
            else "fail_rivermark_city_recovery_runtime_binding_preflight"
        ),
        "checks": checks,
        "errors": errors,
        "runtime": runtime,
        "asset_root": str(asset_root.resolve()),
        "city_usd": _binding(CITY_USD) if CITY_USD.is_file() else None,
        "entrypoint": _binding(Path(__file__)),
        "claim_boundary": (
            "This verifies no-app Isaac/Kit bootstrap and path binding only. It does not instantiate "
            "SimulationApp, start Isaac rollout, establish scene feasibility, or authorize C3/RL/QD evidence."
        ),
        "isaac_started": False,
        "long_rollout_started": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, default=DEFAULT_ASSET_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = audit(args.asset_root)
    _atomic_json(args.output.resolve(), report)
    print(json.dumps({
        "output": str(args.output.resolve()),
        "gate_status": report["gate_status"],
        "checks": report["checks"],
    }, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
