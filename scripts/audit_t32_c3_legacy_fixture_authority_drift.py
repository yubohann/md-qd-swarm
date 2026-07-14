"""Classify stale historical C3 executor-smoke fixtures without relaxing them."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
LEGACY_SMOKE = ROOT / "scripts" / "smoke_t32_c3_collection_executor.py"
SCHEMA = "md_qd_swarm_t32_c3_legacy_fixture_authority_drift_audit_v1"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"required artifact is missing: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    try:
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(rendered)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as exc:
        raise ValueError(f"refusing to overwrite immutable fixture-drift audit: {path}") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--city-v2-smoke", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    city_smoke = args.city_v2_smoke.resolve()
    command = [str(args.python.resolve()), str(LEGACY_SMOKE), "--output", str(args.output.resolve().parent / "discarded_legacy_smoke_output.json")]
    completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, encoding="utf-8", errors="replace")
    combined = completed.stdout + completed.stderr
    city = json.loads(city_smoke.read_text(encoding="utf-8-sig"))
    checks = {
        "legacy_smoke_rejected_stale_machine_contract_before_rollout": completed.returncode != 0 and "C3 JobManifest machine_contract binding is missing or stale" in combined,
        "city_v2_current_path_passed": city.get("gate_status") == "pass_city_only_c3_forced_return_v2_cpu_smoke",
        "legacy_smoke_source_is_historical_l0_fixture": 'layout_id="L0"' in LEGACY_SMOKE.read_text(encoding="utf-8-sig"),
    }
    payload = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "legacy_smoke": _binding(LEGACY_SMOKE),
        "city_v2_smoke": _binding(city_smoke),
        "legacy_command": command,
        "legacy_returncode": completed.returncode,
        "legacy_output_excerpt": combined[-1200:],
        "checks": checks,
        "classification": "historical_fixture_authority_drift" if all(checks.values()) else "unclassified_or_current_executor_regression",
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": "A stale historical L0 fixture was rejected before any rollout. This is neither a current City executor failure nor algorithmic evidence.",
    }
    _write_new(args.output.resolve(), payload)
    print(json.dumps({"output": str(args.output.resolve()), "classification": payload["classification"], "checks": checks}, indent=2))
    return 0 if all(checks.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
