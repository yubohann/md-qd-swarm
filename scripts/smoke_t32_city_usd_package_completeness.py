"""CPU smoke for the City USD package-completeness admission gate.

Creates a temporary miniature package with one declared USD leaf, verifies the
pass path, removes that leaf, and verifies the gate fails closed.  It never
loads a USD stage or starts Isaac.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
AUDITOR = ROOT / "scripts" / "audit_t32_city_usd_package_completeness.py"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise ValueError(f"refusing to overwrite immutable smoke artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="\n", delete=False, dir=path.parent
        ) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _run(asset_root: Path, audit: Path, output: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(AUDITOR),
            "--asset-root",
            str(asset_root),
            "--required-resolution-audit",
            str(audit),
            "--output",
            str(output),
        ],
        check=False,
        capture_output=True,
        text=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"refusing to overwrite immutable smoke artifact: {output}")
    if output.drive.upper() == "F:" or not output.is_relative_to(ROOT.resolve()):
        parser.error("output must be project-local and never on F:")

    with tempfile.TemporaryDirectory(prefix="city-usd-package-smoke-") as temporary:
        work = Path(temporary)
        asset_root = work / "assets"
        content = (
            asset_root
            / "Assets"
            / "Isaac"
            / "5.1"
            / "Isaac"
            / "Environments"
            / "Outdoor"
            / "Rivermark"
            / "dsready_content"
        )
        leaf = content / "nv_content" / "unit" / "leaf.usd"
        leaf.parent.mkdir(parents=True)
        leaf.write_text("#usda 1.0\n", encoding="utf-8")
        (content / "file_list.txt").write_text("/nv_content/unit/leaf.usd\n", encoding="utf-8")
        (content / "nv_content" / "manifest.csv").write_text("_Path\n/nv_content/unit/leaf.usd\n", encoding="utf-8")
        audit = work / "failed_resolution_audit.json"
        audit.write_text(
            json.dumps(
                {
                    "gate_status": "fail_city_usd_asset_resolution",
                    "unresolved_references": [{"asset_path": str(leaf)}],
                }
            ),
            encoding="utf-8",
        )
        pass_output = ROOT / "debug" / ".city_usd_package_completeness_smoke_pass.json"
        fail_output = ROOT / "debug" / ".city_usd_package_completeness_smoke_fail.json"
        for path in (pass_output, fail_output):
            path.unlink(missing_ok=True)
        try:
            passed = _run(asset_root, audit, pass_output)
            pass_payload = json.loads(pass_output.read_text(encoding="utf-8")) if pass_output.is_file() else {}
            leaf.unlink()
            failed = _run(asset_root, audit, fail_output)
            fail_payload = json.loads(fail_output.read_text(encoding="utf-8")) if fail_output.is_file() else {}
            checks = {
                "pass_fixture_returns_zero": passed.returncode == 0,
                "pass_fixture_has_pass_gate": pass_payload.get("gate_status") == "pass_city_usd_package_completeness",
                "removed_manifest_leaf_returns_fail_closed_two": failed.returncode == 2,
                "removed_manifest_leaf_has_fail_gate": fail_payload.get("gate_status") == "fail_city_usd_package_completeness",
                "removed_leaf_is_detected_by_manifest": fail_payload.get("manifest", {}).get("missing_path_count") == 1,
                "removed_leaf_is_detected_by_prior_runtime": fail_payload.get("prior_runtime_resolution", {}).get("missing_path_count") == 1,
                "no_isaac_started": pass_payload.get("isaac_started") is False and fail_payload.get("isaac_started") is False,
            }
        finally:
            pass_output.unlink(missing_ok=True)
            fail_output.unlink(missing_ok=True)
    payload = {
        "schema": "md_qd_swarm_t32_city_usd_package_completeness_smoke_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "auditor": {"path": str(AUDITOR.resolve()), "sha256": _sha256(AUDITOR), "size_bytes": AUDITOR.stat().st_size},
        "checks": checks,
        "gate_status": "pass_city_usd_package_completeness_smoke" if all(checks.values()) else "fail_city_usd_package_completeness_smoke",
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": "CPU-only synthetic package gate smoke. It does not inspect or modify any real asset package and creates no C3, RL, QD, validation or blind evidence.",
    }
    _write_new(output, payload)
    print(json.dumps({"output": str(output), "gate_status": payload["gate_status"], "checks": checks}, indent=2))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
