"""Verify that the C2d visual-guard amendment is versioned and fail-closed.

The smoke is structural on purpose: it does not launch Isaac or consume a GPU
while a frozen C2d slate is executing.  It proves that v2 can still be rebuilt
byte-for-byte, while the v3 amendment commits a restore point only after the
effective-clearance check and before rendering.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
BUILDER = ROOT / "scripts" / "build_t32_visual_safe_e8g_runner.py"
V2 = ROOT / "scripts" / "generated" / "run_s4_s5_e8g_live_cf2x_city_policy_visual_safe_v2.py"
V3 = ROOT / "scripts" / "generated" / "run_s4_s5_e8g_live_cf2x_city_policy_visual_safe_v3.py"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="t32_c2d_visual_guard_") as temp_dir:
        temp = Path(temp_dir)
        rebuilt_v2 = temp / "visual_safe_v2.py"
        rebuilt_v2_meta = temp / "visual_safe_v2.build.json"
        rebuilt_v3 = temp / "visual_safe_v3.py"
        rebuilt_v3_meta = temp / "visual_safe_v3.build.json"
        rebuild_v2 = subprocess.run(
            [sys.executable, str(BUILDER), "--output", str(rebuilt_v2), "--metadata-output", str(rebuilt_v2_meta)],
            cwd=ROOT,
            text=True,
            capture_output=True,
        )
        rebuild_v3 = subprocess.run(
            [
                sys.executable,
                str(BUILDER),
                "--output",
                str(rebuilt_v3),
                "--metadata-output",
                str(rebuilt_v3_meta),
                "--commit-accepted-state-after-visual-guard",
            ],
            cwd=ROOT,
            text=True,
            capture_output=True,
        )
        checks: dict[str, bool] = {
            "v2_rebuild_succeeds": rebuild_v2.returncode == 0,
            "v3_rebuild_succeeds": rebuild_v3.returncode == 0,
        }
        if all(checks.values()):
            v2_meta = _read_json(rebuilt_v2_meta)
            v3_meta = _read_json(rebuilt_v3_meta)
            v3_source = rebuilt_v3.read_text(encoding="utf-8")
            effective_guard = v3_source.index("if not bool(args.disable_visual_integrity_guard) and visual_guard_effective_clearance_m > 0.0")
            post_guard = v3_source.index("if post_guard_pairs:")
            state_commit = v3_source.index("last_accepted_inner_root_state = accepted_state")
            render = v3_source.index("if bool(sim.has_gui()) or bool(sensor_suite.requires_render):")
            checks.update(
                {
                    "historical_v2_rebuild_is_byte_identical": _sha256(rebuilt_v2) == _sha256(V2),
                    "v3_rebuild_is_byte_identical": _sha256(rebuilt_v3) == _sha256(V3),
                    "v2_metadata_is_historical": v2_meta.get("schema") == "md_qd_swarm_t32_visual_safe_runner_build_v2"
                    and v2_meta.get("visual_guard_state_commit_after_effective_clearance") is False,
                    "v3_metadata_declares_amendment": v3_meta.get("schema") == "md_qd_swarm_t32_visual_safe_runner_build_v3"
                    and v3_meta.get("visual_guard_state_commit_after_effective_clearance") is True,
                    "v3_preserves_rendered_gate_and_buffer": float(v3_meta.get("visual_agent_clearance_default_m", -1.0)) == 0.75
                    and float(v3_meta.get("visual_agent_guard_buffer_default_m", -1.0)) == 0.02
                    and float(v3_meta.get("visual_guard_effective_clearance_default_m", -1.0)) == 0.77,
                    "v3_commits_only_after_guard_and_before_render": effective_guard < post_guard < state_commit < render,
                }
            )
        passed = all(checks.values())
        report = {
            "schema": "md_qd_swarm_t32_c2d_visual_guard_repair_contract_smoke_v1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "checks": checks,
            "reference_v2_sha256": _sha256(V2),
            "reference_v3_sha256": _sha256(V3),
            "gate_status": "pass_c2d_visual_guard_repair_contract_smoke" if passed else "fail_c2d_visual_guard_repair_contract_smoke",
            "live_execution_performed": False,
            "c2_oracle_permission": False,
            "training_permission": False,
        }
    _write_json(Path(args.output).resolve(), report)
    print(json.dumps({"gate_status": report["gate_status"], "check_count": len(checks)}, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
