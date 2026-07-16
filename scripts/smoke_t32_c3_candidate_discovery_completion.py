"""CPU smoke for discovery parent-observed durable completion."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile

import run_t32_c3_candidate_discovery as discovery


ROOT = Path(__file__).resolve().parents[1]


def _payload(*, updates: int = 50) -> tuple[dict, dict]:
    gate = {
        "live_run_state": "payload_written_close_pending",
        "gate_status": "matrix_row_complete",
        "matrix_row_execution_ok": True,
        "policy_update_count": updates,
        "planned_policy_update_count": updates,
        "hidden_manifest_loaded_by_policy": False,
        "hidden_manifest_loaded_by_evaluator_only": True,
        "candidate_action_decision_reports": [],
        "error": "",
        "traceback": "",
        "smoke_seed": 900000001,
    }
    status = {
        "schema": "s4_s5_e8g_live_run_status_v1",
        "live_run_state": "payload_written_close_pending",
    }
    return gate, status


def _write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")


def _attempt(*, root: Path, returncode: int, updates: int, expected_updates: int) -> tuple[bool, dict]:
    root.mkdir(parents=True)
    gate, status = _payload(updates=updates)
    _write(root / "gate_decision.json", gate)
    _write(root / "live_run_status.json", status)
    try:
        promoted = discovery._promote_after_child_exit(
            output=root,
            child_returncode=returncode,
            expected_policy_updates=expected_updates,
            runner_path=ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py",
        )
        return True, promoted
    except discovery.DiscoveryError as exc:
        return False, {"error": str(exc)}


def main() -> int:
    temporary = Path(tempfile.mkdtemp(prefix="t32-c3-discovery-completion-"))
    try:
        success, promoted = _attempt(root=temporary / "success", returncode=0, updates=50, expected_updates=50)
        bad_exit, _ = _attempt(root=temporary / "bad-exit", returncode=1, updates=50, expected_updates=50)
        bad_horizon, _ = _attempt(root=temporary / "bad-horizon", returncode=0, updates=40, expected_updates=50)
        status = json.loads((temporary / "success" / "live_run_status.json").read_text(encoding="utf-8")) if success else {}
        checks = {
            "parent_promotes_only_after_zero_exit": success is True,
            "gate_promoted": promoted.get("live_run_state") == "process_exit_ready",
            "status_promoted": status.get("live_run_state") == "process_exit_ready",
            "supervision_is_parent_owned": dict(promoted.get("candidate_discovery_parent_supervision") or {}).get("finalization_owner") == "parent_observed_child_exit",
            "nonzero_child_rejected": bad_exit is False,
            "short_or_mismatched_payload_rejected": bad_horizon is False,
        }
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
    output = ROOT / "debug" / "c3_v6_discovery_completion_bug_20260716" / "candidate_discovery_completion_smoke.json"
    if output.exists():
        raise SystemExit(f"refusing to overwrite immutable smoke: {output}")
    output.write_text(json.dumps({"result": "pass" if all(checks.values()) else "fail", "checks": checks}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"result": "pass" if all(checks.values()) else "fail", "checks": checks}, sort_keys=True))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
