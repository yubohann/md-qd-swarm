"""Audit the current C3 forced-return v2 source binding without Isaac."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_t32_city_only_c3_forced_return_v2_source_binding_audit_v1"
CURRENT_CODE = {
    "c3_candidate_discovery_runner": ROOT / "scripts" / "run_t32_c3_candidate_discovery.py",
    "c3_forced_return_runner": ROOT / "scripts" / "run_t32_c3_forced_return_label.py",
    "c3_collection_dispatch_builder": ROOT / "scripts" / "build_t32_c3_collection_dispatch_manifest.py",
    "c3_bounded_paired_pilot_auditor": ROOT / "scripts" / "audit_t32_c3_bounded_paired_pilot.py",
    "c3_bounded_paired_pilot_audit_contract_smoke": ROOT / "scripts" / "smoke_t32_c3_bounded_paired_pilot_audit.py",
    "c3_collection_executor_smoke": ROOT / "scripts" / "smoke_t32_c3_collection_executor.py",
    "c3_city_forced_replay_binding_builder": ROOT / "scripts" / "build_t32_city_only_c3_forced_replay_binding.py",
    "c3_city_forced_return_v2_cpu_smoke": ROOT / "scripts" / "smoke_t32_city_only_c3_forced_return_v2.py",
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"required artifact is missing: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    try:
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(rendered)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as exc:
        raise ValueError(f"refusing to overwrite immutable source-binding audit: {path}") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-binding", type=Path, required=True)
    parser.add_argument("--cpu-smoke", type=Path, required=True)
    parser.add_argument(
        "--historical-prelaunch-failure",
        type=Path,
        help=(
            "Preserve a consumed prelaunch failure as historical source drift. "
            "This does not rebind its command plan or authorize a retry."
        ),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    replay_path, smoke_path = args.replay_binding.resolve(), args.cpu_smoke.resolve()
    replay, smoke = _read(replay_path), _read(smoke_path)
    current = {name: _binding(path) for name, path in CURRENT_CODE.items()}
    command_plan = Path(str(dict(smoke.get("command_plan") or {}).get("path") or "")).resolve()
    execution_plan = command_plan.parent / "c3_forced_return_execution_plan.json"
    runtime_log = command_plan.parent / "c3_forced_return_runtime_stdout_stderr.log"
    launch_record = command_plan.parent / "c3_forced_return_launch_record.json"
    historical_failure_path = (
        args.historical_prelaunch_failure.resolve()
        if args.historical_prelaunch_failure is not None else None
    )
    historical_failure = _read(historical_failure_path) if historical_failure_path is not None else {}
    historical_mode = historical_failure_path is not None
    replay_runner = dict(replay.get("current_forced_return_runner") or {})
    runner_source = CURRENT_CODE["c3_forced_return_runner"].read_text(encoding="utf-8-sig")
    historical_failure_valid = (
        historical_mode
        and historical_failure.get("schema")
        == "md_qd_swarm_t32_city_only_c3_r7_followup_action_prelaunch_failure_v1"
        and historical_failure.get("failure_classification")
        == "execution_prelaunch_parameter_bridge_failure"
        and historical_failure.get("scientific_interpretation")
        == "none_no_isaac_or_candidate_execution"
        and historical_failure.get("isaac_started") is False
        and historical_failure.get("long_rollout_started") is False
        and historical_failure.get("retry_permitted") is False
        and dict(historical_failure.get("command_plan") or {}) == _binding(command_plan)
    )
    checks = {
        "replay_binding_passed": replay.get("gate_status") == "pass_city_only_c3_forced_replay_binding",
        "replay_runner_binding_mode_valid": (
            replay_runner != {} and (
                replay_runner == current["c3_forced_return_runner"]
                if not historical_mode else replay_runner != current["c3_forced_return_runner"]
            )
        ),
        "historical_prelaunch_failure_preserved": (
            historical_failure_valid if historical_mode else historical_failure_path is None
        ),
        "cpu_smoke_passed": smoke.get("gate_status") == "pass_city_only_c3_forced_return_v2_cpu_smoke",
        "cpu_smoke_binds_replay": dict(smoke.get("replay_binding") or {}) == _binding(replay_path),
        "cpu_smoke_binds_current_forced_runner": dict(smoke.get("runner") or {}) == current["c3_forced_return_runner"],
        "command_plan_is_immutable_preflight": command_plan.is_file() and _read(command_plan).get("plan_role") == "command_only_preflight",
        "execution_not_started": not execution_plan.exists() and not runtime_log.exists() and not launch_record.exists(),
        "current_runner_has_prebaseline_immutable_launch_record": all(
            token in runner_source
            for token in (
                "def _write_live_launch_record",
                "c3_forced_return_launch_record.json",
                "recorded_before_baseline_payload_validation",
            )
        ) and runner_source.index("        _write_live_launch_record(") < runner_source.index("baseline_result_for_binding = _read"),
        "no_isaac_in_bound_artifacts": replay.get("isaac_started") is False and smoke.get("isaac_started") is False and smoke.get("long_rollout_started") is False,
    }
    gate_status = (
        "pass_city_only_c3_forced_return_v2_historical_prelaunch_hardening"
        if historical_mode
        else "pass_city_only_c3_forced_return_v2_current_source_binding"
    )
    payload = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "current_code": current,
        "replay_binding": _binding(replay_path),
        "cpu_smoke": _binding(smoke_path),
        "command_plan": _binding(command_plan),
        "historical_prelaunch_failure": (
            _binding(historical_failure_path) if historical_failure_path is not None else None
        ),
        "binding_mode": (
            "historical_prelaunch_failure_current_code_hardening"
            if historical_mode else "current_unexecuted_replay_source_binding"
        ),
        "checks": checks,
        "isaac_started": False,
        "long_rollout_started": False,
        "gate_status": gate_status if all(checks.values()) else gate_status.replace("pass_", "fail_", 1),
        "claim_boundary": (
            "Historical prelaunch provenance plus current-code hardening only; the historical replay is not rebound to current code. "
            if historical_mode else "Current code and CPU-only forced-return preflight are source-bound. "
        ) + "No forced rollout, C3 training, RL, QD, validation, blind, or generalization result has occurred.",
    }
    _write_new(args.output.resolve(), payload)
    print(json.dumps({"output": str(args.output.resolve()), "gate_status": payload["gate_status"], "checks": checks}, indent=2))
    return 0 if all(checks.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
