#!/usr/bin/env python3
"""Audit r7/action_01's CPU-only source and replay binding without Isaac."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "run_t32_c3_forced_return_label.py"
ACTION_ID = (
    "RIVERMARK_CITY|d0|a1|p15|descriptor_cell_ranker_candidate+far_tail_sparse+"
    "myopic_confusable_candidate+route_continuity"
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"missing artifact: {path}")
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
    parser.add_argument("--replay-binding", required=True, type=Path)
    parser.add_argument("--cpu-smoke", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    replay_path, smoke_path = args.replay_binding.resolve(), args.cpu_smoke.resolve()
    replay, smoke = _read(replay_path), _read(smoke_path)
    command_plan_path = Path(str(dict(smoke.get("command_plan") or {}).get("path") or "")).resolve()
    command_plan = _read(command_plan_path)
    runtime_paths = [
        command_plan_path.parent / name
        for name in (
            "c3_forced_return_execution_plan.json", "c3_forced_return_runtime_stdout_stderr.log",
            "c3_forced_return_result.json", "c3_closed_loop_label.json",
        )
    ]
    current_runner = _binding(RUNNER)
    checks = {
        "replay_binding_passed": replay.get("gate_status") == "pass_city_only_c3_forced_replay_binding",
        "replay_binds_current_forced_runner": dict(replay.get("current_forced_return_runner") or {}) == current_runner,
        "cpu_smoke_passed": smoke.get("gate_status") == "pass_city_only_c3_forced_return_v2_cpu_smoke",
        "cpu_smoke_binds_replay": dict(smoke.get("replay_binding") or {}) == _binding(replay_path),
        "cpu_smoke_binds_current_forced_runner": dict(smoke.get("runner") or {}) == current_runner,
        "command_plan_is_action01_immutable_preflight": (
            command_plan.get("plan_role") == "command_only_preflight"
            and command_plan.get("command_only") is True
            and int(command_plan.get("action_index", -1)) == 1
            and command_plan.get("action_id") == ACTION_ID
            and command_plan_path.parent.name == "action_01"
        ),
        "execution_not_started": not any(path.exists() for path in runtime_paths),
        "no_isaac_in_bound_artifacts": (
            replay.get("isaac_started") is False
            and smoke.get("isaac_started") is False
            and smoke.get("long_rollout_started") is False
        ),
    }
    payload = {
        "schema": "md_qd_swarm_t32_city_only_c3_r7_action01_opportunity_source_binding_audit_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "current_code": {"c3_forced_return_runner": current_runner},
        "replay_binding": _binding(replay_path),
        "cpu_smoke": _binding(smoke_path),
        "command_plan": _binding(command_plan_path),
        "checks": checks,
        "isaac_started": False,
        "long_rollout_started": False,
        "gate_status": (
            "pass_city_only_c3_r7_action01_opportunity_current_source_binding" if all(checks.values())
            else "fail_city_only_c3_r7_action01_opportunity_current_source_binding"
        ),
        "claim_boundary": (
            "Current runner and CPU-only action_01 preflight are source-bound. No replay, selector, C3 training, "
            "RL, QD, validation, blind, or generalization result has occurred."
        ),
    }
    _write_new(args.output.resolve(), payload)
    print(json.dumps({"output": str(args.output.resolve()), "gate_status": payload["gate_status"], "checks": checks}, indent=2))
    return 0 if all(checks.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
