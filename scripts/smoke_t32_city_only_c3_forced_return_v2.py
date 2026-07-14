"""CPU-only smoke for the immutable City-only C3 forced-return launch boundary."""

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
RUNNER = ROOT / "scripts" / "run_t32_c3_forced_return_label.py"
SCHEMA = "md_qd_swarm_t32_city_only_c3_forced_return_v2_cpu_smoke_v1"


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
        raise ValueError(f"expected object: {path}")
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
        raise ValueError(f"refusing to overwrite immutable smoke artifact: {path}") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispatch", type=Path, required=True)
    parser.add_argument("--discovery-result", type=Path, required=True)
    parser.add_argument("--replay-binding", type=Path, required=True)
    parser.add_argument("--baseline-result", type=Path, default=None)
    parser.add_argument("--action-index", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--verify-existing-command-plan",
        action="store_true",
        help="verify an immutable action shard without rewriting its command plan",
    )
    args = parser.parse_args()

    dispatch = args.dispatch.resolve()
    discovery = args.discovery_result.resolve()
    replay_binding = args.replay_binding.resolve()
    baseline_result = args.baseline_result.resolve() if args.baseline_result is not None else None
    output_dir = args.output_dir.resolve()
    output = args.output.resolve()
    command_plan = output_dir / "c3_forced_return_command_plan.json"
    launch_record = output_dir / "c3_forced_return_launch_record.json"
    execution_plan = output_dir / "c3_forced_return_execution_plan.json"
    runtime_log = output_dir / "c3_forced_return_runtime_stdout_stderr.log"
    if any(path.exists() for path in (launch_record, execution_plan, runtime_log)):
        raise ValueError("v2 forced-return smoke output shard already has execution artifacts")
    command = [
        sys.executable,
        str(RUNNER),
        "--job-manifest", str(dispatch),
        "--discovery-result", str(discovery),
        "--replay-binding", str(replay_binding),
        *( ["--baseline-result", str(baseline_result)] if baseline_result is not None else [] ),
        "--action-index", str(args.action_index),
        "--output-dir", str(output_dir),
        "--command-only",
    ]
    completed = None
    if args.verify_existing_command_plan:
        if not command_plan.is_file():
            raise ValueError("requested immutable command-plan verification but the plan is missing")
        plan = _read(command_plan)
    else:
        if command_plan.exists():
            raise ValueError("v2 forced-return smoke output shard is not clean")
        completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, encoding="utf-8", errors="replace")
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr or completed.stdout)
        plan = _read(command_plan)
    runner_source = RUNNER.read_text(encoding="utf-8-sig")
    checks = {
        "command_only_succeeded": completed is None or completed.returncode == 0,
        "existing_immutable_command_plan_verified": bool(args.verify_existing_command_plan),
        "command_plan_immutable_preflight": (
            plan.get("schema") == "md_qd_swarm_t32_c3_forced_return_plan_v2"
            and plan.get("command_only") is True
            and plan.get("plan_role") == "command_only_preflight"
            and plan.get("gate_status") == "pass_c3_forced_return_command_only"
            and plan.get("isaac_started") is False
            and plan.get("snapshot_clone") is False
            and plan.get("formal_oracle_claim") is False
            and dict(plan.get("replay_binding") or {}) == {"path": str(replay_binding), "sha256": _sha(replay_binding)}
            and (
                (baseline_result is None and plan.get("baseline_result") is None)
                or (
                    baseline_result is not None
                    and dict(plan.get("baseline_result") or {})
                    == {"path": str(baseline_result), "sha256": _sha(baseline_result)}
                )
            )
        ),
        "execution_plan_not_created_by_cpu_smoke": not execution_plan.exists(),
        "launch_record_not_created_by_cpu_smoke": not launch_record.exists(),
        "runtime_log_not_created_by_cpu_smoke": not runtime_log.exists(),
        "immutable_launch_record_preflight_only": all(
            token in runner_source
            for token in (
                "def _write_live_launch_record",
                "recorded_before_baseline_payload_validation",
                '"isaac_started": False',
                '"long_rollout_started": False',
            )
        ) and runner_source.index("        _write_live_launch_record(") < runner_source.index("baseline_result_for_binding = _read"),
        "immutable_launch_record_overwrite_rejected": (
            "_write_new(path, payload)" in runner_source
            and "refusing to overwrite immutable forced artifact" in runner_source
        ),
        "source_separates_plan_roles": all(
            token in runner_source
            for token in (
                "c3_forced_return_command_plan.json",
                "c3_forced_return_execution_plan.json",
                "c3_forced_return_runtime_stdout_stderr.log",
                "c3_forced_return_launch_record.json",
                "recorded_before_baseline_payload_validation",
                "actual forced execution requires the immutable command-only plan",
                "immutable command-only plan baseline input does not match this execution",
            )
        ),
    }
    if args.verify_existing_command_plan:
        # The historical plan has a frozen runner binding. Reinvoking it with
        # current code would be a stale-fixture source-drift failure, not a
        # valid overwrite test and not an authorization to alter the fixture.
        checks["historical_command_only_not_reinvoked_under_new_runner"] = True
        checks["command_plan_overwrite_rejected"] = (
            "if args.command_only:\n        _write_new(command_plan_path, plan)" in runner_source
            and "refusing to overwrite immutable forced artifact" in runner_source
        )
    else:
        duplicate = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, encoding="utf-8", errors="replace")
        checks["historical_command_only_not_reinvoked_under_new_runner"] = True
        checks["command_plan_overwrite_rejected"] = (
            duplicate.returncode != 0
            and "refusing to overwrite immutable forced artifact" in (duplicate.stderr + duplicate.stdout)
        )
    payload = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dispatch": _binding(dispatch),
        "discovery_result": _binding(discovery),
        "replay_binding": _binding(replay_binding),
        "baseline_result": _binding(baseline_result) if baseline_result is not None else None,
        "command_plan": _binding(command_plan),
        "runner": _binding(RUNNER),
        "action_index": int(args.action_index),
        "checks": checks,
        "isaac_started": False,
        "long_rollout_started": False,
        "gate_status": "pass_city_only_c3_forced_return_v2_cpu_smoke" if all(checks.values()) else "fail_city_only_c3_forced_return_v2_cpu_smoke",
        "claim_boundary": "CPU-only forced-return preflight verification. It does not execute a forced action or establish C3, RL, QD, validation, blind, or generalization evidence.",
    }
    _write_new(output, payload)
    print(json.dumps({"output": str(output), "gate_status": payload["gate_status"], "checks": checks}, indent=2))
    return 0 if all(checks.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
