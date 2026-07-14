"""Quarantine an interrupted C3 forced-action shard without relabelling it.

This is deliberately an audit, not a recovery runner.  It verifies that an
operator-cancelled shard has no terminal result or label, binds the partial
operational provenance, and records the only lawful successor path: after the
scene gate is repaired, make a new versioned dispatch, fresh seed, discovery,
and output root.  The interrupted shard can never be resumed or overwritten.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_PARTIAL = ("command_plan", "execution_plan", "live_status", "runtime_log")
FORBIDDEN_TERMINAL = (
    "c3_forced_return_result.json",
    "c3_closed_loop_label.json",
    "gate_decision.json",
    "c3_forced_return_strict_audit_v1.json",
)


class QuarantineError(ValueError):
    """Raised when a partial action could be silently confused with a label."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise QuarantineError(f"expected JSON object: {path}")
    return payload


def _path(value: str) -> Path:
    candidate = Path(value)
    return candidate.resolve() if candidate.is_absolute() else (ROOT / candidate).resolve()


def _binding(path: Path) -> dict[str, Any]:
    if not path.is_file() or not path.is_relative_to(ROOT) or path.drive.upper() == "F:":
        raise QuarantineError(f"artifact must be project-local and outside F:: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _matches(record: dict[str, Any], path: Path) -> bool:
    return path.is_file() and str(record.get("sha256") or "") == _sha(path)


def _command_value(command: list[Any], flag: str) -> str | None:
    values = [str(value) for value in command]
    try:
        return values[values.index(flag) + 1]
    except (ValueError, IndexError):
        return None


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise QuarantineError(f"refusing to overwrite immutable quarantine audit: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="\n", delete=False, dir=path.parent
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cancellation", type=Path, required=True)
    parser.add_argument("--partial-action-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cancellation_path, partial_dir, output = (
        args.cancellation.resolve(), args.partial_action_dir.resolve(), args.output.resolve()
    )
    if output.exists():
        parser.error(f"refusing to overwrite immutable quarantine audit: {output}")
    if not output.is_relative_to(ROOT) or output.drive.upper() == "F:":
        parser.error("output must be project-local and outside F:")
    cancellation = _read(cancellation_path)
    if cancellation.get("schema") != "md_qd_swarm_t32_c3_operator_cancellation_v1":
        parser.error("unexpected cancellation schema")
    rows = dict(cancellation.get("action_01_partial_artifacts") or {})
    if set(rows) != set(REQUIRED_PARTIAL):
        parser.error("cancellation record has an incomplete partial-artifact inventory")
    partial_paths = {name: _path(str(dict(rows[name]).get("path") or "")) for name in REQUIRED_PARTIAL}
    command = _read(partial_paths["command_plan"])
    execution = _read(partial_paths["execution_plan"])
    live = _read(partial_paths["live_status"])
    terminal_matches = {
        name: not (partial_dir / name).exists() for name in FORBIDDEN_TERMINAL
    }
    checks = {
        "cancellation_explicitly_ineligible": cancellation.get("label_eligibility") is False,
        "partial_artifacts_are_all_under_declared_shard": all(path.parent == partial_dir for path in partial_paths.values()),
        "partial_artifact_hashes_match_cancellation": all(_matches(dict(rows[name]), path) for name, path in partial_paths.items()),
        "command_and_execution_bind_declared_shard": (
            _command_value(list(command.get("e8g_command") or []), "--output-dir") is not None
            and Path(str(_command_value(list(command.get("e8g_command") or []), "--output-dir"))).resolve() == partial_dir
            and _path(str(dict(execution.get("command_plan") or {}).get("path") or "")).parent == partial_dir
            and int(execution.get("action_index", -1)) == int(command.get("action_index", -2))
        ),
        "partial_progress_is_nonterminal": (
            int(live.get("policy_update_count", -1)) >= 0
            and int(live.get("policy_update_count", -1)) < int(live.get("planned_policy_update_count", -1))
        ),
        "stale_running_live_status_is_quarantined": live.get("live_run_state") == "running",
        "no_terminal_result_label_or_gate": all(terminal_matches.values()),
        "partial_action_path_is_not_a_successor_output": partial_dir.name == "action_01",
        "cancellation_claim_boundary_denies_scientific_result": "not an execution failure" in str(cancellation.get("claim_boundary") or "").lower(),
    }
    payload = {
        "schema": "md_qd_swarm_t32_city_only_c3_interrupted_action_quarantine_audit_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "cancellation": _binding(cancellation_path),
        "partial_action_dir": str(partial_dir),
        "partial_artifacts": {name: _binding(path) for name, path in partial_paths.items()},
        "terminal_files_absent": terminal_matches,
        "checks": checks,
        "gate_status": (
            "pass_city_only_c3_interrupted_action_quarantined_no_successor_authorized"
            if all(checks.values()) else "fail_city_only_c3_interrupted_action_quarantine"
        ),
        "successor_requirements": [
            "retain the cancelled partial shard unchanged and never resume it",
            "restore a complete versioned City asset package and pass USD resolution",
            "complete a static geometry/target/collision/sensor impact audit",
            "if geometry changes, create a new scene/target version and use fresh City seed(s)",
            "create a new dispatch, discovery, action-local output root, source binding, preflight and scoped authorization",
        ],
        "permissions": {
            "resume_partial_action": False,
            "reuse_partial_output_dir": False,
            "reuse_partial_discovery_as_successor": False,
            "new_runtime_successor_authorized": False,
            "c3_training": False,
            "c4": False,
            "c5": False,
            "validation64": False,
            "blind128": False,
        },
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": "CPU-only interrupted-action quarantine audit. The partial action is operational provenance, not a forced-return result, label, training datum, execution failure, scientific negative, RL or QD evidence.",
    }
    _write_new(output, payload)
    print(json.dumps({"output": str(output), "gate_status": payload["gate_status"], "checks": checks}, indent=2))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
