"""CPU smoke for City C3 block-boundary stopping.

It exercises only the manager's stop-sentinel helpers.  No dispatch is loaded,
no subprocess is launched, and no Isaac process can be started.  The smoke
proves that a valid, project-local request stops a block only at a boundary,
preserves the list of already completed action shards, and refuses malformed
or duplicate halt artifacts.
"""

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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import manage_t32_city_only_c3_collection_block as manager


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise ValueError(f"refusing to overwrite immutable smoke artifact: {path}")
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


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _binding(path: Path) -> dict[str, Any]:
    return {"path": str(path.resolve()), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"refusing to overwrite immutable smoke artifact: {output}")
    if output.drive.upper() == "F:" or not output.is_relative_to(ROOT):
        parser.error("output must be project-local and outside F:")

    work = ROOT / "debug" / ".city_collection_block_control_smoke"
    if work.exists():
        parser.error(f"stale smoke work directory exists: {work}")
    work.mkdir(parents=True)
    try:
        sentinel = work / "stop_request.json"
        malformed = work / "malformed_stop_request.json"
        audit_root = work / "audits"
        action_root = work / "block"
        action_root.mkdir()
        _atomic_json(
            sentinel,
            {
                "schema": "md_qd_swarm_t32_city_only_c3_block_stop_request_v1",
                "stop_requested": True,
                "reason": "CPU smoke verifies safe action-boundary halt",
            },
        )
        _atomic_json(malformed, {"schema": "wrong", "stop_requested": True, "reason": "bad"})
        job = {"job_id": "cpu_smoke_seed0_g0t1", "scenario_cell_id": "G0T1"}
        status: dict[str, Any] = {"state": "forced_action_complete", "action_index": 0}
        checks: dict[str, bool] = {}
        checks["absent_sentinel_is_noop"] = manager._stop_request(work / "absent.json") is None
        try:
            manager._stop_request(malformed)
        except manager.BlockError:
            checks["malformed_sentinel_fail_closed"] = True
        else:
            checks["malformed_sentinel_fail_closed"] = False
        checks["valid_sentinel_parses"] = manager._stop_request(sentinel) is not None
        halted = manager._halt_at_boundary(
            stop_sentinel=sentinel,
            audit_root=audit_root,
            output=action_root,
            status=status,
            job=job,
            completed_indices=[0],
        )
        halt = audit_root / "city_only_c3_cpu_smoke_seed0_g0t1_boundary_halt_v1.json"
        live = action_root / "live_collection_block_status.json"
        halt_payload = json.loads(halt.read_text(encoding="utf-8")) if halt.is_file() else {}
        live_payload = json.loads(live.read_text(encoding="utf-8")) if live.is_file() else {}
        checks["valid_sentinel_halts_at_boundary"] = halted is True
        checks["halt_artifact_is_action_local"] = (
            halt_payload.get("gate_status") == "halted_city_only_c3_collection_block_at_safe_boundary"
            and halt_payload.get("completed_action_indices") == [0]
            and halt_payload.get("isaac_started") is False
            and halt_payload.get("long_rollout_started") is False
        )
        checks["live_status_records_safe_halt"] = (
            live_payload.get("state") == "halted_at_safe_action_boundary"
            and live_payload.get("completed_action_indices") == [0]
            and dict(live_payload.get("boundary_halt") or {}) == _binding(halt)
        )
        checks["no_result_or_label_created"] = not any(
            path.exists()
            for path in (
                action_root / "forced_returns" / "action_01" / "c3_forced_return_result.json",
                action_root / "forced_returns" / "action_01" / "c3_closed_loop_label.json",
            )
        )
        try:
            manager._halt_at_boundary(
                stop_sentinel=sentinel,
                audit_root=audit_root,
                output=action_root,
                status=status,
                job=job,
                completed_indices=[0],
            )
        except manager.BlockError:
            checks["duplicate_halt_artifact_fail_closed"] = True
        else:
            checks["duplicate_halt_artifact_fail_closed"] = False
        payload = {
            "schema": "md_qd_swarm_t32_city_only_c3_collection_block_control_smoke_v1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "manager": _binding(Path(manager.__file__)),
            "checks": checks,
            "gate_status": (
                "pass_city_only_c3_collection_block_control_smoke"
                if all(checks.values()) else "fail_city_only_c3_collection_block_control_smoke"
            ),
            "isaac_started": False,
            "long_rollout_started": False,
            "claim_boundary": "CPU-only manager-control smoke. It creates no dispatch, Isaac process, forced-return label, collection datum, C3 training, RL, QD, validation or blind evidence.",
        }
        _write_new(output, payload)
    finally:
        import shutil
        shutil.rmtree(work, ignore_errors=False)
    print(json.dumps({"output": str(output), "gate_status": payload["gate_status"], "checks": checks}, indent=2))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
