"""Fail-closed smoke for CURRENT_STATUS C2b execution-progress discovery.

The status renderer must distinguish an unlaunched C2b study from a registered
study with source-bound partial rows, without treating either as a C2 gate.
This synthetic smoke never invokes Isaac or reads a live experiment output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import update_t32_current_status as current_status  # noqa: E402


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_fixture(root: Path, contract_hash: str) -> tuple[Path, Path, list[tuple[str, str]]]:
    notes = root / "paper_notes"
    output = notes / "study" / "live_rows"
    manifest_path = notes / "study" / "c2b_manifest.json"
    task_keys = [("job_0", "forced_default_anchor"), ("job_0", "f9_useful_peer")]
    manifest = {
        "schema": "md_qd_swarm_t32_c2b_slate_job_manifest_v2",
        "study_mode": "micro",
        "payload_sha256": "b" * 64,
        "contracts": {"machine": {"sha256": contract_hash}},
    }
    _write_json(manifest_path, manifest)
    plan_path = output / "c2b_slate_parallel_plan.json"
    _write_json(
        plan_path,
        {
            "schema": "md_qd_swarm_t32_c2b_slate_parallel_plan_v2",
            "job_manifest": str(manifest_path),
            "job_manifest_sha256": _sha256(manifest_path),
            "job_manifest_payload_sha256": manifest["payload_sha256"],
            "task_count": len(task_keys),
            "tasks": [
                {"job_id": job_id, "action_role": action_role}
                for job_id, action_role in task_keys
            ],
        },
    )
    return notes, manifest_path, task_keys


def _write_result(
    output: Path,
    manifest_path: Path,
    key: tuple[str, str],
    *,
    suffix: str,
) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _write_json(
        output / suffix / "c2b_slate_live_result.json",
        {
            "schema": "md_qd_swarm_t32_c2b_slate_live_result_v2",
            "job_manifest_sha256": _sha256(manifest_path),
            "job_manifest_payload_sha256": manifest["payload_sha256"],
            "job_id": key[0],
            "action_role": key[1],
            "execution_ok": True,
            "activation_gate_status": "pass_c2b_slate_activation",
            "outcome_horizon_completed": True,
        },
    )


def _state(notes: Path, contract_hash: str) -> dict[str, Any]:
    progress, diagnostics = current_status._discover_current_c2b_execution_progress(
        contract_hash,
        notes_root=notes,
    )
    assert not diagnostics, diagnostics
    assert set(progress) == {"micro"}, progress
    return progress["micro"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "debug" / "t32_current_status_c2b_execution_progress_smoke.json",
    )
    args = parser.parse_args()
    contract_hash = "a" * 64
    checks: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="t32_c2b_execution_progress_") as temporary:
        temp_root = Path(temporary)
        notes, manifest_path, keys = _build_fixture(temp_root, contract_hash)
        output = notes / "study" / "live_rows"

        registered = _state(notes, contract_hash)
        assert registered["execution_state"] == "registered_pending_execution", registered
        assert registered["observed_action_rows"] == 0, registered
        checks.append({"case": "registered_pending", "state": registered["execution_state"]})

        _write_result(output, manifest_path, keys[0], suffix="row0")
        partial = _state(notes, contract_hash)
        assert partial["execution_state"] == "execution_started_gate_pending", partial
        assert partial["observed_action_rows"] == 1, partial
        assert partial["execution_ok_action_rows"] == 1, partial
        assert partial["activation_pass_action_rows"] == 1, partial
        assert partial["gate_status"] is None and not partial["retrain_permission"], partial
        checks.append({"case": "partial", "state": partial["execution_state"]})

        unreadable_path = output / "write_in_progress" / "c2b_slate_live_result.json"
        unreadable_path.parent.mkdir(parents=True, exist_ok=True)
        unreadable_path.write_text("{partial write", encoding="utf-8")
        transient = _state(notes, contract_hash)
        assert transient["execution_state"] == "execution_artifact_write_or_read_pending", transient
        assert transient["unreadable_result_artifact_count"] == 1, transient
        assert transient["gate_status"] is None and not transient["retrain_permission"], transient
        checks.append({"case": "transient_write_not_algorithm_failure", "state": transient["execution_state"]})
        unreadable_path.unlink()

        _write_result(output, manifest_path, keys[1], suffix="row1")
        complete = _state(notes, contract_hash)
        assert complete["execution_state"] == "execution_complete_audit_pending", complete
        assert complete["observed_action_rows"] == 2, complete
        assert complete["outcome_horizon_completed_action_rows"] == 2, complete
        checks.append({"case": "complete_pending_audit", "state": complete["execution_state"]})

        _write_result(output, manifest_path, keys[1], suffix="duplicate")
        invalid = _state(notes, contract_hash)
        assert invalid["execution_state"] == "execution_artifact_integrity_invalid", invalid
        assert invalid["gate_status"] is None and not invalid["retrain_permission"], invalid
        checks.append({"case": "duplicate_rejected", "state": invalid["execution_state"]})

    payload = {
        "schema": "md_qd_swarm_t32_current_status_c2b_execution_progress_smoke_v1",
        "passed": True,
        "checks": checks,
        "claim_boundary": "Synthetic execution-progress discovery only; no C2b gate, outcome metric, or training unlock is evaluated.",
    }
    _write_json(args.output, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
