"""CPU-only contract smoke for target-free parent supervision.

The real Isaac child can immediate-exit from ``SimulationApp.close`` before
its own outer ``finally`` runs.  This smoke uses no Isaac process: it creates
only a deterministic child payload and verifies that the parent finalizer
promotes it after a clean child exit, while malformed or failed children never
become ``process_exit_ready``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import supervise_t32_target_free_reference as supervision


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _runner(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# deterministic CPU-only runner placeholder\n", encoding="utf-8")


def _payload(*, seed: int, updates: int, candidate_count: int = 0) -> tuple[dict[str, Any], dict[str, Any]]:
    routes = [
        {
            "agent_id": agent_id,
            "policy_update_indices": list(range(updates)),
            "root_xyz_m": [[float(agent_id), 0.0, 2.0] for _ in range(updates)],
        }
        for agent_id in range(8)
    ]
    trace = {
        "target_free_reference": True,
        "trace_complete": True,
        "base_seed": seed,
        "policy_update_count": updates,
        "hidden_target_count": 0,
        "discovery_event_count": 0,
        "target_state_event_count": 0,
        "target_coordinates_emitted": False,
        "root_pose_routes": routes,
    }
    curve = {
        f"U{point}": 0.0 if point <= updates else None
        for point in range(10, 501, 10)
    }
    gate = {
        "city_lite_execution_mode": "target_free_default_reference",
        "target_free_default_reference_mode": True,
        "gate_status": "matrix_row_complete",
        "matrix_row_execution_ok": True,
        "policy_update_count": updates,
        "hidden_manifest_loaded_by_policy": False,
        "targets_found": 0,
        "targets_confirmed": 0,
        "fixed_default_route_execution": {
            "execution_complete": True,
            "candidate_action_decision_count": candidate_count,
            "authority": "fixed_public_default_bound_before_discovery",
        },
        "target_free_default_reference_trace": trace,
        "confirmed_return_curve": curve,
        "confirmed_return_curve_contract": {
            "curve_interval_updates": 10,
            "curve_horizon_updates": 500,
            "completed_policy_updates": updates,
            "complete_through_curve_horizon": updates == 500,
            "hidden_coordinates_consumed": False,
            "unobserved_horizon_encoding": "null",
        },
        "live_run_state": "payload_written_close_pending",
    }
    status = {"live_run_state": "payload_written_close_pending"}
    return gate, status


def _case(*, root: Path, name: str, seed: int, updates: int, returncode: int, mutate: str | None = None) -> bool:
    directory = root / name
    output = directory / "output"
    runner = directory / "runner.py"
    _runner(runner)
    gate, status = _payload(seed=seed, updates=updates)
    if mutate == "incomplete_curve":
        gate["confirmed_return_curve"].pop("U500")
    elif mutate == "future_zero":
        gate["confirmed_return_curve"]["U60"] = 0.0
    elif mutate == "observed_null":
        gate["confirmed_return_curve"][f"U{updates}"] = None
    elif mutate == "candidate_action":
        gate["fixed_default_route_execution"]["candidate_action_decision_count"] = 1
    _write_json(output / "gate_decision.json", gate)
    _write_json(output / "live_run_status.json", status)
    promoted = False
    try:
        supervision._promote_after_child_exit(
            output_dir=output,
            expected_seed=seed,
            runner_path=runner,
            child_returncode=returncode,
            expected_policy_updates=updates,
        )
        promoted = True
    except supervision.SupervisionError:
        pass
    finished = _read_json(output / "gate_decision.json")
    ready = finished.get("live_run_state") == "process_exit_ready"
    if returncode == 0 and mutate is None:
        return promoted and ready and _read_json(output / "live_run_status.json").get("live_run_state") == "process_exit_ready"
    return not promoted and not ready and dict(finished.get("target_free_reference_supervision") or {}).get("result") == "fail"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise SystemExit(f"refusing to overwrite smoke output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".t32-target-free-supervisor-", dir=str(output.parent)))
    try:
        checks = {
            "u50_clean_child_promotes_fixed_curve": _case(
                root=temporary, name="u50_pass", seed=615904321, updates=50, returncode=0
            ),
            "child_nonzero_never_promotes": _case(
                root=temporary, name="child_nonzero", seed=615904322, updates=50, returncode=1
            ),
            "incomplete_reporting_curve_never_promotes": _case(
                root=temporary, name="curve_bad", seed=615904323, updates=50, returncode=0,
                mutate="incomplete_curve",
            ),
            "unobserved_prefix_point_must_be_null": _case(
                root=temporary, name="future_zero", seed=615904326, updates=50, returncode=0,
                mutate="future_zero",
            ),
            "observed_prefix_point_must_be_numeric_zero": _case(
                root=temporary, name="observed_null", seed=615904327, updates=50, returncode=0,
                mutate="observed_null",
            ),
            "candidate_action_never_promotes": _case(
                root=temporary, name="candidate_bad", seed=615904324, updates=50, returncode=0,
                mutate="candidate_action",
            ),
            "u500_clean_child_promotes_complete_curve": _case(
                root=temporary, name="u500_pass", seed=615904325, updates=500, returncode=0
            ),
        }
        result = {
            "schema": "md_qd_swarm_t32_target_free_reference_supervision_smoke_v1",
            "checks": checks,
            "result": "pass" if all(checks.values()) else "fail",
            "isaac_started": False,
            "claim_boundary": "CPU-only parent-finalization contract smoke; no physical route or C3 label is claimed.",
        }
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
    _write_json(output, result)
    print(json.dumps({"result": result["result"], "checks": len(checks)}, sort_keys=True))
    return 0 if result["result"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
