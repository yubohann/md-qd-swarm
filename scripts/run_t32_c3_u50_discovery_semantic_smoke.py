"""Run one source-bound U50 target-bearing CandidateSet semantic smoke."""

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
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import build_t32_c3_u50_discovery_semantic_smoke as u50_inputs
import run_t32_c3_candidate_discovery as discovery


SCHEMA = "md_qd_swarm_t32_c3_u50_discovery_semantic_smoke_result_v1"


class U50DiscoveryRunError(ValueError):
    pass


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise U50DiscoveryRunError(f"missing source-bound file: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _read(path: Path, *, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise U50DiscoveryRunError(f"cannot read {label}: {path}") from exc
    if not isinstance(value, dict):
        raise U50DiscoveryRunError(f"{label} must be a JSON object: {path}")
    return value


def _atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise U50DiscoveryRunError(f"refusing to overwrite immutable semantic-smoke result: {path}")
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _source_is_current(bundle: dict[str, Any], key: str) -> Path:
    binding = dict(bundle.get(key) or {})
    path = Path(str(binding.get("path") or "")).resolve()
    if binding != _binding(path):
        raise U50DiscoveryRunError(f"U50 semantic-smoke source binding drifted: {key}")
    return path


def _route_contract_check(selected: list[dict[str, Any]]) -> bool:
    for row in selected:
        role = str(row.get("role") or "")
        if role not in discovery.OPPORTUNITY_FAMILIES:
            continue
        action = dict(row.get("action") or {})
        contract = dict(dict(action.get("metadata") or {}).get("public_route_contract") or {})
        semantic = dict(contract.get("proposal_route_report_semantic") or {})
        if (
            not str(contract.get("proposal_route_hash") or "")
            or not list(contract.get("proposal_route_cells") or [])
            or contract.get("route_executable") is not True
            or contract.get("public_only") is not True
            or contract.get("evaluator_hidden_state_used") is not False
            or not str(semantic.get("route_mode") or "")
        ):
            return False
    return True


def run(*, bundle_path: Path) -> dict[str, Any]:
    bundle_path = bundle_path.resolve()
    bundle = _read(bundle_path, label="U50 discovery semantic-smoke bundle")
    if bundle.get("schema") != u50_inputs.SCHEMA:
        raise U50DiscoveryRunError("unsupported U50 semantic-smoke bundle schema")
    for key in (
        "source_target_free_u50_bundle",
        "source_target_free_gate",
        "scene_contract",
        "runtime_admission",
        "isaac_python",
        "runner",
        "target_sampler",
        "candidate_discovery_parent",
        "descriptor_ranker",
        "public_manifest",
        "hidden_manifest_evaluator_only",
        "target_geometry_audit",
    ):
        _source_is_current(bundle, key)
    if dict(bundle.get("permissions") or {}).get("u50_discovery_semantic_smoke") is not False:
        raise U50DiscoveryRunError("U50 semantic bundle must remain permissions-closed until explicit execution")
    execution = dict(bundle.get("execution") or {})
    updates = int(execution.get("policy_updates", -1))
    if (
        updates != 50
        or list(execution.get("reported_curve_updates") or []) != list(range(10, 501, 10))
        or int(execution.get("parallelism", -1)) != 1
        or int(execution.get("retry", -1)) != 0
    ):
        raise U50DiscoveryRunError("U50 semantic execution boundary drifted")
    output = Path(str(bundle.get("expected_gate_decision") or "")).resolve().parent
    if output.exists():
        raise U50DiscoveryRunError(f"U50 semantic runner output already exists: {output}")
    command = [str(value) for value in list(bundle.get("child_command") or [])]
    if not command or command[0] != str(_source_is_current(bundle, "isaac_python")):
        raise U50DiscoveryRunError("U50 semantic child command Isaac binding drifted")
    completed = subprocess.run(command, cwd=ROOT)
    if completed.returncode != 0:
        raise U50DiscoveryRunError(f"U50 semantic discovery child returned {completed.returncode}")
    gate = discovery._promote_after_child_exit(
        output=output,
        child_returncode=int(completed.returncode),
        expected_policy_updates=updates,
        runner_path=_source_is_current(bundle, "runner"),
    )
    discovery._assert_e8g_gate_allows_discovery(gate, control_contract=None)
    report, candidate_set, selected = discovery.select_candidate_decision(
        list(gate.get("candidate_action_decision_reports") or []),
        dict(bundle.get("candidate_sampling") or {}),
    )
    result = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "pass_c3_u50_discovery_semantic_smoke",
        "execution_returncode": int(completed.returncode),
        "bundle": _binding(bundle_path),
        "source_gate": _binding(output / "gate_decision.json"),
        "source_status": _binding(output / "live_run_status.json"),
        "seed": int(bundle["seed"]),
        "policy_updates": updates,
        "candidate_decision": {
            "context": discovery._context(report),
            "update_index": discovery._update(report),
            "public_state_hash": candidate_set.public_state_hash,
            "candidate_set_hash": candidate_set.candidate_set_hash,
            "candidate_set": candidate_set.to_dict(),
        },
        "selected_actions": selected,
        "hidden_leakage": False,
        "route_lineage_required": True,
        "snapshot_clone": False,
        "replay_mode": "replay_from_episode_start",
        "formal_claim_allowed": False,
    }
    curve = dict(gate.get("confirmed_return_curve") or {})
    curve_contract = dict(gate.get("confirmed_return_curve_contract") or {})
    checks = {
        "durable_parent_completion": gate.get("live_run_state") == "process_exit_ready",
        "u50_completed": int(gate.get("policy_update_count", -1)) == updates,
        "common_u10_to_u500_curve": set(curve) == {f"U{point}" for point in range(10, 501, 10)},
        "honest_incomplete_u500_marker": int(curve_contract.get("completed_policy_updates", -1)) == updates
        and curve_contract.get("complete_through_curve_horizon") is False,
        "hidden_policy_false": gate.get("hidden_manifest_loaded_by_policy") is False,
        "four_slot_candidate_set": len(selected) == 4
        and [str(row.get("role") or "") for row in selected]
        == [discovery.DEFAULT_ROLE, *discovery.OPPORTUNITY_FAMILIES, discovery.F9_ROLE],
        "candidate_set_hash_bound": candidate_set.candidate_set_hash
        == str(dict(result["candidate_decision"]).get("candidate_set_hash") or ""),
        "route_contracts_bound": _route_contract_check(selected),
    }
    result["checks"] = checks
    result["claim_boundary"] = str(bundle["claim_boundary"])
    if not all(checks.values()):
        result["status"] = "fail_c3_u50_discovery_semantic_smoke"
    destination = bundle_path.parent / "u50_discovery_semantic_smoke_result.json"
    _atomic(destination, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = run(bundle_path=args.bundle)
    except (U50DiscoveryRunError, discovery.DiscoveryError, OSError, KeyError, TypeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps({"status": result["status"], "checks": result["checks"]}, sort_keys=True))
    return 0 if result["status"].startswith("pass_") else 1


if __name__ == "__main__":
    raise SystemExit(main())
