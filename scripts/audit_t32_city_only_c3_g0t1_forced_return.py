"""Audit one completed City-only forced return without overstating replay semantics."""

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

import run_t32_c3_forced_return_label as forced
import t32_city_only_c3_single_lane_contract as contract


SCHEMA = "md_qd_swarm_t32_city_only_c3_g0t1_forced_return_audit_v1"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"missing artifact: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise ValueError(f"refusing to overwrite immutable City forced-return audit: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", delete=False, dir=path.parent) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=True, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", required=True, type=Path)
    parser.add_argument("--discovery-result", required=True, type=Path)
    parser.add_argument("--forced-result", required=True, type=Path)
    parser.add_argument("--label", required=True, type=Path)
    parser.add_argument("--live-status", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--expected-action-index", required=True, type=int)
    parser.add_argument("--expected-role", required=True)
    args = parser.parse_args()
    manifest_path = args.job_manifest.resolve()
    discovery_path = args.discovery_result.resolve()
    result_path = args.forced_result.resolve()
    label_path = args.label.resolve()
    status_path = args.live_status.resolve()
    errors: list[str] = []
    try:
        manifest = contract.validate(manifest_path)
        discovery = _read(discovery_path)
        result = _read(result_path)
        label = _read(label_path)
        live_status = _read(status_path)
        forced.validate_label_payload(label)
    except (OSError, ValueError, forced.ForcedReturnError, contract.CityPilotContractError) as exc:
        raise SystemExit(f"cannot audit City forced return: {exc}")
    decision = dict(discovery.get("decision") or {})
    expected_action = dict(list(discovery.get("selected_actions") or [])[int(args.expected_action_index)].get("action") or {})
    if result.get("status") != "pass_c3_forced_return" or int(result.get("execution_returncode", -1)) != 0:
        errors.append("forced executor did not produce a pass result")
    if int(result.get("action_index", -1)) != int(args.expected_action_index) or str(result.get("action_role") or "") != str(args.expected_role):
        errors.append("forced action identity/role differs from authorization")
    if str(result.get("candidate_action_id") or "") != str(expected_action.get("action_id") or ""):
        errors.append("forced result selected another action")
    for name, value in {
        "candidate_set_hash": decision.get("candidate_set_hash"),
        "public_state_hash": decision.get("public_state_hash"),
        "decision_context": decision.get("context"),
        "decision_update_index": decision.get("update_index"),
    }.items():
        if result.get(name) != value or label.get(name) != value:
            errors.append(f"result/label {name} does not match discovery")
    if str(dict(result.get("dispatch_manifest") or {}).get("sha256") or "") != _sha(manifest_path):
        errors.append("forced result binds another dispatch")
    if str(dict(result.get("discovery_result") or {}).get("sha256") or "") != _sha(discovery_path):
        errors.append("forced result binds another discovery")
    if str(dict(label.get("source_forced_result") or {}).get("sha256") or "") != _sha(result_path):
        errors.append("strict label binds another forced result")
    if result.get("hidden_leakage") is not False or label.get("hidden_leakage") is not False:
        errors.append("hidden leakage boundary is not false")
    if result.get("snapshot_clone") is not False or label.get("snapshot_clone") is not False:
        errors.append("replay was overstated as a snapshot clone")
    if result.get("replay_mode") != "replay_from_episode_start" or label.get("formal_oracle_claim") is not False:
        errors.append("replay/oracle claim boundary differs")
    weights = dict(label.get("return_weights") or {})
    if float(weights.get("qd_score", -1)) != 0.0 or float(weights.get("duplicate_coverage", -1)) != 0.0:
        errors.append("QD or F6 leaked into realized-return weights")
    if live_status.get("gate_status") != "matrix_row_complete" or live_status.get("matrix_row_execution_ok") is not True or int(live_status.get("policy_update_count", -1)) != 120:
        errors.append("forced live status does not show normal U120 completion")
    if Path(str(live_status.get("output_dir") or "")).resolve() != result_path.parent.resolve():
        errors.append("forced live status output differs from forced action shard")
    checks = {
        "strict_label_valid": not any("label" in error for error in errors),
        "forced_execution_pass": result.get("status") == "pass_c3_forced_return" and int(result.get("execution_returncode", -1)) == 0,
        "discovery_identity_bound": not any("discovery" in error or "candidate" in error or "public" in error or "decision" in error for error in errors),
        "route_lineage_present": bool(result.get("route_hash"))
        and bool(result.get("executed_route_hash"))
        and bool(dict(result.get("rollout_metrics") or {}).get("route_executed")),
        "hidden_leakage_false": result.get("hidden_leakage") is False and label.get("hidden_leakage") is False,
        "zero_qd_f6_return_weights": float(weights.get("qd_score", -1)) == 0.0 and float(weights.get("duplicate_coverage", -1)) == 0.0,
        "normal_u120_completion": not any("normal U120" in error or "live status" in error for error in errors),
    }
    realized_return = label.get("realized_return", label.get("score"))
    try:
        realized_return = float(realized_return)
    except (TypeError, ValueError):
        errors.append("strict label has no finite realized return")
        realized_return = None
    if realized_return is not None and result.get("realized_return") not in (None, realized_return):
        errors.append("forced result realized return differs from strict label")
    is_default = int(args.expected_action_index) == 0
    payload = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "job_manifest": {**_binding(manifest_path), "payload_sha256": manifest.get("payload_sha256")},
        "discovery_result": _binding(discovery_path),
        "forced_result": _binding(result_path),
        "strict_label": _binding(label_path),
        "live_status": _binding(status_path),
        "action": {"index": int(args.expected_action_index), "role": str(args.expected_role), "action_id": expected_action.get("action_id")},
        "realized_return": realized_return,
        "realized_return_provenance": (
            "strict_label.realized_return"
            if "realized_return" in label
            else "strict_label.score_legacy_equivalent_under_return_weight_contract"
        ),
        "checks": checks,
        "errors": errors,
        "gate_status": (
            "pass_city_only_c3_g0t1_default_forced_return"
            if is_default and not errors
            else "pass_city_only_c3_g0t1_nondefault_forced_return"
            if not errors
            else "fail_city_only_c3_g0t1_forced_return"
        ),
        "next_gate": "one_non_default_forced_return_preflight_only" if is_default and not errors else "next_authorized_action_preflight_only" if not errors else "blocked_city_forced_return_failure_diagnosis",
        "isaac_started": True,
        "long_rollout_started": True,
        "claim_boundary": "One City-only default replay from a clean episode start. It is a strict forced-return label only, not a cloned-state oracle, C3 training, RL, QD, map-disjoint, validation, or blind evidence.",
    }
    _write_new(args.output.resolve(), payload)
    print(json.dumps({"output": str(args.output.resolve()), "gate_status": payload["gate_status"], "errors": errors}, indent=2))
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
