"""Audit whether a consumed r7 action_02 may legally continue after prelaunch failure.

This is intentionally CPU-only.  It distinguishes the historical V3 recovery
precedent from r7's stricter one-invocation stop rule, and never creates an
authorization or starts Isaac.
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
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
REGISTRY = PLAN / "EXPERIMENT_REGISTRY.yaml"
STATUS = PLAN / "CURRENT_STATUS.json"
AUTHORIZATION = PLAN / "T32_CITY_ONLY_C3_R7_ACTION02_FORCED_AUTHORIZATION_V1_2026-07-14.json"
HISTORICAL_V3_FAILURE = (
    ROOT
    / "paper_notes"
    / "t32_rivermark_city_recovery_v4_20260713"
    / "historical_v3_prelaunch_parameter_bridge_failure.json"
)
R7_FAILURE = ROOT / "debug" / "t32_systemic_audit_20260713" / "city_only_c3_r7_action02_prelaunch_parameter_bridge_failure_v1.json"
HARDENING_AUDIT = ROOT / "debug" / "t32_systemic_audit_20260713" / "city_only_c3_r7_action02_launch_record_hardening_source_binding_audit_v1.json"
ACTION_DIR = (
    ROOT
    / "paper_notes"
    / "t32_city_only_c3_collection_dispatch_cityslate_20260713_r7"
    / "runs"
    / "seed2026079701"
    / "g0t1"
    / "forced_returns"
    / "action_02"
)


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
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(rendered)
            handle.flush()
            os.fsync(handle.fileno())
        if path.exists():
            raise FileExistsError(f"refusing to overwrite immutable continuation audit: {path}")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    historical, failure = _read(HISTORICAL_V3_FAILURE), _read(R7_FAILURE)
    authorization, registry, status = _read(AUTHORIZATION), _read(REGISTRY), _read(STATUS)
    hardening = _read(HARDENING_AUDIT)
    current_permission = dict(registry.get("current_permission") or {})
    status_permission = dict(status.get("current_permission") or {})
    registry_binding = dict(registry.get("c3_source_binding") or {})
    status_binding = dict(status.get("c3_source_binding") or {})
    execution_artifacts = [
        ACTION_DIR / "c3_forced_return_launch_record.json",
        ACTION_DIR / "c3_forced_return_execution_plan.json",
        ACTION_DIR / "c3_forced_return_runtime_stdout_stderr.log",
        ACTION_DIR / "c3_forced_return_result.json",
        ACTION_DIR / "c3_closed_loop_label.json",
        ACTION_DIR / "gate_decision.json",
        ACTION_DIR / "c3_forced_return_strict_audit_v1.json",
    ]
    exact_permission = "city_only_c3_r7_seed2026079701_g0t1_action02_forced_allowed_after_preflight"
    checks = {
        "historical_v3_prelaunch_precedent_is_scoped_not_reused": (
            historical.get("classification") == "execution_failure"
            and historical.get("scientific_result") is False
            and historical.get("isaac_started") is False
            and historical.get("next_action") == "new isolated V4 dispatch with command-only plan generated before preflight/launch"
        ),
        "r7_failure_has_no_scientific_execution": (
            failure.get("failure_classification") == "execution_prelaunch_parameter_bridge_failure"
            and failure.get("scientific_interpretation") == "none_no_isaac_or_candidate_execution"
            and failure.get("isaac_started") is False
            and failure.get("long_rollout_started") is False
            and failure.get("retry_permitted") is False
        ),
        "r7_authorization_consumes_the_one_invocation": (
            authorization.get("status") == "authorized_exactly_one_action02_runtime_opportunity_forced_replay"
            and dict(authorization.get("permissions") or {}).get("r7_seed2026079701_g0t1_action02_forced_replay") is True
            and authorization.get("stop_rule")
            == "One invocation only. Execution, route override, return-label, safety, physics, or runtime failure consumes this authorization; no retry or automatic next action is authorized."
        ),
        "current_authority_closes_direct_action02_continuation": (
            current_permission.get(exact_permission) is False
            and status_permission.get(exact_permission) is False
            and "No replay retry, later action, G1, collection, or training is authorized."
            in str(current_permission.get("c3_reason") or "")
            and dict(status.get("stage_status") or {}).get("return_supervised_training", {}).get("status")
            == "blocked_city_only_r7_seed2026079701_g0t1_action02_prelaunch_parameter_bridge_failure"
        ),
        "no_r7_action02_execution_artifact_exists": not any(path.exists() for path in execution_artifacts),
        "current_code_hardening_is_bound_without_retroactive_execution": (
            hardening.get("gate_status") == "pass_city_only_c3_forced_return_v2_historical_prelaunch_hardening"
            and hardening.get("binding_mode") == "historical_prelaunch_failure_current_code_hardening"
            and hardening.get("isaac_started") is False
            and hardening.get("long_rollout_started") is False
            and dict(registry_binding.get("city_only_action02_prelaunch_failure") or {}) == _binding(R7_FAILURE)
            and dict(status_binding.get("city_only_action02_prelaunch_failure") or {}) == _binding(R7_FAILURE)
        ),
    }
    payload = {
        "schema": "md_qd_swarm_t32_city_only_c3_r7_prelaunch_continuation_eligibility_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "historical_v3_prelaunch_failure": _binding(HISTORICAL_V3_FAILURE),
        "r7_action02_authorization": _binding(AUTHORIZATION),
        "r7_action02_prelaunch_failure": _binding(R7_FAILURE),
        "current_hardening_source_binding_audit": _binding(HARDENING_AUDIT),
        "checks": checks,
        "direct_r7_action02_continuation_eligible": False,
        "permitted_now": [
            "CPU-only auditing and source/authority repair that does not alter the r7 task or execute a rollout.",
        ],
        "prohibited_now": [
            "retrying r7 action_02",
            "starting action_03 or G1T1",
            "adding a seed or changing targets, horizon, reward, runtime overlay, or safety contract",
            "starting collection, training, C4, C5, validation64, or blind128",
        ],
        "future_protocol_requirements": [
            "A separately versioned active protocol must explicitly explain why it is not a retry of the consumed r7 action_02 authority.",
            "It must preserve all immutable r7 artifacts and bind a new dispatch, output root, source hashes, stop rule, and scoped authorization before any Isaac command.",
            "It must not silently alter the City-only task, candidate ordering, return weights, safety contract, sealed splits, or claim boundary.",
        ],
        "gate_status": (
            "pass_city_only_c3_r7_direct_action02_continuation_ineligible"
            if all(checks.values()) else "fail_city_only_c3_r7_continuation_eligibility_audit"
        ),
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": "Authority-eligibility diagnosis only. It creates no authorization, Isaac execution, return label, C3 training, RL, QD, validation, blind, or generalization evidence.",
    }
    _write_new(args.output.resolve(), payload)
    print(json.dumps({"output": str(args.output.resolve()), "gate_status": payload["gate_status"], "checks": checks}, indent=2))
    return 0 if all(checks.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
