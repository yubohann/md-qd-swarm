"""CPU-only command-plan smoke for the old-Rivermark-city C3 recovery executor."""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import build_t32_c3_collection_dispatch_manifest as dispatch
import run_t32_c3_candidate_discovery as discovery
import run_t32_c3_forced_return_label as forced
import smoke_t32_c3_collection_executor as legacy_smoke


SCHEMA = "md_qd_swarm_t32_rivermark_city_recovery_executor_smoke_v1"
DEFAULT_AUTHORIZATION = dispatch.RECOVERY_AUTHORIZATION
DEFAULT_TARGET_AUDIT = (
    ROOT / "paper_notes" / "t32_rivermark_city_recovery_v1_20260713"
    / "rivermark_city_recovery_target_pair_static_audit.json"
)
DEFAULT_OUTPUT = (
    ROOT / "paper_notes" / "t32_rivermark_city_recovery_v1_20260713"
    / "c3_rivermark_city_recovery_executor_contract_smoke.json"
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise ValueError(f"refusing to overwrite immutable recovery smoke: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _rehash(payload: dict[str, Any]) -> dict[str, Any]:
    clone = copy.deepcopy(payload)
    clone.pop("payload_sha256", None)
    clone["payload_sha256"] = dispatch._payload_sha256(clone)
    return clone


def run(output: Path, *, authorization: Path, target_audit: Path) -> dict[str, Any]:
    positive: dict[str, bool] = {}
    negative: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="t32_rivermark_city_recovery_smoke_") as temporary:
        temp = Path(temporary)
        manifest_path = temp / "dispatch.json"
        manifest = dispatch.build_rivermark_city_recovery(
            manifest_path,
            authorization_path=authorization.resolve(),
            target_audit=target_audit.resolve(),
            run_root=temp / "runs",
        )
        dispatch.validate(manifest_path)
        positive["recovery_dispatch_valid"] = True
        positive["city_scene_family_bound"] = all(
            str(row.get("layout_id") or "") == "RIVERMARK_CITY" for row in manifest["jobs"]
        )
        positive["paired_g0t1_g1t1_jobs"] = {row["scenario_cell_id"] for row in manifest["jobs"]} == {"G0T1", "G1T1"}
        positive["static_target_gate_bound"] = (
            json.loads(target_audit.read_text(encoding="utf-8"))["gate_status"]
            == "pass_rivermark_city_recovery_target_pair_static_support"
        )
        positive["u120_single_lane_budget_bound"] = (
            int(manifest["budget"]["candidate_discovery_policy_updates"]) == 120
            and int(manifest["budget"]["steps_per_update"]) == 80
            and int(manifest["execution"]["initial_parallel_isaac_processes"]) == 1
            and int(manifest["budget"]["maximum_parallel_isaac_processes"]) == 2
        )
        positive["protected_stage_permissions_off"] = all(
            manifest["permissions"][key] is False
            for key in ("full_c3_collection", "c3_training", "c4", "c5", "validation64", "blind128")
        )

        g0 = next(row for row in manifest["jobs"] if row["scenario_cell_id"] == "G0T1")
        discovery_output = Path(g0["output_dir"])
        command = [
            sys.executable,
            str(dispatch.DISCOVERY_RUNNER),
            "--job-manifest", str(manifest_path),
            "--job-id", str(g0["job_id"]),
            "--output-dir", str(discovery_output),
            "--command-only",
        ]
        completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
        if completed.returncode != 0:
            raise AssertionError(completed.stderr or completed.stdout)
        plan_path = discovery_output / "c3_candidate_discovery_plan.json"
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        positive["candidate_discovery_command_only"] = (
            plan.get("command_only") is True
            and plan.get("isaac_started") is False
            and plan.get("gate_status") == "pass_c3_candidate_discovery_command_only"
            and "--public-manifest" in list(plan.get("e8g_command") or [])
            and "--hidden-manifest" in list(plan.get("e8g_command") or [])
        )

        candidate_set = legacy_smoke._candidate_set()
        report = legacy_smoke._report(candidate_set)
        _, selected_set, selected = discovery.select_candidate_decision(
            [report], dict(manifest["candidate_sampling"])
        )
        synthetic_discovery = {
            "schema": discovery.SCHEMA,
            "status": "pass_c3_candidate_discovery",
            "dispatch_manifest": {"path": str(manifest_path), "sha256": _sha(manifest_path)},
            "source_plan": {"path": str(plan_path), "sha256": _sha(plan_path)},
            "source_gate": {"path": str(temp / "synthetic_gate.json"), "sha256": "synthetic"},
            "job_id": g0["job_id"],
            "layout_id": g0["layout_id"],
            "base_seed": g0["base_seed"],
            "scenario_cell_id": g0["scenario_cell_id"],
            "decision": {
                "context": "runtime_retask",
                "update_index": 24,
                "public_state_hash": selected_set.public_state_hash,
                "candidate_set_hash": selected_set.candidate_set_hash,
                "candidate_set": selected_set.to_dict(),
            },
            "selected_actions": selected,
            "hidden_leakage": False,
            "route_lineage_required": True,
            "snapshot_clone": False,
            "replay_mode": "replay_from_episode_start",
            "formal_claim_allowed": False,
        }
        discovery_result = discovery_output / "c3_candidate_discovery_result.json"
        discovery._write(discovery_result, synthetic_discovery)
        discovery.validate_discovery_result(synthetic_discovery)
        forced_output = discovery_output / "forced_returns" / "action_00"
        forced_command = [
            sys.executable,
            str(dispatch.FORCED_RUNNER),
            "--job-manifest", str(manifest_path),
            "--discovery-result", str(discovery_result),
            "--action-index", "0",
            "--output-dir", str(forced_output),
            "--command-only",
        ]
        forced_completed = subprocess.run(forced_command, cwd=ROOT, text=True, capture_output=True)
        if forced_completed.returncode != 0:
            raise AssertionError(forced_completed.stderr or forced_completed.stdout)
        forced_plan = json.loads((forced_output / "c3_forced_return_plan.json").read_text(encoding="utf-8"))
        positive["forced_return_command_only"] = (
            forced_plan.get("command_only") is True
            and forced_plan.get("isaac_started") is False
            and forced_plan.get("gate_status") == "pass_c3_forced_return_command_only"
            and forced_plan.get("action_id") == selected[0]["action"]["action_id"]
            and "--t32-forced-candidate-action-id" in list(forced_plan.get("e8g_command") or [])
        )
        stale_seed = _rehash(manifest)
        stale_seed["jobs"][0]["base_seed"] = 2026079400
        stale_seed = _rehash(stale_seed)
        try:
            dispatch._validate_rivermark_city_recovery(stale_seed)
        except dispatch.ContractError as exc:
            negative["historical_seed_rejected"] = str(exc)
        else:
            raise AssertionError("recovery validator accepted a historical L0 seed")
        expanded = _rehash(manifest)
        expanded["permissions"]["c3_training"] = True
        expanded = _rehash(expanded)
        try:
            dispatch._validate_rivermark_city_recovery(expanded)
        except dispatch.ContractError as exc:
            negative["training_permission_rejected"] = str(exc)
        else:
            raise AssertionError("recovery validator accepted C3 training permission")
    passed = all(positive.values()) and len(negative) == 2
    return {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "authorization": {"path": str(authorization.resolve()), "sha256": _sha(authorization.resolve())},
        "target_audit": {"path": str(target_audit.resolve()), "sha256": _sha(target_audit.resolve())},
        "positive_checks": positive,
        "negative_checks": negative,
        "passed": passed,
        "gate_status": "pass_rivermark_city_recovery_executor_contract_smoke" if passed else "fail_rivermark_city_recovery_executor_contract_smoke",
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": "CPU-only command-plan smoke; no Isaac rollout, C3 label, training, RL, QD, validation, or blind evidence.",
        "source_hashes": {
            "dispatch_builder": _sha(Path(dispatch.__file__).resolve()),
            "candidate_discovery_runner": _sha(Path(discovery.__file__).resolve()),
            "forced_return_runner": _sha(Path(forced.__file__).resolve()),
            "city_target_adapter_builder": _sha(ROOT / "scripts" / "build_t32_rivermark_city_e8g_target_adapter.py"),
            "recovery_target_auditor": _sha(ROOT / "scripts" / "audit_t32_rivermark_city_recovery_targets.py"),
            "smoke_script": _sha(Path(__file__).resolve()),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorization", type=Path, default=DEFAULT_AUTHORIZATION)
    parser.add_argument("--target-audit", type=Path, default=DEFAULT_TARGET_AUDIT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    payload = run(args.output.resolve(), authorization=args.authorization, target_audit=args.target_audit)
    _write_new(args.output.resolve(), payload)
    print(json.dumps({"output": str(args.output.resolve()), "gate_status": payload["gate_status"]}, indent=2))
    return 0 if payload["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
