"""CPU-only discovery/forced command bridge smoke for the City G0T1 pilot."""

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

import run_t32_c3_candidate_discovery as discovery
import run_t32_c3_forced_return_label as forced
import smoke_t32_c3_collection_executor as legacy_smoke
import t32_city_only_c3_single_lane_contract as contract


SCHEMA = "md_qd_swarm_t32_city_only_c3_g0t1_clean_episode_smoke_v1"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise ValueError(f"refusing to overwrite immutable smoke: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _rehash(payload: dict[str, Any]) -> dict[str, Any]:
    clone = copy.deepcopy(payload)
    clone["payload_sha256"] = contract._payload_sha(clone)
    return clone


def run(*, target_admission: Path) -> dict[str, Any]:
    positive: dict[str, bool] = {}
    negative: dict[str, str] = {}
    # The dispatch contract deliberately rejects external (including system-temp)
    # output roots. Keep this ephemeral command-only fixture inside the repository.
    temporary_root = ROOT / "debug"
    temporary_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="t32_city_g0t1_clean_episode_smoke_", dir=temporary_root
    ) as temporary:
        temp = Path(temporary)
        dispatch_path = temp / "pilot" / "dispatch.json"
        manifest = contract.build(target_audit_path=target_admission.resolve(), output=dispatch_path)
        contract.validate(dispatch_path)
        positive["dispatch_valid"] = True
        positive["city_only_fresh_seed"] = (
            manifest["jobs"][0]["layout_id"] == "RIVERMARK_CITY"
            and int(manifest["jobs"][0]["base_seed"]) == 2026079700
            and manifest["jobs"][0]["map_disjoint"] is False
        )
        positive["blocked_stages_off"] = all(
            manifest["permissions"][name] is False
            for name in ("full_c3_collection", "c3_training", "c4", "c5", "validation64", "blind128")
        )
        output = Path(str(manifest["jobs"][0]["output_dir"])).resolve()
        discovery_command = [
            sys.executable, str(ROOT / "scripts" / "run_t32_c3_candidate_discovery.py"),
            "--job-manifest", str(dispatch_path), "--job-id", contract.JOB_ID,
            "--output-dir", str(output), "--command-only",
        ]
        completed = subprocess.run(discovery_command, cwd=ROOT, capture_output=True, text=True)
        if completed.returncode != 0:
            raise AssertionError(completed.stderr or completed.stdout)
        plan_path = output / "c3_candidate_discovery_plan.json"
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        positive["discovery_command_only"] = (
            plan.get("gate_status") == "pass_c3_candidate_discovery_command_only"
            and plan.get("isaac_started") is False
            and "--policy-updates" in list(plan.get("e8g_command") or [])
            and "2026079700" in list(plan.get("e8g_command") or [])
        )
        candidate_set = legacy_smoke._candidate_set()
        report = legacy_smoke._report(candidate_set)
        _, selected_set, selected = discovery.select_candidate_decision([report], dict(manifest["candidate_sampling"]))
        synthetic = {
            "schema": discovery.SCHEMA,
            "status": "pass_c3_candidate_discovery",
            "dispatch_manifest": {"path": str(dispatch_path), "sha256": _sha(dispatch_path)},
            "source_plan": {"path": str(plan_path), "sha256": _sha(plan_path)},
            "source_gate": {"path": str(temp / "synthetic_gate.json"), "sha256": "synthetic"},
            "job_id": contract.JOB_ID,
            "layout_id": "RIVERMARK_CITY",
            "base_seed": 2026079700,
            "scenario_cell_id": "G0T1",
            "decision": {
                "context": "runtime_retask", "update_index": 24,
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
        synthetic_path = output / "c3_candidate_discovery_result.json"
        discovery._write(synthetic_path, synthetic)
        discovery.validate_discovery_result(synthetic)
        forced_output = output / "forced_returns" / "action_00"
        forced_command = [
            sys.executable, str(ROOT / "scripts" / "run_t32_c3_forced_return_label.py"),
            "--job-manifest", str(dispatch_path), "--discovery-result", str(synthetic_path),
            "--action-index", "0", "--output-dir", str(forced_output), "--command-only",
        ]
        forced_completed = subprocess.run(forced_command, cwd=ROOT, capture_output=True, text=True)
        if forced_completed.returncode != 0:
            raise AssertionError(forced_completed.stderr or forced_completed.stdout)
        forced_plan = json.loads((forced_output / "c3_forced_return_plan.json").read_text(encoding="utf-8"))
        positive["forced_command_only"] = (
            forced_plan.get("gate_status") == "pass_c3_forced_return_command_only"
            and forced_plan.get("isaac_started") is False
            and forced_plan.get("candidate_set_hash") == selected_set.candidate_set_hash
            and "--t32-forced-candidate-action-id" in list(forced_plan.get("e8g_command") or [])
        )
        altered = _rehash(manifest)
        altered["permissions"]["c3_training"] = True
        altered = _rehash(altered)
        altered_path = temp / "training_enabled.json"
        altered_path.write_text(json.dumps(altered), encoding="utf-8")
        try:
            contract.validate(altered_path)
        except contract.CityPilotContractError as exc:
            negative["training_permission_rejected"] = str(exc)
        else:
            raise AssertionError("City pilot validator accepted C3 training")
        stale = _rehash(manifest)
        stale["jobs"][0]["base_seed"] = 2026079601
        stale = _rehash(stale)
        stale_path = temp / "v10_seed_reuse.json"
        stale_path.write_text(json.dumps(stale), encoding="utf-8")
        try:
            contract.validate(stale_path)
        except contract.CityPilotContractError as exc:
            negative["v10_seed_rejected"] = str(exc)
        else:
            raise AssertionError("City pilot validator accepted V10 seed reuse")
    passed = all(positive.values()) and len(negative) == 2
    return {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "target_admission": {"path": str(target_admission.resolve()), "sha256": _sha(target_admission.resolve())},
        "positive_checks": positive,
        "negative_checks": negative,
        "passed": passed,
        "gate_status": "pass_city_only_c3_g0t1_clean_episode_executor_smoke" if passed else "fail_city_only_c3_g0t1_clean_episode_executor_smoke",
        "isaac_started": False,
        "long_rollout_started": False,
        "claim_boundary": "CPU-only discovery/forced command bridge. Synthetic CandidateSet checks no executor interface only and is not a realized return label or C3 result.",
        "source_hashes": {
            "contract": _sha(Path(contract.__file__).resolve()),
            "loader": _sha(ROOT / "scripts" / "t32_c3_dispatch_loader.py"),
            "discovery": _sha(Path(discovery.__file__).resolve()),
            "forced": _sha(Path(forced.__file__).resolve()),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-admission", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = run(target_admission=args.target_admission)
    _write(args.output.resolve(), payload)
    print(json.dumps({"output": str(args.output.resolve()), "gate_status": payload["gate_status"]}, indent=2))
    return 0 if payload["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
