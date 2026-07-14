"""Prepare one source-bound City recovery bundle through every prelaunch gate."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import t32_rivermark_city_recovery_bundle as bundle_contract


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
AUTHORIZATION = PLAN / "T32_RIVERMARK_CITY_RECOVERY_AUTHORIZATION_V4_2026-07-13.json"
CANDIDATE_RUNNER = SCRIPTS / "run_t32_c3_candidate_discovery.py"


class PreparationError(RuntimeError):
    pass


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise PreparationError(f"expected JSON object: {path}")
    return payload


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _run(
    ledger: list[dict[str, Any]],
    logs: Path,
    name: str,
    args: list[str],
) -> None:
    index = len(ledger) + 1
    command = [sys.executable, *args]
    completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    stdout_path = logs / f"{index:02d}_{name}.stdout.log"
    stderr_path = logs / f"{index:02d}_{name}.stderr.log"
    stdout_path.write_text(completed.stdout, encoding="utf-8")
    stderr_path.write_text(completed.stderr, encoding="utf-8")
    row = {
        "index": index,
        "name": name,
        "command": command,
        "returncode": completed.returncode,
        "stdout": _binding(stdout_path),
        "stderr": _binding(stderr_path),
        "passed": completed.returncode == 0,
    }
    ledger.append(row)
    if completed.returncode != 0:
        raise PreparationError(
            f"step {index} {name} failed with {completed.returncode}: "
            f"{(completed.stderr or completed.stdout)[-2000:]}"
        )


def prepare(
    bundle: bundle_contract.RecoveryBundle,
    *,
    target_audit: Path,
    live_stage_smoke: Path,
    asset_root: Path,
    estimated_minutes: int,
) -> dict[str, Any]:
    if bundle.root.exists() and any(bundle.root.iterdir()):
        raise PreparationError(f"recovery root must be new and empty: {bundle.root}")
    if _read(target_audit).get("gate_status") != "pass_rivermark_city_recovery_target_pair_static_support":
        raise PreparationError("target audit gate did not pass")
    live = _read(live_stage_smoke)
    if live.get("gate_status") != "pass_e8g_layout_aggregate_live_smoke" or live.get("rollout_started") is not False:
        raise PreparationError("live-stage smoke is missing, failed, or crossed into rollout")
    bundle.root.mkdir(parents=True, exist_ok=False)
    logs = bundle.root / "preparation_logs"
    logs.mkdir()
    ledger: list[dict[str, Any]] = []
    try:
        _run(ledger, logs, "reconcile_active_plan_authority", [str(SCRIPTS / "reconcile_t32_active_document_authority.py")])
        _run(ledger, logs, "audit_active_plan_set", [str(SCRIPTS / "audit_t32_active_plan_set.py")])
        _run(ledger, logs, "runtime_binding", [
            str(SCRIPTS / "audit_t32_rivermark_city_recovery_runtime_binding.py"),
            "--asset-root", str(asset_root.resolve()), "--output", str(bundle.runtime_binding),
        ])
        _run(ledger, logs, "registry_reconciliation", [
            str(SCRIPTS / "reconcile_t32_rivermark_city_recovery_authority.py"),
            "--phase", "registry", "--recovery-root", str(bundle.root),
            "--target-audit", str(target_audit),
        ])
        _run(ledger, logs, "build_dispatch", [
            str(SCRIPTS / "build_t32_c3_collection_dispatch_manifest.py"),
            "build-rivermark-city-recovery", "--output", str(bundle.dispatch),
            "--authorization", str(AUTHORIZATION), "--target-audit", str(target_audit),
            "--run-root", str(bundle.root / "runs"),
        ])
        _run(ledger, logs, "validate_dispatch", [
            str(SCRIPTS / "build_t32_c3_collection_dispatch_manifest.py"),
            "validate", "--job-manifest", str(bundle.dispatch),
        ])
        _run(ledger, logs, "executor_cpu_smoke", [
            str(SCRIPTS / "smoke_t32_rivermark_city_recovery_executor.py"),
            "--authorization", str(AUTHORIZATION), "--target-audit", str(target_audit),
            "--output", str(bundle.executor_smoke),
        ])
        _run(ledger, logs, "source_binding_before_review", [
            str(SCRIPTS / "audit_t32_rivermark_city_recovery_source_binding.py"),
            "--recovery-root", str(bundle.root), "--target-audit", str(target_audit),
        ])
        _run(ledger, logs, "candidate_command_only", [
            str(CANDIDATE_RUNNER), "--job-manifest", str(bundle.dispatch),
            "--job-id", bundle_contract.JOB_ID, "--output-dir", str(bundle.g0_output),
            "--command-only",
        ])
        _run(ledger, logs, "smoke_field_audit", [
            str(SCRIPTS / "audit_t32_long_budget_smoke_fields.py"),
            "--job-manifest", str(bundle.dispatch), "--entrypoint", str(CANDIDATE_RUNNER),
            "--smoke-artifact", str(bundle.command_plan), "--output", str(bundle.smoke_field_audit),
        ])
        _run(ledger, logs, "attach_prelaunch_review", [
            str(SCRIPTS / "build_t32_c3_collection_dispatch_manifest.py"),
            "attach-prelaunch-review", "--job-manifest", str(bundle.dispatch),
            "--smoke-field-audit", str(bundle.smoke_field_audit),
            "--live-stage-smoke", str(live_stage_smoke),
            "--estimated-wall-clock-minutes", str(estimated_minutes),
            "--estimate-basis", "single-lane U120x80 original Rivermark City recovery",
        ])
        _run(ledger, logs, "source_binding_after_review", [
            str(SCRIPTS / "audit_t32_rivermark_city_recovery_source_binding.py"),
            "--recovery-root", str(bundle.root), "--target-audit", str(target_audit),
        ])
        _run(ledger, logs, "long_budget_preflight", [
            str(SCRIPTS / "run_t32_rivermark_city_recovery_discovery.py"),
            "preflight", "--recovery-root", str(bundle.root),
            "--source-binding", str(bundle.source_binding),
            "--runtime-binding", str(bundle.runtime_binding),
        ])
        _run(ledger, logs, "status_reconciliation", [
            str(SCRIPTS / "reconcile_t32_rivermark_city_recovery_authority.py"),
            "--phase", "status", "--recovery-root", str(bundle.root),
            "--target-audit", str(target_audit),
            "--recovery-source-binding", str(bundle.source_binding),
        ])
        _run(ledger, logs, "active_authority_audit", [str(SCRIPTS / "audit_t32_active_authority_consistency.py")])
        _run(ledger, logs, "active_plan_contract_audit", [str(SCRIPTS / "audit_t32_active_plan_contract.py")])
        reviewed = bundle_contract.validate_reviewed_bundle(bundle, entrypoint=CANDIDATE_RUNNER)
        preflight = _read(bundle.preflight)
        if preflight.get("gate_status") != "pass_rivermark_city_recovery_g0t1_long_budget_preflight":
            raise PreparationError("final preflight gate is not a pass")
        passed = True
        error = None
    except Exception as exc:
        reviewed = {}
        passed = False
        error = repr(exc)
    report = {
        "schema": "md_qd_swarm_t32_rivermark_city_recovery_bundle_preparation_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "passed": passed,
        "gate_status": "pass_rivermark_city_recovery_bundle_prepared" if passed else "fail_rivermark_city_recovery_bundle_preparation",
        "error": error,
        "steps": ledger,
        "bundle_root": str(bundle.root),
        "target_audit": _binding(target_audit),
        "live_stage_smoke": _binding(live_stage_smoke),
        "reviewed_bundle": reviewed,
        "isaac_started": False,
        "long_rollout_started": False,
        "launch_started": False,
        "claim_boundary": "Preparation only. No discovery, forced return, training, RL, QD, validation, or blind result.",
    }
    output = bundle.root / "recovery_bundle_preparation_audit.json"
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if not passed:
        raise PreparationError(f"bundle preparation failed; see {output}: {error}")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recovery-root", type=Path, required=True)
    parser.add_argument("--target-audit", type=Path, required=True)
    parser.add_argument("--live-stage-smoke", type=Path, required=True)
    parser.add_argument("--asset-root", type=Path, default=Path(r"E:\md_qd_swarm_assets\official_isaacsim_assets_5_1"))
    parser.add_argument("--estimated-wall-clock-minutes", type=int, default=60)
    args = parser.parse_args()
    bundle = bundle_contract.RecoveryBundle.create(args.recovery_root, args.target_audit)
    report = prepare(
        bundle,
        target_audit=args.target_audit.resolve(),
        live_stage_smoke=args.live_stage_smoke.resolve(),
        asset_root=args.asset_root.resolve(),
        estimated_minutes=args.estimated_wall_clock_minutes,
    )
    print(json.dumps({"gate_status": report["gate_status"], "bundle_root": report["bundle_root"], "step_count": len(report["steps"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
