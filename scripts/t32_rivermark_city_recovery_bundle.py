"""Shared paths and fail-closed state checks for a versioned City recovery bundle."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN_ROOT = ROOT / "T32_SPLIT_PLANS_2026-07-07"
JOB_ID = "rivermark_city_recovery_seed2026079601_g0t1"
PLAN_NAME = "c3_candidate_discovery_plan.json"


class BundleError(ValueError):
    """Raised when a recovery bundle crosses an execution boundary."""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise BundleError(f"expected JSON object: {path}")
    return payload


@dataclass(frozen=True)
class RecoveryBundle:
    """All mutable execution paths for one immutable recovery version."""

    root: Path
    target_audit_override: Path | None = None

    @classmethod
    def create(cls, root: Path, target_audit: Path | None = None) -> "RecoveryBundle":
        resolved = root.resolve()
        if resolved.drive.lower() == "f:":
            raise BundleError("F drive is a read-only backup and cannot own a recovery bundle")
        if not resolved.is_relative_to(ROOT.resolve()):
            raise BundleError("recovery bundle must remain under the project root")
        return cls(resolved, target_audit.resolve() if target_audit else None)

    @property
    def dispatch(self) -> Path:
        return self.root / "c3_rivermark_city_recovery_dispatch_manifest.json"

    @property
    def executor_smoke(self) -> Path:
        return self.root / "c3_rivermark_city_recovery_executor_contract_smoke.json"

    @property
    def runtime_binding(self) -> Path:
        return self.root / "isaac_runtime_binding_preflight.json"

    @property
    def target_audit(self) -> Path:
        return self.target_audit_override or self.root / "rivermark_city_recovery_target_pair_static_audit.json"

    @property
    def source_binding(self) -> Path:
        return self.root / "rivermark_city_recovery_source_binding_reconciliation_audit.json"

    @property
    def smoke_field_audit(self) -> Path:
        return self.root / "g0t1_discovery_smoke_field_audit.json"

    @property
    def live_stage_smoke(self) -> Path:
        return self.root / "e8g_g0_live_stage_aggregate_smoke.json"

    @property
    def preflight(self) -> Path:
        return self.root / "g0t1_discovery_long_budget_preflight.json"

    @property
    def launch_record(self) -> Path:
        return self.root / "g0t1_discovery_launch_record.json"

    @property
    def g0_output(self) -> Path:
        return self.root / "runs" / "g0t1"

    @property
    def command_plan(self) -> Path:
        return self.g0_output / PLAN_NAME


def validate_command_plan(
    plan_path: Path,
    *,
    manifest: dict[str, Any],
    entrypoint: Path,
    job_id: str = JOB_ID,
) -> dict[str, Any]:
    """Validate the immutable plan against payload semantics, not review-only raw bytes."""

    plan = read_json(plan_path)
    expected_payload = str(manifest.get("payload_sha256") or "")
    checks = {
        "schema": plan.get("schema") == "md_qd_swarm_t32_c3_candidate_discovery_plan_v1",
        "command_only": plan.get("command_only") is True,
        "gate": plan.get("gate_status") == "pass_c3_candidate_discovery_command_only",
        "payload": bool(expected_payload)
        and str(plan.get("job_manifest_payload_sha256") or "") == expected_payload
        and str(dict(plan.get("dispatch_manifest") or {}).get("payload_sha256") or "") == expected_payload,
        "job": str(plan.get("job_id") or "") == job_id,
        "entrypoint": str(dict(plan.get("entrypoint") or {}).get("sha256") or "") == sha256(entrypoint.resolve()),
        "e8g_command": bool(list(plan.get("e8g_command") or [])),
        "no_isaac": plan.get("isaac_started") is False,
    }
    failed = sorted(name for name, passed in checks.items() if passed is not True)
    if failed:
        raise BundleError(f"immutable command-only plan is stale: {failed}")
    return {"checks": checks, "plan_sha256": sha256(plan_path), "payload_sha256": expected_payload}


def validate_launch_directory(bundle: RecoveryBundle) -> None:
    names = sorted(path.name for path in bundle.g0_output.iterdir()) if bundle.g0_output.exists() else []
    if names != [PLAN_NAME]:
        raise BundleError(f"launch directory must contain only {PLAN_NAME}; observed {names}")


def validate_reviewed_bundle(bundle: RecoveryBundle, *, entrypoint: Path) -> dict[str, Any]:
    manifest = read_json(bundle.dispatch)
    review = dict(manifest.get("prelaunch_review") or {})
    if review.get("completed") is not True:
        raise BundleError("dispatch prelaunch review is not complete")
    validate_launch_directory(bundle)
    plan = validate_command_plan(bundle.command_plan, manifest=manifest, entrypoint=entrypoint)
    return {
        "dispatch_sha256": sha256(bundle.dispatch),
        "payload_sha256": str(manifest.get("payload_sha256") or ""),
        "plan": plan,
    }
