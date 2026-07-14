"""CPU-only positive and fail-closed smoke for the recovery bundle state machine."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile

import t32_rivermark_city_recovery_bundle as bundle_contract


ROOT = Path(__file__).resolve().parents[1]
ENTRYPOINT = ROOT / "scripts" / "run_t32_c3_candidate_discovery.py"


def _write(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _plan(payload_sha256: str) -> dict[str, object]:
    return {
        "schema": "md_qd_swarm_t32_c3_candidate_discovery_plan_v1",
        "command_only": True,
        "gate_status": "pass_c3_candidate_discovery_command_only",
        "job_manifest_payload_sha256": payload_sha256,
        "dispatch_manifest": {"sha256": "pre_review_raw_hash", "payload_sha256": payload_sha256},
        "entrypoint": {"sha256": bundle_contract.sha256(ENTRYPOINT)},
        "job_id": bundle_contract.JOB_ID,
        "e8g_command": ["python", "e8g.py"],
        "isaac_started": False,
    }


def main() -> int:
    positive: dict[str, bool] = {}
    negative: dict[str, bool] = {}
    with tempfile.TemporaryDirectory(prefix="t32_recovery_bundle_smoke_", dir=ROOT / "debug") as temporary:
        bundle = bundle_contract.RecoveryBundle.create(Path(temporary))
        manifest = {"payload_sha256": "payload_a", "prelaunch_review": {"completed": True}}
        _write(bundle.dispatch, manifest)
        _write(bundle.command_plan, _plan("payload_a"))
        result = bundle_contract.validate_reviewed_bundle(bundle, entrypoint=ENTRYPOINT)
        positive["review_raw_hash_may_change_payload_stays_bound"] = result["payload_sha256"] == "payload_a"

        drift = _plan("payload_b")
        _write(bundle.command_plan, drift)
        try:
            bundle_contract.validate_reviewed_bundle(bundle, entrypoint=ENTRYPOINT)
        except bundle_contract.BundleError:
            negative["payload_drift_rejected"] = True

        stale_entrypoint = _plan("payload_a")
        stale_entrypoint["entrypoint"] = {"sha256": "0" * 64}
        _write(bundle.command_plan, stale_entrypoint)
        try:
            bundle_contract.validate_reviewed_bundle(bundle, entrypoint=ENTRYPOINT)
        except bundle_contract.BundleError:
            negative["entrypoint_drift_rejected"] = True

        _write(bundle.command_plan, _plan("payload_a"))
        _write(bundle.g0_output / "unexpected.json", {})
        try:
            bundle_contract.validate_reviewed_bundle(bundle, entrypoint=ENTRYPOINT)
        except bundle_contract.BundleError:
            negative["output_pollution_rejected"] = True

        try:
            bundle_contract.RecoveryBundle.create(Path("F:/forbidden"))
        except bundle_contract.BundleError:
            negative["f_drive_rejected"] = True

    passed = all(positive.values()) and len(negative) == 4 and all(negative.values())
    print(json.dumps({"passed": passed, "positive": positive, "fail_closed": negative}, indent=2, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
