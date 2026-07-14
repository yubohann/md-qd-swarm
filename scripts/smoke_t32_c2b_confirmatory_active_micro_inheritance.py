"""Regression smoke for frozen-v3 to timeout-only-v4 micro authority inheritance."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import tempfile

from audit_t32_c2b_confirmatory_preregistration import (
    AuditError,
    read,
    resolve,
    validate_active_micro_authority,
)


ROOT = Path(__file__).resolve().parents[1]
PREREGISTRATION = ROOT / "T32_SPLIT_PLANS_2026-07-07" / "T32_C2B_CONFIRMATORY_PREREGISTRATION_V2_2026-07-11.json"
ACTIVE_V4 = ROOT / "paper_notes" / "t32_c2bv4_slate_oracle_micro_timeout7200_20260711_r4" / "c2b_v4_timeout_slate_job_manifest.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    preregistration = read(PREREGISTRATION)
    frozen_binding = dict(dict(preregistration.get("frozen_against") or {}).get("active_micro_job_manifest") or {})
    frozen_path = resolve(str(frozen_binding.get("path", "")))

    direct, direct_mode = validate_active_micro_authority(frozen_path, frozen_path, frozen_binding)
    inherited, inherited_mode = validate_active_micro_authority(ACTIVE_V4.resolve(), frozen_path, frozen_binding)
    if direct_mode != "direct_frozen_micro" or inherited_mode != "validated_v4_timeout_descendant":
        raise SystemExit("valid micro authority modes were not classified correctly")
    if sorted({int(job["seed"]) for job in direct["jobs"]}) != sorted({int(job["seed"]) for job in inherited["jobs"]}):
        raise SystemExit("v4 timeout descendant changed the micro seed block")

    tamper_rejected = False
    with tempfile.TemporaryDirectory(prefix="t32_c2b_v4_authority_") as temporary:
        tampered_path = Path(temporary) / "tampered_v4.json"
        tampered = copy.deepcopy(inherited)
        tampered["timeout_execution_amendment"]["scientific_parameters_changed"] = True
        tampered_path.write_text(json.dumps(tampered, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        try:
            validate_active_micro_authority(tampered_path, frozen_path, frozen_binding)
        except AuditError:
            tamper_rejected = True
    if not tamper_rejected:
        raise SystemExit("scientifically changed v4 descendant was accepted")

    report = {
        "schema": "md_qd_swarm_t32_c2b_confirmatory_active_micro_inheritance_smoke_v1",
        "checks": {
            "direct_frozen_micro_accepted": True,
            "validated_timeout_only_v4_descendant_accepted": True,
            "micro_seed_block_unchanged": True,
            "scientific_drift_rejected": True,
        },
        "gate_status": "pass_c2b_confirmatory_active_micro_inheritance_smoke",
        "claim_boundary": "Authority-chain regression smoke only; no C2b outcome or execution permission is evaluated.",
    }
    if args.output:
        output = args.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
