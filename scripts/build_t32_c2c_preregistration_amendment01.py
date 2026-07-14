"""Freeze the non-outcome-changing C2c long-horizon subset clarification."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
PARENT = PLAN / "T32_C2C_VALUE_STUDY_PREREGISTRATION_2026-07-11.json"
U220 = ROOT / "paper_notes" / "t32_c2c_development_race_u220_9264_9265_20260711" / "runs" / "c2c_value_race_parallel_summary.json"
OUTPUT = PLAN / "T32_C2C_VALUE_STUDY_PREREGISTRATION_AMENDMENT01_2026-07-11.json"
SCHEMA = "md_qd_swarm_t32_c2c_value_study_preregistration_amendment_v1"


def sha(path: Path) -> str: return hashlib.sha256(path.read_bytes()).hexdigest()
def canonical(value: Any) -> str: return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


def build() -> dict[str, Any]:
    parent = json.loads(PARENT.read_text(encoding="utf-8-sig")); u220 = json.loads(U220.read_text(encoding="utf-8-sig"))
    if parent.get("schema") != "md_qd_swarm_t32_c2c_value_study_preregistration_v1": raise ValueError("wrong parent preregistration")
    if u220.get("gate_status") != "pass_c2c_development_u220_execution" or int(u220.get("completed_execution_ok_rows", 0)) != 14: raise ValueError("U220 execution is not complete")
    payload: dict[str, Any] = {
        "schema": SCHEMA, "created_utc": datetime.now(timezone.utc).isoformat(), "amendment_id": "c2c_prereg_amendment01_long_horizon_subset_cardinality",
        "parent_preregistration": {"path": str(PARENT.relative_to(ROOT)).replace("\\", "/"), "sha256": sha(PARENT), "payload_sha256": parent["payload_sha256"]},
        "trigger": {
            "type": "internal_contract_ambiguity_detected_before_any_c2c_u440_execution",
            "conflicting_parent_fields": {"long_horizon_subset_per_seed": 3, "explicit_composition_count": 4, "development_long_horizon_row_cap": 8},
            "outcome_thresholds_changed": False, "seed_blocks_changed": False, "candidate_sources_changed": False, "confirmation_gate_changed": False,
        },
        "clarified_development_u440_subset": {
            "rows_per_seed": 4,
            "composition": ["same_state_default", "exploit_1", "exploit_2", "source_feature_uncertainty_probe"],
            "exploit_order": ["delta_confirmed_u220_desc", "delta_confirmed_u120_desc", "action_id_asc"],
            "exploit_rule": "take up to two positive delta-U220 candidates; if fewer than two, fill only with highest nonnegative delta-U220 candidates",
            "insufficient_nonnegative_policy": "fail_closed_stop_before_u440_for_that_seed",
            "uncertainty_probe_rule": "among remaining candidates, maximize new source count then minimum 106D public-feature distance to default/exploit actions, then action_id ascending; do not use candidate_rank or F9 role",
            "total_development_u440_row_cap": 8,
        },
        "bindings": {"completed_u220_execution": {"path": str(U220.relative_to(ROOT)).replace("\\", "/"), "sha256": sha(U220)}},
        "permissions": {"development_u440_manifest_construction": True, "development_u440_execution": False, "confirmation_live": False, "training": False},
        "claim_boundary": "This amendment resolves a 3-versus-4 row cardinality contradiction before C2c U440. It does not inspect or change any U440 outcome or scientific gate.",
    }
    payload["payload_sha256"] = canonical(payload); return payload


def validate(path: Path) -> list[str]:
    errors=[]
    try: payload=json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc: return [str(exc)]
    if payload.get("schema") != SCHEMA: errors.append("wrong schema")
    copy=dict(payload); stored=str(copy.pop("payload_sha256", ""))
    if stored != canonical(copy): errors.append("payload sha mismatch")
    for key, expected in (("parent_preregistration", PARENT),):
        item=dict(payload.get(key) or {});
        if not expected.is_file() or item.get("sha256") != sha(expected): errors.append(f"stale {key}")
    binding=dict(dict(payload.get("bindings") or {}).get("completed_u220_execution") or {})
    if not U220.is_file() or binding.get("sha256") != sha(U220): errors.append("stale U220 binding")
    clarified=dict(payload.get("clarified_development_u440_subset") or {})
    if clarified.get("rows_per_seed") != 4 or clarified.get("total_development_u440_row_cap") != 8: errors.append("clarified row cap mismatch")
    if dict(payload.get("permissions") or {}).get("development_u440_execution") is not False: errors.append("amendment may not directly unlock execution")
    return errors


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__); sub=parser.add_subparsers(dest="command",required=True); b=sub.add_parser("build"); b.add_argument("--output",default=str(OUTPUT)); v=sub.add_parser("validate"); v.add_argument("--amendment",default=str(OUTPUT)); args=parser.parse_args()
    if args.command=="build":
        output=Path(args.output).resolve()
        if output.exists(): raise SystemExit("refusing to overwrite amendment")
        payload=build(); output.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n",encoding="utf-8"); print(json.dumps({"status":"pass_c2c_preregistration_amendment01","path":str(output),"payload_sha256":payload["payload_sha256"]},sort_keys=True)); return 0
    errors=validate(Path(args.amendment).resolve()); print(json.dumps({"status":"pass" if not errors else "fail","errors":errors},sort_keys=True)); return 0 if not errors else 1


if __name__=="__main__": raise SystemExit(main())
