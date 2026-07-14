"""Build/validate the fresh four-seed C2d U220 racing manifest."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import build_t32_c2c_development_race_manifest as selection


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
PREREG = PLAN / "T32_C2D_RACING_ORACLE_PREREGISTRATION_V2_2026-07-11.json"
OVERLAY_VALIDATOR = ROOT / "scripts/build_t32_c2b_v2_actoroff_job_manifest.py"
ROW_RUNNER = ROOT / "scripts/run_t32_c2d_race_live.py"
PARALLEL_RUNNER = ROOT / "scripts/run_t32_c2d_race_parallel.py"
ACTOROFF_ROOT = ROOT / "paper_notes/t32_c2d_v2_actoroff_g0t1_9241_9247_20260711"
OVERLAY = ACTOROFF_ROOT / "c2d_visual_safe_actoroff_job_manifest.json"
REPAIR_OVERLAY = ACTOROFF_ROOT / "c2d_visual_guard_repair_actoroff_job_manifest_v2.json"
REPAIR_ROW_ROOT = ACTOROFF_ROOT / "repair_rows_v2"
REPAIR_SEED = 2026079241
OUTPUT_DIR = ROOT / "paper_notes/t32_c2d_v2_race_u220_9241_9247_20260711"
OUTPUT = OUTPUT_DIR / "c2d_race_manifest.json"
SCHEMA = "md_qd_swarm_t32_c2d_race_manifest_v1"


class ContractError(ValueError): pass
def read(path: Path) -> dict[str, Any]: return json.loads(path.read_text(encoding="utf-8-sig"))
def sha(path: Path) -> str: return hashlib.sha256(path.read_bytes()).hexdigest()
def canonical(value: Any) -> str: return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


def validate_overlay(path: Path) -> dict[str, Any]:
    result = subprocess.run([sys.executable, str(OVERLAY_VALIDATOR), "validate", "--job-manifest", str(path)], cwd=ROOT, text=True, capture_output=True, timeout=180)
    if result.returncode: raise ContractError("visual-safe actoroff overlay validation failed: " + result.stderr + result.stdout)
    return read(path)


def build(
    overlay_path: Path,
    actoroff_root: Path,
    repair_overlay_path: Path,
    repair_row_root: Path,
    repair_seed: int,
) -> dict[str, Any]:
    prereg = read(PREREG); overlay = validate_overlay(overlay_path)
    repair_overlay = validate_overlay(repair_overlay_path)
    seeds = [int(value) for value in prereg["seed_allocation"]["fresh_c2d_confirmation"]]
    base_path = Path(overlay["base_actoroff_job_manifest"]["path"]).resolve(); base = read(base_path)
    if [int(value) for value in base["train_side"]["seeds"]] != seeds: raise ContractError("actoroff seed block mismatch")
    repair_base_path = Path(repair_overlay["base_actoroff_job_manifest"]["path"]).resolve()
    repair_base = read(repair_base_path)
    if repair_base_path != base_path or repair_base.get("payload_sha256") != base.get("payload_sha256"):
        raise ContractError("primary and repair overlays do not bind the same scientific base manifest")
    if int(repair_seed) not in seeds: raise ContractError("repair seed is outside the preregistered C2d seed block")
    count = int(prereg["u220_screen"]["actions_per_seed"]) - 1
    jobs = []
    for seed in seeds:
        repaired = int(seed) == int(repair_seed)
        row_dir = (repair_row_root / f"seed_{seed}") if repaired else (actoroff_root / "rows" / f"seed_{seed}")
        expected_overlay_path = repair_overlay_path if repaired else overlay_path
        expected_overlay = repair_overlay if repaired else overlay
        result_path = row_dir / "c2b_v2_actoroff_row_result.json"; gate_path = row_dir / "gate_decision.json"; plan_path = row_dir / "c2b_v2_actoroff_row_plan.json"
        for path in (result_path, gate_path, plan_path):
            if not path.is_file(): raise ContractError(f"missing actoroff artifact: {path}")
        result = read(result_path)
        if result.get("execution_ok") is not True or result.get("video_export_allowed") is not True or result.get("external_contact_gate_pass") is not True:
            raise ContractError(f"seed {seed}: actoroff gate failed")
        if Path(str(result.get("job_manifest") or "missing")).resolve() != expected_overlay_path.resolve():
            raise ContractError(f"seed {seed}: actoroff result overlay path mismatch")
        if str(result.get("job_manifest_sha256")) != sha(expected_overlay_path):
            raise ContractError(f"seed {seed}: actoroff result overlay hash mismatch")
        report = selection._report(read(gate_path)); default, selected, trace = selection._select(report, count)
        actions = []
        for role, candidate in [("default_anchor", default), *[(f"race_{index:02d}", value) for index, value in enumerate(selected, 1)]]:
            actions.append({
                "role": role, "action_id": str(candidate["action_id"]), "action_type": str(candidate.get("action_type") or ""),
                "candidate_sources": list(selection._sources(candidate)), "public_candidate_features": selection._features(candidate),
                "candidate_rank_ignored": dict(candidate.get("metadata") or {}).get("candidate_rank", candidate.get("candidate_rank")),
                "f9_proxy_role_ignored": dict(candidate.get("metadata") or {}).get("f9_ambiguity_pair_role"),
            })
        plan = read(plan_path)
        if Path(str(plan.get("job_manifest") or "missing")).resolve() != expected_overlay_path.resolve():
            raise ContractError(f"seed {seed}: actoroff plan overlay path mismatch")
        if str(plan.get("job_manifest_payload_sha256")) != str(expected_overlay.get("payload_sha256")):
            raise ContractError(f"seed {seed}: actoroff plan overlay payload mismatch")
        jobs.append({
            "job_id": f"c2d_g0t1_seed_{seed}", "seed": seed, "scenario_cell_id": "G0T1", "decision_context": "runtime_retask", "decision_update_index": 24,
            "episode_input": {"command": list(plan["command"]), "public_manifest": plan["public_manifest"], "hidden_manifest": plan["hidden_manifest_evaluator_only"], "source_plan": str(plan_path), "source_plan_sha256": sha(plan_path)},
            "replay_binding": {"candidate_set_hash": str(report["candidate_set_hash"]), "public_state_hash": str(report["public_state_hash"]), "decision_time_s": float(report.get("t32_candidate_action_decision_time_s", 9.6))},
            "actions": actions, "selection_trace_without_rank_or_f9": trace,
            "actoroff_execution_shell": "visual_guard_repair_v3" if repaired else "visual_safe_v1",
            "evaluation": {"policy_updates": 220, "primary_outcome": "confirmed_by_budget.U220", "early_stop_disabled": True, "row_timeout_sec": int(prereg["u220_screen"]["row_timeout_sec"])},
        })
    payload = {
        "schema": SCHEMA, "created_utc": datetime.now(timezone.utc).isoformat(), "study_id": prereg["study_id"],
        "preregistration": {"path": str(PREREG), "sha256": sha(PREREG), "payload_sha256": prereg["payload_sha256"]},
        "actoroff_overlay": {"path": str(overlay_path), "sha256": sha(overlay_path), "payload_sha256": overlay["payload_sha256"], "compatibility_shell_only": True},
        "actoroff_overlays": [
            {"role": "primary_three_seed_visual_safe_v1", "path": str(overlay_path), "sha256": sha(overlay_path), "payload_sha256": overlay["payload_sha256"]},
            {"role": "seed_9241_execution_only_visual_guard_repair_v3", "path": str(repair_overlay_path), "sha256": sha(repair_overlay_path), "payload_sha256": repair_overlay["payload_sha256"]},
        ],
        "actoroff_repair_contract": {"repair_seed": int(repair_seed), "scientific_base_payload_sha256": str(base["payload_sha256"]), "thresholds_unchanged": True},
        "jobs": jobs, "expected_action_rows": len(jobs) * (count + 1),
        "runtime": {"race_runner": {"path": str(ROW_RUNNER), "sha256": sha(ROW_RUNNER)}, "parallel_runner": {"path": str(PARALLEL_RUNNER), "sha256": sha(PARALLEL_RUNNER)}, "maximum_parallel": 4, "maximum_retries_per_row": 1},
        "permissions": {"u220_screen": True, "u440_confirm": False, "c3_training": False, "validation64": False, "blind128": False},
        "claim_boundary": "C2d U220 forced-action screen only; not a learned selector, RL policy or paper result.",
    }
    payload["payload_sha256"] = canonical(payload); return payload


def validate(path: Path) -> list[str]:
    errors = []
    try: payload = read(path)
    except Exception as exc: return [str(exc)]
    if payload.get("schema") != SCHEMA: errors.append("wrong schema")
    copy = dict(payload); stored = str(copy.pop("payload_sha256", ""))
    if stored != canonical(copy): errors.append("payload sha mismatch")
    if int(payload.get("expected_action_rows", 0)) != 28: errors.append("C2d race must contain 28 rows")
    if len(payload.get("jobs") or []) != 4 or any(len(job.get("actions") or []) != 7 for job in payload.get("jobs") or []): errors.append("job/action cardinality mismatch")
    for name, required in (("preregistration", PREREG), ("actoroff_overlay", Path(str(payload.get("actoroff_overlay", {}).get("path") or "missing")))):
        item = dict(payload.get(name) or {}); path_value = Path(str(item.get("path") or "missing")).resolve()
        if not path_value.is_file() or item.get("sha256") != sha(path_value): errors.append(f"stale {name}")
    overlays = list(payload.get("actoroff_overlays") or [])
    if len(overlays) != 2: errors.append("C2d race must bind primary and repair actoroff overlays")
    for item in overlays:
        path_value = Path(str(item.get("path") or "missing")).resolve()
        if not path_value.is_file() or item.get("sha256") != sha(path_value): errors.append("stale actoroff_overlays entry")
    if int((payload.get("actoroff_repair_contract") or {}).get("repair_seed", -1)) != REPAIR_SEED:
        errors.append("repair seed mismatch")
    for name, required in (("race_runner", ROW_RUNNER), ("parallel_runner", PARALLEL_RUNNER)):
        item = dict(payload.get("runtime", {}).get(name) or {})
        if not required.is_file() or item.get("sha256") != sha(required): errors.append(f"stale {name}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__); sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build"); build_parser.add_argument("--actoroff-overlay", default=str(OVERLAY)); build_parser.add_argument("--actoroff-root", default=str(ACTOROFF_ROOT)); build_parser.add_argument("--repair-overlay", default=str(REPAIR_OVERLAY)); build_parser.add_argument("--repair-row-root", default=str(REPAIR_ROW_ROOT)); build_parser.add_argument("--repair-seed", type=int, default=REPAIR_SEED); build_parser.add_argument("--output", default=str(OUTPUT))
    validate_parser = sub.add_parser("validate"); validate_parser.add_argument("--job-manifest", default=str(OUTPUT))
    args = parser.parse_args()
    try:
        if args.command == "build":
            output = Path(args.output).resolve()
            if output.exists() or (output.parent.exists() and any(output.parent.iterdir())): raise ContractError("refusing to reuse C2d race directory")
            payload = build(Path(args.actoroff_overlay).resolve(), Path(args.actoroff_root).resolve(), Path(args.repair_overlay).resolve(), Path(args.repair_row_root).resolve(), int(args.repair_seed)); output.parent.mkdir(parents=True, exist_ok=False); output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(json.dumps({"status": "pass_c2d_race_manifest", "path": str(output), "rows": payload["expected_action_rows"], "payload_sha256": payload["payload_sha256"]}, sort_keys=True)); return 0
        errors = validate(Path(args.job_manifest).resolve()); print(json.dumps({"status": "pass" if not errors else "fail", "errors": errors}, sort_keys=True)); return 0 if not errors else 1
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        print(f"[c2d-race] ERROR: {exc}", file=sys.stderr); return 2


if __name__ == "__main__": raise SystemExit(main())
