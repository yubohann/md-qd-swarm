"""Construct the frozen C2d four-seed U440 confirmation slates from U220 outcomes."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

from audit_t32_c2d_execution_uniformity import inspect_manifest

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
PREREG = PLAN / "T32_C2D_RACING_ORACLE_PREREGISTRATION_V2_2026-07-11.json"
U220_ROOT = ROOT / "paper_notes/t32_c2d_v2_race_u220_9241_9247_20260711"
U220_MANIFEST = U220_ROOT / "c2d_race_manifest.json"
U220_SUMMARY = U220_ROOT / "c2d_u220_canonical_summary.json"
ROW_RUNNER = ROOT / "scripts/run_t32_c2d_u440_live.py"
SLATE_RUNNER = ROOT / "scripts/run_t32_c2d_u440_seed_slates.py"
OUTPUT_DIR = ROOT / "paper_notes/t32_c2d_v2_u440_confirm_9241_9247_20260711"
OUTPUT = OUTPUT_DIR / "c2d_u440_manifest.json"
SCHEMA = "md_qd_swarm_t32_c2d_u440_manifest_v1"

def read(path: Path) -> dict[str, Any]: return json.loads(path.read_text(encoding="utf-8-sig"))
def sha(path: Path) -> str: return hashlib.sha256(path.read_bytes()).hexdigest()
def canonical(value: Any) -> str: return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()
def features(row: dict[str, Any]) -> list[float]:
    value = [float(item) for item in row.get("public_candidate_features") or []]
    if len(value) != 106 or not all(math.isfinite(item) for item in value): raise ValueError("invalid 106D features")
    return value
def distance(a: list[float], b: list[float]) -> float: return math.sqrt(sum((x-y)**2 for x,y in zip(a,b))/len(a))

def build() -> dict[str, Any]:
    if not U220_SUMMARY.is_file(): raise ValueError("canonical C2d U220 summary is missing; run aggregate_t32_c2d_u220_for_u440.py build only after all 28 safe rows complete")
    prereg = read(PREREG); manifest = read(U220_MANIFEST); summary = read(U220_SUMMARY)
    u220_execution_contract = inspect_manifest(U220_MANIFEST)
    if u220_execution_contract["gate_status"] != "pass_c2d_uniform_execution_runner_contract":
        raise ValueError(
            "C2d U220 manifest mixes execution runners: "
            + ", ".join(u220_execution_contract["errors"])
        )
    if summary.get("schema") != "md_qd_swarm_t32_c2d_u220_canonical_summary_v1": raise ValueError("C2d U220 summary is not canonical")
    if summary.get("gate_status") != "pass_c2d_u220_screen_execution" or summary.get("u440_permission") is not True or int(summary.get("completed_execution_ok_rows", 0)) != 28: raise ValueError("C2d U220 screen incomplete")
    source_jobs = {int(job["seed"]): dict(job) for job in manifest["jobs"]}; by_seed: dict[int, list[dict[str, Any]]] = {}
    for value in summary["results"]:
        if value.get("execution_ok") is not True: raise ValueError("U220 result contains failed row")
        by_seed.setdefault(int(value["seed"]), []).append(dict(value))
    jobs = []; selection_rows = []
    seeds = [int(value) for value in prereg["seed_allocation"]["fresh_c2d_confirmation"]]
    for seed in seeds:
        rows = by_seed.get(seed, []); default = next((row for row in rows if row["action_role"] == "default_anchor"), None)
        if default is None or len(rows) != 7: raise ValueError(f"seed {seed}: incomplete U220 screen")
        default_u120 = float(default["quality_telemetry"]["confirmed_by_budget"]["U120"]); default_u220 = float(default["quality_telemetry"]["confirmed_by_budget"]["U220"])
        candidates = []
        for row in rows:
            if row is default: continue
            item = dict(row); item["delta_u120"] = float(row["quality_telemetry"]["confirmed_by_budget"]["U120"]) - default_u120; item["delta_u220"] = float(row["quality_telemetry"]["confirmed_by_budget"]["U220"]) - default_u220; candidates.append(item)
        ordered = sorted(candidates, key=lambda row: (-row["delta_u220"], -row["delta_u120"], str(row["forced_action_id"])))
        top = ordered[:2]; remaining = [row for row in candidates if row not in top]
        used_sources = {source for row in [default, *top] for source in row.get("candidate_sources") or []}; anchors = [features(row) for row in [default, *top]]
        scored = []
        for row in remaining:
            new_sources = len(set(row.get("candidate_sources") or []) - used_sources); min_distance = min(distance(features(row), anchor) for anchor in anchors)
            scored.append(((-new_sources, -min_distance, -row["delta_u220"], str(row["forced_action_id"])), row, new_sources, min_distance))
        scored.sort(key=lambda item: item[0]); _, third, new_sources, min_distance = scored[0]
        chosen = [("default_anchor", default), ("top_u220_01", top[0]), ("top_u220_02", top[1]), ("source_diverse_third", third)]; actions = []
        for role, row in chosen:
            actions.append({"role": role, "action_id": row["forced_action_id"], "candidate_sources": list(row.get("candidate_sources") or []), "public_candidate_features": features(row), "development_delta_u120": float(row["quality_telemetry"]["confirmed_by_budget"]["U120"]) - default_u120, "development_delta_u220": float(row["quality_telemetry"]["confirmed_by_budget"]["U220"]) - default_u220, "candidate_rank_ignored": row.get("candidate_rank_ignored"), "f9_proxy_role_ignored": row.get("f9_proxy_role_ignored")})
        source_job = source_jobs[seed]
        jobs.append({"job_id": f"c2d_u440_g0t1_seed_{seed}", "seed": seed, "scenario_cell_id": "G0T1", "decision_context": source_job["decision_context"], "decision_update_index": source_job["decision_update_index"], "episode_input": source_job["episode_input"], "replay_binding": source_job["replay_binding"], "actions": actions, "evaluation": {"policy_updates": 440, "primary_outcome": "confirmed_by_budget.U440", "early_stop_disabled": True, "row_timeout_sec": int(prereg["u440_confirm"]["row_timeout_sec"])}})
        selection_rows.append({"seed": seed, "top_action_ids": [row["forced_action_id"] for row in top], "top_delta_u220": [row["delta_u220"] for row in top], "source_diverse_third_action_id": third["forced_action_id"], "source_diverse_third_delta_u220": third["delta_u220"], "source_diverse_third_new_source_count": new_sources, "source_diverse_third_min_feature_distance": min_distance})
    payload = {"schema": SCHEMA, "created_utc": datetime.now(timezone.utc).isoformat(), "study_id": prereg["study_id"], "preregistration": {"path": str(PREREG), "sha256": sha(PREREG), "payload_sha256": prereg["payload_sha256"]}, "u220_manifest": {"path": str(U220_MANIFEST), "sha256": sha(U220_MANIFEST), "payload_sha256": manifest["payload_sha256"]}, "u220_summary": {"path": str(U220_SUMMARY), "sha256": sha(U220_SUMMARY)}, "u220_execution_runner_contract": {"runner": u220_execution_contract["runner_records"][0]["runner"], "runner_sha256": u220_execution_contract["runner_records"][0]["runner_sha256"]}, "selection_rows": selection_rows, "jobs": jobs, "expected_action_rows": 16, "runtime": {"row_runner": {"path": str(ROW_RUNNER), "sha256": sha(ROW_RUNNER)}, "seed_slate_runner": {"path": str(SLATE_RUNNER), "sha256": sha(SLATE_RUNNER)}, "maximum_parallel_within_seed": 4, "maximum_retries_per_row": 1}, "gate": prereg["u440_confirm"], "permissions": {"u440_confirm": True, "c3_training": False, "validation64": False, "blind128": False}, "claim_boundary": prereg["claim_boundary"]}
    payload["payload_sha256"] = canonical(payload); return payload

def validate(path: Path) -> list[str]:
    errors = []
    try: payload = read(path)
    except Exception as exc: return [str(exc)]
    if payload.get("schema") != SCHEMA: errors.append("wrong schema")
    copy = dict(payload); stored = str(copy.pop("payload_sha256", ""))
    if stored != canonical(copy): errors.append("payload sha mismatch")
    if len(payload.get("jobs") or []) != 4 or any(len(job.get("actions") or []) != 4 for job in payload.get("jobs") or []): errors.append("job/action cardinality mismatch")
    execution_contract = inspect_manifest(path)
    if execution_contract["gate_status"] != "pass_c2d_uniform_execution_runner_contract":
        errors.extend(f"execution_runner_contract:{error}" for error in execution_contract["errors"])
    for name in ("preregistration", "u220_manifest", "u220_summary"):
        item = dict(payload.get(name) or {}); source = Path(str(item.get("path") or "missing")).resolve()
        if not source.is_file() or item.get("sha256") != sha(source): errors.append(f"stale {name}")
    for name, source in (("row_runner", ROW_RUNNER), ("seed_slate_runner", SLATE_RUNNER)):
        item = dict(payload.get("runtime", {}).get(name) or {})
        if not source.is_file() or item.get("sha256") != sha(source): errors.append(f"stale {name}")
    return errors

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__); sub = parser.add_subparsers(dest="command", required=True); build_parser = sub.add_parser("build"); build_parser.add_argument("--output", default=str(OUTPUT)); validate_parser = sub.add_parser("validate"); validate_parser.add_argument("--job-manifest", default=str(OUTPUT)); args = parser.parse_args()
    try:
        if args.command == "build":
            output = Path(args.output).resolve()
            if output.exists() or (output.parent.exists() and any(output.parent.iterdir())): raise ValueError("refusing to reuse C2d U440 directory")
            payload = build(); output.parent.mkdir(parents=True, exist_ok=False); output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"); print(json.dumps({"status": "pass_c2d_u440_manifest", "path": str(output), "rows": 16, "payload_sha256": payload["payload_sha256"]}, sort_keys=True)); return 0
        errors = validate(Path(args.job_manifest).resolve()); print(json.dumps({"status": "pass" if not errors else "fail", "errors": errors}, sort_keys=True)); return 0 if not errors else 1
    except (OSError, ValueError, KeyError) as exc: print(f"[c2d-u440] ERROR: {exc}", file=sys.stderr); return 2

if __name__ == "__main__": raise SystemExit(main())
