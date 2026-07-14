"""Evaluate the registered C2 micro gate without conflating activation and effect."""
from __future__ import annotations
import argparse, json, statistics, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
BUILDER = ROOT / "scripts" / "build_t32_forced_oracle_job_manifest_v2.py"


def read(path: Path) -> dict[str, Any]: return json.loads(path.read_text(encoding="utf-8-sig"))
def dump(path: Path, value: Any) -> None: path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
def result(path: Path) -> dict[str, Any]: return read(path / "forced_oracle_live_result.json")
def u440(value: dict[str, Any]) -> float | None:
    raw = dict(dict(value.get("quality_telemetry") or {}).get("confirmed_by_budget") or {}).get("U440")
    return float(raw) if isinstance(raw, (int, float)) else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", required=True); parser.add_argument("--summary", required=True); parser.add_argument("--output", required=True)
    args = parser.parse_args(); manifest_path, summary_path, output = Path(args.job_manifest).resolve(), Path(args.summary).resolve(), Path(args.output).resolve()
    checked = subprocess.run([sys.executable, str(BUILDER), "validate", "--job-manifest", str(manifest_path)], cwd=ROOT, text=True, capture_output=True)
    if checked.returncode: raise SystemExit("invalid C2 manifest: " + checked.stderr.strip())
    manifest, summary, contract = read(manifest_path), read(summary_path), read(PLAN / "T32_MACHINE_CONTRACT_2026-07-11.json")
    gate = dict(dict(contract.get("gate_registry") or {}).get("G_C2_ORACLE_MICRO") or {})
    required_n = int(gate.get("minimum_seeds", 0)); min_nonnegative = float(gate.get("minimum_nonnegative_seed_fraction", 1.1)); min_median = float(gate.get("minimum_median_best_delta_confirmed_u440", float("inf")))
    rows = []; errors: list[str] = []
    comparisons = {str(row.get("job_id")): dict(row) for row in list(summary.get("comparisons") or [])}
    if summary.get("execution_gate_status") != "pass_c2_execution_activation": errors.append("execution activation summary failed")
    for job in list(manifest.get("jobs") or []):
        job_id = str(job["job_id"]); comparison = comparisons.get(job_id, {}); anchor_ok, alternative_ok = bool(comparison.get("anchor_execution_ok")), bool(comparison.get("alternative_execution_ok"))
        anchor_path = next((Path(record["output_dir"]) for record in list(summary.get("records") or []) if record.get("job_id") == job_id and record.get("action_role") == "forced_default_anchor" and record.get("execution_ok")), None)
        alternative_path = next((Path(record["output_dir"]) for record in list(summary.get("records") or []) if record.get("job_id") == job_id and record.get("action_role") == "forced_nondefault_candidate" and record.get("execution_ok")), None)
        anchor = result(anchor_path) if anchor_path else {}; alternative = result(alternative_path) if alternative_path else {}
        anchor_u440, alternative_u440 = u440(anchor), u440(alternative)
        evaluation_ok = bool(anchor.get("outcome_horizon_completed")) and bool(alternative.get("outcome_horizon_completed")) and int(dict(anchor.get("oracle_evaluation") or {}).get("policy_updates", 0)) >= 440 and int(dict(alternative.get("oracle_evaluation") or {}).get("policy_updates", 0)) >= 440
        delta = None if anchor_u440 is None or alternative_u440 is None else alternative_u440 - anchor_u440
        if not (anchor_ok and alternative_ok and evaluation_ok and delta is not None): errors.append(f"{job_id}: missing paired U440 evidence")
        rows.append({"job_id": job_id, "seed": int(job["seed"]), "anchor_execution_ok": anchor_ok, "alternative_execution_ok": alternative_ok, "u440_horizon_completed": evaluation_ok, "anchor_confirmed_u440": anchor_u440, "alternative_confirmed_u440": alternative_u440, "best_nondefault_minus_anchor_confirmed_u440": delta})
    deltas = [float(row["best_nondefault_minus_anchor_confirmed_u440"]) for row in rows if row["best_nondefault_minus_anchor_confirmed_u440"] is not None]
    nonnegative_fraction = sum(delta >= 0.0 for delta in deltas) / len(deltas) if deltas else 0.0
    median_delta = statistics.median(deltas) if deltas else None
    threshold_pass = len(deltas) >= required_n and nonnegative_fraction >= min_nonnegative and median_delta is not None and median_delta >= min_median
    positive_headroom_observed = bool(median_delta is not None and median_delta > 0.0 and any(delta > 0.0 for delta in deltas))
    passed = not errors and threshold_pass
    payload = {"schema": "md_qd_swarm_t32_c2_forced_oracle_micro_gate_v1", "created_utc": datetime.now(timezone.utc).isoformat(), "job_manifest": str(manifest_path), "summary": str(summary_path), "primary_outcome": "confirmed_by_budget.U440", "required_horizon_updates": 440, "rows": rows, "deltas_confirmed_u440": deltas, "median_best_delta_confirmed_u440": median_delta, "nonnegative_seed_fraction": nonnegative_fraction, "positive_headroom_observed": positive_headroom_observed, "thresholds": {"minimum_seeds": required_n, "minimum_nonnegative_seed_fraction": min_nonnegative, "minimum_median_best_delta_confirmed_u440": min_median}, "execution_errors": errors, "gate_status": "pass_c2_oracle_micro_contract" if passed else "fail_c2_oracle_micro_contract", "unlocks": gate.get("unlocks") if passed else None, "retrain_permission": False, "formal_qd_score_allowed": False, "paper_main_table_permission": False, "claim_boundary": "A passing C2 micro gate can only authorize the registered train-side 12-seed oracle scale. It is not RL training, actor-critic evidence, QD closure, or a paper-table result."}
    dump(output, payload); print(json.dumps({"gate_status": payload["gate_status"], "median_delta": median_delta, "nonnegative_seed_fraction": nonnegative_fraction, "positive_headroom_observed": positive_headroom_observed}, sort_keys=True)); return 0 if passed else 1


if __name__ == "__main__": raise SystemExit(main())
