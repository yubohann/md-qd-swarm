"""Audit C2b confirmatory headroom using paired base-seed clusters.

The two scenario-cell rows sharing a base seed are one resampling cluster.
This auditor never emits or uses a pooled 24-cell confidence interval.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import subprocess
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl.c2b_confirmatory_statistics import confirmatory_clustered_statistics  # noqa: E402
from scripts import audit_t32_c2b_slate_oracle as common  # noqa: E402


BUILDER = ROOT / "scripts" / "build_t32_c2b_confirmatory_slate_job_manifest.py"
LIVE_RUNNER = ROOT / "scripts" / "run_t32_c2b_confirmatory_slate_oracle_live.py"
PARALLEL_RUNNER = ROOT / "scripts" / "run_t32_c2b_confirmatory_slate_oracle_parallel.py"
PREREGISTRATION = ROOT / "T32_SPLIT_PLANS_2026-07-07" / "T32_C2B_CONFIRMATORY_PREREGISTRATION_V2_2026-07-11.json"
MACHINE_CONTRACT = ROOT / "T32_SPLIT_PLANS_2026-07-07" / "T32_MACHINE_CONTRACT_2026-07-11.json"
MANIFEST_SCHEMA = "md_qd_swarm_t32_c2b_confirmatory_slate_job_manifest_v1"


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def evaluate_confirmatory_rows(
    rows: list[dict[str, Any]], preregistration: dict[str, Any]
) -> tuple[dict[str, Any], list[str], bool]:
    errors: list[str] = []
    required_scenarios = tuple(str(value) for value in preregistration["required_scenario_cells"])
    expected_seeds = {int(value) for value in preregistration["base_seed_block"]}
    clusters: dict[int, dict[str, float]] = {}
    per_scenario_rows: dict[str, list[dict[str, Any]]] = {scenario: [] for scenario in required_scenarios}
    for row in rows:
        scenario = str(row.get("scenario_cell_id") or "")
        seed = int(row.get("seed", -1))
        if scenario not in per_scenario_rows or seed not in expected_seeds:
            errors.append(f"unexpected confirmatory scenario/seed row: {scenario}/{seed}")
            continue
        if any(int(existing.get("seed", -1)) == seed for existing in per_scenario_rows[scenario]):
            errors.append(f"duplicate confirmatory scenario/seed row: {scenario}/{seed}")
            continue
        per_scenario_rows[scenario].append(row)
        delta = row.get("best_executed_useful_minus_default_confirmed_u440")
        if delta is None or row.get("best_useful_safety_noninferior") is not True:
            errors.append(f"unsafe or incomplete primary delta: {scenario}/{seed}")
            continue
        clusters.setdefault(seed, {})[scenario] = float(delta)
    for scenario in required_scenarios:
        observed = {int(row["seed"]) for row in per_scenario_rows[scenario]}
        if observed != expected_seeds:
            errors.append(f"{scenario} seed block is incomplete or stale")
    if set(clusters) != expected_seeds or any(set(values) != set(required_scenarios) for values in clusters.values()):
        errors.append("paired base-seed clusters are incomplete")

    analysis = dict(preregistration["statistical_analysis"])
    bootstrap = dict(analysis["cluster_bootstrap"])
    multiple = dict(analysis["multiple_comparison"])
    statistics_artifact: dict[str, Any] = {
        "independent_unit": "paired_base_seed_cluster",
        "pooled_cell_row_ci_emitted": False,
        "scenario_results": {},
    }
    if not errors:
        statistics_artifact = confirmatory_clustered_statistics(
            clusters,
            required_scenarios=required_scenarios,
            bootstrap_samples=int(bootstrap["samples"]),
            bootstrap_seed=int(bootstrap["seed"]),
            confidence_level=float(bootstrap["confidence_level"]),
            holm_alpha=float(multiple["alpha"]),
        )

    scenario_gate: dict[str, dict[str, Any]] = {}
    for scenario in required_scenarios:
        deltas = [
            float(row["best_executed_useful_minus_default_confirmed_u440"])
            for row in per_scenario_rows[scenario]
            if row.get("best_executed_useful_minus_default_confirmed_u440") is not None
            and row.get("best_useful_safety_noninferior") is True
        ]
        stats = dict(dict(statistics_artifact.get("scenario_results") or {}).get(scenario) or {})
        ci = dict(stats.get("cluster_bootstrap_ci") or {})
        positive_fraction = sum(value > 0.0 for value in deltas) / len(deltas) if deltas else 0.0
        median_delta = statistics.median(deltas) if deltas else None
        mean_delta = statistics.fmean(deltas) if deltas else None
        passed = bool(
            len(deltas) >= int(analysis["minimum_seeds_per_scenario"])
            and positive_fraction >= float(analysis["minimum_positive_seed_fraction"])
            and median_delta is not None
            and median_delta >= float(analysis["minimum_median_best_executed_useful_delta_confirmed_u440"])
            and mean_delta is not None
            and mean_delta >= float(analysis["minimum_mean_best_executed_useful_delta_confirmed_u440"])
            and ci.get("lower") is not None
            and float(ci["lower"]) >= float(bootstrap["required_lower_bound"])
            and stats.get("holm_reject") is True
        )
        scenario_gate[scenario] = {
            "valid_seed_count": len(deltas),
            "positive_seed_fraction": positive_fraction,
            "median_delta_u440": median_delta,
            "mean_delta_u440": mean_delta,
            "cluster_bootstrap_ci": ci or None,
            "one_sided_exact_sign_flip_p_value": stats.get("one_sided_exact_sign_flip_p_value"),
            "holm_reject": stats.get("holm_reject"),
            "pass": passed,
        }
    passed = not errors and all(value["pass"] for value in scenario_gate.values())
    return {
        "statistics": statistics_artifact,
        "scenario_gate": scenario_gate,
        "pooled_cell_row_ci_emitted": False,
    }, errors, passed


def _collect_rows(
    manifest_path: Path, manifest: dict[str, Any], summary: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[str]]:
    common.LIVE_RUNNER = LIVE_RUNNER
    common.PARALLEL_RUNNER = PARALLEL_RUNNER
    common.MANIFEST_SCHEMA = MANIFEST_SCHEMA
    errors = common.summary_contract_errors(summary, manifest_path=manifest_path, manifest=manifest)
    rows: list[dict[str, Any]] = []
    for job_index, raw_job in enumerate(list(manifest.get("jobs") or [])):
        job = dict(raw_job)
        values: dict[str, dict[str, Any]] = {}
        for role in common.REQUIRED_ROLES:
            result, result_errors = common.result_for(
                summary,
                manifest_path=manifest_path,
                manifest=manifest,
                job_index=job_index,
                job=job,
                role=role,
            )
            errors.extend(result_errors)
            values[role] = common.action_values(result)
        incomplete = any(
            not values[role]["execution_ok"]
            or values[role]["u440"] is None
            or values[role]["safety_rejected"] is None
            or values[role]["aurc_confirmed"] is None
            for role in common.REQUIRED_ROLES
        )
        if incomplete:
            errors.append(f"{job['job_id']}: incomplete execution/safety/AURC slate")
        useful = {role: values[role]["u440"] for role in common.USEFUL_ROLES}
        best_role = max(common.USEFUL_ROLES, key=lambda role: float(useful[role])) if all(value is not None for value in useful.values()) else None
        default_u440 = values["forced_default_anchor"]["u440"]
        best_u440 = useful.get(best_role) if best_role else None
        delta = None if default_u440 is None or best_u440 is None else float(best_u440) - float(default_u440)
        safety_ok = bool(
            best_role
            and values["forced_default_anchor"]["safety_rejected"] is False
            and values[best_role]["safety_rejected"] is False
        )
        rows.append(
            {
                "job_id": str(job["job_id"]),
                "scenario_cell_id": str(job["scenario_cell_id"]),
                "seed": int(job["seed"]),
                "best_executed_useful_role": best_role,
                "best_executed_useful_minus_default_confirmed_u440": delta,
                "best_useful_safety_noninferior": safety_ok,
                "secondary_telemetry_complete": not incomplete,
            }
        )
    return rows, errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    manifest_path = Path(args.job_manifest).resolve()
    summary_path = Path(args.summary).resolve()
    output_path = Path(args.output).resolve()
    validation = subprocess.run(
        [sys.executable, str(BUILDER), "validate", "--job-manifest", str(manifest_path), "--quiet"],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    if validation.returncode:
        raise SystemExit("invalid C2b confirmatory JobManifest: " + validation.stderr.strip())
    manifest, summary, preregistration = _read(manifest_path), _read(summary_path), _read(PREREGISTRATION)
    machine_contract = _read(MACHINE_CONTRACT)
    rows, execution_errors = _collect_rows(manifest_path, manifest, summary)
    evaluation, evaluation_errors, passed = evaluate_confirmatory_rows(rows, preregistration)
    errors = execution_errors + evaluation_errors
    passed = bool(passed and not errors)
    expected_gate = dict(dict(machine_contract.get("gate_registry") or {}).get("G_C2B_SLATE_CONFIRMATORY") or {})
    timing_pass = bool(
        list(manifest.get("jobs") or [])
        and all(
            str(job.get("decision_context") or "") == "runtime_retask"
            and int(job.get("decision_update_index", -1)) == 24
            for job in list(manifest.get("jobs") or [])
        )
    )
    if not timing_pass:
        errors.append("confirmatory JobManifest does not preserve the frozen U24 runtime-retask stratum")
        passed = False
    artifact = {
        "schema": "md_qd_swarm_t32_c2b_confirmatory_oracle_gate_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "confirmatory",
        "job_manifest": str(manifest_path),
        "job_manifest_sha256": common.sha(manifest_path),
        "job_manifest_payload_sha256": manifest["payload_sha256"],
        "summary": str(summary_path),
        "summary_sha256": common.sha(summary_path),
        "confirmatory_preregistration": str(PREREGISTRATION),
        "confirmatory_preregistration_sha256": common.sha(PREREGISTRATION),
        "machine_contract": str(MACHINE_CONTRACT),
        "machine_contract_sha256": common.sha(MACHINE_CONTRACT),
        "thresholds": expected_gate,
        "decision_timing_stratification": {
            "decision_context": "runtime_retask",
            "decision_update_index": 24,
            "pass": timing_pass,
        },
        "rows": rows,
        **evaluation,
        "execution_errors": errors,
        "gate_status": "pass_c2b_confirmatory_oracle" if passed else "fail_c2b_confirmatory_oracle",
        "unlocks": "C3_RETURN_SUPERVISED_DATA_CONTRACT_STUDY_ONLY" if passed else None,
        "c3_data_contract_study_permission": bool(passed),
        "machine_gate_declared_unlock": expected_gate.get("unlocks"),
        "retrain_permission": False,
        "formal_qd_score_allowed": False,
        "paper_main_table_permission": False,
        "claim_boundary": "This is matched-public-state candidate headroom, not simulator-state cloning, RL superiority, QD causality, QD+RL synergy, or formal QD score.",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"gate_status": artifact["gate_status"], "execution_error_count": len(errors), "pooled_cell_row_ci_emitted": False}, sort_keys=True))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
