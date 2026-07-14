"""Audit the fail-closed C2b useful-slate oracle and its secondary evidence.

The F9 tempting hard negative remains a diagnostic action.  It never enters the
useful-slate maximum.  C2b also requires every retained result to prove the
same manifest-bound U440 replay horizon, complete safety telemetry, and AURC
telemetry; a missing field is an execution/data-contract failure, not a safe
or neutral outcome.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
MACHINE = PLAN / "T32_MACHINE_CONTRACT_2026-07-11.json"
BUILDER = ROOT / "scripts" / "build_t32_c2b_slate_job_manifest.py"
LIVE_RUNNER = ROOT / "scripts" / "run_t32_c2b_slate_oracle_live.py"
PARALLEL_RUNNER = ROOT / "scripts" / "run_t32_c2b_slate_oracle_parallel.py"
USEFUL_ROLES = ("f9_useful_peer", "mixed_opportunity_candidate")
REQUIRED_ROLES = ("forced_default_anchor", "f9_tempting_hard_negative", *USEFUL_ROLES)
MANIFEST_SCHEMA = "md_qd_swarm_t32_c2b_slate_job_manifest_v2"
SUMMARY_SCHEMA = "md_qd_swarm_t32_c2b_slate_parallel_summary_v2"
RESULT_SCHEMA = "md_qd_swarm_t32_c2b_slate_live_result_v2"


def read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def as_int(value: Any, default: int = -1) -> int:
    if value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def as_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def strict_bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def command_values(command: list[Any], flag: str) -> list[str]:
    values: list[str] = []
    for index, item in enumerate(command[:-1]):
        if str(item) == flag:
            values.append(str(command[index + 1]))
    return values


def u440(result: dict[str, Any]) -> float | None:
    return as_float(dict(dict(result.get("quality_telemetry") or {}).get("confirmed_by_budget") or {}).get("U440"))


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    location = (len(values) - 1) * q
    low, high = math.floor(location), math.ceil(location)
    if low == high:
        return values[low]
    return values[low] + (values[high] - values[low]) * (location - low)


def bootstrap_mean_ci(values: list[float], *, level: float, samples: int, seed: int) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    rng = random.Random(seed)
    draws = [statistics.fmean(rng.choice(values) for _ in values) for _ in range(samples)]
    alpha = (1.0 - level) / 2.0
    return percentile(draws, alpha), percentile(draws, 1.0 - alpha)


def gate_for(contract: dict[str, Any], mode: str) -> dict[str, Any]:
    key = "G_C2B_SLATE_MICRO" if mode == "micro" else "G_C2B_SLATE_CONFIRMATORY"
    gate = dict(dict(contract.get("gate_registry") or {}).get(key) or {})
    if not gate:
        raise ValueError(f"missing required machine-contract gate: {key}")
    return gate


def summary_contract_errors(
    summary: dict[str, Any],
    *,
    manifest_path: Path,
    manifest: dict[str, Any],
) -> list[str]:
    errors: list[str] = []
    if summary.get("schema") != SUMMARY_SCHEMA:
        errors.append("wrong C2b parallel summary schema")
    if str(summary.get("job_manifest_sha256", "")) != sha(manifest_path):
        errors.append("summary is not bound to this manifest file")
    if str(summary.get("job_manifest_payload_sha256", "")) != str(manifest.get("payload_sha256", "")):
        errors.append("summary is not bound to this manifest payload")
    if str(summary.get("parallel_runner_sha256", "")) != sha(PARALLEL_RUNNER):
        errors.append("summary was produced by a stale parallel runner")
    if str(summary.get("live_runner_sha256", "")) != sha(LIVE_RUNNER):
        errors.append("summary was produced by a stale live runner")
    expected_task_count = len(list(manifest.get("jobs") or [])) * len(REQUIRED_ROLES)
    if as_int(summary.get("task_count")) != expected_task_count:
        errors.append("summary task count does not match manifest slate count")
    if summary.get("execution_gate_status") != "pass_c2b_slate_execution_activation":
        errors.append("parallel execution activation did not pass")
    if as_int(summary.get("completed_execution_ready_rows")) != expected_task_count:
        errors.append("parallel summary lacks execution-ready action rows")
    return errors


def result_for(
    summary: dict[str, Any],
    *,
    manifest_path: Path,
    manifest: dict[str, Any],
    job_index: int,
    job: dict[str, Any],
    role: str,
) -> tuple[dict[str, Any] | None, list[str]]:
    errors: list[str] = []
    records = [
        dict(record)
        for record in list(summary.get("records") or [])
        if str(record.get("job_id", "")) == str(job["job_id"])
        and str(record.get("action_role", "")) == role
    ]
    if not records:
        return None, [f"{job['job_id']}/{role}: missing summary record"]
    record = max(records, key=lambda item: as_int(item.get("attempt"), 0))
    prefix = f"{job['job_id']}/{role}"
    if as_int(record.get("job_index")) != job_index:
        errors.append(f"{prefix}: summary job index mismatch")
    expected_row_timeout_sec = as_int(dict(job.get("oracle_evaluation") or {}).get("row_timeout_sec"))
    if expected_row_timeout_sec <= 0:
        errors.append(f"{prefix}: manifest lacks a positive source-bound row timeout")
    if as_int(record.get("row_timeout_sec")) != expected_row_timeout_sec:
        errors.append(f"{prefix}: summary row timeout differs from manifest")
    if record.get("timed_out") is not False:
        errors.append(f"{prefix}: execution record is timed out or lacks timeout telemetry")
    if not bool(record.get("execution_ok")):
        errors.append(f"{prefix}: latest action record is not execution-ready")
        return None, errors
    result_path = Path(str(record.get("output_dir", ""))).resolve() / "c2b_slate_live_result.json"
    if not result_path.is_file():
        errors.append(f"{prefix}: execution-ready record has no result artifact")
        return None, errors
    if str(record.get("result_sha256", "")) != sha(result_path):
        errors.append(f"{prefix}: result artifact hash differs from parallel summary")
        return None, errors
    result = read(result_path)
    if result.get("schema") != RESULT_SCHEMA or record.get("result_schema") != RESULT_SCHEMA:
        errors.append(f"{prefix}: wrong live result schema")
    if str(result.get("runner_sha256", "")) != sha(LIVE_RUNNER):
        errors.append(f"{prefix}: result was produced by a stale live runner")
    if str(result.get("job_manifest_sha256", "")) != sha(manifest_path):
        errors.append(f"{prefix}: result manifest file hash mismatch")
    if str(result.get("job_manifest_payload_sha256", "")) != str(manifest.get("payload_sha256", "")):
        errors.append(f"{prefix}: result manifest payload hash mismatch")
    if str(record.get("result_job_manifest_sha256", "")) != str(result.get("job_manifest_sha256", "")):
        errors.append(f"{prefix}: summary/result manifest file binding mismatch")
    if str(record.get("result_job_manifest_payload_sha256", "")) != str(result.get("job_manifest_payload_sha256", "")):
        errors.append(f"{prefix}: summary/result manifest payload binding mismatch")
    action = next(
        (dict(value) for value in list(job.get("forced_actions") or []) if str(value.get("role", "")) == role),
        None,
    )
    if action is None:
        errors.append(f"{prefix}: role absent from manifest slate")
        return None, errors
    for key, expected in (
        ("job_id", job["job_id"]),
        ("scenario_cell_id", job["scenario_cell_id"]),
        ("seed", job["seed"]),
        ("action_role", role),
        ("forced_action_id", action["action_id"]),
        ("action_estimand_role", action["estimand_role"]),
    ):
        if result.get(key) != expected:
            errors.append(f"{prefix}: result {key} differs from manifest")
    if result.get("execution_returncode") != 0 or result.get("execution_ok") is not True:
        errors.append(f"{prefix}: result did not complete execution")
    if result.get("activation_gate_status") != "pass_c2b_slate_activation":
        errors.append(f"{prefix}: activation gate did not pass")
    checks = dict(result.get("activation_checks") or {})
    if not checks or any(value is not True for value in checks.values()):
        errors.append(f"{prefix}: activation checks are incomplete or failed")
    if result.get("outcome_horizon_completed") is not True:
        errors.append(f"{prefix}: exact outcome horizon was not completed")
    binding = dict(job["replay_binding"])
    if dict(result.get("replay_binding") or {}) != binding:
        errors.append(f"{prefix}: full replay binding differs from manifest")
    execution_configuration = dict(result.get("execution_configuration") or {})
    if str(result.get("execution_configuration_sha256", "")) != canonical_sha(execution_configuration):
        errors.append(f"{prefix}: execution configuration hash is stale")
    if str(record.get("execution_configuration_sha256", "")) != str(result.get("execution_configuration_sha256", "")):
        errors.append(f"{prefix}: summary/result execution configuration binding mismatch")
    forced_action = dict(execution_configuration.get("forced_action") or {})
    configured_command = list(execution_configuration.get("command_without_output_dir") or [])
    expected_command_values = {
        "--smoke-seed": str(job["seed"]),
        "--public-manifest": str(job["episode_input"]["public_manifest"]),
        "--hidden-manifest": str(job["episode_input"]["hidden_manifest"]),
        "--t32-forced-oracle-evaluation-updates": str(dict(job["oracle_evaluation"])["policy_updates"]),
        "--t32-forced-candidate-action-id": str(action["action_id"]),
        "--t32-forced-candidate-set-hash": str(binding["candidate_set_hash"]),
        "--t32-forced-decision-update-index": str(binding["decision_update_index"]),
    }
    command_binding_ok = all(
        command_values(configured_command, flag) == [value]
        for flag, value in expected_command_values.items()
    ) and configured_command.count("--disable-early-stop-on-all-confirmed") == 1
    if (
        execution_configuration.get("source_configuration_sha256") != binding.get("configuration_sha256")
        or execution_configuration.get("job_manifest_payload_sha256") != manifest.get("payload_sha256")
        or execution_configuration.get("scenario_cell_id") != job.get("scenario_cell_id")
        or as_int(execution_configuration.get("seed")) != as_int(job.get("seed"))
        or execution_configuration.get("decision_context") != binding.get("decision_context")
        or as_int(execution_configuration.get("decision_update_index")) != as_int(binding.get("decision_update_index"))
        or execution_configuration.get("public_state_hash") != binding.get("public_state_hash")
        or execution_configuration.get("candidate_set_hash") != binding.get("candidate_set_hash")
        or execution_configuration.get("decision_timing") != binding.get("decision_timing")
        or forced_action.get("role") != role
        or forced_action.get("action_id") != action.get("action_id")
        or forced_action.get("estimand_role") != action.get("estimand_role")
        or as_int(execution_configuration.get("outcome_horizon_updates"))
        != as_int(dict(job.get("oracle_evaluation") or {}).get("policy_updates"))
        or as_int(execution_configuration.get("row_timeout_sec")) != expected_row_timeout_sec
        or execution_configuration.get("early_stop_disabled") is not True
        or not command_binding_ok
        or "--output-dir" in configured_command
    ):
        errors.append(f"{prefix}: execution configuration is not fully manifest-bound")
    if dict(result.get("oracle_evaluation") or {}) != dict(job.get("oracle_evaluation") or {}):
        errors.append(f"{prefix}: oracle evaluation contract differs from manifest")
    timing = dict(binding.get("decision_timing") or {})
    lineage = dict(result.get("decision_lineage") or {})
    if (
        lineage.get("candidate_set_hash") != binding.get("candidate_set_hash")
        or lineage.get("public_state_hash") != binding.get("public_state_hash")
        or lineage.get("t32_candidate_action_decision_context") != binding.get("decision_context")
        or as_int(lineage.get("t32_candidate_action_decision_policy_update_index")) != as_int(binding.get("decision_update_index"))
        or lineage.get("actor_selected_action_id") != action.get("action_id")
    ):
        errors.append(f"{prefix}: decision lineage differs from replay binding/action")
    observed_time = as_float(lineage.get("t32_candidate_action_decision_time_s"))
    expected_time = as_float(timing.get("decision_time_s"))
    if observed_time is None or expected_time is None or not math.isclose(observed_time, expected_time, rel_tol=0.0, abs_tol=1e-9):
        errors.append(f"{prefix}: decision time differs from source replay binding")
    expected_post_horizon = as_int(timing.get("post_decision_horizon_updates"))
    if as_int(result.get("post_decision_horizon_updates")) != expected_post_horizon:
        errors.append(f"{prefix}: post-decision horizon differs from source replay binding")
    telemetry = dict(result.get("quality_telemetry") or {})
    outcome = dict(job.get("oracle_evaluation") or {})
    if as_int(telemetry.get("policy_update_count")) != as_int(outcome.get("policy_updates")):
        errors.append(f"{prefix}: telemetry did not reach exact U440")
    if telemetry.get("early_success_stop") is not False:
        errors.append(f"{prefix}: early stop was not disabled")
    if u440(result) is None:
        errors.append(f"{prefix}: missing finite confirmed_by_budget.U440")
    if as_float(telemetry.get("aurc_confirmed")) is None:
        errors.append(f"{prefix}: missing finite AURC-confirmed telemetry")
    if strict_bool(telemetry.get("quality_safety_rejected")) is None:
        errors.append(f"{prefix}: missing boolean quality_safety_rejected telemetry")
    return (None, errors) if errors else (result, [])


def action_values(result: dict[str, Any] | None) -> dict[str, Any]:
    telemetry = dict(result.get("quality_telemetry") or {}) if result else {}
    return {
        "execution_ok": bool(result and result.get("execution_ok")),
        "u440": None if result is None else u440(result),
        "safety_rejected": strict_bool(telemetry.get("quality_safety_rejected")),
        "aurc_confirmed": as_float(telemetry.get("aurc_confirmed")),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--mode", choices=("micro", "confirmatory"), required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    manifest_path = Path(args.job_manifest).resolve()
    summary_path = Path(args.summary).resolve()
    output = Path(args.output).resolve()
    validation = subprocess.run(
        [sys.executable, str(BUILDER), "validate", "--job-manifest", str(manifest_path)],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    if validation.returncode:
        raise SystemExit("invalid C2b JobManifest: " + validation.stderr.strip())
    manifest, summary, contract = read(manifest_path), read(summary_path), read(MACHINE)
    gate = gate_for(contract, args.mode)
    errors = summary_contract_errors(summary, manifest_path=manifest_path, manifest=manifest)
    if str(manifest.get("study_mode", "")) != args.mode:
        errors.append("audit mode does not match the manifest's preregistered study mode")
    rows: list[dict[str, Any]] = []
    for job_index, raw_job in enumerate(list(manifest.get("jobs") or [])):
        job = dict(raw_job)
        job_id = str(job["job_id"])
        values: dict[str, dict[str, Any]] = {}
        for role in REQUIRED_ROLES:
            result, result_errors = result_for(
                summary,
                manifest_path=manifest_path,
                manifest=manifest,
                job_index=job_index,
                job=job,
                role=role,
            )
            errors.extend(result_errors)
            values[role] = action_values(result)
        incomplete = any(
            not values[role]["execution_ok"]
            or values[role]["u440"] is None
            or values[role]["safety_rejected"] is None
            or values[role]["aurc_confirmed"] is None
            for role in REQUIRED_ROLES
        )
        if incomplete:
            errors.append(f"{job_id}: incomplete execution/safety/AURC slate")
        default_u440 = values["forced_default_anchor"]["u440"]
        useful_u440 = {role: values[role]["u440"] for role in USEFUL_ROLES}
        best_role = (
            max(USEFUL_ROLES, key=lambda role: float(useful_u440[role]))
            if all(value is not None for value in useful_u440.values())
            else None
        )
        best_u440 = None if best_role is None else useful_u440[best_role]
        delta = None if default_u440 is None or best_u440 is None else float(best_u440) - float(default_u440)
        default_safety_accepted = values["forced_default_anchor"]["safety_rejected"] is False
        best_safety_accepted = bool(best_role is not None and values[best_role]["safety_rejected"] is False)
        safety_pair_ok = default_safety_accepted and best_safety_accepted
        if not safety_pair_ok:
            errors.append(f"{job_id}: default/best-useful primary comparison is not safety noninferior")
        hard_delta = None
        hard_u440 = values["f9_tempting_hard_negative"]["u440"]
        useful_peer_u440 = values["f9_useful_peer"]["u440"]
        if hard_u440 is not None and useful_peer_u440 is not None:
            hard_delta = float(useful_peer_u440) - float(hard_u440)
        default_aurc = values["forced_default_anchor"]["aurc_confirmed"]
        best_aurc = None if best_role is None else values[best_role]["aurc_confirmed"]
        aurc_delta = None if default_aurc is None or best_aurc is None else float(best_aurc) - float(default_aurc)
        timing = dict(dict(job.get("replay_binding") or {}).get("decision_timing") or {})
        rows.append(
            {
                "job_id": job_id,
                "scenario_cell_id": str(job["scenario_cell_id"]),
                "seed": int(job["seed"]),
                "decision_timing": timing,
                "actions": values,
                "default_confirmed_u440": default_u440,
                "useful_nondefault_confirmed_u440": useful_u440,
                "best_executed_useful_role": best_role,
                "best_executed_useful_confirmed_u440": best_u440,
                "best_executed_useful_minus_default_confirmed_u440": delta,
                "f9_useful_minus_hard_negative_confirmed_u440": hard_delta,
                "default_safety_accepted": default_safety_accepted,
                "best_useful_safety_accepted": best_safety_accepted,
                "best_useful_safety_noninferior": safety_pair_ok,
                "best_executed_useful_aurc_confirmed": best_aurc,
                "best_executed_useful_minus_default_aurc_confirmed": aurc_delta,
                "secondary_telemetry_complete": not incomplete,
            }
        )
    deltas = [
        float(row["best_executed_useful_minus_default_confirmed_u440"])
        for row in rows
        if row["best_executed_useful_minus_default_confirmed_u440"] is not None
        and bool(row["best_useful_safety_noninferior"])
    ]
    required_scenarios = set(manifest.get("required_scenario_cells") or [])
    scenarios = {str(row["scenario_cell_id"]) for row in rows}
    per_scenario: dict[str, dict[str, Any]] = {}
    timing_stratification: dict[str, dict[str, Any]] = {}
    for scenario in sorted(required_scenarios):
        scenario_rows = [row for row in rows if row["scenario_cell_id"] == scenario]
        scenario_deltas = [
            float(row["best_executed_useful_minus_default_confirmed_u440"])
            for row in scenario_rows
            if row["best_executed_useful_minus_default_confirmed_u440"] is not None
            and row["best_useful_safety_noninferior"]
        ]
        scenario_aurc_deltas = [
            float(row["best_executed_useful_minus_default_aurc_confirmed"])
            for row in scenario_rows
            if row["best_executed_useful_minus_default_aurc_confirmed"] is not None
        ]
        per_scenario[scenario] = {
            "row_count": len(scenario_rows),
            "valid_delta_count": len(scenario_deltas),
            "positive_fraction": sum(value > 0.0 for value in scenario_deltas) / len(scenario_deltas) if scenario_deltas else 0.0,
            "median_best_useful_delta_u440": statistics.median(scenario_deltas) if scenario_deltas else None,
            "mean_best_useful_delta_u440": statistics.fmean(scenario_deltas) if scenario_deltas else None,
            "mean_best_useful_minus_default_aurc_confirmed": statistics.fmean(scenario_aurc_deltas) if scenario_aurc_deltas else None,
        }
        timing_stratification[scenario] = {
            "decision_contexts": sorted({str(row["decision_timing"].get("decision_context", "")) for row in scenario_rows}),
            "decision_update_indices": sorted({as_int(row["decision_timing"].get("decision_update_index")) for row in scenario_rows}),
            "post_decision_horizon_updates": sorted({as_int(row["decision_timing"].get("post_decision_horizon_updates")) for row in scenario_rows}),
            "row_count": len(scenario_rows),
        }
    expected_timing = dict(manifest.get("decision_timing_preregistration") or {})
    expected_update = as_int(expected_timing.get("decision_update_index"))
    expected_horizon = as_int(expected_timing.get("outcome_horizon_updates")) - expected_update
    timing_ok = all(
        values["decision_contexts"] == [str(expected_timing.get("decision_context", ""))]
        and values["decision_update_indices"] == [expected_update]
        and values["post_decision_horizon_updates"] == [expected_horizon]
        for values in timing_stratification.values()
    )
    if not timing_ok:
        errors.append("C2b results are not in the preregistered decision-timing/post-decision-horizon stratum")
    required_n = int(gate.get("minimum_seeds_per_scenario", gate.get("minimum_seeds", 0)))
    min_positive = float(gate.get("minimum_positive_seed_fraction", 1.1))
    min_median = float(gate.get("minimum_median_best_executed_useful_delta_confirmed_u440", float("inf")))
    minimum_effect_pass = (
        required_scenarios == scenarios
        and all(
            values["valid_delta_count"] >= required_n
            and values["positive_fraction"] >= min_positive
            and values["median_best_useful_delta_u440"] is not None
            and float(values["median_best_useful_delta_u440"]) >= min_median
            for values in per_scenario.values()
        )
    )
    mean_delta = statistics.fmean(deltas) if deltas else None
    ci_lower = ci_upper = None
    if args.mode == "confirmatory":
        ci_lower, ci_upper = bootstrap_mean_ci(
            deltas,
            level=float(gate.get("bootstrap_ci", 0.95)),
            samples=int(gate.get("bootstrap_samples", 10000)),
            seed=int(gate.get("bootstrap_seed", 20260711)),
        )
        if (
            mean_delta is None
            or mean_delta < float(gate.get("minimum_mean_best_executed_useful_delta_confirmed_u440", float("inf")))
            or ci_lower is None
            or ci_lower < float(gate.get("minimum_ci_lower_bound", float("inf")))
        ):
            minimum_effect_pass = False
    passed = not errors and minimum_effect_pass
    artifact = {
        "schema": "md_qd_swarm_t32_c2b_slate_oracle_gate_v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "job_manifest": str(manifest_path),
        "job_manifest_sha256": sha(manifest_path),
        "job_manifest_payload_sha256": manifest["payload_sha256"],
        "summary": str(summary_path),
        "summary_sha256": sha(summary_path),
        "machine_contract": str(MACHINE),
        "machine_contract_sha256": sha(MACHINE),
        "primary_outcome": "confirmed_by_budget.U440",
        "headroom_estimand": "max(executed useful non-default slate actions) - default; F9 hard-negative excluded",
        "secondary_outcomes": {
            "aurc_confirmed": "reported as best-safe-useful minus default; no unregistered AURC superiority threshold",
            "safety": "default and primary best-useful action must both have explicit quality_safety_rejected=false",
        },
        "decision_timing_stratification": {
            "preregistered": expected_timing,
            "per_scenario": timing_stratification,
            "pass": timing_ok,
        },
        "rows": rows,
        "per_scenario": per_scenario,
        "mean_best_executed_useful_delta_confirmed_u440": mean_delta,
        "bootstrap_ci": {"level": gate.get("bootstrap_ci"), "lower": ci_lower, "upper": ci_upper} if args.mode == "confirmatory" else None,
        "thresholds": gate,
        "execution_errors": errors,
        "positive_headroom_observed": any(value > 0.0 for value in deltas),
        "gate_status": "pass_c2b_slate_oracle" if passed else "fail_c2b_slate_oracle",
        "unlocks": gate.get("unlocks") if passed else None,
        "retrain_permission": bool(args.mode == "confirmatory" and passed),
        "formal_qd_score_allowed": False,
        "paper_main_table_permission": False,
        "claim_boundary": "A micro pass only authorizes the registered C2b confirmatory oracle. F9 discrimination and useful-slate headroom are separate. C2b is neither QD+RL synergy evidence nor a formal QD score.",
    }
    dump(output, artifact)
    print(
        json.dumps(
            {
                "gate_status": artifact["gate_status"],
                "positive_headroom_observed": artifact["positive_headroom_observed"],
                "mean_delta": mean_delta,
                "execution_error_count": len(errors),
            },
            sort_keys=True,
        )
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
