"""Fail-closed audit for the pre-outcome C2b confirmatory registration."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
DEFAULT_PREREGISTRATION = PLAN / "T32_C2B_CONFIRMATORY_PREREGISTRATION_V2_2026-07-11.json"


class AuditError(ValueError):
    pass


def read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise AuditError(f"expected JSON object: {path}")
    return value


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    if not path.is_file():
        raise AuditError(f"missing file: {path}")
    return path


def as_ints(values: Any) -> list[int]:
    if not isinstance(values, list):
        raise AuditError("seed block must be a JSON list")
    result: list[int] = []
    for value in values:
        try:
            result.append(int(value))
        except (TypeError, ValueError) as exc:
            raise AuditError(f"invalid seed: {value!r}") from exc
    return result


def check(condition: bool, message: str, errors: list[str]) -> None:
    if not condition:
        errors.append(message)


def validate_active_micro_authority(
    supplied_path: Path,
    frozen_path: Path,
    frozen_binding: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    """Accept the frozen micro authority or its validated timeout-only v4 child.

    A path/hash comparison alone is insufficient for v4 because the timeout
    amendment necessarily has a new payload hash.  The v4 builder's full
    deterministic validator reconstructs the frozen v3 parent and rejects any
    scientific drift, stale execution-code binding, or payload tampering.
    """

    supplied = read(supplied_path)
    if supplied_path.resolve() == frozen_path.resolve() and sha(supplied_path) == sha(frozen_path):
        return supplied, "direct_frozen_micro"
    if supplied.get("schema") != "md_qd_swarm_t32_c2b_v4_timeout_slate_job_manifest_v1":
        raise AuditError("supplied active micro JobManifest is neither the frozen authority nor a v4 timeout amendment")
    try:
        from scripts import build_t32_c2b_v4_timeout_slate_job_manifest as v4_builder

        supplied = v4_builder.validate(supplied_path, deep=False)
    except (ImportError, OSError, KeyError, TypeError, ValueError) as exc:
        raise AuditError(f"supplied v4 active micro JobManifest failed deterministic validation: {exc}") from exc
    parent_binding = dict(supplied.get("parent_c2b_v3_manifest") or {})
    amendment = dict(supplied.get("timeout_execution_amendment") or {})
    if (
        resolve(str(parent_binding.get("path", ""))).resolve() != frozen_path.resolve()
        or str(parent_binding.get("sha256", "")).lower() != str(frozen_binding.get("sha256", "")).lower()
        or str(parent_binding.get("payload_sha256", "")).lower()
        != str(frozen_binding.get("payload_sha256", "")).lower()
        or amendment.get("scientific_parameters_changed") is not False
        or amendment.get("outcomes_inspected_before_amendment") is not False
    ):
        raise AuditError("supplied v4 active micro JobManifest is not an unchanged descendant of the frozen authority")
    return supplied, "validated_v4_timeout_descendant"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preregistration", default=str(DEFAULT_PREREGISTRATION))
    parser.add_argument(
        "--active-micro-job-manifest",
        default="",
        help=(
            "Optional current-authority manifest; it must be the exact frozen micro binding "
            "or a deterministically validated timeout-only v4 descendant."
        ),
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    preregistration_path = Path(args.preregistration).resolve()
    output = Path(args.output).resolve()
    preregistration = read(preregistration_path)
    errors: list[str] = []
    try:
        check(
            preregistration.get("schema") == "md_qd_swarm_t32_c2b_slate_confirmatory_preregistration_v2",
            "wrong preregistration schema",
            errors,
        )
        check(preregistration.get("mode") == "confirmatory", "study mode must be confirmatory", errors)
        check(
            preregistration.get("created_before_micro_outcome_read") is True,
            "registration must explicitly predate micro-outcome reading",
            errors,
        )
        frozen = dict(preregistration.get("frozen_against") or {})
        sources: dict[str, dict[str, Any]] = {}
        for name in ("machine_contract", "behavior_pressure_contract"):
            record = dict(frozen.get(name) or {})
            path = resolve(str(record.get("path", "")))
            check(str(record.get("sha256", "")).lower() == sha(path), f"stale {name} hash", errors)
            sources[name] = {"path": str(path), "sha256": sha(path)}
        registry_snapshot = dict(frozen.get("experiment_registry_snapshot") or {})
        registry_path = resolve(str(registry_snapshot.get("path", "")))
        check(
            registry_snapshot.get("role") == "provenance_snapshot_not_a_scientific_execution_binding",
            "registry snapshot must not be treated as a scientific execution binding",
            errors,
        )
        sources["experiment_registry_snapshot"] = {
            "path": str(registry_path),
            "sha256_at_preregistration": str(registry_snapshot.get("sha256", "")),
            "current_sha256": sha(registry_path),
        }
        micro_binding = dict(frozen.get("active_micro_job_manifest") or {})
        micro_path = resolve(str(micro_binding.get("path", "")))
        check(str(micro_binding.get("sha256", "")).lower() == sha(micro_path), "stale active micro JobManifest hash", errors)
        micro = read(micro_path)
        check(micro.get("schema") == micro_binding.get("schema"), "active micro JobManifest schema differs from binding", errors)
        check(micro.get("study_mode") == "micro", "active micro JobManifest is not a micro study", errors)
        check(str(micro.get("payload_sha256", "")).lower() == str(micro_binding.get("payload_sha256", "")).lower(), "active micro payload differs from binding", errors)
        active_micro = micro
        active_micro_path = micro_path
        active_micro_authority_mode = "direct_frozen_micro"
        if args.active_micro_job_manifest:
            active_micro_path = resolve(args.active_micro_job_manifest)
            active_micro, active_micro_authority_mode = validate_active_micro_authority(
                active_micro_path, micro_path, micro_binding
            )
        check(active_micro.get("study_mode") == "micro", "supplied active micro JobManifest is not a micro study", errors)
        micro_jobs = list(active_micro.get("jobs") or [])
        micro_manifest_seeds = sorted({int(dict(job).get("seed")) for job in micro_jobs})
        check(len(micro_jobs) == 8, "active micro JobManifest must contain exactly eight scenario jobs", errors)
        check(len(micro_manifest_seeds) == 4, "active micro JobManifest must contain exactly four base seeds", errors)

        freshness_binding = dict(frozen.get("c2_seed_freshness_audit") or {})
        freshness_path = resolve(str(freshness_binding.get("path", "")))
        check(str(freshness_binding.get("sha256", "")).lower() == sha(freshness_path), "stale C2 seed-freshness audit hash", errors)
        freshness = read(freshness_path)
        check(freshness.get("schema") == "md_qd_swarm_t32_c2_seed_freshness_audit_v1", "wrong C2 seed-freshness audit schema", errors)
        check(freshness.get("candidate_gate_status") == "pass_candidate_c2_seed_freshness", "confirmatory seed-freshness gate did not pass", errors)
        check(int(freshness.get("unreadable_json_count", -1)) == 0, "seed-freshness scan contains unreadable artifacts", errors)
        excluded_roots = {str(value).replace("\\", "/") for value in list(freshness.get("excluded_roots") or [])}
        check(micro_path.parent.relative_to(ROOT).as_posix() in excluded_roots, "seed-freshness audit did not explicitly exclude the active micro execution root", errors)
        sources["frozen_micro_job_manifest"] = {
            "path": str(micro_path),
            "sha256": sha(micro_path),
            "payload_sha256": micro.get("payload_sha256"),
        }
        sources["active_micro_job_manifest"] = {
            "path": str(active_micro_path),
            "sha256": sha(active_micro_path),
            "payload_sha256": active_micro.get("payload_sha256"),
            "authority_mode": active_micro_authority_mode,
        }
        sources["c2_seed_freshness_audit"] = {"path": str(freshness_path), "sha256": sha(freshness_path)}
        statistics_binding = dict(frozen.get("confirmatory_statistics_module") or {})
        statistics_path = resolve(str(statistics_binding.get("path", "")))
        check(str(statistics_binding.get("sha256", "")).lower() == sha(statistics_path), "stale confirmatory statistics module hash", errors)
        statistics_smoke_binding = dict(frozen.get("confirmatory_statistics_smoke") or {})
        statistics_smoke_path = resolve(str(statistics_smoke_binding.get("path", "")))
        check(str(statistics_smoke_binding.get("sha256", "")).lower() == sha(statistics_smoke_path), "stale confirmatory statistics smoke hash", errors)
        statistics_smoke = read(statistics_smoke_path)
        statistics_smoke_checks = dict(statistics_smoke.get("checks") or {})
        check(statistics_smoke.get("schema") == "md_qd_swarm_t32_c2b_confirmatory_statistics_smoke_v1", "wrong confirmatory statistics smoke schema", errors)
        check(statistics_smoke.get("passed") is True and statistics_smoke_checks and all(value is True for value in statistics_smoke_checks.values()), "confirmatory statistics smoke did not pass", errors)
        sources["confirmatory_statistics_module"] = {"path": str(statistics_path), "sha256": sha(statistics_path)}
        sources["confirmatory_statistics_smoke"] = {"path": str(statistics_smoke_path), "sha256": sha(statistics_smoke_path)}
        machine = read(Path(sources["machine_contract"]["path"]))
        behavior = read(Path(sources["behavior_pressure_contract"]["path"]))
        seeds = as_ints(preregistration.get("base_seed_block"))
        micro_seeds = as_ints(dict(preregistration.get("seed_disjointness") or {}).get("micro_base_seed_block"))
        inner_dev = as_ints(dict(dict(machine.get("split_contract") or {}).get("train_partition") or {}).get("inner_dev_seeds"))
        check(len(seeds) == 12, "confirmatory study requires exactly 12 base seeds", errors)
        check(len(set(seeds)) == len(seeds), "confirmatory seeds are not unique", errors)
        check(all(seed in set(inner_dev) for seed in seeds), "confirmatory seeds are outside train_innerdev32", errors)
        check(sorted(micro_seeds) == micro_manifest_seeds, "declared micro seed block differs from active JobManifest jobs", errors)
        check(not set(seeds).intersection(micro_seeds), "confirmatory seed block overlaps the micro study", errors)
        check(as_ints(freshness.get("candidate_seed_block")) == seeds, "freshness audit candidate block differs from preregistration", errors)
        cells = list(preregistration.get("required_scenario_cells") or [])
        check(set(cells) == {"G0T1", "G1T1"} and len(cells) == 2, "study must bind exactly G0T1/G1T1", errors)
        scenario_cells = dict(preregistration.get("scenario_cells") or {})
        registry = dict(behavior.get("combination_registry") or {})
        for cell in ("G0T1", "G1T1"):
            spec = dict(scenario_cells.get(cell) or {})
            check(as_ints(spec.get("base_seeds")) == seeds, f"{cell} does not preserve the shared frozen seed order", errors)
            combination = dict(registry.get(str(spec.get("combination_id", ""))) or {})
            check(combination.get("scenario_cell_id") == cell, f"{cell} combination is not bound to its scenario", errors)
            check(combination.get("profile_id") == spec.get("profile_id"), f"{cell} profile differs from behavior contract", errors)
        check(int(preregistration.get("jobs_per_scenario", -1)) == 12, "jobs_per_scenario must be 12", errors)
        check(int(preregistration.get("job_count", -1)) == 24, "job_count must be 24", errors)
        check(int(preregistration.get("live_action_row_count", -1)) == 96, "live_action_row_count must be 96", errors)
        check(
            list(preregistration.get("action_roles") or [])
            == ["forced_default_anchor", "f9_tempting_hard_negative", "f9_useful_peer", "mixed_opportunity_candidate"],
            "four-action slate is not frozen",
            errors,
        )
        check(preregistration.get("decision_context") == "runtime_retask", "C2b must use runtime_retask", errors)
        check(int(preregistration.get("decision_update_index", -1)) == 24, "C2b must use U24", errors)
        execution = dict(preregistration.get("execution_contract") or {})
        check(int(execution.get("maximum_parallel_isaac_processes", -1)) == 4, "parallelism must remain four", errors)
        check(int(execution.get("maximum_retries_per_row", -1)) == 1, "retry cap must remain one", errors)
        check(int(execution.get("outcome_horizon_updates", -1)) == 440, "outcome horizon must remain U440", errors)
        check(execution.get("early_stop_disabled") is True, "early stop must remain disabled", errors)
        check(execution.get("single_forced_decision_only") is True, "single forced decision must be required", errors)
        check("--t32-forced-all-decisions" in list(execution.get("forbidden_source_flags") or []), "forced-all-decisions must be forbidden", errors)
        primary = dict(preregistration.get("primary_estimand") or {})
        check(primary.get("outcome") == "confirmed_by_budget.U440", "primary outcome must be U440 confirmation", errors)
        check(primary.get("excludes") == ["f9_tempting_hard_negative"], "F9 hard negative must be excluded from headroom", errors)
        analysis = dict(preregistration.get("statistical_analysis") or {})
        check(
            analysis.get("implementation")
            == "method.t32_qd_rl.c2b_confirmatory_statistics.confirmatory_clustered_statistics",
            "confirmatory clustered-statistics implementation is not frozen",
            errors,
        )
        contract_gate = dict(dict(machine.get("gate_registry") or {}).get("G_C2B_SLATE_CONFIRMATORY") or {})
        for key in (
            "minimum_seeds_per_scenario",
            "minimum_positive_seed_fraction",
            "minimum_median_best_executed_useful_delta_confirmed_u440",
            "minimum_mean_best_executed_useful_delta_confirmed_u440",
        ):
            check(analysis.get(key) == contract_gate.get(key), f"analysis threshold {key} differs from frozen machine gate", errors)
        bootstrap = dict(analysis.get("cluster_bootstrap") or {})
        check(bootstrap.get("samples") == 10000, "bootstrap sample count must be 10000", errors)
        check(bootstrap.get("confidence_level") == 0.95, "bootstrap confidence level must be 0.95", errors)
        correction = dict(analysis.get("multiple_comparison") or {})
        check(correction.get("procedure") == "Holm", "scenario family must use Holm correction", errors)
        check(correction.get("test") == "one_sided_exact_sign_flip_mean_delta_gt_zero", "primary directional test must be frozen", errors)
        check(
            dict(preregistration.get("candidate_and_replay_contract") or {}).get("snapshot_clone") is False,
            "matched replay must not be relabeled as a snapshot clone",
            errors,
        )
    except (AuditError, KeyError, TypeError, ValueError) as exc:
        errors.append(str(exc))
    artifact = {
        "schema": "md_qd_swarm_t32_c2b_confirmatory_preregistration_audit_v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "preregistration": str(preregistration_path),
        "preregistration_sha256": sha(preregistration_path),
        "frozen_sources": sources if "sources" in locals() else {},
        "check_count": 57,
        "errors": errors,
        "gate_status": "pass_c2b_confirmatory_preregistration" if not errors else "fail_c2b_confirmatory_preregistration",
        "execution_permission": False,
        "claim_boundary": "This audit freezes a future confirmatory study before micro-outcome interpretation. It does not report micro performance, authorize execution, or unlock C3/C4.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"gate_status": artifact["gate_status"], "error_count": len(errors)}, sort_keys=True))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
