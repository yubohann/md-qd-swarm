"""Audit F1-F9 layers, profile composition and non-orthogonality evidence."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
import math
from pathlib import Path
import statistics
import sys
from types import ModuleType
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl.experiment_protocol import (  # noqa: E402
    DEFAULT_BEHAVIOR_PRESSURE_CONTRACT_PATH,
    DEFAULT_CONTRACT_PATH,
    load_t32_behavior_pressure_contract,
    load_t32_machine_contract,
)


PLAN_DIR = ROOT / "T32_SPLIT_PLANS_2026-07-07"
DEFAULT_OUTPUT = PLAN_DIR / "BEHAVIOR_PRESSURE_CONTRACT_AUDIT.json"
GENERATOR_PATH = ROOT / "scripts" / "generate_s4_s5_city_target_density_manifolds.py"
STATIC_RUNNER_PATH = ROOT / "scripts" / "run_t32_plan02_v3_profile_static_sanity.py"


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def _resolve(path_text: str | Path) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else ROOT / path


def _load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _pearson(lhs: list[float], rhs: list[float]) -> float | None:
    if len(lhs) != len(rhs) or len(lhs) < 2:
        return None
    lhs_mean = statistics.fmean(lhs)
    rhs_mean = statistics.fmean(rhs)
    lhs_delta = [value - lhs_mean for value in lhs]
    rhs_delta = [value - rhs_mean for value in rhs]
    denominator = math.sqrt(
        sum(value * value for value in lhs_delta) * sum(value * value for value in rhs_delta)
    )
    if denominator <= 1.0e-15:
        return None
    return float(sum(a * b for a, b in zip(lhs_delta, rhs_delta)) / denominator)


def _default_manifest_indices(machine_contract: dict[str, Any]) -> list[Path]:
    summary_text = str(
        (machine_contract.get("artifacts") or {}).get("latest_profile_static_summary") or ""
    )
    summary_path = _resolve(summary_text)
    if not summary_path.is_file():
        return []
    summary = _read_json(summary_path)
    paths: list[Path] = []
    for report in summary.get("profile_reports") or []:
        path_text = str((report or {}).get("manifest_index") or "")
        if path_text:
            path = _resolve(path_text)
            if path.is_file() and path not in paths:
                paths.append(path)
    return paths


def _correlation_report(
    manifest_indices: list[Path],
    pressure_contract: dict[str, Any],
) -> dict[str, Any]:
    axes = pressure_contract["axes"]
    score_keys = {
        axis_id: str(axis.get("proposal_score_key") or f"{axis['generator_key']}_score")
        for axis_id, axis in axes.items()
    }
    rows: list[dict[str, float]] = []
    source_rows: dict[str, int] = {}
    for manifest_path in manifest_indices:
        before = len(rows)
        payload = _read_json(manifest_path)
        for layout in payload.get("manifests") or []:
            metrics = (layout or {}).get("metrics") or {}
            for target in metrics.get("nearest_challenge_target_stats_no_xyz") or []:
                scores = (target or {}).get("challenge_family_scores_no_xyz") or {}
                if all(key in scores for key in score_keys.values()):
                    rows.append(
                        {axis_id: float(scores[key]) for axis_id, key in score_keys.items()}
                    )
        source_rows[str(manifest_path)] = len(rows) - before

    matrix: dict[str, dict[str, float | None]] = {}
    high_pairs: list[dict[str, Any]] = []
    threshold = float(
        (pressure_contract.get("independence_audit_contract") or {}).get(
            "high_absolute_correlation_threshold", 0.8
        )
    )
    axis_ids = list(axes)
    for lhs_index, lhs_id in enumerate(axis_ids):
        matrix[lhs_id] = {}
        lhs_values = [row[lhs_id] for row in rows]
        for rhs_id in axis_ids:
            value = _pearson(lhs_values, [row[rhs_id] for row in rows])
            matrix[lhs_id][rhs_id] = None if value is None else round(value, 6)
        for rhs_id in axis_ids[lhs_index + 1 :]:
            value = matrix[lhs_id][rhs_id]
            if value is not None and abs(value) >= threshold:
                high_pairs.append(
                    {
                        "lhs": lhs_id,
                        "rhs": rhs_id,
                        "pearson": value,
                        "absolute_threshold": threshold,
                    }
                )

    structural_dependencies = [
        {"axis": axis_id, "derived_from_axes": list(axis.get("derived_from_axes") or [])}
        for axis_id, axis in axes.items()
        if axis.get("derived_from_axes")
    ]
    minimum_rows = int(
        (pressure_contract.get("independence_audit_contract") or {}).get(
            "minimum_rows_for_empirical_correlation", 32
        )
    )
    return {
        "manifest_indices": [str(path) for path in manifest_indices],
        "source_row_counts": source_rows,
        "row_count": len(rows),
        "minimum_rows": minimum_rows,
        "enough_rows_for_diagnostic_correlation": len(rows) >= minimum_rows,
        "score_keys": score_keys,
        "pearson_matrix": matrix,
        "high_absolute_correlation_pairs": high_pairs,
        "structural_dependencies": structural_dependencies,
        "empirical_independence_established": False,
        "orthogonality_claim_allowed": False,
        "interpretation": (
            "High correlation and structural derivation are reported, not treated as audit failures. "
            "The axes are intentionally related pressure proxies and cannot be claimed orthogonal."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-index", action="append", default=[])
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--no-fail", action="store_true")
    args = parser.parse_args()

    checks: list[dict[str, Any]] = []

    def check(check_id: str, passed: bool, evidence: Any, *, severity: str = "error") -> None:
        checks.append(
            {
                "id": check_id,
                "passed": bool(passed),
                "severity": severity,
                "evidence": evidence,
            }
        )

    try:
        pressure = load_t32_behavior_pressure_contract(DEFAULT_BEHAVIOR_PRESSURE_CONTRACT_PATH)
        check("BP01_PRESSURE_CONTRACT_VALID", True, pressure["_contract_path"])
    except Exception as exc:
        pressure = {}
        check("BP01_PRESSURE_CONTRACT_VALID", False, repr(exc))
    try:
        machine = load_t32_machine_contract(DEFAULT_CONTRACT_PATH)
        check("BP02_MACHINE_CONTRACT_VALID", True, machine["_contract_path"])
    except Exception as exc:
        machine = {}
        check("BP02_MACHINE_CONTRACT_VALID", False, repr(exc))

    authority_path = _resolve(str((machine.get("authority") or {}).get("behavior_pressure_contract") or ""))
    profile_path = _resolve(
        str((machine.get("profile_contract") or {}).get("behavior_pressure_contract") or "")
    )
    check(
        "BP03_MACHINE_REFERENCES_PRESSURE_CONTRACT",
        authority_path.resolve() == DEFAULT_BEHAVIOR_PRESSURE_CONTRACT_PATH.resolve()
        and profile_path.resolve() == DEFAULT_BEHAVIOR_PRESSURE_CONTRACT_PATH.resolve(),
        {"authority": str(authority_path), "profile_contract": str(profile_path)},
    )

    generator = _load_module("_t32_pressure_generator_audit", GENERATOR_PATH)
    static_runner = _load_module("_t32_pressure_static_runner_audit", STATIC_RUNNER_PATH)
    registered_profiles = (pressure.get("generator_profiles") or {})
    generator_profiles = getattr(generator, "SELECTED_COMPOSITE_PROFILE_CONFIGS", {})
    check(
        "BP04_GENERATOR_PROFILE_IDS_MATCH",
        set(generator_profiles) == set(registered_profiles),
        {"generator": sorted(generator_profiles), "contract": sorted(registered_profiles)},
    )
    axes = pressure.get("axes") or {}
    combinations = pressure.get("combination_registry") or {}
    for profile_id, registered in registered_profiles.items():
        actual = generator_profiles.get(profile_id) or {}
        expected_selected = [
            str(axes[axis_id]["generator_key"])
            for axis_id in (registered.get("static_selection_axes") or [])
        ]
        expected_diagnostic = [
            str(axes[axis_id]["generator_key"])
            for axis_id in (registered.get("diagnostic_axes") or [])
        ]
        combination = combinations.get(registered.get("combination_id")) or {}
        check(
            f"BP05_PROFILE_COMPOSITION_{profile_id}",
            list(actual.get("selected_components") or []) == expected_selected
            and list(actual.get("diagnostic_components") or []) == expected_diagnostic
            and list(actual.get("runtime_intervention_axes") or [])
            == list(registered.get("runtime_intervention_axes") or [])
            and list(actual.get("proposal_axes") or []) == list(registered.get("proposal_axes") or [])
            and list(actual.get("hypothesis_axes") or [])
            == list(combination.get("hypothesis_axes") or registered.get("static_selection_axes") or [])
            and bool(actual.get("actoroff_micro_probe_allowed"))
            == bool(combination.get("actoroff_micro_probe_allowed", False)),
            {
                "selected": actual.get("selected_components"),
                "diagnostic": actual.get("diagnostic_components"),
                "runtime": actual.get("runtime_intervention_axes"),
                "proposal": actual.get("proposal_axes"),
                "hypothesis": actual.get("hypothesis_axes"),
                "actoroff_micro_probe_allowed": actual.get("actoroff_micro_probe_allowed"),
            },
        )
    selected_components = {
        value
        for profile in generator_profiles.values()
        for value in (profile.get("selected_components") or [])
    }
    proposal_generator_keys = {str(axes[axis_id]["generator_key"]) for axis_id in ("f7", "f8", "f9")}
    check(
        "BP06_PROPOSALS_NOT_GENERATOR_SELECTED",
        not (selected_components & proposal_generator_keys),
        sorted(selected_components & proposal_generator_keys),
    )
    frozen_id = str((combinations.get("frozen_v2b_control") or {}).get("profile_id"))
    check(
        "BP07_FROZEN_V2B_UNCHANGED",
        str(getattr(generator, "DEFAULT_SELECTED_COMPOSITE_PROFILE", "")) == frozen_id
        and list((generator_profiles.get(frozen_id) or {}).get("selected_components") or [])
        == ["f1_altitude_decoupled", "f3_far_sector_tail", "f6_decoy_coverage"],
        generator_profiles.get(frozen_id),
    )
    check(
        "BP08_STATIC_DEFAULTS_MATCH",
        tuple(getattr(static_runner, "DEFAULT_PROFILES", ()))
        == tuple(pressure.get("static_holdout_default_profile_ids") or []),
        list(getattr(static_runner, "DEFAULT_PROFILES", ())),
    )
    static_specs = getattr(static_runner, "PROFILE_SPECS", {})
    legacy_ids = {
        profile_id
        for profile_id, registered in registered_profiles.items()
        if "legacy_calibration" in str(registered.get("profile_role"))
    }
    check(
        "BP09_V3_ALIASES_CANNOT_UNLOCK",
        all(getattr(static_specs.get(profile_id), "profile_role", None) == "legacy_calibration" for profile_id in legacy_ids),
        sorted(legacy_ids),
    )
    static_source = STATIC_RUNNER_PATH.read_text(encoding="utf-8-sig")
    check(
        "BP10_STATIC_PROXY_NOT_RUNTIME_MECHANISM",
        "runtime_pressure_score" not in static_source
        and '"static_proxy_scores_are_mechanism_evidence": False' in static_source
        and "runtime_correlate_proxy_score" in static_source,
        "static runner score field names",
    )
    generator_source = GENERATOR_PATH.read_text(encoding="utf-8-sig")
    active_sources = generator_source + "\n" + static_source
    forbidden = list((pressure.get("claim_contract") or {}).get("forbidden_claim_fragments") or [])
    affirmative_hits = [fragment for fragment in forbidden if fragment.lower() in active_sources.lower()]
    check("BP11_NO_ORTHOGONAL_FAMILY_CLAIM", not affirmative_hits, affirmative_hits)
    check(
        "BP12_RUNTIME_AXES_REQUIRE_RUNTIME_EVIDENCE",
        all(bool((axes.get(axis_id) or {}).get("mechanism_claim_requires_runtime")) for axis_id in ("f4", "f5", "f6")),
        {axis_id: (axes.get(axis_id) or {}).get("implementation_status") for axis_id in ("f4", "f5", "f6")},
    )
    f2_status = str((axes.get("f2") or {}).get("implementation_status") or "")
    check(
        "BP13_F2_SOURCE_PATH_FIXED_FRESH_SUPPORT_PENDING",
        "source_path_fixed" in f2_status
        and "fresh_support_pending" in f2_status
        and 'visibility_context["enable_family_diagnostic_scores"]' in generator_source
        and 'ACTIVE_SELECTED_COMPOSITE_PROFILE).startswith("v4_")' in generator_source,
        {
            "contract_status": f2_status,
            "historical_20260711b_support": "zero",
            "claim_boundary": "source fix is not fresh-seed evidence or an opening-aware contribution",
        },
    )

    manifest_indices = [_resolve(value) for value in args.manifest_index]
    if not manifest_indices:
        manifest_indices = _default_manifest_indices(machine)
    correlation = _correlation_report(manifest_indices, pressure) if pressure else {}
    check(
        "BP14_CORRELATION_DIAGNOSTIC_AVAILABLE",
        bool(correlation.get("enough_rows_for_diagnostic_correlation")),
        {"row_count": correlation.get("row_count"), "minimum_rows": correlation.get("minimum_rows")},
        severity="warning",
    )
    check(
        "BP15_INDEPENDENCE_NOT_PREASSUMED",
        correlation.get("empirical_independence_established") is False
        and correlation.get("orthogonality_claim_allowed") is False,
        "correlation report claim boundary",
    )
    check(
        "BP16_ONLY_T1_SCENARIO_CELLS_ALLOW_BOUNDED_ACTOROFF_MICRO_PROBE",
        not bool((combinations.get("qd_hypothesis") or {}).get("actoroff_micro_probe_allowed"))
        and bool((combinations.get("rl_hypothesis") or {}).get("actoroff_micro_probe_allowed"))
        and bool((combinations.get("hybrid_hypothesis") or {}).get("actoroff_micro_probe_allowed"))
        and not bool(
            (combinations.get("frozen_v2b_control") or {}).get("actoroff_micro_probe_allowed")
        )
        and "at-most-8-row train-side actor-off micro probe" in static_source
        and "runtime-readiness hashes" in static_source,
        "Only Scenario T1 cells G0T1/G1T1 may enter bounded actor-off micro probes; G1T0 is reserved for descriptor causality and runtime axes remain readiness-bound and evidence-pending",
    )
    candidate_builder_source = (
        ROOT / "scripts" / "build_t32_candidate_action_dataset.py"
    ).read_text(encoding="utf-8-sig")
    live_runner_source = (
        ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"
    ).read_text(encoding="utf-8-sig")
    check(
        "BP17_F9_POST_BUILD_DETECTOR_VERSIONED_AND_HASH_INVARIANT",
        "def _annotate_f9_public_state_ambiguity_pairs" in candidate_builder_source
        and "F9_PUBLIC_STATE_DETECTOR_VERSION" in candidate_builder_source
        and "f9_candidate_membership_changed" in live_runner_source
        and "f9_actor_feature_included" in live_runner_source
        and "f9_annotation_sha256" in live_runner_source
        and str((axes.get("f9") or {}).get("post_build_detector_version"))
        == "f9_public_state_ambiguity_pair_detector_v2"
        and not bool((axes.get("f9") or {}).get("candidate_membership_changed", True))
        and not bool((axes.get("f9") or {}).get("actor_feature_included", True)),
        "F9 post-build public-state detector and annotation hash exist; matched-replay oracle and causal evidence remain pending",
    )

    error_count = sum(1 for item in checks if not item["passed"] and item["severity"] == "error")
    warning_count = sum(1 for item in checks if not item["passed"] and item["severity"] == "warning")
    report = {
        "schema": "md_qd_swarm_t32_behavior_pressure_contract_audit_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "behavior_pressure_contract_sha256": pressure.get("_contract_sha256"),
        "machine_contract_sha256": machine.get("_contract_sha256"),
        "check_count": len(checks),
        "error_count": error_count,
        "warning_count": warning_count,
        "passed": error_count == 0,
        "checks": checks,
        "correlation_and_independence_diagnostic": correlation,
        "claim_boundary": [
            "A passing audit means composition and claim boundaries are consistent.",
            "It does not mean F1-F9 are independent, orthogonal, realistic, or causally validated.",
            "F4-F6 mechanism claims require runtime interventions/telemetry; F7-F8 remain proposals.",
            "F9 post-build public-state ambiguity-pair detection is implemented as an oracle-sampling stratum; it does not alter membership or Actor features, and matched-replay oracle/causal validation remain pending.",
            "The F2 diagnostic source path is fixed, while historical 20260711b support remains zero and fresh evidence is pending.",
        ],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "check_count": len(checks),
                "error_count": error_count,
                "warning_count": warning_count,
                "correlation_row_count": correlation.get("row_count"),
                "high_correlation_pair_count": len(
                    correlation.get("high_absolute_correlation_pairs") or []
                ),
                "passed": report["passed"],
            },
            indent=2,
        )
    )
    return 0 if error_count == 0 or args.no_fail else 1


if __name__ == "__main__":
    raise SystemExit(main())
