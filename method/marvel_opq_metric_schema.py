"""Frozen metric schema for MARVEL O/P/Q gates.

This module separates official MARVEL metrics, OPQ behavior descriptors,
proxy-only safety/communication diagnostics, robust archive fields, and
paper-table eligibility rules.  It is deliberately static and import-light so
Phase -1 can freeze the contract without starting MARVEL workers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from method.marvel_descriptor_grounding import DESCRIPTOR_NAMES
from method.marvel_official_contract import OFFICIAL_DESCRIPTOR_NAMES, OFFICIAL_NATIVE_METRIC_KEYS


SCHEMA = "md_qd_swarm_marvel_opq_metric_schema_v1"


@dataclass(frozen=True)
class MetricField:
    name: str
    role: str
    source: str
    higher_is_better: bool | None
    paper_main_table_eligible: bool
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


OFFICIAL_PRIMARY_FIELDS = (
    MetricField(
        "explored_rate",
        "official_primary",
        "official TestWorker perf_metrics",
        True,
        True,
        "Main no-degrade exploration metric.",
    ),
    MetricField(
        "success_rate",
        "official_primary",
        "official TestWorker perf_metrics",
        True,
        True,
        "Use as boolean per episode and mean over maps/seeds.",
    ),
    MetricField(
        "travel_dist",
        "official_primary",
        "official TestWorker perf_metrics",
        False,
        True,
        "Report with exploration; shorter travel alone is not a success claim.",
    ),
    MetricField(
        "dist_to_0_90",
        "official_primary",
        "official TestWorker perf_metrics",
        False,
        True,
        "Distance required to reach 90 percent explored when available.",
    ),
    MetricField(
        "overlap_ratio_mean",
        "official_primary",
        "derived from official overlap_ratio_history",
        False,
        True,
        "Duplicate/overlap coverage metric.",
    ),
    MetricField(
        "makespan_steps",
        "official_primary",
        "derived from official length_history",
        False,
        True,
        "Episode length proxy; compare only under same stopping contract.",
    ),
)

PROXY_DIAGNOSTIC_FIELDS = (
    MetricField(
        "collision_proxy_count",
        "proxy_diagnostic",
        "waypoint conflict or instrumented local diagnostics",
        False,
        False,
        "Not an official safety proof unless official instrumentation exposes it.",
    ),
    MetricField(
        "safety_correction_rate",
        "proxy_diagnostic",
        "executor or replay safety-correction log",
        False,
        False,
        "Useful for failure analysis; cannot replace official no-degrade metrics.",
    ),
    MetricField(
        "communication_connected_fraction",
        "proxy_diagnostic",
        "pairwise-distance communication graph proxy",
        True,
        False,
        "Proxy until official environment exposes communication metrics.",
    ),
    MetricField(
        "communication_components_mean",
        "proxy_diagnostic",
        "pairwise-distance communication graph proxy",
        False,
        False,
        "Proxy diagnostic; report separately from official main table.",
    ),
    MetricField(
        "min_pairwise_distance_mean",
        "proxy_diagnostic",
        "final or stepwise robot-location proxy",
        None,
        False,
        "Diagnostic for compactness/spacing, not a native official metric.",
    ),
)

DESCRIPTOR_LANDING_FIELDS = (
    MetricField(
        "landing_l2",
        "descriptor_landing",
        "desc_prime versus realized_descriptor_episode",
        False,
        True,
        "Only eligible after G0 accepts the descriptor dimensions.",
    ),
    MetricField(
        "landing_error_by_dimension",
        "descriptor_landing",
        "desc_prime versus realized_descriptor_episode",
        False,
        True,
        "Report by descriptor axis and split.",
    ),
    MetricField(
        "target_realized_correlation",
        "descriptor_landing",
        "paired target and realized descriptors",
        True,
        True,
        "Report by split, axis, and descriptor OOD status.",
    ),
)

ROBUST_ARCHIVE_FIELDS = (
    MetricField(
        "corrected_cells",
        "robust_archive",
        "repeated official/raw reeval corrected archive",
        True,
        True,
        "Single-eval cells are search diagnostics only.",
    ),
    MetricField(
        "corrected_qd_score",
        "robust_archive",
        "repeated official/raw reeval corrected archive",
        True,
        True,
        "Must be paired with cell stability and uncertainty.",
    ),
    MetricField(
        "robust_qd_score",
        "robust_archive",
        "quality minus uncertainty/safety penalties",
        True,
        True,
        "Penalty weights must be frozen before paper-scale evaluation.",
    ),
    MetricField(
        "cell_stability",
        "robust_archive",
        "repeated reeval survival rate",
        True,
        True,
        "Required if archive noise is non-negligible.",
    ),
    MetricField(
        "descriptor_std",
        "robust_archive",
        "repeated reeval descriptor variance",
        False,
        True,
        "Used to distinguish robust repertoire from single-eval artifacts.",
    ),
)

BASELINE_GROUPS = {
    "weak": ("random", "sobol", "local_bridge_diagnostic"),
    "strong": (
        "official_checkpoint",
        "map_elites",
        "cma_me",
        "cma_mega",
        "omg_mega",
        "pga_me",
        "dcrl",
        "dcg_map_elites",
        "qdac_style",
        "nsga2",
        "sa_rvea",
        "age_moea2",
    ),
    "descriptor_conditioned_allowed": ("dcrl", "dcg_map_elites", "qdac_style"),
}

PAPER_TABLE_RULES = {
    "formal_seeds_min": 10,
    "raw_reeval_repeats_min": 3,
    "raw_reeval_repeats_target": 5,
    "official_test_maps_target": 100,
    "weak_gate_seeds": (7, 11, 19),
    "strong_gate_seeds_min": 5,
    "single_eval_archive_allowed_in_main_table": False,
    "proxy_metrics_allowed_as_main_safety_claim": False,
    "local_evaluator_allowed_as_official_claim": False,
    "rotation_robustness_main_table_replacement_allowed": False,
}

ROUTE_GATE_RULES = {
    "G0_descriptor_grounding": (
        "at least 3/4 behavior descriptor axes accepted",
        "candidate_descriptor_features predict descriptor direction better than random",
        "neutral_desc inside feasible envelope",
        "OOD descriptor targets blocked from first OPQ training",
    ),
    "Gate0_official_alignment": (
        "official checkpoint, maps_test, and TestWorker located",
        "official rollout metrics stable when authorized and run",
        "random/sobol do not receive desc_prime or OPQ actor internals",
        "baseline leakage audit ok",
    ),
    "lite_interface": (
        "O/P/Q-lite classes exist",
        "invalid action mask remains hard",
        "neutral/zero descriptor retains official-like behavior",
        "torch tensor smoke passes before training",
    ),
    "paper_scale": (
        "formal seeds >= 10",
        "raw/repeated reeval >= 3",
        "official maps_test reported without cherry-picking",
        "paired statistics and morphology failure grouping reported",
    ),
}


def build_metric_schema() -> dict[str, Any]:
    fields = (
        list(OFFICIAL_PRIMARY_FIELDS)
        + list(PROXY_DIAGNOSTIC_FIELDS)
        + list(DESCRIPTOR_LANDING_FIELDS)
        + list(ROBUST_ARCHIVE_FIELDS)
    )
    return {
        "schema": SCHEMA,
        "status": {
            "experiments_running": False,
            "training_started": False,
            "official_rollouts_started": False,
            "official_scaleup_allowed": False,
            "b80_b120_b160_allowed": False,
            "paper_claim_allowed": False,
        },
        "official_native_metric_keys": list(OFFICIAL_NATIVE_METRIC_KEYS),
        "official_archive_descriptor_axes": list(OFFICIAL_DESCRIPTOR_NAMES),
        "opq_behavior_descriptor_axes": list(DESCRIPTOR_NAMES),
        "fields": [field.to_dict() for field in fields],
        "official_primary_fields": [field.name for field in OFFICIAL_PRIMARY_FIELDS],
        "proxy_diagnostic_fields": [field.name for field in PROXY_DIAGNOSTIC_FIELDS],
        "descriptor_landing_fields": [field.name for field in DESCRIPTOR_LANDING_FIELDS],
        "robust_archive_fields": [field.name for field in ROBUST_ARCHIVE_FIELDS],
        "baseline_groups": BASELINE_GROUPS,
        "paper_table_rules": PAPER_TABLE_RULES,
        "route_gate_rules": ROUTE_GATE_RULES,
        "claim_boundaries": [
            "Official TestWorker metrics are the main evaluator.",
            "OPQ behavior descriptors require G0 grounding before training or paper claims.",
            "Collision and communication remain proxy diagnostics unless official instrumentation exposes native fields.",
            "3/5 seed results are gate evidence only, never paper main-table evidence.",
            "Single-eval archive results are search diagnostics and must be corrected by repeated/raw reeval.",
            "Weak baselines cannot read desc_prime or OPQ actor internals.",
        ],
    }


def validate_metric_schema(schema: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if schema.get("schema") != SCHEMA:
        errors.append("schema_id_mismatch")
    fields = schema.get("fields", [])
    names = [str(field.get("name")) for field in fields if isinstance(field, dict)]
    if len(names) != len(set(names)):
        errors.append("duplicate_metric_field_names")
    for required in ("explored_rate", "success_rate", "travel_dist", "landing_l2", "corrected_qd_score"):
        if required not in names:
            errors.append(f"missing_required_field:{required}")
    rules = schema.get("paper_table_rules", {})
    if int(rules.get("formal_seeds_min", 0)) < 10:
        errors.append("formal_seeds_min_below_10")
    if bool(rules.get("single_eval_archive_allowed_in_main_table", True)):
        errors.append("single_eval_archive_not_blocked")
    if bool(rules.get("proxy_metrics_allowed_as_main_safety_claim", True)):
        errors.append("proxy_safety_claim_not_blocked")
    weak = set(schema.get("baseline_groups", {}).get("weak", ()))
    conditioned = set(schema.get("baseline_groups", {}).get("descriptor_conditioned_allowed", ()))
    if weak & conditioned:
        errors.append("weak_baseline_descriptor_conditioning_overlap")
    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "field_count": len(fields),
        "official_primary_count": len(schema.get("official_primary_fields", [])),
        "proxy_diagnostic_count": len(schema.get("proxy_diagnostic_fields", [])),
    }
