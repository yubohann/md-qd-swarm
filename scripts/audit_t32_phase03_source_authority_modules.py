"""Static H0 audit for Phase03 high-level authority modules.

This script answers a different question from
audit_t32_phase03_authority_contract.py.  The row audit classifies completed
rows.  This source audit scans the live runner/formal wrapper sources and lists
which modules can still control route-start, runtime retask, or post-confirm
continuation.  It is read-only and does not launch Isaac.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCES = [
    ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py",
    ROOT / "scripts" / "run_s4_s5_e9_live_cf2x_formal_matrix.py",
    ROOT / "scripts" / "run_t32_phase03_candidate_actor_contract.ps1",
    ROOT / "scripts" / "run_t32_phase03_accepted_contract.ps1",
]


@dataclass(frozen=True)
class AuthorityModule:
    module_name: str
    flags_or_patterns: tuple[str, ...]
    can_modify_initial_assignment: bool = False
    can_modify_runtime_retask: bool = False
    can_modify_post_confirm_assignment: bool = False
    uses_hidden_target_coordinates: bool = False
    should_be_candidate_generator: bool = True
    should_be_fallback: bool = False
    should_be_baseline: bool = False
    allowed_in_proposed_rl_on_final_decision: bool = False
    note: str = ""


MODULES: tuple[AuthorityModule, ...] = (
    AuthorityModule(
        "initial_public_cell_indices",
        ("initial_public_cell_indices",),
        can_modify_initial_assignment=True,
        note="Base initial assignment path; must become actor-off default/candidate source.",
    ),
    AuthorityModule(
        "proposed_neutral_public_sweep_base",
        ("--enable-proposed-neutral-public-sweep-base", "enable_proposed_neutral_public_sweep_base"),
        can_modify_initial_assignment=True,
        note="Neutral sweep can become continue/route-continuity candidates, not final authority.",
    ),
    AuthorityModule(
        "descriptor_route_coupling",
        ("descriptor_route_coupling",),
        can_modify_initial_assignment=True,
        can_modify_runtime_retask=True,
        note="Descriptor should condition actor choice, not directly rewrite route segments.",
    ),
    AuthorityModule(
        "descriptor_utility_route_bias",
        ("--enable-descriptor-utility-route-bias", "descriptor_utility_route_bias"),
        can_modify_initial_assignment=True,
    ),
    AuthorityModule(
        "descriptor_sector_route_balance",
        ("--enable-descriptor-sector-route-balance", "descriptor_sector_route_balance"),
        can_modify_initial_assignment=True,
    ),
    AuthorityModule(
        "actor_frontier_route_starts",
        ("--enable-actor-frontier-route-starts", "actor_frontier_route_starts"),
        can_modify_initial_assignment=True,
        note="Old route-start actor path; final path must use candidate-action selector telemetry.",
    ),
    AuthorityModule(
        "t32_descriptor_cell_ranker_route_starts",
        ("--enable-t32-descriptor-cell-ranker-route-starts", "t32_descriptor_cell_ranker_route_starts"),
        can_modify_initial_assignment=True,
        note="Diagnostic/teacher/candidate generator only.",
    ),
    AuthorityModule(
        "t32_descriptor_override_ranker_route_starts",
        ("--enable-t32-descriptor-override-ranker-route-starts", "t32_descriptor_override_ranker_route_starts"),
        can_modify_initial_assignment=True,
        note="Diagnostic/teacher/candidate generator only; prior live run collapsed to fixed template.",
    ),
    AuthorityModule(
        "t32_candidate_action_actor_route_starts",
        ("--enable-t32-candidate-action-actor-route-starts", "t32_candidate_action_actor_route_starts"),
        can_modify_initial_assignment=True,
        should_be_candidate_generator=False,
        allowed_in_proposed_rl_on_final_decision=True,
        note="New Phase03 final selector: actor-off and actor-on share one candidate pool; heuristics/rankers are candidate sources only.",
    ),
    AuthorityModule(
        "dynamic_public_route_reseed",
        (
            "--enable-dynamic-public-route-reseed",
            "--enable-dynamic-reseed-for-descriptor-ablations",
            "enable_dynamic_public_route_reseed",
        ),
        can_modify_runtime_retask=True,
    ),
    AuthorityModule(
        "distance_aware_public_route_timeout",
        ("--enable-distance-aware-public-route-timeout", "distance_aware_public_route_timeout"),
        can_modify_runtime_retask=True,
        note="Timeout can end/redirect a route; final contract must expose it as continue/retask candidates or safety fallback.",
    ),
    AuthorityModule(
        "descriptor_workload_segment_retasking",
        ("--enable-descriptor-workload-segment-retasking", "enable_descriptor_workload_segment_retasking"),
        can_modify_runtime_retask=True,
    ),
    AuthorityModule(
        "dynamic_route_frontier_debt",
        ("--enable-dynamic-route-frontier-debt", "dynamic_route_frontier_debt"),
        can_modify_runtime_retask=True,
    ),
    AuthorityModule(
        "dynamic_route_semantic_volume_debt",
        ("--enable-dynamic-route-semantic-volume-debt", "dynamic_route_semantic_volume_debt"),
        can_modify_runtime_retask=True,
    ),
    AuthorityModule(
        "dynamic_route_coverage_retention_authority",
        ("--enable-dynamic-route-coverage-retention-authority", "coverage_retention_authority"),
        can_modify_runtime_retask=True,
    ),
    AuthorityModule(
        "dynamic_route_coverage_floor_guard",
        ("--enable-dynamic-route-coverage-floor-guard", "coverage_floor_guard"),
        can_modify_runtime_retask=True,
        should_be_fallback=True,
        note="Guard/protection can block retask decisions and must be logged as fallback, not hidden final authority.",
    ),
    AuthorityModule(
        "dynamic_route_coverage_retention_telemetry",
        ("--enable-dynamic-route-coverage-retention-telemetry", "coverage_retention_telemetry"),
        should_be_candidate_generator=False,
        note="Telemetry only; registered so H0 does not confuse it with untracked authority.",
    ),
    AuthorityModule(
        "dynamic_route_coverage_retention_tail_queue",
        ("--enable-dynamic-route-coverage-retention-tail-queue", "coverage_retention_tail_queue"),
        can_modify_runtime_retask=True,
    ),
    AuthorityModule(
        "dynamic_route_high_over_low_revisit_authority",
        ("--enable-dynamic-route-high-over-low-revisit-authority", "high_over_low_revisit_authority"),
        can_modify_runtime_retask=True,
    ),
    AuthorityModule(
        "dynamic_route_high_over_low_descent_hold",
        ("--enable-dynamic-route-high-over-low-descent-hold", "high_over_low_descent_hold"),
        can_modify_runtime_retask=True,
        should_be_fallback=True,
        note="Hold/protection can flatten actor retask; must be counted as fallback/guard intervention.",
    ),
    AuthorityModule(
        "dynamic_route_high_over_low_revisit_telemetry",
        ("--enable-dynamic-route-high-over-low-revisit-telemetry", "high_over_low_revisit_telemetry"),
        should_be_candidate_generator=False,
        note="Telemetry only.",
    ),
    AuthorityModule(
        "dynamic_route_low_layer_sampled_viewpoint_repair",
        ("--enable-dynamic-route-low-layer-sampled-viewpoint-repair", "low_layer_sampled_viewpoint_repair"),
        can_modify_runtime_retask=True,
    ),
    AuthorityModule(
        "dynamic_route_persistence_floor_soft_lateral_reseed",
        ("--enable-dynamic-route-persistence-floor-soft-lateral-reseed", "persistence_floor_soft_lateral_reseed"),
        can_modify_runtime_retask=True,
    ),
    AuthorityModule(
        "dynamic_route_no_regret_public_utility_gate",
        ("--enable-dynamic-route-no-regret-public-utility-gate", "no_regret_public_utility_gate"),
        can_modify_runtime_retask=True,
        should_be_fallback=True,
        note="Gate can veto route changes; final rows must log it as fallback/guard.",
    ),
    AuthorityModule(
        "dynamic_route_recent_discovery_search_continuation",
        ("--enable-dynamic-route-reseed-recent-discovery-search-continuation", "recent_discovery_search_continuation"),
        can_modify_runtime_retask=True,
    ),
    AuthorityModule(
        "dynamic_route_semantic_east_high_tail_queue",
        ("--enable-dynamic-route-semantic-east-high-tail-queue", "semantic_east_high_tail_queue"),
        can_modify_runtime_retask=True,
    ),
    AuthorityModule(
        "dynamic_route_semantic_east_high_info_gain_guard",
        ("--enable-dynamic-route-semantic-east-high-info-gain-guard", "semantic_east_high_info_gain_guard"),
        can_modify_runtime_retask=True,
        should_be_fallback=True,
        note="Info-gain guard can block/permit semantic route changes.",
    ),
    AuthorityModule(
        "dynamic_route_semantic_east_high_local_cluster",
        ("--enable-dynamic-route-semantic-east-high-local-cluster", "semantic_east_high_local_cluster"),
        can_modify_runtime_retask=True,
    ),
    AuthorityModule(
        "dynamic_route_semantic_east_high_local_cluster_source_tail",
        ("--enable-dynamic-route-semantic-east-high-local-cluster-source-tail", "semantic_east_high_local_cluster_source_tail"),
        can_modify_runtime_retask=True,
    ),
    AuthorityModule(
        "dynamic_route_semantic_east_high_suppressed_source_prefix",
        ("--enable-dynamic-route-semantic-east-high-suppressed-source-prefix", "semantic_east_high_suppressed_source_prefix"),
        can_modify_runtime_retask=True,
        should_be_fallback=True,
        note="Suppression/protection can override route-tail choices.",
    ),
    AuthorityModule(
        "dynamic_route_semantic_east_high_floor_exception",
        ("--enable-dynamic-route-semantic-east-high-floor-exception", "semantic_east_high_floor_exception"),
        can_modify_runtime_retask=True,
    ),
    AuthorityModule(
        "public_path_reassignment",
        ("--enable-public-path-reassignment", "enable_public_path_reassignment"),
        can_modify_runtime_retask=True,
    ),
    AuthorityModule(
        "dynamic_route_sequential_occupancy_update",
        ("--enable-dynamic-route-sequential-occupancy-update", "sequential_occupancy_update"),
        can_modify_runtime_retask=True,
        note="Sequential occupancy changes the state used by retask arbitration; must be logged as public-state update.",
    ),
    AuthorityModule(
        "public_cell_route_planner",
        ("--enable-public-cell-route-planner", "enable_public_cell_route_planner"),
        should_be_candidate_generator=False,
        note="Planner/path executor, not final search authority; still registered for H0.",
    ),
    AuthorityModule(
        "public_frontier_serpentine_order",
        ("--enable-public-frontier-serpentine-order", "public_frontier_serpentine_order"),
        can_modify_initial_assignment=True,
        note="Ordering changes initial sweep template and must become actor-off default/candidate ordering only.",
    ),
    AuthorityModule(
        "public_frontier_staggered_cells",
        ("--enable-public-frontier-staggered-cells", "public_frontier_staggered_cells"),
        can_modify_initial_assignment=True,
        note="Changes public search cell set; must be frozen and shared across actor-off/on.",
    ),
    AuthorityModule(
        "public_route_prefix_continuity_protection",
        ("--enable-public-route-prefix-continuity-protection", "prefix_continuity"),
        can_modify_runtime_retask=True,
    ),
    AuthorityModule(
        "public_schedule_local_continuity_lookahead",
        ("--enable-public-schedule-local-continuity-lookahead", "local_continuity_lookahead"),
        can_modify_initial_assignment=True,
    ),
    AuthorityModule(
        "post_confirm_sentinel_reassignment",
        (
            "--enable-post-confirm-sentinel-reassignment",
            "--enable-post-confirm-sentinel-coverage-retention-fallback",
            "post_confirm_sentinel_reassignment",
        ),
        can_modify_post_confirm_assignment=True,
    ),
    AuthorityModule(
        "post_confirm_sentinel_semantic_authority_gate",
        ("--enable-post-confirm-sentinel-semantic-authority-gate", "post_confirm_sentinel_semantic_authority"),
        can_modify_post_confirm_assignment=True,
    ),
    AuthorityModule(
        "post_confirm_sentinel_route_tail_reservation",
        ("--enable-post-confirm-sentinel-route-tail-reservation", "post_confirm_sentinel_route_tail_reservation"),
        can_modify_post_confirm_assignment=True,
    ),
    AuthorityModule(
        "post_confirm_preserve_active_public_goal",
        ("--enable-post-confirm-preserve-active-public-goal", "post_confirm_preserve_active_public_goal"),
        can_modify_post_confirm_assignment=True,
    ),
    AuthorityModule(
        "post_confirm_active_public_goal_frontier_commitment_exception",
        (
            "--enable-post-confirm-active-public-goal-frontier-commitment-exception",
            "post_confirm_active_public_goal_frontier_commitment_exception",
        ),
        can_modify_post_confirm_assignment=True,
        should_be_fallback=True,
    ),
    AuthorityModule(
        "post_confirm_active_public_goal_reseed_protection",
        ("--enable-post-confirm-active-public-goal-reseed-protection", "post_confirm_active_public_goal_reseed_protection"),
        can_modify_post_confirm_assignment=True,
    ),
    AuthorityModule(
        "post_confirm_preserve_active_public_goal_chain_source",
        ("--enable-post-confirm-preserve-active-public-goal-chain-source", "post_confirm_preserve_active_public_goal_chain_source"),
        can_modify_post_confirm_assignment=True,
        should_be_fallback=True,
    ),
    AuthorityModule(
        "post_confirm_preserve_semantic_east_high_goal_or_tail",
        (
            "--enable-post-confirm-preserve-active-semantic-east-high-goal",
            "--enable-post-confirm-preserve-semantic-east-high-tail-queue",
            "post_confirm_preserve_active_semantic_east_high_goal",
            "post_confirm_preserve_semantic_east_high_tail_queue",
        ),
        can_modify_post_confirm_assignment=True,
    ),
    AuthorityModule(
        "route_level_teacher",
        ("--enable-route-level-teacher", "enable_route_level_teacher"),
        should_be_candidate_generator=False,
        should_be_fallback=False,
        should_be_baseline=False,
        note="Teacher source only; final rows must not replay teacher as policy authority.",
    ),
)


AUTHORITY_FLAG_RE = re.compile(
    r"--enable-[A-Za-z0-9_-]*(?:reseed|retask|route|frontier|semantic|sentinel|"
    r"authority|preserve|ranker|assignment|path|sweep|continuity|debt|teacher)[A-Za-z0-9_-]*"
)


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def _read_sources(paths: list[Path]) -> dict[str, str]:
    payload: dict[str, str] = {}
    for path in paths:
        if path.is_file():
            payload[str(path)] = path.read_text(encoding="utf-8", errors="replace")
    return payload


def _found_patterns(text_by_path: dict[str, str], patterns: tuple[str, ...]) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for path, text in text_by_path.items():
        hits = [pattern for pattern in patterns if pattern in text]
        if hits:
            found[path] = hits
    return found


def build_report(sources: list[Path]) -> dict[str, Any]:
    text_by_path = _read_sources(sources)
    known_patterns = {pattern for module in MODULES for pattern in module.flags_or_patterns}
    all_text = "\n".join(text_by_path.values())
    all_authority_like_flags = sorted(set(AUTHORITY_FLAG_RE.findall(all_text)))
    known_flags = {pattern for pattern in known_patterns if pattern.startswith("--")}
    unmapped_flags = [flag for flag in all_authority_like_flags if flag not in known_flags]

    rows: list[dict[str, Any]] = []
    for module in MODULES:
        found = _found_patterns(text_by_path, module.flags_or_patterns)
        row = asdict(module)
        row["found"] = bool(found)
        row["found_in"] = found
        rows.append(row)

    found_authority_rows = [
        row
        for row in rows
        if row["found"]
        and (
            row["can_modify_initial_assignment"]
            or row["can_modify_runtime_retask"]
            or row["can_modify_post_confirm_assignment"]
        )
    ]
    allowed_final_modules = {"t32_candidate_action_actor_route_starts"}
    gate_checks = {
        "sources_read": len(text_by_path) == len(sources),
        "authority_modules_registered": bool(rows),
        "no_unmapped_authority_like_enable_flags": not unmapped_flags,
        "registry_marks_only_candidate_actor_final_decision_allowed": all(
            (not bool(row["allowed_in_proposed_rl_on_final_decision"]))
            or str(row["module_name"]) in allowed_final_modules
            for row in found_authority_rows
        ),
    }
    registration_pass = all(gate_checks.values())
    return {
        "schema": "md_qd_swarm_t32_phase03_source_authority_modules_v1",
        "source_files": [str(path) for path in sources],
        "gate_status": "pass_registered_authority_modules" if registration_pass else "fail_unregistered_authority_modules",
        "scope": "H0 registration only; this does not prove H1/H2 candidate-action rewiring is implemented.",
        "phase04_allowed_by_this_audit_alone": False,
        "gate_checks": gate_checks,
        "unmapped_authority_like_enable_flags": unmapped_flags,
        "found_authority_module_count": len(found_authority_rows),
        "authority_modules": rows,
    }


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", default=[], help="Source file to scan. Defaults to live/formal runners.")
    parser.add_argument("--output", default="", help="Optional JSON output path.")
    parser.add_argument("--fail-on-unmapped", action="store_true", help="Exit nonzero when authority-like flags are unmapped.")
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    sources = [_resolve(path) for path in args.source] if args.source else DEFAULT_SOURCES
    report = build_report(sources)
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        output = _resolve(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text + "\n", encoding="utf-8")
    print(text)
    if args.fail_on_unmapped and report["unmapped_authority_like_enable_flags"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
