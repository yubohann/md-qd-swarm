"""Deterministic end-to-end M0/G0 toy harness."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from aerocity_method.archives.qd import ArchiveSpec, DescriptorAxis, QDArchive
from aerocity_method.contracts.io import canonical_sha256, write_json_atomic
from aerocity_method.contracts.models import (
    ABI_VERSION,
    CandidateFragmentManifest,
    FragmentInstance,
    FragmentReceipt,
    FragmentTypeSignature,
    PublicMethodContext,
)
from aerocity_method.evaluation.gate import G0Evidence, evaluate_g0
from aerocity_method.evaluation.history_gate import (
    HistoricalRegressionRecord,
    evaluate_history_gate,
)
from aerocity_method.evaluation.metrics import archive_metrics
from aerocity_method.evaluation.validity import (
    EvaluationValidityEvidence,
    evaluate_validity,
)
from aerocity_method.fragments.toy import evaluate_toy_strategies
from aerocity_method.learning.rb_sf_sac import (
    RBSFSAC,
    RBSFSACConfig,
    RLDependencyUnavailable,
)
from aerocity_method.learning.replay import CandidateTransition
from aerocity_method.runtime.pipeline import M0Pipeline
from aerocity_method.runtime.tokens import authorize_manifest


def _context() -> PublicMethodContext:
    return PublicMethodContext(
        context_id="toy-context-1",
        episode_id="toy-episode-1",
        decision_id="toy-decision-1",
        agent_features=(("uav-1", (0.0, 0.0, 1.0)), ("uav-2", (1.0, 0.0, 1.0))),
        public_features=(("remaining_time", 10.0), ("map_progress", 0.0)),
        preferences=(("coverage", 1.0), ("energy", 0.1)),
        budget=(("planner_calls_remaining", 8.0),),
    )


def _manifest(
    context: PublicMethodContext,
    candidate_id: str,
    agent: str,
    x_offset: float,
    descriptor: tuple[float, float],
    quality: float,
) -> CandidateFragmentManifest:
    transit_type = FragmentTypeSignature("transit", (("height_band", "low"),))
    observation_type = FragmentTypeSignature(
        "observation", (("mode", "geometry-search"), ("height_band", "low"))
    )
    transit = FragmentInstance(
        instance_fragment_id=f"{candidate_id}-transit",
        type_signature=transit_type,
        episode_id=context.episode_id,
        decision_id=context.decision_id,
        agent_id=agent,
        planned_start=0.0,
        planned_end=1.0,
        path=((x_offset, 0.0, 1.0), (x_offset + 1.0, 0.0, 1.0)),
        pose_mode="forward",
    )
    observation = FragmentInstance(
        instance_fragment_id=f"{candidate_id}-observation",
        type_signature=observation_type,
        episode_id=context.episode_id,
        decision_id=context.decision_id,
        agent_id=agent,
        planned_start=1.0,
        planned_end=2.0,
        path=((x_offset + 1.0, 0.0, 1.0),),
        pose_mode="facade-facing",
    )
    return CandidateFragmentManifest(
        candidate_id=candidate_id,
        context_hash=context.digest,
        fragments=(transit, observation),
        planned_descriptor=descriptor,
        feasible=True,
        quality_hint=quality,
        cost_hint=0.1 + x_offset * 0.01,
        source="toy-emitter",
    )


def _receipts(
    manifest: CandidateFragmentManifest, token_hash: str, manifest_hash: str
) -> tuple[FragmentReceipt, ...]:
    receipts: list[FragmentReceipt] = []
    for index, planned in enumerate(manifest.fragments):
        observation = planned.type_signature.fragment_type == "observation"
        source_id = f"observation-{manifest.candidate_id}" if observation else None
        applied = replace(
            planned,
            executed=True,
            source_observation_id=source_id,
        )
        receipts.append(
            FragmentReceipt(
                receipt_id=f"receipt-{manifest.candidate_id}-{index}",
                token_hash=token_hash,
                manifest_hash=manifest_hash,
                episode_id=planned.episode_id,
                decision_id=planned.decision_id,
                agent_id=planned.agent_id,
                planned_fragment_hash=planned.digest,
                executed=True,
                actual_start=planned.planned_start,
                actual_end=planned.planned_end,
                applied_fragment=applied,
                outcome_fields=(("coverage_gain", 0.25 + 0.1 * index),),
                cost_fields=(("energy", 0.05),),
                source_observation_id=source_id,
                source_observation_episode_id=(planned.episode_id if observation else None),
                source_observation_agent_id=(planned.agent_id if observation else None),
                range_ok=True if observation else None,
                fov_ok=True if observation else None,
                los_ok=True if observation else None,
                orientation_ok=True if observation else None,
                dwell_ok=True if observation else None,
            )
        )
    return tuple(receipts)


def _rl_smoke() -> tuple[bool, float, dict[str, float]]:
    try:
        config = RBSFSACConfig(context_dim=2, candidate_dim=2, hidden_dim=16)
        method = RBSFSAC(config, seed=7)
        receipt_hash = canonical_sha256({"toy": "transition"})
        transition = CandidateTransition(
            context=(0.0, 1.0),
            candidates=((0.0, 0.0), (1.0, 1.0)),
            legal_mask=(True, True),
            action=1,
            reward=1.0,
            cost=0.1,
            preference=(),
            behavior_features=(),
            next_context=(0.1, 0.9),
            next_candidates=((0.2, 0.1), (0.8, 0.9)),
            next_legal_mask=(True, True),
            next_preference=(),
            done=False,
            duration=2.0,
            receipt_hash=receipt_hash,
        )
        diagnostics = method.update((transition,))
        probabilities = method.action_probabilities(
            (0.0, 1.0), ((0.0, 0.0), (1.0, 1.0)), (True, False)
        )
        return True, probabilities[1], diagnostics
    except RLDependencyUnavailable:
        return False, 0.0, {"dependency_unavailable": 1.0}


def build_toy_report() -> dict[str, Any]:
    context = _context()
    manifests = (
        _manifest(context, "candidate-A", "uav-1", 0.0, (0.2, 0.2), 0.8),
        _manifest(context, "candidate-B", "uav-2", 2.0, (0.8, 0.8), 0.9),
        _manifest(context, "candidate-C", "uav-1", 4.0, (0.2, 0.8), 0.7),
    )
    archive = QDArchive(
        ArchiveSpec(
            (
                DescriptorAxis("spatial_spread", 0.0, 1.0, 4),
                DescriptorAxis("vertical_spread", 0.0, 1.0, 4),
            )
        )
    )
    pipeline = M0Pipeline(archive, seed=11)
    tell_reports = []
    for index, manifest in enumerate(manifests[:2]):
        legal = tuple(row.manifest_hash == manifest.manifest_hash for row in manifests)
        token = authorize_manifest(
            context,
            manifests,
            legal,
            index,
            token_id=f"toy-token-{index}",
            issued_at=0.0,
            duration=2.0,
        )
        receipts = _receipts(manifest, token.digest, manifest.manifest_hash)
        result = pipeline.tell(
            manifest,
            token,
            receipts,
            realised_descriptor=manifest.planned_descriptor,
            quality=manifest.quality_hint,
            cost=manifest.cost_hint,
            feasible=True,
        )
        tell_reports.append(
            {
                "allowed": [decision.allowed for decision in result.provenance_decisions],
                "archive_reason": (
                    None if result.archive_decision is None else result.archive_decision.reason
                ),
                "revision_after": result.archive_revision_after,
            }
        )
    next_emission = pipeline.ask(manifests, emitter="archive_aware", count=1)[0]
    rfg = evaluate_toy_strategies()
    rl_ready, illegal_mass, rl_diagnostics = _rl_smoke()
    history_record = HistoricalRegressionRecord(
        run_or_change_id="toy-g0-20260729",
        authority_version="method-plan-v7-executable-m0-g0-contract",
        code_snapshot_hash=canonical_sha256({"package": "aerocity-method", "version": "0.1.0"}),
        config_hash=canonical_sha256({"config": "toy-g0-v1"}),
        task_scene="exact-toy-three-cases",
        split_role="development",
        historical_pitfall_ids=(
            "P03_ARTIFACT_ABSENCE_OVERCLAIM",
            "P08_DESCRIPTOR_NO_AUTHORITY",
            "P13_POSTHOC_QD_OVERCLAIM",
        ),
        related_review_paths=("docs/历史踩坑档案/历史踩坑禁止重犯清单.md",),
        preventive_controls=(
            "atomic complete report",
            "receipt-grounded realised descriptor",
            "ask-rollout-tell-next-ask revision check",
        ),
        falsification_tests=(
            "missing receipt denies archive",
            "planned and realised fields are separate",
            "next emitter observes archive revision",
        ),
        falsification_results=("PASS", "PASS", "PASS"),
        artifact_completeness_status="PASS",
        open_upstream_failures=(),
    )
    history = evaluate_history_gate(history_record)
    validity = evaluate_validity(
        EvaluationValidityEvidence(
            scene_validator_passed=True,
            reset_stable=True,
            asset_closure_passed=True,
            targets_total=8,
            legal_targets=8,
            reachable_targets=8,
            observable_targets=8,
            opportunities_total=16,
            oracle_feasible_instances=4,
            oracle_total_instances=4,
            random_score=0.1,
            strong_baseline_score=0.5,
            oracle_score=0.9,
            score_floor=0.0,
            score_ceiling=1.0,
            richness_ranges=(("topology", 1.0), ("occlusion", 1.0), ("overlap", 1.0)),
            metric_monotonic=True,
            split_registered=True,
            budget_registered=True,
            privileges_equal=True,
            failure_denominator_complete=True,
            independent_units=4,
        )
    )
    archive_summary = archive_metrics(archive)
    evidence = G0Evidence(
        history=history,
        validity=validity,
        artifact_complete=True,
        correctness_errors=0,
        provenance_errors=sum(
            not allowed for report in tell_reports for allowed in report["allowed"]
        ),
        leakage_errors=0,
        illegal_probability_mass=illegal_mass,
        feasible_cells=int(archive_summary["effective_cells"]),
        duplicate_ratio=archive_summary["duplicate_ratio"],
        rl_interface_ready=rl_ready,
        rl_dependency_ready=rl_ready,
        signal_metric="CPE-LCA",
        signal_direction="lower",
        baseline_signal=float(rfg["graph_no_reuse"]["cpe_lca"]),
        method_signal=float(rfg["exact_rfg"]["cpe_lca"]),
        signal_tolerance=0.0,
        compute_within_budget=True,
        memory_within_budget=True,
        novelty_search_complete=True,
    )
    g0 = evaluate_g0(evidence)
    return {
        "schema_version": ABI_VERSION,
        "report_kind": "DETERMINISTIC_TOY_CODE_GATE",
        "scientific_eligibility": False,
        "formal_project_gate_status": "NOT_EVALUATED",
        "toy_gate": g0.to_dict(),
        "history_gate": history.to_dict(),
        "validity_gate": validity.to_dict(),
        "archive": archive_summary,
        "archive_revision": archive.revision,
        "fragment_replay_records": len(pipeline.replay),
        "tell_reports": tell_reports,
        "next_archive_aware_candidate": next_emission.manifest.candidate_id,
        "rfg_toy": rfg,
        "rl_ready": rl_ready,
        "rl_diagnostics": rl_diagnostics,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the deterministic AeroCity M0/G0 toy")
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    report = build_toy_report()
    write_json_atomic(args.output, report)
    print(json.dumps({"toy_gate": report["toy_gate"]["status"], "output": str(args.output)}))
    return 0 if report["toy_gate"]["status"] == "GO_TO_M1" else 5


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
