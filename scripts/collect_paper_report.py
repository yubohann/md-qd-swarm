"""Collect MD-QD-Swarm experiment artifacts into a paper-facing report."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from mdqd.io import read_json, write_json


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="paper_notes")
    parser.add_argument("--suite-name", default="paper_minimal")
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _read_optional(path: Path) -> Any:
    return read_json(path) if path.exists() else None


def _latest_many(root: Path, pattern: str) -> list[Path]:
    return sorted(root.glob(pattern), key=lambda p: p.stat().st_mtime if p.exists() else 0.0)


def _nested_shape(value: Any) -> list[int]:
    shape: list[int] = []
    cursor = value
    while isinstance(cursor, list):
        shape.append(len(cursor))
        cursor = cursor[0] if cursor else None
    return shape


def _tracker_action_label_summary(path: Path) -> dict[str, Any]:
    payload = _read_optional(path)
    if not payload:
        return {"ok": False, "path": str(path), "reason": "missing"}
    records = payload.get("records") or []
    required_fields = [
        "thrust_target_by_env_n",
        "applied_thrust_by_env_n",
        "wrench_target_body_frame",
    ]
    first = records[0] if records else {}
    present = {field: field in first for field in required_fields}
    return {
        "ok": bool(records) and all(present.values()),
        "path": str(path),
        "schema": payload.get("schema"),
        "sample_count": payload.get("sample_count", len(records)),
        "record_count": len(records),
        "fields_present": present,
        "first_record_shapes": {field: _nested_shape(first.get(field)) for field in required_fields},
    }


def _summary_from_run(run_dir: Path) -> dict[str, Any] | None:
    path = run_dir / "summary_compact.json"
    if not path.exists():
        return None
    payload = read_json(path)
    config = _read_optional(run_dir / "run_config.json") or {}
    payload["algorithm"] = config.get("algorithm", {}).get("name", run_dir.name)
    payload["evaluator"] = config.get("evaluator", "proxy")
    payload["fidelity"] = config.get("fidelity", {}).get("initial", "F0_proxy")
    return payload


def write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# MD-QD-Swarm Paper Experiment Report",
        "",
        f"Suite: `{report['suite_name']}`",
        "",
        "## Environment",
        "",
    ]
    env = report.get("environment") or {}
    torch = env.get("torch", {}) if isinstance(env, dict) else {}
    lines.append(f"- Python: `{env.get('python', 'unknown')}`")
    lines.append(f"- Torch: `{torch.get('version', 'unknown')}`")
    lines.append(f"- CUDA available: `{torch.get('cuda_available', False)}`")
    lines.append(f"- GPU: `{torch.get('cuda_device_name', 'unknown')}`")
    benchmark_report = report.get("public_benchmarks") or {}
    if benchmark_report:
        lines.extend(["", "## Public Benchmark Availability", ""])
        for item in benchmark_report.get("benchmarks", []):
            import_ready = any(row.get("available") for row in item.get("imports", []))
            repo_ready = bool(item.get("local_repo", {}).get("complete_enough"))
            remote = item.get("remote", {})
            lines.append(
                f"- `{item.get('name')}`: import `{import_ready}`, local repo `{repo_ready}`, "
                f"remote `{remote.get('reachable', False)}`, DOI `{item.get('doi', '')}`."
            )
    patch79_theory = report.get("patch79_theory_hardening") or {}
    if patch79_theory:
        lines.extend(["", "## Patch79 Descriptor-Conditioned Theory Hardening", ""])
        lines.append(
            f"- Audit ok: `{patch79_theory.get('ok')}`; schema `{patch79_theory.get('schema')}`."
        )
        missing = patch79_theory.get("missing_terms") or []
        if missing:
            lines.append(f"- Missing terms: `{', '.join(str(item) for item in missing)}`.")
        else:
            lines.append("- Required terms are present in both Section 5.0 and the Patch79 theory note.")
        for item in patch79_theory.get("claim_boundary", []):
            lines.append(f"- Boundary: {item}")
    patch117_theory = report.get("patch117_theory_closure") or {}
    if patch117_theory:
        lines.extend(["", "## Patch117 Reviewer-Facing Theory Closure", ""])
        lines.append(
            f"- Audit ok: `{patch117_theory.get('ok')}`; schema `{patch117_theory.get('schema')}`."
        )
        checks = patch117_theory.get("checks") or {}
        lines.append("| Check | OK | Missing |")
        lines.append("|---|---:|---|")
        for name, item in checks.items():
            missing = ", ".join(str(term) for term in item.get("missing", [])) or "-"
            lines.append(f"| {name} | `{item.get('ok')}` | {missing} |")
        decision = report.get("patch117_theory_closure_decision") or {}
        if decision:
            lines.append(f"- Decision: `{decision.get('status')}`.")
        lines.append(
            "- Boundary: Patch117 is a theory/audit contract, not empirical proof; the next experimental step is descriptor-validity and PVOI-ablation evidence."
        )
    patch118_descriptor_validity = report.get("patch118_descriptor_validity") or {}
    if patch118_descriptor_validity:
        lines.extend(["", "## Patch118 Descriptor Validity Audit", ""])
        assessment = patch118_descriptor_validity.get("assessment") or {}
        archive = patch118_descriptor_validity.get("archive") or {}
        gap = patch118_descriptor_validity.get("fidelity_gap_summary") or {}
        dataset = patch118_descriptor_validity.get("dataset") or {}
        lines.append(
            f"- Audit complete: `{assessment.get('audit_complete')}`; decision "
            f"`{assessment.get('decision')}`."
        )
        lines.append(
            f"- Records `{dataset.get('kept_record_count')}` over `{dataset.get('run_count')}` runs; "
            f"occupied cells `{archive.get('unique_cell_count')}` / `{archive.get('archive_capacity')}`; "
            f"archive entropy/capacity `{float(archive.get('archive_entropy_capacity_fraction', 0.0)):.4f}`."
        )
        lines.append(
            f"- Fidelity gap: mean official-normalized-minus-local-quality "
            f"`{float(gap.get('mean_delta_norm_quality', 0.0)):.6f}`, cell mean range "
            f"`{float(gap.get('min_cell_mean_delta', 0.0)):.6f}` to "
            f"`{float(gap.get('max_cell_mean_delta', 0.0)):.6f}`, pairwise ranking reversal "
            f"`{float(gap.get('quality_official_pairwise_reversal_rate', 0.0)):.4f}`."
        )
        lines.append("| Descriptor | Status | Max abs Spearman | Max NMI | QD lost if omitted |")
        lines.append("|---|---|---:|---:|---:|")
        for row in assessment.get("dimension_signal", []):
            lines.append(
                f"| {row.get('descriptor')} | {row.get('status')} | "
                f"{float(row.get('max_abs_spearman_official_or_delta', 0.0)):.4f} | "
                f"{float(row.get('max_nmi_official_or_delta', 0.0)):.4f} | "
                f"{float(row.get('qd_lost_by_merge_fraction', 0.0)):.4f} |"
            )
        decision = report.get("patch118_descriptor_validity_decision") or {}
        if decision:
            lines.append(
                f"- Boundary: `{decision.get('status')}`; this is descriptor-validity evidence, "
                "not proof that the four axes are optimal."
            )
    patch119_pvoi_term_ablation = report.get("patch119_pvoi_term_ablation") or {}
    if patch119_pvoi_term_ablation:
        lines.extend(["", "## Patch119 PVOI Term-Ablation Audit", ""])
        dataset = patch119_pvoi_term_ablation.get("dataset") or {}
        decision = report.get("patch119_pvoi_term_ablation_decision") or {}
        lines.append(
            f"- Audit complete: `{(patch119_pvoi_term_ablation.get('decision') or {}).get('audit_complete')}`; "
            f"decision `{(patch119_pvoi_term_ablation.get('decision') or {}).get('status')}`."
        )
        lines.append(
            f"- Saved cheap-bank data: `{dataset.get('pvoi_bank_count')}` PVOI banks, "
            f"`{dataset.get('variant_count')}` variants, seeds "
            f"`{', '.join(str(item) for item in dataset.get('seeds', []))}`."
        )
        lines.append("| Term | Selection changed | Directional proxy support | Status |")
        lines.append("|---|---:|---:|---|")
        for row in patch119_pvoi_term_ablation.get("term_diagnostics", []):
            lines.append(
                f"| {row.get('term')} | {float(row.get('selection_changed_rate', 0.0)):.4f} | "
                f"`{row.get('directional_proxy_support')}` | {row.get('status')} |"
            )
        if decision:
            lines.append(
                f"- Boundary: `{decision.get('status')}`; this is a saved-bank mechanism audit, "
                "not a high-fidelity performance ablation of non-selected variants."
            )
    marvel_smokes = report.get("marvel_official_smokes") or []
    if marvel_smokes:
        lines.extend(["", "## MARVEL Official TestWorker Smoke", ""])
        for item in marvel_smokes:
            aggregate = item.get("aggregate", {})
            config = item.get("config", {})
            lines.append(
                f"- `{Path(str(item.get('output_path', 'marvel_official_smoke'))).name}`: "
                f"ok `{item.get('ok')}`, backend `{item.get('official_backend')}`, "
                f"episodes `{config.get('episodes')}`, max steps `{config.get('max_episode_step')}`, "
                f"agents `{config.get('n_agent')}`, explored `{aggregate.get('mean_explored_rate')}`, "
                f"success `{aggregate.get('mean_success_rate')}`, overlap `{aggregate.get('mean_overlap_ratio')}`."
            )
    marvel_candidate_bridges = report.get("marvel_official_candidate_bridges") or []
    if marvel_candidate_bridges:
        lines.extend(["", "## MARVEL Official Candidate Parameter Bridge", ""])
        for item in marvel_candidate_bridges:
            lines.append(
                f"- `{Path(str(item.get('output_path', 'marvel_official_candidate_bridge'))).parent.name}`: "
                f"ok `{item.get('ok')}`, backend `{item.get('official_backend')}`, "
                f"injection `{item.get('candidate_injection')}`, candidates `{item.get('candidate_count')}`, "
                f"source `{Path(str(item.get('source_run', ''))).name}`."
            )
            for row in (item.get("candidate_summaries") or [])[:5]:
                params = row.get("official_params", {})
                aggregate = row.get("aggregate", {})
                lines.append(
                    f"  - `{row.get('candidate_id')}`: source quality "
                    f"`{float(row.get('source_quality', 0.0)):.4f}`, explored "
                    f"`{float(aggregate.get('mean_explored_rate', 0.0)):.4f}`, success "
                    f"`{float(aggregate.get('mean_success_rate', 0.0)):.4f}`, "
                    f"agents `{params.get('n_agent')}`, fov `{params.get('fov')}`, "
                    f"sensor `{float(params.get('sensor_range', 0.0)):.2f}`."
                )
    marvel_bridge_comparison = report.get("marvel_official_candidate_bridge_comparison") or {}
    if marvel_bridge_comparison.get("rows"):
        lines.extend(["", "### MARVEL Official Bridge Comparison", ""])
        lines.append("| Label | Candidates | Mean explored | Max explored | Mean success | Mean overlap |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for row in sorted(
            marvel_bridge_comparison.get("rows", []),
            key=lambda item: float(item.get("mean_explored_rate", 0.0)),
            reverse=True,
        ):
            lines.append(
                f"| {row.get('label')} | {row.get('candidate_count')} | "
                f"{float(row.get('mean_explored_rate', 0.0)):.6f} | "
                f"{float(row.get('max_explored_rate', 0.0)):.6f} | "
                f"{float(row.get('mean_success_rate', 0.0)):.6f} | "
                f"{float(row.get('mean_overlap_ratio', 0.0)):.6f} |"
            )
    marvel_multiseed = report.get("marvel_official_multiseed_summary") or {}
    if marvel_multiseed.get("aggregates"):
        lines.extend(["", "### MARVEL Official Multi-Seed Parameter Bridge", ""])
        lines.append("| Source | Runs | Seeds | Mean explored | Max explored | Mean success | Mean overlap |")
        lines.append("|---|---:|---|---:|---:|---:|---:|")
        for row in sorted(
            marvel_multiseed.get("aggregates", []),
            key=lambda item: float(item.get("mean_explored_rate_mean", 0.0)),
            reverse=True,
        ):
            lines.append(
                f"| {row.get('label')} | {row.get('run_count')} | "
                f"{','.join(str(item) for item in row.get('seeds', []))} | "
                f"{float(row.get('mean_explored_rate_mean', 0.0)):.6f} +/- "
                f"{float(row.get('mean_explored_rate_stdev', 0.0)):.6f} | "
                f"{float(row.get('max_explored_rate_mean', 0.0)):.6f} +/- "
                f"{float(row.get('max_explored_rate_stdev', 0.0)):.6f} | "
                f"{float(row.get('mean_success_rate_mean', 0.0)):.6f} | "
                f"{float(row.get('mean_overlap_ratio_mean', 0.0)):.6f} +/- "
                f"{float(row.get('mean_overlap_ratio_stdev', 0.0)):.6f} |"
            )
    marvel_policy_injection = report.get("patch113_marvel_policy_injection") or {}
    if marvel_policy_injection.get("aggregates"):
        lines.extend(["", "### Patch113 MARVEL Policy Injection Audit", ""])
        lines.append("| Source | Policy | Rows | Seeds | Mean explored | Mean success | Mean overlap | Score |")
        lines.append("|---|---|---:|---|---:|---:|---:|---:|")
        for row in sorted(
            marvel_policy_injection.get("aggregates", []),
            key=lambda item: (str(item.get("source", "")), str(item.get("policy", ""))),
        ):
            lines.append(
                f"| {row.get('source')} | {row.get('policy')} | {row.get('row_count')} | "
                f"{','.join(str(item) for item in row.get('seeds', []))} | "
                f"{float(row.get('mean_explored_rate_mean', 0.0)):.6f} +/- "
                f"{float(row.get('mean_explored_rate_stdev', 0.0)):.6f} | "
                f"{float(row.get('mean_success_rate_mean', 0.0)):.6f} | "
                f"{float(row.get('mean_overlap_ratio_mean', 0.0)):.6f} +/- "
                f"{float(row.get('mean_overlap_ratio_stdev', 0.0)):.6f} | "
                f"{float(row.get('mean_injected_policy_score_mean', 0.0)):.6f} +/- "
                f"{float(row.get('mean_injected_policy_score_stdev', 0.0)):.6f} |"
            )
        lines.extend(
            [
                "",
                "Patch113 boundary: official MARVEL `TestWorker` can execute a candidate-specific policy object, "
                "but the tested injected policy is a deterministic candidate-gene heuristic and is weaker than "
                "the official checkpoint in this smoke. Direct local MD-QD/MAPPO checkpoint injection remains "
                "unsupported without MARVEL-compatible retraining or distillation.",
            ]
        )
    marvel_policy_distillation = report.get("patch114_marvel_policy_distillation") or {}
    if marvel_policy_distillation:
        lines.extend(["", "### Patch114 MARVEL PolicyNet Distillation Smoke", ""])
        distillation = marvel_policy_distillation.get("distillation") or {}
        devices = marvel_policy_distillation.get("effective_devices") or {}
        lines.append(
            f"- OK `{marvel_policy_distillation.get('ok')}`; candidate "
            f"`{marvel_policy_distillation.get('candidate_id')}`; samples "
            f"`{distillation.get('sample_count')}`; final KL "
            f"`{distillation.get('final_loss')}`; train device "
            f"`{devices.get('train_device')}` / `{devices.get('cuda_device_name')}`."
        )
        lines.append("| Policy | Mean explored | Mean success | Mean overlap | Score |")
        lines.append("|---|---:|---:|---:|---:|")
        for policy_label, aggregate in sorted((marvel_policy_distillation.get("policy_aggregates") or {}).items()):
            lines.append(
                f"| {policy_label} | "
                f"{float(aggregate.get('mean_explored_rate', 0.0)):.6f} | "
                f"{float(aggregate.get('mean_success_rate', 0.0)):.6f} | "
                f"{float(aggregate.get('mean_overlap_ratio', 0.0)):.6f} | "
                f"{float(aggregate.get('mean_policy_score', 0.0)):.6f} |"
            )
        lines.extend(
            [
                "",
                "Patch114 boundary: the distilled checkpoint is MARVEL `PolicyNet` compatible and was trained by supervised KL distillation, not official MARVEL RL. It improves over the candidate heuristic but remains below the official checkpoint in this smoke.",
            ]
        )
    marvel_guarded_distillation = report.get("patch115_marvel_guarded_distillation") or {}
    if marvel_guarded_distillation:
        lines.extend(["", "### Patch115 MARVEL Guarded Distillation Matrix", ""])
        devices = marvel_guarded_distillation.get("effective_devices") or {}
        guard = marvel_guarded_distillation.get("guard") or {}
        lines.append(
            f"- OK `{marvel_guarded_distillation.get('ok')}`; candidate "
            f"`{marvel_guarded_distillation.get('candidate_id')}`; samples "
            f"`{marvel_guarded_distillation.get('sample_count')}`; variants "
            f"`{len(marvel_guarded_distillation.get('variant_results') or [])}`; train device "
            f"`{devices.get('train_device')}` / `{devices.get('cuda_device_name')}`."
        )
        lines.append(
            f"- Guard: official score `{float(guard.get('official_score', 0.0)):.6f}`, "
            f"best distilled score `{float(guard.get('best_distilled_score', 0.0)):.6f}`, "
            f"delta `{float(guard.get('best_score_delta_vs_official', 0.0)):.6f}`, "
            f"pass `{guard.get('no_degrade_pass')}`, selected `{guard.get('selected_policy')}`."
        )
        lines.append("| Variant | Alpha | Epochs | LR | Score | Delta vs official | Pass |")
        lines.append("|---|---:|---:|---:|---:|---:|---|")
        for row in marvel_guarded_distillation.get("variant_results") or []:
            aggregate = row.get("aggregate") or {}
            lines.append(
                f"| {row.get('variant_id')} | "
                f"{float(row.get('blend_alpha', 0.0)):.3f} | "
                f"{int(row.get('epochs', 0))} | "
                f"{float(row.get('learning_rate', 0.0)):.6g} | "
                f"{float(aggregate.get('mean_policy_score', 0.0)):.6f} | "
                f"{float(row.get('score_delta_vs_official', 0.0)):.6f} | "
                f"`{row.get('no_degrade_pass')}` |"
            )
        lines.extend(
            [
                "",
                "Patch115 boundary: guarded MARVEL distillation is a negative policy-level result. The candidate translation path is executable, but all tested distilled checkpoints remain below the official checkpoint, so the guard falls back to the official checkpoint.",
            ]
        )
    sarenv_smokes = report.get("sarenv_official_smokes") or []
    if sarenv_smokes:
        lines.extend(["", "## SAREnv Official Dataset / PathEvaluator Smoke", ""])
        for item in sarenv_smokes:
            config = item.get("config", {})
            rows = item.get("items", [])
            lines.append(
                f"- `{Path(str(item.get('output_path', 'sarenv_official_smoke'))).name}`: "
                f"ok `{item.get('ok')}`, backend `{item.get('official_backend')}`, "
                f"datasets `{config.get('dataset_ids')}`, sizes `{config.get('sizes')}`, "
                f"items `{item.get('dataset_item_count')}`, victims `{config.get('victims')}`, "
                f"drones `{config.get('num_drones')}`."
            )
            for row in rows[:3]:
                best = row.get("best_by_likelihood", {})
                lines.append(
                    f"  - `{row.get('dataset_id')}/{row.get('size')}`: heatmap `{row.get('heatmap_shape')}`, "
                    f"features `{row.get('features_count')}`, victims `{row.get('victims_generated')}`, "
                    f"best `{best.get('path_generator')}` likelihood `{best.get('total_likelihood_score')}`."
                )
    sarenv_candidate_bridges = report.get("sarenv_official_candidate_bridges") or []
    if sarenv_candidate_bridges:
        lines.extend(["", "## SAREnv Official Selected-Candidate Bridge", ""])
        for item in sarenv_candidate_bridges:
            lines.append(
                f"- `{Path(str(item.get('output_path', 'sarenv_official_candidate_bridge'))).parent.name}`: "
                f"ok `{item.get('ok')}`, backend `{item.get('official_backend')}`, "
                f"candidates `{item.get('candidate_count')}`, source `{Path(str(item.get('source_run', ''))).name}`."
            )
            for row in (item.get("candidate_summaries") or [])[:5]:
                params = row.get("official_params", {})
                lines.append(
                    f"  - `{row.get('candidate_id')}`: source quality `{float(row.get('source_quality', 0.0)):.4f}`, "
                    f"best generator `{row.get('best_generator')}`, official likelihood "
                    f"`{float(row.get('mean_best_likelihood', 0.0)):.6f}`, victim found "
                    f"`{float(row.get('mean_best_victim_found', 0.0)):.4f}`, "
                    f"drones `{params.get('num_drones')}`, fov `{float(params.get('fov_deg', 0.0)):.1f}`, "
                    f"altitude `{float(params.get('altitude', 0.0)):.1f}`."
                )
    bridge_comparison = report.get("sarenv_official_candidate_bridge_comparison") or {}
    if bridge_comparison.get("rows"):
        lines.extend(["", "### SAREnv Official Bridge Comparison", ""])
        lines.append("| Label | Candidates | Mean likelihood | Max likelihood | Mean victim found | Mean area km2 |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for row in sorted(
            bridge_comparison.get("rows", []),
            key=lambda item: float(item.get("mean_official_likelihood", 0.0)),
            reverse=True,
        ):
            lines.append(
                f"| {row.get('label')} | {row.get('candidate_count')} | "
                f"{float(row.get('mean_official_likelihood', 0.0)):.6f} | "
                f"{float(row.get('max_official_likelihood', 0.0)):.6f} | "
                f"{float(row.get('mean_victim_found', 0.0)):.4f} | "
                f"{float(row.get('mean_area_km2', 0.0)):.4f} |"
            )
    bridge_summaries = report.get("sarenv_official_bridge_multiseed_summaries") or []
    if bridge_summaries:
        lines.extend(["", "### SAREnv Official Multi-Seed Promotion Summaries", ""])
        for summary in bridge_summaries:
            source = Path(str(summary.get("output_path", ""))).parent.name
            lines.extend(["", f"Source: `{source}`", ""])
            lines.append("| Selection | Runs | Best likelihood | Mean likelihood | Best victims | Mean victims | Best area km2 |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for row in sorted(
                summary.get("aggregates", []),
                key=lambda item: float(item.get("best_candidate_likelihood_mean", 0.0)),
                reverse=True,
            ):
                lines.append(
                    f"| {row.get('selection')} | {row.get('run_count')} | "
                    f"{float(row.get('best_candidate_likelihood_mean', 0.0)):.6f} +/- "
                    f"{float(row.get('best_candidate_likelihood_stdev', 0.0)):.6f} | "
                    f"{float(row.get('mean_candidate_likelihood_mean', 0.0)):.6f} +/- "
                    f"{float(row.get('mean_candidate_likelihood_stdev', 0.0)):.6f} | "
                    f"{float(row.get('best_candidate_victim_found_mean', 0.0)):.4f} | "
                    f"{float(row.get('mean_candidate_victim_found_mean', 0.0)):.4f} | "
                    f"{float(row.get('best_candidate_area_km2_mean', 0.0)):.4f} |"
                )
    active_promotion = report.get("sarenv_active_promotion_summaries") or []
    if active_promotion:
        lines.extend(["", "### Active Official Promotion Runs", ""])
        lines.append("| Run | Selection | Candidates | Best likelihood | Mean likelihood | Best victims | Mean victims | Mean area km2 |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for item in sorted(
            active_promotion,
            key=lambda row: float(row.get("best_candidate_likelihood", 0.0)),
            reverse=True,
        ):
            lines.append(
                f"| `{Path(str(item.get('output_path', ''))).parent.name}` | "
                f"{item.get('selection', 'active_calibrated')} | "
                f"{item.get('candidate_count')} | "
                f"{float(item.get('best_candidate_likelihood', 0.0)):.6f} | "
                f"{float(item.get('mean_candidate_likelihood', 0.0)):.6f} | "
                f"{float(item.get('best_candidate_victim_found', 0.0)):.4f} | "
                f"{float(item.get('mean_candidate_victim_found', 0.0)):.4f} | "
                f"{float(item.get('mean_candidate_area_km2', 0.0)):.4f} |"
            )
    patch25 = report.get("patch25_formalheavy_active_promotion") or {}
    if patch25.get("summary"):
        lines.extend(["", "### Patch25 Same-Pool Active Promotion Control", ""])
        lines.append("| Series | Runs | Best likelihood | Mean likelihood | Best victims | Mean victims | Mean area km2 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for row in patch25.get("summary", []):
            lines.append(
                f"| {row.get('series')} | {row.get('run_count')} | "
                f"{float(row.get('best_candidate_likelihood_mean', 0.0)):.8f} +/- "
                f"{float(row.get('best_candidate_likelihood_std', 0.0)):.8f} | "
                f"{float(row.get('mean_candidate_likelihood_mean', 0.0)):.8f} +/- "
                f"{float(row.get('mean_candidate_likelihood_std', 0.0)):.8f} | "
                f"{float(row.get('best_candidate_victim_found_mean', 0.0)):.4f} | "
                f"{float(row.get('mean_candidate_victim_found_mean', 0.0)):.4f} | "
                f"{float(row.get('mean_candidate_area_km2_mean', 0.0)):.4f} |"
            )
    patch25_deltas = report.get("patch25_formalheavy_active_promotion_deltas") or {}
    if patch25_deltas.get("summary"):
        lines.extend(["", "Patch25 paired deltas, relevance weighting minus unweighted control:", ""])
        lines.append("| Metric | Mean delta | Std delta | Wins | Losses | Ties |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for row in patch25_deltas.get("summary", []):
            lines.append(
                f"| {row.get('metric')} | {float(row.get('mean_delta', 0.0)):.8f} | "
                f"{float(row.get('std_delta', 0.0)):.8f} | {row.get('wins')} | "
                f"{row.get('losses')} | {row.get('ties')} |"
            )
        lines.append("- Decision: Patch25 is diagnostic. It improves victim-oriented metrics but does not establish a likelihood or area superiority claim.")
    patch26 = report.get("patch26_sarenv_official_outer_loop") or {}
    if patch26.get("summary"):
        lines.extend(["", "### Patch26 SAREnv Official-Driver Outer-Loop Probe", ""])
        lines.append(
            "| Algorithm | Runs | Cells | QD-score | Best official likelihood | "
            "Mean official likelihood | Best victim rate | Official-driver fraction |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for row in sorted(
            patch26.get("summary", []),
            key=lambda item: float(item.get("best_official_likelihood_mean", 0.0)),
            reverse=True,
        ):
            lines.append(
                f"| {row.get('algorithm')} | {row.get('run_count')} | "
                f"{float(row.get('archive_cells_mean', 0.0)):.4f} +/- "
                f"{float(row.get('archive_cells_std', 0.0)):.4f} | "
                f"{float(row.get('qd_score_mean', 0.0)):.4f} +/- "
                f"{float(row.get('qd_score_std', 0.0)):.4f} | "
                f"{float(row.get('best_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('best_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('mean_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('mean_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('best_victim_rate_mean', 0.0)):.4f} | "
                f"{float(row.get('official_driver_fraction_mean', 0.0)):.3f} |"
            )
        lines.append("- Decision: Patch26 proves per-candidate official SAREnv outer-loop execution, but random is slightly stronger at this small budget.")
    patch42 = report.get("patch42_sarenv_official_outer_loop") or {}
    if patch42.get("summary"):
        lines.extend(["", "### Patch42 Expanded SAREnv Official-Driver Outer-Loop Matrix", ""])
        lines.append(
            "| Algorithm | Runs | Cells | QD-score | Best official likelihood | "
            "Mean official likelihood | Quality-selected likelihood | Best victim rate | Official-driver fraction |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in sorted(
            patch42.get("summary", []),
            key=lambda item: float(item.get("best_official_likelihood_mean", 0.0)),
            reverse=True,
        ):
            lines.append(
                f"| {row.get('algorithm')} | {row.get('run_count')} | "
                f"{float(row.get('archive_cells_mean', 0.0)):.4f} +/- "
                f"{float(row.get('archive_cells_std', 0.0)):.4f} | "
                f"{float(row.get('qd_score_mean', 0.0)):.4f} +/- "
                f"{float(row.get('qd_score_std', 0.0)):.4f} | "
                f"{float(row.get('best_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('best_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('mean_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('mean_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('quality_selected_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('quality_selected_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('best_victim_rate_mean', 0.0)):.4f} | "
                f"{float(row.get('official_driver_fraction_mean', 0.0)):.3f} |"
            )
        lines.append("- Decision: Patch42 scales the official-driver probe to 5 seeds x 36 evaluations. Random still leads on QD-score and official likelihood, while MD-QD has higher best victim rate.")
    patch45 = report.get("patch45_scout_refine_pop16") or {}
    patch45_regret = report.get("patch45_high_fidelity_archive_regret") or {}
    patch46 = report.get("patch46_balanced_scout_refine_pop16") or {}
    patch46_regret = report.get("patch46_high_fidelity_archive_regret") or {}
    patch47 = report.get("patch47_scout_refine_pop16_b72") or {}
    patch47_regret = report.get("patch47_high_fidelity_archive_regret") or {}
    if patch45.get("summary") or patch46.get("summary") or patch47.get("summary"):
        lines.extend(["", "### Patch45/Patch46/Patch47 Official-Driver Method Probes", ""])
        lines.append("| Variant | Runs | Cells | QD-score | Best official likelihood | Mean official likelihood | Best victim rate | Pairwise Regret_QD obs | Decision |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")

        def _variant_row(label: str, payload: dict[str, Any], regret_payload: dict[str, Any], decision: str) -> str | None:
            if not payload.get("summary"):
                return None
            row = next(
                (
                    item
                    for item in payload["summary"]
                    if str(item.get("algorithm", "")).startswith("md_qd_swarm")
                ),
                payload["summary"][0],
            )
            regret = next(
                (
                    item
                    for item in regret_payload.get("aggregate", [])
                    if str(item.get("algorithm", "")).startswith("md_qd_swarm")
                ),
                {},
            )
            return (
                f"| {label} | {row.get('run_count')} | "
                f"{float(row.get('archive_cells_mean', 0.0)):.4f} +/- {float(row.get('archive_cells_std', 0.0)):.4f} | "
                f"{float(row.get('qd_score_mean', 0.0)):.4f} +/- {float(row.get('qd_score_std', 0.0)):.4f} | "
                f"{float(row.get('best_official_likelihood_mean', 0.0)):.6f} +/- {float(row.get('best_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('mean_official_likelihood_mean', 0.0)):.6f} +/- {float(row.get('mean_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('best_victim_rate_mean', 0.0)):.4f} | "
                f"{float(regret.get('regret_qd_observable_mean', 0.0)):.4f} | "
                f"{decision} |"
            )

        for item in [
            _variant_row("scout-refine pop16", patch45, patch45_regret, "best current MD-QD official-driver variant; still trails random regret"),
            _variant_row("balanced scout-refine pop16", patch46, patch46_regret, "rejected as default; refinement hurts coverage"),
            _variant_row("scout-refine pop16 budget 72", patch47, patch47_regret, "kept; first staged official-driver run with lower MD-QD observable archive regret than random"),
        ]:
            if item:
                lines.append(item)
        lines.append("- Decision: Patch45 narrows the official-driver archive-regret gap but does not beat random; Patch46 confirms that too much refinement reintroduces coverage regret; Patch47 is the first staged budget-72 official-driver result where MD-QD has lower observable archive regret than random, while random still leads best official likelihood and cell-quality regret.")
    archive_regret = report.get("high_fidelity_archive_regret") or {}
    if archive_regret.get("aggregate"):
        lines.extend(["", "### High-Fidelity Archive-Regret Proxy", ""])
        lines.append("| Algorithm | Runs | QD_H(A_B) | QD_H(A*_obs) | Regret_QD obs | Coverage regret | Cell-quality regret | Prior top-k regret |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for row in archive_regret.get("aggregate", []):
            lines.append(
                f"| {row.get('algorithm')} | {row.get('run_count')} | "
                f"{float(row.get('qd_h_observable_mean', 0.0)):.4f} +/- "
                f"{float(row.get('qd_h_observable_std', 0.0)):.4f} | "
                f"{float(row.get('qd_h_observable_star_mean', 0.0)):.4f} | "
                f"{float(row.get('regret_qd_observable_mean', 0.0)):.4f} | "
                f"{float(row.get('coverage_regret_mean', 0.0)):.4f} | "
                f"{float(row.get('cell_quality_regret_mean', 0.0)):.4f} | "
                f"{float(row.get('prior_topk_regret_mean', 0.0)):.6f} |"
            )
        lines.append("- Decision: this is an observable-union proxy from the small Patch26 official-driver matrix, not the true high-fidelity optimum.")
    patch42_archive_regret = report.get("patch42_high_fidelity_archive_regret") or {}
    if patch42_archive_regret.get("aggregate"):
        lines.extend(["", "### Patch42 High-Fidelity Archive-Regret Proxy", ""])
        lines.append("| Algorithm | Runs | QD_H(A_B) | QD_H(A*_obs) | Regret_QD obs | Coverage regret | Cell-quality regret | Prior top-k regret |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for row in patch42_archive_regret.get("aggregate", []):
            lines.append(
                f"| {row.get('algorithm')} | {row.get('run_count')} | "
                f"{float(row.get('qd_h_observable_mean', 0.0)):.4f} +/- "
                f"{float(row.get('qd_h_observable_std', 0.0)):.4f} | "
                f"{float(row.get('qd_h_observable_star_mean', 0.0)):.4f} | "
                f"{float(row.get('regret_qd_observable_mean', 0.0)):.4f} | "
                f"{float(row.get('coverage_regret_mean', 0.0)):.4f} | "
                f"{float(row.get('cell_quality_regret_mean', 0.0)):.4f} | "
                f"{float(row.get('prior_topk_regret_mean', 0.0)):.6f} |"
            )
        lines.append("- Decision: Patch42 confirms that random has lower observable official-driver archive regret at budget 36, so the next method patch must improve official-driver coverage and cell quality.")
    patch47_archive_regret = report.get("patch47_high_fidelity_archive_regret") or {}
    if patch47_archive_regret.get("aggregate"):
        lines.extend(["", "### Patch47 Budget-72 High-Fidelity Archive-Regret Proxy", ""])
        lines.append("| Algorithm | Runs | QD_H(A_B) | QD_H(A*_obs) | Regret_QD obs | Coverage regret | Cell-quality regret | Prior top-k regret |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for row in patch47_archive_regret.get("aggregate", []):
            lines.append(
                f"| {row.get('algorithm')} | {row.get('run_count')} | "
                f"{float(row.get('qd_h_observable_mean', 0.0)):.4f} +/- "
                f"{float(row.get('qd_h_observable_std', 0.0)):.4f} | "
                f"{float(row.get('qd_h_observable_star_mean', 0.0)):.4f} | "
                f"{float(row.get('regret_qd_observable_mean', 0.0)):.4f} | "
                f"{float(row.get('coverage_regret_mean', 0.0)):.4f} | "
                f"{float(row.get('cell_quality_regret_mean', 0.0)):.4f} | "
                f"{float(row.get('prior_topk_regret_mean', 0.0)):.6f} |"
            )
        lines.append("- Decision: Patch47 shows the first staged per-candidate official SAREnv outer loop where scout-refine pop16 MD-QD lowers observable archive regret versus random at budget 72. The remaining weakness is cell-quality regret and best-likelihood selection.")
    patch48 = report.get("patch48_vetted_official_baselines_b72") or {}
    if patch48.get("summary"):
        lines.extend(["", "### Patch48 Vetted Official-Driver Baselines at Budget 72", ""])
        lines.append("| Algorithm | Runs | Cells | QD-score | Best official likelihood | Mean official likelihood | Best victim rate | Mean area km2 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for row in sorted(
            patch48.get("summary", []),
            key=lambda item: float(item.get("qd_score_mean", 0.0)),
            reverse=True,
        ):
            lines.append(
                f"| {row.get('algorithm')} | {row.get('run_count')} | "
                f"{float(row.get('archive_cells_mean', 0.0)):.4f} +/- {float(row.get('archive_cells_std', 0.0)):.4f} | "
                f"{float(row.get('qd_score_mean', 0.0)):.4f} +/- {float(row.get('qd_score_std', 0.0)):.4f} | "
                f"{float(row.get('best_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('best_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('mean_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('mean_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('best_victim_rate_mean', 0.0)):.4f} | "
                f"{float(row.get('mean_area_km2_mean', 0.0)):.4f} |"
            )
        lines.append("- Decision: Patch48 adds vetted pymoo and pyribs official-driver rows. MD-QD scout-refine pop16 has the best cells/QD-score, while pymoo AGE2/RVEA/NSGA-II are stronger on official likelihood, victim, and area metrics. pyribs CMA-ME is executable but weak under this low-budget mixed-gene setting.")
    patch48_archive_regret = report.get("patch48_high_fidelity_archive_regret") or {}
    if patch48_archive_regret.get("aggregate"):
        lines.extend(["", "### Patch48 Vetted-Baseline High-Fidelity Archive-Regret Proxy", ""])
        lines.append("| Algorithm | Runs | QD_H(A_B) | QD_H(A*_obs) | Regret_QD obs | Coverage regret | Cell-quality regret | Prior top-k regret |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for row in sorted(
            patch48_archive_regret.get("aggregate", []),
            key=lambda item: float(item.get("regret_qd_observable_mean", 0.0)),
        ):
            lines.append(
                f"| {row.get('algorithm')} | {row.get('run_count')} | "
                f"{float(row.get('qd_h_observable_mean', 0.0)):.4f} +/- "
                f"{float(row.get('qd_h_observable_std', 0.0)):.4f} | "
                f"{float(row.get('qd_h_observable_star_mean', 0.0)):.4f} | "
                f"{float(row.get('regret_qd_observable_mean', 0.0)):.4f} | "
                f"{float(row.get('coverage_regret_mean', 0.0)):.4f} | "
                f"{float(row.get('cell_quality_regret_mean', 0.0)):.4f} | "
                f"{float(row.get('prior_topk_regret_mean', 0.0)):.6f} |"
            )
        lines.append("- Decision: Patch48 preserves the MD-QD archive-regret advantage after adding vetted pymoo/pyribs baselines, but it also shows that high-fidelity point quality is better served by pymoo in the current implementation.")
    patch50 = report.get("patch50_mdqd_age2_portfolio_b72") or {}
    if patch50.get("summary"):
        lines.extend(["", "### Patch50 MD-QD plus AGE2 Portfolio at Budget 72", ""])
        lines.append("| Algorithm | Runs | Cells | QD-score | Best official likelihood | Mean official likelihood | Quality-selected likelihood | Best victim rate | Mean area km2 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in sorted(
            patch50.get("summary", []),
            key=lambda item: float(item.get("qd_score_mean", 0.0)),
            reverse=True,
        ):
            lines.append(
                f"| {row.get('algorithm')} | {row.get('run_count')} | "
                f"{float(row.get('archive_cells_mean', 0.0)):.4f} +/- {float(row.get('archive_cells_std', 0.0)):.4f} | "
                f"{float(row.get('qd_score_mean', 0.0)):.4f} +/- {float(row.get('qd_score_std', 0.0)):.4f} | "
                f"{float(row.get('best_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('best_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('mean_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('mean_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('quality_selected_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('quality_selected_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('best_victim_rate_mean', 0.0)):.4f} | "
                f"{float(row.get('mean_area_km2_mean', 0.0)):.4f} |"
            )
        lines.append("- Decision: Patch50 uses a fixed budget split: MD-QD scout-refine builds the descriptor repertoire and a small pymoo AGE2 intensifier improves point quality. It improves QD-score and official likelihood relative to Patch48 MD-QD, with a small mean-cell reduction.")
    patch50_archive_regret = report.get("patch50_high_fidelity_archive_regret") or {}
    if patch50_archive_regret.get("aggregate"):
        lines.extend(["", "### Patch50 Seven-Way High-Fidelity Archive-Regret Proxy", ""])
        lines.append("| Algorithm | Runs | QD_H(A_B) | QD_H(A*_obs) | Regret_QD obs | Coverage regret | Cell-quality regret | Prior top-k regret |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for row in sorted(
            patch50_archive_regret.get("aggregate", []),
            key=lambda item: float(item.get("regret_qd_observable_mean", 0.0)),
        ):
            lines.append(
                f"| {row.get('algorithm')} | {row.get('run_count')} | "
                f"{float(row.get('qd_h_observable_mean', 0.0)):.4f} +/- "
                f"{float(row.get('qd_h_observable_std', 0.0)):.4f} | "
                f"{float(row.get('qd_h_observable_star_mean', 0.0)):.4f} | "
                f"{float(row.get('regret_qd_observable_mean', 0.0)):.4f} | "
                f"{float(row.get('coverage_regret_mean', 0.0)):.4f} | "
                f"{float(row.get('cell_quality_regret_mean', 0.0)):.4f} | "
                f"{float(row.get('prior_topk_regret_mean', 0.0)):.6f} |"
            )
        lines.append("- Decision: Patch50 has the lowest observable seven-way archive regret in the expanded union. The gain comes mainly from lower cell-quality regret and higher official point quality, while coverage regret remains slightly worse than pure MD-QD scout-refine.")
    patch81 = report.get("patch81_coverage_portfolio_b72") or {}
    patch81_regret = report.get("patch81_high_fidelity_archive_regret") or {}
    patch81_decision = report.get("patch81_decision") or {}
    patch82_attribution = report.get("patch82_portfolio_component_attribution") or {}
    patch83 = report.get("patch83_adaptive_portfolio_b72") or {}
    patch83_regret = report.get("patch83_high_fidelity_archive_regret") or {}
    patch83_decision = report.get("patch83_decision") or {}
    patch84 = report.get("patch84_strict_adaptive_portfolio_b72") or {}
    patch84_regret = report.get("patch84_high_fidelity_archive_regret") or {}
    patch84_decision = report.get("patch84_decision") or {}
    patch85 = report.get("patch85_soft_split_adaptive_portfolio_b72") or {}
    patch85_regret = report.get("patch85_high_fidelity_archive_regret") or {}
    patch85_decision = report.get("patch85_decision") or {}
    patch86 = report.get("patch86_region_gain_adaptive_portfolio_b72") or {}
    patch86_regret = report.get("patch86_high_fidelity_archive_regret") or {}
    patch86_decision = report.get("patch86_decision") or {}
    patch87 = report.get("patch87_region_frontier_adaptive_portfolio_b72") or {}
    patch87_regret = report.get("patch87_high_fidelity_archive_regret") or {}
    patch87_decision = report.get("patch87_decision") or {}
    patch88_steering = report.get("patch88_descriptor_steering_error") or {}
    patch89_gain = report.get("patch89_region_gain_prescreen_b72") or {}
    patch89_frontier = report.get("patch89_region_frontier_prescreen_b72") or {}
    patch89_regret = report.get("patch89_high_fidelity_archive_regret") or {}
    patch89_steering = report.get("patch89_prescreen_descriptor_steering") or {}
    patch89_decision = report.get("patch89_decision") or {}
    patch90 = report.get("patch90_target_acquisition_prescreen_b36") or {}
    patch90_regret = report.get("patch90_high_fidelity_archive_regret") or {}
    patch90_steering = report.get("patch90_target_acquisition_descriptor_steering") or {}
    patch90_decision = report.get("patch90_decision") or {}
    patch91 = report.get("patch91_inverse_target_acquisition_b36") or {}
    patch91_regret = report.get("patch91_high_fidelity_archive_regret") or {}
    patch91_steering = report.get("patch91_inverse_target_acquisition_descriptor_steering") or {}
    patch91_decision = report.get("patch91_decision") or {}
    patch92_landing = report.get("patch92_descriptor_landing_learnability") or {}
    patch92_decision = report.get("patch92_decision") or {}
    patch93 = report.get("patch93_learned_target_acquisition_b36") or {}
    patch93_regret = report.get("patch93_high_fidelity_archive_regret") or {}
    patch93_steering = report.get("patch93_learned_target_acquisition_descriptor_steering") or {}
    patch93_decision = report.get("patch93_decision") or {}
    patch94 = report.get("patch94_learned_archive_gain_b36") or {}
    patch94_regret = report.get("patch94_high_fidelity_archive_regret") or {}
    patch94_steering = report.get("patch94_learned_archive_gain_descriptor_steering") or {}
    patch94_decision = report.get("patch94_decision") or {}
    patch94_b72 = report.get("patch94_learned_archive_gain_b72") or {}
    patch94_b72_regret = report.get("patch94_b72_high_fidelity_archive_regret") or {}
    patch94_b72_steering = report.get("patch94_learned_archive_gain_descriptor_steering_b72") or {}
    patch94_b72_decision = report.get("patch94_b72_decision") or {}
    patch99_learnability = report.get("patch99_official_response_learnability") or {}
    patch100_b36 = report.get("patch100_official_response_b36") or {}
    patch100_b36_regret = report.get("patch100_high_fidelity_archive_regret_b36") or {}
    patch100_b36_steering = report.get("patch100_descriptor_steering_b36") or {}
    patch100_b72 = report.get("patch100_official_response_b72") or {}
    patch100_b72_regret = report.get("patch100_high_fidelity_archive_regret_b72") or {}
    patch100_b72_steering = report.get("patch100_descriptor_steering_b72") or {}
    patch100_decision = report.get("patch100_decision") or {}
    patch101_response = report.get("patch101_expanded_official_response_b24") or {}
    patch101_archive_gain = report.get("patch101_expanded_archive_gain_b24") or {}
    patch101_adaptive = report.get("patch101_expanded_adaptive_portfolio_b24") or {}
    patch101_core = report.get("patch101_expanded_core_baselines_b24") or {}
    patch101_regret = report.get("patch101_expanded_high_fidelity_archive_regret_b24") or {}
    patch101_steering = report.get("patch101_expanded_descriptor_steering_b24") or {}
    patch101_decision = report.get("patch101_decision") or {}
    patch103 = report.get("patch103_pvoi_response_b36") or {}
    patch103_regret = report.get("patch103_high_fidelity_archive_regret_core_b36") or {}
    patch103_steering = report.get("patch103_descriptor_steering_b36") or {}
    patch103_decision = report.get("patch103_decision") or {}
    patch104 = report.get("patch104_lcb_response_b36") or {}
    patch104_regret = report.get("patch104_high_fidelity_archive_regret_core_b36") or {}
    patch104_steering = report.get("patch104_descriptor_steering_b36") or {}
    patch104_decision = report.get("patch104_decision") or {}
    patch105_calibration = report.get("patch105_acquisition_surrogate_calibration_b36") or {}
    patch105_decision = report.get("patch105_decision") or {}
    if patch81.get("summary"):
        lines.extend(["", "### Patch81 Coverage-Portfolio Diagnostic at Budget 72", ""])
        lines.append("| Algorithm | Runs | Cells | QD-score | Best official likelihood | Mean official likelihood | Quality-selected likelihood | Best victim rate | Mean area km2 | Regret_QD obs |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        regret_by_algorithm = {
            str(row.get("algorithm")): row for row in patch81_regret.get("aggregate", [])
        }
        for row in sorted(
            patch81.get("summary", []),
            key=lambda item: float(item.get("qd_score_mean", 0.0)),
            reverse=True,
        ):
            algorithm = str(row.get("algorithm"))
            regret_row = regret_by_algorithm.get(algorithm, {})
            lines.append(
                f"| {algorithm} | {row.get('run_count')} | "
                f"{float(row.get('archive_cells_mean', 0.0)):.4f} +/- {float(row.get('archive_cells_std', 0.0)):.4f} | "
                f"{float(row.get('qd_score_mean', 0.0)):.4f} +/- {float(row.get('qd_score_std', 0.0)):.4f} | "
                f"{float(row.get('best_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('best_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('mean_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('mean_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('quality_selected_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('quality_selected_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('best_victim_rate_mean', 0.0)):.4f} | "
                f"{float(row.get('mean_area_km2_mean', 0.0)):.4f} | "
                f"{float(regret_row.get('regret_qd_observable_mean', 0.0)):.4f} |"
            )
        lines.append(
            f"- Decision: `{patch81_decision.get('decision', 'unknown')}`. "
            "Increasing the MD-QD share of the fixed portfolio improves best official likelihood, but worsens cells, QD-score, mean/quality-selected likelihood, and observable archive regret versus Patch50."
        )
    if patch82_attribution.get("aggregate"):
        lines.extend(["", "### Patch82 Portfolio Component Attribution", ""])
        lines.append("| Algorithm | Runs | MD-QD budget | AGE2 budget | Cells | QD-score | MD-QD cells | AGE2 cells | AGE2 unique cells | AGE2 elite cells | AGE2 replacements | Best-likelihood from AGE2 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in sorted(
            patch82_attribution.get("aggregate", []),
            key=lambda item: str(item.get("algorithm")),
        ):
            lines.append(
                f"| {row.get('algorithm')} | {row.get('run_count')} | "
                f"{float(row.get('mdqd_budget_mean', 0.0)):.2f} | "
                f"{float(row.get('intensifier_budget_mean', 0.0)):.2f} | "
                f"{float(row.get('merged_cells_mean', 0.0)):.4f} | "
                f"{float(row.get('merged_qd_score_mean', 0.0)):.4f} | "
                f"{float(row.get('mdqd_component_cells_mean', 0.0)):.4f} | "
                f"{float(row.get('intensifier_component_cells_mean', 0.0)):.4f} | "
                f"{float(row.get('intensifier_unique_cells_mean', 0.0)):.4f} | "
                f"{float(row.get('intensifier_elite_cells_mean', 0.0)):.4f} | "
                f"{float(row.get('intensifier_replacement_cells_mean', 0.0)):.4f} | "
                f"{float(row.get('best_likelihood_from_intensifier_fraction', 0.0)):.4f} |"
            )
        lines.append(
            "- Interpretation: Patch81 cuts the AGE2 intensifier from 16 to 9 evaluations on average. "
            "The attribution shows fewer AGE2 unique cells, elite cells, and replacement cells, explaining why more MD-QD budget alone did not repair portfolio coverage or archive regret."
        )
        for item in patch82_attribution.get("limits", []):
            lines.append(f"- Guard: {item}")
    if patch83.get("summary"):
        lines.extend(["", "### Patch83 Adaptive Portfolio at Budget 72", ""])
        lines.append("| Algorithm | Runs | Cells | QD-score | Best official likelihood | Mean official likelihood | Quality-selected likelihood | Best victim rate | Mean area km2 | Regret_QD obs |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        regret_by_algorithm = {
            str(row.get("algorithm")): row for row in patch83_regret.get("aggregate", [])
        }
        for row in sorted(
            patch83.get("summary", []),
            key=lambda item: float(item.get("qd_score_mean", 0.0)),
            reverse=True,
        ):
            algorithm = str(row.get("algorithm"))
            regret_row = regret_by_algorithm.get(algorithm, {})
            lines.append(
                f"| {algorithm} | {row.get('run_count')} | "
                f"{float(row.get('archive_cells_mean', 0.0)):.4f} +/- {float(row.get('archive_cells_std', 0.0)):.4f} | "
                f"{float(row.get('qd_score_mean', 0.0)):.4f} +/- {float(row.get('qd_score_std', 0.0)):.4f} | "
                f"{float(row.get('best_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('best_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('mean_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('mean_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('quality_selected_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('quality_selected_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('best_victim_rate_mean', 0.0)):.4f} | "
                f"{float(row.get('mean_area_km2_mean', 0.0)):.4f} | "
                f"{float(regret_row.get('regret_qd_observable_mean', 0.0)):.4f} |"
            )
        lines.append(
            f"- Decision: `{patch83_decision.get('decision', 'unknown')}`. "
            "Patch83 improves cells, QD-score, quality-selected likelihood, and observable archive regret versus Patch50/Patch81, while mean likelihood and mean area remain lower than Patch50."
        )
        for item in patch83_decision.get("claim_boundary", []):
            lines.append(f"- Boundary: {item}")
    if patch84.get("summary"):
        lines.extend(["", "### Patch84 Strict Adaptive Portfolio Diagnostic", ""])
        lines.append("| Algorithm | Runs | Cells | QD-score | Best official likelihood | Mean official likelihood | Quality-selected likelihood | Best victim rate | Mean area km2 | Regret_QD obs |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        regret_by_algorithm = {
            str(row.get("algorithm")): row for row in patch84_regret.get("aggregate", [])
        }
        for row in sorted(
            patch84.get("summary", []),
            key=lambda item: float(item.get("best_official_likelihood_mean", 0.0)),
            reverse=True,
        ):
            algorithm = str(row.get("algorithm"))
            regret_row = regret_by_algorithm.get(algorithm, {})
            lines.append(
                f"| {algorithm} | {row.get('run_count')} | "
                f"{float(row.get('archive_cells_mean', 0.0)):.4f} +/- {float(row.get('archive_cells_std', 0.0)):.4f} | "
                f"{float(row.get('qd_score_mean', 0.0)):.4f} +/- {float(row.get('qd_score_std', 0.0)):.4f} | "
                f"{float(row.get('best_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('best_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('mean_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('mean_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('quality_selected_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('quality_selected_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('best_victim_rate_mean', 0.0)):.4f} | "
                f"{float(row.get('mean_area_km2_mean', 0.0)):.4f} | "
                f"{float(regret_row.get('regret_qd_observable_mean', 0.0)):.4f} |"
            )
        lines.append(
            f"- Decision: `{patch84_decision.get('decision', 'unknown')}`. "
            "Patch84 triggers both continuation and stop branches, but the stricter global gate worsens cells, QD-score, coverage regret, and observable archive regret versus Patch83. It is a stop-branch diagnostic, not the default portfolio."
        )
        for item in patch84_decision.get("claim_boundary", []):
            lines.append(f"- Boundary: {item}")
    if patch85.get("summary"):
        lines.extend(["", "### Patch85 Soft-Split Adaptive Portfolio Diagnostic", ""])
        lines.append("| Algorithm | Runs | Cells | QD-score | Best official likelihood | Mean official likelihood | Quality-selected likelihood | Best victim rate | Mean area km2 | Regret_QD obs |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        regret_by_algorithm = {
            str(row.get("algorithm")): row for row in patch85_regret.get("aggregate", [])
        }
        for row in sorted(
            patch85.get("summary", []),
            key=lambda item: float(item.get("qd_score_mean", 0.0)),
            reverse=True,
        ):
            algorithm = str(row.get("algorithm"))
            regret_row = regret_by_algorithm.get(algorithm, {})
            lines.append(
                f"| {algorithm} | {row.get('run_count')} | "
                f"{float(row.get('archive_cells_mean', 0.0)):.4f} +/- {float(row.get('archive_cells_std', 0.0)):.4f} | "
                f"{float(row.get('qd_score_mean', 0.0)):.4f} +/- {float(row.get('qd_score_std', 0.0)):.4f} | "
                f"{float(row.get('best_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('best_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('mean_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('mean_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('quality_selected_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('quality_selected_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('best_victim_rate_mean', 0.0)):.4f} | "
                f"{float(row.get('mean_area_km2_mean', 0.0)):.4f} | "
                f"{float(regret_row.get('regret_qd_observable_mean', 0.0)):.4f} |"
            )
        lines.append(
            f"- Decision: `{patch85_decision.get('decision', 'unknown')}`. "
            "Patch85 softens Patch84's stop branch and slightly improves strict-threshold archive behavior, but remains worse than Patch83 and Patch50 on observable archive regret."
        )
        for item in patch85_decision.get("claim_boundary", []):
            lines.append(f"- Boundary: {item}")
    if patch86.get("summary"):
        lines.extend(["", "### Patch86 Region-Gain Adaptive Portfolio Diagnostic", ""])
        lines.append("| Algorithm | Runs | Cells | QD-score | Best official likelihood | Mean official likelihood | Quality-selected likelihood | Best victim rate | Mean area km2 | Regret_QD obs |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        regret_by_algorithm = {
            str(row.get("algorithm")): row for row in patch86_regret.get("aggregate", [])
        }
        for row in sorted(
            patch86.get("summary", []),
            key=lambda item: float(item.get("qd_score_mean", 0.0)),
            reverse=True,
        ):
            algorithm = str(row.get("algorithm"))
            regret_row = regret_by_algorithm.get(algorithm, {})
            lines.append(
                f"| {algorithm} | {row.get('run_count')} | "
                f"{float(row.get('archive_cells_mean', 0.0)):.4f} +/- {float(row.get('archive_cells_std', 0.0)):.4f} | "
                f"{float(row.get('qd_score_mean', 0.0)):.4f} +/- {float(row.get('qd_score_std', 0.0)):.4f} | "
                f"{float(row.get('best_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('best_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('mean_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('mean_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('quality_selected_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('quality_selected_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('best_victim_rate_mean', 0.0)):.4f} | "
                f"{float(row.get('mean_area_km2_mean', 0.0)):.4f} | "
                f"{float(regret_row.get('regret_qd_observable_mean', 0.0)):.4f} |"
            )
        diag = ((patch86_decision.get("mechanism") or {}).get("continuation_diagnostics") or {})
        lines.append(
            f"- Decision: `{patch86_decision.get('decision', 'unknown')}`. "
            "Patch86 makes descriptor-region continuation executable, but it lowers archive cells, QD-score, quality-selected likelihood, and observable archive regret versus Patch83."
        )
        if diag:
            lines.append(
                f"- Steering diagnostic: target-cell hit rate `{float(diag.get('target_cell_hit_rate', 0.0)):.4f}`, "
                f"archive-update rate `{float(diag.get('archive_update_rate', 0.0)):.4f}` over "
                f"`{int(diag.get('continuation_records', 0))}` continuation records."
            )
        for item in patch86_decision.get("claim_boundary", []):
            lines.append(f"- Boundary: {item}")
    if patch87.get("summary"):
        lines.extend(["", "### Patch87 Region-Frontier Adaptive Portfolio Diagnostic", ""])
        lines.append("| Algorithm | Runs | Cells | QD-score | Best official likelihood | Mean official likelihood | Quality-selected likelihood | Best victim rate | Mean area km2 | Regret_QD obs |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        regret_by_algorithm = {
            str(row.get("algorithm")): row for row in patch87_regret.get("aggregate", [])
        }
        for row in sorted(
            patch87.get("summary", []),
            key=lambda item: float(item.get("qd_score_mean", 0.0)),
            reverse=True,
        ):
            algorithm = str(row.get("algorithm"))
            regret_row = regret_by_algorithm.get(algorithm, {})
            lines.append(
                f"| {algorithm} | {row.get('run_count')} | "
                f"{float(row.get('archive_cells_mean', 0.0)):.4f} +/- {float(row.get('archive_cells_std', 0.0)):.4f} | "
                f"{float(row.get('qd_score_mean', 0.0)):.4f} +/- {float(row.get('qd_score_std', 0.0)):.4f} | "
                f"{float(row.get('best_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('best_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('mean_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('mean_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('quality_selected_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('quality_selected_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('best_victim_rate_mean', 0.0)):.4f} | "
                f"{float(row.get('mean_area_km2_mean', 0.0)):.4f} | "
                f"{float(regret_row.get('regret_qd_observable_mean', 0.0)):.4f} |"
            )
        diag = ((patch87_decision.get("mechanism") or {}).get("continuation_diagnostics") or {})
        lines.append(
            f"- Decision: `{patch87_decision.get('decision', 'unknown')}`. "
            "Patch87 improves several point metrics over Patch86, but still fails the archive-objective guard versus Patch83 and Patch50."
        )
        if diag:
            lines.append(
                f"- Steering diagnostic: selected-frontier hit rate `{float(diag.get('frontier_selected_hit_rate', 0.0)):.4f}` "
                f"over `{int(diag.get('frontier_records', 0))}` frontier records; "
                f"overall target-cell hit rate `{float(diag.get('target_cell_hit_rate', 0.0)):.4f}`."
            )
        for item in patch87_decision.get("claim_boundary", []):
            lines.append(f"- Boundary: {item}")
    if patch88_steering.get("aggregate"):
        lines.extend(["", "### Patch88 Descriptor Steering Error Audit", ""])
        lines.append("| Algorithm | Runs | Records | Target-hit rate | Selected-hit rate | Frontier records | Frontier-hit rate | Archive-update rate | Mean selected-cell distance |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in patch88_steering.get("aggregate", []):
            lines.append(
                f"| {row.get('algorithm')} | {row.get('run_count')} | "
                f"{int(row.get('records_sum', 0))} | "
                f"{float(row.get('pooled_target_cell_hit_rate', 0.0)):.4f} | "
                f"{float(row.get('pooled_selected_target_cell_hit_rate', 0.0)):.4f} | "
                f"{int(row.get('frontier_records_sum', 0))} | "
                f"{float(row.get('pooled_frontier_selected_hit_rate', 0.0)):.4f} | "
                f"{float(row.get('pooled_archive_update_rate', 0.0)):.4f} | "
                f"{float(row.get('selected_target_cell_distance_mean_mean', 0.0)):.4f} |"
            )
        lines.append(
            "- Interpretation: Patch88 makes the Patch86/Patch87 failure mechanical. "
            "Continuation can produce target-cell hits, but archive-update rate remains low; the frontier branch does not realize selected frontier cells in this metadata."
        )
        for item in patch88_steering.get("limits", []):
            lines.append(f"- Guard: {item}")
    if patch89_gain.get("summary") or patch89_frontier.get("summary"):
        lines.extend(["", "### Patch89 Descriptor Pre-Screened Region Continuation", ""])
        lines.append("| Variant | Runs | Cells | QD-score | Best official likelihood | Mean official likelihood | Quality-selected likelihood | Best victim rate | Mean area km2 | Regret_QD obs |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        regret_by_algorithm = {
            str(row.get("algorithm")): row for row in patch89_regret.get("aggregate", [])
        }
        for payload in [patch89_gain, patch89_frontier]:
            for row in payload.get("summary", []):
                algorithm = str(row.get("algorithm"))
                regret_row = regret_by_algorithm.get(algorithm, {})
                lines.append(
                    f"| {algorithm} | {row.get('run_count')} | "
                    f"{float(row.get('archive_cells_mean', 0.0)):.4f} +/- {float(row.get('archive_cells_std', 0.0)):.4f} | "
                    f"{float(row.get('qd_score_mean', 0.0)):.4f} +/- {float(row.get('qd_score_std', 0.0)):.4f} | "
                    f"{float(row.get('best_official_likelihood_mean', 0.0)):.6f} +/- "
                    f"{float(row.get('best_official_likelihood_std', 0.0)):.6f} | "
                    f"{float(row.get('mean_official_likelihood_mean', 0.0)):.6f} +/- "
                    f"{float(row.get('mean_official_likelihood_std', 0.0)):.6f} | "
                    f"{float(row.get('quality_selected_official_likelihood_mean', 0.0)):.6f} +/- "
                    f"{float(row.get('quality_selected_official_likelihood_std', 0.0)):.6f} | "
                    f"{float(row.get('best_victim_rate_mean', 0.0)):.4f} | "
                    f"{float(row.get('mean_area_km2_mean', 0.0)):.4f} | "
                    f"{float(regret_row.get('regret_qd_observable_mean', 0.0)):.4f} |"
                )
        if patch89_steering.get("aggregate"):
            lines.extend(["", "Patch89 steering diagnostic:", ""])
            lines.append("| Variant | Records | Target-hit rate | Selected-hit rate | Frontier-hit rate | Archive-update rate | Prescreen predicted-hit rate |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for row in patch89_steering.get("aggregate", []):
                lines.append(
                    f"| {row.get('algorithm')} | {int(row.get('records_sum', 0))} | "
                    f"{float(row.get('pooled_target_cell_hit_rate', 0.0)):.4f} | "
                    f"{float(row.get('pooled_selected_target_cell_hit_rate', 0.0)):.4f} | "
                    f"{float(row.get('pooled_frontier_selected_hit_rate', 0.0)):.4f} | "
                    f"{float(row.get('pooled_archive_update_rate', 0.0)):.4f} | "
                    f"{float(row.get('pooled_prescreen_selected_predicted_hit_rate', 0.0)):.4f} |"
                )
        lines.append(
            f"- Decision: `{patch89_decision.get('decision', 'unknown')}`. "
            "Patch89 improves some mechanism-level steering/update diagnostics, but it does not beat Patch83 on cells, QD-score, or observable archive regret; Patch83 remains the default."
        )
        for item in patch89_decision.get("claim_boundary", []):
            lines.append(f"- Boundary: {item}")
    if patch90.get("summary"):
        lines.extend(["", "### Patch90 Target-Acquisition Pre-Screen Diagnostic", ""])
        lines.append("| Algorithm | Runs | Cells | QD-score | Best official likelihood | Mean official likelihood | Quality-selected likelihood | Best victim rate | Mean area km2 | Regret_QD obs |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        regret_by_algorithm = {
            str(row.get("algorithm")): row for row in patch90_regret.get("aggregate", [])
        }
        for row in patch90.get("summary", []):
            algorithm = str(row.get("algorithm"))
            regret_row = regret_by_algorithm.get(algorithm, {})
            lines.append(
                f"| {algorithm} | {row.get('run_count')} | "
                f"{float(row.get('archive_cells_mean', 0.0)):.4f} +/- {float(row.get('archive_cells_std', 0.0)):.4f} | "
                f"{float(row.get('qd_score_mean', 0.0)):.4f} +/- {float(row.get('qd_score_std', 0.0)):.4f} | "
                f"{float(row.get('best_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('best_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('mean_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('mean_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('quality_selected_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('quality_selected_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('best_victim_rate_mean', 0.0)):.4f} | "
                f"{float(row.get('mean_area_km2_mean', 0.0)):.4f} | "
                f"{float(regret_row.get('regret_qd_observable_mean', 0.0)):.4f} |"
            )
        if patch90_steering.get("aggregate"):
            lines.extend(["", "Patch90 steering diagnostic:", ""])
            lines.append("| Algorithm | Records | Target-hit rate | Frontier-hit rate | Archive-update rate | Prescreen predicted-hit rate |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for row in patch90_steering.get("aggregate", []):
                lines.append(
                    f"| {row.get('algorithm')} | {int(row.get('records_sum', 0))} | "
                    f"{float(row.get('pooled_target_cell_hit_rate', 0.0)):.4f} | "
                    f"{float(row.get('pooled_frontier_selected_hit_rate', 0.0)):.4f} | "
                    f"{float(row.get('pooled_archive_update_rate', 0.0)):.4f} | "
                    f"{float(row.get('pooled_prescreen_selected_predicted_hit_rate', 0.0)):.4f} |"
                )
        lines.append(
            f"- Decision: `{patch90_decision.get('decision', 'unknown')}`. "
            "Patch90 changes target acquisition but worsens cells, QD-score, and observable archive regret at budget 36, so it is not scaled to budget 72."
        )
    if patch91.get("summary"):
        lines.extend(["", "### Patch91 Inverse Target-Acquisition Diagnostic", ""])
        lines.append("| Algorithm | Runs | Cells | QD-score | Best official likelihood | Mean official likelihood | Quality-selected likelihood | Best victim rate | Mean area km2 | Regret_QD obs |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        regret_by_algorithm = {
            str(row.get("algorithm")): row for row in patch91_regret.get("aggregate", [])
        }
        for row in patch91.get("summary", []):
            algorithm = str(row.get("algorithm"))
            regret_row = regret_by_algorithm.get(algorithm, {})
            lines.append(
                f"| {algorithm} | {row.get('run_count')} | "
                f"{float(row.get('archive_cells_mean', 0.0)):.4f} +/- {float(row.get('archive_cells_std', 0.0)):.4f} | "
                f"{float(row.get('qd_score_mean', 0.0)):.4f} +/- {float(row.get('qd_score_std', 0.0)):.4f} | "
                f"{float(row.get('best_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('best_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('mean_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('mean_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('quality_selected_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('quality_selected_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('best_victim_rate_mean', 0.0)):.4f} | "
                f"{float(row.get('mean_area_km2_mean', 0.0)):.4f} | "
                f"{float(regret_row.get('regret_qd_observable_mean', 0.0)):.4f} |"
            )
        if patch91_steering.get("aggregate"):
            lines.extend(["", "Patch91 steering diagnostic:", ""])
            lines.append("| Algorithm | Records | Target-hit rate | Frontier-hit rate | Archive-update rate | Prescreen predicted-hit rate | Mean selected-cell distance |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for row in patch91_steering.get("aggregate", []):
                lines.append(
                    f"| {row.get('algorithm')} | {int(row.get('records_sum', 0))} | "
                    f"{float(row.get('pooled_target_cell_hit_rate', 0.0)):.4f} | "
                    f"{float(row.get('pooled_frontier_selected_hit_rate', 0.0)):.4f} | "
                    f"{float(row.get('pooled_archive_update_rate', 0.0)):.4f} | "
                    f"{float(row.get('pooled_prescreen_selected_predicted_hit_rate', 0.0)):.4f} | "
                    f"{float(row.get('selected_target_cell_distance_mean_mean', 0.0)):.4f} |"
                )
        lines.append(
            f"- Decision: `{patch91_decision.get('decision', 'unknown')}`. "
            "Patch91's kNN inverse proposal does not solve target landing; target-hit remains zero, archive-update rate falls, and observable archive regret worsens, so it is not scaled to budget 72."
        )
    if patch92_landing.get("models"):
        lines.extend(["", "### Patch92 Descriptor Landing Learnability Audit", ""])
        lines.append("| CV mode | Model | Exact cell accuracy | L1<=1 accuracy | Mean L1 distance |")
        lines.append("|---|---|---:|---:|---:|")
        for row in patch92_landing.get("models", []) + patch92_landing.get("group_family_models", []):
            lines.append(
                f"| {row.get('cv_mode')} | {row.get('model')} | "
                f"{float(row.get('exact_cell_accuracy_mean', 0.0)):.4f} +/- "
                f"{float(row.get('exact_cell_accuracy_std', 0.0)):.4f} | "
                f"{float(row.get('neighbor_l1_le_1_accuracy_mean', 0.0)):.4f} +/- "
                f"{float(row.get('neighbor_l1_le_1_accuracy_std', 0.0)):.4f} | "
                f"{float(row.get('mean_l1_cell_distance_mean', 0.0)):.4f} |"
            )
        dataset = patch92_landing.get("dataset") or {}
        cell_summary = patch92_landing.get("cell_summary") or {}
        lines.append(
            f"- Dataset: `{dataset.get('kept_record_count')}` deduplicated records from "
            f"`{dataset.get('input_path_count')}` files, `{cell_summary.get('unique_cell_count')}` occupied cells."
        )
        lines.append(
            f"- Decision: `{patch92_decision.get('decision', 'unknown')}`. "
            "Patch92 is learnability evidence, not an optimizer result; it authorizes only a guarded learned-ranker probe with archive-regret guardrails."
        )
    if patch93.get("summary"):
        lines.extend(["", "### Patch93 Learned Target-Acquisition Diagnostic", ""])
        lines.append("| Algorithm | Runs | Cells | QD-score | Best official likelihood | Mean official likelihood | Quality-selected likelihood | Best victim rate | Mean area km2 | Regret_QD obs |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        regret_by_algorithm = {
            str(row.get("algorithm")): row for row in patch93_regret.get("aggregate", [])
        }
        for row in patch93.get("summary", []):
            algorithm = str(row.get("algorithm"))
            regret_row = regret_by_algorithm.get(algorithm, {})
            lines.append(
                f"| {algorithm} | {row.get('run_count')} | "
                f"{float(row.get('archive_cells_mean', 0.0)):.4f} +/- {float(row.get('archive_cells_std', 0.0)):.4f} | "
                f"{float(row.get('qd_score_mean', 0.0)):.4f} +/- {float(row.get('qd_score_std', 0.0)):.4f} | "
                f"{float(row.get('best_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('best_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('mean_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('mean_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('quality_selected_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('quality_selected_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('best_victim_rate_mean', 0.0)):.4f} | "
                f"{float(row.get('mean_area_km2_mean', 0.0)):.4f} | "
                f"{float(regret_row.get('regret_qd_observable_mean', 0.0)):.4f} |"
            )
        if patch93_steering.get("aggregate"):
            lines.extend(["", "Patch93 steering diagnostic:", ""])
            lines.append("| Algorithm | Records | Target-hit rate | Frontier-hit rate | Archive-update rate | Prescreen predicted-hit rate | Prescreen any-hit rate | Mean selected-cell distance |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
            for row in patch93_steering.get("aggregate", []):
                lines.append(
                    f"| {row.get('algorithm')} | {int(row.get('records_sum', 0))} | "
                    f"{float(row.get('pooled_target_cell_hit_rate', 0.0)):.4f} | "
                    f"{float(row.get('pooled_frontier_selected_hit_rate', 0.0)):.4f} | "
                    f"{float(row.get('pooled_archive_update_rate', 0.0)):.4f} | "
                    f"{float(row.get('pooled_prescreen_selected_predicted_hit_rate', 0.0)):.4f} | "
                    f"{float(row.get('pooled_prescreen_any_candidate_hit_rate', 0.0)):.4f} | "
                    f"{float(row.get('selected_target_cell_distance_mean_mean', 0.0)):.4f} |"
                )
        lines.append(
            f"- Decision: `{patch93_decision.get('decision', 'unknown')}`. "
            "Patch93 improves over Patch90/Patch91 but still trails random and Patch80 gated-PVOI on the full b36 archive-regret union, so it remains a diagnostic and is not scaled to budget 72."
        )
    if patch94.get("summary"):
        lines.extend(["", "### Patch94 Learned Archive-Gain Acquisition Diagnostic", ""])
        lines.append("| Algorithm | Runs | Cells | QD-score | Best official likelihood | Mean official likelihood | Quality-selected likelihood | Best victim rate | Mean area km2 | Regret_QD obs |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        regret_by_algorithm = {
            str(row.get("algorithm")): row for row in patch94_regret.get("aggregate", [])
        }
        for row in patch94.get("summary", []):
            algorithm = str(row.get("algorithm"))
            regret_row = regret_by_algorithm.get(algorithm, {})
            lines.append(
                f"| {algorithm} | {row.get('run_count')} | "
                f"{float(row.get('archive_cells_mean', 0.0)):.4f} +/- {float(row.get('archive_cells_std', 0.0)):.4f} | "
                f"{float(row.get('qd_score_mean', 0.0)):.4f} +/- {float(row.get('qd_score_std', 0.0)):.4f} | "
                f"{float(row.get('best_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('best_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('mean_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('mean_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('quality_selected_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('quality_selected_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('best_victim_rate_mean', 0.0)):.4f} | "
                f"{float(row.get('mean_area_km2_mean', 0.0)):.4f} | "
                f"{float(regret_row.get('regret_qd_observable_mean', 0.0)):.4f} |"
            )
        if patch94_steering.get("aggregate"):
            lines.extend(["", "Patch94 steering diagnostic:", ""])
            lines.append("| Algorithm | Records | Target-hit rate | Frontier-hit rate | Archive-update rate | Prescreen predicted-hit rate | Prescreen any-hit rate | Mean selected-cell distance |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
            for row in patch94_steering.get("aggregate", []):
                lines.append(
                    f"| {row.get('algorithm')} | {int(row.get('records_sum', 0))} | "
                    f"{float(row.get('pooled_target_cell_hit_rate', 0.0)):.4f} | "
                    f"{float(row.get('pooled_frontier_selected_hit_rate', 0.0)):.4f} | "
                    f"{float(row.get('pooled_archive_update_rate', 0.0)):.4f} | "
                    f"{float(row.get('pooled_prescreen_selected_predicted_hit_rate', 0.0)):.4f} | "
                    f"{float(row.get('pooled_prescreen_any_candidate_hit_rate', 0.0)):.4f} | "
                    f"{float(row.get('selected_target_cell_distance_mean_mean', 0.0)):.4f} |"
                )
        lines.append(
            f"- Decision: `{patch94_decision.get('decision', 'unknown')}`. "
            "Patch94 is the first b36 learned continuation in this sequence to beat random, Patch80, and Patch93 on the full observable archive-regret union. It remains a diagnostic until a budget-72, five-seed comparison confirms that it can replace Patch83."
        )
    if patch94_b72.get("summary"):
        lines.extend(["", "### Patch94 Learned Archive-Gain Acquisition Budget-72 Confirmation", ""])
        lines.append("| Algorithm | Runs | Cells | QD-score | Best official likelihood | Mean official likelihood | Quality-selected likelihood | Best victim rate | Mean area km2 | Regret_QD obs |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        regret_by_algorithm = {
            str(row.get("algorithm")): row for row in patch94_b72_regret.get("aggregate", [])
        }
        for row in patch94_b72.get("summary", []):
            algorithm = str(row.get("algorithm"))
            regret_row = regret_by_algorithm.get(algorithm, {})
            lines.append(
                f"| {algorithm} | {row.get('run_count')} | "
                f"{float(row.get('archive_cells_mean', 0.0)):.4f} +/- {float(row.get('archive_cells_std', 0.0)):.4f} | "
                f"{float(row.get('qd_score_mean', 0.0)):.4f} +/- {float(row.get('qd_score_std', 0.0)):.4f} | "
                f"{float(row.get('best_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('best_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('mean_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('mean_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('quality_selected_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('quality_selected_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('best_victim_rate_mean', 0.0)):.4f} | "
                f"{float(row.get('mean_area_km2_mean', 0.0)):.4f} | "
                f"{float(regret_row.get('regret_qd_observable_mean', 0.0)):.4f} |"
            )
        if patch94_b72_steering.get("aggregate"):
            lines.extend(["", "Patch94 b72 steering diagnostic:", ""])
            lines.append("| Algorithm | Records | Target-hit rate | Frontier-hit rate | Archive-update rate | Prescreen predicted-hit rate | Prescreen any-hit rate | Mean selected-cell distance |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
            for row in patch94_b72_steering.get("aggregate", []):
                lines.append(
                    f"| {row.get('algorithm')} | {int(row.get('records_sum', 0))} | "
                    f"{float(row.get('pooled_target_cell_hit_rate', 0.0)):.4f} | "
                    f"{float(row.get('pooled_frontier_selected_hit_rate', 0.0)):.4f} | "
                    f"{float(row.get('pooled_archive_update_rate', 0.0)):.4f} | "
                    f"{float(row.get('pooled_prescreen_selected_predicted_hit_rate', 0.0)):.4f} | "
                    f"{float(row.get('pooled_prescreen_any_candidate_hit_rate', 0.0)):.4f} | "
                    f"{float(row.get('selected_target_cell_distance_mean_mean', 0.0)):.4f} |"
                )
        lines.append(
            f"- Decision: `{patch94_b72_decision.get('decision', 'unknown')}`. "
            "Patch94 passes the budget-72 archive-objective guard and supersedes Patch83 for the SAREnv official-driver archive objective, while retaining a point-quality caveat and zero target/frontier-hit caveat."
        )
    if patch99_learnability.get("metrics"):
        lines.extend(["", "### Patch99 Official-Response Learnability Audit", ""])
        lines.append("| CV mode | Target | Model | MAE | Pearson |")
        lines.append("|---|---|---|---:|---:|")
        interesting = {
            ("group_family", "quality"),
            ("group_family", "official_likelihood"),
            ("group_family", "official_area_km2"),
        }
        for row in patch99_learnability.get("metrics", []):
            key = (str(row.get("cv_mode")), str(row.get("target")))
            if key not in interesting:
                continue
            lines.append(
                f"| {row.get('cv_mode')} | {row.get('target')} | {row.get('model')} | "
                f"{float(row.get('mae_mean', 0.0)):.6f} +/- {float(row.get('mae_std', 0.0)):.6f} | "
                f"{float(row.get('pearson_mean', 0.0)):.4f} +/- {float(row.get('pearson_std', 0.0)):.4f} |"
            )
        dataset = patch99_learnability.get("dataset") or {}
        lines.append(
            f"- Dataset: `{dataset.get('kept_record_count')}` deduplicated official-driver records from "
            f"`{dataset.get('input_path_count')}` files."
        )
        lines.append(
            f"- Recommendation: `{patch99_learnability.get('recommendation', 'unknown')}`. "
            "Grouped-holdout response prediction is strong enough to justify a guarded online acquisition test, not a replacement for official evaluation."
        )
    if patch100_b36.get("summary"):
        lines.extend(["", "### Patch100 Official-Response Surrogate Diagnostic", ""])
        lines.append("| Algorithm | Budget | Runs | Cells | QD-score | Best official likelihood | Mean official likelihood | Quality-selected likelihood | Best victim rate | Mean area km2 | Regret_QD obs |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        regret_by_algorithm = {
            str(row.get("algorithm")): row for row in patch100_b36_regret.get("aggregate", [])
        }
        for row in patch100_b36.get("summary", []):
            algorithm = str(row.get("algorithm"))
            regret_row = regret_by_algorithm.get(algorithm, {})
            lines.append(
                f"| {algorithm} | {int(patch100_b36.get('budget', 0))} | {row.get('run_count')} | "
                f"{float(row.get('archive_cells_mean', 0.0)):.4f} +/- {float(row.get('archive_cells_std', 0.0)):.4f} | "
                f"{float(row.get('qd_score_mean', 0.0)):.4f} +/- {float(row.get('qd_score_std', 0.0)):.4f} | "
                f"{float(row.get('best_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('best_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('mean_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('mean_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('quality_selected_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('quality_selected_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('best_victim_rate_mean', 0.0)):.4f} | "
                f"{float(row.get('mean_area_km2_mean', 0.0)):.4f} | "
                f"{float(regret_row.get('regret_qd_observable_mean', 0.0)):.4f} |"
            )
        if patch100_b36_steering.get("aggregate"):
            lines.extend(["", "Patch100 b36 steering diagnostic:", ""])
            lines.append("| Algorithm | Records | Target-hit rate | Frontier-hit rate | Archive-update rate | Prescreen predicted-hit rate | Prescreen any-hit rate |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for row in patch100_b36_steering.get("aggregate", []):
                lines.append(
                    f"| {row.get('algorithm')} | {int(row.get('records_sum', 0))} | "
                    f"{float(row.get('pooled_target_cell_hit_rate', 0.0)):.4f} | "
                    f"{float(row.get('pooled_frontier_selected_hit_rate', 0.0)):.4f} | "
                    f"{float(row.get('pooled_archive_update_rate', 0.0)):.4f} | "
                    f"{float(row.get('pooled_prescreen_selected_predicted_hit_rate', 0.0)):.4f} | "
                    f"{float(row.get('pooled_prescreen_any_candidate_hit_rate', 0.0)):.4f} |"
                )
    if patch100_b72.get("summary"):
        lines.extend(["", "### Patch100 Official-Response Surrogate Budget-72 Confirmation", ""])
        lines.append("| Algorithm | Runs | Cells | QD-score | Best official likelihood | Mean official likelihood | Quality-selected likelihood | Best victim rate | Mean area km2 | Regret_QD obs |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        regret_by_algorithm = {
            str(row.get("algorithm")): row for row in patch100_b72_regret.get("aggregate", [])
        }
        for row in patch100_b72.get("summary", []):
            algorithm = str(row.get("algorithm"))
            regret_row = regret_by_algorithm.get(algorithm, {})
            lines.append(
                f"| {algorithm} | {row.get('run_count')} | "
                f"{float(row.get('archive_cells_mean', 0.0)):.4f} +/- {float(row.get('archive_cells_std', 0.0)):.4f} | "
                f"{float(row.get('qd_score_mean', 0.0)):.4f} +/- {float(row.get('qd_score_std', 0.0)):.4f} | "
                f"{float(row.get('best_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('best_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('mean_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('mean_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('quality_selected_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('quality_selected_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('best_victim_rate_mean', 0.0)):.4f} | "
                f"{float(row.get('mean_area_km2_mean', 0.0)):.4f} | "
                f"{float(regret_row.get('regret_qd_observable_mean', 0.0)):.4f} |"
            )
        if patch100_b72_steering.get("aggregate"):
            lines.extend(["", "Patch100 b72 steering diagnostic:", ""])
            lines.append("| Algorithm | Records | Target-hit rate | Frontier-hit rate | Archive-update rate | Prescreen predicted-hit rate | Prescreen any-hit rate |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for row in patch100_b72_steering.get("aggregate", []):
                lines.append(
                    f"| {row.get('algorithm')} | {int(row.get('records_sum', 0))} | "
                    f"{float(row.get('pooled_target_cell_hit_rate', 0.0)):.4f} | "
                    f"{float(row.get('pooled_frontier_selected_hit_rate', 0.0)):.4f} | "
                    f"{float(row.get('pooled_archive_update_rate', 0.0)):.4f} | "
                    f"{float(row.get('pooled_prescreen_selected_predicted_hit_rate', 0.0)):.4f} | "
                    f"{float(row.get('pooled_prescreen_any_candidate_hit_rate', 0.0)):.4f} |"
                )
        lines.append(
            f"- Decision: `{patch100_decision.get('decision', 'unknown')}`. "
            "Patch100 supersedes Patch94 on the current SAREnv official-driver archive objective and repairs the quality-selected likelihood caveat, while preserving caveats on best likelihood, mean likelihood/area, and zero target/frontier-hit rates."
        )
        for item in patch100_decision.get("claim_boundaries", []):
            lines.append(f"- Boundary: {item}")
    if patch101_regret.get("aggregate"):
        lines.extend(["", "### Patch101 Expanded Official-Driver Stress Diagnostic", ""])
        lines.append(
            "Patch101 reruns a small b24/3-seed stress test under `F3_full_train`, "
            "which activates the expanded SAREnv official-driver dataset/size mix."
        )
        lines.append("")
        lines.append("| Algorithm | Runs | Cells | QD-score | Regret_QD obs | Best official likelihood | Quality-selected likelihood |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        quality_by_algorithm: dict[str, dict[str, Any]] = {}
        for payload in [patch101_response, patch101_archive_gain, patch101_adaptive, patch101_core]:
            for row in payload.get("summary", []):
                quality_by_algorithm[str(row.get("algorithm"))] = row
        for row in sorted(
            patch101_regret.get("aggregate", []),
            key=lambda item: float(item.get("regret_qd_observable_mean", 999.0)),
        ):
            algorithm = str(row.get("algorithm"))
            quality_row = quality_by_algorithm.get(algorithm, {})
            lines.append(
                f"| {algorithm} | {row.get('run_count')} | "
                f"{float(row.get('archive_cells_mean', 0.0)):.4f} | "
                f"{float(row.get('qd_h_observable_mean', 0.0)):.4f} | "
                f"{float(row.get('regret_qd_observable_mean', 0.0)):.4f} | "
                f"{float(row.get('best_official_likelihood_mean', 0.0)):.6f} | "
                f"{float(quality_row.get('quality_selected_official_likelihood_mean', 0.0)):.6f} |"
            )
        if patch101_steering.get("aggregate"):
            lines.extend(["", "Patch101 steering diagnostic:", ""])
            lines.append("| Algorithm | Records | Target-hit rate | Frontier-hit rate | Archive-update rate |")
            lines.append("|---|---:|---:|---:|---:|")
            for row in patch101_steering.get("aggregate", []):
                lines.append(
                    f"| {row.get('algorithm')} | {int(row.get('records_sum', 0))} | "
                    f"{float(row.get('pooled_target_cell_hit_rate', 0.0)):.4f} | "
                    f"{float(row.get('pooled_frontier_selected_hit_rate', 0.0)):.4f} | "
                    f"{float(row.get('pooled_archive_update_rate', 0.0)):.4f} |"
                )
        lines.append(
            f"- Decision: `{patch101_decision.get('decision', 'unknown')}`. "
            "Patch100 beats random and the binary adaptive portfolio under expanded official-driver evaluation, "
            "but does not beat Patch94 on observable archive regret; pymoo AGE2 remains the strongest point-quality comparator."
        )
        for item in patch101_decision.get("interpretation", []):
            lines.append(f"- Interpretation: {item}")
    if patch103.get("summary") or patch104.get("summary"):
        lines.extend(["", "### Patch103-Patch104 Response-Acquisition Diagnostics", ""])
        lines.append(
            "Patch103 and Patch104 test whether the Patch100 response surrogate should be altered with "
            "uncertainty-aware PVOI or lower-confidence-bound archive gain. Both are official-driver b36, seeds `7/11/19`."
        )
        lines.append("")
        lines.append(
            "| Method | Comparison union | Cells | QD-score | Quality-selected likelihood | "
            "Regret_QD obs | Archive-update rate | Decision |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---|")
        rows = [
            (
                "Patch100 response",
                "Patch103 core union",
                patch100_b36,
                patch103_regret,
                patch100_b36_steering,
                patch100_decision.get("decision", "current_default"),
            ),
            (
                "Patch100 response",
                "Patch104 core union",
                patch100_b36,
                patch104_regret,
                patch100_b36_steering,
                patch100_decision.get("decision", "current_default"),
            ),
            (
                "Patch103 PVOI response",
                "Patch103 core union",
                patch103,
                patch103_regret,
                patch103_steering,
                patch103_decision.get("decision", "unknown"),
            ),
            (
                "Patch104 LCB response",
                "Patch104 core union",
                patch104,
                patch104_regret,
                patch104_steering,
                patch104_decision.get("decision", "unknown"),
            ),
        ]
        for label, comparison_union, summary_payload, regret_payload, steering_payload, decision in rows:
            if not summary_payload.get("summary"):
                continue
            summary_row = summary_payload.get("summary", [{}])[0]
            algorithm = str(summary_row.get("algorithm"))
            regret_row = {
                str(row.get("algorithm")): row for row in regret_payload.get("aggregate", [])
            }.get(algorithm, {})
            steering_row = {
                str(row.get("algorithm")): row for row in steering_payload.get("aggregate", [])
            }.get(algorithm, {})
            lines.append(
                f"| {label} | "
                f"{comparison_union} | "
                f"{float(summary_row.get('archive_cells_mean', 0.0)):.4f} | "
                f"{float(summary_row.get('qd_score_mean', 0.0)):.4f} | "
                f"{float(summary_row.get('quality_selected_official_likelihood_mean', 0.0)):.6f} | "
                f"{float(regret_row.get('regret_qd_observable_mean', 0.0)):.4f} | "
                f"{float(steering_row.get('pooled_archive_update_rate', 0.0)):.4f} | "
                f"`{decision}` |"
            )
        lines.append(
            "Patch103 improves selected update mechanics but worsens the archive-regret guard; Patch104 is safer but too conservative. "
            "Neither replaces Patch100."
        )
    if patch105_calibration.get("aggregate"):
        lines.extend(["", "### Patch105 Acquisition-Surrogate Calibration Audit", ""])
        lines.append(
            "Patch105 aligns selected cheap pre-screen predictions with official-driver outcomes to diagnose why Patch103/104 do not improve `Regret_QD`."
        )
        lines.append("")
        lines.append("| Algorithm | Records | Actual update | Predicted cell=realized | Target hit | Actual selected gain | Likelihood MAE | Likelihood corr |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for row in patch105_calibration.get("aggregate", []):
            lines.append(
                f"| {row.get('algorithm')} | {int(row.get('records', 0))} | "
                f"{float(row.get('actual_update_rate', 0.0)):.4f} | "
                f"{float(row.get('predicted_realized_cell_hit_rate', 0.0)):.4f} | "
                f"{float(row.get('target_cell_hit_rate', 0.0)):.4f} | "
                f"{float(row.get('actual_archive_gain_mean', 0.0)):.4f} | "
                f"{float(row.get('likelihood_mae', 0.0)):.6f} | "
                f"{float(row.get('pred_likelihood_actual_likelihood_corr', 0.0)):.4f} |"
            )
        lines.append(
            f"- Decision: `{patch105_decision.get('decision', 'unknown')}`. "
            "The response surrogate predicts likelihood well; the remaining problem is selecting updates that reduce reference archive gaps, not more response-score reshaping."
        )
    patch119 = report.get("patch119_pvoi_term_ablation") or {}
    patch119_decision = report.get("patch119_pvoi_term_ablation_decision") or {}
    if patch119.get("term_diagnostics"):
        lines.extend(["", "### Patch119 PVOI Term-Ablation Saved-Bank Audit", ""])
        lines.append(
            "Patch119 asks the reviewer-facing question directly: whether the PVOI terms actually alter cheap-bank selection. "
            "It is a mechanism audit over saved pre-screen variants, not an official-outcome counterfactual for rejected variants."
        )
        lines.append("")
        lines.append("| Term | Selection changed | Directional proxy support | Known official outcomes | Status |")
        lines.append("|---|---:|---:|---:|---|")
        for row in patch119.get("term_diagnostics", []):
            lines.append(
                f"| {row.get('term')} | {float(row.get('selection_changed_rate', 0.0)):.4f} | "
                f"`{row.get('directional_proxy_support')}` | "
                f"{float(row.get('official_outcome_known_rate', 0.0)):.4f} | {row.get('status')} |"
            )
        lines.append(
            f"- Decision: `{patch119_decision.get('status', 'unknown')}`. "
            "The current PVOI score has active archive-gain, uncertainty-reduction, and ranking-regret terms, "
            "but descriptor novelty, point quality, and official-response terms are redundant in the saved Patch103 banks. "
            "This weakens any hand-weighted PVOI claim and motivates structural archive-gap acquisition instead of more tuning."
        )
    patch120 = report.get("patch120_active_pvoi_response_b36") or {}
    patch120_regret = report.get("patch120_high_fidelity_archive_regret_core_b36") or {}
    patch120_steering = report.get("patch120_descriptor_steering_b36") or {}
    patch120_decision = report.get("patch120_decision") or {}
    if patch120.get("summary"):
        lines.extend(["", "### Patch120 Active-Term-Only PVOI Online Test", ""])
        lines.append(
            "Patch120 turns Patch119's saved-bank audit into an online official-driver test: "
            "only archive gain, uncertainty reduction, and ranking regret remain in the primary cheap-bank score."
        )
        lines.append("")
        lines.append(
            "| Algorithm | Cells | QD-score | Quality-selected likelihood | Best likelihood | "
            "Regret_QD obs | Coverage regret | Cell-quality regret | Target-hit rate | Archive-update rate |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        summary_by_algorithm = {}
        for payload in [patch120, patch100_b36, patch103, patch104]:
            for row in payload.get("summary", []):
                summary_by_algorithm[str(row.get("algorithm"))] = row
        steering_by_algorithm = {
            str(row.get("algorithm")): row for row in patch120_steering.get("aggregate", [])
        }
        for row in sorted(
            patch120_regret.get("aggregate", []),
            key=lambda item: float(item.get("regret_qd_observable_mean", 999.0)),
        ):
            algorithm = str(row.get("algorithm"))
            summary_row = summary_by_algorithm.get(algorithm, {})
            steering_row = steering_by_algorithm.get(algorithm, {})
            lines.append(
                f"| {algorithm} | "
                f"{float(row.get('archive_cells_mean', summary_row.get('archive_cells_mean', 0.0))):.4f} | "
                f"{float(summary_row.get('qd_score_mean', row.get('qd_h_observable_mean', 0.0))):.4f} | "
                f"{float(summary_row.get('quality_selected_official_likelihood_mean', 0.0)):.6f} | "
                f"{float(row.get('best_official_likelihood_mean', summary_row.get('best_official_likelihood_mean', 0.0))):.6f} | "
                f"{float(row.get('regret_qd_observable_mean', 0.0)):.4f} | "
                f"{float(row.get('coverage_regret_mean', 0.0)):.4f} | "
                f"{float(row.get('cell_quality_regret_mean', 0.0)):.4f} | "
                f"{float(steering_row.get('pooled_target_cell_hit_rate', 0.0)):.4f} | "
                f"{float(steering_row.get('pooled_archive_update_rate', 0.0)):.4f} |"
            )
        lines.append(
            f"- Decision: `{patch120_decision.get('status', 'unknown')}`. "
            "Patch120 lowers observable archive regret in the b36 union, but point-likelihood and "
            "descriptor target realization remain too weak for a default-method claim."
        )
        for item in patch120_decision.get("claim_boundary", []):
            lines.append(f"- Boundary: {item}")
    patch121 = report.get("patch121_active_pvoi_quality_guard_response_b36") or {}
    patch121_regret = report.get("patch121_high_fidelity_archive_regret_b36") or {}
    patch121_steering = report.get("patch121_descriptor_steering_b36") or {}
    patch121_decision = report.get("patch121_decision") or {}
    if patch121.get("summary"):
        lines.extend(["", "### Patch121 Active-PVOI Quality-Guard Diagnostic", ""])
        lines.append(
            "Patch121 tests whether a structural quality guard can repair Patch120's point-quality regression "
            "without making point quality or official response a primary PVOI term."
        )
        lines.append("")
        lines.append(
            "| Algorithm | Cells | QD-score | Quality-selected likelihood | Best likelihood | "
            "Regret_QD obs | Coverage regret | Cell-quality regret | Target-hit rate | Archive-update rate |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        summary_by_algorithm = {}
        for payload in [patch121, patch120, patch100_b36, patch103, patch104]:
            for row in payload.get("summary", []):
                summary_by_algorithm[str(row.get("algorithm"))] = row
        steering_by_algorithm = {
            str(row.get("algorithm")): row for row in patch121_steering.get("aggregate", [])
        }
        for row in sorted(
            patch121_regret.get("aggregate", []),
            key=lambda item: float(item.get("regret_qd_observable_mean", 999.0)),
        ):
            algorithm = str(row.get("algorithm"))
            summary_row = summary_by_algorithm.get(algorithm, {})
            steering_row = steering_by_algorithm.get(algorithm, {})
            lines.append(
                f"| {algorithm} | "
                f"{float(row.get('archive_cells_mean', summary_row.get('archive_cells_mean', 0.0))):.4f} | "
                f"{float(summary_row.get('qd_score_mean', row.get('qd_h_observable_mean', 0.0))):.4f} | "
                f"{float(summary_row.get('quality_selected_official_likelihood_mean', 0.0)):.6f} | "
                f"{float(row.get('best_official_likelihood_mean', summary_row.get('best_official_likelihood_mean', 0.0))):.6f} | "
                f"{float(row.get('regret_qd_observable_mean', 0.0)):.4f} | "
                f"{float(row.get('coverage_regret_mean', 0.0)):.4f} | "
                f"{float(row.get('cell_quality_regret_mean', 0.0)):.4f} | "
                f"{float(steering_row.get('pooled_target_cell_hit_rate', 0.0)):.4f} | "
                f"{float(steering_row.get('pooled_archive_update_rate', 0.0)):.4f} |"
            )
        lines.append(
            f"- Decision: `{patch121_decision.get('status', 'unknown')}`. "
            "The guard recovers quality-selected likelihood but worsens observable archive regret, "
            "so it supports the Safe Feedback trade-off story rather than replacing Patch120."
        )
    patch122 = report.get("patch122_posterior_gap_active_pvoi_response_b36") or {}
    patch122_regret = report.get("patch122_high_fidelity_archive_regret_b36") or {}
    patch122_steering = report.get("patch122_descriptor_steering_b36") or {}
    patch122_decision = report.get("patch122_decision") or {}
    if patch122.get("summary"):
        lines.extend(["", "### Patch122 Posterior-Gap Active-PVOI Diagnostic", ""])
        lines.append(
            "Patch122 implements descriptor-local posterior archive-gap acquisition for the predicted realized cell. "
            "It uses exact-cell evidence with neighbor/global shrinkage, then combines that posterior archive deficit "
            "with active-PVOI archive gain, uncertainty reduction, and ranking regret."
        )
        lines.append("")
        lines.append(
            "| Algorithm | Cells | QD-score | Quality-selected likelihood | Best likelihood | "
            "Regret_QD obs | Coverage regret | Cell-quality regret | Target-hit rate | Archive-update rate |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        summary_by_algorithm = {}
        for payload in [patch122, patch121, patch120, patch100_b36, patch103, patch104]:
            for row in payload.get("summary", []):
                summary_by_algorithm[str(row.get("algorithm"))] = row
        steering_by_algorithm = {
            str(row.get("algorithm")): row for row in patch122_steering.get("aggregate", [])
        }
        for row in sorted(
            patch122_regret.get("aggregate", []),
            key=lambda item: float(item.get("regret_qd_observable_mean", 999.0)),
        ):
            algorithm = str(row.get("algorithm"))
            summary_row = summary_by_algorithm.get(algorithm, {})
            steering_row = steering_by_algorithm.get(algorithm, {})
            lines.append(
                f"| {algorithm} | "
                f"{float(row.get('archive_cells_mean', summary_row.get('archive_cells_mean', 0.0))):.4f} | "
                f"{float(summary_row.get('qd_score_mean', row.get('qd_h_observable_mean', 0.0))):.4f} | "
                f"{float(summary_row.get('quality_selected_official_likelihood_mean', 0.0)):.6f} | "
                f"{float(row.get('best_official_likelihood_mean', summary_row.get('best_official_likelihood_mean', 0.0))):.6f} | "
                f"{float(row.get('regret_qd_observable_mean', 0.0)):.4f} | "
                f"{float(row.get('coverage_regret_mean', 0.0)):.4f} | "
                f"{float(row.get('cell_quality_regret_mean', 0.0)):.4f} | "
                f"{float(steering_row.get('pooled_target_cell_hit_rate', 0.0)):.4f} | "
                f"{float(steering_row.get('pooled_archive_update_rate', 0.0)):.4f} |"
            )
        lines.append(
            f"- Decision: `{patch122_decision.get('status', 'unknown')}`. "
            "Posterior-gap scoring improves descriptor steering and coverage regret but does not beat Patch120 "
            "on total observable Regret_QD and does not repair the quality-selected likelihood caveat."
        )
    patch123 = report.get("patch123_feasible_posterior_gap_response_b36") or {}
    patch123_regret = report.get("patch123_high_fidelity_archive_regret_b36") or {}
    patch123_steering = report.get("patch123_descriptor_steering_b36") or {}
    patch123_decision = report.get("patch123_decision") or {}
    if patch123.get("summary"):
        lines.extend(["", "### Patch123 Feasible Posterior-Gap Diagnostic", ""])
        lines.append(
            "Patch123 tests the natural follow-up to Patch122: a two-stage guard that first prefers "
            "cheap-bank variants predicted to land near the requested descriptor cell, then applies "
            "posterior archive-gap and conservative quality/likelihood floors."
        )
        lines.append("")
        lines.append(
            "| Algorithm | Cells | QD-score | Quality-selected likelihood | Best likelihood | "
            "Regret_QD obs | Coverage regret | Cell-quality regret | Target-hit rate | Archive-update rate |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        summary_by_algorithm = {}
        for payload in [patch123, patch122, patch121, patch120, patch100_b36, patch103, patch104]:
            for row in payload.get("summary", []):
                summary_by_algorithm[str(row.get("algorithm"))] = row
        steering_by_algorithm = {
            str(row.get("algorithm")): row for row in patch123_steering.get("aggregate", [])
        }
        for row in sorted(
            patch123_regret.get("aggregate", []),
            key=lambda item: float(item.get("regret_qd_observable_mean", 999.0)),
        ):
            algorithm = str(row.get("algorithm"))
            summary_row = summary_by_algorithm.get(algorithm, {})
            steering_row = steering_by_algorithm.get(algorithm, {})
            lines.append(
                f"| {algorithm} | "
                f"{float(row.get('archive_cells_mean', summary_row.get('archive_cells_mean', 0.0))):.4f} | "
                f"{float(summary_row.get('qd_score_mean', row.get('qd_h_observable_mean', 0.0))):.4f} | "
                f"{float(summary_row.get('quality_selected_official_likelihood_mean', 0.0)):.6f} | "
                f"{float(row.get('best_official_likelihood_mean', summary_row.get('best_official_likelihood_mean', 0.0))):.6f} | "
                f"{float(row.get('regret_qd_observable_mean', 0.0)):.4f} | "
                f"{float(row.get('coverage_regret_mean', 0.0)):.4f} | "
                f"{float(row.get('cell_quality_regret_mean', 0.0)):.4f} | "
                f"{float(steering_row.get('pooled_target_cell_hit_rate', 0.0)):.4f} | "
                f"{float(steering_row.get('pooled_archive_update_rate', 0.0)):.4f} |"
            )
        lines.append(
            f"- Decision: `{patch123_decision.get('status', 'unknown')}`. "
            "Feasible gating improves point-quality selection relative to Patch122, but worsens observable "
            "Regret_QD and does not improve target-cell realization. The next repair must change the "
            "proposal distribution itself instead of tuning the ranking weights."
        )
    patch124 = report.get("patch124_inverse_feasible_posterior_gap_response_b36") or {}
    patch124_regret = report.get("patch124_high_fidelity_archive_regret_b36") or {}
    patch124_steering = report.get("patch124_descriptor_steering_b36") or {}
    patch124_decision = report.get("patch124_decision") or {}
    if patch124.get("summary"):
        lines.extend(["", "### Patch124 Inverse Prototype Feasible Posterior-Gap Diagnostic", ""])
        lines.append(
            "Patch124 changes the proposal distribution rather than only the ranking score: it uses "
            "historical descriptor-cell landing prototypes to seed cheap-bank variants, then applies "
            "the feasible posterior-gap selector."
        )
        lines.append("")
        lines.append(
            "| Algorithm | Cells | QD-score | Quality-selected likelihood | Best likelihood | "
            "Regret_QD obs | Coverage regret | Cell-quality regret | Target-hit rate | "
            "Prescreen predicted-hit | Archive-update rate |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        summary_by_algorithm = {}
        for payload in [patch124, patch123, patch122, patch121, patch120, patch100_b36, patch103, patch104]:
            for row in payload.get("summary", []):
                summary_by_algorithm[str(row.get("algorithm"))] = row
        steering_by_algorithm = {
            str(row.get("algorithm")): row for row in patch124_steering.get("aggregate", [])
        }
        for row in sorted(
            patch124_regret.get("aggregate", []),
            key=lambda item: float(item.get("regret_qd_observable_mean", 999.0)),
        ):
            algorithm = str(row.get("algorithm"))
            summary_row = summary_by_algorithm.get(algorithm, {})
            steering_row = steering_by_algorithm.get(algorithm, {})
            lines.append(
                f"| {algorithm} | "
                f"{float(row.get('archive_cells_mean', summary_row.get('archive_cells_mean', 0.0))):.4f} | "
                f"{float(summary_row.get('qd_score_mean', row.get('qd_h_observable_mean', 0.0))):.4f} | "
                f"{float(summary_row.get('quality_selected_official_likelihood_mean', 0.0)):.6f} | "
                f"{float(row.get('best_official_likelihood_mean', summary_row.get('best_official_likelihood_mean', 0.0))):.6f} | "
                f"{float(row.get('regret_qd_observable_mean', 0.0)):.4f} | "
                f"{float(row.get('coverage_regret_mean', 0.0)):.4f} | "
                f"{float(row.get('cell_quality_regret_mean', 0.0)):.4f} | "
                f"{float(steering_row.get('pooled_target_cell_hit_rate', 0.0)):.4f} | "
                f"{float(steering_row.get('pooled_prescreen_selected_predicted_hit_rate', 0.0)):.4f} | "
                f"{float(steering_row.get('pooled_archive_update_rate', 0.0)):.4f} |"
            )
        lines.append(
            f"- Decision: `{patch124_decision.get('status', 'unknown')}`. "
            "Inverse prototype proposal improves over Patch123 and random and gives the best cell-quality "
            "regret among the learned b36 variants, but it still does not beat Patch120 on total "
            "observable Regret_QD; the next repair should add coverage-gated fallback to active-PVOI."
        )
    patch125 = report.get("patch125_coverage_gated_inverse_pvoi_response_b36") or {}
    patch125_regret = report.get("patch125_high_fidelity_archive_regret_b36") or {}
    patch125_steering = report.get("patch125_descriptor_steering_b36") or {}
    patch125_decision = report.get("patch125_decision") or {}
    if patch125.get("summary"):
        lines.extend(["", "### Patch125 Coverage-Gated Inverse-PVOI Diagnostic", ""])
        lines.append(
            "Patch125 combines inverse-prototype proposals and Patch120-style active-PVOI fallback inside "
            "the same cheap pre-screen bank. The gate is descriptor-local and coverage-oriented: credible "
            "prototypes are used when supported, otherwise the selector falls back to active-PVOI."
        )
        lines.append("")
        lines.append(
            "| Algorithm | Cells | QD-score | Quality-selected likelihood | Best likelihood | "
            "Regret_QD obs | Coverage regret | Cell-quality regret | Target-hit rate | "
            "Prescreen predicted-hit | Archive-update rate |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        summary_by_algorithm = {}
        for payload in [
            patch125,
            patch124,
            patch123,
            patch122,
            patch121,
            patch120,
            patch100_b36,
            patch103,
            patch104,
        ]:
            for row in payload.get("summary", []):
                summary_by_algorithm[str(row.get("algorithm"))] = row
        steering_by_algorithm = {
            str(row.get("algorithm")): row for row in patch125_steering.get("aggregate", [])
        }
        for row in sorted(
            patch125_regret.get("aggregate", []),
            key=lambda item: float(item.get("regret_qd_observable_mean", 999.0)),
        ):
            algorithm = str(row.get("algorithm"))
            summary_row = summary_by_algorithm.get(algorithm, {})
            steering_row = steering_by_algorithm.get(algorithm, {})
            lines.append(
                f"| {algorithm} | "
                f"{float(row.get('archive_cells_mean', summary_row.get('archive_cells_mean', 0.0))):.4f} | "
                f"{float(summary_row.get('qd_score_mean', row.get('qd_h_observable_mean', 0.0))):.4f} | "
                f"{float(summary_row.get('quality_selected_official_likelihood_mean', 0.0)):.6f} | "
                f"{float(row.get('best_official_likelihood_mean', summary_row.get('best_official_likelihood_mean', 0.0))):.6f} | "
                f"{float(row.get('regret_qd_observable_mean', 0.0)):.4f} | "
                f"{float(row.get('coverage_regret_mean', 0.0)):.4f} | "
                f"{float(row.get('cell_quality_regret_mean', 0.0)):.4f} | "
                f"{float(steering_row.get('pooled_target_cell_hit_rate', 0.0)):.4f} | "
                f"{float(steering_row.get('pooled_prescreen_selected_predicted_hit_rate', 0.0)):.4f} | "
                f"{float(steering_row.get('pooled_archive_update_rate', 0.0)):.4f} |"
            )
        metrics = patch125_decision.get("key_metrics", {})
        lines.append(
            f"- Decision: `{patch125_decision.get('status', 'unknown')}`. "
            "Patch125 lowers observable archive regret and coverage regret in the same b36 union, "
            "but worsens quality-selected likelihood and cell-quality regret; it is a coverage-regret "
            "repair diagnostic rather than the default method."
        )
        if metrics:
            lines.append(
                "- Coverage gate mechanics: "
                f"{int(metrics.get('coverage_gate_active_fallback_selected', 0))}/"
                f"{int(metrics.get('coverage_gate_entries', 0))} selections used active-PVOI fallback and "
                f"{int(metrics.get('coverage_gate_inverse_prototype_selected', 0))}/"
                f"{int(metrics.get('coverage_gate_entries', 0))} used inverse prototypes."
            )
        for item in patch125_decision.get("claim_boundary", []):
            lines.append(f"- Boundary: {item}")
    patch126 = report.get("patch126_quality_preserving_coverage_gated_inverse_pvoi_response_b36") or {}
    patch126_regret = report.get("patch126_high_fidelity_archive_regret_b36") or {}
    patch126_steering = report.get("patch126_descriptor_steering_b36") or {}
    patch126_decision = report.get("patch126_decision") or {}
    if patch126.get("summary"):
        lines.extend(["", "### Patch126 Quality-Preserving Coverage-Gated Inverse-PVOI Diagnostic", ""])
        lines.append(
            "Patch126 adds descriptor-local quality and likelihood no-degrade floors to the Patch125 "
            "coverage-gated inverse-prototype / active-PVOI hybrid. The mechanism is auditable, but "
            "the strict same-seed b36 result shows that local threshold floors do not preserve "
            "cell quality."
        )
        lines.append("")
        lines.append(
            "| Algorithm | Cells | QD-score | Quality-selected likelihood | Best likelihood | "
            "Regret_QD obs | Coverage regret | Cell-quality regret | Target-hit rate | "
            "Prescreen any-hit | Archive-update rate |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        summary_by_algorithm = {}
        for payload in [
            patch126,
            patch125,
            patch124,
            patch122,
            patch121,
            patch120,
            patch100_b36,
            patch103,
            patch104,
        ]:
            for row in payload.get("summary", []):
                summary_by_algorithm[str(row.get("algorithm"))] = row
        steering_by_algorithm = {
            str(row.get("algorithm")): row for row in patch126_steering.get("aggregate", [])
        }
        for row in sorted(
            patch126_regret.get("aggregate", []),
            key=lambda item: float(item.get("regret_qd_observable_mean", 999.0)),
        ):
            algorithm = str(row.get("algorithm"))
            summary_row = summary_by_algorithm.get(algorithm, {})
            steering_row = steering_by_algorithm.get(algorithm, {})
            lines.append(
                f"| {algorithm} | "
                f"{float(row.get('archive_cells_mean', summary_row.get('archive_cells_mean', 0.0))):.4f} | "
                f"{float(summary_row.get('qd_score_mean', row.get('qd_h_observable_mean', 0.0))):.4f} | "
                f"{float(summary_row.get('quality_selected_official_likelihood_mean', 0.0)):.6f} | "
                f"{float(row.get('best_official_likelihood_mean', summary_row.get('best_official_likelihood_mean', 0.0))):.6f} | "
                f"{float(row.get('regret_qd_observable_mean', 0.0)):.4f} | "
                f"{float(row.get('coverage_regret_mean', 0.0)):.4f} | "
                f"{float(row.get('cell_quality_regret_mean', 0.0)):.4f} | "
                f"{float(steering_row.get('pooled_target_cell_hit_rate', 0.0)):.4f} | "
                f"{float(steering_row.get('pooled_prescreen_any_candidate_hit_rate', 0.0)):.4f} | "
                f"{float(steering_row.get('pooled_archive_update_rate', 0.0)):.4f} |"
            )
        metrics = patch126_decision.get("key_metrics", {})
        lines.append(
            f"- Decision: `{patch126_decision.get('status', 'unknown')}`. "
            "Patch126 slightly improves Patch125's cell count and quality-selected likelihood, but "
            "worsens QD-score, observable Regret_QD, and especially cell-quality regret."
        )
        if metrics:
            lines.append(
                "- Quality-preserving gate mechanics: "
                f"{int(metrics.get('quality_preserving_enabled', 0))}/"
                f"{int(metrics.get('quality_preserving_entries', 0))} entries enabled the floor; "
                f"{int(metrics.get('coverage_gate_active_fallback_selected', 0))}/"
                f"{int(metrics.get('quality_preserving_entries', 0))} selected active-PVOI fallback and "
                f"{int(metrics.get('coverage_gate_inverse_prototype_selected', 0))}/"
                f"{int(metrics.get('quality_preserving_entries', 0))} selected inverse prototypes."
            )
        for item in patch126_decision.get("claim_boundary", []):
            lines.append(f"- Boundary: {item}")
    patch127 = report.get("patch127_cell_pareto_nodegrade_response_b36") or {}
    patch127_regret = report.get("patch127_high_fidelity_archive_regret_b36") or {}
    patch127_steering = report.get("patch127_descriptor_steering_b36") or {}
    patch127_decision = report.get("patch127_decision") or {}
    if patch127.get("summary"):
        lines.extend(["", "### Patch127 Cell-Pareto No-Degrade Response Diagnostic", ""])
        lines.append(
            "Patch127 replaces scalar quality floors with a cell-level Pareto/no-degrade selector. "
            "The selected continuation records satisfy the local no-degrade mechanics, but the same-seed "
            "b36 result shows that safe-looking descriptor moves can still fail to update the high-fidelity archive."
        )
        lines.append("")
        lines.append(
            "| Algorithm | Cells | QD-score | Quality-selected likelihood | Best likelihood | "
            "Regret_QD obs | Coverage regret | Cell-quality regret | Target-hit rate | "
            "Prescreen any-hit | Archive-update rate |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        summary_by_algorithm = {}
        for payload in [
            patch127,
            patch126,
            patch125,
            patch124,
            patch120,
        ]:
            for row in payload.get("summary", []):
                summary_by_algorithm[str(row.get("algorithm"))] = row
        steering_by_algorithm = {
            str(row.get("algorithm")): row for row in patch127_steering.get("aggregate", [])
        }
        for row in sorted(
            patch127_regret.get("aggregate", []),
            key=lambda item: float(item.get("regret_qd_observable_mean", 999.0)),
        ):
            algorithm = str(row.get("algorithm"))
            summary_row = summary_by_algorithm.get(algorithm, {})
            steering_row = steering_by_algorithm.get(algorithm, {})
            lines.append(
                f"| {algorithm} | "
                f"{float(row.get('archive_cells_mean', summary_row.get('archive_cells_mean', 0.0))):.4f} | "
                f"{float(summary_row.get('qd_score_mean', row.get('qd_h_observable_mean', 0.0))):.4f} | "
                f"{float(summary_row.get('quality_selected_official_likelihood_mean', 0.0)):.6f} | "
                f"{float(row.get('best_official_likelihood_mean', summary_row.get('best_official_likelihood_mean', 0.0))):.6f} | "
                f"{float(row.get('regret_qd_observable_mean', 0.0)):.4f} | "
                f"{float(row.get('coverage_regret_mean', 0.0)):.4f} | "
                f"{float(row.get('cell_quality_regret_mean', 0.0)):.4f} | "
                f"{float(steering_row.get('pooled_target_cell_hit_rate', 0.0)):.4f} | "
                f"{float(steering_row.get('pooled_prescreen_any_candidate_hit_rate', 0.0)):.4f} | "
                f"{float(steering_row.get('pooled_archive_update_rate', 0.0)):.4f} |"
            )
        metrics = patch127_decision.get("key_metrics", {})
        lines.append(
            f"- Decision: `{patch127_decision.get('status', 'unknown')}`. "
            "Patch127 activates cell-level Pareto/no-degrade mechanics, but worsens archive coverage "
            "and total observable Regret_QD versus Patch125 and even same-seed random."
        )
        if metrics:
            lines.append(
                "- Cell-Pareto mechanics: "
                f"{int(metrics.get('cell_pareto_frontier_selected', 0))}/"
                f"{int(metrics.get('cell_pareto_entries', 0))} selected the Pareto no-degrade frontier; "
                f"{int(metrics.get('cell_pareto_no_degrade_ok', 0))}/"
                f"{int(metrics.get('cell_pareto_entries', 0))} passed no-degrade; "
                f"{int(metrics.get('cell_pareto_inverse_prototype_selected', 0))}/"
                f"{int(metrics.get('cell_pareto_entries', 0))} used inverse prototypes."
            )
        for item in patch127_decision.get("claim_boundary", []):
            lines.append(f"- Boundary: {item}")
    patch128_plan = report.get("patch128_method_pivot_plan") or {}
    patch128_dataset = report.get("patch128_learned_descriptor_dataset") or {}
    patch128_audit = report.get("patch128_learned_descriptor_audit") or {}
    patch128_smoke_dataset = report.get("patch128_trajectory_contract_smoke_dataset") or {}
    if patch128_plan or patch128_audit:
        lines.extend(["", "### Patch128 Learned Descriptor Pivot and Trajectory Contract", ""])
        lines.append(
            "Patch128 evaluates the three proposed upgrades against local evidence and recent QD/MARL trends. "
            "The accepted direction is learned descriptors first, with structure-conditioned policy branches and "
            "topology-conditioned MARL held behind descriptor-stability gates."
        )
        decision = patch128_audit.get("decision") or {}
        observed = decision.get("observed") or {}
        local_audit = patch128_plan.get("local_audit") or {}
        lines.append(
            f"- Decision: adopt phase `{decision.get('adopt_phase', 'unknown')}`; "
            f"replace online archive now `{decision.get('replace_online_archive_now', False)}`; "
            f"offline gate passed `{decision.get('passes_offline_gate', False)}`."
        )
        lines.append(
            f"- Legacy dataset: `{patch128_dataset.get('record_count', local_audit.get('dataset_record_count'))}` records, "
            f"official-score coverage `{float(patch128_dataset.get('official_score_coverage_rate', 0.0)):.4f}`, "
            f"trajectory coverage `{float(patch128_dataset.get('trajectory_coverage_rate', 0.0)):.4f}`, "
            f"old occupied cells `{patch128_dataset.get('old_descriptor_occupied_cells', local_audit.get('old_descriptor_occupied_cells'))}`/"
            f"`{patch128_dataset.get('old_descriptor_cell_capacity', local_audit.get('old_descriptor_capacity'))}`."
        )
        old_reg = (patch128_audit.get("old_descriptor") or {}).get("official_regression") or {}
        learned_reg = (
            (patch128_audit.get("learned_descriptor_proxy") or {}).get("official_regression")
            or {}
        )
        old_rev = (patch128_audit.get("old_descriptor") or {}).get("official_ranking_reversal") or {}
        learned_rev = (
            (patch128_audit.get("learned_descriptor_proxy") or {}).get("official_ranking_reversal")
            or {}
        )
        lines.append(
            f"- Calibration: old-descriptor official MAE `{float(old_reg.get('mae', 0.0)):.6f}`, "
            f"learned-latent proxy official MAE `{float(learned_reg.get('mae', 0.0)):.6f}`, "
            f"relative gain `{float(observed.get('official_mae_gain', 0.0)):.4f}`."
        )
        lines.append(
            f"- Gate failure: ranking reversal worsened from "
            f"`{float(old_rev.get('ranking_reversal_rate', 0.0)):.4f}` to "
            f"`{float(learned_rev.get('ranking_reversal_rate', 0.0)):.4f}`, while legacy trajectory coverage is "
            f"`{float(patch128_dataset.get('trajectory_coverage_rate', 0.0)):.4f}`."
        )
        lines.append(
            f"- Trajectory contract smoke: `{patch128_smoke_dataset.get('record_count', 0)}` records, "
            f"trajectory coverage `{float(patch128_smoke_dataset.get('trajectory_coverage_rate', 0.0)):.4f}`, "
            f"official-score coverage `{float(patch128_smoke_dataset.get('official_score_coverage_rate', 0.0)):.4f}`."
        )
        trend_sources = patch128_plan.get("trend_sources") or []
        if trend_sources:
            lines.append("| Trend source | Use in this project |")
            lines.append("|---|---|")
            for item in trend_sources:
                lines.append(
                    f"| {item.get('name')} ({item.get('venue_note')}) | {item.get('use_in_project')} |"
                )
        for item in patch128_plan.get("next_actions", []):
            lines.append(f"- Next: {item}")
    patch129_dataset = report.get("patch129_trajectory_collect_b24_dataset") or {}
    patch129_audit = report.get("patch129_trajectory_collect_b24_audit") or {}
    patch129_encoder = report.get("patch129_learned_descriptor_encoder_smoke") or {}
    if patch129_dataset or patch129_encoder:
        lines.extend(["", "### Patch129 Trajectory-Backed Encoder Smoke", ""])
        lines.append(
            "Patch129 expands Patch128's trajectory contract to a small SAREnv+MARVEL b24 collection and "
            "trains the first CUDA learned-descriptor encoder smoke. It is a training-path validation, not an archive replacement."
        )
        lines.append(
            f"- Trajectory collection: `{patch129_dataset.get('record_count', 0)}` records from "
            f"`{patch129_dataset.get('input_path_count', 0)}` evaluation files; trajectory coverage "
            f"`{float(patch129_dataset.get('trajectory_coverage_rate', 0.0)):.4f}`; official-score coverage "
            f"`{float(patch129_dataset.get('official_score_coverage_rate', 0.0)):.4f}`."
        )
        audit_decision = patch129_audit.get("decision") or {}
        audit_observed = audit_decision.get("observed") or {}
        old_reg = (patch129_audit.get("old_descriptor") or {}).get("official_regression") or {}
        learned_reg = (
            (patch129_audit.get("learned_descriptor_proxy") or {}).get("official_regression")
            or {}
        )
        lines.append(
            f"- Small latent audit: old MAE `{float(old_reg.get('mae', 0.0)):.6f}`, "
            f"learned proxy MAE `{float(learned_reg.get('mae', 0.0)):.6f}`, "
            f"official MAE gain `{float(audit_observed.get('official_mae_gain', 0.0)):.4f}`, "
            f"landing ratio `{float(audit_observed.get('landing_accuracy_ratio', 0.0)):.4f}`."
        )
        metrics = patch129_encoder.get("metrics") or {}
        decision = patch129_encoder.get("decision") or {}
        lines.append(
            f"- Encoder smoke: device `{patch129_encoder.get('device', 'unknown')}`, "
            f"features `{patch129_encoder.get('feature_count', 0)}`, latent cells "
            f"`{int(metrics.get('latent_archive_occupied', 0))}`/`{int(metrics.get('latent_archive_capacity', 0))}`, "
            f"validation official MAE `{float(metrics.get('validation_official_mae', 0.0)):.6f}`, "
            f"all-score Spearman `{float(metrics.get('all_official_spearman', 0.0)):.4f}`, "
            f"latent ranking reversal `{float(metrics.get('latent_ranking_reversal_rate', 0.0)):.4f}`."
        )
        lines.append(
            f"- Decision: `{decision.get('adopt_phase', 'unknown')}`; replace online archive now "
            f"`{decision.get('replace_online_archive_now', False)}`; encoder gate passed "
            f"`{decision.get('passes_encoder_gate', False)}`."
        )
    patch130_decision_doc = report.get("patch130_three_upgrade_trend_decision") or {}
    patch130_dataset = report.get("patch130_trajectory_collect_b72_dataset") or {}
    patch130_audit = report.get("patch130_trajectory_collect_b72_audit") or {}
    patch130_encoder = report.get("patch130_learned_descriptor_encoder_b72") or {}
    if patch130_dataset or patch130_encoder:
        lines.extend(["", "### Patch130 Larger Trajectory-Backed Descriptor Audit", ""])
        lines.append(
            "Patch130 scales the learned-descriptor evidence to a SAREnv+MARVEL b72 trajectory-backed collection. "
            "It strengthens learned descriptors as an official-calibration layer, but explicitly blocks online "
            "archive replacement because learned-cell landing/control remains weaker than the old 4D cells."
        )
        trend_decision = patch130_decision_doc.get("decision") or {}
        lines.append(
            "- Upgrade decision: learned descriptors stay Phase A; structure-conditioned policy branches stay "
            "Phase B behind descriptor-stability gates; direct QMIX is rejected in favor of topology-conditioned "
            "local communication actors plus a FACMAC-style factored critic."
        )
        lines.append(
            f"- Trajectory collection: `{patch130_dataset.get('record_count', 0)}` records from "
            f"`{patch130_dataset.get('input_path_count', 0)}` evaluation files; trajectory coverage "
            f"`{float(patch130_dataset.get('trajectory_coverage_rate', 0.0)):.4f}`; official-score coverage "
            f"`{float(patch130_dataset.get('official_score_coverage_rate', 0.0)):.4f}`; old cells "
            f"`{patch130_dataset.get('old_descriptor_occupied_cells', 0)}`/"
            f"`{patch130_dataset.get('old_descriptor_cell_capacity', 0)}`."
        )
        dominance = patch130_dataset.get("descriptor_dominance") or {}
        official_corr = dominance.get("descriptor_official_abs_pearson") or {}
        if official_corr:
            lines.append(
                f"- Descriptor warning: `communication_load` abs Pearson with official/quality is "
                f"`{float(official_corr.get('communication_load', 0.0)):.4f}`, so communication must become "
                "a measured runtime behavior before it can support a strong communication-topology claim."
            )
        audit_decision = patch130_audit.get("decision") or {}
        audit_observed = audit_decision.get("observed") or {}
        old_reg = (patch130_audit.get("old_descriptor") or {}).get("official_regression") or {}
        learned_reg = (
            (patch130_audit.get("learned_descriptor_proxy") or {}).get("official_regression")
            or {}
        )
        old_landing = (
            (patch130_audit.get("old_descriptor") or {}).get("landing_predictability") or {}
        )
        learned_landing = (
            (patch130_audit.get("learned_descriptor_proxy") or {}).get("landing_predictability")
            or {}
        )
        lines.append(
            f"- Larger latent audit: old MAE `{float(old_reg.get('mae', 0.0)):.6f}`, "
            f"learned proxy MAE `{float(learned_reg.get('mae', 0.0)):.6f}`, "
            f"official MAE gain `{float(audit_observed.get('official_mae_gain', 0.0)):.4f}`, "
            f"old landing `{float(old_landing.get('exact_accuracy', 0.0)):.4f}`, "
            f"learned landing `{float(learned_landing.get('exact_accuracy', 0.0)):.4f}`."
        )
        metrics = patch130_encoder.get("metrics") or {}
        decision = patch130_encoder.get("decision") or {}
        lines.append(
            f"- CUDA encoder: device `{patch130_encoder.get('device', 'unknown')}`, "
            f"features `{patch130_encoder.get('feature_count', 0)}`, latent cells "
            f"`{int(metrics.get('latent_archive_occupied', 0))}`/`{int(metrics.get('latent_archive_capacity', 0))}`, "
            f"validation official MAE `{float(metrics.get('validation_official_mae', 0.0)):.6f}`, "
            f"validation descriptor MAE `{float(metrics.get('validation_descriptor_mae', 0.0)):.6f}`, "
            f"all-score Spearman `{float(metrics.get('all_official_spearman', 0.0)):.4f}`, "
            f"latent ranking reversal `{float(metrics.get('latent_ranking_reversal_rate', 0.0)):.4f}`."
        )
        lines.append(
            f"- Decision: `{decision.get('adopt_phase', 'unknown')}`; replace online archive now "
            f"`{decision.get('replace_online_archive_now', False)}`; encoder gate passed "
            f"`{decision.get('passes_encoder_gate', False)}`."
        )
        for item in patch130_decision_doc.get("next_actions", []):
            lines.append(f"- Next: {item}")
    patch131_main = report.get("patch131_landing_aware_descriptor") or {}
    patch131_decision = report.get("patch131_landing_aware_decision") or {}
    if patch131_main or patch131_decision:
        lines.extend(["", "### Patch131 Landing-Aware Learned Descriptor Shadow Audit", ""])
        lines.append(
            "Patch131 tests whether learned descriptors can become controllable rather than only predictive. "
            "A CUDA two-view encoder maps rollout behavior to realized latent cells and genes to predicted "
            "latent cells, then compares coarse/fine latent-cell variants without replacing the online archive."
        )
        metrics = patch131_main.get("metrics") or {}
        learned = patch131_main.get("landing_aware_learned_descriptor") or {}
        archive = learned.get("archive") or {}
        reversal = learned.get("predicted_score_vs_official_ranking_reversal") or {}
        communication = patch131_main.get("communication_descriptor_audit") or {}
        lines.append(
            f"- Main c32 audit: device `{patch131_main.get('device', 'unknown')}`, records "
            f"`{patch131_main.get('record_count', 0)}`, validation official MAE "
            f"`{float(metrics.get('validation_official_mae', 0.0)):.6f}`, all-score Spearman "
            f"`{float(metrics.get('all_official_spearman', 0.0)):.4f}`, latent cells "
            f"`{archive.get('occupied', 0)}`/`{archive.get('capacity', 0)}`, entropy norm "
            f"`{float(archive.get('entropy_norm', 0.0)):.4f}`."
        )
        lines.append(
            f"- Landing/control gate: old gene-to-cell accuracy "
            f"`{float(metrics.get('old_gene_to_cell_validation_accuracy', 0.0)):.4f}`, "
            f"landing-aware gene-to-latent accuracy "
            f"`{float(metrics.get('landing_aware_gene_to_latent_validation_accuracy', 0.0)):.4f}`, "
            f"ratio `{float(metrics.get('landing_accuracy_ratio_vs_old', 0.0)):.4f}`, ranking reversal "
            f"`{float(reversal.get('ranking_reversal_rate', 0.0)):.4f}`."
        )
        lines.append(
            f"- Communication warning: static abs Pearson with official "
            f"`{float(communication.get('static_communication_load_abs_pearson_official', 0.0)):.4f}`, "
            f"runtime proxy abs Pearson "
            f"`{float(communication.get('runtime_proxy_abs_pearson_official', 0.0)):.4f}`; this is still "
            "not measured packet telemetry."
        )
        variants = patch131_decision.get("variants") or []
        if variants:
            lines.append("| Variant | Cells | Val MAE | Val Spearman | Landing | Ratio | Entropy | Reversal | Pass |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for row in variants:
                lines.append(
                    f"| {row.get('label')} | {row.get('latent_cells')} | "
                    f"{float(row.get('validation_official_mae', 0.0)):.6f} | "
                    f"{float(row.get('validation_official_spearman', 0.0)):.4f} | "
                    f"{float(row.get('landing_aware_gene_to_latent_validation_accuracy', 0.0)):.4f} | "
                    f"{float(row.get('landing_accuracy_ratio_vs_old', 0.0)):.4f} | "
                    f"{float(row.get('latent_entropy_norm', 0.0)):.4f} | "
                    f"{float(row.get('ranking_reversal_rate', 0.0)):.4f} | "
                    f"`{row.get('passes_shadow_gate')}` |"
                )
        lines.append(
            f"- Decision: `{patch131_decision.get('status', 'unknown')}`; any shadow gate passed "
            f"`{patch131_decision.get('passes_any_shadow_gate', False)}`. Next method: "
            f"`{(patch131_decision.get('next_patch') or {}).get('name', 'unknown')}`."
        )
    patch132_main = report.get("patch132_hierarchical_descriptor") or {}
    patch132_decision = report.get("patch132_hierarchical_decision") or {}
    if patch132_main or patch132_decision:
        lines.extend(["", "### Patch132 Hierarchical Learned Descriptor Shadow Audit", ""])
        lines.append(
            "Patch132 tests the Patch131 conclusion directly: a coarse learned descriptor layer is used "
            "only as a proposal-control layer, while a fine learned layer is audited for promotion and "
            "shadow-archive calibration. It still does not replace the online archive."
        )
        metrics = patch132_main.get("metrics") or {}
        coarse = patch132_main.get("coarse_proposal_layer") or {}
        fine = patch132_main.get("fine_promotion_layer") or {}
        fine_archive = fine.get("archive") or {}
        fine_reversal = fine.get("predicted_score_vs_official_ranking_reversal") or {}
        pvoi = patch132_main.get("pvoi_shadow_acquisition") or {}
        communication = patch132_main.get("communication_descriptor_audit") or {}
        lines.append(
            f"- Main c12/f24 audit: device `{patch132_main.get('device', 'unknown')}`, records "
            f"`{patch132_main.get('record_count', 0)}`, validation official MAE "
            f"`{float(metrics.get('validation_official_mae', 0.0)):.6f}`, all-score Spearman "
            f"`{float(metrics.get('all_official_spearman', 0.0)):.4f}`, fine entropy norm "
            f"`{float(fine_archive.get('entropy_norm', 0.0)):.4f}`."
        )
        lines.append(
            f"- Hierarchy gate: old gene-to-cell accuracy "
            f"`{float(metrics.get('old_gene_to_cell_validation_accuracy', 0.0)):.4f}`, "
            f"coarse gene-to-realized accuracy "
            f"`{float(metrics.get('coarse_gene_to_realized_validation_accuracy', 0.0)):.4f}`, "
            f"coarse ratio `{float(metrics.get('coarse_landing_ratio_vs_old', 0.0)):.4f}`, "
            f"fine ranking reversal `{float(fine_reversal.get('ranking_reversal_rate', 0.0)):.4f}`."
        )
        lines.append(
            f"- Shadow PVOI: top-k actual archive-gain delta over random "
            f"`{float(pvoi.get('pvoi_gain_vs_random', 0.0)):.6f}`; this is offline validation evidence, "
            "not an outer-loop Regret_QD win."
        )
        lines.append(
            f"- Communication warning: measured packet/neighbor telemetry present "
            f"`{communication.get('has_measured_packet_or_neighbor_telemetry', False)}`; static abs "
            f"Pearson with official `{float(communication.get('static_communication_load_abs_pearson_official', 0.0)):.4f}`, "
            f"runtime proxy `{float(communication.get('runtime_proxy_abs_pearson_official', 0.0)):.4f}`."
        )
        variants = patch132_decision.get("variants") or []
        if variants:
            lines.append(
                "| Variant | Coarse/Fine | Val MAE | Spearman | Coarse landing | Fine reversal | PVOI vs random | Rep. regret | Pass |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for row in variants:
                lines.append(
                    f"| {row.get('label')} | {row.get('coarse_cells')}/{row.get('fine_cells')} | "
                    f"{float(row.get('validation_official_mae', 0.0)):.6f} | "
                    f"{float(row.get('all_official_spearman', 0.0)):.4f} | "
                    f"{float(row.get('coarse_landing_ratio_vs_old', 0.0)):.4f} | "
                    f"{float(row.get('fine_ranking_reversal_rate', 0.0)):.4f} | "
                    f"{float(row.get('pvoi_gain_vs_random', 0.0)):.6f} | "
                    f"{float(row.get('representation_regret_proxy', 0.0)):.6f} | "
                    f"`{row.get('passes_shadow_gate')}` |"
                )
        lines.append(
            f"- Decision: `{patch132_decision.get('status', 'unknown')}`; any shadow gate passed "
            f"`{patch132_decision.get('passes_any_shadow_gate', False)}`. Next method: "
            f"`{(patch132_decision.get('next_patch') or {}).get('name', 'unknown')}`."
        )
    patch133_comm = report.get("patch133_runtime_communication_telemetry") or {}
    patch133_dataset = report.get("patch133_runtime_communication_dataset") or {}
    if patch133_comm:
        lines.extend(["", "### Patch133 Runtime Communication Telemetry", ""])
        lines.append(
            f"- OK `{patch133_comm.get('ok')}`; records `{patch133_comm.get('record_count')}`; "
            f"required fields present `{patch133_comm.get('required_fields_present')}`; "
            f"Patch132-style field detection `{patch133_comm.get('patch132_style_detection_ok')}`."
        )
        lines.append(
            f"- Dataset rows `{patch133_dataset.get('record_count', 0)}`; trajectory coverage "
            f"`{float(patch133_dataset.get('trajectory_coverage_rate', 0.0)):.4f}`."
        )
        lines.append("| Evaluator | Delivered delta | Neighbor delta | Load delta | Pass |")
        lines.append("|---|---:|---:|---:|---|")
        for evaluator, row in (patch133_comm.get("sensitivity_checks") or {}).items():
            lines.append(
                f"| {evaluator} | "
                f"{float(row.get('high_minus_low_delivered_message_count', 0.0)):.6f} | "
                f"{float(row.get('high_minus_low_runtime_neighbor_count', 0.0)):.6f} | "
                f"{float(row.get('high_minus_low_communication_load', 0.0)):.6f} | "
                f"`{row.get('passes')}` |"
            )
        lines.append(
            "- Boundary: the local SAREnv/MARVEL rollout fallback now records measured neighbor/message telemetry "
            "and keeps the old topology formula as `communication_gene_profile_load`; external official evaluators "
            "still need their own packet-level instrumentation before official communication claims."
        )
    patch134_descriptor = report.get("patch134_telemetry_learned_descriptor") or {}
    patch134_dataset = report.get("patch134_telemetry_dataset") or {}
    if patch134_descriptor:
        lines.extend(["", "### Patch134 Telemetry-Backed Learned Descriptor Shadow Audit", ""])
        metrics = patch134_descriptor.get("metrics") or {}
        fine = patch134_descriptor.get("fine_promotion_layer") or {}
        fine_reversal = fine.get("predicted_score_vs_official_ranking_reversal") or {}
        communication = patch134_descriptor.get("communication_descriptor_audit") or {}
        decision = patch134_descriptor.get("decision") or {}
        pvoi = patch134_descriptor.get("pvoi_shadow_acquisition") or {}
        lines.append(
            f"- Dataset rows `{patch134_dataset.get('record_count', patch134_descriptor.get('record_count', 0))}`; "
            f"trajectory coverage `{float(patch134_descriptor.get('trajectory_coverage', 0.0)):.4f}`; "
            f"runtime communication telemetry rate "
            f"`{float(communication.get('measured_runtime_telemetry_rate', 0.0)):.4f}`."
        )
        lines.append(
            f"- CUDA encoder: device `{patch134_descriptor.get('device', 'unknown')}`, validation official MAE "
            f"`{float(metrics.get('validation_official_mae', 0.0)):.6f}`, all-score Spearman "
            f"`{float(metrics.get('all_official_spearman', 0.0)):.4f}`."
        )
        lines.append(
            f"- Landing/ranking gate: old landing "
            f"`{float(metrics.get('old_gene_to_cell_validation_accuracy', 0.0)):.4f}`, coarse learned landing "
            f"`{float(metrics.get('coarse_gene_to_realized_validation_accuracy', 0.0)):.4f}`, fine learned landing "
            f"`{float(metrics.get('fine_gene_to_realized_validation_accuracy', 0.0)):.4f}`, fine ranking reversal "
            f"`{float(fine_reversal.get('ranking_reversal_rate', 0.0)):.4f}`."
        )
        lines.append(
            f"- Shadow PVOI gain vs random `{float(pvoi.get('pvoi_gain_vs_random', 0.0)):.6f}`; "
            f"replace online archive now `{decision.get('replace_online_archive_now')}`; "
            f"passes shadow gate `{decision.get('passes_shadow_gate')}`."
        )
    patch135_shadow = report.get("patch135_guarded_learned_descriptor_shadow") or {}
    if patch135_shadow:
        lines.extend(["", "### Patch135 Guarded Learned-Descriptor Shadow Audit", ""])
        aggregate = {str(row.get("policy")): row for row in patch135_shadow.get("aggregate", [])}
        guarded = aggregate.get("shadow_patch134_guarded") or {}
        shadow_random = aggregate.get("shadow_random") or {}
        actual_random = aggregate.get("actual_random") or {}
        decision = patch135_shadow.get("decision") or {}
        lines.append(
            f"- Retrospective official-driver pool: records `{patch135_shadow.get('record_count', 0)}`, "
            f"files `{patch135_shadow.get('input_path_count', 0)}`, seeds "
            f"`{patch135_shadow.get('seeds', [])}`, budget `{patch135_shadow.get('selection_budget', 0)}`."
        )
        lines.append(
            "| Policy | Cells | QD_H | Regret_QD obs | Coverage regret | Cell-quality regret | 4D entropy | Coarse entropy |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for label, row in [
            ("shadow_patch134_guarded", guarded),
            ("shadow_random", shadow_random),
            ("actual_random", actual_random),
        ]:
            if not row:
                continue
            lines.append(
                f"| {label} | "
                f"{float(row.get('archive_cells_mean', 0.0)):.4f} | "
                f"{float(row.get('qd_h_observable_mean', 0.0)):.4f} | "
                f"{float(row.get('regret_qd_observable_mean', 0.0)):.4f} | "
                f"{float(row.get('coverage_regret_mean', 0.0)):.4f} | "
                f"{float(row.get('cell_quality_regret_mean', 0.0)):.4f} | "
                f"{float(row.get('descriptor_entropy_norm_mean', 0.0)):.4f} | "
                f"{float(row.get('learned_coarse_entropy_norm_mean', 0.0)):.4f} |"
            )
        lines.append(
            f"- Guard passed `{decision.get('passes_guard')}`; wins against "
            f"`{decision.get('wins_against', [])}`; losses/ties against "
            f"`{decision.get('losses_or_ties_against', [])}`."
        )
        lines.append(
            "- Interpretation: Patch135 is a negative adoption gate, not a failed artifact. "
            "Patch134 coarse learned cells remain shadow/explanatory evidence because they beat internal ablations "
            "but do not beat random shadow selection on high-fidelity archive regret."
        )
    patch136_shadow = report.get("patch136_soft_archive_shadow") or {}
    if patch136_shadow:
        lines.extend(["", "### Patch136 Soft Archive Shadow Diagnostic", ""])
        aggregate = {str(row.get("policy")): row for row in patch136_shadow.get("aggregate", [])}
        realized_soft = aggregate.get("shadow_patch136_realized_soft_coverage_only") or {}
        predicted_soft = aggregate.get("shadow_patch136_predicted_soft_coverage_only") or {}
        shadow_random = aggregate.get("shadow_random") or {}
        actual_random = aggregate.get("actual_random") or {}
        patch135_guarded = aggregate.get("shadow_patch134_guarded") or {}
        decision = patch136_shadow.get("decision") or {}
        lines.append(
            f"- Retrospective official-driver pool: records `{patch136_shadow.get('record_count', 0)}`, "
            f"files `{patch136_shadow.get('input_path_count', 0)}`, seeds "
            f"`{patch136_shadow.get('seeds', [])}`, budget `{patch136_shadow.get('selection_budget', 0)}`, "
            f"sigma `{patch136_shadow.get('sigma', 0.0)}`."
        )
        lines.append(
            "| Policy | Cells | QD_H | Regret_QD obs | Coverage regret | Cell-quality regret | 4D entropy | Coarse entropy |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for label, row in [
            ("realized_soft_coverage_only", realized_soft),
            ("predicted_soft_coverage_only", predicted_soft),
            ("shadow_random", shadow_random),
            ("actual_random", actual_random),
            ("patch135_guarded", patch135_guarded),
        ]:
            if not row:
                continue
            lines.append(
                f"| {label} | "
                f"{float(row.get('archive_cells_mean', 0.0)):.4f} | "
                f"{float(row.get('qd_h_observable_mean', 0.0)):.4f} | "
                f"{float(row.get('regret_qd_observable_mean', 0.0)):.4f} | "
                f"{float(row.get('coverage_regret_mean', 0.0)):.4f} | "
                f"{float(row.get('cell_quality_regret_mean', 0.0)):.4f} | "
                f"{float(row.get('descriptor_entropy_norm_mean', 0.0)):.4f} | "
                f"{float(row.get('learned_coarse_entropy_norm_mean', 0.0)):.4f} |"
            )
        lines.append(
            f"- Guard passed `{decision.get('passes_guard')}`; best deployable soft policy "
            f"`{decision.get('best_deployable_soft_policy')}`; wins against "
            f"`{decision.get('wins_against', [])}`; losses/ties against "
            f"`{decision.get('losses_or_ties_against', [])}`."
        )
        lines.append(
            "- Interpretation: realized-soft coverage is a useful upper-bound diagnostic because it uses already "
            "evaluated behavior descriptors. The deployable predicted-soft selector is the relevant adoption test, "
            "and it fails against random and Patch135; the next step is descriptor landing prediction or inverse "
            "proposal repair, not adopting soft archives."
        )
    patch137_shadow = report.get("patch137_descriptor_prediction_repair_shadow") or {}
    if patch137_shadow:
        lines.extend(["", "### Patch137 Descriptor Prediction Repair Shadow", ""])
        aggregate = {str(row.get("policy")): row for row in patch137_shadow.get("aggregate", [])}
        prediction = {
            str(row.get("model")): row for row in patch137_shadow.get("prediction_summary", [])
        }
        best_policy_name = str((patch137_shadow.get("decision") or {}).get("best_policy", ""))
        best_policy = aggregate.get(best_policy_name) or {}
        shadow_random = aggregate.get("shadow_random") or {}
        actual_random = aggregate.get("actual_random") or {}
        patch135_guarded = aggregate.get("shadow_patch134_guarded") or {}
        patch136_predicted = aggregate.get("shadow_patch136_predicted_soft_coverage_only") or {}
        regressor = prediction.get("extra_trees_regressor") or {}
        old_cell = prediction.get("patch134_old_cell") or {}
        decision = patch137_shadow.get("decision") or {}
        lines.append(
            f"- Seed-held-out pool: records `{patch137_shadow.get('record_count', 0)}`, files "
            f"`{patch137_shadow.get('input_path_count', 0)}`, seeds "
            f"`{patch137_shadow.get('seeds', [])}`, budget "
            f"`{patch137_shadow.get('selection_budget', 0)}`."
        )
        lines.append(
            f"- Descriptor prediction repair: ExtraTrees regressor L1<=1 cell accuracy "
            f"`{float(regressor.get('neighbor_l1_le_1_accuracy_mean', 0.0)):.4f}` and mean L1 cell "
            f"distance `{float(regressor.get('mean_l1_cell_distance_mean', 0.0)):.4f}`, versus the old "
            f"Patch134 cell proxy L1<=1 accuracy "
            f"`{float(old_cell.get('neighbor_l1_le_1_accuracy_mean', 0.0)):.4f}` and mean L1 "
            f"`{float(old_cell.get('mean_l1_cell_distance_mean', 0.0)):.4f}`."
        )
        lines.append(
            "| Policy | Cells | QD_H | Regret_QD obs | Coverage regret | Cell-quality regret | 4D entropy |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for label, row in [
            (best_policy_name or "patch137_best", best_policy),
            ("shadow_random", shadow_random),
            ("actual_random", actual_random),
            ("patch135_guarded", patch135_guarded),
            ("patch136_predicted_soft", patch136_predicted),
        ]:
            if not row:
                continue
            lines.append(
                f"| {label} | "
                f"{float(row.get('archive_cells_mean', 0.0)):.4f} | "
                f"{float(row.get('qd_h_observable_mean', 0.0)):.4f} | "
                f"{float(row.get('regret_qd_observable_mean', 0.0)):.4f} | "
                f"{float(row.get('coverage_regret_mean', 0.0)):.4f} | "
                f"{float(row.get('cell_quality_regret_mean', 0.0)):.4f} | "
                f"{float(row.get('descriptor_entropy_norm_mean', 0.0)):.4f} |"
            )
        lines.append(
            f"- Guard passed `{decision.get('passes_guard')}`; prediction ok "
            f"`{decision.get('prediction_ok')}`; wins against "
            f"`{decision.get('wins_against', [])}`; losses/ties against "
            f"`{decision.get('losses_or_ties_against', [])}`."
        )
        lines.append(
            "- Interpretation: Patch137 repairs the gene-to-realized descriptor prediction layer enough to beat "
            "shadow random, Patch135, and Patch136 predicted-soft selection. It still loses to actual random and "
            "has lower entropy than random, so it remains a shadow repair result. The next method patch should "
            "alter the proposal distribution through inverse/landing-aware generation or collect more trajectory-backed "
            "landing data; another scalar selector sweep is not justified."
        )
    patch138_shadow = report.get("patch138_inverse_proposal_support_shadow") or {}
    if patch138_shadow:
        lines.extend(["", "### Patch138 Inverse-Proposal Support Shadow", ""])
        aggregate = {str(row.get("policy")): row for row in patch138_shadow.get("aggregate", [])}
        decision = patch138_shadow.get("decision") or {}
        support = patch138_shadow.get("support_summary") or {}
        best_name = str(decision.get("best_deployable_policy", ""))
        best = aggregate.get(best_name) or {}
        shadow_random = aggregate.get("shadow_random") or {}
        actual_random = aggregate.get("actual_random") or {}
        patch137_best = aggregate.get("shadow_patch137_hybrid_soft_coverage") or {}
        oracle = aggregate.get("shadow_patch138_realized_inverse_support_oracle") or {}
        lines.append(
            f"- Seed-held-out prototype pool: records `{patch138_shadow.get('record_count', 0)}`, files "
            f"`{patch138_shadow.get('input_path_count', 0)}`, seeds "
            f"`{patch138_shadow.get('seeds', [])}`, budget "
            f"`{patch138_shadow.get('selection_budget', 0)}`, prototype radius "
            f"`{patch138_shadow.get('prototype_radius', 0)}`."
        )
        lines.append(
            f"- Prototype support: ideal radius-2 support "
            f"`{float(support.get('ideal_radius2_support_rate_mean', 0.0)):.4f}`, "
            f"candidate realized support "
            f"`{float(support.get('candidate_realized_support_rate_mean', 0.0)):.4f}`, "
            f"candidate predicted support "
            f"`{float(support.get('candidate_predicted_support_rate_mean', 0.0)):.4f}`."
        )
        lines.append(
            "| Policy | Cells | QD_H | Regret_QD obs | Coverage regret | Cell-quality regret | 4D entropy |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for label, row in [
            ("realized_inverse_support_oracle", oracle),
            (best_name or "patch138_best", best),
            ("patch137_hybrid_soft_coverage", patch137_best),
            ("shadow_random", shadow_random),
            ("actual_random", actual_random),
        ]:
            if not row:
                continue
            lines.append(
                f"| {label} | "
                f"{float(row.get('archive_cells_mean', 0.0)):.4f} | "
                f"{float(row.get('qd_h_observable_mean', 0.0)):.4f} | "
                f"{float(row.get('regret_qd_observable_mean', 0.0)):.4f} | "
                f"{float(row.get('coverage_regret_mean', 0.0)):.4f} | "
                f"{float(row.get('cell_quality_regret_mean', 0.0)):.4f} | "
                f"{float(row.get('descriptor_entropy_norm_mean', 0.0)):.4f} |"
            )
        lines.append(
            f"- Guard passed `{decision.get('passes_guard')}`; support ok "
            f"`{decision.get('support_ok')}`; oracle promising "
            f"`{decision.get('oracle_promising')}`; wins against "
            f"`{decision.get('wins_against', [])}`; losses/ties against "
            f"`{decision.get('losses_or_ties_against', [])}`."
        )
        lines.append(
            "- Interpretation: Patch138 separates support from deployability. Descriptor-local inverse support exists, "
            "and the realized-support oracle reaches the observable archive upper bound. The deployable prototype "
            "ranker improves over Patch137 and shadow random but still loses to actual random, so the next method "
            "step must generate landing-aware variants or collect more landing data; scoring the same pool harder is "
            "not enough."
        )
    patch139 = report.get("patch139_inverse_landing_official_b36") or {}
    patch139_vs_random_regret = report.get("patch139_inverse_landing_vs_random_regret_b36") or {}
    patch139_core_regret = report.get("patch139_inverse_landing_core_regret_b36") or {}
    patch140 = report.get("patch140_quality_split_official_b36") or {}
    patch140_vs_random_regret = report.get("patch140_quality_split_vs_random_regret_b36") or {}
    patch140_core_regret = report.get("patch140_quality_split_core_regret_b36") or {}
    patch141 = report.get("patch141_quality_veto_official_b36") or {}
    patch141_core_regret = report.get("patch141_quality_veto_core_regret_b36") or {}
    patch142 = report.get("patch142_elite_replay_official_b36") or {}
    patch142_core_regret = report.get("patch142_elite_replay_core_regret_b36") or {}
    patch143_scene_assets = report.get("patch143_isaaclab_aerial_scene_assets") or {}
    if patch139.get("summary"):
        lines.extend(["", "### Patch139 Inverse-Landing Proposal Generation", ""])
        lines.append(
            "Patch139 is the first online continuation patch that uses the inverse/prototype evidence to generate "
            "new landing-aware variants before official evaluation, rather than only reranking an existing pool."
        )
        summary_by_algorithm = {
            str(row.get("algorithm")): row for row in patch139.get("summary", [])
        }
        patch139_row = summary_by_algorithm.get(
            "mdqd_age2_adaptive_portfolio_patch139_inverse_landing", {}
        )
        lines.append(
            f"- Official-driver b36 matrix: seeds `{patch139.get('seeds', [])}`, cells "
            f"`{float(patch139_row.get('archive_cells_mean', 0.0)):.4f}`, QD-score "
            f"`{float(patch139_row.get('qd_score_mean', 0.0)):.4f}`, best likelihood "
            f"`{float(patch139_row.get('best_official_likelihood_mean', 0.0)):.6f}`, "
            f"quality-selected likelihood "
            f"`{float(patch139_row.get('quality_selected_official_likelihood_mean', 0.0)):.6f}`, "
            f"official-driver fraction "
            f"`{float(patch139_row.get('official_driver_fraction_mean', 0.0)):.4f}`."
        )
        lines.append(
            "| Comparison | Algorithm | Cells | QD_H | Regret_QD obs | Coverage regret | Cell-quality regret |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for comparison, payload in [
            ("vs random, five seeds", patch139_vs_random_regret),
            ("core vs Patch120/random, three seeds", patch139_core_regret),
        ]:
            for row in sorted(
                payload.get("aggregate", []),
                key=lambda item: float(item.get("regret_qd_observable_mean", 999.0)),
            ):
                lines.append(
                    f"| {comparison} | {row.get('algorithm')} | "
                    f"{float(row.get('archive_cells_mean', 0.0)):.4f} | "
                    f"{float(row.get('qd_h_observable_mean', 0.0)):.4f} | "
                    f"{float(row.get('regret_qd_observable_mean', 0.0)):.4f} | "
                    f"{float(row.get('coverage_regret_mean', 0.0)):.4f} | "
                    f"{float(row.get('cell_quality_regret_mean', 0.0)):.4f} |"
                )
        lines.append(
            "- Interpretation: Patch139 validates actual inverse/landing-aware proposal generation as a "
            "coverage repair: in the five-seed observable high-fidelity audit it beats random mainly through "
            "lower coverage regret. The core three-seed comparison is deliberately stricter: Patch139 still beats "
            "random and lowers coverage regret relative to Patch120, but it trails Patch120 on total regret because "
            "cell-quality regret rises. Patch139 should therefore feed Patch140 as a coverage branch, not become the "
            "default method by itself."
        )
    if patch140.get("summary"):
        lines.extend(["", "### Patch140 Quality-Split Inverse/Active PVOI Diagnostic", ""])
        lines.append(
            "Patch140 tests a structural branch split: inverse/landing-aware generation is reserved for coverage "
            "repair, while active-PVOI fallback is reserved for quality preservation. It is a deliberate negative "
            "or positive mechanism test, not a scalar weight sweep."
        )
        summary_by_algorithm = {
            str(row.get("algorithm")): row for row in patch140.get("summary", [])
        }
        patch140_row = summary_by_algorithm.get(
            "mdqd_age2_adaptive_portfolio_patch140_quality_split", {}
        )
        lines.append(
            f"- Official-driver b36 matrix: seeds `{patch140.get('seeds', [])}`, cells "
            f"`{float(patch140_row.get('archive_cells_mean', 0.0)):.4f}`, QD-score "
            f"`{float(patch140_row.get('qd_score_mean', 0.0)):.4f}`, best likelihood "
            f"`{float(patch140_row.get('best_official_likelihood_mean', 0.0)):.6f}`, "
            f"quality-selected likelihood "
            f"`{float(patch140_row.get('quality_selected_official_likelihood_mean', 0.0)):.6f}`, "
            f"official-driver fraction "
            f"`{float(patch140_row.get('official_driver_fraction_mean', 0.0)):.4f}`."
        )
        lines.append(
            "| Comparison | Algorithm | Cells | QD_H | Regret_QD obs | Coverage regret | Cell-quality regret |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for comparison, payload in [
            ("vs random, five seeds", patch140_vs_random_regret),
            ("core vs Patch120/Patch139/random, three seeds", patch140_core_regret),
        ]:
            for row in sorted(
                payload.get("aggregate", []),
                key=lambda item: float(item.get("regret_qd_observable_mean", 999.0)),
            ):
                lines.append(
                    f"| {comparison} | {row.get('algorithm')} | "
                    f"{float(row.get('archive_cells_mean', 0.0)):.4f} | "
                    f"{float(row.get('qd_h_observable_mean', 0.0)):.4f} | "
                    f"{float(row.get('regret_qd_observable_mean', 0.0)):.4f} | "
                    f"{float(row.get('coverage_regret_mean', 0.0)):.4f} | "
                    f"{float(row.get('cell_quality_regret_mean', 0.0)):.4f} |"
                )
        lines.append(
            "- Interpretation: Patch140 is rejected as a default. In the five-seed observable audit it loses to "
            "random on total regret, coverage regret, and cell-quality regret. In the stricter core audit it is "
            "also worse than Patch120, Patch139, and random. This falsifies the simple branch-split hypothesis and "
            "points away from more hand-tuned acquisition gates; the next structural pivot should make descriptor "
            "representation itself learnable and auditable."
        )
    if patch141.get("summary"):
        lines.extend(["", "### Patch141 Descriptor-Local Quality-Veto Diagnostic", ""])
        lines.append(
            "Patch141 tests the immediate repair to Patch140: keep inverse/landing-aware proposal generation, but "
            "apply descriptor-local quality vetoes before official promotion. It is a partial-repair diagnostic, "
            "not a new default method."
        )
        summary_by_algorithm = {
            str(row.get("algorithm")): row for row in patch141.get("summary", [])
        }
        patch141_row = summary_by_algorithm.get(
            "mdqd_age2_adaptive_portfolio_patch141_quality_veto", {}
        )
        lines.append(
            f"- Official-driver b36 matrix: seeds `{patch141.get('seeds', [])}`, cells "
            f"`{float(patch141_row.get('archive_cells_mean', 0.0)):.4f}`, QD-score "
            f"`{float(patch141_row.get('qd_score_mean', 0.0)):.4f}`, best likelihood "
            f"`{float(patch141_row.get('best_official_likelihood_mean', 0.0)):.6f}`, "
            f"quality-selected likelihood "
            f"`{float(patch141_row.get('quality_selected_official_likelihood_mean', 0.0)):.6f}`, "
            f"official-driver fraction "
            f"`{float(patch141_row.get('official_driver_fraction_mean', 0.0)):.4f}`."
        )
        lines.append(
            "| Comparison | Algorithm | Cells | QD_H | Regret_QD obs | Coverage regret | Cell-quality regret |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for row in sorted(
            patch141_core_regret.get("aggregate", []),
            key=lambda item: float(item.get("regret_qd_observable_mean", 999.0)),
        ):
            lines.append(
                f"| core vs Patch120/Patch139/Patch140/random, three seeds | {row.get('algorithm')} | "
                f"{float(row.get('archive_cells_mean', 0.0)):.4f} | "
                f"{float(row.get('qd_h_observable_mean', 0.0)):.4f} | "
                f"{float(row.get('regret_qd_observable_mean', 0.0)):.4f} | "
                f"{float(row.get('coverage_regret_mean', 0.0)):.4f} | "
                f"{float(row.get('cell_quality_regret_mean', 0.0)):.4f} |"
            )
        lines.append(
            "- Interpretation: Patch141 repairs part of Patch140's failure and beats random in the shared "
            "three-seed observable union, mainly by reducing coverage regret. It still trails Patch120 active-PVOI "
            "on total `Regret_QD` and has higher cell-quality regret than Patch120 and random. This supports the "
            "Safe Feedback Principle in a narrow sense: descriptor-local vetoes are safer than global official-prior "
            "exploitation, but the next mechanism must preserve per-cell high-fidelity elite quality rather than "
            "tune veto thresholds."
        )
    if patch142.get("summary"):
        lines.extend(["", "### Patch142 Elite-Replay Conservative Acquisition Diagnostic", ""])
        lines.append(
            "Patch142 tests the next conservative repair: keep inverse/landing-aware proposal support, but accept "
            "inverse candidates only when descriptor-local elite replay says they should not degrade existing "
            "high-fidelity cell quality. It is a falsification test for local no-degrade replay, not a new default."
        )
        summary_by_algorithm = {
            str(row.get("algorithm")): row for row in patch142.get("summary", [])
        }
        patch142_row = summary_by_algorithm.get(
            "mdqd_age2_adaptive_portfolio_patch142_elite_replay", {}
        )
        lines.append(
            f"- Official-driver b36 matrix: seeds `{patch142.get('seeds', [])}`, cells "
            f"`{float(patch142_row.get('archive_cells_mean', 0.0)):.4f}`, QD-score "
            f"`{float(patch142_row.get('qd_score_mean', 0.0)):.4f}`, best likelihood "
            f"`{float(patch142_row.get('best_official_likelihood_mean', 0.0)):.6f}`, "
            f"quality-selected likelihood "
            f"`{float(patch142_row.get('quality_selected_official_likelihood_mean', 0.0)):.6f}`, "
            f"official-driver fraction "
            f"`{float(patch142_row.get('official_driver_fraction_mean', 0.0)):.4f}`."
        )
        lines.append(
            "| Comparison | Algorithm | Cells | QD_H | Regret_QD obs | Coverage regret | Cell-quality regret |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for row in sorted(
            patch142_core_regret.get("aggregate", []),
            key=lambda item: float(item.get("regret_qd_observable_mean", 999.0)),
        ):
            lines.append(
                f"| core vs Patch120/Patch139/Patch140/Patch141/random, three seeds | {row.get('algorithm')} | "
                f"{float(row.get('archive_cells_mean', 0.0)):.4f} | "
                f"{float(row.get('qd_h_observable_mean', 0.0)):.4f} | "
                f"{float(row.get('regret_qd_observable_mean', 0.0)):.4f} | "
                f"{float(row.get('coverage_regret_mean', 0.0)):.4f} | "
                f"{float(row.get('cell_quality_regret_mean', 0.0)):.4f} |"
            )
        lines.append(
            "- Interpretation: Patch142 is rejected. It has higher observable `Regret_QD` than Patch141, "
            "Patch139, Patch120 active-PVOI, and random in the shared three-seed union. It also fails the intended "
            "cell-quality repair: its cell-quality regret remains higher than Patch141, Patch120, and random. "
            "This means the next mechanism should replay or resample historical official elites as explicit "
            "per-cell replacement candidates, rather than only use elite replay as a conservative selector."
        )
    if patch143_scene_assets:
        lines.extend(["", "### Patch143 IsaacLab Aerial Scene Pivot Audit", ""])
        lines.append(
            "Patch143 critically reviews the final paper plan and audits local/public IsaacLab aerial scene anchors. "
            "The conclusion is to demote SAREnv to a low-diversity boundary evaluator and upgrade the proposed cf2x "
            "scenario into an IsaacLab-native Crazyflie/multirotor task family."
        )
        lines.append(
            f"- Local aerial/multirotor anchors detected: "
            f"`{int(patch143_scene_assets.get('local_assets_present', 0))}`."
        )
        lines.append(
            f"- Decision: {patch143_scene_assets.get('decision', 'unknown')}"
        )
        if patch143_scene_assets.get("external_references"):
            lines.append("")
            lines.append("| External reference | Immediate use | Caveat |")
            lines.append("|---|---|---|")
            for item in patch143_scene_assets.get("external_references", []):
                lines.append(
                    f"| {item.get('name')} | {item.get('immediate_use')} | {item.get('caveat')} |"
                )
    patch106 = report.get("patch106_reference_gap_b36") or {}
    patch106_regret = report.get("patch106_high_fidelity_archive_regret_core_b36") or {}
    patch106_steering = report.get("patch106_descriptor_steering_b36") or {}
    patch106_decision = report.get("patch106_decision") or {}
    if patch106.get("summary"):
        lines.extend(["", "### Patch106 Reference-Gap Acquisition Diagnostic", ""])
        lines.append(
            "Patch106 tests the Patch105 pivot directly: it ranks continuation candidates by observable "
            "reference-cell coverage/quality deficit rather than by response likelihood or uncertainty alone."
        )
        lines.append("")
        lines.append(
            "| Algorithm | Cells | QD-score | Quality-selected likelihood | Regret_QD obs | "
            "Coverage regret | Cell-quality regret | Archive-update rate |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        summary_by_algorithm: dict[str, dict[str, Any]] = {}
        for payload in [patch106, patch100_b36, patch103, patch104]:
            for row in payload.get("summary", []):
                summary_by_algorithm[str(row.get("algorithm"))] = row
        steering_by_algorithm = {
            str(row.get("algorithm")): row for row in patch106_steering.get("aggregate", [])
        }
        for row in sorted(
            patch106_regret.get("aggregate", []),
            key=lambda item: float(item.get("regret_qd_observable_mean", 999.0)),
        ):
            algorithm = str(row.get("algorithm"))
            summary_row = summary_by_algorithm.get(algorithm, {})
            steering_row = steering_by_algorithm.get(algorithm, {})
            lines.append(
                f"| {algorithm} | "
                f"{float(row.get('archive_cells_mean', summary_row.get('archive_cells_mean', 0.0))):.4f} | "
                f"{float(summary_row.get('qd_score_mean', row.get('qd_h_observable_mean', 0.0))):.4f} | "
                f"{float(summary_row.get('quality_selected_official_likelihood_mean', 0.0)):.6f} | "
                f"{float(row.get('regret_qd_observable_mean', 0.0)):.4f} | "
                f"{float(row.get('coverage_regret_mean', 0.0)):.4f} | "
                f"{float(row.get('cell_quality_regret_mean', 0.0)):.4f} | "
                f"{float(steering_row.get('pooled_archive_update_rate', 0.0)):.4f} |"
            )
        lines.append(
            f"- Decision: `{patch106_decision.get('decision', 'unknown')}`. "
            "Patch106 is a promising archive-repair diagnostic: it lowers observable archive regret and coverage regret, "
            "but it fails the Patch100 quality-selected likelihood guard."
        )
        for item in patch106_decision.get("claim_boundaries", []):
            lines.append(f"- Boundary: {item}")
    patch107 = report.get("patch107_reference_gap_quality_guard_b36") or {}
    patch107_regret = report.get("patch107_high_fidelity_archive_regret_core_b36") or {}
    patch107_steering = report.get("patch107_descriptor_steering_b36") or {}
    patch107_decision = report.get("patch107_decision") or {}
    if patch107.get("summary"):
        lines.extend(["", "### Patch107 Reference-Gap Quality-Guard Diagnostic", ""])
        lines.append(
            "Patch107 tests the direct quality-guard repair to Patch106: it preserves reference-gap acquisition, "
            "adds a descriptor-local quality guard in cheap pre-screening, and reserves a small continuation slice for elite protection."
        )
        lines.append("")
        lines.append(
            "| Algorithm | Cells | QD-score | Quality-selected likelihood | Regret_QD obs | "
            "Coverage regret | Cell-quality regret | Target-hit rate | Archive-update rate |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        summary_by_algorithm = {}
        for payload in [patch107, patch106, patch100_b36]:
            for row in payload.get("summary", []):
                summary_by_algorithm[str(row.get("algorithm"))] = row
        steering_by_algorithm = {
            str(row.get("algorithm")): row for row in patch107_steering.get("aggregate", [])
        }
        for row in sorted(
            patch107_regret.get("aggregate", []),
            key=lambda item: float(item.get("regret_qd_observable_mean", 999.0)),
        ):
            algorithm = str(row.get("algorithm"))
            summary_row = summary_by_algorithm.get(algorithm, {})
            steering_row = steering_by_algorithm.get(algorithm, {})
            lines.append(
                f"| {algorithm} | "
                f"{float(row.get('archive_cells_mean', summary_row.get('archive_cells_mean', 0.0))):.4f} | "
                f"{float(summary_row.get('qd_score_mean', row.get('qd_h_observable_mean', 0.0))):.4f} | "
                f"{float(summary_row.get('quality_selected_official_likelihood_mean', 0.0)):.6f} | "
                f"{float(row.get('regret_qd_observable_mean', 0.0)):.4f} | "
                f"{float(row.get('coverage_regret_mean', 0.0)):.4f} | "
                f"{float(row.get('cell_quality_regret_mean', 0.0)):.4f} | "
                f"{float(steering_row.get('pooled_target_cell_hit_rate', 0.0)):.4f} | "
                f"{float(steering_row.get('pooled_archive_update_rate', 0.0)):.4f} |"
            )
        lines.append(
            f"- Decision: `{patch107_decision.get('decision', 'unknown')}`. "
            "Patch107 improves target-hit diagnostics, but it gives back most of Patch106's coverage-regret gain "
            "and does not recover Patch100 quality-selected likelihood."
        )
        for item in patch107_decision.get("claim_boundaries", []):
            lines.append(f"- Boundary: {item}")
    patch108_b36 = report.get("patch108_reference_pareto_b36") or {}
    patch108_b72 = report.get("patch108_reference_pareto_b72") or {}
    patch108_regret_b36 = report.get("patch108_high_fidelity_archive_regret_core_b36") or {}
    patch108_regret_b72 = report.get("patch108_high_fidelity_archive_regret_b72") or {}
    patch108_steering_b72 = report.get("patch108_descriptor_steering_b72") or {}
    patch108_decision = report.get("patch108_decision") or {}
    if patch108_b72.get("summary") or patch108_b36.get("summary"):
        lines.extend(["", "### Patch108 Cell-Level Pareto Reference Acquisition", ""])
        lines.append(
            "Patch108 replaces Patch107's late elite-reserve guard with a structural two-stage acquisition: "
            "reference cells are filtered by coverage/quality Pareto value, and candidates are gated by "
            "point-quality and official-likelihood lower-confidence estimates."
        )
        if patch108_b36.get("summary"):
            lines.extend(["", "#### B36 Diagnostic", ""])
            lines.append("| Algorithm | Cells | QD-score | Quality-selected likelihood | Regret_QD obs | Coverage regret | Cell-quality regret |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            summary_by_algorithm = {}
            for payload in [patch108_b36, patch106, patch100_b36]:
                for row in payload.get("summary", []):
                    summary_by_algorithm[str(row.get("algorithm"))] = row
            for row in sorted(
                patch108_regret_b36.get("aggregate", []),
                key=lambda item: float(item.get("regret_qd_observable_mean", 999.0)),
            ):
                algorithm = str(row.get("algorithm"))
                if algorithm not in summary_by_algorithm and "reference_pareto" not in algorithm:
                    continue
                summary_row = summary_by_algorithm.get(algorithm, {})
                lines.append(
                    f"| {algorithm} | "
                    f"{float(row.get('archive_cells_mean', summary_row.get('archive_cells_mean', 0.0))):.4f} | "
                    f"{float(summary_row.get('qd_score_mean', row.get('qd_h_observable_mean', 0.0))):.4f} | "
                    f"{float(summary_row.get('quality_selected_official_likelihood_mean', 0.0)):.6f} | "
                    f"{float(row.get('regret_qd_observable_mean', 0.0)):.4f} | "
                    f"{float(row.get('coverage_regret_mean', 0.0)):.4f} | "
                    f"{float(row.get('cell_quality_regret_mean', 0.0)):.4f} |"
                )
        if patch108_b72.get("summary"):
            lines.extend(["", "#### B72 Confirmation", ""])
            lines.append("| Algorithm | Cells | QD-score | Quality-selected likelihood | Regret_QD obs | Coverage regret | Cell-quality regret |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            summary_by_algorithm = {}
            for payload in [patch108_b72, patch100_b72, patch94_b72, patch83]:
                for row in payload.get("summary", []):
                    summary_by_algorithm[str(row.get("algorithm"))] = row
            wanted = {
                "mdqd_age2_adaptive_portfolio_learned_reference_pareto_acquisition",
                "mdqd_age2_adaptive_portfolio_learned_official_response_acquisition",
                "mdqd_age2_adaptive_portfolio_learned_archive_gain_acquisition",
                "mdqd_age2_adaptive_portfolio",
                "random",
            }
            for row in sorted(
                patch108_regret_b72.get("aggregate", []),
                key=lambda item: float(item.get("regret_qd_observable_mean", 999.0)),
            ):
                algorithm = str(row.get("algorithm"))
                if algorithm not in wanted:
                    continue
                summary_row = summary_by_algorithm.get(algorithm, {})
                lines.append(
                    f"| {algorithm} | "
                    f"{float(row.get('archive_cells_mean', summary_row.get('archive_cells_mean', 0.0))):.4f} | "
                    f"{float(summary_row.get('qd_score_mean', row.get('qd_h_observable_mean', 0.0))):.4f} | "
                    f"{float(summary_row.get('quality_selected_official_likelihood_mean', 0.0)):.6f} | "
                    f"{float(row.get('regret_qd_observable_mean', 0.0)):.4f} | "
                    f"{float(row.get('coverage_regret_mean', 0.0)):.4f} | "
                    f"{float(row.get('cell_quality_regret_mean', 0.0)):.4f} |"
                )
            steering_by_algorithm = {
                str(row.get("algorithm")): row for row in patch108_steering_b72.get("aggregate", [])
            }
            patch108_steering_row = steering_by_algorithm.get(
                "mdqd_age2_adaptive_portfolio_learned_reference_pareto_acquisition",
                {},
            )
            lines.append(
                "- B72 mechanism: target-hit "
                f"`{float(patch108_steering_row.get('pooled_target_cell_hit_rate', 0.0)):.4f}`, "
                f"archive-update `{float(patch108_steering_row.get('pooled_archive_update_rate', 0.0)):.4f}`."
            )
        lines.append(
            f"- Decision: `{patch108_decision.get('decision', 'unknown')}`. "
            "Patch108 is a useful structural diagnostic, but b72 confirmation does not beat Patch100 on "
            "cells, QD-score, quality-selected likelihood, or observable archive regret."
        )
        for item in patch108_decision.get("claim_boundaries", []):
            lines.append(f"- Boundary: {item}")
    patch109 = report.get("patch109_reference_response_fallback_b36") or {}
    patch110 = report.get("patch110_realized_reference_b36") or {}
    patch110_regret = report.get("patch110_high_fidelity_archive_regret_core_b36") or {}
    patch109_steering = report.get("patch109_descriptor_steering_b36") or {}
    patch110_steering = report.get("patch110_descriptor_steering_b36") or {}
    patch109_decision = report.get("patch109_decision") or {}
    patch110_decision = report.get("patch110_decision") or {}
    if patch109.get("summary") or patch110.get("summary"):
        lines.extend(["", "### Patch109-Patch110 Post-Pareto Diagnostics", ""])
        lines.append(
            "Patch109 and Patch110 test structural repairs to Patch108's target-realization failure. "
            "Patch109 uses a Safe Feedback fallback to Patch100-style response acquisition; Patch110 scores "
            "the predicted realized descriptor cell directly."
        )
        lines.append("")
        lines.append("| Algorithm | Cells | QD-score | Quality-selected likelihood | Regret_QD obs | Coverage regret | Cell-quality regret |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        summary_by_algorithm = {}
        for payload in [patch109, patch110, report.get("patch106_reference_gap_b36") or {}, report.get("patch108_reference_pareto_b36") or {}, report.get("patch100_official_response_b36") or {}]:
            for row in payload.get("summary", []):
                summary_by_algorithm[str(row.get("algorithm"))] = row
        wanted = {
            "mdqd_age2_adaptive_portfolio_learned_reference_response_fallback_acquisition",
            "mdqd_age2_adaptive_portfolio_learned_realized_reference_acquisition",
            "mdqd_age2_adaptive_portfolio_learned_reference_gap_acquisition",
            "mdqd_age2_adaptive_portfolio_learned_reference_pareto_acquisition",
            "mdqd_age2_adaptive_portfolio_learned_official_response_acquisition",
        }
        for row in sorted(
            patch110_regret.get("aggregate", []),
            key=lambda item: float(item.get("regret_qd_observable_mean", 999.0)),
        ):
            algorithm = str(row.get("algorithm"))
            if algorithm not in wanted:
                continue
            summary_row = summary_by_algorithm.get(algorithm, {})
            lines.append(
                f"| {algorithm} | "
                f"{float(row.get('archive_cells_mean', summary_row.get('archive_cells_mean', 0.0))):.4f} | "
                f"{float(summary_row.get('qd_score_mean', row.get('qd_h_observable_mean', 0.0))):.4f} | "
                f"{float(summary_row.get('quality_selected_official_likelihood_mean', 0.0)):.6f} | "
                f"{float(row.get('regret_qd_observable_mean', 0.0)):.4f} | "
                f"{float(row.get('coverage_regret_mean', 0.0)):.4f} | "
                f"{float(row.get('cell_quality_regret_mean', 0.0)):.4f} |"
            )
        for label, steering in [
            ("Patch109", patch109_steering),
            ("Patch110", patch110_steering),
        ]:
            for row in steering.get("aggregate", []):
                lines.append(
                    f"- {label} mechanism: target-hit "
                    f"`{float(row.get('pooled_target_cell_hit_rate', 0.0)):.4f}`, archive-update "
                    f"`{float(row.get('pooled_archive_update_rate', 0.0)):.4f}`, prescreen any-hit "
                    f"`{float(row.get('pooled_prescreen_any_hit_rate', 0.0)):.4f}`."
                )
        lines.append(
            f"- Decisions: Patch109 `{patch109_decision.get('decision', 'unknown')}`, "
            f"Patch110 `{patch110_decision.get('decision', 'unknown')}`. Neither is scaled to budget 72."
        )
    patch80 = report.get("patch80_pvoi_gated_b36") or {}
    patch80_regret = report.get("patch80_high_fidelity_archive_regret") or {}
    patch80_decision = report.get("patch80_decision") or {}
    if patch80.get("summary"):
        lines.extend(["", "### Patch80 Coverage-Gated PVOI Generation Diagnostic", ""])
        lines.append("| Algorithm | Runs | Cells | QD-score | Best official likelihood | Mean official likelihood | Best victim rate | Mean area km2 | Regret_QD obs |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        regret_by_algorithm = {
            str(row.get("algorithm")): row for row in patch80_regret.get("aggregate", [])
        }
        for row in sorted(
            patch80.get("summary", []),
            key=lambda item: float(item.get("qd_score_mean", 0.0)),
            reverse=True,
        ):
            algorithm = str(row.get("algorithm"))
            regret_row = regret_by_algorithm.get(algorithm)
            if regret_row is None and algorithm == "md_qd_swarm":
                regret_row = regret_by_algorithm.get("md_qd_swarm:scout_refine_pvoi_gated")
            lines.append(
                f"| {algorithm} | {row.get('run_count')} | "
                f"{float(row.get('archive_cells_mean', 0.0)):.4f} +/- {float(row.get('archive_cells_std', 0.0)):.4f} | "
                f"{float(row.get('qd_score_mean', 0.0)):.4f} +/- {float(row.get('qd_score_std', 0.0)):.4f} | "
                f"{float(row.get('best_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('best_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('mean_official_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('mean_official_likelihood_std', 0.0)):.6f} | "
                f"{float(row.get('best_victim_rate_mean', 0.0)):.4f} | "
                f"{float(row.get('mean_area_km2_mean', 0.0)):.4f} | "
                f"{float((regret_row or {}).get('regret_qd_observable_mean', 0.0)):.4f} |"
            )
        lines.append(
            f"- Decision: `{patch80_decision.get('decision', 'unknown')}`. "
            "Coverage-gated PVOI improves mean official likelihood/area in this small matrix, but random remains stronger on cells, QD-score, best likelihood, best victim rate, and observable archive regret."
        )
    patch20_feedback = report.get("patch20_feedback_generation") or {}
    if patch20_feedback.get("run_aggregates"):
        lines.extend(["", "### Patch20 Official-Feedback Generation Diagnostic", ""])
        lines.append("| Evaluator | Mode | Runs | Cells | QD-score | Best quality |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for row in patch20_feedback.get("run_aggregates", []):
            lines.append(
                f"| {row.get('evaluator')} | {row.get('mode')} | {row.get('run_count')} | "
                f"{float(row.get('archive_cell_count_mean', 0.0)):.2f} +/- "
                f"{float(row.get('archive_cell_count_stdev', 0.0)):.2f} | "
                f"{float(row.get('qd_score_mean', 0.0)):.4f} +/- "
                f"{float(row.get('qd_score_stdev', 0.0)):.4f} | "
                f"{float(row.get('best_quality_mean', 0.0)):.4f} |"
            )
        lines.extend(["", "Official active-promotion check:", ""])
        lines.append("| Mode | Runs | Best likelihood | Mean likelihood | Best victims | Mean victims |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for row in patch20_feedback.get("official_aggregates", []):
            lines.append(
                f"| {row.get('mode')} | {row.get('run_count')} | "
                f"{float(row.get('best_candidate_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('best_candidate_likelihood_stdev', 0.0)):.6f} | "
                f"{float(row.get('mean_candidate_likelihood_mean', 0.0)):.6f} +/- "
                f"{float(row.get('mean_candidate_likelihood_stdev', 0.0)):.6f} | "
                f"{float(row.get('best_candidate_victim_found_mean', 0.0)):.4f} | "
                f"{float(row.get('mean_candidate_victim_found_mean', 0.0)):.4f} |"
            )
        lines.extend(
            [
                "",
                "- Decision: official feedback is retained for ES-MFO promotion/calibration, not for the default offspring generator.",
            ]
        )
    fidelity_gap = report.get("fidelity_gap_analysis") or {}
    if fidelity_gap.get("scenario_rows"):
        lines.extend(["", "### Fidelity Gap Analysis", ""])
        lines.append("| Scenario | Selection | Rank | Best likelihood | Mean likelihood | Best victims | Best area km2 |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for row in sorted(
            fidelity_gap.get("scenario_rows", []),
            key=lambda item: (str(item.get("scenario", "")), int(item.get("rank", 0))),
        ):
            lines.append(
                f"| {row.get('scenario')} | {row.get('selection')} | {row.get('rank')} | "
                f"{float(row.get('best_likelihood', 0.0)):.6f} | "
                f"{float(row.get('mean_likelihood', 0.0)):.6f} | "
                f"{float(row.get('best_victims', 0.0)):.4f} | "
                f"{float(row.get('best_area_km2', 0.0)):.4f} |"
            )
        lines.extend(["", "Narrow-to-expanded retention:", ""])
        lines.append("| Selection | Rank shift | Retention ratio | Likelihood drop |")
        lines.append("|---|---:|---:|---:|")
        for row in fidelity_gap.get("narrow_to_expanded", []):
            lines.append(
                f"| {row.get('selection')} | {row.get('rank_shift')} | "
                f"{float(row.get('retention_ratio', 0.0)):.4f} | "
                f"{float(row.get('absolute_drop', 0.0)):.6f} |"
            )
        entropy_rows = fidelity_gap.get("archive_entropy_proxy") or []
        if entropy_rows:
            lines.extend(["", "Archive entropy / regret proxy:", ""])
            lines.append("| Evaluator | Mode | Cells | H upper | Coverage regret proxy | QD regret proxy |")
            lines.append("|---|---|---:|---:|---:|---:|")
            for row in entropy_rows:
                lines.append(
                    f"| {row.get('evaluator')} | {row.get('mode')} | "
                    f"{float(row.get('archive_cell_count_mean', 0.0)):.2f} | "
                    f"{float(row.get('entropy_upper_bound', 0.0)):.4f} | "
                    f"{float(row.get('coverage_regret_proxy_vs_quality', 0.0)):.2f} | "
                    f"{float(row.get('qd_regret_proxy_vs_quality', 0.0)):.4f} |"
                )
    patch176 = report.get("patch176_mixed_inverse_10seed_validation") or {}
    patch176_stats = report.get("patch176_mixed_inverse_statistics") or {}
    if patch176.get("aggregate") or patch176_stats.get("summary"):
        lines.extend(["", "## Patch176 cf2x 10-Seed Mixed-Inverse Validation", ""])
        summary_rows = patch176_stats.get("summary") or patch176.get("aggregate") or []
        lines.append("| Algorithm | n | Cells | QD-score | Best quality | Regret_QD obs | Coverage regret | Cell-quality regret |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for row in sorted(summary_rows, key=lambda item: float(item.get("qd_mean", 0.0)), reverse=True):
            lines.append(
                f"| {row.get('algorithm')} | {row.get('n', row.get('runs', 0))} | "
                f"{float(row.get('cells_mean', 0.0)):.4f} +/- {float(row.get('cells_std', 0.0)):.4f} | "
                f"{float(row.get('qd_mean', 0.0)):.4f} +/- {float(row.get('qd_std', 0.0)):.4f} | "
                f"{float(row.get('best_quality_mean', row.get('best_mean', 0.0))):.4f} +/- "
                f"{float(row.get('best_quality_std', row.get('best_std', 0.0))):.4f} | "
                f"{float(row.get('regret_qd_obs_mean', row.get('regret_mean', 0.0))):.4f} +/- "
                f"{float(row.get('regret_qd_obs_std', row.get('regret_std', 0.0))):.4f} | "
                f"{float(row.get('coverage_regret_mean', 0.0)):.4f} +/- "
                f"{float(row.get('coverage_regret_std', 0.0)):.4f} | "
                f"{float(row.get('cell_quality_regret_mean', 0.0)):.4f} +/- "
                f"{float(row.get('cell_quality_regret_std', 0.0)):.4f} |"
            )
        pairwise_rows = [
            row
            for row in patch176_stats.get("pairwise", [])
            if row.get("metric") in {"cells", "qd", "regret_qd_obs"}
            and row.get("other_algorithm") in {"Sobol", "random", "md_qd_swarm"}
        ]
        if pairwise_rows:
            lines.extend(["", "Key paired tests versus the mixed-inverse reference:", ""])
            lines.append("| Metric | Baseline | Ref mean | Baseline mean | Advantage | Holm p | Cliff delta | Significant |")
            lines.append("|---|---|---:|---:|---:|---:|---:|---|")
            for row in pairwise_rows:
                lines.append(
                    f"| {row.get('metric')} | {row.get('other_algorithm')} | "
                    f"{float(row.get('reference_mean', 0.0)):.4f} | "
                    f"{float(row.get('other_mean', 0.0)):.4f} | "
                    f"{float(row.get('mean_advantage', 0.0)):.4f} | "
                    f"{float(row.get('holm_p_two_sided', 1.0)):.6f} | "
                    f"{float(row.get('cliff_delta_reference_favored', 0.0)):.4f} | "
                    f"`{row.get('holm_p_two_sided_significant_0_05')}` |"
                )
        lines.append(
            "- Decision: Patch170/174/176 mixed inverse is the current cf2x trajectory-level main candidate on cells, "
            "QD-score, and observable archive regret. The claim remains coverage-regret repair, not universal best-quality "
            "dominance or rotor-level IsaacLab closed-loop training."
        )
    patch182 = report.get("patch182_b200_statistics") or {}
    if patch182.get("summary"):
        lines.extend(["", "## Patch182 cf2x b200 Mixed-Inverse Scaling Gate", ""])
        lines.append(
            "- Role: long-budget scaling confirmation after Patch176. It tests whether the mixed-inverse advantage "
            "survives a b200 full-baseline pool with fresh seeds; it is not a replacement for the ten-seed Patch176 "
            "statistical table."
        )
        lines.append("| Algorithm | n | Cells | QD-score | Regret_QD obs | Coverage regret |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for row in sorted(patch182.get("summary", []), key=lambda item: float(item.get("qd_mean", 0.0)), reverse=True):
            lines.append(
                f"| {row.get('algorithm')} | {row.get('n', 0)} | "
                f"{float(row.get('cells_mean', 0.0)):.4f} +/- {float(row.get('cells_std', 0.0)):.4f} | "
                f"{float(row.get('qd_mean', 0.0)):.4f} +/- {float(row.get('qd_std', 0.0)):.4f} | "
                f"{float(row.get('regret_qd_obs_mean', 0.0)):.4f} +/- "
                f"{float(row.get('regret_qd_obs_std', 0.0)):.4f} | "
                f"{float(row.get('coverage_regret_mean', 0.0)):.4f} +/- "
                f"{float(row.get('coverage_regret_std', 0.0)):.4f} |"
            )
        pairwise_rows = [
            row
            for row in patch182.get("pairwise", [])
            if row.get("metric") in {"cells", "qd", "regret_qd_obs"}
            and row.get("other_algorithm") in {"Sobol", "random", "md_qd_swarm", "pymoo_nsga2", "age_moea2"}
        ]
        if pairwise_rows:
            lines.extend(["", "Key paired five-seed advantages versus Patch182 mixed inverse:", ""])
            lines.append("| Metric | Baseline | Ref mean | Baseline mean | Wins | Losses | Advantage | Directional p | Cliff delta |")
            lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
            for row in pairwise_rows:
                lines.append(
                    f"| {row.get('metric')} | {row.get('other_algorithm')} | "
                    f"{float(row.get('reference_mean', 0.0)):.4f} | "
                    f"{float(row.get('other_mean', 0.0)):.4f} | "
                    f"{row.get('reference_better_seeds')} | {row.get('reference_worse_seeds')} | "
                    f"{float(row.get('mean_advantage', 0.0)):.4f} | "
                    f"{float(row.get('wilcoxon_p_directional', 1.0)):.6f} | "
                    f"{float(row.get('cliff_delta_reference_favored', 0.0)):.4f} |"
                )
        lines.append(
            "- Decision: Patch182 passes as a b200 trajectory-level scaling gate. Mixed inverse is first by cells, "
            "QD-score, and observable Regret_QD, with 5/5 paired seed wins on the paper-critical metrics against "
            "Sobol/random/default MD-QD and strong evolutionary baselines. Keep it as confirmation evidence on top "
            "of Patch176, not as a rotor-level archive-training claim."
        )
    patch177 = report.get("patch177_diffusion_inverse_gate") or {}
    if patch177.get("aggregate"):
        lines.extend(["", "## Patch177 Variance-Reduction / Diffusion-Policy Gate", ""])
        lines.append(
            "- Literature role: the MARL variance-reduction papers explain why shared-actor descriptor landing can fail under collective credit variance; "
            "the diffusion-policy papers motivate multimodal generation, but only a lightweight inverse-proposal gate was tested here."
        )
        lines.append("| Variant | Runs | Cells | QD-score | Best quality | Same-cell | Adjacent | Descriptor L2 | Spearman |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in sorted(patch177.get("aggregate", []), key=lambda item: float(item.get("qd_mean", 0.0)), reverse=True):
            lines.append(
                f"| {row.get('variant')} | {row.get('runs')} | "
                f"{float(row.get('cells_mean', 0.0)):.4f} +/- {float(row.get('cells_std', 0.0)):.4f} | "
                f"{float(row.get('qd_mean', 0.0)):.4f} +/- {float(row.get('qd_std', 0.0)):.4f} | "
                f"{float(row.get('best_quality_mean', 0.0)):.4f} +/- {float(row.get('best_quality_std', 0.0)):.4f} | "
                f"{float(row.get('same_cell_hit_mean', 0.0)):.4f} +/- {float(row.get('same_cell_hit_std', 0.0)):.4f} | "
                f"{float(row.get('adjacent_l1_le_1_hit_mean', 0.0)):.4f} +/- "
                f"{float(row.get('adjacent_l1_le_1_hit_std', 0.0)):.4f} | "
                f"{float(row.get('mean_descriptor_l2_mean', 0.0)):.4f} +/- "
                f"{float(row.get('mean_descriptor_l2_std', 0.0)):.4f} | "
                f"{float(row.get('target_realized_spearman_mean_mean', 0.0)):.4f} +/- "
                f"{float(row.get('target_realized_spearman_mean_std', 0.0)):.4f} |"
            )
        lines.append(
            "- Decision: reject the lightweight diffusion-guided inverse as a replacement because it does not beat "
            "`mixed_knn3_distance_r075` on QD/cells or descriptor landing. Full OMAD/CoDi/MIMIC-D-style diffusion MARL stays behind "
            "a future policy-level data gate."
        )
    patch178 = report.get("patch178_cf2x_variant_validation") or {}
    if patch178.get("variants"):
        lines.extend(["", "## Patch178 cf2x Variant Robustness Gate", ""])
        lines.append(
            "- Role: second-layer validation after Patch176. It tests whether the mixed-inverse result survives two generated cf2x task/search-domain shifts, not whether it is rotor-level IsaacLab training."
        )
        lines.append("| Variant | Pass | Mixed cells | Mixed QD | Mixed Regret_QD obs | QD adv vs Sobol | QD adv vs random | QD adv vs MD-QD |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for name, item in patch178.get("variants", {}).items():
            decision = item.get("decision") or {}
            mixed = decision.get("mixed") or {}
            mixed_regret = decision.get("mixed_regret") or {}
            comparisons = decision.get("comparisons") or {}
            lines.append(
                f"| {name} | `{decision.get('passed')}` | "
                f"{float(mixed.get('mean_cells', 0.0)):.4f} | "
                f"{float(mixed.get('mean_qd', 0.0)):.4f} | "
                f"{float(mixed_regret.get('regret_qd_observable_mean', 0.0)):.4f} | "
                f"{float((comparisons.get('sobol') or comparisons.get('sobol_control') or {}).get('qd_advantage', 0.0)):.4f} | "
                f"{float((comparisons.get('random') or comparisons.get('random_control') or {}).get('qd_advantage', 0.0)):.4f} | "
                f"{float((comparisons.get('md_qd_swarm') or {}).get('qd_advantage', 0.0)):.4f} |"
            )
        lines.append(
            "- Decision: keep the bounded trajectory-level robustness claim. Patch178 strengthens the coverage/QD/regret story, "
            "while preserving the warning that best single-candidate quality is not universally dominant."
        )
    patch179 = report.get("patch179_urban_indoor_rulelocal_b36") or {}
    if patch179.get("decision"):
        decision = patch179.get("decision") or {}
        rule = decision.get("rule_local") or {}
        lines.extend(["", "## Patch179 Urban/Indoor Rule-Hardened Gate", ""])
        lines.append(
            "- Role: rule-hardened urban/indoor SAR stress test after Patch178. It checks whether the city-specific "
            "rule-local repair can improve archive quality without creating entry/indoor/floor/shortcut exploits."
        )
        lines.append("| Method | QD-score | Regret_QD obs | Best feasible | Shortcut risk | Entry | Indoor | Floor |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        lines.append(
            f"| rule-local | {float(rule.get('qd', 0.0)):.4f} | "
            f"{float(rule.get('regret_qd_obs', 0.0)):.4f} | "
            f"{float(rule.get('best_feasible', 0.0)):.4f} | "
            f"{float(rule.get('shortcut', 0.0)):.4f} | "
            f"{float(rule.get('entry', 0.0)):.4f} | "
            f"{float(rule.get('indoor', 0.0)):.4f} | "
            f"{float(rule.get('floor', 0.0)):.4f} |"
        )
        lines.extend(["", "Comparisons from rule-local to baselines:", ""])
        lines.append("| Baseline | Available | QD delta | Regret reduction | Shortcut delta | Entry delta | Indoor delta | Floor delta |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for baseline, row in (decision.get("comparisons") or {}).items():
            lines.append(
                f"| {baseline} | `{row.get('available')}` | "
                f"{float(row.get('qd_delta', 0.0)):.4f} | "
                f"{float(row.get('regret_reduction', 0.0)):.4f} | "
                f"{float(row.get('shortcut_delta', 0.0)):.4f} | "
                f"{float(row.get('entry_delta', 0.0)):.4f} | "
                f"{float(row.get('indoor_delta', 0.0)):.4f} | "
                f"{float(row.get('floor_delta', 0.0)):.4f} |"
            )
        lines.append(
            "- Decision: Patch179 does not pass as a clean validation-layer win. The rule-local variant improves some "
            "entry/floor/shortcut quantities relative to several baselines, but loses QD/regret to sampling and pymoo "
            "baselines. Treat it as an anti-exploit boundary result, not as a city-scene main victory."
        )
    patch180 = report.get("patch180_urban_rule_frontier_gate") or {}
    if patch180.get("decision"):
        decision = patch180.get("decision") or {}
        rule = decision.get("rule_frontier") or {}
        lines.extend(["", "## Patch180 Urban/Indoor Rule-Frontier Gate", ""])
        lines.append(
            "- Role: immediate structural follow-up to Patch179. It tests whether rule-frontier parent/proposal pressure "
            "can preserve coverage while improving entry, indoor coverage, floor compliance, and shortcut risk."
        )
        lines.append("| Method | Cells | QD-score | Regret_QD obs | Best feasible | Feasible rate | Shortcut | Entry | Indoor | Floor |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        lines.append(
            f"| rule-frontier | {float(rule.get('cells', 0.0)):.4f} | "
            f"{float(rule.get('qd', 0.0)):.4f} | "
            f"{float(rule.get('regret_qd_obs', 0.0)):.4f} | "
            f"{float(rule.get('best_feasible', 0.0)):.4f} | "
            f"{float(rule.get('feasible_rate', 0.0)):.4f} | "
            f"{float(rule.get('shortcut', 0.0)):.4f} | "
            f"{float(rule.get('entry', 0.0)):.4f} | "
            f"{float(rule.get('indoor', 0.0)):.4f} | "
            f"{float(rule.get('floor', 0.0)):.4f} |"
        )
        lines.extend(["", "Comparisons from rule-frontier to baselines:", ""])
        lines.append("| Baseline | Available | Cells delta | QD delta | Regret reduction | Shortcut delta | Entry delta | Indoor delta | Floor delta |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for baseline, row in (decision.get("comparisons") or {}).items():
            lines.append(
                f"| {baseline} | `{row.get('available')}` | "
                f"{float(row.get('cells_delta', 0.0)):.4f} | "
                f"{float(row.get('qd_delta', 0.0)):.4f} | "
                f"{float(row.get('regret_reduction', 0.0)):.4f} | "
                f"{float(row.get('shortcut_delta', 0.0)):.4f} | "
                f"{float(row.get('entry_delta', 0.0)):.4f} | "
                f"{float(row.get('indoor_delta', 0.0)):.4f} | "
                f"{float(row.get('floor_delta', 0.0)):.4f} |"
            )
        lines.append(
            "- Decision: Patch180 does not pass as a city/indoor candidate. It slightly improves over rule-local on "
            "QD/regret, but remains below random, Sobol, default MD-QD, and strong pymoo baselines on archive coverage/QD. "
            "Use this as evidence that rule repair alone contracts the archive; the city layer is anti-exploit stress evidence, "
            "not the main performance result."
        )
    patch179_coarse = report.get("patch179_coarse_discretization_gate") or {}
    if patch179_coarse.get("decision"):
        decision = patch179_coarse.get("decision") or {}
        lines.extend(["", "## Patch179 Coarse-Discretization Gate for Inner Actors", ""])
        lines.append(
            "- Role: mechanical re-audit of Patch171/175 per-target rows at bins 6/4/3/2. "
            "It checks whether descriptor-conditioned shared/behavior-decomposed actors failed only because the archive grid was too fine."
        )
        lines.append(
            f"- Decision: strict B1/B1R `{decision.get('strict_b1_b1r_status')}`, "
            f"coarse-to-fine smoke `{decision.get('coarse_to_fine_smoke_status')}`; "
            f"reason: {decision.get('reason')}."
        )
        lines.append("| Patch | Variant | bins | same | adjacent-L1 | L2 | L2/h | Spearman | Gate |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|")
        for row in (patch179_coarse.get("best_by_adjacent") or [])[:8]:
            gate_label = (
                "strict"
                if row.get("strict_landing_gate")
                else ("coarse" if row.get("coarse_rescue_gate") else "blocked")
            )
            lines.append(
                f"| {row.get('patch')} | `{row.get('variant')}` | {row.get('bins')} | "
                f"{float(row.get('same_cell_hit_rate', 0.0)):.4f} | "
                f"{float(row.get('adjacent_l1_le_1_hit_rate', 0.0)):.4f} | "
                f"{float(row.get('descriptor_l2_mean', 0.0)):.4f} | "
                f"{float(row.get('descriptor_l2_per_cell_edge', 0.0)):.2f} | "
                f"{float(row.get('spearman_mean', 0.0)):.4f} | {gate_label} |"
            )
        lines.append(
            "- Decision: do not scale B1R, HyperMARL, MAC-Flow, or full diffusion actor on the current inner-control data. "
            "The actor routes are boundary/negative evidence; the current mainline remains mixed inverse proposal plus bounded robustness and selected rotor replay."
        )
    patch181 = report.get("patch181_cf2x_elite_rotor_replay") or {}
    if patch181.get("gate"):
        gate = patch181.get("gate") or {}
        lines.extend(["", "## Patch181 Selected cf2x Elite Rotor Replay Gate", ""])
        lines.append(
            "- Role: selected IsaacLab/cf2x Multirotor replay of representative Patch176 mixed-inverse elites. "
            "This checks physical waypoint-tracking executability for selected elites; it is not rotor-level RL training and not full-archive physical evaluation."
        )
        lines.append("| Elite | Mode | OK | Mean xy err | Max xy err | Max z err | Min root sep | Cmd frac |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for row in patch181.get("replays", []):
            cmd_frac = row.get("model_commanded_fraction")
            min_sep = row.get("min_sampled_root_pairwise_xy_m")
            min_sep_text = f"{float(min_sep):.6f}" if min_sep is not None else "-"
            cmd_frac_text = f"{float(cmd_frac):.4f}" if cmd_frac is not None else "-"
            lines.append(
                f"| {row.get('elite_label')} | {row.get('control_mode')} | {int(bool(row.get('ok')))} | "
                f"{float(row.get('mean_sampled_xy_target_error_m') or 0.0):.6f} | "
                f"{float(row.get('max_sampled_xy_target_error_m') or 0.0):.6f} | "
                f"{float(row.get('max_sampled_abs_z_error_m') or 0.0):.6f} | "
                f"{min_sep_text} | {cmd_frac_text} |"
            )
        lines.append(
            f"- Gate: all ok `{gate.get('all_ok')}`, hover mean-xy max "
            f"`{float(gate.get('hover_mean_xy_max_m', 0.0)):.6f} m`, hover z max "
            f"`{float(gate.get('hover_z_max_m', 0.0)):.6f} m`, min root separation "
            f"`{float(gate.get('min_root_separation_m', 0.0)):.6f} m`; decision "
            f"`{gate.get('decision')}`."
        )
        lines.append(
            "- Decision: keep Patch181 as selected rotor-level replay sanity evidence for the cf2x main result. "
            "The final claim remains bounded: trajectory-level archive search plus selected IsaacLab waypoint replay, not learned rotor-level task control."
        )
    patch182_stats = report.get("patch182_b200_scaling_statistics") or {}
    if patch182_stats.get("summary"):
        lines.extend(["", "## Patch182 cf2x b200 Long-Budget Scaling", ""])
        lines.append(
            "- Role: long-budget trajectory-level scaling after Patch176/Patch181. Patch182 reruns the mixed-inverse "
            "candidate at budget 200 over five seeds with random, Sobol, default MD-QD, MAP-Elites, pymoo, and pyribs baselines."
        )
        lines.append(
            "- Important statistical boundary: with only five paired seeds, the Wilcoxon two-sided minimum p-value is 0.0625; "
            "therefore Patch182 is a scaling/effect-size replication, while Patch176 remains the stronger 10-seed significance table."
        )
        lines.append(
            "| Algorithm | n | Cells | QD-score | Best quality | Regret_QD obs | Coverage regret | Cell-quality regret |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for row in sorted(
            patch182_stats.get("summary", []),
            key=lambda item: float(item.get("qd_mean", 0.0)),
            reverse=True,
        ):
            lines.append(
                f"| {row.get('algorithm')} | {row.get('n', 0)} | "
                f"{float(row.get('cells_mean', 0.0)):.4f} +/- {float(row.get('cells_std', 0.0)):.4f} | "
                f"{float(row.get('qd_mean', 0.0)):.4f} +/- {float(row.get('qd_std', 0.0)):.4f} | "
                f"{float(row.get('best_quality_mean', 0.0)):.4f} +/- "
                f"{float(row.get('best_quality_std', 0.0)):.4f} | "
                f"{float(row.get('regret_qd_obs_mean', 0.0)):.4f} +/- "
                f"{float(row.get('regret_qd_obs_std', 0.0)):.4f} | "
                f"{float(row.get('coverage_regret_mean', 0.0)):.4f} +/- "
                f"{float(row.get('coverage_regret_std', 0.0)):.4f} | "
                f"{float(row.get('cell_quality_regret_mean', 0.0)):.4f} +/- "
                f"{float(row.get('cell_quality_regret_std', 0.0)):.4f} |"
            )
        pairwise_rows = [
            row
            for row in patch182_stats.get("pairwise", [])
            if row.get("metric") in {"cells", "qd", "regret_qd_obs"}
            and row.get("other_algorithm") in {"Sobol", "random", "md_qd_swarm"}
        ]
        if pairwise_rows:
            lines.extend(["", "Key paired tests versus the b200 mixed-inverse reference:", ""])
            lines.append(
                "| Metric | Baseline | Ref mean | Baseline mean | Advantage | Favorable seeds | Holm p | Cliff delta |"
            )
            lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
            for row in pairwise_rows:
                lines.append(
                    f"| {row.get('metric')} | {row.get('other_algorithm')} | "
                    f"{float(row.get('reference_mean', 0.0)):.4f} | "
                    f"{float(row.get('other_mean', 0.0)):.4f} | "
                    f"{float(row.get('mean_advantage', 0.0)):.4f} | "
                    f"{int(row.get('reference_better_seeds', 0))}/{int(row.get('paired_seeds', 0))} | "
                    f"{float(row.get('holm_p_two_sided', 1.0)):.6f} | "
                    f"{float(row.get('cliff_delta_reference_favored', 0.0)):.4f} |"
                )
        lines.append(
            "- Decision: Patch182 strengthens the long-budget scaling story. Mixed inverse remains best on cells, "
            "QD-score, observable Regret_QD, and coverage regret, but the claim must remain trajectory-level and "
            "coverage-regret oriented. Patch182 is not rotor-level RL training or full-archive physical validation."
        )
    patch183 = report.get("patch183_budget_scaling_trend") or {}
    patch183_rows = patch183.get("aggregate") or []
    if patch183_rows:
        lines.extend(["", "## Patch183 cf2x Budget-Scaling Trend", ""])
        lines.append(
            "- Role: reconstruct b72, b120, and b200 rows directly from immutable `results/*/run_summary.json` "
            "so the paper can claim a budget trend rather than a single lucky operating point."
        )
        if patch183.get("figure"):
            lines.append(f"- Figure: `{patch183.get('figure')}`.")
        lines.append("| Budget | Algorithm | n | Cells | QD-score | Best quality |")
        lines.append("|---:|---|---:|---:|---:|---:|")
        order = {
            "mixed inverse": 0,
            "Sobol": 1,
            "random": 2,
            "md_qd_swarm": 3,
            "age_moea2": 4,
            "pymoo_nsga2": 5,
        }
        for row in sorted(
            patch183_rows,
            key=lambda item: (int(item.get("budget", 0)), order.get(str(item.get("algorithm")), 99)),
        ):
            lines.append(
                f"| {int(row.get('budget', 0))} | {row.get('label', row.get('algorithm'))} | "
                f"{int(row.get('n', 0))} | "
                f"{float(row.get('cells_mean', 0.0)):.4f} +/- {float(row.get('cells_std', 0.0)):.4f} | "
                f"{float(row.get('qd_mean', 0.0)):.4f} +/- {float(row.get('qd_std', 0.0)):.4f} | "
                f"{float(row.get('best_quality_mean', 0.0)):.4f} +/- "
                f"{float(row.get('best_quality_std', 0.0)):.4f} |"
            )
        by_budget: dict[int, dict[str, dict[str, Any]]] = {}
        for row in patch183_rows:
            by_budget.setdefault(int(row.get("budget", 0)), {})[str(row.get("algorithm"))] = row
        advantage_rows: list[tuple[int, str, float, float]] = []
        for budget in sorted(by_budget):
            ref = by_budget[budget].get("mixed inverse")
            if not ref:
                continue
            for baseline in ["Sobol", "random", "md_qd_swarm"]:
                other = by_budget[budget].get(baseline)
                if not other:
                    continue
                advantage_rows.append(
                    (
                        budget,
                        baseline,
                        float(ref.get("cells_mean", 0.0)) - float(other.get("cells_mean", 0.0)),
                        float(ref.get("qd_mean", 0.0)) - float(other.get("qd_mean", 0.0)),
                    )
                )
        if advantage_rows:
            lines.extend(["", "Mixed-inverse advantages over key baselines:", ""])
            lines.append("| Budget | Baseline | Cells advantage | QD-score advantage |")
            lines.append("|---:|---|---:|---:|")
            for budget, baseline, cells_adv, qd_adv in advantage_rows:
                lines.append(f"| {budget} | {baseline} | {cells_adv:.4f} | {qd_adv:.4f} |")
        lines.append(
            "- Decision: Patch183 supports the bounded scaling claim. Mixed inverse improves monotonically from b72 "
            "to b120 to b200, while the QD-score and cell advantages over Sobol/random/default MD-QD are preserved "
            "and largest at b200. This is still a trajectory-level archive-search claim, not proof of full "
            "rotor-level policy learning."
        )
    patch184 = report.get("patch184_patch182_cf2x_elite_rotor_replay") or {}
    if patch184.get("gate"):
        gate = patch184.get("gate") or {}
        lines.extend(["", "## Patch184 Patch182 Selected cf2x Elite Rotor Replay", ""])
        lines.append(
            "- Role: selected IsaacLab/cf2x Multirotor replay of representative Patch182 b200 mixed-inverse elites. "
            "This extends the Patch181 sanity check from b120 elites to b200 elites, but remains selected replay, "
            "not full-archive physical validation or rotor-level RL training."
        )
        if patch184.get("claim_boundary"):
            lines.append(f"- Claim boundary: {patch184.get('claim_boundary')}.")
        elite_rows = patch184.get("elites", [])
        if elite_rows:
            lines.append("| Elite | Reason | Seed | Cell | Quality | Stored frames |")
            lines.append("|---|---|---:|---|---:|---:|")
            for item in elite_rows:
                elite = item.get("elite") or {}
                trajectory = item.get("trajectory") or {}
                lines.append(
                    f"| {item.get('label')} | {elite.get('selection_reason')} | "
                    f"{elite.get('seed')} | {elite.get('cell_id')} | "
                    f"{float(elite.get('quality', 0.0)):.4f} | "
                    f"{int(trajectory.get('stored_frames', 0))} |"
                )
        lines.extend(["", "Rotor replay rows:", ""])
        lines.append("| Elite | Mode | OK | Mean xy err | Max xy err | Max z err | Min root sep | Cmd frac |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for row in patch184.get("replays", []):
            cmd_frac = row.get("model_commanded_fraction")
            min_sep = row.get("min_sampled_root_pairwise_xy_m")
            min_sep_text = f"{float(min_sep):.6f}" if min_sep is not None else "-"
            cmd_frac_text = f"{float(cmd_frac):.4f}" if cmd_frac is not None else "-"
            lines.append(
                f"| {row.get('elite_label')} | {row.get('control_mode')} | {int(bool(row.get('ok')))} | "
                f"{float(row.get('mean_sampled_xy_target_error_m') or 0.0):.6f} | "
                f"{float(row.get('max_sampled_xy_target_error_m') or 0.0):.6f} | "
                f"{float(row.get('max_sampled_abs_z_error_m') or 0.0):.6f} | "
                f"{min_sep_text} | {cmd_frac_text} |"
            )
        lines.append(
            f"- Gate: all ok `{gate.get('all_ok')}`, hover mean-xy max "
            f"`{float(gate.get('hover_mean_xy_max_m', 0.0)):.6f} m`, hover z max "
            f"`{float(gate.get('hover_z_max_m', 0.0)):.6f} m`, min root separation "
            f"`{float(gate.get('min_root_separation_m', 0.0)):.6f} m`; decision "
            f"`{gate.get('decision')}`."
        )
        lines.append(
            "- Decision: Patch184 passes selected b200 rotor replay sanity. It strengthens the executable-trajectory "
            "evidence for the mixed-inverse mainline while preserving the strict boundary that the archive search "
            "is evaluated at trajectory level and only selected elites are replayed in IsaacLab/cf2x."
        )
    patch185 = report.get("patch185_patch182_cf2x_elite_rotor_replay_top4") or {}
    if patch185.get("gate"):
        gate = patch185.get("gate") or {}
        lines.extend(["", "## Patch185 Patch182 Top-4 cf2x Elite Rotor Replay", ""])
        lines.append(
            "- Role: broader selected IsaacLab/cf2x Multirotor replay of four representative Patch182 b200 mixed-inverse elites. "
            "This reduces the cherry-picking risk of a two-elite replay, but remains selected replay rather than full-archive "
            "physical validation."
        )
        lines.append("| Elite | Reason | Seed | Cell | Quality | Stored frames |")
        lines.append("|---|---|---:|---|---:|---:|")
        for item in patch185.get("elites", []):
            elite = item.get("elite") or {}
            trajectory = item.get("trajectory") or {}
            lines.append(
                f"| {item.get('label')} | {elite.get('selection_reason')} | "
                f"{elite.get('seed')} | {elite.get('cell_id')} | "
                f"{float(elite.get('quality', 0.0)):.4f} | "
                f"{int(trajectory.get('stored_frames', 0))} |"
            )
        lines.extend(["", "Rotor replay rows:", ""])
        lines.append("| Elite | Mode | OK | Mean xy err | Max xy err | Max z err | Min root sep | Cmd frac |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for row in patch185.get("replays", []):
            cmd_frac = row.get("model_commanded_fraction")
            min_sep = row.get("min_sampled_root_pairwise_xy_m")
            min_sep_text = f"{float(min_sep):.6f}" if min_sep is not None else "-"
            cmd_frac_text = f"{float(cmd_frac):.4f}" if cmd_frac is not None else "-"
            lines.append(
                f"| {row.get('elite_label')} | {row.get('control_mode')} | {int(bool(row.get('ok')))} | "
                f"{float(row.get('mean_sampled_xy_target_error_m') or 0.0):.6f} | "
                f"{float(row.get('max_sampled_xy_target_error_m') or 0.0):.6f} | "
                f"{float(row.get('max_sampled_abs_z_error_m') or 0.0):.6f} | "
                f"{min_sep_text} | {cmd_frac_text} |"
            )
        lines.append(
            f"- Gate: all ok `{gate.get('all_ok')}`, hover mean-xy max "
            f"`{float(gate.get('hover_mean_xy_max_m', 0.0)):.6f} m`, hover z max "
            f"`{float(gate.get('hover_z_max_m', 0.0)):.6f} m`, min root separation "
            f"`{float(gate.get('min_root_separation_m', 0.0)):.6f} m`; decision "
            f"`{gate.get('decision')}`."
        )
        lines.append(
            "- Decision: Patch185 passes the broader selected b200 rotor replay gate. The near-boundary z value "
            "(`~0.129 m`) should be reported as a physical tracking margin, not hidden. The replay evidence now "
            "supports selected executability of diverse b200 elites, while the main quantitative claim remains "
            "trajectory-level archive search."
        )
    lines.extend(["", "## Inner RL GPU Training", ""])
    for item in report["inner_rl"]:
        final_eval = item.get("metadata", {}).get("final_eval", {})
        lines.append(
            f"- `{item.get('run_name')}`: learner `{item.get('learner')}`, "
            f"device `{item.get('metadata', {}).get('device')}`, "
            f"success `{final_eval.get('success_rate')}`, coverage `{final_eval.get('coverage_rate')}`"
        )
    gpu_training_summaries = report.get("gpu_training_summaries") or []
    if gpu_training_summaries:
        lines.extend(["", "### GPU Training Suite Summaries", ""])
        for item in gpu_training_summaries:
            lines.append(
                f"- `{item.get('suite_prefix')}`: runs `{item.get('run_count')}`, "
                f"peak GPU `{item.get('gpu_peak', {}).get('utilization_percent')}%`, "
                f"peak VRAM `{item.get('gpu_peak', {}).get('memory_used_mib')} MiB`."
            )
            for row in item.get("task_rows", []):
                lines.append(
                    f"  - `{row.get('task')}`: success "
                    f"`{float(row.get('success_mean', 0.0)):.4f} +/- {float(row.get('success_sd', 0.0)):.4f}`, "
                    f"coverage `{float(row.get('coverage_mean', 0.0)):.4f} +/- "
                    f"{float(row.get('coverage_sd', 0.0)):.4f}`, violation "
                    f"`{float(row.get('violation_mean', 0.0)):.4f}`."
                )
    checkpoint_eval_summaries = report.get("checkpoint_eval_summaries") or []
    if checkpoint_eval_summaries:
        lines.extend(["", "### Checkpoint Replay Summaries", ""])
        for item in checkpoint_eval_summaries:
            lines.append(f"- `{item.get('suite_prefix')}`: replay runs `{item.get('run_count')}`.")
            for row in item.get("task_rows", []):
                lines.append(
                    f"  - `{row.get('task')}`: success "
                    f"`{float(row.get('success_mean', 0.0)):.4f} +/- {float(row.get('success_sd', 0.0)):.4f}`, "
                    f"coverage `{float(row.get('coverage_mean', 0.0)):.4f} +/- "
                    f"{float(row.get('coverage_sd', 0.0)):.4f}`, violation "
                    f"`{float(row.get('violation_mean', 0.0)):.4f}`."
                )
    lines.extend(["", "## Outer Search Matrices", ""])
    lines.append("| Run | Algorithm | Evaluator | Fidelity | Evals | Cells | QD-score | Best |")
    lines.append("|---|---|---|---|---:|---:|---:|---:|")
    for item in report["outer_runs"]:
        lines.append(
            f"| `{Path(item['run_dir']).name}` | {item.get('algorithm')} | {item.get('evaluator')} | "
            f"{item.get('fidelity')} | {item.get('evaluations')} | {item.get('archive_cell_count')} | "
            f"{float(item.get('qd_score', 0.0)):.4f} | "
            f"{float((item.get('best_candidates') or [{}])[0].get('quality', 0.0)):.4f} |"
        )
    lines.extend(["", "## IsaacSim / IsaacLab Validation", ""])
    for item in report["isaacsim_scenes"]:
        lines.append(f"- IsaacSim scene `{item.get('mission_id')}` exported: `{item.get('usd_path')}`")
    for item in report["isaacsim_policy_replays"]:
        metrics = item.get("metrics", {})
        lines.append(
            f"- IsaacSim policy replay `{item.get('mission_id')}` from `{Path(str(item.get('checkpoint', ''))).parent.name}`: "
            f"success `{metrics.get('success_rate')}`, coverage `{metrics.get('coverage_rate')}`, "
            f"steps `{item.get('steps')}`, USD `{item.get('usd_path')}`."
        )
    for item in report["isaacsim_dynamic_replays"]:
        metrics = item.get("metrics", {})
        physics = item.get("physics", {})
        lines.append(
            f"- IsaacSim dynamic rigid-body proxy `{item.get('mission_id')}` from `{Path(str(item.get('checkpoint', ''))).parent.name}`: "
            f"success `{metrics.get('success_rate')}`, coverage `{metrics.get('coverage_rate')}`, "
            f"collisions `{metrics.get('collision_events')}`, steps `{item.get('steps')}`, "
            f"rigid bodies `{physics.get('rigid_body_uavs')}`, rotor articulation `{physics.get('rotor_level_articulation')}`, "
            f"USD `{item.get('usd_path')}`."
        )
    dynamic_selections = report.get("dynamic_checkpoint_selections") or []
    if dynamic_selections:
        lines.extend(["", "### Dynamic Checkpoint Selection", ""])
        for item in dynamic_selections:
            metrics = item.get("selected_metrics", {})
            controller = item.get("controller", {})
            controller_text = ""
            if controller:
                controller_text = (
                    f", max_acc_scale `{controller.get('max_acc_scale')}`, "
                    f"drag `{controller.get('drag')}`"
                )
            lines.append(
                f"- `{Path(str(item.get('selected_checkpoint', ''))).parent.name}`: "
                f"selected episode `{item.get('selected_episode')}`, score `{item.get('selected_score')}`, "
                f"success `{metrics.get('success_rate')}`, coverage `{metrics.get('coverage_rate')}`, "
                f"collisions `{metrics.get('collision_events')}`{controller_text}."
            )
    video_summaries = report.get("cf2x_video_summaries") or []
    if video_summaries:
        lines.extend(["", "### Rendered cf2x Video Evidence", ""])
        for item in video_summaries:
            video_path = item.get("video_path", "")
            lines.append(
                f"- `{Path(str(video_path)).name}`: frames `{item.get('frames_written')}`, "
                f"duration `{item.get('duration_sec')}`, source success `{item.get('source_success_rate')}`, "
                f"source coverage `{item.get('source_coverage_rate')}`, drone USD `{item.get('drone_usd')}`."
            )
    multirotor_smokes = report.get("cf2x_multirotor_smokes") or []
    if multirotor_smokes:
        lines.extend(["", "### Patch51-Patch67 cf2x Multirotor Actuator, Controller, and Telemetry Smokes", ""])
        for item in multirotor_smokes:
            best_vertical = item.get("best_vertical_env") or {}
            best_hover = item.get("best_hover_like_env") or {}
            target_values = item.get("target_thrusts_n") or [item.get("target_thrust_n")]
            envelope_text = ""
            if item.get("per_instance"):
                envelope_text = (
                    f", target sweep `{', '.join(f'{float(value):.3f}' for value in target_values if value is not None)} N`, "
                    f"best vertical target `{float(best_vertical.get('target_thrust_n', 0.0)):.3f} N`, "
                    f"best vertical delta `{float(best_vertical.get('vertical_delta_m', 0.0)):.4f} m`, "
                    f"best horizontal drift `{float(best_vertical.get('horizontal_drift_m', 0.0)):.4f} m`"
                )
            pairwise = item.get("pairwise_separation") or {}
            pairwise_text = ""
            root_pairwise = pairwise.get("root_xy") or {}
            target_pairwise = pairwise.get("target_xy") or {}
            if root_pairwise.get("pair_count"):
                pairwise_text = (
                    f", env spacing `({float(pairwise.get('env_spacing_x_m', 0.0)):.3f}, "
                    f"{float(pairwise.get('env_spacing_y_m', 0.0)):.3f}) m`, "
                    f"root pairwise min `{float(root_pairwise.get('min_xy_m', 0.0)):.4f} m`, "
                    f"root final min `{float(root_pairwise.get('final_min_xy_m', 0.0)):.4f} m`, "
                    f"target pairwise min `{float(target_pairwise.get('min_xy_m', 0.0)):.4f} m`, "
                    f"target final min `{float(target_pairwise.get('final_min_xy_m', 0.0)):.4f} m`"
                )
            telemetry = item.get("tracker_telemetry") or {}
            telemetry_text = ""
            if telemetry:
                action_labels = item.get("tracker_action_labels") or {}
                action_label_text = ""
                if action_labels:
                    action_label_text = (
                        f", action labels ok `{action_labels.get('ok')}`, "
                        f"action fields `{', '.join(k for k, v in (action_labels.get('fields_present') or {}).items() if v)}`"
                    )
                telemetry_text = (
                    f", tracker telemetry samples `{telemetry.get('sample_count')}`, "
                    f"stride `{telemetry.get('sample_stride')}`, "
                    f"sampled max xy error `{float(telemetry.get('max_sampled_xy_target_error_m', 0.0)):.5f} m`, "
                    f"sampled mean xy error `{float(telemetry.get('mean_sampled_xy_target_error_m', 0.0)):.5f} m`, "
                    f"sampled max z error `{float(telemetry.get('max_sampled_abs_z_error_m', 0.0)):.5f} m`, "
                    f"sampled min root sep `{float(telemetry.get('min_sampled_root_pairwise_xy_m', 0.0)):.5f} m`, "
                    f"telemetry file `{Path(str(telemetry.get('path', 'cf2x_tracking_telemetry.json'))).name}`"
                    f"{action_label_text}"
                )
            controller_text = ""
            if item.get("control_mode") == "hover_pd":
                controller = item.get("controller") or {}
                final_vel = best_hover.get("final_root_velocity_w") or [0.0, 0.0, 0.0]
                final_z_vel = float(final_vel[2]) if len(final_vel) >= 3 else 0.0
                target_error_text = ""
                if "final_xy_target_error_m" in best_hover:
                    target_error_text = (
                        f"final xy target error `{float(best_hover.get('final_xy_target_error_m', 0.0)):.4f} m`, "
                        f"max xy target error `{float(best_hover.get('max_xy_target_error_m', 0.0)):.4f} m`, "
                    )
                bridge = item.get("policy_trajectory_bridge") or {}
                bridge_text = ""
                if bridge:
                    selected_agents = ", ".join(str(idx) for idx in bridge.get("selected_agent_indices", []))
                    selected_count = len(bridge.get("selected_agent_indices", []))
                    online = bridge.get("online_policy") or {}
                    online_text = ""
                    if online:
                        metrics = online.get("metrics") or {}
                        online_text = (
                            f"online policy `{online.get('learner_name')}`, "
                            f"online steps `{online.get('steps')}`, "
                            f"online success `{float(metrics.get('success_rate', 0.0)):.4f}`, "
                            f"online coverage `{float(metrics.get('coverage_rate', 0.0)):.4f}`, "
                        )
                    bridge_text = (
                        f"policy trajectory bridge source frames `{bridge.get('source_frames')}`, "
                        f"source agents `{bridge.get('source_agents')}`, selected agents `{selected_agents}`, "
                        f"selected count `{selected_count}`, "
                        f"trajectory_scale `{float(bridge.get('trajectory_scale', 0.0)):.5f}`, "
                        f"trajectory steps/frame `{bridge.get('trajectory_steps_per_frame')}`, "
                        f"{online_text}"
                    )
                controller_text = (
                    f", control mode `hover_pd`, gains `alt_kp={float(controller.get('altitude_kp', 0.0)):.3f}`, "
                    f"`alt_kd={float(controller.get('altitude_kd', 0.0)):.3f}`, "
                    f"`att_kp={float(controller.get('attitude_kp', 0.0)):.3f}`, "
                    f"`att_kd={float(controller.get('attitude_kd', 0.0)):.3f}`, "
                    f"`yaw_kd={float(controller.get('yaw_rate_kd', 0.0)):.4f}`, "
                    f"`lat_kp={float(controller.get('lateral_kp', 0.0)):.3f}`, "
                    f"`lat_kd={float(controller.get('lateral_kd', 0.0)):.3f}`, "
                    f"`max_tilt={float(controller.get('max_tilt_rad', 0.0)):.3f}`, "
                    f"best hover-like target `{float(best_hover.get('target_thrust_n', 0.0)):.3f} N`, "
                    f"hover-like vertical delta `{float(best_hover.get('vertical_delta_m', 0.0)):.4f} m`, "
                    f"hover-like horizontal drift `{float(best_hover.get('horizontal_drift_m', 0.0)):.4f} m`, "
                    f"max horizontal drift `{float(best_hover.get('max_horizontal_drift_m', 0.0)):.4f} m`, "
                    f"max z error `{float(best_hover.get('max_abs_z_error_m', 0.0)):.4f} m`, "
                    f"{target_error_text}"
                    f"{bridge_text}"
                    f"max roll/pitch `{float(best_hover.get('max_abs_roll_pitch_rad', 0.0)):.5f} rad`, "
                    f"final z velocity `{final_z_vel:.4f} m/s`"
                )
            lines.append(
                f"- `{Path(str(item.get('report_path', 'cf2x_multirotor_smoke_report.json'))).parent.name}`: "
                f"ok `{item.get('ok')}`, initialized `{item.get('multirotor_initialized')}`, "
                f"instances `{item.get('num_instances')}`, "
                f"bodies `{item.get('num_bodies')}`, thrusters `{item.get('num_thrusters')}`, "
                f"thruster names `{', '.join(str(name) for name in item.get('thruster_names', []))}`, "
                f"mean applied thrust `{float(item.get('mean_applied_thrust_n', 0.0)):.6f} N`, "
                f"vertical delta `{float(item.get('vertical_delta_m', 0.0)):.4f} m`, "
                f"export ok `{item.get('export_ok')}`{envelope_text}{pairwise_text}{telemetry_text}{controller_text}."
            )
        lines.append(
            "- Interpretation: Patch51 is rotor-level articulation/thruster wiring evidence, Patch52 is thrust-envelope calibration, "
            "Patch53 is a short-horizon hand-coded hover-like feedback smoke, Patch54 adds longer lateral position feedback, Patch55 adds a waypoint-tracking bridge, Patch56 adds a two-agent policy-trajectory command bridge, Patch57 scales that bridge to all six saved rescue agents, Patch58 adds dense-spacing rescue pairwise separation auditing, Patch59 adds a dense formation replay bridge, Patch60 generates rescue high-level commands online from a checkpoint, Patch61 generates formation high-level commands online, Patch62 slows rescue command timing before tracking with six cf2x instances, Patch63 applies the same slow-timing probe to formation as a peak-error diagnostic, Patch64 tests an intermediate formation timing point that further reduces peak error but worsens final convergence, Patch65 fills the intermediate rescue timing point, Patch67 writes sampled low-level tracker telemetry for the best rescue and formation timing settings, and Patch69 adds per-env thrust/wrench action labels to those telemetry records. These are not learned rotor-level control, learned rotor-level policy inference, "
            "final hover certification, or trained rotor-level task results."
        )
    timing_sweep = report.get("cf2x_timing_sweep") or {}
    if timing_sweep:
        lines.extend(["", "### Patch66 cf2x Online Command Timing Sweep", ""])
        lines.append(
            "| Mission | Patch | Steps/frame | Final xy mean/max (m) | Peak xy max (m) | Root min sep (m) | Online success/coverage |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for row in timing_sweep.get("rows", []):
            final_xy = row.get("final_xy_target_error_m") or {}
            max_xy = row.get("max_xy_target_error_m") or {}
            lines.append(
                "| {mission} | {patch} | {steps} | {final_mean:.5f} / {final_max:.5f} | {peak:.5f} | {sep:.5f} | {success:.4f} / {coverage:.4f} |".format(
                    mission=row.get("mission"),
                    patch=row.get("patch"),
                    steps=row.get("steps_per_frame"),
                    final_mean=float(final_xy.get("mean", 0.0)),
                    final_max=float(final_xy.get("max", 0.0)),
                    peak=float(max_xy.get("max", 0.0)),
                    sep=float(row.get("root_xy_min_pairwise_m", 0.0)),
                    success=float(row.get("online_success", 0.0)),
                    coverage=float(row.get("online_coverage", 0.0)),
                )
            )
        for item in timing_sweep.get("interpretation", []):
            lines.append(f"- {item}")
    tracker_telemetry = report.get("cf2x_tracker_telemetry") or []
    if tracker_telemetry:
        lines.extend(["", "### Patch67/Patch69 cf2x Low-Level Tracker Telemetry", ""])
        lines.append("| Run | Samples | Stride | Max sampled xy error (m) | Mean sampled xy error (m) | Max sampled z error (m) | Min sampled root sep (m) | Action labels |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
        for item in tracker_telemetry:
            action_labels = item.get("tracker_action_labels") or {}
            present = action_labels.get("fields_present") or {}
            action_label_text = "yes" if action_labels.get("ok") else "-"
            if action_labels.get("ok"):
                action_label_text = ", ".join(field for field, ok in present.items() if ok)
            lines.append(
                "| {run} | {samples} | {stride} | {max_xy:.5f} | {mean_xy:.5f} | {max_z:.5f} | {min_sep:.5f} | {action_labels} |".format(
                    run=item.get("run_name"),
                    samples=item.get("sample_count"),
                    stride=item.get("sample_stride"),
                    max_xy=float(item.get("max_sampled_xy_target_error_m", 0.0)),
                    mean_xy=float(item.get("mean_sampled_xy_target_error_m", 0.0)),
                    max_z=float(item.get("max_sampled_abs_z_error_m", 0.0)),
                    min_sep=float(item.get("min_sampled_root_pairwise_xy_m", 0.0)),
                    action_labels=action_label_text,
                )
            )
        lines.append(
            "- Interpretation: Patch67 makes the hand-coded cf2x tracker observable as a time-series artifact. Patch69 adds supervised action labels for future tracker imitation. Neither patch is itself learned low-level control."
        )
    tracker_dataset = report.get("cf2x_tracker_dataset") or {}
    if tracker_dataset:
        outputs = tracker_dataset.get("outputs") or {}
        lines.extend(["", "### Patch70 cf2x Tracker Dataset", ""])
        lines.append(
            f"- Rows `{tracker_dataset.get('rows')}`, feature dim `{tracker_dataset.get('feature_dim')}`, "
            f"label dim `{tracker_dataset.get('label_dim')}`, observed dim `{tracker_dataset.get('observed_dim')}`."
        )
        lines.append(
            f"- Mission rows: `{tracker_dataset.get('missions', {})}`."
        )
        lines.append(
            f"- Outputs: JSONL `{outputs.get('jsonl')}`, CSV `{outputs.get('csv')}`, NPZ `{outputs.get('npz')}`."
        )
        lines.append(
            "- Interpretation: Patch70 converts action-labeled telemetry into a supervised dataset contract for future imitation or learned low-level tracker work. It is not a trained controller."
        )
    tracker_imitation = report.get("cf2x_tracker_imitation") or {}
    if tracker_imitation:
        val = tracker_imitation.get("val_metrics") or {}
        train = tracker_imitation.get("train_metrics") or {}
        outputs = tracker_imitation.get("outputs") or {}
        lines.extend(["", "### Patch71 cf2x Tracker Imitation Smoke", ""])
        lines.append(
            f"- Device `{tracker_imitation.get('device')}` on `{tracker_imitation.get('gpu_name')}`, "
            f"rows `{tracker_imitation.get('rows')}`, train/val `{tracker_imitation.get('train_rows')}/{tracker_imitation.get('val_rows')}`, "
            f"peak Torch memory `{float(tracker_imitation.get('peak_torch_memory_mib', 0.0)):.2f} MiB`."
        )
        lines.append(
            f"- Train MAE `{float(train.get('mae', 0.0)):.6f}`, val MAE `{float(val.get('mae', 0.0)):.6f}`, "
            f"val thrust MAE `{float(val.get('thrust_mae_n', 0.0)):.6f} N`, "
            f"val wrench MAE `{float(val.get('wrench_mae', 0.0)):.6f}`, "
            f"val max abs error `{float(val.get('max_abs_error', 0.0)):.6f}`."
        )
        lines.append(
            f"- Outputs: model `{outputs.get('model')}`, validation predictions `{outputs.get('predictions_csv')}`."
        )
        lines.append(
            "- Interpretation: Patch71 verifies that the Patch70 dataset can drive a CUDA supervised training loop, but the holdout error means this is a data-pipeline smoke and overfit diagnostic, not a closed-loop learned tracker."
        )
    tracker_imitation_error = report.get("cf2x_tracker_imitation_error_audit") or {}
    if tracker_imitation_error:
        per_label = tracker_imitation_error.get("val_per_label_mae") or {}
        worst = tracker_imitation_error.get("worst_val_label_error") or {}
        lines.extend(["", "### Patch72 cf2x Tracker Imitation Error Audit", ""])
        for label, value in sorted(per_label.items(), key=lambda item: float(item[1]), reverse=True):
            lines.append(f"- `{label}` validation MAE `{float(value):.6f}`.")
        if worst:
            lines.append(
                f"- Worst held-out label error: `{worst.get('label')}` at step `{worst.get('step')}`, "
                f"env `{worst.get('env_index')}`, mission id `{worst.get('mission_id')}`, "
                f"target `{float(worst.get('target', 0.0)):.6f}`, prediction `{float(worst.get('prediction', 0.0)):.6f}`, "
                f"absolute error `{float(worst.get('abs_error', 0.0)):.6f}`."
            )
        lines.append(
            "- Interpretation: Patch72 identifies early-transient vertical wrench as the main low-level imitation gap. It motivates broader telemetry collection before any closed-loop learned-tracker claim."
        )
    tracker_imitation_progress = report.get("cf2x_tracker_imitation_progress") or {}
    if tracker_imitation_progress:
        lines.extend(["", "### Patch73/Patch74 cf2x Tracker Imitation Progress", ""])
        lines.append("| Run | Rows | Split | Val MAE | Thrust MAE (N) | Wrench MAE | wrench_fz_n MAE | Worst abs error |")
        lines.append("|---|---:|---|---:|---:|---:|---:|---:|")
        for row in tracker_imitation_progress.get("rows", []):
            lines.append(
                "| {name} | {rows} | {split} | {val_mae:.6f} | {thrust:.6f} | {wrench:.6f} | {fz:.6f} | {worst:.6f} |".format(
                    name=row.get("name"),
                    rows=int(row.get("rows", 0)),
                    split=row.get("split_mode"),
                    val_mae=float(row.get("val_mae", 0.0)),
                    thrust=float(row.get("val_thrust_mae_n", 0.0)),
                    wrench=float(row.get("val_wrench_mae", 0.0)),
                    fz=float(row.get("wrench_fz_mae", 0.0)),
                    worst=float(row.get("worst_abs_error", 0.0)),
                )
            )
        best = tracker_imitation_progress.get("best_by_wrench_fz_mae") or {}
        if best:
            lines.append(
                f"- Best by `wrench_fz_n` MAE: `{best.get('name')}` with "
                f"`{float(best.get('wrench_fz_mae', 0.0)):.6f}` and worst abs error "
                f"`{float(best.get('worst_abs_error', 0.0)):.6f}`."
            )
        lines.append(
            "- Interpretation: Patch73 expands early transient coverage but the legacy step split holds out most startup samples, so it is a useful negative split diagnostic. Patch74 uses a deterministic balanced split and substantially reduces vertical-wrench validation error. It is still supervised imitation of hand-coded tracker labels, not closed-loop learned control."
        )
    tracker_shadow = report.get("cf2x_tracker_shadow_patch75") or {}
    if tracker_shadow.get("rows"):
        lines.extend(["", "### Patch75 cf2x Tracker Online Shadow Inference", ""])
        lines.append("| Mission | Shadow samples | Overall MAE | Thrust MAE (N) | Wrench MAE | wrench_fz_n MAE | Worst abs error | Worst step |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for row in tracker_shadow.get("rows", []):
            lines.append(
                "| {mission} | {samples} | {overall:.6f} | {thrust:.6f} | {wrench:.6f} | {fz:.6f} | {worst:.6f} | {step} |".format(
                    mission=row.get("mission"),
                    samples=int(row.get("shadow_sample_count", 0)),
                    overall=float(row.get("overall_mae", 0.0)),
                    thrust=float(row.get("thrust_mae_n", 0.0)),
                    wrench=float(row.get("wrench_mae", 0.0)),
                    fz=float(row.get("wrench_fz_mae", 0.0)),
                    worst=float(row.get("worst_abs_error", 0.0)),
                    step=int(row.get("worst_step", -1)),
                )
            )
        combined = tracker_shadow.get("combined") or {}
        if combined:
            lines.append(
                f"- Combined online shadow samples `{combined.get('shadow_sample_count')}`; weighted overall MAE "
                f"`{float(combined.get('weighted_overall_mae', 0.0)):.6f}`; worst residual "
                f"`{combined.get('worst_label')}` in `{combined.get('worst_mission')}` at step `{combined.get('worst_step')}`."
            )
        lines.append(
            "- Interpretation: Patch75 verifies online distribution behavior for the supervised tracker model. The model is still a shadow predictor only; `hover_pd` remains the active low-level controller, and startup vertical-wrench error is the deployment risk to gate before closed-loop tests."
        )
    guarded_tracker = report.get("cf2x_guarded_tracker_patch76") or {}
    if guarded_tracker.get("rows"):
        lines.extend(["", "### Patch76 cf2x Guarded Tracker Control", ""])
        lines.append("| Mission | Variant | Role | Model cmd frac | Max xy delta vs hover (m) | Max z delta vs hover (m) | Min sep delta vs hover (m) | Shadow MAE |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|")
        for row in guarded_tracker.get("rows", []):
            if row.get("role") not in {"baseline", "rejected_direct_takeover", "selected_conservative"}:
                continue
            sep_delta = row.get("delta_vs_hover_min_sampled_root_pairwise_xy_m")
            lines.append(
                "| {mission} | {variant} | {role} | {cmd} | {dxy:.6f} | {dz:.6f} | {dsep} | {mae:.6f} |".format(
                    mission=row.get("mission"),
                    variant=row.get("variant"),
                    role=row.get("role"),
                    cmd=(
                        f"{float(row.get('model_commanded_fraction')):.4f}"
                        if row.get("model_commanded_fraction") is not None
                        else "-"
                    ),
                    dxy=float(row.get("delta_vs_hover_max_sampled_xy_target_error_m", 0.0)),
                    dz=float(row.get("delta_vs_hover_max_sampled_abs_z_error_m", 0.0)),
                    dsep=(f"{float(sep_delta):.6f}" if sep_delta is not None else "-"),
                    mae=float(row.get("shadow_overall_mae", 0.0)),
                )
            )
        decision = guarded_tracker.get("decision") or {}
        lines.append(
            f"- Decision: keep `{decision.get('claim')}` and reject `{decision.get('rejected_claim')}`."
        )
        lines.append(
            "- Interpretation: Patch76 shows that loose direct learned takeover compounds drift, while a small residual-style blend can assist `hover_pd` under state-envelope fallback. This is guarded low-level assistance evidence, not independent learned hover or rotor-level task training."
        )
    guarded_robustness = report.get("cf2x_guarded_tracker_patch77_robustness") or {}
    if guarded_robustness.get("rows"):
        lines.extend(["", "### Patch77 cf2x Guarded Tracker Robustness", ""])
        lines.append("| Mission | Seed | Cmd frac | Delta max xy (m) | Delta mean xy (m) | Delta max z (m) | Delta min sep (m) | Delta shadow MAE |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for row in guarded_robustness.get("rows", []):
            deltas = row.get("deltas_guarded_minus_hover") or {}
            lines.append(
                "| {mission} | {seed} | {cmd:.4f} | {dxy:.6f} | {dmxy:.6f} | {dz:.6f} | {dsep:.6f} | {dmae:.6f} |".format(
                    mission=row.get("mission"),
                    seed=int(row.get("seed", 0)),
                    cmd=float(row.get("model_commanded_fraction") or 0.0),
                    dxy=float(deltas.get("max_sampled_xy_target_error_m", 0.0)),
                    dmxy=float(deltas.get("mean_sampled_xy_target_error_m", 0.0)),
                    dz=float(deltas.get("max_sampled_abs_z_error_m", 0.0)),
                    dsep=float(deltas.get("min_sampled_root_pairwise_xy_m", 0.0)),
                    dmae=float(deltas.get("shadow_overall_mae", 0.0)),
                )
            )
        aggregate = guarded_robustness.get("aggregate") or {}
        metrics = aggregate.get("metrics") or {}
        max_z = metrics.get("max_sampled_abs_z_error_m") or {}
        lines.append(
            f"- Aggregate: max-z guarded wins `{max_z.get('guarded_win_count')}/{max_z.get('pair_count')}` "
            f"with mean guarded-minus-hover delta `{float(max_z.get('mean_delta_guarded_minus_hover', 0.0)):.6f} m`."
        )
        decision = guarded_robustness.get("decision") or {}
        lines.append(
            f"- Decision: keep as `{decision.get('keep_as')}` and reject `{decision.get('rejected_claim')}`."
        )
        lines.append(
            "- Interpretation: Patch77 verifies that the selected guard is executable on additional seeds but seed-dependent. It narrows Patch76 to guarded residual-assistance evidence with a z-axis robustness limitation."
        )
    collective_guard = report.get("cf2x_guarded_tracker_patch78_collective") or {}
    if collective_guard.get("rows"):
        lines.extend(["", "### Patch78 cf2x Collective-Preserving Guarded Residual", ""])
        lines.append("| Mission | Seed | Cmd frac | z gate | Delta max xy vs hover (m) | Delta max z vs hover (m) | Delta max z vs Patch77 (m) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for row in collective_guard.get("rows", []):
            p78 = row.get("patch78_guarded") or {}
            dh = row.get("delta_patch78_minus_hover") or {}
            dp = row.get("delta_patch78_minus_patch77") or {}
            lines.append(
                "| {mission} | {seed} | {cmd:.4f} | {zgate:.2f} | {dxy:.6f} | {dz:.6f} | {dzp77:.6f} |".format(
                    mission=row.get("mission"),
                    seed=int(row.get("seed", 0)),
                    cmd=float(p78.get("model_commanded_fraction") or 0.0),
                    zgate=float(p78.get("max_z_error_m") or 0.0),
                    dxy=float(dh.get("max_sampled_xy_target_error_m", 0.0)),
                    dz=float(dh.get("max_sampled_abs_z_error_m", 0.0)),
                    dzp77=float(dp.get("max_sampled_abs_z_error_m", 0.0)),
                )
            )
        agg_hover = collective_guard.get("aggregate_vs_hover", {}).get("metrics", {})
        agg_p77 = collective_guard.get("aggregate_vs_patch77", {}).get("metrics", {})
        z_hover = agg_hover.get("max_sampled_abs_z_error_m") or {}
        z_p77 = agg_p77.get("max_sampled_abs_z_error_m") or {}
        lines.append(
            f"- Aggregate vs hover: max-z wins `{z_hover.get('win_count')}/{z_hover.get('pair_count')}`, "
            f"mean delta `{float(z_hover.get('mean_delta', 0.0)):.6f} m`."
        )
        lines.append(
            f"- Aggregate vs Patch77 guarded: max-z wins `{z_p77.get('win_count')}/{z_p77.get('pair_count')}`, "
            f"mean delta `{float(z_p77.get('mean_delta', 0.0)):.6f} m`."
        )
        decision = collective_guard.get("decision") or {}
        lines.append(
            f"- Decision: keep as `{decision.get('keep_as')}` and reject `{decision.get('rejected_claim')}`."
        )
        lines.append(
            "- Interpretation: Patch78 fixes most of Patch77's z-axis regression by preserving the hover collective channel, but it remains guarded residual assistance over `hover_pd`."
        )
    patch116_guard = report.get("cf2x_guarded_tracker_patch116_robustness") or {}
    if patch116_guard.get("rows"):
        lines.extend(["", "### Patch116 cf2x Guarded Tracker Robustness Expansion", ""])
        lines.append("| Mission | Seed | Source | Cmd frac | Delta max xy (m) | Delta mean xy (m) | Delta max z (m) | Delta min sep (m) |")
        lines.append("|---|---:|---|---:|---:|---:|---:|---:|")
        for row in patch116_guard.get("rows", []):
            guarded = row.get("guarded_collective") or {}
            delta = row.get("delta_guarded_minus_hover") or {}
            lines.append(
                "| {mission} | {seed} | {source} | {cmd:.4f} | {dxy:.6f} | {dmxy:.6f} | {dz:.6f} | {dsep:.6f} |".format(
                    mission=row.get("mission"),
                    seed=int(row.get("seed", 0)),
                    source=row.get("source"),
                    cmd=float(guarded.get("model_commanded_fraction") or 0.0),
                    dxy=float(delta.get("max_sampled_xy_target_error_m", 0.0)),
                    dmxy=float(delta.get("mean_sampled_xy_target_error_m", 0.0)),
                    dz=float(delta.get("max_sampled_abs_z_error_m", 0.0)),
                    dsep=float(delta.get("min_sampled_root_pairwise_xy_m", 0.0)),
                )
            )
        aggregate = patch116_guard.get("aggregate") or {}
        metrics = aggregate.get("metrics") or {}
        lines.append(
            f"- Aggregate: pairs `{aggregate.get('pair_count')}`, all ok `{aggregate.get('all_ok')}`, "
            f"mean commanded fraction `{float(aggregate.get('mean_model_commanded_fraction', 0.0)):.4f}`."
        )
        for metric in [
            "max_sampled_xy_target_error_m",
            "mean_sampled_xy_target_error_m",
            "max_sampled_abs_z_error_m",
            "min_sampled_root_pairwise_xy_m",
        ]:
            stats = metrics.get(metric) or {}
            lines.append(
                f"- `{metric}`: mean guarded-minus-hover delta "
                f"`{float(stats.get('mean_delta', 0.0)):.6f}`, wins "
                f"`{stats.get('win_count')}/{stats.get('pair_count')}`."
            )
        decision = report.get("cf2x_guarded_tracker_patch116_decision") or {}
        lines.append(
            f"- Decision: keep as `{decision.get('status')}`."
        )
        lines.append(
            "- Interpretation: Patch116 extends Patch78 to four seeds per mission and validates the long-horizon cf2x paired audit path. The result is mixed: rescue is mildly favorable, but formation z error regresses, so this is robustness diagnosis rather than a uniform learned low-level controller win."
        )
    tracker_telemetry_summary = report.get("cf2x_tracker_telemetry_summary") or {}
    if tracker_telemetry_summary.get("run_summaries"):
        lines.extend(["", "### Patch68 cf2x Tracker Telemetry Summary", ""])
        lines.append("| Mission | Samples | Steps/frame | Max xy range (m) | Mean xy range (m) | Max z range (m) | Root min sep range (m) | Worst xy sample |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
        for row in tracker_telemetry_summary.get("run_summaries", []):
            worst = row.get("worst_xy_sample", {})
            lines.append(
                "| {mission} | {samples} | {steps} | {xy_min:.5f}-{xy_max:.5f} | {mean_min:.5f}-{mean_max:.5f} | {z_min:.5f}-{z_max:.5f} | {sep_min:.5f}-{sep_max:.5f} | step {worst_step}, t={worst_t:.3f}s |".format(
                    mission=row.get("mission"),
                    samples=row.get("sample_count"),
                    steps=row.get("steps_per_frame"),
                    xy_min=float((row.get("max_xy_target_error_m") or {}).get("min", 0.0)),
                    xy_max=float((row.get("max_xy_target_error_m") or {}).get("max", 0.0)),
                    mean_min=float((row.get("mean_xy_target_error_m") or {}).get("min", 0.0)),
                    mean_max=float((row.get("mean_xy_target_error_m") or {}).get("max", 0.0)),
                    z_min=float((row.get("max_abs_z_error_m") or {}).get("min", 0.0)),
                    z_max=float((row.get("max_abs_z_error_m") or {}).get("max", 0.0)),
                    sep_min=float((row.get("root_pairwise_min_xy_m") or {}).get("min", 0.0)),
                    sep_max=float((row.get("root_pairwise_min_xy_m") or {}).get("max", 0.0)),
                    worst_step=int(worst.get("step", 0)),
                    worst_t=float(worst.get("sim_time_s", 0.0)),
                )
            )
        outputs = tracker_telemetry_summary.get("outputs", {})
        if outputs:
            lines.append(
                f"- Outputs: JSON `{outputs.get('json')}`, CSV `{outputs.get('csv')}`, figure `{outputs.get('figure')}`."
            )
        lines.append(
            "- Interpretation: Patch68 is a paper-facing telemetry analysis layer. It explains when and where the tracker errors peak, but it is still evidence about a hand-coded tracker rather than a learned low-level controller."
        )
    for item in report["isaaclab_evals"]:
        lines.append(f"- F4 eval `{item.get('output_dir')}` with {len(item.get('evaluations', []))} candidate(s).")
    lines.extend(["", "## Parallel GPU Pressure Training", ""])
    for item in report.get("parallel_gpu_training", []):
        lines.append(
            f"- `{item.get('suite_name')}`: workers `{item.get('workers')}`, "
            f"max GPU util `{item.get('max_gpu_util_percent')}%`, "
            f"max memory `{item.get('max_memory_used_mib')} MiB`, "
            f"max power `{item.get('max_power_w')} W`."
        )
    lines.extend(
        [
            "",
            "## Interpretation Rules",
            "",
            "- This report is an executable experiment package; inspect each run's budget, seeds, and fidelity before making a paper claim.",
            "- The current formal profile provides multi-seed outer search, CUDA inner training, GPU pressure logs, F4-style evaluation, and IsaacSim policy replay evidence.",
            "- Patch27/28 upgrade and stabilize the Torch learner as a local centralized-critic MAPPO bridge with learner-gene wiring and best-checkpoint selection; Patch29 verifies selected high-level replay but exposes dynamic proxy collisions; Patch30 rejects blunt dynamics penalties; Patch31 adds dynamic checkpoint selection; Patch33-Patch39 add collision-source diagnosis, predictive safety, and initial-spacing repair. This is not a final rotor-level MAPPO/FPO/ReinFlow implementation.",
            "- It is still not a final paper superiority claim until public benchmark APIs and faithful baseline implementations are wired or validated.",
            "- Reviewer-facing baseline rows should distinguish local scaffold baselines from vetted `pymoo` and `pyribs` backends.",
            "- The theory framing is descriptor-conditioned multi-fidelity QD: estimate descriptor-cell fidelity gaps, minimize high-fidelity archive regret under budget, and keep high-fidelity feedback mostly in promotion/calibration unless entropy and coverage guards allow local generation feedback.",
            "- IsaacSim headless USD export, kinematic policy replay, dynamic rigid-body proxy replay, Patch51 cf2x Multirotor actuator smoke, Patch52 thrust envelope, Patch53 hand-coded hover-like feedback smoke, Patch54 lateral feedback, Patch55 waypoint tracking, Patch56 two-agent policy trajectory command tracking, Patch57 six-agent rescue command tracking, Patch58 dense-spacing rescue pairwise separation auditing, Patch59 dense formation command tracking, Patch60 online rescue high-level policy command tracking, Patch61 online formation high-level policy command tracking, Patch62 slow-timing online rescue command tracking, Patch63 slow-timing online formation command tracking, Patch64 mid-timing online formation command tracking, Patch65 mid-timing online rescue command tracking, Patch66 timing-sweep summary, Patch67 low-level tracker telemetry, Patch68 telemetry summary/figure, Patch69 action-labeled tracker telemetry, Patch70 supervised tracker dataset export, Patch71 GPU tracker-imitation smoke, and Patch72 imitation-error audit are verified; learned hover control, learned rotor-level policy inference, and rotor-level task training remain future work.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    environment = _read_optional(root / "results/system_checks/gpu_isaaclab_check.json") or {}
    public_benchmarks = _read_optional(root / "results/public_benchmarks/public_benchmark_availability.json") or {}
    marvel_official_smokes = []
    for path in _latest_many(root, "results/public_benchmarks/marvel_official_smoke*.json"):
        payload = _read_optional(path)
        if payload:
            payload["output_path"] = str(path)
            marvel_official_smokes.append(payload)
    marvel_official_candidate_bridges = []
    for path in _latest_many(
        root,
        "results/public_benchmarks/marvel_official_candidates*/marvel_official_candidate_bridge.json",
    ):
        payload = _read_optional(path)
        if payload:
            payload["output_path"] = str(path)
            marvel_official_candidate_bridges.append(payload)
    marvel_official_candidate_bridge_comparison = (
        _read_optional(root / "paper_notes/marvel_official_candidate_bridge_comparison.json") or {}
    )
    marvel_official_multiseed_summary = (
        _read_optional(root / "paper_notes/patch112_marvel_official_multiseed/marvel_official_multiseed_summary.json")
        or {}
    )
    patch113_marvel_policy_injection = (
        _read_optional(root / "paper_notes/patch113_marvel_policy_injection_audit/marvel_policy_injection_summary.json")
        or {}
    )
    patch114_marvel_policy_distillation = (
        _read_optional(
            root
            / "results/public_benchmarks/marvel_policy_distillation_patch114_mdqd_s7_top1/marvel_policy_distillation_smoke.json"
        )
        or {}
    )
    patch114_marvel_policy_distillation_decision = (
        _read_optional(root / "paper_notes/patch114_marvel_policy_distillation/patch114_decision.json")
        or {}
    )
    patch115_marvel_guarded_distillation = (
        _read_optional(
            root
            / "results/public_benchmarks/marvel_guarded_distillation_patch115_mdqd_s7_top1/marvel_guarded_distillation_matrix.json"
        )
        or {}
    )
    patch115_marvel_guarded_distillation_decision = (
        _read_optional(root / "paper_notes/patch115_marvel_guarded_distillation/patch115_decision.json")
        or {}
    )
    sarenv_official_smokes = []
    for path in _latest_many(root, "results/public_benchmarks/sarenv_official*.json"):
        payload = _read_optional(path)
        if payload:
            payload["output_path"] = str(path)
            sarenv_official_smokes.append(payload)
    sarenv_official_candidate_bridges = []
    for path in _latest_many(root, "results/public_benchmarks/sarenv_official_candidates*/sarenv_official_candidate_bridge.json"):
        payload = _read_optional(path)
        if payload:
            payload["output_path"] = str(path)
            sarenv_official_candidate_bridges.append(payload)
    sarenv_official_candidate_bridge_comparison = (
        _read_optional(root / "paper_notes/sarenv_official_candidate_bridge_comparison.json") or {}
    )
    fidelity_gap_analysis = _read_optional(root / "paper_notes/fidelity_gap_analysis/fidelity_gap_analysis.json") or {}
    sarenv_official_bridge_multiseed_summaries = []
    for path in _latest_many(root, "paper_notes/patch*_official_bridge*/sarenv_official_bridge_multiseed_summary.json"):
        payload = _read_optional(path)
        if payload:
            payload["output_path"] = str(path)
            sarenv_official_bridge_multiseed_summaries.append(payload)
    sarenv_active_promotion_summaries = []
    for path in _latest_many(root, "results/public_benchmarks/sarenv_active_promotion*/active_promotion_summary.json"):
        payload = _read_optional(path)
        if payload:
            payload["output_path"] = str(path)
            sarenv_active_promotion_summaries.append(payload)
    patch20_feedback_generation = (
        _read_optional(root / "figures/patch20_feedback_generation/patch20_feedback_generation.json") or {}
    )
    patch25_formalheavy_active_promotion = (
        _read_optional(root / "paper_notes/patch25_formalheavy_active_promotion/patch25_summary.json") or {}
    )
    patch25_formalheavy_active_promotion_deltas = (
        _read_optional(root / "paper_notes/patch25_formalheavy_active_promotion/patch25_paired_deltas.json") or {}
    )
    patch26_sarenv_official_outer_loop = (
        _read_optional(root / "paper_notes/patch26_sarenv_official_outer_loop/patch26_summary.json") or {}
    )
    patch42_sarenv_official_outer_loop = (
        _read_optional(root / "paper_notes/patch42_sarenv_official_outer_loop/patch42_summary.json") or {}
    )
    patch45_scout_refine_pop16 = (
        _read_optional(root / "paper_notes/patch45_scout_refine_pop16_official_outer_loop/patch42_summary.json") or {}
    )
    patch46_balanced_scout_refine_pop16 = (
        _read_optional(root / "paper_notes/patch46_scout_refine_balanced_pop16_official_outer_loop/patch42_summary.json") or {}
    )
    patch47_scout_refine_pop16_b72 = (
        _read_optional(root / "paper_notes/patch47_scout_refine_pop16_official_outer_b72/patch42_summary.json") or {}
    )
    patch48_vetted_official_baselines_b72 = (
        _read_optional(root / "paper_notes/patch48_vetted_official_baselines_b72/patch42_summary.json") or {}
    )
    patch50_mdqd_age2_portfolio_b72 = (
        _read_optional(root / "paper_notes/patch50_mdqd_age2_portfolio_b72/patch42_summary.json") or {}
    )
    patch81_coverage_portfolio_b72 = (
        _read_optional(root / "paper_notes/patch81_coverage_portfolio_b72/patch42_summary.json") or {}
    )
    patch81_decision = (
        _read_optional(root / "paper_notes/patch81_coverage_portfolio_b72/patch81_decision.json") or {}
    )
    patch82_portfolio_component_attribution = (
        _read_optional(
            root / "paper_notes/patch82_portfolio_component_attribution/portfolio_component_attribution.json"
        )
        or {}
    )
    patch83_adaptive_portfolio_b72 = (
        _read_optional(root / "paper_notes/patch83_adaptive_portfolio_b72/patch42_summary.json") or {}
    )
    patch83_decision = (
        _read_optional(root / "paper_notes/patch83_adaptive_portfolio_b72/patch83_decision.json") or {}
    )
    patch84_strict_adaptive_portfolio_b72 = (
        _read_optional(root / "paper_notes/patch84_strict_adaptive_portfolio_b72/patch42_summary.json") or {}
    )
    patch84_decision = (
        _read_optional(root / "paper_notes/patch84_strict_adaptive_portfolio_b72/patch84_decision.json") or {}
    )
    patch85_soft_split_adaptive_portfolio_b72 = (
        _read_optional(root / "paper_notes/patch85_soft_split_adaptive_portfolio_b72/patch42_summary.json") or {}
    )
    patch85_decision = (
        _read_optional(root / "paper_notes/patch85_soft_split_adaptive_portfolio_b72/patch85_decision.json") or {}
    )
    patch86_region_gain_adaptive_portfolio_b72 = (
        _read_optional(root / "paper_notes/patch86_region_gain_adaptive_portfolio_b72/patch42_summary.json") or {}
    )
    patch86_decision = (
        _read_optional(root / "paper_notes/patch86_region_gain_adaptive_portfolio_b72/patch86_decision.json") or {}
    )
    patch87_region_frontier_adaptive_portfolio_b72 = (
        _read_optional(root / "paper_notes/patch87_region_frontier_adaptive_portfolio_b72/patch42_summary.json") or {}
    )
    patch87_decision = (
        _read_optional(root / "paper_notes/patch87_region_frontier_adaptive_portfolio_b72/patch87_decision.json") or {}
    )
    patch88_descriptor_steering_error = (
        _read_optional(root / "paper_notes/patch88_descriptor_steering_error/descriptor_steering_error_audit.json")
        or {}
    )
    patch89_region_gain_prescreen_b72 = (
        _read_optional(root / "paper_notes/patch89_region_gain_prescreen_official_outer_b72/patch42_summary.json")
        or {}
    )
    patch89_region_frontier_prescreen_b72 = (
        _read_optional(
            root / "paper_notes/patch89_region_frontier_prescreen_official_outer_b72/patch42_summary.json"
        )
        or {}
    )
    patch89_prescreen_descriptor_steering = (
        _read_optional(root / "paper_notes/patch89_prescreen_descriptor_steering_b72/descriptor_steering_error_audit.json")
        or {}
    )
    patch89_decision = (
        _read_optional(root / "paper_notes/patch89_prescreen_adaptive_portfolio_b72/patch89_decision.json")
        or {}
    )
    patch90_target_acquisition_prescreen_b36 = (
        _read_optional(root / "paper_notes/patch90_target_acquisition_prescreen_official_outer_b36/patch42_summary.json")
        or {}
    )
    patch90_target_acquisition_descriptor_steering = (
        _read_optional(
            root / "paper_notes/patch90_target_acquisition_descriptor_steering_b36/descriptor_steering_error_audit.json"
        )
        or {}
    )
    patch90_decision = (
        _read_optional(root / "paper_notes/patch90_target_acquisition_prescreen_b36/patch90_decision.json")
        or {}
    )
    patch91_inverse_target_acquisition_b36 = (
        _read_optional(root / "paper_notes/patch91_inverse_target_acquisition_official_outer_b36/patch42_summary.json")
        or {}
    )
    patch91_inverse_target_acquisition_descriptor_steering = (
        _read_optional(
            root / "paper_notes/patch91_inverse_target_acquisition_descriptor_steering_b36/descriptor_steering_error_audit.json"
        )
        or {}
    )
    patch91_decision = (
        _read_optional(root / "paper_notes/patch91_inverse_target_acquisition_b36/patch91_decision.json")
        or {}
    )
    patch92_descriptor_landing_learnability = (
        _read_optional(
            root / "paper_notes/patch92_descriptor_landing_learnability/descriptor_landing_learnability.json"
        )
        or {}
    )
    patch92_decision = (
        _read_optional(root / "paper_notes/patch92_descriptor_landing_learnability/patch92_decision.json")
        or {}
    )
    patch93_learned_target_acquisition_b36 = (
        _read_optional(root / "paper_notes/patch93_learned_target_acquisition_official_outer_b36/patch42_summary.json")
        or {}
    )
    patch93_learned_target_acquisition_descriptor_steering = (
        _read_optional(
            root / "paper_notes/patch93_learned_target_acquisition_descriptor_steering_b36/descriptor_steering_error_audit.json"
        )
        or {}
    )
    patch93_decision = (
        _read_optional(root / "paper_notes/patch93_learned_target_acquisition_b36/patch93_decision.json")
        or {}
    )
    patch94_learned_archive_gain_b36 = (
        _read_optional(root / "paper_notes/patch94_learned_archive_gain_official_outer_b36/patch42_summary.json")
        or {}
    )
    patch94_learned_archive_gain_descriptor_steering = (
        _read_optional(
            root / "paper_notes/patch94_learned_archive_gain_descriptor_steering_b36/descriptor_steering_error_audit.json"
        )
        or {}
    )
    patch94_decision = (
        _read_optional(root / "paper_notes/patch94_learned_archive_gain_b36/patch94_decision.json")
        or {}
    )
    patch94_learned_archive_gain_b72 = (
        _read_optional(root / "paper_notes/patch94_learned_archive_gain_official_outer_b72/patch42_summary.json")
        or {}
    )
    patch94_learned_archive_gain_descriptor_steering_b72 = (
        _read_optional(
            root / "paper_notes/patch94_learned_archive_gain_descriptor_steering_b72/descriptor_steering_error_audit.json"
        )
        or {}
    )
    patch94_b72_decision = (
        _read_optional(root / "paper_notes/patch94_learned_archive_gain_b72/patch94_decision.json")
        or {}
    )
    patch99_official_response_learnability = (
        _read_optional(
            root / "paper_notes/patch99_official_response_learnability_b36_recent/official_response_learnability.json"
        )
        or {}
    )
    patch100_official_response_b36 = (
        _read_optional(root / "paper_notes/patch100_official_response_surrogate_b36/patch42_summary.json")
        or {}
    )
    patch100_official_response_b72 = (
        _read_optional(root / "paper_notes/patch100_official_response_surrogate_b72/patch42_summary.json")
        or {}
    )
    patch100_descriptor_steering_b36 = (
        _read_optional(
            root / "paper_notes/patch100_official_response_descriptor_steering_b36/descriptor_steering_error_audit.json"
        )
        or {}
    )
    patch100_descriptor_steering_b72 = (
        _read_optional(
            root / "paper_notes/patch100_official_response_descriptor_steering_b72/descriptor_steering_error_audit.json"
        )
        or {}
    )
    patch100_decision = (
        _read_optional(root / "paper_notes/patch100_official_response_surrogate_b72/patch100_decision.json")
        or {}
    )
    patch80_pvoi_gated_b36 = (
        _read_optional(root / "paper_notes/patch80_pvoi_gated_official_outer_b36/patch42_summary.json") or {}
    )
    patch80_decision = (
        _read_optional(root / "paper_notes/patch80_pvoi_gated_official_outer_b36/patch80_decision.json") or {}
    )
    high_fidelity_archive_regret = (
        _read_optional(root / "paper_notes/high_fidelity_archive_regret/high_fidelity_archive_regret.json") or {}
    )
    patch42_high_fidelity_archive_regret = (
        _read_optional(root / "paper_notes/high_fidelity_archive_regret_patch42_b36/high_fidelity_archive_regret.json") or {}
    )
    patch45_high_fidelity_archive_regret = (
        _read_optional(root / "paper_notes/high_fidelity_archive_regret_patch45_scout_refine_pop16_b36/high_fidelity_archive_regret.json") or {}
    )
    patch46_high_fidelity_archive_regret = (
        _read_optional(root / "paper_notes/high_fidelity_archive_regret_patch46_scout_refine_balanced_pop16_b36/high_fidelity_archive_regret.json") or {}
    )
    patch47_high_fidelity_archive_regret = (
        _read_optional(root / "paper_notes/high_fidelity_archive_regret_patch47_scout_refine_pop16_b72/high_fidelity_archive_regret.json") or {}
    )
    patch48_high_fidelity_archive_regret = (
        _read_optional(root / "paper_notes/high_fidelity_archive_regret_patch48_vetted_baselines_b72/high_fidelity_archive_regret.json") or {}
    )
    patch50_high_fidelity_archive_regret = (
        _read_optional(root / "paper_notes/high_fidelity_archive_regret_patch50_portfolio_vs_patch48_b72/high_fidelity_archive_regret.json") or {}
    )
    patch81_high_fidelity_archive_regret = (
        _read_optional(root / "paper_notes/high_fidelity_archive_regret_patch81_coverage_portfolio_vs_patch50_b72/high_fidelity_archive_regret.json") or {}
    )
    patch83_high_fidelity_archive_regret = (
        _read_optional(
            root
            / "paper_notes/high_fidelity_archive_regret_patch83_adaptive_portfolio_vs_patch50_patch81_b72/high_fidelity_archive_regret.json"
        )
        or {}
    )
    patch84_high_fidelity_archive_regret = (
        _read_optional(
            root
            / "paper_notes/high_fidelity_archive_regret_patch84_strict_adaptive_vs_patch50_patch81_patch83_b72/high_fidelity_archive_regret.json"
        )
        or {}
    )
    patch85_high_fidelity_archive_regret = (
        _read_optional(
            root
            / "paper_notes/high_fidelity_archive_regret_patch85_soft_split_vs_patch50_patch81_patch83_patch84_b72/high_fidelity_archive_regret.json"
        )
        or {}
    )
    patch86_high_fidelity_archive_regret = (
        _read_optional(
            root
            / "paper_notes/high_fidelity_archive_regret_patch86_region_gain_vs_patch50_patch81_patch83_patch84_patch85_b72/high_fidelity_archive_regret.json"
        )
        or {}
    )
    patch87_high_fidelity_archive_regret = (
        _read_optional(
            root
            / "paper_notes/high_fidelity_archive_regret_patch87_region_frontier_vs_patch50_patch81_patch83_patch84_patch85_patch86_b72/high_fidelity_archive_regret.json"
        )
        or {}
    )
    patch89_high_fidelity_archive_regret = (
        _read_optional(
            root
            / "paper_notes/high_fidelity_archive_regret_patch89_prescreen_vs_patch50_patch81_patch83_patch84_patch85_patch86_patch87_b72/high_fidelity_archive_regret.json"
        )
        or {}
    )
    patch90_high_fidelity_archive_regret = (
        _read_optional(
            root / "paper_notes/high_fidelity_archive_regret_patch90_target_acquisition_b36/high_fidelity_archive_regret.json"
        )
        or {}
    )
    patch91_high_fidelity_archive_regret = (
        _read_optional(
            root / "paper_notes/high_fidelity_archive_regret_patch91_inverse_target_acquisition_b36/high_fidelity_archive_regret.json"
        )
        or {}
    )
    patch93_high_fidelity_archive_regret = (
        _read_optional(
            root / "paper_notes/high_fidelity_archive_regret_patch93_learned_target_acquisition_b36/high_fidelity_archive_regret.json"
        )
        or {}
    )
    patch94_high_fidelity_archive_regret = (
        _read_optional(
            root / "paper_notes/high_fidelity_archive_regret_patch94_learned_archive_gain_b36/high_fidelity_archive_regret.json"
        )
        or {}
    )
    patch94_b72_high_fidelity_archive_regret = (
        _read_optional(
            root / "paper_notes/high_fidelity_archive_regret_patch94_learned_archive_gain_b72/high_fidelity_archive_regret.json"
        )
        or {}
    )
    patch100_high_fidelity_archive_regret_b36 = (
        _read_optional(
            root / "paper_notes/high_fidelity_archive_regret_patch100_official_response_b36/high_fidelity_archive_regret.json"
        )
        or {}
    )
    patch100_high_fidelity_archive_regret_b72 = (
        _read_optional(
            root / "paper_notes/high_fidelity_archive_regret_patch100_official_response_b72/high_fidelity_archive_regret.json"
        )
        or {}
    )
    patch101_expanded_official_response_b24 = (
        _read_optional(root / "paper_notes/patch101_expanded_official_response_b24/patch42_summary.json") or {}
    )
    patch101_expanded_archive_gain_b24 = (
        _read_optional(root / "paper_notes/patch101_expanded_archive_gain_b24/patch42_summary.json") or {}
    )
    patch101_expanded_adaptive_portfolio_b24 = (
        _read_optional(root / "paper_notes/patch101_expanded_adaptive_portfolio_b24/patch42_summary.json") or {}
    )
    patch101_expanded_core_baselines_b24 = (
        _read_optional(root / "paper_notes/patch101_expanded_core_baselines_b24/patch42_summary.json") or {}
    )
    patch101_expanded_high_fidelity_archive_regret_b24 = (
        _read_optional(root / "paper_notes/high_fidelity_archive_regret_patch101_expanded_b24/high_fidelity_archive_regret.json")
        or {}
    )
    patch101_expanded_descriptor_steering_b24 = (
        _read_optional(root / "paper_notes/patch101_expanded_descriptor_steering_b24/descriptor_steering_error_audit.json")
        or {}
    )
    patch101_decision = (
        _read_optional(root / "paper_notes/patch101_expanded_official_stress_b24/patch101_decision.json")
        or {}
    )
    patch103_pvoi_response_b36 = _read_optional(root / "paper_notes/patch103_pvoi_response_b36/patch42_summary.json") or {}
    patch103_high_fidelity_archive_regret_core_b36 = (
        _read_optional(
            root / "paper_notes/high_fidelity_archive_regret_patch103_pvoi_response_core_b36/high_fidelity_archive_regret.json"
        )
        or {}
    )
    patch103_descriptor_steering_b36 = (
        _read_optional(root / "paper_notes/patch103_pvoi_response_descriptor_steering_b36/descriptor_steering_error_audit.json")
        or {}
    )
    patch103_decision = _read_optional(root / "paper_notes/patch103_pvoi_response_b36/patch103_decision.json") or {}
    patch104_lcb_response_b36 = _read_optional(root / "paper_notes/patch104_lcb_response_b36/patch42_summary.json") or {}
    patch104_high_fidelity_archive_regret_core_b36 = (
        _read_optional(
            root / "paper_notes/high_fidelity_archive_regret_patch104_lcb_response_core_b36/high_fidelity_archive_regret.json"
        )
        or {}
    )
    patch104_descriptor_steering_b36 = (
        _read_optional(root / "paper_notes/patch104_lcb_response_descriptor_steering_b36/descriptor_steering_error_audit.json")
        or {}
    )
    patch104_decision = _read_optional(root / "paper_notes/patch104_lcb_response_b36/patch104_decision.json") or {}
    patch105_acquisition_surrogate_calibration_b36 = (
        _read_optional(
            root / "paper_notes/patch105_acquisition_surrogate_calibration_b36/acquisition_surrogate_calibration.json"
        )
        or {}
    )
    patch105_decision = (
        _read_optional(root / "paper_notes/patch105_acquisition_surrogate_calibration_b36/patch105_decision.json")
        or {}
    )
    patch106_reference_gap_b36 = _read_optional(root / "paper_notes/patch106_reference_gap_b36/patch42_summary.json") or {}
    patch106_high_fidelity_archive_regret_core_b36 = (
        _read_optional(
            root / "paper_notes/high_fidelity_archive_regret_patch106_reference_gap_core_b36/high_fidelity_archive_regret.json"
        )
        or {}
    )
    patch106_descriptor_steering_b36 = (
        _read_optional(root / "paper_notes/patch106_reference_gap_descriptor_steering_b36/descriptor_steering_error_audit.json")
        or {}
    )
    patch106_decision = _read_optional(root / "paper_notes/patch106_reference_gap_b36/patch106_decision.json") or {}
    patch107_reference_gap_quality_guard_b36 = (
        _read_optional(root / "paper_notes/patch107_reference_gap_quality_guard_b36/patch42_summary.json") or {}
    )
    patch107_high_fidelity_archive_regret_core_b36 = (
        _read_optional(
            root / "paper_notes/high_fidelity_archive_regret_patch107_reference_gap_quality_guard_core_b36/high_fidelity_archive_regret.json"
        )
        or {}
    )
    patch107_descriptor_steering_b36 = (
        _read_optional(
            root / "paper_notes/patch107_reference_gap_quality_guard_descriptor_steering_b36/descriptor_steering_error_audit.json"
        )
        or {}
    )
    patch107_decision = _read_optional(root / "paper_notes/patch107_reference_gap_quality_guard_b36/patch107_decision.json") or {}
    patch108_reference_pareto_b36 = _read_optional(root / "paper_notes/patch108_reference_pareto_b36/patch42_summary.json") or {}
    patch108_high_fidelity_archive_regret_core_b36 = (
        _read_optional(
            root / "paper_notes/high_fidelity_archive_regret_patch108_reference_pareto_core_b36/high_fidelity_archive_regret.json"
        )
        or {}
    )
    patch108_descriptor_steering_b36 = (
        _read_optional(root / "paper_notes/patch108_reference_pareto_descriptor_steering_b36/descriptor_steering_error_audit.json")
        or {}
    )
    patch108_reference_pareto_b72 = _read_optional(root / "paper_notes/patch108_reference_pareto_b72/patch42_summary.json") or {}
    patch108_high_fidelity_archive_regret_b72 = (
        _read_optional(
            root / "paper_notes/high_fidelity_archive_regret_patch108_reference_pareto_b72/high_fidelity_archive_regret.json"
        )
        or {}
    )
    patch108_descriptor_steering_b72 = (
        _read_optional(root / "paper_notes/patch108_reference_pareto_descriptor_steering_b72/descriptor_steering_error_audit.json")
        or {}
    )
    patch108_decision = _read_optional(root / "paper_notes/patch108_reference_pareto_b72/patch108_decision.json") or {}
    patch109_reference_response_fallback_b36 = (
        _read_optional(root / "paper_notes/patch109_reference_response_fallback_b36/patch42_summary.json") or {}
    )
    patch109_descriptor_steering_b36 = (
        _read_optional(
            root / "paper_notes/patch109_reference_response_fallback_descriptor_steering_b36/descriptor_steering_error_audit.json"
        )
        or {}
    )
    patch109_decision = _read_optional(root / "paper_notes/patch109_reference_response_fallback_b36/patch109_decision.json") or {}
    patch110_realized_reference_b36 = (
        _read_optional(root / "paper_notes/patch110_realized_reference_b36/patch42_summary.json") or {}
    )
    patch110_high_fidelity_archive_regret_core_b36 = (
        _read_optional(
            root / "paper_notes/high_fidelity_archive_regret_patch110_realized_reference_core_b36/high_fidelity_archive_regret.json"
        )
        or {}
    )
    patch110_descriptor_steering_b36 = (
        _read_optional(
            root / "paper_notes/patch110_realized_reference_descriptor_steering_b36/descriptor_steering_error_audit.json"
        )
        or {}
    )
    patch110_decision = _read_optional(root / "paper_notes/patch110_realized_reference_b36/patch110_decision.json") or {}
    patch120_active_pvoi_response_b36 = (
        _read_optional(root / "paper_notes/patch120_active_pvoi_response_b36/patch42_summary.json") or {}
    )
    patch120_high_fidelity_archive_regret_core_b36 = (
        _read_optional(
            root / "paper_notes/high_fidelity_archive_regret_patch120_active_pvoi_core_b36/high_fidelity_archive_regret.json"
        )
        or {}
    )
    patch120_descriptor_steering_b36 = (
        _read_optional(
            root / "paper_notes/patch120_active_pvoi_response_descriptor_steering_b36/descriptor_steering_error_audit.json"
        )
        or {}
    )
    patch120_decision = _read_optional(root / "paper_notes/patch120_active_pvoi_response_b36/patch120_decision.json") or {}
    patch121_active_pvoi_quality_guard_response_b36 = (
        _read_optional(root / "paper_notes/patch121_active_pvoi_quality_guard_response_b36/patch42_summary.json")
        or {}
    )
    patch121_high_fidelity_archive_regret_b36 = (
        _read_optional(
            root / "paper_notes/high_fidelity_archive_regret_patch121_active_pvoi_quality_guard_b36/high_fidelity_archive_regret.json"
        )
        or {}
    )
    patch121_descriptor_steering_b36 = (
        _read_optional(
            root / "paper_notes/patch121_active_pvoi_quality_guard_response_descriptor_steering_b36/descriptor_steering_error_audit.json"
        )
        or {}
    )
    patch121_decision = (
        _read_optional(root / "paper_notes/patch121_active_pvoi_quality_guard_response_b36/patch121_decision.json")
        or {}
    )
    patch122_posterior_gap_active_pvoi_response_b36 = (
        _read_optional(root / "paper_notes/patch122_posterior_gap_active_pvoi_response_b36/patch42_summary.json")
        or {}
    )
    patch122_high_fidelity_archive_regret_b36 = (
        _read_optional(
            root / "paper_notes/high_fidelity_archive_regret_patch122_posterior_gap_active_pvoi_b36/high_fidelity_archive_regret.json"
        )
        or {}
    )
    patch122_descriptor_steering_b36 = (
        _read_optional(
            root / "paper_notes/patch122_posterior_gap_active_pvoi_response_descriptor_steering_b36/descriptor_steering_error_audit.json"
        )
        or {}
    )
    patch122_decision = (
        _read_optional(root / "paper_notes/patch122_posterior_gap_active_pvoi_response_b36/patch122_decision.json")
        or {}
    )
    patch123_feasible_posterior_gap_response_b36 = (
        _read_optional(root / "paper_notes/patch123_feasible_posterior_gap_response_b36/patch42_summary.json")
        or {}
    )
    patch123_high_fidelity_archive_regret_b36 = (
        _read_optional(
            root / "paper_notes/high_fidelity_archive_regret_patch123_feasible_posterior_gap_b36/high_fidelity_archive_regret.json"
        )
        or {}
    )
    patch123_descriptor_steering_b36 = (
        _read_optional(
            root / "paper_notes/patch123_feasible_posterior_gap_response_descriptor_steering_b36/descriptor_steering_error_audit.json"
        )
        or {}
    )
    patch123_decision = (
        _read_optional(root / "paper_notes/patch123_feasible_posterior_gap_response_b36/patch123_decision.json")
        or {}
    )
    patch124_inverse_feasible_posterior_gap_response_b36 = (
        _read_optional(root / "paper_notes/patch124_inverse_feasible_posterior_gap_response_b36/patch42_summary.json")
        or {}
    )
    patch124_high_fidelity_archive_regret_b36 = (
        _read_optional(
            root / "paper_notes/high_fidelity_archive_regret_patch124_inverse_feasible_posterior_gap_b36/high_fidelity_archive_regret.json"
        )
        or {}
    )
    patch124_descriptor_steering_b36 = (
        _read_optional(
            root / "paper_notes/patch124_inverse_feasible_posterior_gap_response_descriptor_steering_b36/descriptor_steering_error_audit.json"
        )
        or {}
    )
    patch124_decision = (
        _read_optional(root / "paper_notes/patch124_inverse_feasible_posterior_gap_response_b36/patch124_decision.json")
        or {}
    )
    patch125_coverage_gated_inverse_pvoi_response_b36 = (
        _read_optional(root / "paper_notes/patch125_coverage_gated_inverse_pvoi_response_b36/patch42_summary.json")
        or {}
    )
    patch125_high_fidelity_archive_regret_b36 = (
        _read_optional(
            root / "paper_notes/high_fidelity_archive_regret_patch125_coverage_gated_inverse_pvoi_b36/high_fidelity_archive_regret.json"
        )
        or {}
    )
    patch125_descriptor_steering_b36 = (
        _read_optional(
            root / "paper_notes/patch125_coverage_gated_inverse_pvoi_response_descriptor_steering_b36/descriptor_steering_error_audit.json"
        )
        or {}
    )
    patch125_decision = (
        _read_optional(root / "paper_notes/patch125_coverage_gated_inverse_pvoi_response_b36/patch125_decision.json")
        or {}
    )
    patch126_quality_preserving_coverage_gated_inverse_pvoi_response_b36 = (
        _read_optional(
            root
            / "paper_notes/patch126_quality_preserving_coverage_gated_inverse_pvoi_response_b36/patch42_summary.json"
        )
        or {}
    )
    patch126_high_fidelity_archive_regret_b36 = (
        _read_optional(
            root
            / "paper_notes/high_fidelity_archive_regret_patch126_quality_preserving_coverage_gated_inverse_pvoi_b36_s7_s11_s19/high_fidelity_archive_regret.json"
        )
        or {}
    )
    patch126_descriptor_steering_b36 = (
        _read_optional(
            root
            / "paper_notes/patch126_quality_preserving_coverage_gated_inverse_pvoi_response_descriptor_steering_b36/descriptor_steering_error_audit.json"
        )
        or {}
    )
    patch126_decision = (
        _read_optional(
            root
            / "paper_notes/patch126_quality_preserving_coverage_gated_inverse_pvoi_response_b36/patch126_decision.json"
        )
        or {}
    )
    patch127_cell_pareto_nodegrade_response_b36 = (
        _read_optional(
            root / "paper_notes/patch127_cell_pareto_nodegrade_response_b36/patch42_summary.json"
        )
        or {}
    )
    patch127_high_fidelity_archive_regret_b36 = (
        _read_optional(
            root
            / "paper_notes/high_fidelity_archive_regret_patch127_cell_pareto_nodegrade_b36_s7_s11_s19/high_fidelity_archive_regret.json"
        )
        or {}
    )
    patch127_descriptor_steering_b36 = (
        _read_optional(
            root
            / "paper_notes/patch127_cell_pareto_nodegrade_response_descriptor_steering_b36/descriptor_steering_error_audit.json"
        )
        or {}
    )
    patch127_decision = (
        _read_optional(root / "paper_notes/patch127_cell_pareto_nodegrade_response_b36/patch127_decision.json")
        or {}
    )
    patch128_method_pivot_plan = (
        _read_optional(root / "paper_notes/patch128_learned_descriptor_pivot/patch128_2027_method_pivot_plan.json")
        or {}
    )
    patch128_learned_descriptor_dataset = (
        _read_optional(root / "paper_notes/patch128_learned_descriptor_pivot/dataset_summary.json")
        or {}
    )
    patch128_learned_descriptor_audit = (
        _read_optional(root / "paper_notes/patch128_learned_descriptor_pivot/learned_descriptor_audit.json")
        or {}
    )
    patch128_trajectory_contract_smoke_dataset = (
        _read_optional(root / "paper_notes/patch128_trajectory_contract_smoke_dataset/dataset_summary.json")
        or {}
    )
    patch129_trajectory_collect_b24_dataset = (
        _read_optional(root / "paper_notes/patch128_trajectory_collect_b24_s129_dataset/dataset_summary.json")
        or {}
    )
    patch129_trajectory_collect_b24_audit = (
        _read_optional(root / "paper_notes/patch128_trajectory_collect_b24_s129_audit/learned_descriptor_audit.json")
        or {}
    )
    patch129_learned_descriptor_encoder_smoke = (
        _read_optional(root / "paper_notes/patch129_learned_descriptor_encoder_smoke/learned_descriptor_encoder_smoke.json")
        or {}
    )
    patch130_three_upgrade_trend_decision = (
        _read_optional(root / "paper_notes/patch130_three_upgrade_trend_decision.json") or {}
    )
    patch130_trajectory_collect_b72_dataset = (
        _read_optional(root / "paper_notes/patch130_trajectory_collect_b72_s130_dataset/dataset_summary.json")
        or {}
    )
    patch130_trajectory_collect_b72_audit = (
        _read_optional(root / "paper_notes/patch130_trajectory_collect_b72_s130_audit/learned_descriptor_audit.json")
        or {}
    )
    patch130_learned_descriptor_encoder_b72 = (
        _read_optional(root / "paper_notes/patch130_learned_descriptor_encoder_b72_s130/learned_descriptor_encoder_smoke.json")
        or {}
    )
    patch131_landing_aware_descriptor = (
        _read_optional(root / "paper_notes/patch131_landing_aware_learned_descriptor/landing_aware_learned_descriptor.json")
        or {}
    )
    patch131_landing_aware_decision = (
        _read_optional(root / "paper_notes/patch131_landing_aware_learned_descriptor/patch131_decision.json")
        or {}
    )
    patch132_hierarchical_descriptor = (
        _read_optional(root / "paper_notes/patch132_hierarchical_learned_descriptor/hierarchical_learned_descriptor.json")
        or {}
    )
    patch132_hierarchical_decision = (
        _read_optional(root / "paper_notes/patch132_hierarchical_learned_descriptor/patch132_decision.json")
        or {}
    )
    patch133_runtime_communication_telemetry = (
        _read_optional(root / "paper_notes/patch133_runtime_communication_telemetry/runtime_communication_telemetry.json")
        or {}
    )
    patch133_runtime_communication_dataset = (
        _read_optional(root / "paper_notes/patch133_runtime_communication_telemetry_dataset/dataset_summary.json")
        or {}
    )
    patch134_telemetry_learned_descriptor = (
        _read_optional(root / "paper_notes/patch134_telemetry_learned_descriptor/telemetry_learned_descriptor.json")
        or {}
    )
    patch134_telemetry_dataset = (
        _read_optional(root / "paper_notes/patch134_telemetry_collect_b72_s134_dataset/dataset_summary.json")
        or {}
    )
    patch135_guarded_learned_descriptor_shadow = (
        _read_optional(
            root
            / "paper_notes/patch135_guarded_learned_descriptor_shadow_b36/patch135_guarded_learned_descriptor_shadow.json"
        )
        or {}
    )
    patch136_soft_archive_shadow = (
        _read_optional(
            root
            / "paper_notes/patch136_soft_archive_shadow_b36/patch136_soft_archive_shadow.json"
        )
        or {}
    )
    patch137_descriptor_prediction_repair_shadow = (
        _read_optional(
            root
            / "paper_notes/patch137_descriptor_prediction_repair_shadow_b36/"
            "patch137_descriptor_prediction_repair_shadow.json"
        )
        or {}
    )
    patch138_inverse_proposal_support_shadow = (
        _read_optional(
            root
            / "paper_notes/patch138_inverse_proposal_support_shadow_b36/"
            "patch138_inverse_proposal_support_shadow.json"
        )
        or {}
    )
    patch139_inverse_landing_official_b36 = (
        _read_optional(root / "paper_notes/patch139_inverse_landing_official_b36/patch42_summary.json")
        or {}
    )
    patch139_inverse_landing_vs_random_regret_b36 = (
        _read_optional(
            root
            / "paper_notes/high_fidelity_archive_regret_patch139_inverse_landing_vs_random_b36/"
            "high_fidelity_archive_regret.json"
        )
        or {}
    )
    patch139_inverse_landing_core_regret_b36 = (
        _read_optional(
            root
            / "paper_notes/high_fidelity_archive_regret_patch139_inverse_landing_core_b36/"
            "high_fidelity_archive_regret.json"
        )
        or {}
    )
    patch140_quality_split_official_b36 = (
        _read_optional(root / "paper_notes/patch140_quality_split_official_b36/patch42_summary.json")
        or {}
    )
    patch140_quality_split_vs_random_regret_b36 = (
        _read_optional(
            root
            / "paper_notes/high_fidelity_archive_regret_patch140_quality_split_vs_random_b36/"
            "high_fidelity_archive_regret.json"
        )
        or {}
    )
    patch140_quality_split_core_regret_b36 = (
        _read_optional(
            root
            / "paper_notes/high_fidelity_archive_regret_patch140_quality_split_core_b36/"
            "high_fidelity_archive_regret.json"
        )
        or {}
    )
    patch141_quality_veto_official_b36 = (
        _read_optional(root / "paper_notes/patch141_quality_veto_official_b36/patch42_summary.json")
        or {}
    )
    patch141_quality_veto_core_regret_b36 = (
        _read_optional(
            root
            / "paper_notes/high_fidelity_archive_regret_patch141_quality_veto_core_b36/"
            "high_fidelity_archive_regret.json"
        )
        or {}
    )
    patch142_elite_replay_official_b36 = (
        _read_optional(root / "paper_notes/patch142_elite_replay_official_b36/patch42_summary.json")
        or {}
    )
    patch142_elite_replay_core_regret_b36 = (
        _read_optional(
            root
            / "paper_notes/high_fidelity_archive_regret_patch142_elite_replay_core_b36/"
            "high_fidelity_archive_regret.json"
        )
        or {}
    )
    patch143_isaaclab_aerial_scene_assets = (
        _read_optional(
            root
            / "paper_notes/patch143_isaaclab_aerial_scene_search/"
            "patch143_isaaclab_aerial_scene_asset_audit.json"
        )
        or {}
    )
    patch80_high_fidelity_archive_regret = (
        _read_optional(root / "paper_notes/high_fidelity_archive_regret_patch80_pvoi_gated_b36/high_fidelity_archive_regret.json") or {}
    )
    patch176_mixed_inverse_10seed_validation = (
        _read_optional(root / "paper_notes/patch176_b120_10seed_mixed_inverse_validation/summary.json") or {}
    )
    patch176_mixed_inverse_statistics = (
        _read_optional(root / "paper_notes/patch176_b120_10seed_statistics/patch176_b120_10seed_statistics.json") or {}
    )
    patch182_b200_statistics = (
        _read_optional(root / "paper_notes/patch182_b200_statistics/patch182_b200_statistics.json") or {}
    )
    patch183_budget_scaling_trend = (
        _read_optional(
            root
            / "paper_notes/patch183_budget_scaling_trend/"
            "patch183_budget_scaling_trend.json"
        )
        or {}
    )
    patch177_diffusion_inverse_gate = (
        _read_optional(root / "paper_notes/patch177_diffusion_inverse_gate/patch177_diffusion_inverse_gate_summary.json") or {}
    )
    patch178_cf2x_variant_validation = (
        _read_optional(root / "paper_notes/patch178_cf2x_variant_validation/patch178_cf2x_variant_validation_summary.json")
        or {}
    )
    patch179_urban_indoor_rulelocal_b36 = (
        _read_optional(root / "paper_notes/patch179_urban_indoor_rulelocal_b36/patch179_urban_indoor_rulelocal_b36_summary.json")
        or {}
    )
    patch179_coarse_discretization_gate = (
        _read_optional(
            root
            / "paper_notes/patch179_coarse_discretization_gate/"
            "patch179_coarse_discretization_gate_summary.json"
        )
        or {}
    )
    patch180_urban_rule_frontier_gate = (
        _read_optional(root / "paper_notes/patch180_urban_rule_frontier_gate/patch180_urban_rule_frontier_gate_summary.json")
        or {}
    )
    patch181_cf2x_elite_rotor_replay = (
        _read_optional(
            root
            / "paper_notes/patch181_cf2x_elite_rotor_replay_t50/"
            "patch181_cf2x_elite_rotor_replay_summary.json"
        )
        or {}
    )
    patch184_patch182_cf2x_elite_rotor_replay = (
        _read_optional(
            root
            / "paper_notes/patch184_patch182_cf2x_elite_rotor_replay/"
            "patch181_cf2x_elite_rotor_replay_summary.json"
        )
        or {}
    )
    patch185_patch182_cf2x_elite_rotor_replay_top4 = (
        _read_optional(
            root
            / "paper_notes/patch185_patch182_cf2x_elite_rotor_replay_top4/"
            "patch181_cf2x_elite_rotor_replay_summary.json"
        )
        or {}
    )
    patch182_b200_scaling_statistics = (
        _read_optional(
            root
            / "paper_notes/patch182_b200_scaling_statistics/"
            "patch182_b200_scaling_statistics.json"
        )
        or {}
    )
    inner_rl = []
    for path in _latest_many(root, "results/inner_rl/*/training_result.json"):
        payload = read_json(path)
        payload["run_name"] = path.parent.name
        inner_rl.append(payload)
    outer_runs = []
    for path in _latest_many(root, "results/*/summary_compact.json"):
        summary = _summary_from_run(path.parent)
        if summary:
            outer_runs.append(summary)
    isaacsim_scenes = [_read_optional(path) for path in _latest_many(root, "results/isaacsim_scene_smoke/*_isaacsim_scene_report.json")]
    isaacsim_policy_replays = [
        _read_optional(path)
        for path in _latest_many(root, "results/isaacsim_policy_replay/*/*_policy_replay_report.json")
    ]
    isaacsim_dynamic_replays = [
        _read_optional(path)
        for path in _latest_many(root, "results/isaacsim_dynamic_replay/*/*_dynamic_replay_report.json")
    ]
    dynamic_checkpoint_selections = [
        _read_optional(path)
        for path in _latest_many(root, "results/dynamic_checkpoint_selection/*/dynamic_checkpoint_selection.json")
    ]
    cf2x_video_summaries = [_read_optional(path) for path in _latest_many(root, "results/videos/*render_summary.json")]
    cf2x_multirotor_smokes = []
    cf2x_tracker_telemetry = []
    for path in _latest_many(root, "results/isaaclab_multirotor_cf2x*/cf2x_multirotor_smoke_report.json"):
        payload = _read_optional(path)
        if payload:
            payload["report_path"] = str(path)
            cf2x_multirotor_smokes.append(payload)
            tracker = payload.get("tracker_telemetry") or {}
            if tracker:
                telemetry_path = Path(str(tracker.get("path", path.parent / "cf2x_tracking_telemetry.json")))
                action_label_summary = _tracker_action_label_summary(telemetry_path)
                payload["tracker_action_labels"] = action_label_summary
                cf2x_tracker_telemetry.append(
                    {
                        "run_name": path.parent.name,
                        "report_path": str(path),
                        **tracker,
                        "tracker_action_labels": action_label_summary,
                    }
                )
    cf2x_timing_sweep = _read_optional(root / "paper_notes/cf2x_timing_sweep_patch66/cf2x_timing_sweep_summary.json") or {}
    cf2x_tracker_telemetry_summary = (
        _read_optional(root / "paper_notes/cf2x_tracker_telemetry_patch68/cf2x_tracker_telemetry_summary.json") or {}
    )
    cf2x_tracker_dataset = _read_optional(
        root / "paper_notes/cf2x_tracker_dataset_patch70/cf2x_tracker_dataset_summary.json"
    ) or {}
    cf2x_tracker_imitation = _read_optional(
        root / "results/cf2x_tracker_imitation_patch71/cf2x_tracker_imitation_summary.json"
    ) or {}
    cf2x_tracker_imitation_error_audit = _read_optional(
        root / "results/cf2x_tracker_imitation_patch72_error_audit/cf2x_tracker_imitation_summary.json"
    ) or {}
    cf2x_tracker_dataset_patch73 = _read_optional(
        root / "paper_notes/cf2x_tracker_dataset_patch73_early_dense/cf2x_tracker_dataset_summary.json"
    ) or {}
    cf2x_tracker_imitation_patch73 = _read_optional(
        root / "results/cf2x_tracker_imitation_patch73_early_dense/cf2x_tracker_imitation_summary.json"
    ) or {}
    cf2x_tracker_imitation_patch74 = _read_optional(
        root / "results/cf2x_tracker_imitation_patch74_early_dense_balanced_split/cf2x_tracker_imitation_summary.json"
    ) or {}
    cf2x_tracker_imitation_progress = _read_optional(
        root / "paper_notes/cf2x_tracker_imitation_patch74_progress/cf2x_tracker_imitation_progress_summary.json"
    ) or {}
    cf2x_tracker_shadow_patch75 = _read_optional(
        root / "paper_notes/cf2x_tracker_shadow_patch75/cf2x_tracker_shadow_patch75_summary.json"
    ) or {}
    cf2x_guarded_tracker_patch76 = _read_optional(
        root / "paper_notes/cf2x_guarded_tracker_patch76/cf2x_guarded_tracker_patch76_summary.json"
    ) or {}
    cf2x_guarded_tracker_patch77_robustness = _read_optional(
        root
        / "paper_notes/cf2x_guarded_tracker_patch77_robustness/cf2x_guarded_tracker_patch77_robustness.json"
    ) or {}
    cf2x_guarded_tracker_patch78_collective = _read_optional(
        root / "paper_notes/cf2x_guarded_tracker_patch78_collective/cf2x_guarded_tracker_patch78_collective.json"
    ) or {}
    cf2x_guarded_tracker_patch116_robustness = _read_optional(
        root
        / "paper_notes/cf2x_guarded_tracker_patch116_robustness/cf2x_guarded_tracker_patch116_robustness.json"
    ) or {}
    cf2x_guarded_tracker_patch116_decision = _read_optional(
        root / "paper_notes/cf2x_guarded_tracker_patch116_robustness/patch116_decision.json"
    ) or {}
    patch79_theory_hardening = _read_optional(
        root / "paper_notes/patch79_descriptor_conditioned_theory/patch79_theory_hardening_summary.json"
    ) or {}
    patch117_theory_closure = _read_optional(
        root / "paper_notes/patch117_theory_closure/patch117_theory_closure_audit.json"
    ) or {}
    patch117_theory_closure_decision = _read_optional(
        root / "paper_notes/patch117_theory_closure/patch117_decision.json"
    ) or {}
    patch118_descriptor_validity = _read_optional(
        root / "paper_notes/patch118_descriptor_validity/descriptor_validity_patch118.json"
    ) or {}
    patch118_descriptor_validity_decision = _read_optional(
        root / "paper_notes/patch118_descriptor_validity/patch118_decision.json"
    ) or {}
    patch119_pvoi_term_ablation = _read_optional(
        root / "paper_notes/patch119_pvoi_term_ablation/pvoi_term_ablation_patch119.json"
    ) or {}
    patch119_pvoi_term_ablation_decision = _read_optional(
        root / "paper_notes/patch119_pvoi_term_ablation/patch119_decision.json"
    ) or {}
    isaaclab_evals = [_read_optional(path) for path in _latest_many(root, "results/isaaclab_eval/*/isaaclab_eval_summary.json")]
    gpu_monitor = [_read_optional(path) for path in _latest_many(root, "results/gpu_monitor/*/parallel_gpu_train_summary.json")]
    gpu_training_summaries = [
        _read_optional(path)
        for path in _latest_many(root, "paper_notes/patch*_*/gpu_training_summary.json")
    ]
    checkpoint_eval_summaries = [
        _read_optional(path)
        for path in _latest_many(root, "paper_notes/patch*_*/checkpoint_eval_summary.json")
    ]
    report = {
        "schema": "md_qd_swarm_paper_experiment_report_v73",
        "suite_name": args.suite_name,
        "environment": environment,
        "public_benchmarks": public_benchmarks,
        "patch79_theory_hardening": patch79_theory_hardening,
        "patch117_theory_closure": patch117_theory_closure,
        "patch117_theory_closure_decision": patch117_theory_closure_decision,
        "patch118_descriptor_validity": patch118_descriptor_validity,
        "patch118_descriptor_validity_decision": patch118_descriptor_validity_decision,
        "marvel_official_smokes": marvel_official_smokes,
        "marvel_official_candidate_bridges": marvel_official_candidate_bridges,
        "marvel_official_candidate_bridge_comparison": marvel_official_candidate_bridge_comparison,
        "marvel_official_multiseed_summary": marvel_official_multiseed_summary,
        "patch113_marvel_policy_injection": patch113_marvel_policy_injection,
        "patch114_marvel_policy_distillation": patch114_marvel_policy_distillation,
        "patch114_marvel_policy_distillation_decision": patch114_marvel_policy_distillation_decision,
        "patch115_marvel_guarded_distillation": patch115_marvel_guarded_distillation,
        "patch115_marvel_guarded_distillation_decision": patch115_marvel_guarded_distillation_decision,
        "sarenv_official_smokes": sarenv_official_smokes,
        "sarenv_official_candidate_bridges": sarenv_official_candidate_bridges,
        "sarenv_official_candidate_bridge_comparison": sarenv_official_candidate_bridge_comparison,
        "fidelity_gap_analysis": fidelity_gap_analysis,
        "sarenv_official_bridge_multiseed_summaries": sarenv_official_bridge_multiseed_summaries,
        "sarenv_active_promotion_summaries": sarenv_active_promotion_summaries,
        "patch20_feedback_generation": patch20_feedback_generation,
        "patch25_formalheavy_active_promotion": patch25_formalheavy_active_promotion,
        "patch25_formalheavy_active_promotion_deltas": patch25_formalheavy_active_promotion_deltas,
        "patch26_sarenv_official_outer_loop": patch26_sarenv_official_outer_loop,
        "patch42_sarenv_official_outer_loop": patch42_sarenv_official_outer_loop,
        "patch45_scout_refine_pop16": patch45_scout_refine_pop16,
        "patch46_balanced_scout_refine_pop16": patch46_balanced_scout_refine_pop16,
        "patch47_scout_refine_pop16_b72": patch47_scout_refine_pop16_b72,
        "patch48_vetted_official_baselines_b72": patch48_vetted_official_baselines_b72,
        "patch50_mdqd_age2_portfolio_b72": patch50_mdqd_age2_portfolio_b72,
        "patch81_coverage_portfolio_b72": patch81_coverage_portfolio_b72,
        "patch81_high_fidelity_archive_regret": patch81_high_fidelity_archive_regret,
        "patch81_decision": patch81_decision,
        "patch82_portfolio_component_attribution": patch82_portfolio_component_attribution,
        "patch83_adaptive_portfolio_b72": patch83_adaptive_portfolio_b72,
        "patch83_high_fidelity_archive_regret": patch83_high_fidelity_archive_regret,
        "patch83_decision": patch83_decision,
        "patch84_strict_adaptive_portfolio_b72": patch84_strict_adaptive_portfolio_b72,
        "patch84_high_fidelity_archive_regret": patch84_high_fidelity_archive_regret,
        "patch84_decision": patch84_decision,
        "patch85_soft_split_adaptive_portfolio_b72": patch85_soft_split_adaptive_portfolio_b72,
        "patch85_high_fidelity_archive_regret": patch85_high_fidelity_archive_regret,
        "patch85_decision": patch85_decision,
        "patch86_region_gain_adaptive_portfolio_b72": patch86_region_gain_adaptive_portfolio_b72,
        "patch86_high_fidelity_archive_regret": patch86_high_fidelity_archive_regret,
        "patch86_decision": patch86_decision,
        "patch87_region_frontier_adaptive_portfolio_b72": patch87_region_frontier_adaptive_portfolio_b72,
        "patch87_high_fidelity_archive_regret": patch87_high_fidelity_archive_regret,
        "patch87_decision": patch87_decision,
        "patch88_descriptor_steering_error": patch88_descriptor_steering_error,
        "patch89_region_gain_prescreen_b72": patch89_region_gain_prescreen_b72,
        "patch89_region_frontier_prescreen_b72": patch89_region_frontier_prescreen_b72,
        "patch89_high_fidelity_archive_regret": patch89_high_fidelity_archive_regret,
        "patch89_prescreen_descriptor_steering": patch89_prescreen_descriptor_steering,
        "patch89_decision": patch89_decision,
        "patch90_target_acquisition_prescreen_b36": patch90_target_acquisition_prescreen_b36,
        "patch90_high_fidelity_archive_regret": patch90_high_fidelity_archive_regret,
        "patch90_target_acquisition_descriptor_steering": patch90_target_acquisition_descriptor_steering,
        "patch90_decision": patch90_decision,
        "patch91_inverse_target_acquisition_b36": patch91_inverse_target_acquisition_b36,
        "patch91_high_fidelity_archive_regret": patch91_high_fidelity_archive_regret,
        "patch91_inverse_target_acquisition_descriptor_steering": patch91_inverse_target_acquisition_descriptor_steering,
        "patch91_decision": patch91_decision,
        "patch92_descriptor_landing_learnability": patch92_descriptor_landing_learnability,
        "patch92_decision": patch92_decision,
        "patch93_learned_target_acquisition_b36": patch93_learned_target_acquisition_b36,
        "patch93_high_fidelity_archive_regret": patch93_high_fidelity_archive_regret,
        "patch93_learned_target_acquisition_descriptor_steering": patch93_learned_target_acquisition_descriptor_steering,
        "patch93_decision": patch93_decision,
        "patch94_learned_archive_gain_b36": patch94_learned_archive_gain_b36,
        "patch94_high_fidelity_archive_regret": patch94_high_fidelity_archive_regret,
        "patch94_learned_archive_gain_descriptor_steering": patch94_learned_archive_gain_descriptor_steering,
        "patch94_decision": patch94_decision,
        "patch94_learned_archive_gain_b72": patch94_learned_archive_gain_b72,
        "patch94_b72_high_fidelity_archive_regret": patch94_b72_high_fidelity_archive_regret,
        "patch94_learned_archive_gain_descriptor_steering_b72": patch94_learned_archive_gain_descriptor_steering_b72,
        "patch94_b72_decision": patch94_b72_decision,
        "patch99_official_response_learnability": patch99_official_response_learnability,
        "patch100_official_response_b36": patch100_official_response_b36,
        "patch100_high_fidelity_archive_regret_b36": patch100_high_fidelity_archive_regret_b36,
        "patch100_descriptor_steering_b36": patch100_descriptor_steering_b36,
        "patch100_official_response_b72": patch100_official_response_b72,
        "patch100_high_fidelity_archive_regret_b72": patch100_high_fidelity_archive_regret_b72,
        "patch100_descriptor_steering_b72": patch100_descriptor_steering_b72,
        "patch100_decision": patch100_decision,
        "patch101_expanded_official_response_b24": patch101_expanded_official_response_b24,
        "patch101_expanded_archive_gain_b24": patch101_expanded_archive_gain_b24,
        "patch101_expanded_adaptive_portfolio_b24": patch101_expanded_adaptive_portfolio_b24,
        "patch101_expanded_core_baselines_b24": patch101_expanded_core_baselines_b24,
        "patch101_expanded_high_fidelity_archive_regret_b24": patch101_expanded_high_fidelity_archive_regret_b24,
        "patch101_expanded_descriptor_steering_b24": patch101_expanded_descriptor_steering_b24,
        "patch101_decision": patch101_decision,
        "patch103_pvoi_response_b36": patch103_pvoi_response_b36,
        "patch103_high_fidelity_archive_regret_core_b36": patch103_high_fidelity_archive_regret_core_b36,
        "patch103_descriptor_steering_b36": patch103_descriptor_steering_b36,
        "patch103_decision": patch103_decision,
        "patch104_lcb_response_b36": patch104_lcb_response_b36,
        "patch104_high_fidelity_archive_regret_core_b36": patch104_high_fidelity_archive_regret_core_b36,
        "patch104_descriptor_steering_b36": patch104_descriptor_steering_b36,
        "patch104_decision": patch104_decision,
        "patch105_acquisition_surrogate_calibration_b36": patch105_acquisition_surrogate_calibration_b36,
        "patch105_decision": patch105_decision,
        "patch119_pvoi_term_ablation": patch119_pvoi_term_ablation,
        "patch119_pvoi_term_ablation_decision": patch119_pvoi_term_ablation_decision,
        "patch120_active_pvoi_response_b36": patch120_active_pvoi_response_b36,
        "patch120_high_fidelity_archive_regret_core_b36": patch120_high_fidelity_archive_regret_core_b36,
        "patch120_descriptor_steering_b36": patch120_descriptor_steering_b36,
        "patch120_decision": patch120_decision,
        "patch121_active_pvoi_quality_guard_response_b36": patch121_active_pvoi_quality_guard_response_b36,
        "patch121_high_fidelity_archive_regret_b36": patch121_high_fidelity_archive_regret_b36,
        "patch121_descriptor_steering_b36": patch121_descriptor_steering_b36,
        "patch121_decision": patch121_decision,
        "patch122_posterior_gap_active_pvoi_response_b36": patch122_posterior_gap_active_pvoi_response_b36,
        "patch122_high_fidelity_archive_regret_b36": patch122_high_fidelity_archive_regret_b36,
        "patch122_descriptor_steering_b36": patch122_descriptor_steering_b36,
        "patch122_decision": patch122_decision,
        "patch123_feasible_posterior_gap_response_b36": patch123_feasible_posterior_gap_response_b36,
        "patch123_high_fidelity_archive_regret_b36": patch123_high_fidelity_archive_regret_b36,
        "patch123_descriptor_steering_b36": patch123_descriptor_steering_b36,
        "patch123_decision": patch123_decision,
        "patch124_inverse_feasible_posterior_gap_response_b36": patch124_inverse_feasible_posterior_gap_response_b36,
        "patch124_high_fidelity_archive_regret_b36": patch124_high_fidelity_archive_regret_b36,
        "patch124_descriptor_steering_b36": patch124_descriptor_steering_b36,
        "patch124_decision": patch124_decision,
        "patch125_coverage_gated_inverse_pvoi_response_b36": patch125_coverage_gated_inverse_pvoi_response_b36,
        "patch125_high_fidelity_archive_regret_b36": patch125_high_fidelity_archive_regret_b36,
        "patch125_descriptor_steering_b36": patch125_descriptor_steering_b36,
        "patch125_decision": patch125_decision,
        "patch126_quality_preserving_coverage_gated_inverse_pvoi_response_b36": patch126_quality_preserving_coverage_gated_inverse_pvoi_response_b36,
        "patch126_high_fidelity_archive_regret_b36": patch126_high_fidelity_archive_regret_b36,
        "patch126_descriptor_steering_b36": patch126_descriptor_steering_b36,
        "patch126_decision": patch126_decision,
        "patch127_cell_pareto_nodegrade_response_b36": patch127_cell_pareto_nodegrade_response_b36,
        "patch127_high_fidelity_archive_regret_b36": patch127_high_fidelity_archive_regret_b36,
        "patch127_descriptor_steering_b36": patch127_descriptor_steering_b36,
        "patch127_decision": patch127_decision,
        "patch128_method_pivot_plan": patch128_method_pivot_plan,
        "patch128_learned_descriptor_dataset": patch128_learned_descriptor_dataset,
        "patch128_learned_descriptor_audit": patch128_learned_descriptor_audit,
        "patch128_trajectory_contract_smoke_dataset": patch128_trajectory_contract_smoke_dataset,
        "patch129_trajectory_collect_b24_dataset": patch129_trajectory_collect_b24_dataset,
        "patch129_trajectory_collect_b24_audit": patch129_trajectory_collect_b24_audit,
        "patch129_learned_descriptor_encoder_smoke": patch129_learned_descriptor_encoder_smoke,
        "patch130_three_upgrade_trend_decision": patch130_three_upgrade_trend_decision,
        "patch130_trajectory_collect_b72_dataset": patch130_trajectory_collect_b72_dataset,
        "patch130_trajectory_collect_b72_audit": patch130_trajectory_collect_b72_audit,
        "patch130_learned_descriptor_encoder_b72": patch130_learned_descriptor_encoder_b72,
        "patch131_landing_aware_descriptor": patch131_landing_aware_descriptor,
        "patch131_landing_aware_decision": patch131_landing_aware_decision,
        "patch132_hierarchical_descriptor": patch132_hierarchical_descriptor,
        "patch132_hierarchical_decision": patch132_hierarchical_decision,
        "patch133_runtime_communication_telemetry": patch133_runtime_communication_telemetry,
        "patch133_runtime_communication_dataset": patch133_runtime_communication_dataset,
        "patch134_telemetry_learned_descriptor": patch134_telemetry_learned_descriptor,
        "patch134_telemetry_dataset": patch134_telemetry_dataset,
        "patch135_guarded_learned_descriptor_shadow": patch135_guarded_learned_descriptor_shadow,
        "patch136_soft_archive_shadow": patch136_soft_archive_shadow,
        "patch137_descriptor_prediction_repair_shadow": patch137_descriptor_prediction_repair_shadow,
        "patch138_inverse_proposal_support_shadow": patch138_inverse_proposal_support_shadow,
        "patch139_inverse_landing_official_b36": patch139_inverse_landing_official_b36,
        "patch139_inverse_landing_vs_random_regret_b36": patch139_inverse_landing_vs_random_regret_b36,
        "patch139_inverse_landing_core_regret_b36": patch139_inverse_landing_core_regret_b36,
        "patch140_quality_split_official_b36": patch140_quality_split_official_b36,
        "patch140_quality_split_vs_random_regret_b36": patch140_quality_split_vs_random_regret_b36,
        "patch140_quality_split_core_regret_b36": patch140_quality_split_core_regret_b36,
        "patch141_quality_veto_official_b36": patch141_quality_veto_official_b36,
        "patch141_quality_veto_core_regret_b36": patch141_quality_veto_core_regret_b36,
        "patch142_elite_replay_official_b36": patch142_elite_replay_official_b36,
        "patch142_elite_replay_core_regret_b36": patch142_elite_replay_core_regret_b36,
        "patch143_isaaclab_aerial_scene_assets": patch143_isaaclab_aerial_scene_assets,
        "patch106_reference_gap_b36": patch106_reference_gap_b36,
        "patch106_high_fidelity_archive_regret_core_b36": patch106_high_fidelity_archive_regret_core_b36,
        "patch106_descriptor_steering_b36": patch106_descriptor_steering_b36,
        "patch106_decision": patch106_decision,
        "patch107_reference_gap_quality_guard_b36": patch107_reference_gap_quality_guard_b36,
        "patch107_high_fidelity_archive_regret_core_b36": patch107_high_fidelity_archive_regret_core_b36,
        "patch107_descriptor_steering_b36": patch107_descriptor_steering_b36,
        "patch107_decision": patch107_decision,
        "patch108_reference_pareto_b36": patch108_reference_pareto_b36,
        "patch108_high_fidelity_archive_regret_core_b36": patch108_high_fidelity_archive_regret_core_b36,
        "patch108_descriptor_steering_b36": patch108_descriptor_steering_b36,
        "patch108_reference_pareto_b72": patch108_reference_pareto_b72,
        "patch108_high_fidelity_archive_regret_b72": patch108_high_fidelity_archive_regret_b72,
        "patch108_descriptor_steering_b72": patch108_descriptor_steering_b72,
        "patch108_decision": patch108_decision,
        "patch109_reference_response_fallback_b36": patch109_reference_response_fallback_b36,
        "patch109_descriptor_steering_b36": patch109_descriptor_steering_b36,
        "patch109_decision": patch109_decision,
        "patch110_realized_reference_b36": patch110_realized_reference_b36,
        "patch110_high_fidelity_archive_regret_core_b36": patch110_high_fidelity_archive_regret_core_b36,
        "patch110_descriptor_steering_b36": patch110_descriptor_steering_b36,
        "patch110_decision": patch110_decision,
        "patch80_pvoi_gated_b36": patch80_pvoi_gated_b36,
        "patch80_high_fidelity_archive_regret": patch80_high_fidelity_archive_regret,
        "patch80_decision": patch80_decision,
        "patch176_mixed_inverse_10seed_validation": patch176_mixed_inverse_10seed_validation,
        "patch176_mixed_inverse_statistics": patch176_mixed_inverse_statistics,
        "patch182_b200_statistics": patch182_b200_statistics,
        "patch183_budget_scaling_trend": patch183_budget_scaling_trend,
        "patch177_diffusion_inverse_gate": patch177_diffusion_inverse_gate,
        "patch178_cf2x_variant_validation": patch178_cf2x_variant_validation,
        "patch179_urban_indoor_rulelocal_b36": patch179_urban_indoor_rulelocal_b36,
        "patch179_coarse_discretization_gate": patch179_coarse_discretization_gate,
        "patch180_urban_rule_frontier_gate": patch180_urban_rule_frontier_gate,
        "patch181_cf2x_elite_rotor_replay": patch181_cf2x_elite_rotor_replay,
        "patch184_patch182_cf2x_elite_rotor_replay": patch184_patch182_cf2x_elite_rotor_replay,
        "patch185_patch182_cf2x_elite_rotor_replay_top4": patch185_patch182_cf2x_elite_rotor_replay_top4,
        "patch182_b200_scaling_statistics": patch182_b200_scaling_statistics,
        "high_fidelity_archive_regret": high_fidelity_archive_regret,
        "patch42_high_fidelity_archive_regret": patch42_high_fidelity_archive_regret,
        "patch45_high_fidelity_archive_regret": patch45_high_fidelity_archive_regret,
        "patch46_high_fidelity_archive_regret": patch46_high_fidelity_archive_regret,
        "patch47_high_fidelity_archive_regret": patch47_high_fidelity_archive_regret,
        "patch48_high_fidelity_archive_regret": patch48_high_fidelity_archive_regret,
        "patch50_high_fidelity_archive_regret": patch50_high_fidelity_archive_regret,
        "inner_rl": [item for item in inner_rl if item],
        "gpu_training_summaries": [item for item in gpu_training_summaries if item],
        "checkpoint_eval_summaries": [item for item in checkpoint_eval_summaries if item],
        "outer_runs": outer_runs,
        "isaacsim_scenes": [item for item in isaacsim_scenes if item],
        "isaacsim_policy_replays": [item for item in isaacsim_policy_replays if item],
        "isaacsim_dynamic_replays": [item for item in isaacsim_dynamic_replays if item],
        "dynamic_checkpoint_selections": [item for item in dynamic_checkpoint_selections if item],
        "cf2x_video_summaries": [item for item in cf2x_video_summaries if item],
        "cf2x_multirotor_smokes": [item for item in cf2x_multirotor_smokes if item],
        "cf2x_timing_sweep": cf2x_timing_sweep,
        "cf2x_tracker_telemetry": cf2x_tracker_telemetry,
        "cf2x_tracker_telemetry_summary": cf2x_tracker_telemetry_summary,
        "cf2x_tracker_dataset": cf2x_tracker_dataset,
        "cf2x_tracker_imitation": cf2x_tracker_imitation,
        "cf2x_tracker_imitation_error_audit": cf2x_tracker_imitation_error_audit,
        "cf2x_tracker_dataset_patch73": cf2x_tracker_dataset_patch73,
        "cf2x_tracker_imitation_patch73": cf2x_tracker_imitation_patch73,
        "cf2x_tracker_imitation_patch74": cf2x_tracker_imitation_patch74,
        "cf2x_tracker_imitation_progress": cf2x_tracker_imitation_progress,
        "cf2x_tracker_shadow_patch75": cf2x_tracker_shadow_patch75,
        "cf2x_guarded_tracker_patch76": cf2x_guarded_tracker_patch76,
        "cf2x_guarded_tracker_patch77_robustness": cf2x_guarded_tracker_patch77_robustness,
        "cf2x_guarded_tracker_patch78_collective": cf2x_guarded_tracker_patch78_collective,
        "cf2x_guarded_tracker_patch116_robustness": cf2x_guarded_tracker_patch116_robustness,
        "cf2x_guarded_tracker_patch116_decision": cf2x_guarded_tracker_patch116_decision,
        "isaaclab_evals": [item for item in isaaclab_evals if item],
        "parallel_gpu_training": [item for item in gpu_monitor if item],
        "figures": [str(path) for path in _latest_many(root, "figures/*/*.svg")],
        "limits": [
            "Formal executable evidence is present, but final claims depend on faithful external baselines and benchmark adapters.",
            "MARVEL official TestWorker smoke, MARVEL selected-candidate official parameter bridge, Patch113 candidate-specific MARVEL policy-object injection smoke, Patch114 MARVEL-compatible PolicyNet distillation smoke, SAREnv official DatasetLoader/PathEvaluator smoke, SAREnv selected-candidate official bridge, and a small per-candidate official SAREnv outer-loop probe are verified.",
            "Most full-scale outer-loop matrices still use local adapters; the SAREnv official-driver outer loop is now staged at budget 72 with MD-QD scout-refine pop16, random, vetted pymoo rows, and a pyribs CMA-ME row.",
            "Baseline implementations under baselines/ are scaffold-grade unless replaced with vetted libraries; use pymoo and pyribs rows for reviewer-facing claims.",
            "Patch27 verifies a centralized-critic local MAPPO bridge and learner-gene wiring; Patch28 stabilizes local selected checkpoints; Patch29 verifies high-level replay while exposing dynamic proxy failures; Patch30 rejects blunt dynamics penalties; Patch31 adds auditable dynamic checkpoint selection; Patch39 makes the current rigid-body formation replay collision-free on tested seeds after initial-spacing repair but leaves progress low. This is still not a final rotor-level MAPPO/FPO/ReinFlow stack.",
            "Descriptor-conditioned multi-fidelity QD is the current theory frame: high-fidelity feedback is used to estimate descriptor-cell gaps and reduce archive regret, while Patch20/CROC diagnostics warn against unconstrained generation feedback.",
            "Patch79 hardens the theory into explicit assumptions, a guiding promotion-regret bound, descriptor-conditioned estimator error, archive-aware acquisition, and coverage-gated feedback. It remains a design proposition and audit contract, not a finite-sample global optimality proof.",
            "Patch117 turns the theory critique into a reviewer-facing closure: novelty boundaries versus QED/SAIL/BOP-Elites/PGA-MAP-Elites, sparse descriptor-cell fidelity-gap estimation, regret-derived PVOI, weakened SAR detection assumptions, descriptor-validity tests, operator-credit closure, and a minimum experiment matrix. It is still a theory/audit contract until the ablations are run.",
            "Patch128 adopts learned descriptors as the next structural pivot, but only behind gates: the offline latent proxy improves official-score calibration yet worsens ranking reversal and old records lack persisted trajectories, so online archive replacement is explicitly blocked until trajectory-backed encoders pass calibration, landing, entropy, and high-fidelity Regret_QD tests.",
            "Patch129 validates the first CUDA trajectory-backed learned-descriptor encoder smoke over a small SAREnv+MARVEL b24 collection. It is a data/training-path milestone only; small-N validation and nonzero latent ranking reversal block online archive replacement.",
            "Patch130 scales learned-descriptor evidence to a SAREnv+MARVEL b72 trajectory-backed collection. It strengthens official-score calibration and non-collapsed latent coverage, but learned-cell landing remains weaker than the old 4D descriptor cells, so archive replacement is still blocked pending landing/control-aware representation or inverse proposal support.",
            "Patch131 adds landing-aware learned-descriptor shadow audits. Four CUDA two-view variants expose a structural trade-off: fine cells improve official calibration/ranking, coarse cells improve gene controllability, and none passes all gates. The next credible method is hierarchical learned descriptors, not scalar weight tuning.",
            "Patch133 instruments runtime communication telemetry in the local SAREnv/MARVEL rollout fallbacks and separates measured communication_load from the old communication_gene_profile_load. This repairs the local descriptor-measurement gap, but official SAREnv/MARVEL packet-level instrumentation remains future work.",
            "Patch136 shows that soft learned archives are promising only as realized-behavior upper-bound diagnostics. The deployable predicted-soft selector worsens observable archive regret and entropy versus random/Patch135, so descriptor landing prediction or inverse proposal repair must come before any soft-archive adoption claim.",
            "Patch137 repairs seed-held-out gene-to-realized descriptor prediction and improves over shadow random, Patch135, and Patch136 predicted-soft selection, but it still loses to actual random and reduces archive entropy. Treat it as evidence for inverse proposal generation or larger landing-data collection, not as online soft-archive adoption.",
            "Patch138 shows that descriptor-local inverse prototype support exists in the held-out official-driver pools and that the realized-support oracle can reach the archive upper bound, but the deployable prototype ranker still loses to actual random. This supports actual inverse/landing-aware proposal generation or larger landing-data collection, not another selector-weight sweep.",
            "Patch41 adds an observable high-fidelity archive-regret proxy on the small Patch26 official-driver matrix. It currently favors random over MD-QD, reinforcing that official-driver scale-up and promotion improvements remain necessary.",
            "Patch42 scales the SAREnv official-driver outer-loop probe to 5 seeds x 36 evaluations. Random still leads on official-driver QD-score, official likelihood, and observable archive regret; MD-QD leads best victim rate only.",
            "Patch45 scout-refine pop16 is the best current official-driver MD-QD variant and narrows the archive-regret gap, but random still has lower observable regret. Patch46 balanced scout-refine is rejected as a default because refinement pressure reduces coverage.",
            "Patch47 scales scout-refine pop16 to budget 72 and is the first staged per-candidate official SAREnv outer-loop setting where MD-QD has lower observable archive regret than random; random still has better best official likelihood and lower cell-quality regret.",
            "Patch48 adds vetted pymoo and pyribs baselines to the same budget-72 official-driver matrix. MD-QD has the lowest observable archive regret and best archive coverage/QD-score, while pymoo AGE2/RVEA/NSGA-II are stronger on official likelihood, victim, and area metrics.",
            "Patch49 tests descriptor-local PVOI feedback in generation and is rejected as a default because it improves selected quality inconsistently while worsening archive coverage/cell-quality regret.",
            "Patch50 adds a fixed-budget MD-QD plus AGE2 portfolio. It improves budget-72 QD-score and official point-quality relative to pure MD-QD scout-refine and has the lowest seven-way observable archive regret, but pays a small average coverage cost.",
            "Patch81 tests a higher-MD-QD-fraction coverage portfolio. It improves best official likelihood relative to Patch50 but worsens QD-score, mean/quality-selected likelihood, and observable archive regret, so it is kept only as a point-quality diagnostic.",
            "Patch82 attributes Patch50/Patch81 fixed-portfolio archive elites to MD-QD and AGE2 components. It shows that reducing AGE2 from 16 to 9 evaluations reduces AGE2 unique cells and elite replacements, supporting descriptor-cell archive-gain-aware adaptive portfolio selection rather than static rebudgeting.",
            "Patch83 implements that descriptor-cell archive-gain gate as an adaptive MD-QD plus AGE2 portfolio. At budget 72 it improves cells, QD-score, quality-selected likelihood, and observable archive regret versus Patch50/Patch81, but mean likelihood and mean area remain lower than Patch50.",
            "Patch84 stress-tests the stop-intensification branch with stricter descriptor-cell archive-gain thresholds. It improves best and quality-selected likelihood, but worsens archive cells, QD-score, and observable archive regret versus Patch83, so it is rejected as the default and kept as a diagnostic.",
            "Patch85 softens Patch84 by splitting weak-positive continuation budget between MD-QD and AGE2. It slightly improves Patch84 archive behavior but remains worse than Patch83/Patch50 on observable archive regret, so it is kept as a soft-gate diagnostic.",
            "Patch86 region-gain continuation and Patch87 region-frontier continuation are rejected as defaults because both worsen archive cells, QD-score, and observable archive regret versus Patch83; they are useful as target-cell steering diagnostics.",
            "Patch88 audits Patch86/Patch87 descriptor steering and shows that target-cell mismatch and low continuation archive-update rate are real mechanisms, motivating cheap descriptor pre-screening or inverse descriptor-to-gene proposals.",
            "Patch89 tests cheap descriptor pre-screening before official region-continuation evaluation. It improves some steering/update diagnostics, especially region-gain archive-update rate, but worsens cells, QD-score, and observable Regret_QD versus Patch83, so Patch83 remains the default.",
            "Patch90 tests missing-frontier-cell target acquisition before pre-screening. It slightly improves best official likelihood at budget 36 but worsens cells, QD-score, and observable Regret_QD, with zero target-hit and pre-screen predicted-hit rates, so it is rejected as a default and not scaled to budget 72.",
            "Patch91 tests a kNN inverse descriptor-to-gene proposal before the same target-acquisition pre-screen. It does not solve target landing: target-hit remains zero, archive-update rate drops, and observable Regret_QD worsens versus Patch90/random, so it is rejected as a default and not scaled to budget 72.",
            "Patch92 audits descriptor-cell landing learnability offline. ExtraTrees descriptor regression strongly beats kNN and majority baselines under patch-family grouped holdout, so it is kept as learnability evidence for a guarded learned ranker, not as an optimizer result.",
            "Patch93 tests that guarded learned target-acquisition ranker online at budget 36. It improves archive regret versus Patch90/Patch91 but still trails random and Patch80 gated-PVOI, with zero target/frontier hits, so it is rejected as a default and not scaled to budget 72.",
            "Patch109 and Patch110 are rejected post-Patch108 diagnostics. Patch109's Safe Feedback fallback fires correctly but does not beat Patch106 on archive regret or recover Patch100/Patch108 point quality; Patch110's realized-cell reference scoring raises archive-update rate but behaves like coverage repair and sacrifices quality-selected likelihood.",
            "Patch80 tests a coverage-gated PVOI generation repair. It is rejected as a default because same-seed random remains better on archive cells, QD-score, best official likelihood, best victim rate, and observable archive regret at budget 36, although gated PVOI improves mean likelihood and mean area.",
            "Patch51 verifies that the local cf2x.usd can be loaded as an IsaacLab Multirotor with four thrust actuators m1_prop/m2_prop/m3_prop/m4_prop. It is actuator wiring evidence only, not hover, learned control, policy inference, or trained rotor-level dynamics.",
            "Patch52 extends the same smoke into a vectorized constant-thrust envelope. The best short-horizon vertical bracket is near 0.105-0.120 N per rotor, but horizontal drift remains large, so this is thrust calibration evidence rather than hover control.",
            "Patch53 adds a hand-coded hover_pd altitude plus attitude/lateral feedback smoke. The best low-sweep case at 0.075 N/rotor has vertical delta -0.0560 m, horizontal drift 0.0153 m, max z error 0.1301 m, and max roll/pitch 0.00769 rad, but final z velocity remains about 0.248 m/s, so this is not final hover or learned control.",
            "Patch54 adds lateral position/velocity feedback to the hand-coded hover_pd controller. The tuned 640-step smoke at 0.070 N/rotor reaches vertical delta -0.0041 m, final horizontal drift 0.00048 m, max horizontal drift 0.0145 m, max z error 0.0906 m, max roll/pitch 0.00631 rad, and final z velocity 0.01785 m/s. It is still not learned hover or task training.",
            "Patch55 adds a simple waypoint-tracking bridge for future policy inference. Two cf2x instances track a +0.30 m x/y reference shift with final xy target error about 0.01 m while remaining vertically stable. It is not yet learned policy inference or a mission task.",
            "Patch56 consumes a saved high-level policy replay trajectory and scales two agent xy tracks into cf2x waypoint commands. The tuned 0.06935 N/rotor run reaches final xy target error about 0.013/0.013 m with final vertical delta about -0.0002/+0.0006 m. It is a policy trajectory bridge, not a learned rotor-level policy.",
            "Patch57 extends the same saved high-level rescue replay to all six policy agents and six cf2x Multirotor instances. Final xy target error spans about 0.0118-0.0157 m and final vertical drift stays within about -0.0008 to +0.0009 m. It is a multi-UAV rotor-level command bridge, not learned rotor-level policy inference or task training.",
            "Patch58 reruns the six-agent bridge at 0.65 m spawn spacing and adds root/target pairwise separation summaries. Root xy separation stays at least about 0.599 m over the run and about 0.630 m at the final frame, while final target tracking remains centimeter-level. This is dense command-tracking evidence, not interaction-aware learned swarm control.",
            "Patch59 reruns the dense six-cf2x bridge on the Patch28 formation_passage_3d_lite replay over 87 frames and 3100 simulator steps. Final xy target error is about 0.023-0.029 m, final vertical drift is about +0.0098 m, and root xy separation remains at least about 0.638 m. This adds cross-mission formation command-tracking evidence, not learned rotor-level task control.",
            "Patch60 generates a rescue trajectory online from a Patch28 checkpoint inside the cf2x bridge command. The high-level rollout reaches success/coverage 1.0/1.0, and the dense six-cf2x bridge tracks it with final xy target error about 0.025-0.043 m and root xy separation at least about 0.595 m. The low-level tracker remains hand-coded.",
            "Patch61 generates a formation trajectory online from a Patch28 checkpoint inside the cf2x bridge command. The high-level rollout reaches success 1.0 and coverage about 0.980, and the dense six-cf2x bridge tracks it with final xy target error about 0.0038-0.0042 m and root xy separation at least about 0.612 m. The low-level tracker remains hand-coded.",
            "Patch62 keeps the Patch60 rescue online trajectory source fixed but slows command timing from 35 to 50 steps/frame. Final xy target error improves to about 0.0081-0.0135 m with root xy separation at least about 0.599 m, but the low-level tracker remains hand-coded.",
            "Patch63 applies the same 50 steps/frame timing to the Patch61 formation online trajectory. It keeps the same high-level success/coverage and lowers peak xy target error from about 0.122 m to about 0.108 m, but final xy target error worsens to about 0.0052-0.0072 m, so it is a diagnostic timing-sweep result rather than the default formation bridge.",
            "Patch64 tests 42 steps/frame on the same formation online trajectory. It further lowers peak xy target error to about 0.1045 m and keeps root separation above about 0.623 m, but final xy target error worsens to about 0.0116-0.0138 m, so it is a peak-error diagnostic rather than the default formation bridge.",
            "Patch65 tests 42 steps/frame on the same rescue online trajectory. Final xy target error is about 0.0118-0.0196 m, better than Patch60 but worse than Patch62; root separation stays above about 0.626 m, so it completes the rescue timing sweep as a diagnostic rather than a new default.",
            "Patch66 summarizes the fixed-checkpoint rescue and formation 35/42/50 steps-per-frame timing sweeps for paper tables: rescue final/peak tracking favors 50 steps/frame, formation final convergence favors 35 steps/frame, and formation peak tracking plus separation favors 42 steps/frame.",
            "Patch67 adds sampled low-level cf2x tracker telemetry for the best rescue timing setting and the best final-convergence formation setting, including target error, z error, root velocity, and pairwise separation time series. It improves observability only; the low-level tracker remains hand-coded.",
            "Patch68 turns Patch67 telemetry into a paper-facing summary, figure-ready CSV, and SVG time-series plot. It improves interpretability but remains a telemetry-analysis patch, not learned control.",
            "Patch69 adds action-labeled telemetry records for the same rescue and formation bridge pattern, including per-env thrust target, applied thrust, and body-frame wrench target. This prepares a supervised tracker dataset source but is not learned control.",
            "Patch70 exports Patch69 telemetry as a compact JSONL/CSV/NPZ supervised dataset with features, target labels, and observed applied-thrust arrays. It is dataset-contract evidence, not a trained low-level tracker.",
            "Patch71 trains a small MLP on the Patch70 dataset using CUDA. It demonstrates a functioning supervised training path but also exposes holdout extrapolation risk, so it remains an imitation/data-pipeline smoke rather than learned rotor-level control.",
            "Patch72 reports per-label validation error from the imitation smoke. The worst held-out error is vertical wrench (`wrench_fz_n`) in the initial transient, showing the next dataset expansion should cover startup/thrust-transition states.",
            "Patch73 collects early-dense rescue and formation tracker telemetry and exports a 1314-row dataset. The legacy step split fails on this dataset because startup samples are mostly held out.",
            "Patch74 adds a deterministic balanced split for the early-dense dataset and reduces held-out `wrench_fz_n` MAE to about 0.00137 with worst absolute error about 0.01476. It remains supervised imitation of hand-coded tracker labels.",
            "Patch75 runs the Patch74 tracker imitation model online inside rescue and formation cf2x bridge runs as a shadow predictor only. It verifies online inference error while preserving the limitation that `hover_pd` remains the controller and startup vertical-wrench transients are the main deployment risk.",
            "Patch76 rejects loose direct learned low-level takeover and keeps only a conservative residual-style blend over `hover_pd` with state-envelope fallback. It is guarded low-level assistance evidence, not a full learned low-level cf2x controller.",
            "Patch77 tests the selected Patch76 guard on additional paired rollout seeds and finds seed-dependent trade-offs, including worse max z in all four added pairs. It is a robustness limitation, not a new superiority result.",
            "Patch78 projects learned thrust residuals to zero collective before blending, improving the Patch77 z-axis failure mode. It remains guarded residual assistance over `hover_pd`, not independent learned low-level control.",
            "Patch116 extends Patch78 to a four-seed-per-mission long-horizon cf2x paired audit. All eight paired runs are valid, but the result is mixed: rescue has mild peak xy/z improvements, while formation regresses on peak z, so this is robustness diagnosis rather than a uniform learned low-level controller win.",
            "IsaacSim dynamic replay is a high-level rigid-body proxy; Patch39 is a safety/validation repair, and Patch51-Patch78 plus Patch116 are rotor-level actuator/controller/command smokes plus timing/telemetry/dataset/training/shadow-inference/guarded-assistance/robustness diagnostics rather than a solved quadrotor task-training result.",
        ],
    }
    write_json(output_dir / "paper_experiment_report.json", report)
    write_markdown(report, output_dir / "paper_experiment_report.md")
    print({"json": str(output_dir / "paper_experiment_report.json"), "md": str(output_dir / "paper_experiment_report.md")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
