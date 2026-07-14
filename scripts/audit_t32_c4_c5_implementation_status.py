"""Fail-closed source and artifact audit for the T32 C4/C5 capability boundary.

This audit deliberately does not infer implementation from filenames such as
``actorcritic`` or from a single self-declared boolean.  It records whether the
current repository still has the known offline/inference-only C4 path and the
single-rollout/posthoc C5 path.  A successful audit means those limitations
were detected correctly; it never unlocks training or a QD/RL claim.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = (
    ROOT
    / "paper_notes"
    / "t32_c4_c5_implementation_audit_20260711"
    / "c4_c5_implementation_status.json"
)
TRAINER = ROOT / "scripts" / "train_t32_descriptor_candidate_actor.py"
C4_GUARD = ROOT / "scripts" / "run_t32_phase03_actor_critic_retrain.ps1"
E8G_RUNNER = ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"
E9_RUNNER = ROOT / "scripts" / "run_s4_s5_e9_live_cf2x_formal_matrix.py"
ARCHIVE_MODULE = ROOT / "method" / "t32_qd_rl" / "qd_archive.py"
ACTIVE_C4_PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07" / "ACTIVE_PLAN_SET_2026-07-12" / "04_C4_TRUE_ACTOR_CRITIC_RL.md"
ACTIVE_C5_PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07" / "ACTIVE_PLAN_SET_2026-07-12" / "05_C5_DESCRIPTOR_CAUSALITY_AND_ONLINE_QD.md"
HISTORICAL_ACTORCRITIC = (
    ROOT
    / "paper_notes"
    / "t32_descriptor_candidate_actor_actorcritic_runtime_seed2026080000_smoke_20260710"
    / "training_report.json"
)


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
        "sha256": _sha256(path),
        "size_bytes": path.stat().st_size,
    }


def _historical_actorcritic_audit(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {
            "artifact_present": False,
            "historical_false_positive_detected": False,
            "reason": "historical_artifact_missing",
        }
    payload = json.loads(_read_text(path))
    dryrun = payload.get("dryrun_report") or {}
    claim_text = " ".join(
        str(value)
        for value in [
            payload.get("allowed_claim"),
            payload.get("training_stage"),
            *(payload.get("claim_boundary") or []),
        ]
    ).lower()
    self_declared_true_rl = payload.get("is_true_rl_actor_critic") is True
    offline_boundary_present = "offline" in claim_text
    dryrun_execution_present = str(dryrun.get("executed_route_hash") or "").startswith(
        "dryrun_"
    )
    live_execution_absent = dryrun.get("live_execution") is not True
    contradiction = bool(
        self_declared_true_rl
        and offline_boundary_present
        and dryrun_execution_present
        and live_execution_absent
    )
    return {
        "artifact_present": True,
        "path": str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/"),
        "sha256": _sha256(path),
        "self_declared_is_true_rl_actor_critic": self_declared_true_rl,
        "offline_claim_boundary_present": offline_boundary_present,
        "dryrun_executed_route_hash": dryrun.get("executed_route_hash"),
        "live_execution_true": dryrun.get("live_execution") is True,
        "historical_false_positive_detected": contradiction,
        "current_evidence_use_allowed": False,
        "reason": (
            "self_declared_true_rl_conflicts_with_offline_and_dryrun_lineage"
            if contradiction
            else "no_known_self_contradiction_detected"
        ),
    }


def audit() -> dict[str, Any]:
    required_paths = [TRAINER, C4_GUARD, E8G_RUNNER, E9_RUNNER, ARCHIVE_MODULE, ACTIVE_C4_PLAN, ACTIVE_C5_PLAN]
    missing = [str(path) for path in required_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required implementation sources: {missing}")

    trainer = _read_text(TRAINER)
    c4_guard = _read_text(C4_GUARD)
    e8g = _read_text(E8G_RUNNER)
    e9 = _read_text(E9_RUNNER)
    archive = _read_text(ARCHIVE_MODULE)
    c4_plan = _read_text(ACTIVE_C4_PLAN)
    c5_plan = _read_text(ACTIVE_C5_PLAN)

    c4_checks = {
        "offline_trainer_explicitly_rejects_live_c4": (
            "C4 live actor-critic is not implemented by this offline training module"
            in trainer
        ),
        "trainer_reports_true_rl_false": '"is_true_rl_actor_critic": False' in trainer,
        "trainer_reports_online_qd_emitter_false": (
            '"online_qd_archive_emitter_used": False' in trainer
        ),
        "legacy_c4_entry_is_fail_closed": (
            'gate_status = "blocked_live_c4_not_implemented"' in c4_guard
            and "This wrapper cannot start any training job." in c4_guard
        ),
        "e8g_candidate_selector_is_inference_only": (
            "with torch.no_grad():" in e8g
            and "candidate_actor(desc_tensor, candidate_features, mask)" in e8g
        ),
        "e8g_has_no_optimizer_update": all(
            token not in e8g
            for token in ("optimizer.step()", "opt.step()", ".backward()")
        ),
        "e9_has_no_optimizer_update": all(
            token not in e9
            for token in ("optimizer.step()", "opt.step()", ".backward()")
        ),
        "c4_city_only_fresh_split_is_explicit": (
            "2026079701`--`2026079716" in c4_plan
            and "2026079717`--`2026079720" in c4_plan
            and "map_disjoint=false" in c4_plan
            and "pilot on L0-L3" not in c4_plan
            and "L4-L5 selection" not in c4_plan
        ),
    }

    c5_checks = {
        "archive_has_in_memory_update": "    def update(" in archive,
        "archive_has_in_memory_sample": "    def sample_desc_prime(" in archive,
        "archive_has_diagnostic_export": "    def to_dict(" in archive,
        "archive_has_lossless_state_restore_primitives": (
            'QD_ARCHIVE_STATE_SCHEMA = "md_qd_swarm_t32_minimal_online_qd_archive_state_v1"'
            in archive
            and "    def state_dict(" in archive
            and "    def from_dict(" in archive
            and "    def save_state(" in archive
            and "    def load_state(" in archive
            and "state_payload_sha256" in archive
        ),
        "e8g_builds_archive_after_rollout": (
            e8g.find("qd_archive_smoke = MinimalQDArchive(")
            > e8g.find("completed_policy_updates")
        ),
        "e8g_does_one_tell_and_preview_only": (
            e8g.count("qd_archive_smoke.update(") == 1
            and e8g.count("qd_archive_smoke.sample_desc_prime()") == 1
            and '"next_desc_prime_preview": next_desc_prime' in e8g
        ),
        "e8g_admits_emitter_did_not_supply_rollout_descriptor": (
            '"emitter_sampled_desc_prime": False' in e8g
            and '"fixed_descriptor_pool_not_online_archive"' in e8g
        ),
        "e8g_labels_archive_single_row_diagnostic": (
            '"qd_archive_evidence_scope": "diagnostic_single_row_smoke"' in e8g
        ),
        "e9_archive_is_posthoc_realized_descriptor_hash": (
            '"archive_cell_id": _sha256_text(json.dumps(gate.get("realized_descriptor")'
            in e9
            and "MinimalQDArchive" not in e9
        ),
        "c5_city_only_fresh_split_is_explicit": (
            "2026079701`--`2026079716" in c5_plan
            and "2026079717`--`2026079720" in c5_plan
            and "within_city_only=true" in c5_plan
            and "map_disjoint=false" in c5_plan
        ),
    }

    historical = _historical_actorcritic_audit(HISTORICAL_ACTORCRITIC)
    expected_fail_closed_state = bool(
        all(c4_checks.values())
        and all(c5_checks.values())
        and historical.get("historical_false_positive_detected") is True
    )
    return {
        "schema": "md_qd_swarm_t32_c4_c5_implementation_status_audit_v1",
        "gate_status": (
            "pass_fail_closed_capability_audit"
            if expected_fail_closed_state
            else "fail_capability_state_changed_or_unrecognized"
        ),
        "scientific_unlock": False,
        "retrain_permission": False,
        "c4": {
            "implemented": False,
            "status": "blocked_live_actor_critic_loop_absent",
            "checks": c4_checks,
            "missing_execution_chain": [
                "live_transition_collection",
                "return_or_advantage_computation_from_current_rollouts",
                "actor_and_critic_optimizer_update",
                "updated_checkpoint_hash_change",
                "post_update_actor_decision_and_executed_route_lineage",
                "paired_actor_on_off_authority_and_safety_gate",
            ],
        },
        "c5": {
            "implemented": False,
            "status": "blocked_persistent_ask_rollout_tell_next_ask_loop_absent_persistence_ready",
            "checks": c5_checks,
            "missing_execution_chain": [
                "emitter_ask_logged_before_rollout",
                "asked_desc_prime_drives_live_rollout",
                "realized_descriptor_and_quality_drive_tell",
                "archive_hash_changes_after_tell",
                "next_ask_drives_a_second_executed_rollout",
                "repeated_evaluation_corrected_archive",
            ],
        },
        "historical_actorcritic_artifact": historical,
        "sources": [_source_record(path) for path in required_paths],
        "minimal_implementation_order": [
            "Keep C4/C5 blocked until C2b confirmatory and C3 authorization pass.",
            "Create a new compact C4 trainer/collector around the existing CandidateSet and route-lineage interfaces; do not add optimizer logic to frozen E8g.",
            "Collect bounded live transitions with checkpoint-before hashes, then update actor/critic and require a checkpoint-after hash change.",
            "Execute at least one later actor-on decision with the updated checkpoint and paired actor-off authority/safety evidence.",
            "Use the lossless MinimalQDArchive state primitive from a separate C5 orchestrator; persistence alone is not online closure.",
            "Create a separate orchestrator that persists ask/tell generations and proves next-ask execution across at least two live rollouts.",
            "Only then wire C4/C5 boolean inputs into the Phase03 curriculum gate from validated evidence artifacts.",
        ],
        "claim_boundary": [
            "Passing this audit means the repository correctly detected that C4 and C5 are absent.",
            "Historical filenames and self-declared booleans are not implementation evidence.",
            "Offline critic diagnostics, inference-only actor use, a one-row archive update, next-desc preview, and posthoc archive-cell counts cannot satisfy C4 or C5.",
            "Archive state persistence is implemented but cannot satisfy C5 without at least two source-bound live ask-rollout-tell generations.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    payload = audit()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["gate_status"] == "pass_fail_closed_capability_audit" else 1


if __name__ == "__main__":
    raise SystemExit(main())
