"""Mechanical Phase03 curriculum gate reporting.

This module does not claim paper success.  It only makes the current stage
explicit, so long runs and retrains cannot silently drift across C0-C6.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping


PHASE03_CURRICULUM_SCHEMA = "md_qd_swarm_t32_phase03_curriculum_gates_v1"


@dataclass(frozen=True)
class Phase03Gate:
    code: str
    title: str
    passed: bool
    status: str
    evidence_scope: str
    note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _gate(
    code: str,
    title: str,
    *,
    passed: bool,
    status: str,
    evidence_scope: str,
    note: str,
) -> Phase03Gate:
    return Phase03Gate(
        code=str(code),
        title=str(title),
        passed=bool(passed),
        status=str(status),
        evidence_scope=str(evidence_scope),
        note=str(note),
    )


def build_phase03_curriculum_report(
    *,
    c0_contract_passed: bool,
    c1_warm_start_passed: bool,
    c2_oracle_passed: bool,
    c3_return_supervised_passed: bool,
    c4_true_rl_actor_critic_passed: bool,
    c5_online_qd_closure_passed: bool,
    c6_paired_validation_passed: bool,
    context: str,
    evidence_scope: str,
    notes: Mapping[str, str] | None = None,
    c2b_confirmatory_passed: bool = False,
    c3_training_evidence_manifest_passed: bool = False,
) -> dict[str, Any]:
    notes = dict(notes or {})
    c3_prerequisites_passed = bool(
        c2_oracle_passed
        and c2b_confirmatory_passed
        and c3_training_evidence_manifest_passed
    )
    c3_passed = bool(c3_return_supervised_passed and c3_prerequisites_passed)
    c4_passed = bool(c4_true_rl_actor_critic_passed and c3_passed)
    if not c3_return_supervised_passed:
        c3_status = "pending_or_not_run"
    elif not c2_oracle_passed or not c2b_confirmatory_passed:
        c3_status = "blocked_c2b_confirmatory_useful_slate_missing"
    elif not c3_training_evidence_manifest_passed:
        c3_status = "blocked_registered_c3_training_evidence_missing"
    else:
        c3_status = "pass"
    if not c4_true_rl_actor_critic_passed:
        c4_status = "not_implemented_or_not_passed"
    elif not c3_passed:
        c4_status = "blocked_c3_authorization_or_evidence_missing"
    else:
        c4_status = "pass"
    gates = [
        _gate(
            "C0",
            "contract_and_target_redaction",
            passed=c0_contract_passed,
            status="pass" if c0_contract_passed else "fail_or_missing",
            evidence_scope=evidence_scope,
            note=notes.get(
                "C0",
                "Public-state contract, redaction, and actor-to-route evidence must exist before any RL/QD claim.",
            ),
        ),
        _gate(
            "C1",
            "heuristic_warm_start",
            passed=c1_warm_start_passed,
            status="pass" if c1_warm_start_passed else "pending_or_missing",
            evidence_scope=evidence_scope,
            note=notes.get(
                "C1",
                "Warm-start or proxy-teacher training is allowed only as initialization, not as true RL evidence.",
            ),
        ),
        _gate(
            "C2",
            "candidate_oracle_upper_bound",
            passed=c2_oracle_passed,
            status="pass" if c2_oracle_passed else "blocked_candidate_pool_headroom_unproven",
            evidence_scope=evidence_scope,
            note=notes.get(
                "C2",
                "Forced-candidate closed-loop labels must show at least one candidate beats heuristic default.",
            ),
        ),
        _gate(
            "C3",
            "return_supervised_selector",
            passed=c3_passed,
            status=c3_status,
            evidence_scope=evidence_scope,
            note=notes.get(
                "C3",
                "Return-supervised ranking requires C2b confirmatory useful-slate evidence and a registered C3 input manifest; it is still not true actor-critic RL.",
            ),
        ),
        _gate(
            "C4",
            "true_rl_actor_critic",
            passed=c4_passed,
            status=c4_status,
            evidence_scope=evidence_scope,
            note=notes.get(
                "C4",
                "RL main-contribution language stays blocked until actor-critic or equivalent closed-loop RL evidence exists.",
            ),
        ),
        _gate(
            "C5",
            "online_qd_archive_emitter",
            passed=c5_online_qd_closure_passed,
            status="pass" if c5_online_qd_closure_passed else "not_implemented_or_not_passed",
            evidence_scope=evidence_scope,
            note=notes.get(
                "C5",
                "QD claim stays blocked until desc_prime sampling, realized_descriptor extraction, and archive update are online and cyclic.",
            ),
        ),
        _gate(
            "C6",
            "paired_validation_and_paper_gate",
            passed=c6_paired_validation_passed,
            status="pass" if c6_paired_validation_passed else "not_ready_for_paper_table",
            evidence_scope=evidence_scope,
            note=notes.get(
                "C6",
                "Paper-table permission requires multi-seed paired validation, route evidence, and honest claim boundaries.",
            ),
        ),
    ]
    first_blocker = next((gate.code for gate in gates if not gate.passed), "none")
    passed_codes = [gate.code for gate in gates if gate.passed]
    return {
        "schema": PHASE03_CURRICULUM_SCHEMA,
        "context": str(context),
        "evidence_scope": str(evidence_scope),
        "authorization": {
            "c2b_confirmatory_passed": bool(c2b_confirmatory_passed),
            "c3_training_evidence_manifest_passed": bool(c3_training_evidence_manifest_passed),
            "c3_prerequisites_passed": bool(c3_prerequisites_passed),
            "c4_prerequisites_passed": bool(c3_passed),
        },
        "passed_codes": passed_codes,
        "first_blocker": first_blocker,
        "all_passed": all(gate.passed for gate in gates),
        "gates": [gate.to_dict() for gate in gates],
        "claim_boundary": [
            "This report is a mechanical stage tracker, not a success claim by itself.",
            "C1/C3 do not unlock true RL language; C3 is return-supervised selector training only.",
            "C3/C4 require explicit C2b-confirmatory and registered-C3-evidence authorization inputs; the training entry validates their artifact hashes separately.",
            "C5 must pass before online QD archive/emitter claims.",
            "C6 must pass before paper main-table claims.",
        ],
    }
