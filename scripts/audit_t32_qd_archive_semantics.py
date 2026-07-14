"""Pure-Python audit for T32 search/corrected QD archive score semantics."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl import (  # noqa: E402
    LEGACY_QD_ARCHIVE_SCHEMA,
    MinimalQDArchive,
    PREVIOUS_QD_ARCHIVE_SCHEMA,
    QDEmitterConfig,
    TRAIN_SIDE_SENSITIVITY_ARCHIVE_SCOPE,
    compute_t32_qd_quality,
    read_qd_archive_score,
)


DESC_A = (0.10, 0.10, 0.10, 0.10, 0.20, 0.20, 0.20, 0.20)
DESC_B = (0.90, 0.90, 0.90, 0.90, 0.80, 0.80, 0.80, 0.80)


def _formal_quality() -> dict[str, Any]:
    result = compute_t32_qd_quality(
        {
            "confirmed_final_fraction": 0.8,
            "confirmed_u220_fraction": 0.7,
            "aurc_confirmed_normalized": 0.65,
            "time_to_26_efficiency": 0.5,
            "coverage_efficiency": 0.75,
            "duplicate_coverage_rate": 0.1,
            "route_failure_rate": 0.0,
            "safety_failure": False,
        }
    )
    return result.to_dict()


def run_audit() -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def check(check_id: str, passed: bool, evidence: Any) -> None:
        checks.append(
            {"id": check_id, "passed": bool(passed), "evidence": evidence}
        )

    config = QDEmitterConfig(container_depth=3, corrected_archive_min_evals=3, seed=7)
    archive = MinimalQDArchive(config)
    formal_quality = _formal_quality()
    formal_value = float(formal_quality["quality"])

    archive.update(
        desc_prime=DESC_A,
        realized_descriptor=DESC_A,
        quality=formal_value,
        rollout_id="formal_repeat_ready",
        metrics={"t32_qd_quality": formal_quality},
        repeat_evaluation_count=3,
    )
    # A higher search elite without formal quality must not displace the lower,
    # eligible elite in the corrected archive.
    archive.update(
        desc_prime=DESC_A,
        realized_descriptor=DESC_A,
        quality=formal_value + 0.2,
        rollout_id="search_only_higher",
        metrics={"note": "diagnostic search elite"},
        repeat_evaluation_count=3,
    )
    payload = archive.to_dict()
    corrected = payload["corrected_archive"]

    check("Q01_NO_TOP_LEVEL_QD_SCORE", "qd_score" not in payload, sorted(payload))
    check(
        "Q02_SEARCH_SCORE_EXPLICITLY_DIAGNOSTIC",
        math.isclose(
            float(payload["search_archive_diagnostic_qd_score"]),
            formal_value + 0.2,
        )
        and payload.get("search_archive_score_formal_allowed") is False,
        payload.get("search_archive_diagnostic_qd_score"),
    )
    check(
        "Q03_CORRECTED_SELECTS_ELIGIBLE_ELITE_BUT_DESIGN_BLOCKS_FORMAL",
        corrected.get("corrected_archive_ready") is False
        and corrected.get("corrected_qd_score") is None
        and len(corrected.get("corrected_elites") or {}) == 1
        and next(iter((corrected.get("corrected_elites") or {}).values())).get(
            "rollout_id"
        )
        == "formal_repeat_ready"
        and "current_machine_contract_blocks_formal_archive_admission"
        in (corrected.get("failure_reasons") or []),
        corrected,
    )
    check(
        "Q04_UNRESOLVED_PRIMARY_ARCHIVE_HAS_NO_FORMAL_SCORE",
        read_qd_archive_score(payload, evidence_scope="formal") is None,
        corrected.get("corrected_qd_score"),
    )
    check(
        "Q05_DEFAULT_ARCHIVE_IS_4D_SENSITIVITY_ONLY",
        payload.get("archive_scope") == TRAIN_SIDE_SENSITIVITY_ARCHIVE_SCOPE
        and payload.get("archive_measure_dim") == 4
        and payload.get("archive_dense_cell_count_theoretical") == 256
        and payload.get("search_archive_score_formal_allowed") is False,
        {
            "archive_scope": payload.get("archive_scope"),
            "archive_measure_dim": payload.get("archive_measure_dim"),
            "dense_cells": payload.get("archive_dense_cell_count_theoretical"),
        },
    )

    archive.update(
        desc_prime=DESC_B,
        realized_descriptor=DESC_B,
        quality=formal_value,
        rollout_id="repeat_not_ready",
        metrics={"t32_qd_quality": formal_quality},
        repeat_evaluation_count=1,
    )
    incomplete_payload = archive.to_dict()
    incomplete = incomplete_payload["corrected_archive"]
    check(
        "Q06_INCOMPLETE_REPEAT_CORRECTION_FAILS_CLOSED",
        incomplete.get("corrected_archive_ready") is False
        and incomplete.get("corrected_qd_score") is None
        and read_qd_archive_score(incomplete_payload, evidence_scope="formal") is None
        and any(
            str(reason).startswith("corrected_archive_incomplete:")
            for reason in incomplete.get("failure_reasons") or []
        ),
        incomplete.get("failure_reasons"),
    )

    legacy_payload = {
        "schema": LEGACY_QD_ARCHIVE_SCHEMA,
        "qd_score": 1.25,
        "corrected_archive": {"corrected_archive_ready": False},
    }
    check(
        "Q07_LEGACY_SCORE_DIAGNOSTIC_ONLY",
        read_qd_archive_score(
            legacy_payload,
            evidence_scope="diagnostic",
            allow_legacy_diagnostic=True,
        )
        == 1.25
        and read_qd_archive_score(legacy_payload, evidence_scope="formal") is None,
        legacy_payload,
    )

    previous_payload = {
        "schema": PREVIOUS_QD_ARCHIVE_SCHEMA,
        "search_archive_diagnostic_qd_score": 2.5,
        "corrected_archive": {
            "schema": "md_qd_swarm_t32_extract_qd_corrected_archive_summary_v2",
            "corrected_archive_ready": True,
            "corrected_qd_score": 2.5,
        },
    }
    check(
        "Q08_PREVIOUS_V2_IS_DIAGNOSTIC_ONLY",
        read_qd_archive_score(previous_payload, evidence_scope="diagnostic") == 2.5
        and read_qd_archive_score(previous_payload, evidence_scope="formal") is None,
        previous_payload,
    )

    tampered_payload = dict(payload)
    tampered_payload["qd_score"] = 999.0
    rejected = False
    try:
        read_qd_archive_score(tampered_payload, evidence_scope="formal")
    except ValueError:
        rejected = True
    check("Q09_V3_LEGACY_FIELD_REJECTED", rejected, "expected ValueError")

    score_tampered = copy.deepcopy(payload)
    score_tampered["corrected_archive"]["corrected_archive_ready"] = True
    score_tampered["corrected_archive"]["corrected_qd_score"] = formal_value
    score_tampered["corrected_archive"]["failure_reasons"] = []
    rejected = False
    try:
        read_qd_archive_score(score_tampered, evidence_scope="formal")
    except ValueError:
        rejected = True
    check(
        "Q10_FORGED_READY_SENSITIVITY_ARCHIVE_REJECTED",
        rejected,
        "expected ValueError",
    )

    eligibility_rows = [
        row
        for rows in (incomplete.get("cell_eligibility") or {}).values()
        for row in rows
        if row.get("rollout_id") == "repeat_not_ready"
    ]
    check(
        "Q11_REPEAT_INELIGIBILITY_REASON_IS_AUDITABLE",
        len(eligibility_rows) == 1
        and eligibility_rows[0].get("formal_quality_eligible") is False
        and any(
            str(reason).startswith("repeat_evaluation_count_below_min:")
            for reason in eligibility_rows[0].get("failure_reasons") or []
        ),
        eligibility_rows,
    )

    rejected = False
    try:
        archive.corrected_archive_summary(min_evals=0)
    except ValueError:
        rejected = True
    check("Q12_NONPOSITIVE_REPEAT_THRESHOLD_REJECTED", rejected, "expected ValueError")

    error_count = sum(1 for item in checks if not item["passed"])
    return {
        "schema": "md_qd_swarm_t32_qd_archive_semantics_audit_v1",
        "passed": error_count == 0,
        "error_count": error_count,
        "checks": checks,
        "claim_boundary": [
            "This pure-Python audit verifies score admission semantics, not C5 live closure.",
            "Legacy top-level qd_score is readable only as diagnostic history.",
            "Current primary archive axes and QD ask/repeat budget are unresolved, so every formal QD-score remains blocked.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    report = run_audit()
    rendered = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
