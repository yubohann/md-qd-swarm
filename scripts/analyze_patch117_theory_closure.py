"""Audit Patch117 reviewer-facing theory closure.

The script checks that the Patch117 note contains the concrete theory pieces
requested by a strict reviewer: novelty boundary, descriptor-conditioned
fidelity-gap estimation, high-fidelity archive regret, archive-aware PVOI,
weakened SAR detection assumptions, descriptor validity checks, operator-credit
closure, and a minimum experiment matrix.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from mdqd.io import write_json


ROOT = Path(__file__).resolve().parents[1]

REQUIRED_TERMS = {
    "prior_boundary": [
        "QED",
        "SAIL",
        "BOP-Elites",
        "PGA-MAP-Elites",
    ],
    "fidelity_gap_estimator": [
        "Delta_{m,c}",
        "kernel shrinkage",
        "hierarchical shrinkage",
        "lambda_c",
    ],
    "archive_regret": [
        "Regret}_{QD}",
        "R_{\\text{coverage}}",
        "R_{\\text{cell-quality}}",
        "R_{\\text{promotion}}",
    ],
    "pvoi": [
        "LCB-Gain",
        "PVOI",
        "RankRegret",
        "remove uncertainty",
    ],
    "sar_detection": [
        "Do not claim independent detections",
        "P_{\\text{det}}",
        "rho_{i,t,g}",
    ],
    "descriptor_validity": [
        "Descriptor Validity Checks",
        "mutual information",
        "descriptor ablation",
        "Cross-layer sensitivity",
    ],
    "operator_credit": [
        "Operator Credit Closure",
        "P_t(o\\mid c)",
        "archive entropy",
        "Safe feedback constraint",
    ],
    "experiment_matrix": [
        "Minimum Reviewer Experiment Matrix",
        "CMA-ME(pyribs)",
        "10+ seeds",
        "paired permutation test",
    ],
}


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--note",
        default="paper_notes/patch117_theory_closure/patch117_theory_closure.md",
    )
    parser.add_argument(
        "--decision",
        default="paper_notes/patch117_theory_closure/patch117_decision.json",
    )
    parser.add_argument(
        "--output-dir",
        default="paper_notes/patch117_theory_closure",
    )
    return parser


def _contains_all(text: str, terms: list[str]) -> dict[str, Any]:
    missing = [term for term in terms if term not in text]
    return {"ok": not missing, "missing": missing, "terms": terms}


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Patch117 Theory Closure Audit",
        "",
        f"- OK: `{report['ok']}`",
        f"- Note: `{report['note_path']}`",
        f"- Decision: `{report['decision_path']}`",
        "",
        "| Section | OK | Missing |",
        "|---|---:|---|",
    ]
    for name, item in report["checks"].items():
        missing = ", ".join(item["missing"]) if item["missing"] else "-"
        lines.append(f"| {name} | `{item['ok']}` | {missing} |")
    lines.extend(
        [
            "",
            "Interpretation:",
            "",
            "Patch117 is a theory and reviewer-checklist hardening step. Passing this audit means the manuscript has a closed theoretical contract to test; it does not mean the experiments already pass that contract.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    note_path = ROOT / args.note
    decision_path = ROOT / args.decision
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    note_text = note_path.read_text(encoding="utf-8") if note_path.exists() else ""
    decision_exists = decision_path.exists()
    checks = {name: _contains_all(note_text, terms) for name, terms in REQUIRED_TERMS.items()}
    report = {
        "schema": "md_qd_swarm_patch117_theory_closure_audit_v1",
        "ok": bool(note_path.exists() and decision_exists and all(item["ok"] for item in checks.values())),
        "note_path": str(note_path.relative_to(ROOT)) if note_path.exists() else str(note_path),
        "decision_path": str(decision_path.relative_to(ROOT)) if decision_exists else str(decision_path),
        "checks": checks,
        "claim_boundary": [
            "Patch117 is theory hardening, not empirical proof.",
            "The next experimental step is to implement descriptor-validity and PVOI-ablation audits.",
            "The method should not be claimed as top-journal-ready unless high-fidelity archive-regret evidence passes the reviewer matrix.",
        ],
    }
    json_path = output_dir / "patch117_theory_closure_audit.json"
    md_path = output_dir / "patch117_theory_closure_audit.md"
    write_json(json_path, report)
    _write_markdown(md_path, report)
    print({"json": str(json_path), "markdown": str(md_path), "ok": report["ok"]})
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
