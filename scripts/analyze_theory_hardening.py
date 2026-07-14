"""Audit the Patch79 descriptor-conditioned theory hardening artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from mdqd.io import write_json


ROOT = Path(__file__).resolve().parents[1]
MANUSCRIPT = ROOT / "paper_notes/MD-QD-Swarm_SWEVO_manuscript_draft_2026-06-19.md"
THEORY_NOTE = ROOT / "paper_notes/patch79_descriptor_conditioned_theory/patch79_theory_hardening.md"

REQUIRED_TERMS = [
    "Assumption 1",
    "Assumption 2",
    "Assumption 3",
    "Proposition 1",
    "promotion-regret bound",
    "descriptor-conditioned estimator error",
    "archive-aware acquisition",
    "coverage-gated feedback",
    "Regret_QD(B; X)",
    "QD_H(A_H(S))",
    "Safe Feedback Principle",
    "H(A)",
]

EVIDENCE_TERMS = [
    "Patch18",
    "Patch19",
    "Patch20",
    "Patch41",
    "Patch42",
    "Patch47",
    "Patch48",
    "Patch49",
    "Patch50",
]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default="paper_notes/patch79_descriptor_conditioned_theory",
        help="Directory for Patch79 theory hardening summary files.",
    )
    return parser


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""


def _presence(text: str, terms: list[str]) -> dict[str, bool]:
    return {term: term in text for term in terms}


def _section_text(text: str, heading: str, next_heading: str) -> str:
    start = text.find(heading)
    if start < 0:
        return ""
    end = text.find(next_heading, start + len(heading))
    return text[start:] if end < 0 else text[start:end]


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    missing = report["missing_terms"]
    lines = [
        "# Patch79 Theory Hardening Audit",
        "",
        f"- Manuscript: `{report['manuscript_path']}`",
        f"- Theory note: `{report['theory_note_path']}`",
        f"- Overall ok: `{report['ok']}`",
        f"- Section 5.0 terms ok: `{report['section_5_0_ok']}`",
        f"- Theory note terms ok: `{report['theory_note_ok']}`",
        f"- Evidence mapping ok: `{report['evidence_mapping_ok']}`",
        "",
    ]
    if missing:
        lines.extend(["## Missing Terms", ""])
        for item in missing:
            lines.append(f"- `{item}`")
        lines.append("")
    lines.extend(
        [
            "## Interpretation",
            "",
            "Patch79 turns the theory into an auditable descriptor-conditioned archive-regret frame. It keeps the claim bounded: the proposition is a promotion-regret design bound against a greedy high-fidelity oracle over the same finite pool, not a finite-sample global optimality theorem.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> int:
    args = build_argparser().parse_args()
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    manuscript = _read(MANUSCRIPT)
    note = _read(THEORY_NOTE)
    section_5_0 = _section_text(
        manuscript,
        "### 5.0 Descriptor-Conditioned Multi-Fidelity QD",
        "### 5.1 TDF-QD Archive",
    )

    section_presence = _presence(section_5_0, REQUIRED_TERMS)
    note_presence = _presence(note, REQUIRED_TERMS)
    evidence_presence = _presence(note, EVIDENCE_TERMS)
    missing_terms = [
        term
        for term in REQUIRED_TERMS
        if not section_presence.get(term, False) or not note_presence.get(term, False)
    ]

    report: dict[str, Any] = {
        "schema": "md_qd_swarm_patch79_theory_hardening_v1",
        "manuscript_path": str(MANUSCRIPT.relative_to(ROOT)),
        "theory_note_path": str(THEORY_NOTE.relative_to(ROOT)),
        "required_terms": REQUIRED_TERMS,
        "evidence_terms": EVIDENCE_TERMS,
        "section_5_0_presence": section_presence,
        "theory_note_presence": note_presence,
        "evidence_presence": evidence_presence,
        "missing_terms": missing_terms,
        "section_5_0_ok": bool(section_5_0 and all(section_presence.values())),
        "theory_note_ok": bool(note and all(note_presence.values())),
        "evidence_mapping_ok": all(evidence_presence.values()),
        "claim_boundary": [
            "Guiding promotion-regret bound, not a finite-sample global optimality theorem.",
            "Observable archive regret is measured over evaluated candidate unions.",
            "Coverage-gated feedback is required before high-fidelity signals enter generation.",
        ],
    }
    report["ok"] = bool(
        report["section_5_0_ok"]
        and report["theory_note_ok"]
        and report["evidence_mapping_ok"]
        and not missing_terms
    )
    write_json(output_dir / "patch79_theory_hardening_summary.json", report)
    _write_markdown(report, output_dir / "patch79_theory_hardening_audit.md")
    print(report)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
