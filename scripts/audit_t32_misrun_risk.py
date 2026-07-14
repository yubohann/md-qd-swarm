"""Inventory T32 execution-entrypoint misrun risks without executing them.

The repository contains historical diagnostics, experiments, and current
entrypoints.  This audit is intentionally conservative: an old script with a
fixed default is reported as a risk, not silently treated as a production
runner.  Long budgets must be launched only through a manifest-bound runner
and ``audit_t32_long_budget_preflight.py``.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "T32_SPLIT_PLANS_2026-07-07" / "T32_MISRUN_RISK_AUDIT.json"
SCHEMA = "md_qd_swarm_t32_misrun_risk_audit_v1"

SCRIPT_SUFFIXES = {".py", ".ps1"}
ENTRYPOINT_RE = re.compile(r"^(?:run|train|build)_.*(?:t32|s4_s5).*$", re.IGNORECASE)
OUTPUT_DEFAULT_RE = re.compile(r"(?:--output(?:-dir)?|output_dir).{0,180}?default\s*=", re.IGNORECASE | re.DOTALL)
SEED_DEFAULT_RE = re.compile(r"(?:--seeds?|\$Seeds?|\$Seed).{0,160}?(?:default\s*=|=)", re.IGNORECASE | re.DOTALL)
JOB_MANIFEST_RE = re.compile(r"(?:--job-manifest|\$JobManifest|job_manifest)", re.IGNORECASE)
DISPATCH_RE = re.compile(r"SimulationApp|isaacsim|isaaclab|subprocess\.Popen|Start-Process|torch\.optim", re.IGNORECASE)
HELDOUT_RE = re.compile(r"validation64|blind128|blind64", re.IGNORECASE)
REJECT_RE = re.compile(r"reject|forbid|must not|cannot|fail.closed|blocked", re.IGNORECASE)


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as stream:
        stream.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        temporary = Path(stream.name)
    temporary.replace(path)


def _syntax_error(path: Path, source: str) -> str | None:
    if path.suffix.lower() != ".py":
        return None
    try:
        ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        return f"{exc.msg} line={exc.lineno} column={exc.offset}"
    return None


def _classify(path: Path, source: str) -> dict[str, Any]:
    name = path.name
    entrypoint_like = bool(ENTRYPOINT_RE.match(path.stem))
    dispatch_capable = bool(DISPATCH_RE.search(source))
    has_manifest = bool(JOB_MANIFEST_RE.search(source))
    fixed_output_default = bool(OUTPUT_DEFAULT_RE.search(source))
    fixed_seed_default = bool(SEED_DEFAULT_RE.search(source))
    heldout_reference = bool(HELDOUT_RE.search(source))
    heldout_guarded = bool(HELDOUT_RE.search(source) and REJECT_RE.search(source))
    risks: list[str] = []
    if dispatch_capable and entrypoint_like and not has_manifest:
        risks.append("dispatch_capable_entrypoint_has_no_jobmanifest_contract")
    if dispatch_capable and fixed_output_default:
        risks.append("dispatch_capable_entrypoint_has_fixed_default_output")
    if dispatch_capable and fixed_seed_default:
        risks.append("dispatch_capable_entrypoint_has_fixed_default_seed")
    if dispatch_capable and heldout_reference and not heldout_guarded:
        risks.append("heldout_split_reference_has_no_obvious_reject_guard")
    return {
        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "entrypoint_like": entrypoint_like,
        "dispatch_capable": dispatch_capable,
        "jobmanifest_contract_detected": has_manifest,
        "fixed_output_default_detected": fixed_output_default,
        "fixed_seed_default_detected": fixed_seed_default,
        "heldout_reference_detected": heldout_reference,
        "heldout_guard_detected": heldout_guarded,
        "risks": risks,
        "syntax_error": _syntax_error(path, source),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--include-generated", action="store_true")
    args = parser.parse_args()

    records: list[dict[str, Any]] = []
    for path in sorted((ROOT / "scripts").rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SCRIPT_SUFFIXES:
            continue
        if not args.include_generated and "generated" in path.parts:
            continue
        try:
            # Several historical launchers have a UTF-8 BOM. Treating the
            # BOM as source syntax would produce a false failure while their
            # interpreter executes them normally.
            source = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as exc:
            records.append({"path": str(path), "risks": ["source_unreadable"], "syntax_error": repr(exc)})
            continue
        records.append(_classify(path, source))

    risk_records = [record for record in records if list(record.get("risks") or [])]
    risk_counts = Counter(risk for record in risk_records for risk in list(record.get("risks") or []))
    syntax_errors = [record for record in records if record.get("syntax_error")]
    payload = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "all scripts/*.py and scripts/*.ps1 excluding generated files by default",
        "script_count": len(records),
        "dispatch_capable_count": sum(bool(record.get("dispatch_capable")) for record in records),
        "manifest_bound_dispatch_capable_count": sum(
            bool(record.get("dispatch_capable")) and bool(record.get("jobmanifest_contract_detected"))
            for record in records
        ),
        "python_syntax_error_count": len(syntax_errors),
        "risk_counts": dict(sorted(risk_counts.items())),
        "risk_records": risk_records,
        "syntax_errors": syntax_errors,
        "gate_status": "pass_no_unreadable_or_python_syntax_errors" if not syntax_errors else "fail_source_syntax_audit",
        "dispatch_rule": "Any listed risk record is ineligible for a new long budget unless a manifest-bound wrapper plus a fresh long-budget preflight is used.",
        "claim_boundary": "Static source inventory only; this does not prove that an unflagged runner has correct scientific semantics.",
    }
    _write(args.output.resolve(), payload)
    print(json.dumps({
        "gate_status": payload["gate_status"],
        "script_count": payload["script_count"],
        "dispatch_capable_count": payload["dispatch_capable_count"],
        "risk_record_count": len(risk_records),
        "output": str(args.output.resolve()),
    }, indent=2))
    return 0 if not syntax_errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
