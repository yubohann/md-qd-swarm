"""Audit train-innerdev seeds for prior C2 outcome use.

This audit is deliberately conservative about C2 result artifacts but ignores
target-manifest/static-audit files.  It does not inspect scientific values; it
only records whether an outcome-bearing artifact already names a seed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
DEFAULT_MACHINE = PLAN / "T32_MACHINE_CONTRACT_2026-07-11.json"
SEED_RE = re.compile(r"2026079\d{3}")
OUTCOME_FILENAME_TOKENS = ("result", "gate", "summary", "telemetry")
OUTCOME_CONTENT_TOKENS = (
    '"confirmed_by_budget"',
    '"execution_ok"',
    '"gate_status"',
    '"confirmed_targets"',
    '"outcome_horizon',
    '"activation_gate_status"',
)


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def is_c2_outcome_artifact(path: Path, text: str) -> bool:
    lower_path = path.as_posix().lower()
    lower_name = path.name.lower()
    lower_text = text.lower()
    if "c2" not in lower_path and "forced_oracle" not in lower_path:
        return False
    if not any(token in lower_name for token in OUTCOME_FILENAME_TOKENS):
        return False
    return any(token in lower_text for token in OUTCOME_CONTENT_TOKENS)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--machine-contract", default=str(DEFAULT_MACHINE))
    parser.add_argument("--paper-notes", default=str(ROOT / "paper_notes"))
    parser.add_argument("--exclude-root", action="append", default=[])
    parser.add_argument("--candidate-seeds", nargs="*", type=int, default=[])
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    machine_path = Path(args.machine_contract).resolve()
    paper_notes = Path(args.paper_notes).resolve()
    output = Path(args.output).resolve()
    machine = read_json(machine_path)
    innerdev = [
        int(seed)
        for seed in machine["split_contract"]["train_partition"]["inner_dev_seeds"]
    ]
    innerdev_set = set(innerdev)
    excluded = [Path(value).resolve() for value in args.exclude_root]
    evidence: dict[int, list[str]] = {seed: [] for seed in innerdev}
    unreadable: list[str] = []

    for path in sorted(paper_notes.rglob("*.json")):
        resolved = path.resolve()
        if output == resolved or any(root == resolved or root in resolved.parents for root in excluded):
            continue
        lower_path = path.as_posix().lower()
        lower_name = path.name.lower()
        if "c2" not in lower_path and "forced_oracle" not in lower_path:
            continue
        if not any(token in lower_name for token in OUTCOME_FILENAME_TOKENS):
            continue
        try:
            text = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError) as exc:
            unreadable.append(f"{rel(path)}: {exc}")
            continue
        if not is_c2_outcome_artifact(path, text):
            continue
        seeds = {int(value) for value in SEED_RE.findall(text)} & innerdev_set
        for seed in sorted(seeds):
            evidence[seed].append(rel(path))

    used = [seed for seed in innerdev if evidence[seed]]
    fresh = [seed for seed in innerdev if not evidence[seed]]
    candidate = list(args.candidate_seeds)
    candidate_errors: list[str] = []
    if candidate:
        if len(candidate) != len(set(candidate)):
            candidate_errors.append("candidate seed block contains duplicates")
        outside = sorted(set(candidate) - innerdev_set)
        if outside:
            candidate_errors.append(f"candidate seeds outside train_innerdev32: {outside}")
        reused = sorted(seed for seed in candidate if evidence.get(seed))
        if reused:
            candidate_errors.append(f"candidate seeds have prior C2 outcome artifacts: {reused}")

    artifact = {
        "schema": "md_qd_swarm_t32_c2_seed_freshness_audit_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "machine_contract": {"path": rel(machine_path), "sha256": sha256(machine_path)},
        "paper_notes_root": rel(paper_notes),
        "excluded_roots": [rel(path) for path in excluded],
        "classification_rule": {
            "path_requires": ["c2", "forced_oracle"],
            "filename_tokens": list(OUTCOME_FILENAME_TOKENS),
            "content_tokens": list(OUTCOME_CONTENT_TOKENS),
            "claim_boundary": "Presence-only scan. Scientific outcome values are not parsed or reported.",
        },
        "train_innerdev_seed_count": len(innerdev),
        "historically_used_seed_count": len(used),
        "fresh_seed_count": len(fresh),
        "historically_used_seeds": used,
        "fresh_seeds": fresh,
        "candidate_seed_block": candidate,
        "candidate_errors": candidate_errors,
        "candidate_gate_status": (
            "pass_candidate_c2_seed_freshness" if candidate and not candidate_errors
            else "not_requested" if not candidate
            else "fail_candidate_c2_seed_freshness"
        ),
        "evidence_paths_by_used_seed": {str(seed): evidence[seed] for seed in used},
        "unreadable_json_count": len(unreadable),
        "unreadable_json": unreadable,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "candidate_gate_status": artifact["candidate_gate_status"],
        "fresh_seed_count": len(fresh),
        "historically_used_seed_count": len(used),
        "unreadable_json_count": len(unreadable),
    }, sort_keys=True))
    return 0 if not candidate_errors and not unreadable else 1


if __name__ == "__main__":
    raise SystemExit(main())
