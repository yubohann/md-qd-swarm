"""Patch342: absorb completed Patch339 S4 repeated-eval results.

This script reads the Patch339 plan and any completed Patch331 archive audits,
then writes a merged realized archive and repeated-eval status.  It is safe to
run before long jobs finish; incomplete plan rows are reported as pending.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from method.safety_accounting import archive_quality_with_safety_penalty, safety_report_from_record


DATASET_DIR = ROOT / "datasets" / "s4_rescue_50x50x8_2026-06-23"
PATCH337_OUTPUT = DATASET_DIR / "results" / "patch337_s4_closed_loop_desc_prime_dryrun_2026-06-25"
DEFAULT_PLAN = DATASET_DIR / "results" / "patch339_s4_repeated_eval_plan_2026-06-25" / "patch339_s4_repeated_eval_plan.json"
DEFAULT_SEED_ARCHIVE = PATCH337_OUTPUT / "patch337_archive.json"
DEFAULT_OUTPUT_DIR = DATASET_DIR / "results" / "patch342_s4_repeated_eval_absorbed_2026-06-25"


@dataclass
class Elite:
    cell_id: str
    quality: float
    candidate_id: str
    family: str
    feasible: bool
    repeated_eval_count: int = 1
    descriptor: dict[str, Any] = field(default_factory=dict)
    safety: dict[str, Any] = field(default_factory=dict)
    source_archives: list[str] = field(default_factory=list)
    records: list[dict[str, Any]] = field(default_factory=list)


def _resolve(path_raw: str | Path) -> Path:
    path = Path(path_raw)
    return path if path.is_absolute() else ROOT / path


def _rel(path: str | Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(out) or math.isinf(out):
        return default
    return out


def _family_from_label(label: str) -> str:
    for family in ("safety_aware_qd", "random_safe", "sobol_safe", "no_safety_qd"):
        if family in str(label):
            return family
    return "unknown"


def _candidate_id_from_record(record: dict[str, Any]) -> str:
    return str(record.get("override_gene_label") or record.get("candidate_id") or Path(str(record.get("run_dir", ""))).name)


def _quality(record: dict[str, Any], *, repeated_eval_count: int, lambda_correction: float, lambda_uncertainty: float) -> float:
    return archive_quality_with_safety_penalty(
        base_quality=_as_float(record.get("quality"), 0.0),
        safety=safety_report_from_record(record),
        repeated_eval_count=int(repeated_eval_count),
        lambda_correction=float(lambda_correction),
        lambda_uncertainty=float(lambda_uncertainty),
    )


def _load_seed_archive(path: Path) -> dict[str, Elite]:
    payload = _read_json(path)
    archive: dict[str, Elite] = {}
    for raw in payload.get("elites", []):
        if not isinstance(raw, dict):
            continue
        cell = str(raw.get("cell_id") or "")
        if not cell:
            continue
        archive[cell] = Elite(
            cell_id=cell,
            quality=_as_float(raw.get("quality")),
            candidate_id=str(raw.get("candidate_id") or ""),
            family=str(raw.get("family") or _family_from_label(str(raw.get("candidate_id") or ""))),
            feasible=bool(raw.get("feasible", True)),
            repeated_eval_count=int(raw.get("repeated_eval_count") or 1),
            descriptor=dict(raw.get("descriptor") or {}),
            safety=dict(raw.get("safety") or {}),
            source_archives=[str(raw.get("source_archive") or _rel(path))],
            records=[dict(raw.get("record") or {})],
        )
    return archive


def _load_patch331_archive(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    payload = _read_json(path)
    return {str(cell): record for cell, record in payload.items() if isinstance(record, dict)}


def _archive_exists(path: Path) -> bool:
    return path.exists() and path.is_file()


def _update_archive(
    archive: dict[str, Elite],
    *,
    cell_id: str,
    record: dict[str, Any],
    source_archive: Path,
    repeated_eval_count: int,
    lambda_correction: float,
    lambda_uncertainty: float,
) -> dict[str, Any]:
    safety = safety_report_from_record(record)
    if not bool(safety.feasible):
        return {
            "cell_id": cell_id,
            "candidate_id": _candidate_id_from_record(record),
            "accepted": False,
            "reason": "failed_hard_safety_gate",
            "source_archive": _rel(source_archive),
        }
    quality = _quality(
        record,
        repeated_eval_count=repeated_eval_count,
        lambda_correction=lambda_correction,
        lambda_uncertainty=lambda_uncertainty,
    )
    candidate_id = _candidate_id_from_record(record)
    old = archive.get(cell_id)
    accepted = old is None or quality > old.quality
    if accepted:
        archive[cell_id] = Elite(
            cell_id=cell_id,
            quality=quality,
            candidate_id=candidate_id,
            family=_family_from_label(candidate_id),
            feasible=True,
            repeated_eval_count=max(int(repeated_eval_count), int(old.repeated_eval_count if old else 0)),
            descriptor=dict(record.get("descriptor") or {}),
            safety=safety.to_dict(),
            source_archives=([*old.source_archives] if old else []) + [_rel(source_archive)],
            records=([*old.records] if old else []) + [record],
        )
    elif old is not None:
        old.repeated_eval_count = max(int(old.repeated_eval_count), int(repeated_eval_count))
        old.source_archives.append(_rel(source_archive))
        old.records.append(record)
    return {
        "cell_id": cell_id,
        "candidate_id": candidate_id,
        "accepted": accepted,
        "quality": quality,
        "replaced_candidate_id": old.candidate_id if accepted and old else None,
        "source_archive": _rel(source_archive),
    }


def _status_markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# Patch342 S4 repeated-eval absorption status",
        "",
        f"- Created at: `{payload.get('created_at')}`",
        f"- Completed plan rows: `{payload.get('completed_plan_rows')}`",
        f"- Pending plan rows: `{payload.get('pending_plan_rows')}`",
        f"- Merged archive cells: `{payload.get('archive_summary', {}).get('cell_count')}`",
        f"- Repeated-eval complete: `{payload.get('repeated_eval_complete')}`",
        "",
        "## Claim Boundary",
        "",
        "- This file only certifies absorption of completed Patch339 reruns.",
        "- If pending rows are nonzero, S4 Table B remains partial.",
        "",
    ]
    return "\n".join(lines)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default=str(DEFAULT_PLAN))
    parser.add_argument("--seed-archive", default=str(DEFAULT_SEED_ARCHIVE))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--required-repeats", type=int, default=2)
    parser.add_argument("--lambda-correction", type=float, default=0.05)
    parser.add_argument("--lambda-uncertainty", type=float, default=0.05)
    return parser


def run(args: argparse.Namespace) -> dict[str, Any]:
    plan_path = _resolve(args.plan)
    seed_archive_path = _resolve(args.seed_archive)
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plan = _read_json(plan_path)
    archive = _load_seed_archive(seed_archive_path)
    absorption_rows: list[dict[str, Any]] = []
    completed = 0
    pending = 0

    for row in plan.get("plan_rows", []):
        if not isinstance(row, dict) or str(row.get("status")) != "planned":
            continue
        audit_dir = Path(str(row.get("audit_output_dir") or ""))
        if not audit_dir.is_absolute():
            audit_dir = ROOT / audit_dir
        archive_path = audit_dir / "patch269_virtual_slot_archive.json"
        if not _archive_exists(archive_path):
            pending += 1
            absorption_rows.append(
                {
                    "plan_type": row.get("plan_type"),
                    "candidate_id": row.get("candidate_id"),
                    "status": "pending_missing_archive",
                    "audit_archive": _rel(archive_path),
                }
            )
            continue
        completed += 1
        realized = _load_patch331_archive(archive_path)
        if not realized:
            absorption_rows.append(
                {
                    "plan_type": row.get("plan_type"),
                    "planned_candidate_id": row.get("candidate_id"),
                    "candidate_id": row.get("canonical_candidate_id") or row.get("candidate_id"),
                    "status": "completed_empty_archive",
                    "accepted": False,
                    "reason": "archive_file_exists_but_no_feasible_elite_records",
                    "audit_archive": _rel(archive_path),
                }
            )
            continue
        for cell_id, record in realized.items():
            absorption = _update_archive(
                archive,
                cell_id=cell_id,
                record=record,
                source_archive=archive_path,
                repeated_eval_count=int(args.required_repeats),
                lambda_correction=float(args.lambda_correction),
                lambda_uncertainty=float(args.lambda_uncertainty),
            )
            absorption.update(
                {
                    "plan_type": row.get("plan_type"),
                    "planned_candidate_id": row.get("candidate_id"),
                    "status": "absorbed",
                    "audit_archive": _rel(archive_path),
                }
            )
            absorption_rows.append(absorption)

    archive_rows = []
    for cell in sorted(archive):
        elite = archive[cell]
        archive_rows.append(
            {
                "cell_id": elite.cell_id,
                "quality": elite.quality,
                "candidate_id": elite.candidate_id,
                "family": elite.family,
                "repeated_eval_count": elite.repeated_eval_count,
                "source_archives": ";".join(elite.source_archives),
            }
        )
    family_counts: dict[str, int] = {}
    for elite in archive.values():
        family_counts[elite.family] = family_counts.get(elite.family, 0) + 1
    archive_summary = {
        "cell_count": len(archive),
        "qd_score": sum(max(0.0, elite.quality) for elite in archive.values()),
        "families": dict(sorted(family_counts.items())),
        "cells": sorted(archive),
        "elites": [asdict(archive[cell]) for cell in sorted(archive)],
    }
    repeated_eval_complete = pending == 0 and completed > 0
    payload = {
        "schema": "md_qd_swarm_patch342_s4_repeated_eval_absorption_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "plan": _rel(plan_path),
        "seed_archive": _rel(seed_archive_path),
        "completed_plan_rows": completed,
        "pending_plan_rows": pending,
        "required_repeated_eval_count": int(args.required_repeats),
        "repeated_eval_complete": repeated_eval_complete,
        "archive_summary": archive_summary,
        "absorption_rows": absorption_rows,
    }
    (output_dir / "patch342_s4_repeated_eval_absorbed_archive.json").write_text(
        json.dumps(archive_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (output_dir / "patch342_s4_repeated_eval_absorption_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    _write_csv(output_dir / "patch342_s4_repeated_eval_absorbed_archive.csv", archive_rows)
    _write_csv(output_dir / "patch342_s4_repeated_eval_absorption_rows.csv", absorption_rows)
    (output_dir / "patch342_s4_repeated_eval_absorption_status.md").write_text(_status_markdown(payload), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return payload


def main() -> int:
    run(build_argparser().parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
