"""Audit a locked City-Lite C3 opportunity cohort.

The promotion unit is an opportunity family over the complete predeclared
paired cohort. Individual stochastic losses remain in the output and are
diagnostic evidence; they never trigger seed deletion or an implicit retry.
This auditor accepts only a result envelope and grants no rollout or training
permission.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import fmean
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_t32_city_lite_paired_opportunity_cohort_v1"
AUDIT_SCHEMA = "md_qd_swarm_t32_city_lite_c3_paired_cohort_audit_v2"
DISPATCH_SCHEMA = "md_qd_swarm_t32_city_lite_c3_paired_dispatch_v1"
SCENE_ID = "RIVERMARK_CITY_LITE_v1"
FAMILIES = ("diffusion_opportunity", "descriptor_opportunity")
DEFAULT_ROLE = "heuristic_default"
F9_ROLE = "f9_hard_negative"
PRIMARY_DELTA_METRIC = "delta_confirmed_u500_vs_same_seed_default"


class CohortAuditError(ValueError):
    """Raised when a cohort envelope is incomplete or not source-bound."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CohortAuditError(f"cannot read cohort envelope {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise CohortAuditError("cohort envelope must be a JSON object")
    return payload


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise CohortAuditError(f"{label} must be finite numeric")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise CohortAuditError(f"{label} must be finite numeric") from exc
    if not math.isfinite(parsed):
        raise CohortAuditError(f"{label} must be finite numeric")
    return parsed


def _rows_for(rows: list[dict[str, Any]], *, seed: int, role: str) -> list[dict[str, Any]]:
    return [row for row in rows if int(row.get("base_seed", -1)) == seed and str(row.get("role") or "") == role]


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def audit(input_path: Path, output_path: Path) -> dict[str, Any]:
    input_path = input_path.resolve()
    envelope = _read(input_path)
    expected = [int(value) for value in envelope.get("expected_seeds") or []]
    expected_unique = len(expected) == len(set(expected)) and bool(expected)
    cohort_id = str(envelope.get("cohort_id") or "").strip()
    rows = [dict(row) for row in envelope.get("rows") or [] if isinstance(row, dict)]
    errors: list[str] = []
    if envelope.get("schema") != SCHEMA:
        errors.append("wrong cohort schema")
    if envelope.get("primary_delta_metric") != PRIMARY_DELTA_METRIC:
        errors.append("cohort must declare literal U500 confirmation as its primary delta")
    if not cohort_id:
        errors.append("missing cohort_id")
    if not expected_unique:
        errors.append("expected_seeds must be nonempty and unique")
    if tuple(envelope.get("families") or FAMILIES) != FAMILIES:
        errors.append("families must be exactly diffusion and descriptor opportunity")
    dispatch = dict(envelope.get("dispatch") or {})
    dispatch_path = Path(str(dispatch.get("path") or "")).resolve()
    dispatch_payload: dict[str, Any] = {}
    if not dispatch_path.is_relative_to(ROOT) or not dispatch_path.is_file() or str(dispatch.get("sha256") or "") != _sha256(dispatch_path):
        errors.append("cohort envelope is not bound to an existing dispatch manifest")
    else:
        dispatch_payload = _read(dispatch_path)
        if dispatch_payload.get("schema") != DISPATCH_SCHEMA or dispatch_payload.get("scene_id") != SCENE_ID:
            errors.append("cohort envelope is bound to a non-current City-Lite dispatch")
    core_row_count = len(expected) * (1 + len(FAMILIES))
    if len(rows) < core_row_count:
        errors.append("rows are missing default or opportunity-family members of the locked cohort")

    normalized: list[dict[str, Any]] = []
    individual_losses: list[dict[str, Any]] = []
    family_results: dict[str, dict[str, Any]] = {}
    seen_keys: set[tuple[int, str]] = set()
    for row in rows:
        seed = int(row.get("base_seed", -1))
        role = str(row.get("role") or "")
        key = (seed, role)
        if key in seen_keys:
            errors.append(f"duplicate row for seed={seed}, role={role}")
        seen_keys.add(key)
        if seed not in expected:
            errors.append(f"row uses seed outside locked cohort: {seed}")
        if role not in (DEFAULT_ROLE, *FAMILIES, F9_ROLE):
            errors.append(f"unknown role: {role}")
        if row.get("execution_valid") is not True:
            errors.append(f"execution_valid is not true for seed={seed}, role={role}")
        if row.get("hidden_leakage") is not False:
            errors.append(f"hidden_leakage is not false for seed={seed}, role={role}")
        normalized.append(dict(row))

    for seed in expected:
        defaults = _rows_for(rows, seed=seed, role=DEFAULT_ROLE)
        if len(defaults) != 1:
            errors.append(f"expected exactly one default row for seed={seed}")
            continue
        default_u500 = _finite(
            defaults[0].get("confirmed_u500"),
            f"default confirmed_u500 seed={seed}",
        )
        for family in FAMILIES:
            family_rows = _rows_for(rows, seed=seed, role=family)
            if len(family_rows) != 1:
                errors.append(f"expected exactly one {family} row for seed={seed}")
                continue
            row = family_rows[0]
            opportunity_u500 = _finite(
                row.get("confirmed_u500"),
                f"{family} confirmed_u500 seed={seed}",
            )
            delta = opportunity_u500 - default_u500
            declared_delta = _finite(
                row.get("delta_confirmed_u500"),
                f"{family} declared delta_confirmed_u500 seed={seed}",
            )
            if not math.isclose(delta, declared_delta, rel_tol=0.0, abs_tol=1.0e-9):
                errors.append(
                    f"{family} literal U500 delta is inconsistent with same-seed default seed={seed}"
                )
            c3_return_delta = _finite(
                row.get("c3_return_delta_vs_default"),
                f"{family} C3 return diagnostic seed={seed}",
            )
            normalized_row = {
                "base_seed": seed,
                "role": family,
                "confirmed_u500": opportunity_u500,
                "default_confirmed_u500": default_u500,
                "delta_confirmed_u500": delta,
                "c3_return_delta_vs_default": c3_return_delta,
                "execution_valid": row.get("execution_valid"),
            }
            if delta <= 0.0:
                individual_losses.append(normalized_row)
            family_results.setdefault(family, {"deltas": [], "rows": []})
            family_results[family]["deltas"].append(delta)
            family_results[family]["rows"].append(normalized_row)

    if any(str(row.get("role") or "") == F9_ROLE for row in rows):
        # F9 is allowed as a retained diagnostic row, but never as a gate input.
        f9_rows = [row for row in rows if str(row.get("role") or "") == F9_ROLE]
        if any(len(_rows_for(rows, seed=seed, role=F9_ROLE)) > 1 for seed in expected):
            errors.append("more than one F9 diagnostic row for a locked seed")
    else:
        f9_rows = []

    for family, result in family_results.items():
        deltas = [float(value) for value in result["deltas"]]
        c3_return_deltas = [
            float(row["c3_return_delta_vs_default"])
            for row in result["rows"]
        ]
        positive_count = sum(value > 0.0 for value in deltas)
        result.update(
            {
                "cohort_size": len(deltas),
                "positive_count": positive_count,
                "positive_fraction": positive_count / len(deltas) if deltas else 0.0,
                "mean_delta_confirmed_u500": fmean(deltas) if deltas else None,
                "mean_c3_return_delta_vs_default": fmean(c3_return_deltas) if c3_return_deltas else None,
                "strictly_greater_than_half_positive": bool(deltas) and 2 * positive_count > len(deltas),
                "family_headroom_pass": bool(deltas)
                and 2 * positive_count > len(deltas)
                and fmean(deltas) > 0.0,
            }
        )

    per_seed_support = {
        str(seed): any(
            any(
                int(row.get("base_seed", -1)) == seed
                and float(row.get("delta_confirmed_u500", 0.0)) > 0.0
                for row in family_results.get(family, {}).get("rows", [])
            )
            for family in FAMILIES
        )
        for seed in expected
    }
    each_seed_has_positive_family = bool(per_seed_support) and all(per_seed_support.values())
    complete = not errors and all(
        family_results.get(family, {}).get("family_headroom_pass") is True for family in FAMILIES
    ) and each_seed_has_positive_family
    payload: dict[str, Any] = {
        "schema": AUDIT_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input": {"path": str(input_path), "sha256": _sha256(input_path), "size_bytes": input_path.stat().st_size},
        "cohort_schema": SCHEMA,
        "cohort_id": cohort_id,
        "dispatch": dispatch,
        "expected_seeds": expected,
        "families": list(FAMILIES),
        "primary_delta_metric": PRIMARY_DELTA_METRIC,
        "rows": normalized,
        "f9_diagnostic_rows": f9_rows,
        "individual_losses": individual_losses,
        "family_results": family_results,
        "per_seed_support": per_seed_support,
        "each_seed_has_positive_family": each_seed_has_positive_family,
        "errors": errors,
        "gate_status": "pass_city_lite_paired_family_headroom" if complete else "fail_city_lite_paired_family_headroom",
        "promotion_allowed": complete,
        "result": {"family_results": family_results, "individual_losses": individual_losses},
        "gate": {"status": "pass" if complete else "fail", "promotion_allowed": complete},
        "bindings": {"input": {"path": str(input_path), "sha256": _sha256(input_path)}, "dispatch": dispatch},
        "status_patch": {"paired_family_headroom_pass": complete, "next_stage_released": complete},
        "individual_loss_policy": "retain_and_diagnose",
        "seed_selection_allowed": False,
        "training_permission": False,
        "claim_boundary": "Paired City-Lite family-headroom gate only. Promotion requires a literal, same-seed confirmed@U500 improvement; C3 early-return/AURC is retained as a diagnostic and cannot be relabelled as U500. No C3 training, C4, C5, QxR, development selection, sealed-final-test, full-City, or generalization claim.",
    }
    output_path = output_path.resolve()
    if output_path.exists():
        raise CohortAuditError(f"refusing to overwrite immutable audit output: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(output_path, payload)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        payload = audit(args.input, args.output)
    except (CohortAuditError, OSError, TypeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps({"gate_status": payload["gate_status"], "promotion_allowed": payload["promotion_allowed"]}, sort_keys=True))
    return 0 if payload["promotion_allowed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
