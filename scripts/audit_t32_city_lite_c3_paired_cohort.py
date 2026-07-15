"""Audit a locked City-Lite C3 early-efficiency opportunity cohort.

The promotion unit is an opportunity family on a complete predeclared paired
cohort.  The primary estimand is the same evaluator-side realized-return
component used for C3 ranking: area under the confirmed-target curve through
U220.  Literal U500 coverage remains a per-seed hard non-regression guard,
not an impossible strict-improvement requirement after terminal saturation.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
from statistics import fmean
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_t32_city_lite_paired_opportunity_cohort_v1"
AUDIT_SCHEMA = "md_qd_swarm_t32_city_lite_c3_paired_cohort_audit_v3"
FAMILY_SCREEN_SCHEMA = "md_qd_swarm_t32_city_lite_paired_opportunity_family_screen_v1"
FAMILY_SCREEN_AUDIT_SCHEMA = "md_qd_swarm_t32_city_lite_c3_paired_family_screen_audit_v1"
DISPATCH_SCHEMA = "md_qd_swarm_t32_city_lite_c3_paired_dispatch_v1"
SCENE_ID = "RIVERMARK_CITY_LITE_v1"
FAMILIES = ("diffusion_opportunity", "descriptor_opportunity")
DEFAULT_ROLE = "heuristic_default"
F9_ROLE = "f9_hard_negative"
PRIMARY_DELTA_METRIC = "delta_aurc_confirmed_u220_vs_same_seed_default"
PRIMARY_HORIZON_UPDATES = 220
MIN_COHORT_SIZE = 8
RETURN_CONTRACT = "t32_c3_primary_early_efficiency_u220_return_v1"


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


def _bootstrap_mean(values: list[float], *, cohort_id: str, family: str) -> dict[str, Any]:
    """Deterministic paired-bootstrap summary; it is reported, never tuned."""

    if not values:
        return {"resamples": 0, "mean": None, "ci95": None, "probability_mean_gt_zero": None}
    seed = int(hashlib.sha256(f"{cohort_id}|{family}|u220".encode("utf-8")).hexdigest()[:16], 16)
    rng = random.Random(seed)
    resamples = 4096
    means = sorted(
        fmean(values[rng.randrange(len(values))] for _ in range(len(values)))
        for _ in range(resamples)
    )
    return {
        "resamples": resamples,
        "mean": fmean(values),
        "ci95": [means[int(0.025 * (resamples - 1))], means[int(0.975 * (resamples - 1))]],
        "probability_mean_gt_zero": sum(value > 0.0 for value in means) / float(resamples),
    }


def audit(
    input_path: Path,
    output_path: Path,
    *,
    screen_family: str | None = None,
) -> dict[str, Any]:
    """Audit either the complete locked slate or one staged opportunity family.

    A family screen deliberately contains only the same-seed default and the
    named opportunity family.  It is a release gate for the next action
    family, not a substitute for the complete default/diffusion/descriptor/F9
    cohort audit that follows only after all required actions are retained.
    """

    input_path = input_path.resolve()
    envelope = _read(input_path)
    expected = [int(value) for value in envelope.get("expected_seeds") or []]
    cohort_id = str(envelope.get("cohort_id") or "").strip()
    rows = [dict(row) for row in envelope.get("rows") or [] if isinstance(row, dict)]
    errors: list[str] = []
    is_family_screen = screen_family is not None
    if is_family_screen and screen_family not in FAMILIES:
        raise CohortAuditError(f"unknown opportunity family screen: {screen_family!r}")
    required_families = (str(screen_family),) if is_family_screen else FAMILIES
    expected_roles = (DEFAULT_ROLE, *required_families) if is_family_screen else (DEFAULT_ROLE, *FAMILIES, F9_ROLE)
    required_schema = FAMILY_SCREEN_SCHEMA if is_family_screen else SCHEMA
    required_audit_schema = FAMILY_SCREEN_AUDIT_SCHEMA if is_family_screen else AUDIT_SCHEMA
    if envelope.get("schema") != required_schema:
        errors.append("wrong cohort schema")
    if envelope.get("primary_delta_metric") != PRIMARY_DELTA_METRIC:
        errors.append("cohort primary delta must be evaluator AUC-confirmed through U220")
    if int(envelope.get("primary_horizon_updates", -1)) != PRIMARY_HORIZON_UPDATES:
        errors.append("cohort has an unexpected early-efficiency horizon")
    if not cohort_id:
        errors.append("missing cohort_id")
    if len(expected) < MIN_COHORT_SIZE or len(expected) != len(set(expected)):
        errors.append("expected_seeds must contain at least eight unique fresh paired seeds")
    if tuple(envelope.get("families") or ()) != required_families:
        errors.append("cohort families do not match the locked audit scope")
    if is_family_screen and envelope.get("screen_family") != screen_family:
        errors.append("family-screen envelope is not bound to the requested opportunity family")

    dispatch = dict(envelope.get("dispatch") or {})
    dispatch_path = Path(str(dispatch.get("path") or "")).resolve()
    if not dispatch_path.is_relative_to(ROOT) or not dispatch_path.is_file() or str(dispatch.get("sha256") or "") != _sha256(dispatch_path):
        errors.append("cohort envelope is not bound to an existing dispatch manifest")
    else:
        dispatch_payload = _read(dispatch_path)
        return_contract = dict(dispatch_payload.get("return_contract") or {})
        if (
            dispatch_payload.get("schema") != DISPATCH_SCHEMA
            or dispatch_payload.get("scene_id") != SCENE_ID
            or return_contract.get("name") != RETURN_CONTRACT
            or return_contract.get("primary_metric") != "auc_confirmed_u220"
            or int(return_contract.get("primary_horizon_updates", -1)) != PRIMARY_HORIZON_UPDATES
            or return_contract.get("terminal_u500_policy") != "hard_non_regression_only"
        ):
            errors.append("cohort is bound to a non-current City-Lite early-efficiency dispatch")

    if len(rows) != len(expected) * len(expected_roles):
        errors.append("cohort does not retain exactly the roles required by this audit scope for every seed")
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
        if role not in expected_roles:
            errors.append(f"unknown role: {role}")
        if row.get("execution_valid") is not True:
            errors.append(f"execution_valid is not true for seed={seed}, role={role}")
        if row.get("hidden_leakage") is not False:
            errors.append(f"hidden_leakage is not false for seed={seed}, role={role}")
        try:
            _finite(row.get("confirmed_u500"), f"confirmed_u500 seed={seed}, role={role}")
            _finite(row.get("aurc_confirmed_u220"), f"aurc_confirmed_u220 seed={seed}, role={role}")
        except CohortAuditError as exc:
            errors.append(str(exc))

    family_results: dict[str, dict[str, Any]] = {}
    individual_losses: list[dict[str, Any]] = []
    for seed in expected:
        if len(_rows_for(rows, seed=seed, role=DEFAULT_ROLE)) != 1:
            errors.append(f"expected exactly one default row for seed={seed}")
            continue
        if not is_family_screen and len(_rows_for(rows, seed=seed, role=F9_ROLE)) != 1:
            errors.append(f"expected exactly one F9 row for seed={seed}")
        default = _rows_for(rows, seed=seed, role=DEFAULT_ROLE)[0]
        default_u500 = _finite(default.get("confirmed_u500"), f"default confirmed_u500 seed={seed}")
        default_auc = _finite(default.get("aurc_confirmed_u220"), f"default aurc_confirmed_u220 seed={seed}")
        for family in required_families:
            family_rows = _rows_for(rows, seed=seed, role=family)
            if len(family_rows) != 1:
                errors.append(f"expected exactly one {family} row for seed={seed}")
                continue
            row = family_rows[0]
            opportunity_u500 = _finite(row.get("confirmed_u500"), f"{family} confirmed_u500 seed={seed}")
            opportunity_auc = _finite(row.get("aurc_confirmed_u220"), f"{family} aurc_confirmed_u220 seed={seed}")
            delta_auc = opportunity_auc - default_auc
            declared_delta = _finite(row.get("delta_aurc_confirmed_u220"), f"{family} declared U220 AUC delta seed={seed}")
            if not math.isclose(delta_auc, declared_delta, rel_tol=0.0, abs_tol=1.0e-9):
                errors.append(f"{family} U220 AUC delta is inconsistent with same-seed default seed={seed}")
            terminal_non_regression = opportunity_u500 >= default_u500
            normalized = {
                "base_seed": seed,
                "role": family,
                "aurc_confirmed_u220": opportunity_auc,
                "default_aurc_confirmed_u220": default_auc,
                "delta_aurc_confirmed_u220": delta_auc,
                "confirmed_u500": opportunity_u500,
                "default_confirmed_u500": default_u500,
                "terminal_u500_non_regression": terminal_non_regression,
                "c3_return_delta_vs_default": _finite(row.get("c3_return_delta_vs_default"), f"{family} C3 return delta seed={seed}"),
                "execution_valid": row.get("execution_valid"),
            }
            if delta_auc <= 0.0 or not terminal_non_regression:
                individual_losses.append(normalized)
            family_results.setdefault(family, {"deltas": [], "rows": []})
            family_results[family]["deltas"].append(delta_auc)
            family_results[family]["rows"].append(normalized)

    for family, result in family_results.items():
        deltas = [float(value) for value in result["deltas"]]
        positive_count = sum(value > 0.0 for value in deltas)
        terminal_non_regression_all = bool(result["rows"]) and all(
            bool(row["terminal_u500_non_regression"]) for row in result["rows"]
        )
        result.update(
            {
                "cohort_size": len(deltas),
                "positive_count": positive_count,
                "positive_fraction": positive_count / len(deltas) if deltas else 0.0,
                "mean_delta_aurc_confirmed_u220": fmean(deltas) if deltas else None,
                "paired_bootstrap": _bootstrap_mean(deltas, cohort_id=cohort_id, family=family),
                "strictly_greater_than_half_positive": bool(deltas) and 2 * positive_count > len(deltas),
                "terminal_u500_non_regression_all": terminal_non_regression_all,
                "family_headroom_pass": bool(deltas)
                and 2 * positive_count > len(deltas)
                and fmean(deltas) > 0.0
                and terminal_non_regression_all,
            }
        )

    per_seed_support = {
        str(seed): any(
            any(
                int(row["base_seed"]) == seed
                and float(row["delta_aurc_confirmed_u220"]) > 0.0
                and bool(row["terminal_u500_non_regression"])
                for row in family_results.get(family, {}).get("rows", [])
            )
            for family in required_families
        )
        for seed in expected
    }
    each_seed_has_positive_family = bool(per_seed_support) and all(per_seed_support.values())
    complete = not errors and all(
        family_results.get(family, {}).get("family_headroom_pass") is True for family in required_families
    ) and (is_family_screen or each_seed_has_positive_family)
    payload: dict[str, Any] = {
        "schema": required_audit_schema,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input": {"path": str(input_path), "sha256": _sha256(input_path), "size_bytes": input_path.stat().st_size},
        "cohort_schema": required_schema,
        "cohort_id": cohort_id,
        "dispatch": dispatch,
        "expected_seeds": expected,
        "families": list(required_families),
        "primary_delta_metric": PRIMARY_DELTA_METRIC,
        "primary_horizon_updates": PRIMARY_HORIZON_UPDATES,
        "terminal_u500_policy": "hard_non_regression_only",
        "rows": rows,
        "individual_losses": individual_losses,
        "family_results": family_results,
        "per_seed_support": per_seed_support,
        "each_seed_has_positive_family": each_seed_has_positive_family,
        "errors": errors,
        "screen_family": screen_family,
        "gate_status": (
            f"pass_city_lite_{screen_family}_family_screen"
            if is_family_screen and complete
            else f"fail_city_lite_{screen_family}_family_screen"
            if is_family_screen
            else "pass_city_lite_paired_family_headroom"
            if complete
            else "fail_city_lite_paired_family_headroom"
        ),
        "promotion_allowed": complete,
        "result": {"family_results": family_results, "individual_losses": individual_losses},
        "gate": {"status": "pass" if complete else "fail", "promotion_allowed": complete},
        "bindings": {"input": {"path": str(input_path), "sha256": _sha256(input_path)}, "dispatch": dispatch},
        "status_patch": {
            "paired_family_headroom_pass": complete if not is_family_screen else None,
            "family_screen_pass": complete if is_family_screen else None,
            "next_stage_released": complete,
        },
        "individual_loss_policy": "retain_and_diagnose",
        "seed_selection_allowed": False,
        "training_permission": False,
        "claim_boundary": (
            "Staged City-Lite opportunity-family release gate only. It requires strict same-seed AUC-confirmed[0,U220] family improvement and per-seed confirmed@U500 non-regression before a later action family may be launched. It is not the complete paired-slate gate and establishes no C3 training, C4, C5, QxR, development, sealed-final, full-City, or generalization claim."
            if is_family_screen
            else "Paired City-Lite early-efficiency family-headroom gate only. Promotion requires a strict same-seed AUC-confirmed[0,U220] family improvement and per-seed confirmed@U500 non-regression. F9 is retained but excluded from selector ranking and headroom aggregation. No C3 training, C4, C5, QxR, development selection, sealed-final-test, full-City, or generalization claim."
        ),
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
    parser.add_argument(
        "--screen-family",
        choices=FAMILIES,
        help="Audit only this opportunity family with its matched default before releasing a later family.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        payload = audit(args.input, args.output, screen_family=args.screen_family)
    except (CohortAuditError, OSError, TypeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps({"gate_status": payload["gate_status"], "promotion_allowed": payload["promotion_allowed"]}, sort_keys=True))
    return 0 if payload["promotion_allowed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
