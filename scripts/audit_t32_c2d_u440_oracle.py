"""Audit the frozen C2d U440 seed-slate result before a C3 study may register.

This is deliberately an *auditor*, not another selector.  It recomputes the
four-seed headroom statistic from the immutable U440 row results and binds it
to the pre-outcome C2d v2 preregistration and U440 JobManifest.  A pass grants
only registration of a separately versioned C3 data/evidence study; it never
authorizes direct training, C4, C5, validation64, or blind128.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
PREREGISTRATION = PLAN / "T32_C2D_RACING_ORACLE_PREREGISTRATION_V2_2026-07-11.json"
SUMMARY_SCHEMA = "md_qd_swarm_t32_c2d_u440_seed_slate_summary_v1"
MANIFEST_SCHEMA = "md_qd_swarm_t32_c2d_u440_manifest_v1"
GATE_SCHEMA = "md_qd_swarm_t32_c2d_u440_oracle_gate_v1"


def _resolve(path_text: str) -> Path:
    path = Path(path_text)
    return (ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _payload_hash_is_valid(payload: dict[str, Any]) -> bool:
    copy = dict(payload)
    declared = str(copy.pop("payload_sha256", "") or "")
    return bool(declared) and declared == _canonical_sha256(copy)


def _as_float(value: Any, *, label: str, errors: list[str]) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        errors.append(f"{label} is not numeric")
        return None
    if not math.isfinite(parsed):
        errors.append(f"{label} is not finite")
        return None
    return parsed


def _manifest_rows(manifest: dict[str, Any], errors: list[str]) -> dict[tuple[str, str], dict[str, Any]]:
    jobs = list(manifest.get("jobs") or [])
    if len(jobs) != 4:
        errors.append(f"C2d U440 manifest must contain exactly four jobs, got {len(jobs)}")
    expected: dict[tuple[str, str], dict[str, Any]] = {}
    seen_seeds: set[int] = set()
    for job in jobs:
        if not isinstance(job, dict):
            errors.append("C2d U440 manifest contains a non-object job")
            continue
        job_id = str(job.get("job_id", "") or "")
        try:
            seed = int(job.get("seed"))
        except (TypeError, ValueError):
            errors.append(f"C2d U440 job {job_id or '<missing>'} has no valid seed")
            continue
        if not job_id:
            errors.append("C2d U440 manifest job lacks job_id")
            continue
        if seed in seen_seeds:
            errors.append(f"C2d U440 manifest repeats seed {seed}")
        seen_seeds.add(seed)
        actions = list(job.get("actions") or [])
        if len(actions) != 4:
            errors.append(f"C2d U440 job {job_id} must contain exactly four actions")
        roles = {str(action.get("role", "") or "") for action in actions if isinstance(action, dict)}
        if roles != {"default_anchor", "top_u220_01", "top_u220_02", "source_diverse_third"}:
            errors.append(f"C2d U440 job {job_id} has an invalid four-action role slate")
        for action in actions:
            if not isinstance(action, dict):
                errors.append(f"C2d U440 job {job_id} contains a non-object action")
                continue
            role = str(action.get("role", "") or "")
            key = (job_id, role)
            if not role or key in expected:
                errors.append(f"C2d U440 manifest has a duplicate/missing action role for {job_id}")
            else:
                expected[key] = {"seed": seed, "action_id": str(action.get("action_id", "") or "")}
    if len(expected) != 16:
        errors.append(f"C2d U440 manifest must define 16 unique action rows, got {len(expected)}")
    return expected


def audit_summary(summary_path: Path) -> tuple[dict[str, Any], list[str], dict[str, Any]]:
    """Return normalized frozen evidence, validation errors, and a compact audit."""

    errors: list[str] = []
    summary: dict[str, Any] = {}
    manifest: dict[str, Any] = {}
    preregistration: dict[str, Any] = {}
    try:
        summary = _read_json(summary_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return {}, [f"cannot read C2d U440 summary: {exc}"], {}
    if str(summary.get("schema", "")) != SUMMARY_SCHEMA:
        errors.append("C2d U440 summary has the wrong schema")

    raw_manifest = str(summary.get("job_manifest", "") or "")
    manifest_path = _resolve(raw_manifest) if raw_manifest else Path()
    if not raw_manifest or not manifest_path.is_file():
        errors.append("C2d U440 summary has no readable bound JobManifest")
    else:
        if str(summary.get("job_manifest_sha256", "")) != _sha256(manifest_path):
            errors.append("C2d U440 summary JobManifest hash mismatch")
        try:
            manifest = _read_json(manifest_path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            errors.append(f"cannot parse C2d U440 JobManifest: {exc}")
    if manifest:
        if str(manifest.get("schema", "")) != MANIFEST_SCHEMA:
            errors.append("C2d U440 JobManifest has the wrong schema")
        if not _payload_hash_is_valid(manifest):
            errors.append("C2d U440 JobManifest payload hash is missing or inconsistent")
        bound_preregistration = dict(manifest.get("preregistration") or {})
        raw_preregistration = str(bound_preregistration.get("path", "") or "")
        preregistration_path = _resolve(raw_preregistration) if raw_preregistration else Path()
        if preregistration_path != PREREGISTRATION.resolve() or not preregistration_path.is_file():
            errors.append("C2d U440 JobManifest is not bound to the current C2d v2 preregistration")
        elif str(bound_preregistration.get("sha256", "")) != _sha256(preregistration_path):
            errors.append("C2d U440 JobManifest preregistration hash mismatch")
        else:
            try:
                preregistration = _read_json(preregistration_path)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                errors.append(f"cannot parse C2d v2 preregistration: {exc}")
        if preregistration:
            if str(preregistration.get("schema", "")) != "md_qd_swarm_t32_c2d_racing_oracle_preregistration_v2":
                errors.append("C2d v2 preregistration has the wrong schema")
            if not _payload_hash_is_valid(preregistration):
                errors.append("C2d v2 preregistration payload hash is missing or inconsistent")
            if str(bound_preregistration.get("payload_sha256", "")) != str(preregistration.get("payload_sha256", "")):
                errors.append("C2d U440 JobManifest preregistration payload mismatch")

    expected = _manifest_rows(manifest, errors) if manifest else {}
    result_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    results = list(summary.get("results") or [])
    if len(results) != 16:
        errors.append(f"C2d U440 summary must include exactly 16 results, got {len(results)}")
    for result in results:
        if not isinstance(result, dict):
            errors.append("C2d U440 summary contains a non-object result")
            continue
        key = (str(result.get("job_id", "") or ""), str(result.get("action_role", "") or ""))
        if not all(key) or key in result_by_key:
            errors.append("C2d U440 summary has duplicate/missing job/action result keys")
            continue
        result_by_key[key] = result
        if result.get("execution_ok") is not True:
            errors.append(f"C2d U440 result {key[0]}:{key[1]} is not execution_ok")
        if expected and key not in expected:
            errors.append(f"C2d U440 result {key[0]}:{key[1]} is absent from the frozen JobManifest")
        elif expected:
            if int(result.get("seed", -1)) != int(expected[key]["seed"]):
                errors.append(f"C2d U440 result {key[0]}:{key[1]} seed mismatch")
            if str(result.get("forced_action_id", "") or "") != expected[key]["action_id"]:
                errors.append(f"C2d U440 result {key[0]}:{key[1]} forced-action mismatch")
        checks = dict(result.get("activation_checks") or {})
        if checks.get("visual_integrity") is not True or checks.get("external_contact") is not True:
            errors.append(f"C2d U440 result {key[0]}:{key[1]} fails visual/contact safety activation")
        if str(result.get("visual_integrity_gate_status", "")) != "pass_visual_integrity":
            errors.append(f"C2d U440 result {key[0]}:{key[1]} lacks a passing visual-integrity gate")
        external_contact = _as_float(result.get("external_collider_max_force_n"), label=f"C2d U440 {key[0]}:{key[1]} contact force", errors=errors)
        if external_contact is not None and external_contact > float(dict(manifest.get("gate") or {}).get("external_collider_max_force_n", 0.2)):
            errors.append(f"C2d U440 result {key[0]}:{key[1]} exceeds contact-force gate")

    if expected and set(result_by_key) != set(expected):
        errors.append("C2d U440 summary result keys do not exactly match the frozen 16-row slate")

    seed_evidence: list[dict[str, Any]] = []
    if expected and result_by_key:
        jobs = list(manifest.get("jobs") or [])
        for job in jobs:
            job_id = str(job.get("job_id", "") or "")
            seed = int(job.get("seed"))
            default = result_by_key.get((job_id, "default_anchor"), {})
            default_u440 = _as_float(
                dict(default.get("quality_telemetry") or {}).get("confirmed_by_budget", {}).get("U440"),
                label=f"C2d U440 {job_id} default U440",
                errors=errors,
            )
            deltas: list[float] = []
            for role in ("top_u220_01", "top_u220_02", "source_diverse_third"):
                result = result_by_key.get((job_id, role), {})
                value = _as_float(
                    dict(result.get("quality_telemetry") or {}).get("confirmed_by_budget", {}).get("U440"),
                    label=f"C2d U440 {job_id}:{role} U440",
                    errors=errors,
                )
                if value is not None and default_u440 is not None:
                    deltas.append(value - default_u440)
            if default_u440 is not None and len(deltas) == 3:
                seed_evidence.append(
                    {
                        "seed": seed,
                        "job_id": job_id,
                        "default_u440": default_u440,
                        "nondefault_delta_u440": deltas,
                        "best_delta_u440": max(deltas),
                        "positive": max(deltas) > 0.0,
                        "safety_pass": all(
                            bool(dict(result_by_key[(job_id, role)].get("activation_checks") or {}).get("visual_integrity"))
                            and bool(dict(result_by_key[(job_id, role)].get("activation_checks") or {}).get("external_contact"))
                            for role in ("default_anchor", "top_u220_01", "top_u220_02", "source_diverse_third")
                        ),
                    }
                )

    gate = dict(manifest.get("gate") or {})
    required_positive = int(gate.get("required_positive_seed_count", -1)) if gate else -1
    min_median = _as_float(gate.get("minimum_median_best_delta_u440"), label="C2d U440 minimum median delta", errors=errors) if gate else None
    positives = sum(bool(item["positive"]) for item in seed_evidence)
    bests = [float(item["best_delta_u440"]) for item in seed_evidence]
    median_best = statistics.median(bests) if len(bests) == 4 else None
    safety = bool(seed_evidence) and len(seed_evidence) == 4 and all(bool(item["safety_pass"]) for item in seed_evidence)

    if summary.get("execution_failure") is not False:
        errors.append("C2d U440 summary reports execution failure")
    if summary.get("futility_stop") is not False:
        errors.append("C2d U440 summary reports futility stop")
    if int(summary.get("complete_seed_count", -1)) != 4:
        errors.append("C2d U440 summary does not contain four complete seed slates")
    if int(summary.get("positive_seed_count", -1)) != positives:
        errors.append("C2d U440 summary positive-seed count disagrees with recomputed result")
    if int(summary.get("required_positive_seed_count", -1)) != required_positive:
        errors.append("C2d U440 summary required-positive count disagrees with frozen manifest")
    if summary.get("safety_pass") is not safety:
        errors.append("C2d U440 summary safety status disagrees with recomputed result")
    if median_best is None or _as_float(summary.get("median_best_delta_u440"), label="C2d U440 summary median delta", errors=errors) != median_best:
        errors.append("C2d U440 summary median delta disagrees with recomputed result")

    pass_by_recomputation = (
        not errors
        and len(seed_evidence) == 4
        and positives >= required_positive
        and median_best is not None
        and min_median is not None
        and median_best >= min_median
        and safety
    )
    if pass_by_recomputation:
        if str(summary.get("gate_status", "")) != "pass_c2d_forced_oracle_headroom":
            errors.append("C2d U440 recomputed pass disagrees with the runner gate status")
        if summary.get("c3_training_permission") is not True:
            errors.append("C2d U440 recomputed pass lacks C3 study permission")
    elif str(summary.get("gate_status", "")) == "pass_c2d_forced_oracle_headroom":
        errors.append("C2d U440 runner reports a pass that the independent auditor cannot reproduce")

    audit = {
        "complete_seed_count": len(seed_evidence),
        "positive_seed_count": positives,
        "required_positive_seed_count": required_positive,
        "median_best_delta_u440": median_best,
        "minimum_median_best_delta_u440": min_median,
        "safety_pass": safety,
        "seed_evidence": seed_evidence,
        "recomputed_pass": pass_by_recomputation and not errors,
    }
    bindings = {
        "summary": summary_path,
        "manifest": manifest_path if manifest else None,
        "preregistration": PREREGISTRATION if preregistration else None,
        "summary_payload": summary,
        "manifest_payload": manifest,
        "preregistration_payload": preregistration,
    }
    return bindings, sorted(set(errors)), audit


def build_gate(summary_path: Path) -> dict[str, Any]:
    bindings, errors, audit = audit_summary(summary_path)
    summary = dict(bindings.get("summary_payload") or {})
    manifest_path = bindings.get("manifest")
    preregistration_path = bindings.get("preregistration")
    permission = not errors and bool(audit.get("recomputed_pass"))
    return {
        "schema": GATE_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "confirmatory",
        "study": "C2d_fresh_train_innerdev_racing_forced_oracle",
        "gate_status": "pass_c2d_forced_oracle_headroom" if permission else "fail_c2d_forced_oracle_headroom",
        "c3_study_registration_permission": permission,
        "c3_training_permission": False,
        "c4_training_permission": False,
        "c5_archive_permission": False,
        "validation64_permission": False,
        "blind128_permission": False,
        "unlocks": "C3_RETURN_SUPERVISED_STUDY_REGISTRATION_ONLY" if permission else None,
        "summary": str(summary_path),
        "summary_sha256": _sha256(summary_path) if summary_path.is_file() else "",
        "job_manifest": str(manifest_path) if isinstance(manifest_path, Path) else "",
        "job_manifest_sha256": _sha256(manifest_path) if isinstance(manifest_path, Path) and manifest_path.is_file() else "",
        "job_manifest_payload_sha256": str(dict(bindings.get("manifest_payload") or {}).get("payload_sha256", "")),
        "preregistration": str(preregistration_path) if isinstance(preregistration_path, Path) else "",
        "preregistration_sha256": _sha256(preregistration_path) if isinstance(preregistration_path, Path) and preregistration_path.is_file() else "",
        "preregistration_payload_sha256": str(dict(bindings.get("preregistration_payload") or {}).get("payload_sha256", "")),
        "runner_gate_status": str(summary.get("gate_status", "")),
        "audit": audit,
        "validation_errors": errors,
        "claim_boundary": [
            "A pass proves only bounded fresh train-innerdev CandidateSet headroom under the frozen C2d U440 slate.",
            "It permits registration of a separately versioned C3 return-supervised data/evidence study, not direct training.",
            "It is not learned RL, QD closure, a main-table result, validation64, blind128, or QD+RL synergy evidence.",
        ],
    }


def validate_gate(path: Path) -> list[str]:
    errors: list[str] = []
    try:
        gate = _read_json(path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return [f"cannot parse C2d U440 oracle gate: {exc}"]
    if str(gate.get("schema", "")) != GATE_SCHEMA:
        errors.append("C2d U440 oracle gate has the wrong schema")
    if str(gate.get("mode", "")) != "confirmatory":
        errors.append("C2d U440 oracle gate is not confirmatory")
    if (
        str(gate.get("gate_status", "")) != "pass_c2d_forced_oracle_headroom"
        or gate.get("c3_study_registration_permission") is not True
        or gate.get("c3_training_permission") is not False
        or gate.get("unlocks") != "C3_RETURN_SUPERVISED_STUDY_REGISTRATION_ONLY"
    ):
        errors.append("C2d U440 oracle gate has not authorized only C3 study registration")
    summary_path = _resolve(str(gate.get("summary", "") or ""))
    if not summary_path.is_file() or str(gate.get("summary_sha256", "")) != _sha256(summary_path):
        errors.append("C2d U440 oracle gate summary binding is missing or stale")
        return sorted(set(errors))
    rebuilt = build_gate(summary_path)
    for field in (
        "gate_status",
        "c3_study_registration_permission",
        "c3_training_permission",
        "unlocks",
        "summary_sha256",
        "job_manifest_sha256",
        "job_manifest_payload_sha256",
        "preregistration_sha256",
        "preregistration_payload_sha256",
    ):
        if gate.get(field) != rebuilt.get(field):
            errors.append(f"C2d U440 oracle gate {field} disagrees with a fresh audit")
    if list(gate.get("validation_errors") or []):
        errors.append("C2d U440 oracle gate contains validation errors")
    return sorted(set(errors))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    audit = sub.add_parser("audit", help="write the independent C2d U440 authorization gate")
    audit.add_argument("--summary", required=True)
    audit.add_argument("--output", required=True)
    validate = sub.add_parser("validate", help="fail closed unless a C2d authorization gate remains current")
    validate.add_argument("--c2d-u440-oracle-gate", required=True)
    args = parser.parse_args()
    if args.command == "audit":
        summary_path = _resolve(args.summary)
        gate = build_gate(summary_path)
        output = _resolve(args.output)
        _write_json(output, gate)
        print(json.dumps({"gate_status": gate["gate_status"], "c3_study_registration_permission": gate["c3_study_registration_permission"], "error_count": len(gate["validation_errors"])}))
        return 0 if gate["c3_study_registration_permission"] else 1
    path = _resolve(args.c2d_u440_oracle_gate)
    errors = validate_gate(path)
    print(json.dumps({"c2d_u440_oracle_gate": str(path), "valid": not errors, "errors": errors}, sort_keys=True))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
