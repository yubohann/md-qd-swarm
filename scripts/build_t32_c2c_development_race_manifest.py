"""Build/validate the C2c U220 development-race manifest from live CandidateSets."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
PREREG = PLAN / "T32_C2C_VALUE_STUDY_PREREGISTRATION_2026-07-11.json"
OVERLAY_VALIDATOR = ROOT / "scripts" / "build_t32_c2c_actoroff_overlay.py"
RACE_RUNNER = ROOT / "scripts" / "run_t32_c2c_value_race_live.py"
PARALLEL_RUNNER = ROOT / "scripts" / "run_t32_c2c_value_race_parallel.py"
SCHEMA = "md_qd_swarm_t32_c2c_development_race_manifest_v1"
DEFAULT_ACTOROFF_ROOT = ROOT / "paper_notes" / "t32_c2c_actoroff_g0t1_groupa_9264_9267_20260711"
DEFAULT_OVERLAY = DEFAULT_ACTOROFF_ROOT / "c2c_actoroff_execution_overlay.json"
DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / "t32_c2c_development_race_u220_9264_9265_20260711"
DEFAULT_OUTPUT = DEFAULT_OUTPUT_DIR / "c2c_development_race_manifest.json"


class ContractError(ValueError):
    pass


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ContractError(f"JSON root is not an object: {path}")
    return value


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


def _validate_overlay(path: Path) -> dict[str, Any]:
    result = subprocess.run([sys.executable, str(OVERLAY_VALIDATOR), "validate", "--job-manifest", str(path)], cwd=ROOT, text=True, capture_output=True, timeout=180)
    if result.returncode:
        raise ContractError("C2c actor-off overlay validation failed: " + result.stderr.strip())
    return json.loads(result.stdout)


def _report(gate: dict[str, Any], *, update: int = 24) -> dict[str, Any]:
    rows = []
    for value in list(gate.get("candidate_action_decision_reports") or []):
        row = dict(value)
        context = str(row.get("t32_candidate_action_decision_context", row.get("decision_context", "")))
        observed = row.get("t32_candidate_action_decision_policy_update_index", row.get("decision_update_index"))
        if context == "runtime_retask" and int(observed if observed is not None else -1) == update:
            rows.append(row)
    if len(rows) != 1:
        raise ContractError(f"expected one runtime_retask U{update} CandidateSet, found {len(rows)}")
    return rows[0]


def _features(candidate: dict[str, Any]) -> list[float]:
    values = candidate.get("features", candidate.get("candidate_feature"))
    if not isinstance(values, list) or len(values) != 106:
        raise ContractError(f"{candidate.get('action_id')}: expected 106 public candidate features")
    result = [float(value) for value in values]
    if not all(math.isfinite(value) for value in result):
        raise ContractError(f"{candidate.get('action_id')}: non-finite candidate features")
    return result


def _sources(candidate: dict[str, Any]) -> tuple[str, ...]:
    return tuple(sorted({str(v) for v in candidate.get("candidate_sources") or [] if str(v)}))


def _distance(left: list[float], right: list[float]) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right)) / max(1, len(left)))


def _select(report: dict[str, Any], count: int) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    candidates = [dict(value) for value in list(report.get("candidate_actions") or [])]
    by_id = {str(value.get("action_id") or ""): value for value in candidates}
    if len(by_id) != len(candidates) or "" in by_id:
        raise ContractError("CandidateSet action IDs are missing or duplicated")
    default_id = str(report.get("heuristic_default_action_id") or "")
    if default_id not in by_id:
        raise ContractError("heuristic default is absent from CandidateSet")
    default = by_id[default_id]
    default_features = _features(default)
    remaining = [value for key, value in by_id.items() if key != default_id]
    selected: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []
    used_signatures: set[tuple[str, ...]] = set()
    used_types: set[str] = set()
    while remaining and len(selected) < count:
        scored: list[tuple[tuple[float, float, float, str], dict[str, Any], dict[str, Any]]] = []
        for candidate in remaining:
            feat = _features(candidate)
            signature = _sources(candidate)
            anchors = [default_features, *[_features(value) for value in selected]]
            min_distance = min(_distance(feat, anchor) for anchor in anchors)
            new_sources = len(set(signature) - {source for sig in used_signatures for source in sig})
            signature_novel = 1.0 if signature not in used_signatures else 0.0
            type_novel = 1.0 if str(candidate.get("action_type") or "") not in used_types else 0.0
            # candidate_rank and all F9 labels are deliberately absent.
            key = (float(new_sources) + signature_novel, type_novel, min_distance, str(candidate["action_id"]))
            scored.append((key, candidate, {"action_id": candidate["action_id"], "new_source_count": new_sources, "source_signature_novel": bool(signature_novel), "action_type_novel": bool(type_novel), "min_public_feature_distance": min_distance}))
        scored.sort(key=lambda item: (-item[0][0], -item[0][1], -item[0][2], item[0][3]))
        _, chosen, reason = scored[0]
        selected.append(chosen); trace.append(reason); remaining.remove(chosen)
        used_signatures.add(_sources(chosen)); used_types.add(str(chosen.get("action_type") or ""))
    if len(selected) != count:
        raise ContractError(f"only {len(selected)} candidates available for requested {count}")
    return default, selected, trace


def build(overlay_path: Path, actoroff_root: Path) -> dict[str, Any]:
    prereg = _read(PREREG); overlay = _validate_overlay(overlay_path)
    expected_seeds = [int(v) for v in dict(prereg["seed_allocation"]).get("fresh_development_race") or []]
    if expected_seeds != [2026079264, 2026079265]:
        raise ContractError("development seed allocation changed")
    base_path = Path(str(overlay["base_actoroff_job_manifest"]["path"])).resolve(); base = _read(base_path)
    if not set(expected_seeds).issubset({int(v) for v in base["train_side"]["seeds"]}):
        raise ContractError("actor-off overlay does not include all development seeds")
    race = dict(prereg["development_race"]); count = int(race["nondefault_actions_per_seed"])
    jobs: list[dict[str, Any]] = []
    for seed in expected_seeds:
        row_dir = actoroff_root / "rows" / f"seed_{seed}"
        result_path = row_dir / "c2c_actoroff_row_result.json"; gate_path = row_dir / "gate_decision.json"; plan_path = row_dir / "c2b_v2_actoroff_row_plan.json"
        for path in (result_path, gate_path, plan_path):
            if not path.is_file(): raise ContractError(f"missing actor-off artifact: {path}")
        result = _read(result_path)
        if result.get("execution_ok") is not True or result.get("video_export_allowed") is not True or result.get("external_contact_gate_pass") is not True:
            raise ContractError(f"seed {seed}: actor-off visual/execution gate did not pass")
        gate = _read(gate_path); report = _report(gate); default, selected, trace = _select(report, count)
        actions = []
        for role, candidate in [("default_anchor", default), *[(f"race_{index:02d}", value) for index, value in enumerate(selected, 1)]]:
            actions.append({
                "role": role,
                "action_id": str(candidate["action_id"]),
                "action_type": str(candidate.get("action_type") or ""),
                "candidate_sources": list(_sources(candidate)),
                "public_candidate_features": _features(candidate),
                "candidate_rank_ignored": dict(candidate.get("metadata") or {}).get("candidate_rank", candidate.get("candidate_rank")),
                "f9_proxy_role_ignored": dict(candidate.get("metadata") or {}).get("f9_ambiguity_pair_role"),
            })
        plan = _read(plan_path)
        jobs.append({
            "job_id": f"c2c_dev_g0t1_seed_{seed}", "seed": seed, "scenario_cell_id": "G0T1",
            "decision_context": "runtime_retask", "decision_update_index": 24,
            "episode_input": {"command": list(plan["command"]), "public_manifest": plan["public_manifest"], "hidden_manifest": plan["hidden_manifest_evaluator_only"], "source_plan": str(plan_path), "source_plan_sha256": _sha(plan_path)},
            "replay_binding": {"candidate_set_hash": str(report["candidate_set_hash"]), "public_state_hash": str(report["public_state_hash"]), "decision_time_s": float(report.get("t32_candidate_action_decision_time_s", 9.6))},
            "actions": actions, "selection_trace_without_rank_or_f9": trace,
            "evaluation": {"policy_updates": 220, "primary_outcome": "confirmed_by_budget.U220", "early_stop_disabled": True, "row_timeout_sec": 4200},
        })
    payload: dict[str, Any] = {
        "schema": SCHEMA, "created_utc": datetime.now(timezone.utc).isoformat(), "study_id": prereg["study_id"],
        "preregistration": {"path": str(PREREG), "sha256": _sha(PREREG), "payload_sha256": prereg["payload_sha256"]},
        "actoroff_overlay": {"path": str(overlay_path), "sha256": _sha(overlay_path), "payload_sha256": overlay["payload_sha256"]},
        "jobs": jobs, "expected_action_rows": len(jobs) * (count + 1),
        "runtime": {"race_runner": {"path": str(RACE_RUNNER), "sha256": _sha(RACE_RUNNER)}, "parallel_runner": {"path": str(PARALLEL_RUNNER), "sha256": _sha(PARALLEL_RUNNER)}, "maximum_parallel": 4, "maximum_retries_per_row": 1},
        "permissions": {"development_racing": True, "confirmation_live": False, "training": False, "validation64": False, "blind128": False},
        "claim_boundary": "U220 train-innerdev value-data collection only; selection is diversity exploration, not a value or RL claim.",
    }
    payload["payload_sha256"] = _canonical_sha(payload)
    return payload


def validate(path: Path) -> list[str]:
    errors: list[str] = []
    try: payload = _read(path)
    except Exception as exc: return [str(exc)]
    if payload.get("schema") != SCHEMA: errors.append("wrong schema")
    copy = dict(payload); stored = str(copy.pop("payload_sha256", ""))
    if stored != _canonical_sha(copy): errors.append("payload sha mismatch")
    if int(payload.get("expected_action_rows", 0)) != 14: errors.append("development race must contain exactly 14 action rows")
    for job in payload.get("jobs") or []:
        if len(job.get("actions") or []) != 7: errors.append(f"{job.get('job_id')}: wrong action count")
        ids = [str(value.get("action_id") or "") for value in job.get("actions") or []]
        if len(set(ids)) != 7 or "" in ids: errors.append(f"{job.get('job_id')}: invalid action IDs")
        for action in job.get("actions") or []:
            if len(action.get("public_candidate_features") or []) != 106: errors.append(f"{job.get('job_id')}: invalid feature dimension")
    for name, binding in (("preregistration", payload.get("preregistration")), ("actoroff_overlay", payload.get("actoroff_overlay"))):
        item = dict(binding or {}); p = Path(str(item.get("path") or "")).resolve()
        if not p.is_file() or item.get("sha256") != _sha(p): errors.append(f"stale {name} binding")
    for name, path_required in (("race_runner", RACE_RUNNER), ("parallel_runner", PARALLEL_RUNNER)):
        item = dict(dict(payload.get("runtime") or {}).get(name) or {})
        if not path_required.is_file() or item.get("sha256") != _sha(path_required): errors.append(f"stale {name} binding")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__); sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build"); b.add_argument("--actoroff-overlay", default=str(DEFAULT_OVERLAY)); b.add_argument("--actoroff-root", default=str(DEFAULT_ACTOROFF_ROOT)); b.add_argument("--output", default=str(DEFAULT_OUTPUT))
    v = sub.add_parser("validate"); v.add_argument("--job-manifest", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    try:
        if args.command == "build":
            output = Path(args.output).resolve()
            if output.exists() or (output.parent.exists() and any(output.parent.iterdir())): raise ContractError(f"refusing to reuse output directory: {output.parent}")
            payload = build(Path(args.actoroff_overlay).resolve(), Path(args.actoroff_root).resolve()); output.parent.mkdir(parents=True, exist_ok=False); output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"); print(json.dumps({"status": "pass_c2c_development_race_manifest", "path": str(output), "payload_sha256": payload["payload_sha256"], "action_rows": payload["expected_action_rows"]}, sort_keys=True)); return 0
        errors = validate(Path(args.job_manifest).resolve()); print(json.dumps({"status": "pass" if not errors else "fail", "errors": errors}, sort_keys=True)); return 0 if not errors else 1
    except (ContractError, OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        print(f"[c2c-development-race] ERROR: {exc}", file=sys.stderr); return 2


if __name__ == "__main__":
    raise SystemExit(main())
