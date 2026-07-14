"""Build/validate a resume-only manifest for interrupted C2d U220 execution."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RACE_VALIDATOR = ROOT / "scripts" / "build_t32_c2d_race_manifest.py"
REPAIR_ROW_RUNNER = ROOT / "scripts" / "run_t32_c2d_race_visual_repair_live.py"
RESUME_RUNNER = ROOT / "scripts" / "run_t32_c2d_u220_resume_parallel.py"
SCHEMA = "md_qd_swarm_t32_c2d_u220_resume_manifest_v1"


class ContractError(ValueError):
    pass


def read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ContractError(f"JSON root must be an object: {path}")
    return value


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    ).hexdigest()


def tasks(race: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "task_index": task_index,
            "job_index": job_index,
            "job_id": str(job["job_id"]),
            "seed": int(job["seed"]),
            "action_role": str(action["role"]),
            "timeout_sec": int(job["evaluation"]["row_timeout_sec"]),
        }
        for task_index, (job_index, job, action) in enumerate(
            (ji, job, action)
            for ji, job in enumerate(race["jobs"])
            for action in job["actions"]
        )
    ]


def latest_success(runs_root: Path, task: dict[str, Any]) -> Path | None:
    parent = runs_root / "rows" / task["job_id"] / task["action_role"]
    candidates = sorted(parent.glob("attempt_*/c2d_race_live_result.json"))
    valid: list[Path] = []
    for path in candidates:
        row = read(path)
        if (
            row.get("execution_ok") is True
            and int(row.get("seed", -1)) == int(task["seed"])
            and str(row.get("action_role")) == str(task["action_role"])
            and row.get("visual_integrity_gate_status") == "pass_visual_integrity"
            and float(row.get("external_collider_max_force_n") or 0.0) <= 0.2
        ):
            valid.append(path)
    return valid[-1] if valid else None


def validate_race(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [sys.executable, str(RACE_VALIDATOR), "validate", "--job-manifest", str(path)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=180,
    )
    if result.returncode:
        raise ContractError("frozen C2d race manifest validation failed: " + result.stdout + result.stderr)
    return read(path)


def build(race_path: Path, runs_root: Path) -> dict[str, Any]:
    race_path = race_path.resolve(); runs_root = runs_root.resolve()
    race = validate_race(race_path)
    all_tasks = tasks(race)
    if len(all_tasks) != 28:
        raise ContractError("C2d resume expects exactly 28 frozen tasks")
    completed = []
    pending = []
    for task in all_tasks:
        success = latest_success(runs_root, task)
        if success is None:
            pending.append(task)
        else:
            completed.append({**task, "result_path": str(success), "result_sha256": sha(success)})
    if not completed:
        raise ContractError("resume manifest requires at least one completed row")
    if not pending:
        raise ContractError("all rows already passed; resume is unnecessary")
    payload = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "frozen_race_manifest": {
            "path": str(race_path),
            "sha256": sha(race_path),
            "payload_sha256": str(race["payload_sha256"]),
        },
        "source_runs_root": str(runs_root),
        "completed_success_rows": completed,
        "pending_repair_rows": pending,
        "expected_total_rows": 28,
        "completed_success_count": len(completed),
        "pending_repair_count": len(pending),
        "runtime": {
            "repair_row_runner": {"path": str(REPAIR_ROW_RUNNER), "sha256": sha(REPAIR_ROW_RUNNER)},
            "resume_parallel_runner": {"path": str(RESUME_RUNNER), "sha256": sha(RESUME_RUNNER)},
            "maximum_parallel": 4,
            "maximum_retries_per_row": 1,
        },
        "repair_boundary": {
            "execution_only": True,
            "scientific_manifest_unchanged": True,
            "candidate_seed_horizon_unchanged": True,
            "visual_clearance_m": 0.75,
            "external_contact_threshold_n": 0.2,
            "reason": "v1 pre-render guard recorded a possibly violating state as last accepted; v3 updates last accepted only after the visual check",
        },
        "permissions": {"u220_resume": True, "u440_confirm": False, "training": False, "validation64": False, "blind128": False},
    }
    payload["payload_sha256"] = canonical(payload)
    return payload


def validate(path: Path) -> list[str]:
    errors: list[str] = []
    try:
        payload = read(path)
        if payload.get("schema") != SCHEMA: errors.append("wrong schema")
        copy = dict(payload); stored = str(copy.pop("payload_sha256", ""))
        if stored != canonical(copy): errors.append("payload sha mismatch")
        if int(payload.get("expected_total_rows", 0)) != 28: errors.append("expected_total_rows must be 28")
        if int(payload.get("completed_success_count", -1)) + int(payload.get("pending_repair_count", -1)) != 28:
            errors.append("completed+pending cardinality mismatch")
        race = dict(payload.get("frozen_race_manifest") or {}); race_path = Path(str(race.get("path") or "missing")).resolve()
        if not race_path.is_file() or race.get("sha256") != sha(race_path): errors.append("stale frozen race manifest")
        for row in payload.get("completed_success_rows") or []:
            result = Path(str(row.get("result_path") or "missing")).resolve()
            if not result.is_file() or row.get("result_sha256") != sha(result): errors.append("stale completed result")
        for key, expected in (("repair_row_runner", REPAIR_ROW_RUNNER), ("resume_parallel_runner", RESUME_RUNNER)):
            binding = dict(payload.get("runtime", {}).get(key) or {})
            if Path(str(binding.get("path") or "missing")).resolve() != expected.resolve() or binding.get("sha256") != sha(expected):
                errors.append(f"stale {key}")
    except Exception as exc:
        errors.append(str(exc))
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__); sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build"); b.add_argument("--race-manifest", required=True); b.add_argument("--runs-root", required=True); b.add_argument("--output", required=True)
    v = sub.add_parser("validate"); v.add_argument("--job-manifest", required=True)
    args = parser.parse_args()
    try:
        if args.command == "build":
            output = Path(args.output).resolve()
            if output.exists(): raise ContractError("refusing to overwrite resume manifest")
            payload = build(Path(args.race_manifest), Path(args.runs_root))
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(json.dumps({"status": "pass_c2d_u220_resume_manifest", "completed": payload["completed_success_count"], "pending": payload["pending_repair_count"], "path": str(output)}, sort_keys=True))
            return 0
        errors = validate(Path(args.job_manifest).resolve())
        print(json.dumps({"status": "pass" if not errors else "fail", "errors": errors}, sort_keys=True))
        return 0 if not errors else 1
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        print(f"[c2d-u220-resume] ERROR: {exc}", file=sys.stderr); return 2


if __name__ == "__main__":
    raise SystemExit(main())
