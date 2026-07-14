"""Rebind C2b-v3 to a longer execution timeout without changing science."""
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
PARENT_BUILDER = ROOT / "scripts" / "build_t32_c2b_v3_slate_job_manifest.py"
LIVE_RUNNER = ROOT / "scripts" / "run_t32_c2b_v4_timeout_slate_oracle_live.py"
PARALLEL_RUNNER = ROOT / "scripts" / "run_t32_c2b_v4_timeout_slate_oracle_parallel.py"
AUDITOR = ROOT / "scripts" / "audit_t32_c2b_v4_timeout_slate_oracle.py"
SCHEMA = "md_qd_swarm_t32_c2b_v4_timeout_slate_job_manifest_v1"


def read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def validate_parent(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [sys.executable, str(PARENT_BUILDER), "validate", "--job-manifest", str(path), "--quiet"],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    if result.returncode:
        raise ValueError("parent C2b-v3 manifest validation failed: " + result.stderr.strip())
    return read(path)


def validate_parent_fast(path: Path) -> dict[str, Any]:
    """Verify the immutable v3 payload without recursively rebuilding overlays."""

    parent = read(path)
    if parent.get("schema") != "md_qd_swarm_t32_c2b_v3_slate_job_manifest_v1":
        raise ValueError("parent is not a C2b-v3 manifest")
    unsigned = dict(parent)
    stored = str(unsigned.pop("payload_sha256", ""))
    if stored != canonical(unsigned):
        raise ValueError("parent C2b-v3 payload hash mismatch")
    if len(list(parent.get("jobs") or [])) != 8:
        raise ValueError("parent C2b-v3 manifest must contain eight jobs")
    return parent


def rebind(
    parent_path: Path,
    output_root: Path,
    row_timeout_sec: int,
    *,
    deep_parent_validation: bool,
) -> dict[str, Any]:
    if row_timeout_sec < 2400:
        raise ValueError("v4 timeout may not be lower than the frozen v3 timeout")
    parent = validate_parent(parent_path) if deep_parent_validation else validate_parent_fast(parent_path)
    jobs: list[dict[str, Any]] = []
    old_timeouts: set[int] = set()
    for raw in list(parent.get("jobs") or []):
        job = json.loads(json.dumps(raw))
        old_episode = int(job["episode_input"]["row_timeout_sec"])
        old_oracle = int(job["oracle_evaluation"]["row_timeout_sec"])
        if old_episode != old_oracle or old_episode != 2400:
            raise ValueError("parent C2b-v3 row timeout is not the expected 2400 s")
        old_timeouts.add(old_episode)
        job["episode_input"]["row_timeout_sec"] = int(row_timeout_sec)
        job["oracle_evaluation"]["row_timeout_sec"] = int(row_timeout_sec)
        job["timeout_execution_amendment"] = {
            "parent_row_timeout_sec": old_episode,
            "row_timeout_sec": int(row_timeout_sec),
            "reason": "four-way U440 execution reached the old 2400 s boundary before a result artifact was written",
            "scientific_parameters_changed": False,
            "outcomes_inspected_before_amendment": False,
        }
        jobs.append(job)
    execution_code = {
        "builder": {"path": str(Path(__file__).resolve()), "sha256": sha(Path(__file__).resolve())},
        "live_runner": {"path": str(LIVE_RUNNER), "sha256": sha(LIVE_RUNNER)},
        "parallel_runner": {"path": str(PARALLEL_RUNNER), "sha256": sha(PARALLEL_RUNNER)},
        "auditor": {"path": str(AUDITOR), "sha256": sha(AUDITOR)},
        "parent_builder": {"path": str(PARENT_BUILDER), "sha256": sha(PARENT_BUILDER)},
    }
    payload: dict[str, Any] = {
        **{
            key: value
            for key, value in parent.items()
            if key
            not in {
                "schema",
                "created_utc",
                "study_id",
                "jobs",
                "execution_code",
                "output_root",
                "payload_sha256",
            }
        },
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "study_id": str(parent.get("study_id")) + f"_timeout{row_timeout_sec}_execution_amendment",
        "parent_c2b_v3_manifest": {
            "path": str(parent_path),
            "sha256": sha(parent_path),
            "payload_sha256": parent["payload_sha256"],
        },
        "timeout_execution_amendment": {
            "parent_row_timeout_sec": next(iter(old_timeouts)),
            "row_timeout_sec": int(row_timeout_sec),
            "maximum_retries_per_row": 1,
            "scientific_parameters_changed": False,
            "outcomes_inspected_before_amendment": False,
            "unchanged": [
                "scenario_cells",
                "seeds",
                "forced_action_slate",
                "U24_decision",
                "U440_outcome_horizon",
                "0.75m_visual_gate",
                "0.02m_visual_guard_buffer",
                "0.20N_external_contact_gate",
            ],
        },
        "execution_code": execution_code,
        "output_root": str(output_root.resolve()),
        "jobs": jobs,
        "training_permission": False,
        "formal_qd_score_allowed": False,
        "paper_main_table_permission": False,
        "claim_boundary": "Execution-timeout amendment only; no scientific outcome, seed, slate, timing, horizon or threshold changes.",
    }
    payload["payload_sha256"] = canonical(payload)
    return payload


def validate(path: Path, *, deep: bool = False) -> dict[str, Any]:
    payload = read(path)
    if payload.get("schema") != SCHEMA:
        raise ValueError("wrong C2b-v4 timeout manifest schema")
    unsigned = dict(payload)
    stored = str(unsigned.pop("payload_sha256", ""))
    if stored != canonical(unsigned):
        raise ValueError("C2b-v4 timeout payload hash mismatch")
    binding = dict(payload.get("parent_c2b_v3_manifest") or {})
    parent_path = Path(str(binding.get("path") or "")).resolve()
    if not parent_path.is_file() or sha(parent_path) != str(binding.get("sha256") or ""):
        raise ValueError("parent C2b-v3 manifest is absent or stale")
    amendment = dict(payload.get("timeout_execution_amendment") or {})
    rebuilt = rebind(
        parent_path,
        Path(str(payload["output_root"])),
        int(amendment["row_timeout_sec"]),
        deep_parent_validation=deep,
    )
    if rebuilt["jobs"] != payload.get("jobs") or rebuilt["execution_code"] != payload.get("execution_code"):
        raise ValueError("C2b-v4 deterministic timeout binding is stale")
    if payload.get("training_permission") is not False or len(list(payload.get("jobs") or [])) != 8:
        raise ValueError("C2b-v4 scope or job count changed")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--parent-job-manifest", required=True)
    build.add_argument("--output-root", required=True)
    build.add_argument("--row-timeout-sec", type=int, default=7200)
    build.add_argument("--output", required=True)
    check = sub.add_parser("validate")
    check.add_argument("--job-manifest", required=True)
    check.add_argument("--quiet", action="store_true")
    check.add_argument("--deep", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "build":
            payload = rebind(
                Path(args.parent_job_manifest).resolve(),
                Path(args.output_root).resolve(),
                int(args.row_timeout_sec),
                deep_parent_validation=True,
            )
            dump(Path(args.output).resolve(), payload)
            print(json.dumps({"status": "written", "payload_sha256": payload["payload_sha256"], "job_count": len(payload["jobs"])}, sort_keys=True))
        else:
            payload = validate(Path(args.job_manifest).resolve(), deep=bool(args.deep))
            if not args.quiet:
                print(json.dumps({"status": "valid", "payload_sha256": payload["payload_sha256"], "job_count": len(payload["jobs"])}, sort_keys=True))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"[c2b-v4-timeout-builder] ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
