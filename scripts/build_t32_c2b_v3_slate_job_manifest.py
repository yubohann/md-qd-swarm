"""Rebind the frozen C2b-v2 slate to the method-neutral visual guard v3 shell."""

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
PARENT_BUILDER = ROOT / "scripts" / "build_t32_c2b_v2_slate_job_manifest.py"
EXTERNAL_RUNNER = ROOT / "scripts" / "run_t32_c2b_v3_external_contact_live.py"
VISUAL_RUNNER = ROOT / "scripts" / "generated" / "run_s4_s5_e8g_live_cf2x_city_policy_visual_safe_v2.py"
LIVE_RUNNER = ROOT / "scripts" / "run_t32_c2b_v3_slate_oracle_live.py"
PARALLEL_RUNNER = ROOT / "scripts" / "run_t32_c2b_v3_slate_oracle_parallel.py"
AUDITOR = ROOT / "scripts" / "audit_t32_c2b_v3_slate_oracle.py"
SCHEMA = "md_qd_swarm_t32_c2b_v3_slate_job_manifest_v1"


def read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")).hexdigest()


def dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def validate_parent(path: Path) -> dict[str, Any]:
    result = subprocess.run([sys.executable, str(PARENT_BUILDER), "validate", "--job-manifest", str(path), "--quiet"], cwd=ROOT, text=True, capture_output=True)
    if result.returncode:
        raise ValueError("parent C2b-v2 manifest validation failed: " + result.stderr.strip())
    return read(path)


def rebind(parent_path: Path, output_root: Path) -> dict[str, Any]:
    parent = validate_parent(parent_path)
    jobs: list[dict[str, Any]] = []
    for raw in list(parent.get("jobs") or []):
        job = json.loads(json.dumps(raw))
        command = [str(value) for value in list(job["episode_input"]["e8g_command"])]
        if len(command) < 2:
            raise ValueError("parent C2b job has no source command")
        command[1] = str(EXTERNAL_RUNNER)
        job["episode_input"]["e8g_command"] = command
        job["episode_input"]["e8g_runner"] = {"path": str(EXTERNAL_RUNNER), "sha256": sha(EXTERNAL_RUNNER)}
        config = dict(job["replay_binding"]["configuration_hash_payload"])
        config["source_command"] = command
        job["replay_binding"]["configuration_hash_payload"] = config
        job["replay_binding"]["configuration_sha256"] = canonical(config)
        job["execution_amendment"] = {
            "parent_job_configuration_sha256": raw["replay_binding"]["configuration_sha256"],
            "visual_gate_threshold_m": 0.75,
            "visual_guard_buffer_m": 0.02,
            "visual_guard_effective_clearance_m": 0.77,
            "external_contact_threshold_n": 0.20,
            "scientific_parameters_changed": False,
        }
        jobs.append(job)
    execution_code = {
        "builder": {"path": str(Path(__file__).resolve()), "sha256": sha(Path(__file__).resolve())},
        "live_runner": {"path": str(LIVE_RUNNER), "sha256": sha(LIVE_RUNNER)},
        "parallel_runner": {"path": str(PARALLEL_RUNNER), "sha256": sha(PARALLEL_RUNNER)},
        "auditor": {"path": str(AUDITOR), "sha256": sha(AUDITOR)},
        "external_contact_visual_runner": {"path": str(EXTERNAL_RUNNER), "sha256": sha(EXTERNAL_RUNNER)},
        "visual_safe_parent": {"path": str(VISUAL_RUNNER), "sha256": sha(VISUAL_RUNNER)},
        "parent_builder": {"path": str(PARENT_BUILDER), "sha256": sha(PARENT_BUILDER)},
    }
    payload: dict[str, Any] = {
        **{key: value for key, value in parent.items() if key not in {"schema", "created_utc", "study_id", "jobs", "execution_code", "output_root", "payload_sha256"}},
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "study_id": str(parent.get("study_id")) + "_visual_guard_v3_execution_amendment",
        "parent_c2b_v2_manifest": {"path": str(parent_path), "sha256": sha(parent_path), "payload_sha256": parent["payload_sha256"]},
        "execution_amendment": {
            "reason": "U440 v2 exposed restore-to-boundary PhysX writeback drift below the unchanged 0.75 m visual gate",
            "visual_gate_threshold_m": 0.75,
            "visual_guard_buffer_m": 0.02,
            "visual_guard_effective_clearance_m": 0.77,
            "external_contact_threshold_n": 0.20,
            "scientific_parameters_changed": False,
            "outcomes_inspected_before_amendment": False,
        },
        "execution_code": execution_code,
        "output_root": str(output_root.resolve()),
        "jobs": jobs,
        "training_permission": False,
        "formal_qd_score_allowed": False,
        "paper_main_table_permission": False,
        "claim_boundary": "Execution-only safety-shell amendment; all scenario, seed, slate, action, decision-time and U440 scientific bindings remain inherited from C2b-v2.",
    }
    payload["payload_sha256"] = canonical(payload)
    return payload


def validate(path: Path) -> dict[str, Any]:
    payload = read(path)
    if payload.get("schema") != SCHEMA:
        raise ValueError("wrong C2b-v3 manifest schema")
    unsigned = dict(payload)
    stored = str(unsigned.pop("payload_sha256", ""))
    if stored != canonical(unsigned):
        raise ValueError("C2b-v3 payload hash mismatch")
    parent_binding = dict(payload["parent_c2b_v2_manifest"])
    parent_path = Path(str(parent_binding["path"])).resolve()
    if not parent_path.is_file() or sha(parent_path) != str(parent_binding["sha256"]):
        raise ValueError("parent C2b-v2 manifest is absent or stale")
    rebuilt = rebind(parent_path, Path(str(payload["output_root"])))
    if rebuilt["jobs"] != payload.get("jobs") or rebuilt["execution_code"] != payload.get("execution_code"):
        raise ValueError("C2b-v3 deterministic execution binding is stale")
    if payload.get("training_permission") is not False or len(list(payload.get("jobs") or [])) != 8:
        raise ValueError("C2b-v3 scope or job count changed")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--parent-job-manifest", required=True)
    b.add_argument("--output-root", required=True)
    b.add_argument("--output", required=True)
    v = sub.add_parser("validate")
    v.add_argument("--job-manifest", required=True)
    v.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "build":
            payload = rebind(Path(args.parent_job_manifest).resolve(), Path(args.output_root).resolve())
            dump(Path(args.output).resolve(), payload)
            print(json.dumps({"status": "written", "payload_sha256": payload["payload_sha256"], "job_count": len(payload["jobs"])}, sort_keys=True))
        else:
            payload = validate(Path(args.job_manifest).resolve())
            if not args.quiet:
                print(json.dumps({"status": "valid", "payload_sha256": payload["payload_sha256"], "job_count": len(payload["jobs"])}, sort_keys=True))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"[c2b-v3-builder] ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
