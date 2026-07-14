"""Build/validate the C2c actor-off safety overlay.

Unlike the immutable C2b overlay, this overlay accepts a preregistered subset
of the six C2c seeds and a static audit whose seed set is a superset.  It only
changes the method-neutral visual/external-contact execution shell.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import build_t32_c2b_v2_actoroff_job_manifest as parent


ROOT = Path(__file__).resolve().parents[1]
BASE_VALIDATOR = ROOT / "scripts" / "build_t32_actoroff_micro_job_manifest.py"
PREREG = ROOT / "T32_SPLIT_PLANS_2026-07-07" / "T32_C2C_VALUE_STUDY_PREREGISTRATION_2026-07-11.json"
VISUAL_CONTRACT = ROOT / "T32_SPLIT_PLANS_2026-07-07" / "T32_VISUAL_INTEGRITY_CONTRACT_2026-07-11.json"
RUNTIME_RUNNER = ROOT / "scripts" / "run_t32_c2b_v3_external_contact_live.py"
ROW_RUNNER = ROOT / "scripts" / "run_t32_c2c_actoroff_row.py"
PARALLEL_RUNNER = ROOT / "scripts" / "run_t32_c2c_actoroff_parallel.py"
VISUAL_AUDITOR = ROOT / "scripts" / "audit_t32_visual_integrity.py"
SCHEMA = "md_qd_swarm_t32_c2c_actoroff_overlay_v1"
STATUS = "ready_preregistered_c2c_actoroff_visual_external_contact_safe"


ContractError = parent.ContractError
sha = parent.sha
read = parent.read
canonical = parent.canonical
validate_base = parent.validate_base


def _seed_contract() -> tuple[set[int], list[int], list[int]]:
    prereg = read(PREREG)
    allocation = dict(prereg.get("seed_allocation") or {})
    development = [int(v) for v in allocation.get("fresh_development_race") or []]
    confirmation = [int(v) for v in allocation.get("fresh_confirmation") or []]
    return set(development + confirmation), development, confirmation


def _validate_static(path: Path, base: dict[str, Any]) -> dict[str, Any]:
    artifact = read(path)
    if artifact.get("gate_status") != "pass" or artifact.get("aggregate_gate_status") != "pass_selected_family_static_audits":
        raise ContractError("C2c fresh static batch did not pass")
    base_seeds = {int(v) for v in base["train_side"]["seeds"]}
    static_seeds = {int(v) for v in artifact.get("seeds") or []}
    if not base_seeds.issubset(static_seeds):
        raise ContractError("C2c actor-off seeds are not a subset of the passing static batch")
    expected_index = Path(base["target_manifest"]["index_path"]).resolve().relative_to(ROOT).as_posix()
    if str(artifact.get("manifest_index")) != expected_index:
        raise ContractError("C2c static audit does not bind the base target manifest")
    if int(artifact.get("seed_count", 0)) != len(static_seeds):
        raise ContractError("C2c static seed count is inconsistent")
    return artifact


def _scenario(base: dict[str, Any]) -> str:
    if str(dict(base.get("combination") or {}).get("id")) != "rl_hypothesis":
        raise ContractError("C2c v1 permits only preregistered G0T1 rl_hypothesis actor-off construction")
    return "G0T1"


def build(base_path: Path, static_path: Path, output_root: Path) -> dict[str, Any]:
    base_path, static_path = base_path.resolve(), static_path.resolve()
    base = validate_base(base_path)
    static = _validate_static(static_path, base)
    allowed, development, confirmation = _seed_contract()
    base_seeds = [int(v) for v in base["train_side"]["seeds"]]
    if not set(base_seeds).issubset(allowed) or len(base_seeds) < 1 or len(base_seeds) > 4:
        raise ContractError("base actor-off seed block is not a 1-4 seed subset of the C2c preregistration")
    phase = "development_or_mixed_construction" if set(base_seeds) & set(development) else "confirmation_construction"
    for path in (PREREG, VISUAL_CONTRACT, RUNTIME_RUNNER, ROW_RUNNER, PARALLEL_RUNNER, VISUAL_AUDITOR):
        if not path.is_file():
            raise ContractError(f"required C2c overlay source is missing: {path}")
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "status": STATUS,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "study_id": "t32_c2c_value_racing_g0t1_train_innerdev_20260711",
        "phase": phase,
        "scenario_cell_id": _scenario(base),
        "base_actoroff_job_manifest": {"path": str(base_path), "sha256": sha(base_path), "payload_sha256": str(base["payload_sha256"])},
        "fresh_static_eligibility": {"path": str(static_path), "sha256": sha(static_path), "gate_status": static["gate_status"], "aggregate_gate_status": static["aggregate_gate_status"], "static_seed_superset": [int(v) for v in static["seeds"]]},
        "contracts": {"c2c_preregistration": {"path": str(PREREG), "sha256": sha(PREREG)}, "visual_integrity": {"path": str(VISUAL_CONTRACT), "sha256": sha(VISUAL_CONTRACT)}},
        "runtime": {
            "isaac_python": dict(base["runtime"]["isaac_python"]),
            "c2c_runtime_runner": {"path": str(RUNTIME_RUNNER), "sha256": sha(RUNTIME_RUNNER)},
            "c2b_v2_runner": {"path": str(RUNTIME_RUNNER), "sha256": sha(RUNTIME_RUNNER), "compatibility_alias_only": True},
            "row_runner": {"path": str(ROW_RUNNER), "sha256": sha(ROW_RUNNER)},
            "parallel_runner": {"path": str(PARALLEL_RUNNER), "sha256": sha(PARALLEL_RUNNER)},
            "visual_auditor": {"path": str(VISUAL_AUDITOR), "sha256": sha(VISUAL_AUDITOR)},
        },
        "execution": {"output_root": str(output_root.resolve()), "parallel_shards": min(4, len(base_seeds)), "maximum_retries_per_row": 1},
        "permissions": {"actoroff_collection": True, "development_racing": False, "confirmation_live": False, "training": False, "validation64": False, "blind128": False},
        "claim_boundary": [
            "Actor-off collection exports public CandidateSets and lineage only.",
            "The C2c overlay adds visual/external-contact safety without changing candidate sources or target manifests.",
            "No racing, forced oracle, C3, C4, C5 or paper claim is unlocked by actor-off completion.",
        ],
    }
    payload["payload_sha256"] = canonical(payload)
    return validate(payload)


def validate(job: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if job.get("schema") != SCHEMA or job.get("status") != STATUS:
        errors.append("schema/status mismatch")
    unhashed = dict(job); stored = str(unhashed.pop("payload_sha256", ""))
    if stored != canonical(unhashed):
        errors.append("payload sha mismatch")
    try:
        binding = dict(job["base_actoroff_job_manifest"]); base_path = Path(binding["path"]).resolve()
        if sha(base_path) != binding["sha256"]:
            errors.append("base manifest file hash mismatch")
        base = validate_base(base_path)
        if base["payload_sha256"] != binding["payload_sha256"]:
            errors.append("base manifest payload hash mismatch")
        allowed, _, _ = _seed_contract()
        seeds = {int(v) for v in base["train_side"]["seeds"]}
        if not seeds.issubset(allowed) or len(seeds) > 4:
            errors.append("base seed subset mismatch")
        static_binding = dict(job["fresh_static_eligibility"]); static_path = Path(static_binding["path"]).resolve()
        if sha(static_path) != static_binding["sha256"]:
            errors.append("static artifact hash mismatch")
        _validate_static(static_path, base)
    except (KeyError, OSError, ValueError, ContractError) as exc:
        errors.append(str(exc))
    expected = {
        ("contracts", "c2c_preregistration"): PREREG,
        ("contracts", "visual_integrity"): VISUAL_CONTRACT,
        ("runtime", "c2c_runtime_runner"): RUNTIME_RUNNER,
        ("runtime", "c2b_v2_runner"): RUNTIME_RUNNER,
        ("runtime", "row_runner"): ROW_RUNNER,
        ("runtime", "parallel_runner"): PARALLEL_RUNNER,
        ("runtime", "visual_auditor"): VISUAL_AUDITOR,
    }
    for (first, second), path in expected.items():
        try:
            binding = dict(job[first][second])
            if Path(binding["path"]).resolve() != path.resolve() or binding["sha256"] != sha(path):
                errors.append(f"stale binding: {first}.{second}")
        except (KeyError, OSError, ValueError) as exc:
            errors.append(f"{first}.{second}: {exc}")
    permissions = dict(job.get("permissions") or {})
    if any(permissions.get(key) is not False for key in ("development_racing", "confirmation_live", "training", "validation64", "blind128")):
        errors.append("permission boundary mismatch")
    if errors:
        raise ContractError("invalid C2c actor-off overlay: " + "; ".join(errors))
    return job


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__); sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build"); b.add_argument("--base-job-manifest", required=True); b.add_argument("--fresh-static-audit", required=True); b.add_argument("--output-root", required=True); b.add_argument("--output", required=True)
    v = sub.add_parser("validate"); v.add_argument("--job-manifest", required=True); v.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "build":
            payload = build(Path(args.base_job_manifest), Path(args.fresh_static_audit), Path(args.output_root)); output = Path(args.output).resolve(); output.parent.mkdir(parents=True, exist_ok=True); output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"); print(json.dumps({"status": "written", "job_manifest": str(output), "payload_sha256": payload["payload_sha256"]})); return 0
        payload = validate(read(Path(args.job_manifest).resolve()))
        if not args.quiet: print(json.dumps(payload, sort_keys=True, separators=(",", ":")))
        return 0
    except (ContractError, OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        print(f"[c2c-actoroff-overlay] ERROR: {exc}", file=sys.stderr); return 2


if __name__ == "__main__":
    raise SystemExit(main())
