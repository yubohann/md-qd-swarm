"""Audit both C2b-v2 actor-off scenario collections without reading oracle outcomes."""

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
VALIDATOR = ROOT / "scripts" / "build_t32_c2b_v2_actoroff_job_manifest.py"
EXPECTED_SCENARIOS = {"G0T1", "G1T1"}
EXPECTED_SEEDS = {2026079260, 2026079261, 2026079262, 2026079263}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def validate(path: Path) -> dict[str, Any]:
    raw = read(path)
    runtime = Path(str(raw["runtime"]["isaac_python"]["path"])).resolve()
    result = subprocess.run(
        [str(runtime), str(VALIDATOR), "validate", "--job-manifest", str(path)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=180,
    )
    if result.returncode:
        raise ValueError("overlay validation failed: " + result.stderr.strip())
    return json.loads(result.stdout)


def audit(manifests: list[Path]) -> dict[str, Any]:
    errors: list[str] = []
    scenario_rows: dict[str, list[dict[str, Any]]] = {}
    sources: list[dict[str, Any]] = []
    execution_complete = True
    for path in manifests:
        overlay = validate(path)
        scenario = str(overlay["scenario_cell_id"])
        if scenario in scenario_rows:
            errors.append(f"duplicate scenario overlay: {scenario}")
        root = Path(str(overlay["execution"]["output_root"])).resolve()
        summary_path = root / "c2b_v2_actoroff_parallel_summary.json"
        if not summary_path.is_file():
            execution_complete = False
            scenario_rows[scenario] = []
            sources.append(
                {
                    "scenario_cell_id": scenario,
                    "job_manifest": str(path),
                    "job_manifest_sha256": sha(path),
                    "parallel_summary": str(summary_path),
                    "parallel_summary_exists": False,
                }
            )
            continue
        summary = read(summary_path)
        rows = [dict(value) for value in summary.get("row_results") or [] if isinstance(value, dict)]
        scenario_rows[scenario] = rows
        sources.append(
            {
                "scenario_cell_id": scenario,
                "job_manifest": str(path),
                "job_manifest_sha256": sha(path),
                "parallel_summary": str(summary_path),
                "parallel_summary_sha256": sha(summary_path),
                "parallel_summary_exists": True,
                "parallel_gate_status": summary.get("gate_status"),
            }
        )
        if str(summary.get("scenario_cell_id")) != scenario:
            errors.append(f"{scenario}: parallel summary scenario mismatch")
        if str(summary.get("gate_status")) != "pass_c2b_v2_actoroff_collection":
            errors.append(f"{scenario}: actor-off parallel gate did not pass")
        seeds = {int(value.get("seed", -1)) for value in rows}
        if seeds != EXPECTED_SEEDS:
            errors.append(f"{scenario}: row seed set mismatch: {sorted(seeds)}")
        for row in rows:
            seed = int(row.get("seed", -1))
            checks = {
                "execution_ok": bool(row.get("execution_ok")),
                "external_contact_gate_pass": bool(row.get("external_contact_gate_pass")),
                "video_export_allowed": bool(row.get("video_export_allowed")),
                "full_replay_binding_complete": bool(row.get("full_replay_binding_complete")),
                "lineage_complete": bool(row.get("lineage_complete")),
                "runtime_retask_observed": bool(row.get("runtime_retask_observed")),
            }
            for label, passed in checks.items():
                if not passed:
                    errors.append(f"{scenario}/seed_{seed}: {label}=false")
            force = row.get("external_collider_max_force_n")
            if force is None or float(force) > 0.20 + 1.0e-12:
                errors.append(f"{scenario}/seed_{seed}: external force exceeds or lacks the 0.20 N gate")

    if set(scenario_rows) != EXPECTED_SCENARIOS:
        errors.append(f"scenario set mismatch: {sorted(scenario_rows)}")
    complete_row_count = sum(len(rows) for rows in scenario_rows.values())
    passed = bool(execution_complete and complete_row_count == 8 and not errors)
    return {
        "schema": "md_qd_swarm_t32_c2b_v2_actoroff_collection_gate_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "sources": sources,
        "execution_complete": execution_complete,
        "scenario_count": len(scenario_rows),
        "complete_row_count": complete_row_count,
        "error_count": len(errors),
        "errors": errors,
        "gate_status": (
            "pass_c2b_v2_actoroff_execution_lineage"
            if passed
            else "running_c2b_v2_actoroff_collection"
            if not execution_complete
            else "fail_c2b_v2_actoroff_execution_lineage"
        ),
        "candidate_slate_build_allowed": passed,
        "forced_oracle_execution_allowed": False,
        "training_permission": False,
        "claim_boundary": (
            "A pass establishes only CandidateSet/public-state/route lineage and permits construction "
            "of the preregistered four-role slate. It is not oracle headroom or training evidence."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", action="append", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    payload = audit([Path(value).resolve() for value in args.job_manifest])
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"gate_status": payload["gate_status"], "complete_row_count": payload["complete_row_count"], "error_count": payload["error_count"]}))
    return 0 if payload["gate_status"] == "pass_c2b_v2_actoroff_execution_lineage" else 2


if __name__ == "__main__":
    raise SystemExit(main())
