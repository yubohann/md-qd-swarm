#!/usr/bin/env python3
"""CPU-only contract smoke for one isolated forced-diffusion semantic canary."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any

import build_t32_city_lite_c3_forced_diffusion_canary_dispatch as canary
import t32_c3_dispatch_loader as loader


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_t32_c3_forced_diffusion_canary_cpu_smoke_v1"


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _atomic(path: Path, payload: dict[str, Any]) -> None:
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


def smoke(*, bundle_path: Path, dispatch_path: Path) -> dict[str, Any]:
    bundle_path, dispatch_path = bundle_path.resolve(), dispatch_path.resolve()
    bundle = _read(bundle_path)
    manifest = loader.validate(dispatch_path)
    command = [str(value) for value in dict(manifest["command_plan"])["discovery_command_only"]]
    plan_path = Path(str(manifest["jobs"][0]["output_dir"])).resolve() / "c3_candidate_discovery_plan.json"
    if plan_path.is_file():
        # Command-only plans are immutable.  Re-running the preflight would
        # correctly fail closed, so validate the already-emitted plan instead.
        command_payload = _read(plan_path)
        completed = subprocess.CompletedProcess(command, 0, "", "")
        existing_command_only_plan = True
    else:
        completed = subprocess.run(command, cwd=str(ROOT), capture_output=True, text=True, check=False)
        command_payload = json.loads(completed.stdout) if completed.stdout.strip() else {}
        existing_command_only_plan = False
    public_path = Path(
        str(dict(manifest["jobs"][0]["inputs"]["public_manifest"]).get("path") or "")
    ).resolve()
    public = _read(public_path)
    checks = {
        "bundle_schema": bundle.get("schema") == "md_qd_swarm_t32_city_lite_forced_diffusion_canary_input_bundle_v1",
        "bundle_dispatch_matches": Path(str(bundle.get("dispatch_root") or "")).resolve() == dispatch_path.parent,
        "canary_schema": manifest.get("schema") == canary.SCHEMA,
        "single_g0_seed": (
            manifest["canary"].get("formal_paired_cohort") is False
            and manifest["canary"].get("scenario_cell_id") == "G0T1"
            and int(manifest["canary"].get("seed", -1)) == int(bundle.get("canary_seed", -2))
        ),
        "only_discovery_default_diffusion": (
            dict(manifest["command_plan"]).get("execution_order")
            == ["candidate_discovery", "heuristic_default", "diffusion_opportunity"]
            and [row.get("action_index") for row in dict(manifest["command_plan"]).get("forced_action_order") or []] == [0, 1]
            and [row.get("opportunity_family") for row in dict(manifest["command_plan"]).get("forced_action_order") or []]
            == [None, "diffusion_opportunity"]
            and dict(manifest["command_plan"]).get("forbidden_action_indices") == [2, 3]
        ),
        "required_k4_candidate_contract_retained": (
            int(dict(manifest.get("candidate_sampling") or {}).get("k", -1)) == 4
            and int(dict(manifest.get("candidate_sampling") or {}).get("minimum_runtime_opportunity_candidates", -1)) == 2
            and int(dict(manifest.get("candidate_sampling") or {}).get("minimum_hard_negative_candidates", -1)) == 1
        ),
        "public_manifest_hides_targets": (
            public.get("policy_may_load_this_file") is True
            and public.get("target_coordinates_available_to_policy") is False
            and "targets" not in public
        ),
        "forbidden_descriptor_f9_permissions": (
            dict(manifest.get("permissions") or {}).get("descriptor_forced_return") is False
            and dict(manifest.get("permissions") or {}).get("f9_forced_return") is False
            and dict(manifest.get("permissions") or {}).get("paired_block_rollout") is False
        ),
        "action2_fail_closed": _action2_rejected(),
        "discovery_command_only_no_authorization": (
            completed.returncode == 0
            and command_payload.get("gate_status") == "pass_c3_candidate_discovery_command_only"
            and command_payload.get("isaac_started") is False
            and "--action-authorization" not in command
        ),
    }
    return {
        "schema": SCHEMA,
        "bundle": _binding(bundle_path),
        "dispatch": _binding(dispatch_path),
        "checks": checks,
        "result": {
            "isaac_started": False,
            "command_returncode": completed.returncode,
            "reused_immutable_command_only_plan": existing_command_only_plan,
            "command_only_plan": _binding(plan_path) if plan_path.is_file() else None,
        },
        "gate_status": "pass_c3_forced_diffusion_canary_cpu_smoke" if all(checks.values()) else "fail_c3_forced_diffusion_canary_cpu_smoke",
        "claim_boundary": "CPU-only isolated-canary contract evidence; no discovery, forced return, CandidateSet, opportunity result, paired headroom, collection, training, C4/C5, validation, sealed-final or full-City result.",
    }


def _action2_rejected() -> bool:
    try:
        canary._action_role("forced_return", 2)
    except canary.CanaryDispatchError:
        return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--dispatch", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    payload = smoke(bundle_path=args.bundle, dispatch_path=args.dispatch)
    _atomic(args.output.resolve(), payload)
    print(json.dumps({
        "output": str(args.output.resolve()),
        "gate_status": payload["gate_status"],
        "failed_checks": [name for name, value in payload["checks"].items() if not value],
    }, sort_keys=True))
    return 0 if payload["gate_status"].startswith("pass_") else 1


if __name__ == "__main__":
    raise SystemExit(main())
