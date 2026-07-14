"""Fail-closed preflight for one C3 forced-return action after discovery."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import build_t32_c3_collection_dispatch_manifest as dispatch
import run_t32_c3_candidate_discovery as discovery
import run_t32_c3_forced_return_label as forced


SCHEMA = "md_qd_swarm_t32_c3_forced_return_preflight_v1"


class ForcedPreflightError(ValueError):
    """Raised when a forced-return rollout is not safe to dispatch."""


def _reject_non_finite(value: str) -> None:
    raise ForcedPreflightError(f"non-finite JSON value is forbidden: {value}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ForcedPreflightError(f"duplicate JSON key is forbidden: {key}")
        result[key] = value
    return result


def _read(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8-sig") as stream:
            payload = json.load(
                stream,
                parse_constant=_reject_non_finite,
                object_pairs_hook=_reject_duplicate_keys,
            )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ForcedPreflightError(f"cannot read strict JSON {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ForcedPreflightError(f"JSON root must be an object: {path}")
    return payload


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _same_binding(binding: dict[str, Any], path: Path) -> bool:
    return (
        path.is_file()
        and str(binding.get("path") or "")
        and Path(str(binding["path"])).resolve() == path.resolve()
        and str(binding.get("sha256") or "") == _sha(path)
    )


def _argument(command: list[Any], flag: str) -> str | None:
    positions = [index for index, value in enumerate(command[:-1]) if str(value) == flag]
    if len(positions) != 1:
        return None
    return str(command[positions[0] + 1])


def _gpu_snapshot() -> dict[str, Any]:
    executable = shutil.which("nvidia-smi")
    if not executable:
        return {"available": False, "reason": "nvidia-smi unavailable"}
    completed = subprocess.run(
        [
            executable,
            "--query-gpu=name,memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    return {
        "available": completed.returncode == 0,
        "returncode": int(completed.returncode),
        "stdout": completed.stdout.strip(),
        "stderr": completed.stderr.strip(),
    }


def _write(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise ForcedPreflightError(f"refusing to overwrite immutable forced preflight: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as stream:
            temporary = Path(stream.name)
            stream.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        temporary.replace(path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-manifest", required=True, type=Path)
    parser.add_argument("--discovery-result", required=True, type=Path)
    parser.add_argument("--forced-plan", required=True, type=Path)
    parser.add_argument("--smoke-field-audit", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--expected-action-index", required=True, type=int)
    parser.add_argument("--expected-action-role", required=True)
    parser.add_argument("--baseline-result", type=Path, default=None)
    parser.add_argument("--estimated-wall-clock-minutes", required=True, type=float)
    parser.add_argument("--estimate-basis", required=True)
    parser.add_argument("--parallelism", required=True, type=int)
    parser.add_argument("--operator-time-notice-given", action="store_true")
    args = parser.parse_args()

    manifest_path = args.job_manifest.resolve()
    discovery_path = args.discovery_result.resolve()
    plan_path = args.forced_plan.resolve()
    smoke_path = args.smoke_field_audit.resolve()
    output_path = args.output.resolve()
    checks: list[dict[str, Any]] = []

    def check(check_id: str, passed: bool, evidence: Any) -> None:
        checks.append({"id": check_id, "passed": bool(passed), "evidence": evidence})

    check("P00_OPERATOR_NOTICE", bool(args.operator_time_notice_given), bool(args.operator_time_notice_given))
    check(
        "P01_ESTIMATE_AND_PARALLELISM",
        0 < float(args.estimated_wall_clock_minutes) <= 1440
        and bool(str(args.estimate_basis).strip())
        and 1 <= int(args.parallelism) <= 2,
        {
            "estimated_wall_clock_minutes": float(args.estimated_wall_clock_minutes),
            "estimate_basis": str(args.estimate_basis),
            "parallelism": int(args.parallelism),
        },
    )

    manifest: dict[str, Any] = {}
    try:
        manifest = dispatch.validate(manifest_path)
        check("P02_DISPATCH_VALID", True, str(manifest_path))
    except (dispatch.ContractError, OSError, ValueError) as exc:
        check("P02_DISPATCH_VALID", False, str(exc))

    result: dict[str, Any] = {}
    try:
        result = _read(discovery_path)
        discovery.validate_discovery_result(result)
        check("P03_DISCOVERY_PASS", True, str(discovery_path))
    except (ForcedPreflightError, discovery.DiscoveryError, ValueError) as exc:
        check("P03_DISCOVERY_PASS", False, str(exc))

    manifest_hash = _sha(manifest_path) if manifest_path.is_file() else ""
    check(
        "P04_DISCOVERY_DISPATCH_BINDING",
        bool(result)
        and str(dict(result.get("dispatch_manifest") or {}).get("sha256") or "") == manifest_hash,
        {"manifest_sha256": manifest_hash, "result_binding": dict(result.get("dispatch_manifest") or {})},
    )

    source_plan_binding = dict(result.get("source_plan") or {})
    source_plan_path = Path(str(source_plan_binding.get("path") or "")).resolve()
    source_plan: dict[str, Any] = {}
    try:
        source_plan = _read(source_plan_path)
        source_plan_ok = (
            _same_binding(source_plan_binding, source_plan_path)
            and source_plan.get("command_only") is False
            and str(source_plan.get("job_manifest_payload_sha256") or "")
            == str(manifest.get("payload_sha256") or "")
            and _same_binding(dict(source_plan.get("entrypoint") or {}), Path(discovery.__file__).resolve())
        )
        check("P05_DISCOVERY_EXECUTION_PLAN_BINDING", source_plan_ok, str(source_plan_path))
    except (ForcedPreflightError, OSError, ValueError) as exc:
        check("P05_DISCOVERY_EXECUTION_PLAN_BINDING", False, str(exc))

    plan: dict[str, Any] = {}
    try:
        plan = _read(plan_path)
        check("P06_FORCED_COMMAND_ONLY_PLAN_READABLE", True, str(plan_path))
    except ForcedPreflightError as exc:
        check("P06_FORCED_COMMAND_ONLY_PLAN_READABLE", False, str(exc))

    selected = list(result.get("selected_actions") or [])
    action_index = int(plan.get("action_index", -1)) if plan else -1
    selected_row = dict(selected[action_index]) if 0 <= action_index < len(selected) else {}
    action = dict(selected_row.get("action") or {})
    expected_output = (discovery_path.parent / "forced_returns" / f"action_{action_index:02d}").resolve()
    command = list(plan.get("e8g_command") or [])
    plan_ok = (
        plan.get("schema") == "md_qd_swarm_t32_c3_forced_return_plan_v1"
        and plan.get("command_only") is True
        and plan.get("isaac_started") is False
        and plan.get("gate_status") == "pass_c3_forced_return_command_only"
        and _same_binding(dict(plan.get("entrypoint") or {}), Path(forced.__file__).resolve())
        and _same_binding(dict(plan.get("discovery_result") or {}), discovery_path)
        and str(dict(plan.get("dispatch_manifest") or {}).get("sha256") or "") == manifest_hash
        and str(plan.get("job_manifest_payload_sha256") or "") == str(manifest.get("payload_sha256") or "")
        and action_index == int(args.expected_action_index)
        and str(selected_row.get("role") or "") == str(args.expected_action_role)
        and str(plan.get("action_id") or "") == str(action.get("action_id") or "")
        and str(plan.get("candidate_set_hash") or "") == str(dict(result.get("decision") or {}).get("candidate_set_hash") or "")
        and str(plan.get("public_state_hash") or "") == str(dict(result.get("decision") or {}).get("public_state_hash") or "")
        and str(plan.get("decision_context") or "") == str(dict(result.get("decision") or {}).get("context") or "")
        and int(plan.get("decision_update_index", -1)) == int(dict(result.get("decision") or {}).get("update_index", -2))
        and plan_path.parent.resolve() == expected_output
    )
    check("P07_FORCED_PLAN_BINDING", plan_ok, {"action_index": action_index, "output": str(plan_path.parent)})

    forced_command_ok = (
        _argument(command, "--t32-candidate-action-selector") == "forced"
        and _argument(command, "--t32-candidate-action-runtime-selector") == "forced"
        and _argument(command, "--t32-candidate-action-post-confirm-selector") == "forced"
        and _argument(command, "--t32-forced-candidate-action-id") == str(action.get("action_id") or "")
        and _argument(command, "--t32-forced-candidate-set-hash")
        == str(dict(result.get("decision") or {}).get("candidate_set_hash") or "")
        and _argument(command, "--t32-forced-decision-update-index")
        == str(dict(result.get("decision") or {}).get("update_index") or "")
    )
    check("P08_FORCED_COMMAND_ARGUMENTS", forced_command_ok, {"action_id": str(action.get("action_id") or "")})

    shard_entries = sorted(entry.name for entry in expected_output.iterdir()) if expected_output.is_dir() else []
    check(
        "P09_CLEAN_ISOLATED_ACTION_SHARD",
        expected_output.is_dir() and shard_entries == ["c3_forced_return_plan.json"],
        {"path": str(expected_output), "entries": shard_entries},
    )

    baseline_path = args.baseline_result.resolve() if args.baseline_result is not None else None
    try:
        if action_index == 0:
            baseline_ok = baseline_path is None
        elif baseline_path is None:
            baseline_ok = False
        else:
            baseline = _read(baseline_path)
            baseline_ok = (
                baseline.get("schema") == "md_qd_swarm_t32_c3_forced_return_result_v1"
                and baseline.get("status") == "pass_c3_forced_return"
                and str(baseline.get("action_role") or "") == "heuristic_default"
                and str(baseline.get("candidate_set_hash") or "")
                == str(dict(result.get("decision") or {}).get("candidate_set_hash") or "")
                and str(baseline.get("public_state_hash") or "")
                == str(dict(result.get("decision") or {}).get("public_state_hash") or "")
                and str(baseline.get("decision_context") or "")
                == str(dict(result.get("decision") or {}).get("context") or "")
                and int(baseline.get("decision_update_index", -1))
                == int(dict(result.get("decision") or {}).get("update_index", -2))
                and bool(dict(baseline.get("rollout_metrics") or {}))
            )
        check(
            "P10_BASELINE_RESULT_BINDING",
            baseline_ok,
            {"path": str(baseline_path) if baseline_path else None, "sha256": _sha(baseline_path) if baseline_path and baseline_path.is_file() else ""},
        )
    except (ForcedPreflightError, OSError, ValueError) as exc:
        check("P10_BASELINE_RESULT_BINDING", False, str(exc))

    try:
        smoke = _read(smoke_path)
        smoke_ok = (
            smoke.get("schema") == "md_qd_swarm_t32_long_budget_smoke_field_audit_v1"
            and smoke.get("gate_status") == "pass_long_budget_smoke_field_audit"
            and smoke.get("all_fields_inventory_complete") is True
            and _same_binding(dict(smoke.get("entrypoint") or {}), Path(forced.__file__).resolve())
            and str(dict(smoke.get("job_manifest") or {}).get("payload_sha256") or "")
            == str(manifest.get("payload_sha256") or "")
            and _same_binding(dict(smoke.get("smoke_artifact") or {}), plan_path)
        )
        check("P11_FORCED_SMOKE_FIELD_AUDIT", smoke_ok, str(smoke_path))
    except ForcedPreflightError as exc:
        check("P11_FORCED_SMOKE_FIELD_AUDIT", False, str(exc))

    gpu = _gpu_snapshot()
    check("P12_GPU_SNAPSHOT", bool(gpu.get("available")), gpu)
    passed = all(bool(row["passed"]) for row in checks)
    artifact = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gate_status": "pass_c3_forced_return_preflight" if passed else "fail_c3_forced_return_preflight",
        "checks": checks,
        "job_manifest": {"path": str(manifest_path), "sha256": manifest_hash, "payload_sha256": str(manifest.get("payload_sha256") or "")},
        "discovery_result": {"path": str(discovery_path), "sha256": _sha(discovery_path) if discovery_path.is_file() else ""},
        "forced_plan": {"path": str(plan_path), "sha256": _sha(plan_path) if plan_path.is_file() else ""},
        "smoke_field_audit": {"path": str(smoke_path), "sha256": _sha(smoke_path) if smoke_path.is_file() else ""},
        "action": {"index": action_index, "role": selected_row.get("role"), "action_id": action.get("action_id")},
        "baseline_result": {
            "path": str(baseline_path) if baseline_path else None,
            "sha256": _sha(baseline_path) if baseline_path and baseline_path.is_file() else "",
        },
        "parallelism": int(args.parallelism),
        "estimated_wall_clock_minutes": float(args.estimated_wall_clock_minutes),
        "estimate_basis": str(args.estimate_basis),
        "gpu_snapshot": gpu,
        "claim_boundary": "Dispatch integrity only. This is replay-from-episode-start forced-return preparation, not a matched-state formal oracle, C3 training, RL, QD, or performance result.",
    }
    _write(output_path, artifact)
    print(json.dumps({"gate_status": artifact["gate_status"], "passed_checks": sum(row["passed"] for row in checks), "check_count": len(checks), "output": str(output_path)}, indent=2))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
