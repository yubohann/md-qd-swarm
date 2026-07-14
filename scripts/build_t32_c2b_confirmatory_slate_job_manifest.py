"""Build the version-isolated 12-seed C2b confirmatory JobManifest.

This adapter deliberately does not modify the historical micro builder.  It
reuses its fail-closed source-row validation while replacing only the study
authority with the disjoint v2 confirmatory preregistration.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import build_t32_c2b_slate_job_manifest as parent  # noqa: E402


PREREGISTRATION = ROOT / "T32_SPLIT_PLANS_2026-07-07" / "T32_C2B_CONFIRMATORY_PREREGISTRATION_V2_2026-07-11.json"
SCHEMA = "md_qd_swarm_t32_c2b_confirmatory_slate_job_manifest_v1"
LIVE_RUNNER = ROOT / "scripts" / "run_t32_c2b_confirmatory_slate_oracle_live.py"
PARALLEL_RUNNER = ROOT / "scripts" / "run_t32_c2b_confirmatory_slate_oracle_parallel.py"
AUDITOR = ROOT / "scripts" / "audit_t32_c2b_confirmatory_oracle.py"
EXTERNAL_VISUAL_RUNNER = ROOT / "scripts" / "run_t32_c2b_v3_external_contact_live.py"
VISUAL_SAFE_PARENT = ROOT / "scripts" / "generated" / "run_s4_s5_e8g_live_cf2x_city_policy_visual_safe_v2.py"
ROW_TIMEOUT_SEC = 7200


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise parent.ContractError(f"expected JSON object: {path}")
    return value


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def registered_study(study_id: str) -> dict[str, Any]:
    study = _read(PREREGISTRATION)
    if study.get("schema") != "md_qd_swarm_t32_c2b_slate_confirmatory_preregistration_v2":
        raise parent.ContractError("unsupported C2b confirmatory preregistration schema")
    if str(study.get("study_id")) != str(study_id) or study.get("mode") != "confirmatory":
        raise parent.ContractError("study id/mode does not match the frozen confirmatory preregistration")
    if study.get("created_before_micro_outcome_read") is not True:
        raise parent.ContractError("confirmatory study was not frozen before micro outcome inspection")
    if len(list(study.get("base_seed_block") or [])) != 12:
        raise parent.ContractError("confirmatory study must bind exactly 12 base seeds")
    return study


def _activate_parent() -> None:
    parent.__file__ = str(Path(__file__).resolve())
    parent.SCHEMA = SCHEMA
    parent.registered_study = registered_study


def _bind(payload: dict[str, Any]) -> dict[str, Any]:
    value = json.loads(json.dumps(payload))
    parent_payload_sha256 = str(value.get("payload_sha256") or "")
    parent_claim_boundary = json.loads(json.dumps(value.get("claim_boundary") or []))
    jobs: list[dict[str, Any]] = []
    for raw_job in list(value.get("jobs") or []):
        job = json.loads(json.dumps(raw_job))
        episode = dict(job["episode_input"])
        oracle = dict(job["oracle_evaluation"])
        binding = dict(job["replay_binding"])
        config = dict(binding["configuration_hash_payload"])
        command = [str(item) for item in list(episode["e8g_command"])]
        if len(command) < 2:
            raise parent.ContractError("confirmatory source job has no executable command")
        snapshot = {
            "episode_e8g_command": command,
            "episode_e8g_runner": dict(episode["e8g_runner"]),
            "episode_row_timeout_sec": int(episode["row_timeout_sec"]),
            "oracle_row_timeout_sec": int(oracle["row_timeout_sec"]),
            "configuration_hash_payload": config,
            "configuration_sha256": str(binding["configuration_sha256"]),
        }
        command[1] = str(EXTERNAL_VISUAL_RUNNER)
        episode["e8g_command"] = command
        episode["e8g_runner"] = {"path": str(EXTERNAL_VISUAL_RUNNER), "sha256": _sha(EXTERNAL_VISUAL_RUNNER)}
        episode["row_timeout_sec"] = ROW_TIMEOUT_SEC
        oracle["row_timeout_sec"] = ROW_TIMEOUT_SEC
        if "command" in config:
            config["command"] = command
        if "source_command" in config:
            config["source_command"] = command
        config["row_timeout_sec"] = ROW_TIMEOUT_SEC
        binding["configuration_hash_payload"] = config
        binding["configuration_sha256"] = parent.canonical_sha(config)
        job["episode_input"] = episode
        job["oracle_evaluation"] = oracle
        job["replay_binding"] = binding
        job["confirmatory_execution_amendment"] = {
            "parent_snapshot": snapshot,
            "row_timeout_sec": ROW_TIMEOUT_SEC,
            "visual_gate_threshold_m": 0.75,
            "visual_guard_buffer_m": 0.02,
            "visual_guard_effective_clearance_m": 0.77,
            "external_contact_threshold_n": 0.20,
            "scientific_parameters_changed": False,
        }
        jobs.append(job)
    value["jobs"] = jobs
    value.setdefault("contracts", {})["confirmatory_preregistration"] = {
        "path": str(PREREGISTRATION),
        "sha256": _sha(PREREGISTRATION),
        "schema": "md_qd_swarm_t32_c2b_slate_confirmatory_preregistration_v2",
    }
    value["execution_code"] = {
        "builder": {"path": str(Path(__file__).resolve()), "sha256": _sha(Path(__file__).resolve())},
        "live_runner": {"path": str(LIVE_RUNNER), "sha256": _sha(LIVE_RUNNER)},
        "parallel_runner": {"path": str(PARALLEL_RUNNER), "sha256": _sha(PARALLEL_RUNNER)},
        "auditor": {"path": str(AUDITOR), "sha256": _sha(AUDITOR)},
        "external_contact_visual_runner": {"path": str(EXTERNAL_VISUAL_RUNNER), "sha256": _sha(EXTERNAL_VISUAL_RUNNER)},
        "visual_safe_parent": {"path": str(VISUAL_SAFE_PARENT), "sha256": _sha(VISUAL_SAFE_PARENT)},
    }
    value["confirmatory_parent_payload_sha256"] = parent_payload_sha256
    value["confirmatory_parent_claim_boundary"] = parent_claim_boundary
    value["claim_boundary"] = list(value.get("claim_boundary") or []) + [
        "Confirmatory rows are analyzed only by paired base-seed clusters; pooled cell-row inference is forbidden.",
        "A pass unlocks only the separately frozen C3 data-contract study, not training or a QD+RL claim.",
    ]
    value.pop("payload_sha256", None)
    value["payload_sha256"] = parent.canonical_sha(value)
    return value


def _restore_parent_payload(payload: dict[str, Any]) -> dict[str, Any]:
    value = json.loads(json.dumps(payload))
    parent_payload_sha256 = str(value.pop("confirmatory_parent_payload_sha256", ""))
    parent_claim_boundary = value.pop("confirmatory_parent_claim_boundary", None)
    value.pop("execution_code", None)
    contracts = dict(value.get("contracts") or {})
    contracts.pop("confirmatory_preregistration", None)
    value["contracts"] = contracts
    restored_jobs: list[dict[str, Any]] = []
    for raw_job in list(value.get("jobs") or []):
        job = json.loads(json.dumps(raw_job))
        amendment = dict(job.pop("confirmatory_execution_amendment", {}))
        snapshot = dict(amendment.get("parent_snapshot") or {})
        episode = dict(job["episode_input"])
        oracle = dict(job["oracle_evaluation"])
        binding = dict(job["replay_binding"])
        episode["e8g_command"] = list(snapshot["episode_e8g_command"])
        episode["e8g_runner"] = dict(snapshot["episode_e8g_runner"])
        episode["row_timeout_sec"] = int(snapshot["episode_row_timeout_sec"])
        oracle["row_timeout_sec"] = int(snapshot["oracle_row_timeout_sec"])
        binding["configuration_hash_payload"] = dict(snapshot["configuration_hash_payload"])
        binding["configuration_sha256"] = str(snapshot["configuration_sha256"])
        job["episode_input"] = episode
        job["oracle_evaluation"] = oracle
        job["replay_binding"] = binding
        restored_jobs.append(job)
    value["jobs"] = restored_jobs
    value["claim_boundary"] = parent_claim_boundary
    value.pop("payload_sha256", None)
    value["payload_sha256"] = parent.canonical_sha(value)
    if value["payload_sha256"] != parent_payload_sha256:
        raise parent.ContractError("confirmatory execution amendment cannot reconstruct its parent science payload")
    return value


def validate(payload: dict[str, Any]) -> dict[str, Any]:
    _activate_parent()
    unsigned = dict(payload)
    recorded = str(unsigned.pop("payload_sha256", ""))
    if recorded != parent.canonical_sha(unsigned):
        raise parent.ContractError("confirmatory payload hash mismatch")
    parent_payload = _restore_parent_payload(payload)
    parent.validate(parent_payload)
    value = dict(payload)
    binding = dict(dict(value.get("contracts") or {}).get("confirmatory_preregistration") or {})
    if Path(str(binding.get("path") or "")).resolve() != PREREGISTRATION.resolve():
        raise parent.ContractError("confirmatory preregistration path is noncanonical")
    if str(binding.get("sha256") or "") != _sha(PREREGISTRATION):
        raise parent.ContractError("confirmatory preregistration hash is stale")
    expected_code = {
        "builder": (Path(__file__).resolve(), Path(__file__).resolve()),
        "live_runner": (LIVE_RUNNER, LIVE_RUNNER),
        "parallel_runner": (PARALLEL_RUNNER, PARALLEL_RUNNER),
        "auditor": (AUDITOR, AUDITOR),
        "external_contact_visual_runner": (EXTERNAL_VISUAL_RUNNER, EXTERNAL_VISUAL_RUNNER),
        "visual_safe_parent": (VISUAL_SAFE_PARENT, VISUAL_SAFE_PARENT),
    }
    execution_code = dict(value.get("execution_code") or {})
    for key, (path, canonical_path) in expected_code.items():
        record = dict(execution_code.get(key) or {})
        if Path(str(record.get("path") or "")).resolve() != canonical_path.resolve() or str(record.get("sha256") or "") != _sha(path):
            raise parent.ContractError(f"confirmatory execution code binding is stale: {key}")
    if value.get("study_mode") != "confirmatory" or len(list(value.get("jobs") or [])) != 24:
        raise parent.ContractError("confirmatory JobManifest must contain 24 jobs")
    rebuilt = _bind(parent_payload)
    if rebuilt != value:
        raise parent.ContractError("confirmatory visual/timeout execution amendment is not deterministic")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--study-id", required=True)
    build.add_argument("--candidate-manifest-v1", action="append", required=True)
    build.add_argument("--output", required=True)
    check = sub.add_parser("validate")
    check.add_argument("--job-manifest", required=True)
    check.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    try:
        _activate_parent()
        if args.command == "build":
            payload = _bind(parent.build(args))
            validate(payload)
            output = Path(args.output).resolve()
            parent.dump(output, payload)
            print(json.dumps({"status": "written", "job_count": 24, "live_action_row_count": 96, "payload_sha256": payload["payload_sha256"]}, sort_keys=True))
        else:
            payload = validate(_read(Path(args.job_manifest).resolve()))
            if not args.quiet:
                print(json.dumps({"status": "pass", "job_count": len(payload["jobs"]), "payload_sha256": payload["payload_sha256"]}, sort_keys=True))
        return 0
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError, parent.ContractError) as exc:
        print(f"[c2b-confirmatory-builder] ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
