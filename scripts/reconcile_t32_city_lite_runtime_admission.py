"""Promote one passed City-Lite admission without opening a paired rollout.

This reconciler is deliberately narrow.  It consumes a completed, source-bound
runtime-admission stage result and updates the dynamic status, registry, and
eight active plans.  It never constructs a dispatch, launches Isaac, or grants
paired-action permission.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
ACTIVE = PLAN / "ACTIVE_PLAN_SET_2026-07-12"
STATUS = PLAN / "CURRENT_STATUS.json"
STATUS_MD = PLAN / "CURRENT_STATUS.md"
REGISTRY = PLAN / "EXPERIMENT_REGISTRY.yaml"
SCENE_ID = "RIVERMARK_CITY_LITE_v1"
EXPECTED_CHECKS = {
    "scene_load",
    "zero_unresolved_references",
    "collision",
    "lidar_visibility",
    "target_legality",
    "route_execution",
    "safety",
    "runtime_stability",
    "single_isaac_process",
}
ACTIVE_PLANS = (
    "00_INDEX_AND_AUTHORITY.md",
    "01_RESEARCH_AND_FACTOR_CONTRACTS.md",
    "02_SCENE_TARGET_AND_DATA_PIPELINE.md",
    "03_C3_RETURN_SUPERVISED_SELECTOR.md",
    "04_C4_TRUE_ACTOR_CRITIC_RL.md",
    "05_C5_DESCRIPTOR_CAUSALITY_AND_ONLINE_QD.md",
    "06_BASELINES_FORMAL_EVALUATION_AND_STATISTICS.md",
    "07_OPERATIONS_ARTIFACTS_VIDEO_AND_PAPER.md",
)


class ReconcileError(ValueError):
    """Raised when an admission cannot safely become current state."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise ReconcileError(f"missing bound artifact: {path}")
    return {"path": str(path), "sha256": _sha256(path), "size_bytes": path.stat().st_size}


def _read(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReconcileError(f"cannot read {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ReconcileError(f"expected object: {path}")
    return value


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _atomic_text(path: Path, text: str) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _validate_stage(path: Path) -> tuple[dict[str, Any], Path, int]:
    stage = _read(path)
    bindings = dict(stage.get("bindings") or {})
    manifest_path = Path(str(dict(bindings.get("manifest") or {}).get("path") or "")).resolve()
    manifest_binding = _binding(manifest_path)
    if (
        stage.get("schema") != "md_qd_swarm_t32_city_lite_runtime_admission_v1"
        or stage.get("scene_id") != SCENE_ID
        or stage.get("gate_status") != "pass_city_lite_runtime_admission"
        or dict(stage.get("gate") or {}) != {"status": "pass", "next_stage_released": True}
        or set(dict(stage.get("checks") or {})) != EXPECTED_CHECKS
        or not all(value is True for value in dict(stage.get("checks") or {}).values())
        or stage.get("hidden_leakage") is not False
        or dict(stage.get("resource_usage") or {}) != {
            "isaac_processes": 1, "workers": 1, "parallelism": 1, "retry": 0,
        }
        or dict(bindings.get("manifest") or {}) != manifest_binding
        or stage.get("cancellation_status") != "not_cancelled"
        or dict(stage.get("runtime_completion_evidence") or {}).get("completed") is not True
    ):
        raise ReconcileError("stage result is not a complete passed City-Lite runtime admission")
    manifest = _read(manifest_path)
    seed = int(dict(manifest.get("runtime") or {}).get("seed", -1))
    if seed <= 0:
        raise ReconcileError("admission manifest has no valid seed")
    return stage, manifest_path, seed


def _current_c3_text(seed: int) -> str:
    return f"""## Current C3 State (2026-07-15)

City-Lite runtime admission has passed and seed `{seed}` is consumed permanently.
The passed G0T1 fixed-public-default U500 replay recorded all nine admission
checks, no hidden leakage, one Isaac process, retry zero, and a parent-witnessed
clean exit after final payload. It is runtime admission only, not an
opportunity label, paired headroom result, collection, selector result, RL, QD,
development, validation, sealed-final, or full-Rivermark result.

The sole allowed next action is source-bound construction and CPU validation of
a fresh City-Lite paired-input bundle: a locked cohort, public/evaluator-hidden
target manifests, explicit G0/G1 geometry contracts, current checkpoint
bindings, and command-only dispatch shards. No paired live action is open until
that bundle has passed its own machine contract. Historical R13/R14/V14 seeds,
paths, outputs, manifests, labels, checkpoints, and partial runs remain
immutable diagnostics and cannot be reused.

"""


def _replace_current_state(path: Path, replacement: str) -> None:
    text = path.read_text(encoding="utf-8-sig")
    pattern = r"(?ms)^## Current C3 State \(2026-07-15\)\n.*?(?=^## |\Z)"
    rendered, count = re.subn(pattern, replacement, text, count=1)
    if count != 1:
        raise ReconcileError(f"active plan has no unique Current C3 State section: {path}")
    _atomic_text(path, rendered)


def reconcile(stage_path: Path) -> dict[str, Any]:
    stage_path = stage_path.resolve()
    if not stage_path.is_relative_to(ROOT.resolve()):
        raise ReconcileError("stage result must be project-local")
    stage, manifest_path, seed = _validate_stage(stage_path)
    stage_binding = _binding(stage_path)
    manifest_binding = _binding(manifest_path)
    admission = {
        "stage_result_path": str(stage_path),
        "stage_result_sha256": stage_binding["sha256"],
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_binding["sha256"],
        "seed": seed,
        "scenario_cell_id": "G0T1",
        "uav_count": 8,
        "target_count": 32,
        "budget": "U500",
        "retry": 0,
        "parallelism": 1,
        "completion_evidence": str(dict(stage.get("runtime_completion_evidence") or {}).get("source") or ""),
    }
    permissions = {
        "city_lite_runtime_admission_preflight_allowed": False,
        "city_lite_runtime_rollout_allowed": False,
        "city_lite_paired_input_construction_allowed": True,
        "city_lite_same_contract_physical_smoke_allowed": False,
        "city_lite_paired_g0t1_allowed": False,
        "c3_collection_allowed": False,
        "formal_training_allowed": False,
        "c4_allowed": False,
        "c5_allowed": False,
        "validation64_allowed": False,
        "blind128_allowed": False,
    }
    active = {
        "id": "city_lite_v1_runtime_admission_passed_paired_input_construction_open",
        "record": "city_lite_v1_runtime_admission_20260715",
        "status": "pass_city_lite_runtime_admission_paired_input_construction_open",
        "runtime_admission": admission,
        "next_gate": "construct_and_validate_fresh_city_lite_paired_input_bundle",
        "claim_boundary": (
            "City-Lite fixed-default runtime admission passed. It does not establish opportunity headroom, "
            "C3 training, RL, QD, development, sealed-final, or full official Rivermark City performance."
        ),
    }
    registry_permissions = {
        "runtime_admission": False,
        "paired_input_construction": True,
        "paired_g0t1": False,
        "multi_seed_collection": False,
        "c3_training": False,
        "c4": False,
        "c5": False,
        "validation64": False,
        "blind128": False,
    }

    for name in ACTIVE_PLANS:
        _replace_current_state(ACTIVE / name, _current_c3_text(seed))

    status = _read(STATUS)
    historical_active = dict(status.get("active_c3_execution") or {})
    if historical_active and historical_active.get("status") != active["status"]:
        status["historical_active_c3_execution_superseded"] = {
            "id": historical_active.get("id"),
            "status": historical_active.get("status"),
            "claim_boundary": historical_active.get("claim_boundary"),
        }
    status["active_c3_execution"] = active
    status["current_permission"] = permissions
    stages = dict(status.get("stage_status") or {})
    stages["city_lite_runtime_admission"] = {
        "status": "pass_city_lite_runtime_admission",
        "stage_result": stage_binding,
        "seed": seed,
    }
    stages["return_supervised_training"] = {
        "status": "city_lite_runtime_admission_passed_paired_input_construction_open",
        "reason": "Only fresh paired-input construction is open; paired actions and C3 training remain closed.",
    }
    status["stage_status"] = stages
    status["one_sentence_status"] = (
        "City-Lite runtime admission passed and is consumed; only fresh paired-input construction is open."
    )
    status["next_actions"] = [
        "Construct and CPU-validate one fresh City-Lite paired-input bundle; do not launch paired actions.",
    ]
    status["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(STATUS, status)

    registry = _read(REGISTRY)
    city = dict(registry.get("rivermark_city_lite_v1") or {})
    city["runtime_admission"] = admission
    city["runtime_admission_preflight"] = {
        "status": "superseded_by_completed_runtime_admission",
        "historical_only": True,
    }
    city["permissions"] = registry_permissions
    city["status"] = "pass_city_lite_runtime_admission_paired_input_construction_open"
    city["next_gate"] = "construct_and_validate_fresh_city_lite_paired_input_bundle"
    city["claim_boundary"] = active["claim_boundary"]
    source_files = {
        "derivation_script_sha256": ROOT / "scripts" / "derive_t32_rivermark_city_lite.py",
        "dispatch_builder_sha256": ROOT / "scripts" / "build_t32_city_lite_c3_dispatch.py",
        "dispatch_loader_sha256": ROOT / "scripts" / "t32_c3_dispatch_loader.py",
        "candidate_discovery_runner_sha256": ROOT / "scripts" / "run_t32_c3_candidate_discovery.py",
        "forced_return_runner_sha256": ROOT / "scripts" / "run_t32_c3_forced_return_label.py",
        "paired_cohort_auditor_sha256": ROOT / "scripts" / "audit_t32_city_lite_c3_paired_cohort.py",
        "cpu_smoke_runner_sha256": ROOT / "scripts" / "smoke_t32_city_lite_pipeline.py",
        "runtime_admission_builder_sha256": ROOT / "scripts" / "build_t32_city_lite_runtime_admission.py",
        "runtime_admission_runner_sha256": ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py",
        "runtime_admission_reconciler_sha256": Path(__file__).resolve(),
        "paired_input_builder_sha256": ROOT / "scripts" / "build_t32_city_lite_c3_paired_inputs.py",
    }
    city["source_bindings"] = {key: _sha256(path) for key, path in source_files.items()}
    registry["rivermark_city_lite_v1"] = city
    registry["active_c3_execution"] = active
    registry["current_permission"] = permissions
    registry["updated_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(REGISTRY, registry)

    status_markdown = f"""# MD-QD-Swarm Current Status

Updated: 2026-07-15 Asia/Shanghai

`RIVERMARK_CITY_LITE_v1` runtime admission passed on consumed seed `{seed}`.
The replay completed U500 with all nine admission checks, no hidden leakage,
one Isaac process, retry zero, and durable parent-witnessed clean-exit evidence.
This is admission only, not opportunity headroom, C3 selector evidence, C4,
C5, validation, sealed-final, or a claim about full official Rivermark City.

Only fresh paired-input construction is currently open. The next source-bound
artifact must lock a new paired cohort and generate public/evaluator-hidden
targets, executable G0/G1 geometry contracts, current checkpoint bindings, and
command-only dispatch shards. No paired live action, collection, training, C4,
C5, validation, or sealed-final execution is permitted yet.
"""
    _atomic_text(STATUS_MD, status_markdown)
    return {"stage_result": stage_binding, "manifest": manifest_binding, "seed": seed}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-result", required=True, type=Path)
    args = parser.parse_args()
    try:
        payload = reconcile(args.stage_result)
    except (ReconcileError, OSError, TypeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
