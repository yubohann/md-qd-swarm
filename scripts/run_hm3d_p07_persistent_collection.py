"""Run multiple real P07 episodes under one Isaac application process."""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aerocity_method.contracts.io import (  # noqa: E402
    canonical_sha256,
    require_identifier,
    require_sha256,
    write_json_atomic,
)

PLAN_SCHEMA_VERSION = "hm3d-p07-persistent-collection-plan-v1"
RESULT_SCHEMA_VERSION = "hm3d-p07-persistent-collection-v1"
_FORBIDDEN_WORKER_ARGUMENTS = {
    "--headless",
    "--device",
    "--enable_cameras",
    "--experience",
}


@dataclass(frozen=True, slots=True)
class CollectionRun:
    run_id: str
    runner_arguments: tuple[str, ...]
    output_path: Path


def _load_worker_module() -> Any:
    path = ROOT / "scripts" / "run_hm3d_p07_exploration_episode.py"
    spec = importlib.util.spec_from_file_location("hm3d_p07_persistent_worker", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load the P07 worker module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_plan(path: Path) -> tuple[CollectionRun, ...]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != PLAN_SCHEMA_VERSION:
        raise ValueError("persistent collection plan schema mismatch")
    raw_runs = payload.get("runs")
    if not isinstance(raw_runs, list) or not raw_runs:
        raise ValueError("persistent collection plan requires at least one run")
    runs: list[CollectionRun] = []
    for index, raw in enumerate(raw_runs):
        if not isinstance(raw, dict) or set(raw) != {"run_id", "runner_arguments"}:
            raise ValueError(f"runs[{index}] fields are invalid")
        run_id = require_identifier(raw["run_id"], f"runs[{index}].run_id")
        values = raw["runner_arguments"]
        if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
            raise ValueError(f"runs[{index}].runner_arguments must be a string list")
        arguments = tuple(values)
        if any(value in _FORBIDDEN_WORKER_ARGUMENTS for value in arguments):
            raise ValueError("worker runs cannot override the shared Isaac application")
        if arguments.count("--output") != 1:
            raise ValueError("each worker run must declare exactly one --output")
        output_index = arguments.index("--output")
        if output_index + 1 >= len(arguments):
            raise ValueError("worker --output lacks a path")
        runs.append(CollectionRun(run_id, arguments, Path(arguments[output_index + 1]).resolve()))
    if len({run.run_id for run in runs}) != len(runs):
        raise ValueError("persistent collection run_id values must be unique")
    if len({run.output_path for run in runs}) != len(runs):
        raise ValueError("persistent collection outputs must be unique")
    return tuple(runs)


def _validated_worker_summary(run: CollectionRun) -> dict[str, Any]:
    payload = json.loads(run.output_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("P07 worker output must be an object")
    supplied_hash = require_sha256(payload.get("runtime_record_sha256"), "runtime record hash")
    unsigned = dict(payload)
    unsigned.pop("runtime_record_sha256", None)
    if canonical_sha256(unsigned) != supplied_hash:
        raise ValueError("P07 worker output content hash mismatch")
    decisions = payload.get("decisions")
    transitions = payload.get("single_rl_training_transitions")
    decision_count = len(decisions) if isinstance(decisions, list) else 0
    transition_count = len(transitions) if isinstance(transitions, list) else 0
    return {
        "run_id": run.run_id,
        "output_path": str(run.output_path),
        "runtime_record_sha256": supplied_hash,
        "status": payload.get("status"),
        "scene_id": payload.get("scene_id"),
        "strategy": payload.get("strategy"),
        "decision_count": decision_count,
        "transition_count": transition_count,
        "elapsed_physics_s": payload.get("elapsed_physics_s", 0.0),
        "wall_s": payload.get("runtime_performance", {}).get("total_wall_s", 0.0),
        "auc": payload.get("metric_report", {}).get(
            "explored_free_flight_volume_auc_time", 0.0
        ),
        "final_coverage": payload.get("metric_report", {}).get(
            "final_coverage_at_budget", 0.0
        ),
    }


def parse_args() -> argparse.Namespace:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-json", required=True, type=Path)
    parser.add_argument("--manifest-output", required=True, type=Path)
    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args()


def main(args: argparse.Namespace, simulation_app: Any) -> int:
    import torch
    from isaacsim.core.api import SimulationContext

    worker = _load_worker_module()
    runs = _load_plan(args.plan_json.expanduser().resolve())
    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    failed = 0
    for run in runs:
        print(
            json.dumps(
                {"status": "COLLECTION_RUN_STARTED", "run_id": run.run_id}, sort_keys=True
            ),
            flush=True,
        )
        worker_args = worker.parse_args(run.runner_arguments)
        worker_args.device = args.device
        try:
            exit_code = worker.main(worker_args, simulation_app)
        except BaseException as error:
            failed += 1
            exit_code = 2
            worker._write_failure(worker_args, error)
            traceback.print_exc()
        finally:
            SimulationContext.clear_instance()
            simulation_app.update()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        try:
            summary = _validated_worker_summary(run)
        except BaseException as error:
            failed += int(exit_code == 0)
            summary = {
                "run_id": run.run_id,
                "output_path": str(run.output_path),
                "status": "OUTPUT_VALIDATION_FAILED",
                "error": f"{type(error).__name__}: {error}",
            }
        summary["exit_code"] = exit_code
        rows.append(summary)
        print(
            json.dumps(
                {
                    "status": "COLLECTION_RUN_FINISHED",
                    "run_id": run.run_id,
                    "exit_code": exit_code,
                    "worker_status": summary.get("status"),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        if exit_code != 0:
            # An exception may leave a partially constructed USD stage or
            # SimulationContext behind. Reusing that same Isaac process made
            # the following run hang without trustworthy evidence.
            break
    manifest = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "status": "COLLECTION_COMPLETE" if failed == 0 else "COLLECTION_HAS_FAILURES",
        "claim_limit": (
            "Train-only real P07 collection manifest. Gradient updates are not physical "
            "interactions; every indexed transition remains bound to its original CF2X receipt."
        ),
        "plan_sha256": canonical_sha256(json.loads(args.plan_json.read_text(encoding="utf-8"))),
        "isaac_process_count": 1,
        "episode_count": len(rows),
        "planned_episode_count": len(runs),
        "aborted_episode_count": len(runs) - len(rows),
        "failed_episode_count": failed,
        "real_decision_count": sum(int(row.get("transition_count", 0)) for row in rows),
        "total_physics_s": sum(float(row.get("elapsed_physics_s", 0.0)) for row in rows),
        "total_worker_wall_s": sum(float(row.get("wall_s", 0.0)) for row in rows),
        "batch_wall_s": time.perf_counter() - started,
        "runs": rows,
    }
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    write_json_atomic(args.manifest_output.expanduser().resolve(), manifest)
    print(json.dumps({"status": manifest["status"], "manifest": str(args.manifest_output)}))
    return 0 if failed == 0 else 2


def _entrypoint() -> int:
    from isaaclab.app import AppLauncher

    args = parse_args()
    app = AppLauncher(args)
    try:
        return main(args, app.app)
    finally:
        app.app.close()


if __name__ == "__main__":
    raise SystemExit(_entrypoint())
