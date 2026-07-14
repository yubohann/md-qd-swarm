"""Build a train-side C1b matched-public-state fixed-slate live smoke.

The descriptor-conditioned Actor is evaluated offline on an immutable slate.
Two descriptors that select different semantic actions are then replayed from
the same source episode and forced through the live route executor.  This is a
construction/lineage smoke only: it is not C3, RL, formal descriptor causality,
or a QD archive result.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCHEMA_V1 = "md_qd_swarm_t32_c1b_live_fixed_slate_smoke_manifest_v1"
SCHEMA_V2 = "md_qd_swarm_t32_c1b_live_fixed_slate_smoke_manifest_v2"
SCHEMA = SCHEMA_V2
DEFAULT_VISUAL_SAFE_RUNNER = ROOT / "scripts" / "run_t32_c2b_v3_external_contact_live.py"


def _semantic_action_id(value: Any) -> str:
    """Remove descriptor-token labels without importing the PyTorch trainer."""

    parts = str(value or "").split("|")
    return "|".join("d*" if re.fullmatch(r"d-?\d+", part) else part for part in parts)


def read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"JSONL line {line_no} is not an object: {path}")
            rows.append(value)
    return rows


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_sha(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def as_int(value: Any, default: int = -1) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def report_for(gate: dict[str, Any], *, context: str, update: int) -> dict[str, Any]:
    matches = [
        dict(row)
        for row in list(gate.get("candidate_action_decision_reports") or [])
        if str(row.get("t32_candidate_action_decision_context", row.get("decision_context", ""))) == context
        and as_int(row.get("t32_candidate_action_decision_policy_update_index", row.get("decision_update_index")))
        == update
    ]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one source decision report for {context}@U{update}, found {len(matches)}")
    return matches[0]


def select_token_pair(block: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    tokens = sorted((dict(row) for row in list(block.get("tokens") or [])), key=lambda row: as_int(row.get("token")))
    by_index: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in tokens:
        by_index[as_int(row.get("blended_selected_index"))].append(row)
    valid = {index: rows for index, rows in by_index.items() if index >= 0 and rows}
    if len(valid) < 2:
        raise ValueError("sensitivity block does not expose two descriptor-conditioned blended actions")
    # Prefer the two most-supported semantic choices, then the lowest token in
    # each group.  This avoids choosing an isolated numerical flip.
    groups = sorted(valid.items(), key=lambda item: (-len(item[1]), item[0]))[:2]
    return min(groups[0][1], key=lambda row: as_int(row.get("token"))), min(
        groups[1][1], key=lambda row: as_int(row.get("token"))
    )


def build(
    *,
    dataset_report_path: Path,
    sensitivity_path: Path,
    training_report_path: Path,
    output_path: Path,
    min_seeds: int,
    post_decision_updates: int,
    visual_safe_runner_path: Path,
) -> dict[str, Any]:
    dataset_report = read(dataset_report_path)
    sensitivity = read(sensitivity_path)
    training_report = read(training_report_path)
    if dataset_report.get("gate_status") != "pass_c1b_diverse_fixed_slate_proxy_dataset":
        raise ValueError("C1b fixed-slate dataset is not eligible")
    if sensitivity.get("gate_status") != "pass_c1b_fixed_slate_actor_sensitivity_live_smoke_construction_only":
        raise ValueError("C1b fixed-slate sensitivity gate does not permit live smoke construction")
    if sensitivity.get("dataset_report_sha256") != sha(dataset_report_path):
        raise ValueError("sensitivity artifact is not bound to the supplied dataset report")
    if sensitivity.get("training_report_sha256") != sha(training_report_path):
        raise ValueError("sensitivity artifact is not bound to the supplied training report")
    dataset_path = Path(str(dataset_report["output_jsonl"])).resolve()
    if not dataset_path.is_file() or dataset_report.get("output_jsonl_sha256") != sha(dataset_path):
        raise ValueError("C1b dataset JSONL is missing or stale")
    checkpoint = Path(str(training_report["trained_checkpoint"])).resolve()
    if not checkpoint.is_file() or sensitivity.get("candidate_actor_checkpoint_sha256") != sha(checkpoint):
        raise ValueError("C1b Actor checkpoint is missing or stale")

    dataset_rows: dict[tuple[str, int], dict[str, Any]] = {}
    descriptors: dict[tuple[str, int], list[float]] = {}
    for row in read_jsonl(dataset_path):
        key = (str(row.get("candidate_set_hash") or ""), as_int(row.get("density_descriptor_pool_index")))
        dataset_rows[key] = row
        descriptors[key] = [float(value) for value in list(row.get("desc_prime") or [])]

    eligible = [
        dict(block)
        for block in list(sensitivity.get("blocks") or [])
        if bool(block.get("blended_selector_descriptor_sensitive"))
        and str(block.get("decision_context")) in {"runtime_retask", "post_confirm"}
    ]
    by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for block in eligible:
        by_seed[as_int(block.get("seed"))].append(block)
    selected: list[dict[str, Any]] = []
    for seed in sorted(by_seed):
        blocks = sorted(
            by_seed[seed],
            key=lambda block: (
                0 if str(block.get("decision_context")) == "runtime_retask" else 1,
                as_int(block.get("decision_update_index")),
                str(block.get("candidate_set_hash")),
            ),
        )
        selected.append(blocks[0])
    if len(selected) < min_seeds:
        raise ValueError(f"only {len(selected)} distinct eligible seeds; require {min_seeds}")
    selected = selected[:min_seeds]

    jobs: list[dict[str, Any]] = []
    for block_index, block in enumerate(selected):
        dataset_hash = str(block["candidate_set_hash"])
        token_a, token_b = select_token_pair(block)
        source_row = dataset_rows.get((dataset_hash, as_int(token_a.get("token"))))
        if source_row is None:
            raise ValueError(f"missing source dataset row for fixed slate {dataset_hash}")
        source_gate_path = Path(str(source_row["source_actoroff_gate"])).resolve()
        if not source_gate_path.is_file() or source_row.get("source_actoroff_gate_sha256") != sha(source_gate_path):
            raise ValueError(f"source actor-off gate is missing or stale: {source_gate_path}")
        source_gate = read(source_gate_path)
        source_execution_ok = bool(
            source_gate.get("gate_status") == "matrix_row_complete"
            and source_gate.get("matrix_row_execution_ok") is True
            and source_gate.get("external_contact_gate_pass") is True
            and source_gate.get("video_export_allowed") is True
            and source_gate.get("quality_safety_rejected") is False
        )
        if not source_execution_ok:
            raise ValueError(f"source actor-off row did not pass execution/contact/visual gates: {source_gate_path}")
        context = str(block["decision_context"])
        update = as_int(block["decision_update_index"])
        source_report = report_for(source_gate, context=context, update=update)
        source_actions = [dict(value) for value in list(source_report.get("candidate_actions") or [])]
        semantic_to_live: dict[str, str] = {}
        for action in source_actions:
            action_id = str(action.get("action_id") or "")
            semantic = _semantic_action_id(action_id)
            if semantic in semantic_to_live and semantic_to_live[semantic] != action_id:
                raise ValueError(f"non-unique semantic action in live source slate: {semantic}")
            semantic_to_live[semantic] = action_id
        row_plan_path = source_gate_path.parent / "c2b_v2_actoroff_row_plan.json"
        row_plan = read(row_plan_path)
        source_command = [str(value) for value in list(row_plan.get("command") or [])]
        if len(source_command) < 2:
            raise ValueError(f"source actor-off row plan has no executable command: {row_plan_path}")
        runtime_path = Path(source_command[0]).resolve()
        parent_runner_path = Path(source_command[1]).resolve()
        runner_path = visual_safe_runner_path.resolve()
        if not runtime_path.is_file() or not parent_runner_path.is_file() or not runner_path.is_file():
            raise ValueError("source runtime or visual-safe runner is absent")
        source_command[1] = str(runner_path)

        arms: list[dict[str, Any]] = []
        for arm_name, token_row in (("descriptor_a", token_a), ("descriptor_b", token_b)):
            token = as_int(token_row.get("token"))
            data_row = dataset_rows.get((dataset_hash, token))
            if data_row is None:
                raise ValueError(f"missing descriptor row token={token} for fixed slate {dataset_hash}")
            selected_index = as_int(token_row.get("blended_selected_index"))
            candidates = list(data_row.get("candidate_actions") or [])
            if not 0 <= selected_index < len(candidates):
                raise ValueError("blended selected index is outside fixed slate")
            semantic_action = _semantic_action_id(candidates[selected_index].get("action_id", ""))
            live_action = semantic_to_live.get(semantic_action)
            if not live_action:
                raise ValueError(f"descriptor-selected semantic action is absent from source live slate: {semantic_action}")
            arms.append(
                {
                    "arm": arm_name,
                    "descriptor_token": token,
                    "descriptor": descriptors[(dataset_hash, token)],
                    "descriptor_hash": canonical_sha(descriptors[(dataset_hash, token)]),
                    "blended_selected_index": selected_index,
                    "dataset_action_id": str(candidates[selected_index].get("action_id") or ""),
                    "semantic_action_id": semantic_action,
                    "live_forced_action_id": live_action,
                    "authority_alpha": float(token_row.get("authority_alpha", 0.0)),
                }
            )
        if arms[0]["semantic_action_id"] == arms[1]["semantic_action_id"]:
            raise ValueError("selected descriptor pair does not change the semantic action")
        public_manifest = Path(str(source_gate["public_manifest"])).resolve()
        hidden_manifest = Path(str(source_gate.get("hidden_manifest_evaluator_only") or source_gate.get("hidden_manifest"))).resolve()
        if not public_manifest.is_file() or not hidden_manifest.is_file():
            raise ValueError("source public/hidden manifest is absent")
        horizon = update + post_decision_updates
        jobs.append(
            {
                "job_id": f"c1b_fixedslate_seed_{as_int(block['seed'])}_{context}_u{update}",
                "block_index": block_index,
                "seed": as_int(block["seed"]),
                "scenario_cell_id": "G1T1",
                "decision_context": context,
                "decision_update_index": update,
                "post_decision_updates": post_decision_updates,
                "outcome_horizon_updates": horizon,
                "source_dataset_candidate_set_hash": dataset_hash,
                "source_live_candidate_set_hash": str(source_report.get("candidate_set_hash") or ""),
                "source_public_state_hash": str(source_report.get("public_state_hash") or ""),
                "source_semantic_slate": sorted(semantic_to_live),
                "source_semantic_slate_hash": canonical_sha(sorted(semantic_to_live)),
                "source_actoroff_gate": str(source_gate_path),
                "source_actoroff_gate_sha256": sha(source_gate_path),
                "source_row_plan": str(row_plan_path),
                "source_row_plan_sha256": sha(row_plan_path),
                "runtime_interpreter": {"path": str(runtime_path), "sha256": sha(runtime_path)},
                "visual_safe_runner": {"path": str(runner_path), "sha256": sha(runner_path)},
                "execution_amendment": {
                    "parent_visual_runner": {"path": str(parent_runner_path), "sha256": sha(parent_runner_path)},
                    "visual_guard_buffer_m": 0.02,
                    "visual_guard_effective_clearance_m": 0.77,
                    "visual_gate_threshold_m": 0.75,
                    "external_contact_threshold_n": 0.20,
                    "scientific_parameters_changed": False,
                },
                "source_command": source_command,
                "public_manifest": str(public_manifest),
                "public_manifest_sha256": sha(public_manifest),
                "hidden_manifest": str(hidden_manifest),
                "hidden_manifest_sha256": sha(hidden_manifest),
                "arms": arms,
            }
        )

    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "study_id": "t32_c1b_live_fixed_slate_route_smoke_train_innerdev_20260711",
        "dataset_report": {"path": str(dataset_report_path), "sha256": sha(dataset_report_path)},
        "dataset_jsonl": {"path": str(dataset_path), "sha256": sha(dataset_path)},
        "training_report": {"path": str(training_report_path), "sha256": sha(training_report_path)},
        "actor_checkpoint": {"path": str(checkpoint), "sha256": sha(checkpoint)},
        "sensitivity_gate": {"path": str(sensitivity_path), "sha256": sha(sensitivity_path)},
        "execution": {
            "parallel_jobs": 4,
            "maximum_retries_per_row": 1,
            "expected_job_count": len(jobs),
            "expected_row_count": len(jobs) * 2,
            "row_timeout_sec": 1800,
        },
        "visual_contract": {
            "external_contact_threshold_n": 0.20,
            "visual_min_separation_m": 0.75,
            "visual_guard_buffer_m": 0.02,
            "visual_guard_effective_clearance_m": 0.77,
            "gate_may_not_be_lowered": True,
        },
        "jobs": jobs,
        "permissions": {
            "c1b_live_fixed_slate_smoke": True,
            "c3": False,
            "c4": False,
            "formal_descriptor_causality": False,
            "formal_qd_score": False,
            "validation64": False,
            "blind128": False,
        },
        "claim_boundary": [
            "The Actor consumes descriptor tokens only during offline selection on a frozen train-side CandidateSet.",
            "Live matched replay forces the selected source action and tests route lineage, physical response, and safety.",
            "A pass is a C1b construction smoke, not C3/RL, formal descriptor causality, QD archive closure, or paper-main evidence.",
        ],
    }
    payload["payload_sha256"] = canonical_sha(payload)
    dump(output_path, payload)
    return payload


def validate(path: Path) -> dict[str, Any]:
    manifest = read(path)
    if manifest.get("schema") not in {SCHEMA_V1, SCHEMA_V2}:
        raise ValueError("unexpected C1b live fixed-slate manifest schema")
    recorded = str(manifest.get("payload_sha256") or "")
    unsigned = dict(manifest)
    unsigned.pop("payload_sha256", None)
    if recorded != canonical_sha(unsigned):
        raise ValueError("C1b live fixed-slate manifest payload hash is stale")
    execution = dict(manifest.get("execution") or {})
    jobs = list(manifest.get("jobs") or [])
    if as_int(execution.get("expected_job_count")) != len(jobs) or as_int(execution.get("expected_row_count")) != len(jobs) * 2:
        raise ValueError("C1b live fixed-slate manifest row counts are inconsistent")
    for job in jobs:
        if len(list(job.get("arms") or [])) != 2:
            raise ValueError("every C1b fixed-slate job must contain exactly two descriptor arms")
        if len({str(arm.get("semantic_action_id")) for arm in job["arms"]}) != 2:
            raise ValueError("descriptor arms must select different semantic actions")
        for key in ("source_actoroff_gate", "source_row_plan", "public_manifest", "hidden_manifest"):
            path_value = Path(str(job[key])).resolve()
            if not path_value.is_file() or sha(path_value) != str(job[f"{key}_sha256"]):
                raise ValueError(f"bound source artifact is absent or stale: {key}")
        for key in ("runtime_interpreter", "visual_safe_runner"):
            binding = dict(job[key])
            path_value = Path(str(binding["path"])).resolve()
            if not path_value.is_file() or sha(path_value) != str(binding["sha256"]):
                raise ValueError(f"bound runtime artifact is absent or stale: {key}")
        if manifest.get("schema") == SCHEMA_V2:
            amendment = dict(job.get("execution_amendment") or {})
            if (
                float(amendment.get("visual_guard_buffer_m", -1.0)) != 0.02
                or float(amendment.get("visual_guard_effective_clearance_m", -1.0)) != 0.77
                or float(amendment.get("visual_gate_threshold_m", -1.0)) != 0.75
                or float(amendment.get("external_contact_threshold_n", -1.0)) != 0.20
                or amendment.get("scientific_parameters_changed") is not False
            ):
                raise ValueError("C1b-v2 visual execution amendment is missing or permissive")
            source_command = [str(value) for value in list(job.get("source_command") or [])]
            if len(source_command) < 2 or Path(source_command[1]).resolve() != Path(str(job["visual_safe_runner"]["path"])).resolve():
                raise ValueError("C1b-v2 source command does not use the bound visual-safe runner")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build")
    build_parser.add_argument("--dataset-report", required=True)
    build_parser.add_argument("--sensitivity-gate", required=True)
    build_parser.add_argument("--training-report", required=True)
    build_parser.add_argument("--output", required=True)
    build_parser.add_argument("--min-seeds", type=int, default=4)
    build_parser.add_argument("--post-decision-updates", type=int, default=12)
    build_parser.add_argument("--visual-safe-runner", default=str(DEFAULT_VISUAL_SAFE_RUNNER))
    validate_parser = sub.add_parser("validate")
    validate_parser.add_argument("--job-manifest", required=True)
    args = parser.parse_args()
    if args.command == "build":
        result = build(
            dataset_report_path=Path(args.dataset_report).resolve(),
            sensitivity_path=Path(args.sensitivity_gate).resolve(),
            training_report_path=Path(args.training_report).resolve(),
            output_path=Path(args.output).resolve(),
            min_seeds=int(args.min_seeds),
            post_decision_updates=int(args.post_decision_updates),
            visual_safe_runner_path=Path(args.visual_safe_runner).resolve(),
        )
        print(json.dumps({"payload_sha256": result["payload_sha256"], "jobs": len(result["jobs"]), "rows": len(result["jobs"]) * 2}, sort_keys=True))
    else:
        result = validate(Path(args.job_manifest).resolve())
        print(json.dumps({"payload_sha256": result["payload_sha256"], "jobs": len(result["jobs"])}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
