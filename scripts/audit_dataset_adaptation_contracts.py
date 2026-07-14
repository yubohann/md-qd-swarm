"""Audit dataset adaptation contracts without starting training.

This script is intentionally conservative.  It checks whether the local files
needed for each dataset contract exist and records the current training status.
It does not mark any dataset as paper-ready.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class PathStatus:
    path: str
    exists: bool


@dataclass(frozen=True)
class DatasetContractAudit:
    dataset: str
    current_status: str
    evaluator_contract: str
    executor_contract: str
    baseline_rule: str
    allowed_now: str
    continue_rule: str
    evidence_paths: list[PathStatus]
    blockers: list[str]


def _rel(path: str) -> PathStatus:
    full = ROOT / path
    return PathStatus(path=path, exists=full.exists())


def _load_gate(path: str) -> dict[str, Any] | None:
    full = ROOT / path
    if not full.exists():
        return None
    try:
        data = json.loads(full.read_text(encoding="utf-8"))
    except Exception:
        return None
    gate = data.get("gate")
    return gate if isinstance(gate, dict) else None


def _contains(path: str, needle: str) -> bool:
    full = ROOT / path
    if not full.exists():
        return False
    try:
        return needle in full.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return False


def build_audit() -> dict[str, Any]:
    p0_gate = _load_gate(
        "paper_notes/abc_exec_20260626_P0_official_alignment_matrix_e2_k2/"
        "marvel_official_alignment_gate.json"
    )
    c_gate = _load_gate(
        "paper_notes/abc_exec_20260626_C_official_robust_alignment_e2_top1_modal_v2/"
        "marvel_official_alignment_gate.json"
    )

    marvel_p0_passed = bool(
        p0_gate
        and p0_gate.get("pass_official_explored_margin")
        and p0_gate.get("pass_weak_repertoire_gate")
        and p0_gate.get("pass_strong_repertoire_gate")
    )
    vmas_legacy_guard = _contains(
        "envs/public_adapters/vmas_adapter.py",
        "Legacy hand-written controller",
    )

    contracts = [
        DatasetContractAudit(
            dataset="MARVEL",
            current_status="active_first_priority",
            evaluator_contract="official TestWorker/checkpoint/maps_test metrics",
            executor_contract="SAC-compatible waypoint-heading executor; desc_prime must enter learned executor",
            baseline_rule="official checkpoint is strong reference; random/sobol/MAP-Elites/pyribs/DCRL as available",
            allowed_now="P0 diagnostics, learned-executor smoke, robust/modal archive audit",
            continue_rule="no b80/b120/b160 or 10-seed table until P0 and learned-executor gates pass",
            evidence_paths=[
                _rel("external/public_benchmarks/MARVEL/test_driver.py"),
                _rel("external/public_benchmarks/MARVEL/test_parameter.py"),
                _rel("external/public_benchmarks/MARVEL/utils/model.py"),
                _rel("external/public_benchmarks/MARVEL/maps_test"),
                _rel("scripts/run_marvel_official_alignment_gate.py"),
                _rel("scripts/run_marvel_b1_sequence_policy_smoke.py"),
                _rel("scripts/audit_marvel_c_robust_archive_contract.py"),
            ],
            blockers=[] if marvel_p0_passed else ["P0 official alignment is not passed"],
        ),
        DatasetContractAudit(
            dataset="GCBF+",
            current_status="wait",
            evaluator_contract="strong safety controller/shield reference pack",
            executor_contract="A/B/C small gate only after MARVEL; likely C if safety dominates",
            baseline_rule="GCBF+ is a strong safety reference, not a weak random baseline",
            allowed_now="contract inspection only",
            continue_rule="small fair A/B/C gate after MARVEL P0 path is defensible",
            evidence_paths=[
                _rel("paper_notes/swevo_reference_pack_2026-06-23/gcbfplus_qdrl_adapter_2026-06-24"),
                _rel("scripts/summarize_patch341_gcbf_safety_reference.py"),
            ],
            blockers=["blocked behind MARVEL P0"],
        ),
        DatasetContractAudit(
            dataset="S4",
            current_status="wait",
            evaluator_contract="S4 rescue dataset with closed-loop realized archive scripts",
            executor_contract="desc_prime must enter real control/executor layer; waypoint/hover-PD bridge is diagnostic only",
            baseline_rule="random/no-safety alone is insufficient for strong evidence",
            allowed_now="contract inspection and leakage-risk documentation only",
            continue_rule="small fair A/B/C gate after MARVEL; B may help route sequence, C may help safety/noise",
            evidence_paths=[
                _rel("datasets/s4_rescue_50x50x8_2026-06-23"),
                _rel("scripts/run_patch337_s4_closed_loop_realized_archive.py"),
                _rel("scripts/plan_patch339_s4_repeated_eval.py"),
            ],
            blockers=["blocked behind MARVEL P0", "must not use waypoint-only executor as paper method"],
        ),
        DatasetContractAudit(
            dataset="QDax/Brax",
            current_status="wait_support",
            evaluator_contract="standard QD/RL benchmark adapter from reference pack",
            executor_contract="descriptor-conditioned actor if used; otherwise support baseline only",
            baseline_rule="pyribs/QDax/DCRL-style baselines required",
            allowed_now="contract inspection only",
            continue_rule="support table only unless directly tied to MARVEL claim",
            evidence_paths=[
                _rel(
                    "paper_notes/swevo_reference_pack_2026-06-23/"
                    "qdax_brax_gymnasium_qdrl_adapter_2026-06-24"
                ),
                _rel("scripts/summarize_patch343_qdax_equal_budget.py"),
            ],
            blockers=["blocked behind MARVEL P0", "does not prove official MARVEL benchmark success"],
        ),
        DatasetContractAudit(
            dataset="MPE/VMAS",
            current_status="wait_appendix",
            evaluator_contract="VMAS adapter plus MPE/VMAS boundary audits",
            executor_contract="paper-facing runs must use RL/executor runner, not analytic action generator",
            baseline_rule="baseline leakage and repeated eval required",
            allowed_now="contract inspection only",
            continue_rule="small fair A/B/C gate after MARVEL; likely C if descriptor noise dominates",
            evidence_paths=[
                _rel("envs/public_adapters/vmas_adapter.py"),
                _rel("scripts/run_vmas_madr_qd_rl_smoke.py"),
                _rel("scripts/run_patch340_vmas_mpe_boundary_audit.py"),
            ],
            blockers=(
                ["blocked behind MARVEL P0"]
                if vmas_legacy_guard
                else [
                    "blocked behind MARVEL P0",
                    "VMAS legacy-controller guard text was not found",
                ]
            ),
        ),
    ]

    return {
        "schema": "md_qd_swarm_dataset_adaptation_contract_audit_v1",
        "marvel_p0_gate": p0_gate,
        "marvel_c_tiny_gate": c_gate,
        "marvel_p0_passed_for_scaleup": marvel_p0_passed,
        "training_scaleup_allowed_now": False,
        "global_decision": (
            "MARVEL remains first. Later datasets are limited to contract inspection "
            "until MARVEL P0 and learned-executor gates are defensible."
        ),
        "contracts": [asdict(item) for item in contracts],
    }


def write_markdown(audit: dict[str, Any], output: Path) -> None:
    rows: list[str] = [
        "# Dataset Adaptation Contract Audit",
        "",
        f"Schema: `{audit['schema']}`",
        "",
        f"MARVEL P0 passed for scale-up: `{audit['marvel_p0_passed_for_scaleup']}`",
        "",
        audit["global_decision"],
        "",
        "| Dataset | Status | Allowed now | Blockers | Missing evidence |",
        "|---|---|---|---|---|",
    ]
    for item in audit["contracts"]:
        missing = [
            path_status["path"]
            for path_status in item["evidence_paths"]
            if not path_status["exists"]
        ]
        rows.append(
            "| {dataset} | {status} | {allowed} | {blockers} | {missing} |".format(
                dataset=item["dataset"],
                status=item["current_status"],
                allowed=item["allowed_now"],
                blockers="<br>".join(item["blockers"]) if item["blockers"] else "none",
                missing="<br>".join(missing) if missing else "none",
            )
        )
    rows.extend(
        [
            "",
            "## Guard",
            "",
            "```text",
            "Do not start broad GCBF+/S4/QDax/Brax/MPE/VMAS training before MARVEL P0.",
            "Do not use later datasets to replace official MARVEL evidence.",
            "Do not use heuristic/waypoint-only controllers as learned executor evidence.",
            "```",
            "",
        ]
    )
    output.write_text("\n".join(rows), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        default="paper_notes/abc_exec_20260626_dataset_adaptation_contract_audit",
    )
    args = parser.parse_args()

    output_dir = (ROOT / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    audit = build_audit()
    (output_dir / "dataset_adaptation_contract_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_markdown(audit, output_dir / "dataset_adaptation_contract_audit.md")
    print(json.dumps({"output_dir": str(output_dir), "contracts": len(audit["contracts"])}, indent=2))


if __name__ == "__main__":
    main()
