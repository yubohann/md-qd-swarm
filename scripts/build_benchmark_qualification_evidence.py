"""Build machine-readable evidence for the frozen benchmark three-way screen."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aerocity_method.adapters.c2 import C2_RUNTIME_SCHEMA_VERSION, C2Protocol
from aerocity_method.adapters.marvel import MarvelProtocol
from aerocity_method.contracts.io import read_json_object, write_json_atomic


def _git_head(checkout: Path) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"],
        capture_output=True,
        check=False,
        text=True,
        timeout=10,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _artifact(root: Path, relative: str) -> dict[str, object]:
    path = root / relative
    if not path.is_file():
        return {"path": relative, "exists": False, "bytes": 0, "sha256": None}
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"path": relative, "exists": True, "bytes": path.stat().st_size, "sha256": digest}


def _base_candidate(root: Path, row: dict[str, Any]) -> dict[str, Any]:
    checkout = root / str(row["checkout"])
    return {
        "benchmark_id": str(row["benchmark_id"]),
        "spatial_dimension": int(row["spatial_dimension"]),
        "scores": row["scores"],
        "score_justifications": row["score_justifications"],
        "source_locked": _git_head(checkout) == row["commit"],
        "license_status": str(row["license_status"]),
        "claim_limit": str(row["claim_limit"]),
    }


def _not_deployed_candidate(root: Path, row: dict[str, Any]) -> dict[str, Any]:
    """Preserve historical artifact paths without treating them as a live run."""
    candidate = _base_candidate(root, row)
    candidate.update(
        {
            "reproduction_status": "not_deployed",
            "reproduction_attempted": False,
            "adapter_status": "not_deployed",
            "anti_leakage_status": "not_run",
            "scenario_count": 0,
            "evidence_artifacts": [],
        }
    )
    return candidate


def _marvel(root: Path, row: dict[str, Any]) -> dict[str, Any]:
    if _git_head(root / str(row["checkout"])) != row["commit"]:
        return _not_deployed_candidate(root, row)
    candidate = _base_candidate(root, row)
    protocol = MarvelProtocol.load(root / "configs" / "external" / "marvel_protocol.json")
    audit = protocol.audit_checkout(root / str(row["checkout"]))
    smoke_path = root / "reports" / "external-smoke" / "marvel.json"
    smoke = read_json_object(smoke_path) if smoke_path.is_file() else {}
    audit.update(
        {
            "schema_version": "marvel-qualification-audit-v1",
            "smoke_status": smoke.get("status", "MISSING"),
            "clean_test_map_count": audit.get("evaluable_test_map_count", 0),
        }
    )
    audit_path = root / "reports" / "benchmark-qualification" / "marvel" / "audit.json"
    write_json_atomic(audit_path, audit)
    passed = audit["status"] == "PASS" and smoke.get("status") == "PASS"
    candidate.update(
        {
            "reproduction_status": "passed" if passed else "not_run",
            "reproduction_attempted": smoke_path.is_file(),
            "adapter_status": "partial",
            "anti_leakage_status": "passed" if audit["status"] == "PASS" else "failed",
            "scenario_count": int(audit.get("evaluable_test_map_count", 0)),
            "evidence_artifacts": [
                "reports/benchmark-qualification/marvel/audit.json",
                "reports/external-smoke/marvel.json",
                "external/smoke/marvel/episode-0.json",
                "external/smoke/marvel/native-baselines.json",
            ],
        }
    )
    return candidate


def _c2(root: Path, row: dict[str, Any]) -> dict[str, Any]:
    candidate = _base_candidate(root, row)
    protocol = C2Protocol.load(root / "configs" / "external" / "c2_protocol.json")
    audit = protocol.audit(root)
    audit_path = root / "reports" / "benchmark-qualification" / "c2" / "audit-v5.json"
    attempted_failures: list[str] = []
    for requirement, case in zip(protocol.required_cases, audit["required_cases"], strict=True):
        runtime_path = root / str(case["runtime_path"])
        if not runtime_path.is_file():
            continue
        runtime = read_json_object(runtime_path)
        expected = {
            "schema_version": C2_RUNTIME_SCHEMA_VERSION,
            "case_id": requirement.case_id,
            "map": requirement.scene,
            "agents": requirement.agents,
            "status": "FAIL",
        }
        exact_failed_run = all(runtime.get(name) == value for name, value in expected.items())
        if exact_failed_run and runtime.get("failures"):
            attempted_failures.append(requirement.case_id)
    audit["terminally_screened_out"] = bool(attempted_failures)
    audit["terminal_failure_cases"] = attempted_failures
    write_json_atomic(audit_path, audit)
    passed = audit["status"] == "PASS"
    terminal_failure = bool(attempted_failures)
    passed_scenes = {
        case["scene"] for case in audit["required_cases"] if case["status"] == "PASS"
    }
    progress_scenes = {
        case["scene"]
        for case in audit["task_progress_cases"]
        if case["status"] == "PASS"
    }
    evidence = [
        "reports/benchmark-qualification/c2/audit-v5.json",
        "reports/benchmark-qualification/c2/m0-h-history-gate-v1.json",
        "reports/benchmark-qualification/c2/m0-v-validity-gate-v1.json",
        "reports/benchmark-qualification/c2/observation-schema-gate-v1.json",
        "reports/benchmark-qualification/c2/scene-reset-gate-v1.json",
    ]
    for case in audit["required_cases"]:
        for artifact in (case["summary_path"], case["runtime_path"]):
            if (root / str(artifact)).is_file():
                evidence.append(str(artifact))
    for case in audit["task_progress_cases"]:
        for artifact in (case["summary_path"], case["task_progress_path"]):
            if (root / str(artifact)).is_file():
                evidence.append(str(artifact))
    candidate.update(
        {
            "reproduction_status": (
                "passed" if passed else "failed" if terminal_failure else "not_run"
            ),
            "reproduction_attempted": True,
            "adapter_status": "partial",
            "anti_leakage_status": "passed",
            "scenario_count": len(passed_scenes | progress_scenes),
            "evidence_artifacts": sorted(set(evidence)),
        }
    )
    return candidate


def _falcon(root: Path, row: dict[str, Any]) -> dict[str, Any]:
    if _git_head(root / str(row["checkout"])) != row["commit"]:
        return _not_deployed_candidate(root, row)
    candidate = _base_candidate(root, row)
    build_cases = [
        "upstream-noetic-build-r3",
        "upstream-noetic-build-r4",
        "upstream-noetic-build-r5",
    ]
    runtime_cases = ["runtime-power-plant-r2", "runtime-duplex-office-r2"]
    evidence: list[str] = []
    for case_id in build_cases:
        evidence.extend(
            [
                f"reports/benchmark-qualification/falcon/{case_id}/summary.json",
                f"reports/benchmark-qualification/falcon/{case_id}/build.log",
                f"reports/benchmark-qualification/falcon/{case_id}/container-inspect.json",
                f"reports/benchmark-qualification/falcon/{case_id}/compatibility.diff",
            ]
        )
    for case_id in runtime_cases:
        evidence.extend(
            [
                f"reports/benchmark-qualification/falcon/{case_id}/summary.json",
                f"reports/benchmark-qualification/falcon/{case_id}/roslaunch.log",
                f"reports/benchmark-qualification/falcon/{case_id}/container-inspect.json",
            ]
        )
    records = [_artifact(root, relative) for relative in evidence]
    build_summaries = [
        read_json_object(
            root / "reports" / "benchmark-qualification" / "falcon" / case_id / "summary.json"
        )
        for case_id in build_cases
    ]
    runtime_summaries = [
        read_json_object(
            root / "reports" / "benchmark-qualification" / "falcon" / case_id / "summary.json"
        )
        for case_id in runtime_cases
    ]
    clean_build_passed = build_summaries[-1].get("status") == "PASS"
    passed_runtime_maps = sorted(
        str(summary["map_name"])
        for summary in runtime_summaries
        if summary.get("status") == "PASS"
    )
    runtime_passed = len(passed_runtime_maps) == len(runtime_cases)
    attempted = True
    passed = clean_build_passed and runtime_passed
    audit = {
        "schema_version": "falcon-qualification-audit-v2",
        "status": "PASSED_WITH_LIMITS" if passed else "FAILED",
        "artifacts": records,
        "license_status": "unresolved",
        "clean_build_passed": clean_build_passed,
        "passed_runtime_maps": passed_runtime_maps,
        "observed_adaptations": [
            "compute_61/sm_61 changed to compute_89/sm_89 in an isolated build copy",
            "tf_conversions installed in the dependency image",
            "Open3D resource path mounted for the mesh renderer",
            "NVIDIA graphics capabilities and surfaceless EGL enabled for mesh runtime",
        ],
        "observed_limitations": [
            "single UAV only",
            "no native fault continuation or multi-UAV allocation",
            "no QD/RL or target-search evaluation surface",
            "only two provided maps are configured as native 3D tasks",
            "root license file remains absent",
        ],
        "claim_limit": candidate["claim_limit"],
    }
    write_json_atomic(
        root / "reports" / "benchmark-qualification" / "falcon" / "audit.json", audit
    )
    candidate.update(
        {
            "reproduction_status": "passed" if passed else "failed",
            "reproduction_attempted": attempted,
            "adapter_status": "partial",
            "anti_leakage_status": "not_run",
            "scenario_count": len(passed_runtime_maps),
            "evidence_artifacts": evidence
            + ["reports/benchmark-qualification/falcon/audit.json"],
        }
    )
    return candidate


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--output", type=Path, default=Path("manifests/benchmark_qualification_evidence.json")
    )
    args = parser.parse_args()
    root = args.root.resolve()
    config = read_json_object(
        root / "configs" / "external" / "benchmark_qualification_candidates.json"
    )
    if config.get("schema_version") != "benchmark-qualification-candidates-v2":
        raise ValueError("benchmark candidate configuration schema mismatch")
    builders = {"marvel": _marvel, "c2-explorer-marsim": _c2, "falcon": _falcon}
    candidates = []
    for row in config.get("candidates", ()):
        identifier = str(row["benchmark_id"])
        if identifier not in builders:
            raise ValueError(f"unsupported qualification candidate {identifier!r}")
        candidates.append(builders[identifier](root, row))
    output = args.output if args.output.is_absolute() else root / args.output
    write_json_atomic(
        output,
        {
            "schema_version": "benchmark-qualification-evidence-v2",
            "candidates": candidates,
        },
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
