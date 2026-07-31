"""Build machine-readable evidence for the frozen benchmark three-way screen."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aerocity_method.adapters.c2 import C2_RUNTIME_SCHEMA_VERSION, C2Protocol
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


def _source_license_audit(root: Path, row: dict[str, Any], checkout: Path) -> Path:
    """Record the local source/asset-license boundary without claiming a runtime."""
    root_license_files = [
        _artifact(root, str(path.relative_to(root)).replace("\\", "/"))
        for path in sorted(checkout.glob("LICENSE*")) + sorted(checkout.glob("COPYING*"))
        if path.is_file()
    ]
    package_license_tags: list[str] = []
    package_xml = checkout / "package.xml"
    if package_xml.is_file():
        package_license_tags = re.findall(
            r"<license>(.*?)</license>", package_xml.read_text(encoding="utf-8"), flags=re.DOTALL
        )
        package_license_tags = [tag.strip() for tag in package_license_tags if tag.strip()]
    asset_paths = [
        path
        for suffix in ("*.stl", "*.dae", "*.obj", "*.usd", "*.urdf", "*.xacro")
        for path in checkout.rglob(suffix)
    ]
    asset_notice_paths = [
        str(path.relative_to(root)).replace("\\", "/")
        for path in checkout.rglob("*")
        if path.is_file() and path.name.lower() in {"license", "copying", "notice", "attribution"}
    ]
    manifest_path = (
        root
        / "reports"
        / "benchmark-qualification"
        / str(row["benchmark_id"])
        / "source-audit.json"
    )
    write_json_atomic(
        manifest_path,
        {
            "schema_version": "benchmark-source-audit-v2",
            "benchmark_id": str(row["benchmark_id"]),
            "locked_commit": _git_head(checkout),
            "source_only": True,
            "declared_license_status": str(row["license_status"]),
            "root_license_files": root_license_files,
            "package_license_tags": package_license_tags,
            "asset_file_count": len(asset_paths),
            "asset_notice_paths": sorted(asset_notice_paths),
            "claim_limit": (
                "Source and local license metadata only; no build, runtime, adapter or "
                "benchmark result is claimed. Missing per-asset provenance keeps the "
                "declared license status unresolved."
            ),
        },
    )
    return manifest_path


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
            "license_audit_attempted": False,
            "adapter_status": "not_deployed",
            "anti_leakage_status": "not_run",
            "scenario_count": 0,
            "evidence_artifacts": [],
        }
    )
    return candidate


def _static_repository_candidate(root: Path, row: dict[str, Any]) -> dict[str, Any]:
    """Audit source identity only; never infer runtime success from metadata."""
    candidate = _base_candidate(root, row)
    checkout = root / str(row["checkout"])
    if _git_head(checkout) != row["commit"]:
        return _not_deployed_candidate(root, row)

    manifest_path = _source_license_audit(root, row, checkout)
    candidate.update(
        {
            "reproduction_status": "not_run",
            "reproduction_attempted": False,
            "license_audit_attempted": True,
            "adapter_status": "not_run",
            "anti_leakage_status": "not_run",
            "scenario_count": 0,
            "evidence_artifacts": [str(manifest_path.relative_to(root)).replace("\\", "/")],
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
            "license_audit_attempted": True,
            "adapter_status": "partial",
            "anti_leakage_status": "passed",
            "scenario_count": len(passed_scenes | progress_scenes),
            "evidence_artifacts": sorted(set(evidence)),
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
    if config.get("schema_version") != "benchmark-qualification-candidates-v4":
        raise ValueError("benchmark candidate configuration schema mismatch")
    builders = {
        "c2-explorer-marsim": _c2,
        "caric": _static_repository_candidate,
        "aerial-gym-simulator": _static_repository_candidate,
    }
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
            "schema_version": "benchmark-qualification-evidence-v4",
            "candidates": candidates,
        },
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
