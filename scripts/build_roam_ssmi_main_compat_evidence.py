"""Summarize an isolated ROAM + SSMI compatibility qualification."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aerocity_method.contracts.io import write_json_atomic


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--ssmi-ref",
        default="92c5cf33b8508b234e99bede8e4e852b83caaf37",
    )
    parser.add_argument(
        "--ssmi-source-claim",
        default="SSMI is a non-locked main-ref compatibility dependency test.",
    )
    parser.add_argument(
        "--evidence-dir",
        type=Path,
        default=Path("reports/benchmark-qualification/roam/ssmi-main-compat-r1"),
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    root = args.root.resolve()
    evidence_dir = args.evidence_dir
    if not evidence_dir.is_absolute():
        evidence_dir = root / evidence_dir
    output = args.output or evidence_dir / "summary.json"
    if not output.is_absolute():
        output = root / output

    paths = {
        "build_log": evidence_dir / "build.log",
        "status": evidence_dir / "status.txt",
        "patch": evidence_dir / "ssmi-build-order.patch",
        "node_list": evidence_dir / "rosnode-list.txt",
        "topic_list": evidence_dir / "rostopic-list.txt",
        "rospack_semantic": evidence_dir / "rospack-semantic-octomap.txt",
        "rospack_mapping": evidence_dir / "rospack-roam-mapping.txt",
        "rospack_planning": evidence_dir / "rospack-roam-planning.txt",
        "ros_key": evidence_dir / "ros-archive-keyring.gpg",
    }
    missing = sorted(name for name, path in paths.items() if not path.is_file())
    values = {name: _load(path) for name, path in paths.items() if path.is_file()}
    build_log = values.get("build_log", "")
    build_targets = (
        "semantic_octomap",
        "semantic_octomap_node",
        "semantic_octomap_multi",
        "compute_coverage_node",
        "compute_entropy_node",
        "compute_phi_node",
        "exploration_cpp",
    )
    target_checks = {
        target: f"Built target {target}" in build_log for target in build_targets
    }
    topic_set = set(values.get("topic_list", "").splitlines())
    required_topics = {
        "/octomap_full",
        "/compat_uav/octomap_color",
        "/compat_uav/occupancy_map_2D",
    }
    required_rospack = {
        "semantic_octomap": "/SSMI-Mapping" in values.get("rospack_semantic", ""),
        "roam_mapping": "/ROAM-Mapping" in values.get("rospack_mapping", ""),
        "roam_planning": "/ROAM-Planning" in values.get("rospack_planning", ""),
    }
    runtime_checks = {
        "status_marker": values.get("status", "").strip() == "PASS",
        "astar_success": "'path_points': 4" in build_log and "'last': [4, 4]" in build_log,
        "mapping_node_live": "/octomap_multi" in values.get("node_list", "").splitlines(),
        "required_topics_live": required_topics.issubset(topic_set),
        "rospack_packages": all(required_rospack.values()),
    }
    passed = not missing and all(target_checks.values()) and all(runtime_checks.values())

    artifact_rows = {
        name: {
            "path": path.relative_to(root).as_posix(),
            "sha256": _sha256(path) if path.is_file() else None,
        }
        for name, path in paths.items()
    }
    report = {
        "schema_version": "roam-ssmi-compatibility-qualification-v1",
        "status": "PASS" if passed else "FAIL",
        "source": {
            "roam_commit": "dcec782f28add24fbc60acdf17c3e8da5ab2738b",
            "ssmi_ref_tested": args.ssmi_ref,
            "ssmi_ref_required_by_official_example": "1100aed11c2097e819a83561076f3d578d729db5",
            "source_claim": (
                "ROAM is a locked checkout; " + args.ssmi_source_claim
            ),
        },
        "environment": {
            "container_image": "aerocity/falcon-noetic-deps:20260730",
            "ros": "Noetic",
            "resource_limits": {
                "cpus": 4,
                "memory_gb": 10,
                "memory_swap_gb": 12,
                "pids": 2048,
            },
            "official_ros_key_sha256": artifact_rows["ros_key"]["sha256"],
        },
        "temporary_compatibility": [
            "Current ROS archive key installed only in the disposable container.",
            "Distro pybind11 headers supplied only to the disposable ROAM-Planning copy.",
            (
                "One SSMI-Mapping CMake build-order dependency added only to the "
                "disposable copy; patch is retained as evidence."
            ),
        ],
        "build_targets": target_checks,
        "runtime_checks": runtime_checks,
        "artifacts": artifact_rows,
        "missing_artifacts": missing,
        "claim_limit": (
            "Establishes an executable compatibility chain for the SSMI semantic-map library, "
            "ROAM mapping nodes, and ROAM planning module. It does not establish the official "
            "locked SSMI demo, Gazebo Fortress runtime, RGB-D/semantic-image "
            "ingestion, multi-robot map consensus, collision fidelity, target-search "
            "validity, QD/RL integration, or benchmark admission."
        ),
    }
    write_json_atomic(output, report)
    print(report["status"])
    return 0 if passed else 8


if __name__ == "__main__":
    raise SystemExit(main())
