"""Build the FALCON development-only metric and split evidence."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aerocity_method.adapters.falcon import FalconEpisodeMetrics, FalconProtocol
from aerocity_method.contracts.io import read_json_object, write_json_atomic


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("configs/external/falcon_protocol.json"),
    )
    parser.add_argument(
        "--checkout",
        type=Path,
        default=Path("external/baselines/falcon-official"),
    )
    parser.add_argument(
        "--runtime-root",
        type=Path,
        default=Path("reports/benchmark-qualification/falcon"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/benchmark-qualification/falcon/development-evidence.json"),
    )
    args = parser.parse_args()

    def resolve(path: Path) -> Path:
        return path if path.is_absolute() else ROOT / path

    protocol = FalconProtocol.load(resolve(args.protocol))
    checkout_audit = protocol.audit_checkout(resolve(args.checkout))
    episodes: list[dict[str, object]] = []
    errors = list(checkout_audit["errors"])
    for scene_id in protocol.development_scene_ids:
        scene = protocol.scene(scene_id)
        evidence_dir = resolve(args.runtime_root) / scene.qualification_case_id
        summary_path = evidence_dir / "summary.json"
        log_path = evidence_dir / "roslaunch.log"
        try:
            summary = read_json_object(summary_path)
            if summary.get("status") != "PASS":
                raise ValueError("runtime qualification did not pass")
            expected = {
                "map_name": scene.scene_id,
                "renderer": scene.renderer,
                "source_commit": protocol.upstream_commit,
                "spatial_dimension": 3,
            }
            mismatches = [
                name for name, value in expected.items() if summary.get(name) != value
            ]
            if mismatches:
                raise ValueError(f"runtime summary mismatch: {','.join(mismatches)}")
            metrics = FalconEpisodeMetrics.from_log(
                log_path.read_text(encoding="utf-8", errors="replace")
            )
        except (OSError, KeyError, TypeError, ValueError) as exc:
            errors.append(f"{scene.scene_id.upper()}_EPISODE_INVALID")
            episodes.append(
                {
                    "scene_id": scene.scene_id,
                    "split": "development",
                    "status": "FAIL",
                    "error": str(exc),
                }
            )
            continue
        episodes.append(
            {
                "scene_id": scene.scene_id,
                "split": "development",
                "agent_count": 1,
                "renderer": scene.renderer,
                "qualification_case_id": scene.qualification_case_id,
                "status": "PASS",
                "metrics": metrics.to_dict(),
            }
        )

    report = {
        "schema_version": "falcon-development-evidence-v1",
        "status": "PASS_WITH_LIMITS" if not errors else "FAIL",
        "development_ready": not errors,
        "confirmatory_ready": False,
        "formal_comparison_allowed": False,
        "primary_metric": protocol.primary_metric,
        "checkout_audit": checkout_audit,
        "episodes": episodes,
        "errors": sorted(set(errors)),
        "claim_limit": protocol.claim_limit,
    }
    write_json_atomic(resolve(args.output), report)
    print(report["status"])
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
