"""Collect a machine-readable FALCON runtime qualification summary."""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aerocity_method.adapters.falcon import summarize_falcon_runtime
from aerocity_method.contracts.io import write_json_atomic


def _inspect(container: str) -> list[dict[str, object]]:
    completed = subprocess.run(
        ("wsl.exe", "-e", "docker", "inspect", container),
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    payload = json.loads(completed.stdout)
    if not isinstance(payload, list):
        raise ValueError("docker inspect must return a list")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--container", required=True)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--map-name", required=True)
    parser.add_argument("--renderer", required=True)
    parser.add_argument("--adaptation", action="append", default=[])
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()

    root = args.root.resolve()
    evidence_dir = root / "reports" / "benchmark-qualification" / "falcon" / args.case_id
    inspect_payload = _inspect(args.container)
    write_json_atomic(evidence_dir / "container-inspect.json", inspect_payload)
    source_commit = subprocess.run(
        ("git", "-C", str(root / "external" / "baselines" / "falcon-official"),
         "rev-parse", "HEAD"),
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    ).stdout.strip()
    summary = summarize_falcon_runtime(
        evidence_dir,
        root=root,
        case_id=args.case_id,
        map_name=args.map_name,
        renderer=args.renderer,
        container_inspect=inspect_payload,
        source_commit=source_commit,
        runtime_adaptations=tuple(args.adaptation),
    )
    write_json_atomic(evidence_dir / "summary.json", summary)
    print(json.dumps(summary, sort_keys=True))
    return 0 if summary["status"] == "PASS" else 8


if __name__ == "__main__":
    raise SystemExit(main())

