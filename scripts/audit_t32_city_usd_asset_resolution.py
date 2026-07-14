"""Fail closed when a City runtime log contains unresolved USD asset references.

The audit is deliberately CPU-only.  It examines the persisted stdout/stderr
from a completed or interrupted Isaac launch and verifies every asset named by
USD's ``Could not open asset`` diagnostics.  A successful physics rollout does
not establish scene completeness: missing props and point-instancer prototypes
can silently change visual, sensor, or collision context.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
MISSING_ASSET = re.compile(
    r"Could not open asset @(?P<asset>[^@]+)@ for reference introduced by @(?P<introducer>[^@]+)@(?:<(?P<prim>[^>]*)>)?",
    re.IGNORECASE,
)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_new(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise ValueError(f"refusing to overwrite immutable audit artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n", delete=False, dir=path.parent) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _as_path(value: str) -> Path:
    # USD emits forward slashes even on Windows.  ``Path`` handles both forms
    # on Windows and this keeps the raw log spelling separately in the report.
    return Path(value)


def _classify(prim: str) -> str:
    lowered = prim.lower()
    if "/foliage/" in lowered or "/grass/" in lowered:
        return "foliage_or_grass_potential_sensor_visual_context"
    if "/props/" in lowered:
        return "prop_potential_collision_visual_context"
    if "/roads/" in lowered or "road" in lowered:
        return "road_or_traffic_potential_collision_visual_context"
    return "unclassified_scene_context"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-log", type=Path, required=True)
    parser.add_argument("--scene-usd", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    log = args.runtime_log.resolve()
    scene = args.scene_usd.resolve()
    output = args.output.resolve()
    if not log.is_file():
        parser.error(f"runtime log is missing: {log}")
    if not scene.is_file():
        parser.error(f"scene USD is missing: {scene}")
    if not output.is_relative_to(ROOT.resolve()) or output.drive.upper() == "F:":
        parser.error("output must be under the project root and never on F:")

    rows: dict[tuple[str, str, str], dict[str, Any]] = {}
    event_count = 0
    for line_number, line in enumerate(log.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
        match = MISSING_ASSET.search(line)
        if match is None:
            continue
        event_count += 1
        asset = str(match.group("asset") or "")
        introducer = str(match.group("introducer") or "")
        prim = str(match.group("prim") or "")
        key = (asset, introducer, prim)
        row = rows.setdefault(
            key,
            {
                "asset_path": asset,
                "asset_exists": _as_path(asset).is_file(),
                "introducer_path": introducer,
                "introducer_exists": _as_path(introducer).is_file(),
                "prim_path": prim,
                "context_class": _classify(prim),
                "occurrence_count": 0,
                "first_log_line": line_number,
            },
        )
        row["occurrence_count"] = int(row["occurrence_count"]) + 1

    missing = sorted(rows.values(), key=lambda row: (str(row["context_class"]), str(row["asset_path"])))
    class_counts = dict(sorted(Counter(str(row["context_class"]) for row in missing).items()))
    unresolved = [row for row in missing if not bool(row["asset_exists"])]
    payload = {
        "schema": "md_qd_swarm_t32_city_usd_asset_resolution_audit_v1",
        "runtime_log": {"path": str(log), "sha256": _sha(log), "size_bytes": log.stat().st_size},
        "scene_usd": {"path": str(scene), "sha256": _sha(scene), "size_bytes": scene.stat().st_size},
        "isaac_started": False,
        "long_rollout_started": False,
        "missing_asset_event_count": event_count,
        "distinct_unresolved_reference_count": len(unresolved),
        "context_class_counts": class_counts,
        "unresolved_references": unresolved,
        "checks": {
            "runtime_log_exists": True,
            "scene_usd_exists": True,
            "no_unresolved_usd_asset_references": not unresolved,
        },
        "gate_status": "pass_city_usd_asset_resolution" if not unresolved else "fail_city_usd_asset_resolution",
        "claim_boundary": (
            "CPU-only asset-resolution audit. A failure blocks claims of a complete City USD scene; "
            "it does not itself identify which collision, sensor, target, or route primitive changed."
        ),
    }
    _write_new(output, payload)
    print(json.dumps({"output": str(output), "gate_status": payload["gate_status"], "checks": payload["checks"]}, indent=2))
    return 0 if not unresolved else 2


if __name__ == "__main__":
    raise SystemExit(main())
