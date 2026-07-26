"""Merge target-batched native N1 diagnostics without weakening their contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

_SCHEMA = "md-qd-swarm.native-n1-diagnostic-sweep.v3"
_RESOLUTIONS = ("coarse", "medium", "fine")


def _load(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"batch is not an object: {path}")
    return payload


def merge_batches(paths: list[Path]) -> dict[str, Any]:
    if not paths:
        raise RuntimeError("at least one N1 batch is required")
    batches = [_load(path) for path in paths]
    first = batches[0]
    if first.get("schema") != _SCHEMA or first.get("formal") is not False:
        raise RuntimeError("N1 batches must be non-formal v3 diagnostics")
    common_keys = (
        "schema",
        "source_revision",
        "source_tree_clean",
        "tool_sha256",
        "scan_sha256",
        "scenario_hash",
        "seed",
        "geometry_evidence_kind",
        "claim_boundary",
    )
    for payload in batches:
        if payload.get("schema") != _SCHEMA or payload.get("formal") is not False:
            raise RuntimeError("all N1 batches must use the same v3 non-formal schema")
        for key in common_keys:
            if payload.get(key) != first.get(key):
                raise RuntimeError(f"N1 batch identity mismatch at {key}")
        sampling = payload.get("sampling")
        batch = sampling.get("target_batch") if isinstance(sampling, dict) else None
        if not isinstance(batch, dict):
            raise RuntimeError("N1 batch lacks target_batch metadata")

    total = first.get("sampling", {}).get("target_batch", {}).get("total")
    if not isinstance(total, int) or total <= 0:
        raise RuntimeError("N1 batch total must be a positive integer")
    expected_ranges: list[tuple[int, int]] = []
    for payload in batches:
        batch = payload["sampling"]["target_batch"]
        start, end = batch.get("start"), batch.get("end")
        if (
            not isinstance(start, int)
            or not isinstance(end, int)
            or start < 0
            or end <= start
            or end > total
            or batch.get("total") != total
        ):
            raise RuntimeError("invalid N1 target batch range")
        expected_ranges.append((start, end))
    expected_ranges.sort()
    cursor = 0
    for start, end in expected_ranges:
        if start != cursor:
            raise RuntimeError("N1 target batches must be disjoint and cover all targets")
        cursor = end
    if cursor != total:
        raise RuntimeError("N1 target batches do not cover the complete target manifest")

    rows: list[dict[str, Any]] = []
    target_ids: dict[str, set[str]] = {resolution: set() for resolution in _RESOLUTIONS}
    for payload in batches:
        for row in payload.get("resolutions", []):
            resolution = row.get("resolution_id")
            target_id = row.get("target_id")
            if resolution not in target_ids or not isinstance(target_id, str):
                raise RuntimeError("N1 batch contains an invalid resolution or target")
            if target_id in target_ids[resolution]:
                raise RuntimeError("duplicate target row across N1 batches")
            target_ids[resolution].add(target_id)
            rows.append(row)
    expected_count = total * len(_RESOLUTIONS)
    if len(rows) != expected_count or any(
        len(target_ids[resolution]) != total for resolution in _RESOLUTIONS
    ):
        raise RuntimeError("merged N1 rows do not cover every target at every resolution")

    merged = dict(first)
    merged["target_count"] = total
    merged["resolutions"] = sorted(
        rows,
        key=lambda row: (_RESOLUTIONS.index(row["resolution_id"]), row["target_id"]),
    )
    sampling = dict(first["sampling"])
    sampling["target_batch"] = {"start": 0, "end": total, "total": total}
    sampling["execution_batches"] = len(batches)
    merged["sampling"] = sampling
    stage_evidence = dict(first.get("stage_evidence", {}))
    stage_evidence["target_prim_count"] = total
    stage_evidence["target_batch_execution"] = "same-frozen-scene-batched-processes"
    merged["stage_evidence"] = stage_evidence
    semantic_ids: set[int] = set()
    observed_ids: set[int] = set()
    for payload in batches:
        camera = payload.get("camera", {})
        semantic_ids.update(camera.get("semantic_target_ids", []))
        observed_ids.update(camera.get("semantic_target_ids_observed", []))
    camera = dict(first.get("camera", {}))
    camera["semantic_target_ids"] = sorted(semantic_ids)
    camera["semantic_target_ids_observed"] = sorted(observed_ids)
    merged["camera"] = camera
    return merged


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="merge-native-n1-batches")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("batches", type=Path, nargs="+")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        payload = merge_batches(args.batches)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    except (OSError, json.JSONDecodeError, RuntimeError, TypeError, ValueError) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}))
        return 1
    print(
        json.dumps(
            {"status": "merged", "batches": len(args.batches), "rows": len(payload["resolutions"])}
        )
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
