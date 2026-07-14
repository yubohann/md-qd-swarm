"""Audit target-layout diversity for Plan-02 T32 manifests.

This is an evaluator-only audit: it reads hidden target coordinates to detect
fake multi-seed layouts.  Policy, planner, scheduler, and online actor code
must not load this report.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True, ensure_ascii=False)


def _resolve(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return ROOT / path


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path)


def _target_set_hash(targets: list[tuple[float, float, float]]) -> str:
    rounded = [[round(float(v), 3) for v in target] for target in targets]
    data = json.dumps(sorted(rounded), separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _point3(value: Any) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        raise ValueError(f"Expected xyz point, got {value!r}")
    return (round(float(value[0]), 3), round(float(value[1]), 3), round(float(value[2]), 3))


def audit(args: argparse.Namespace) -> dict[str, Any]:
    manifest_index_path = _resolve(args.manifest_index)
    output_dir = _resolve(args.output_dir)
    manifest_index = _read_json(manifest_index_path)
    rows = manifest_index.get("manifests") or []
    if not isinstance(rows, list):
        raise ValueError("manifest_index manifests must be a list")

    layouts: list[dict[str, Any]] = []
    target_sets: list[tuple[str, int, set[tuple[float, float, float]]]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        layout_id = str(row.get("layout_id") or "")
        seed = int(row.get("seed") or -1)
        hidden_path = _resolve(str(row.get("hidden_manifest") or ""))
        hidden = _read_json(hidden_path)
        targets = [_point3(item) for item in hidden.get("targets") or []]
        target_set = set(targets)
        target_hash = _target_set_hash(targets)
        layouts.append(
            {
                "layout_id": layout_id,
                "seed": seed,
                "target_count": len(targets),
                "unique_target_count": len(target_set),
                "target_set_sha256": target_hash,
            }
        )
        target_sets.append((layout_id, seed, target_set))

    hash_counts: dict[str, int] = {}
    for layout in layouts:
        h = str(layout["target_set_sha256"])
        hash_counts[h] = hash_counts.get(h, 0) + 1
    duplicate_hashes = sorted([h for h, count in hash_counts.items() if count > 1])

    pairwise: list[dict[str, Any]] = []
    for (layout_a, seed_a, set_a), (layout_b, seed_b, set_b) in itertools.combinations(target_sets, 2):
        union_count = len(set_a | set_b)
        intersection_count = len(set_a & set_b)
        jaccard = float(intersection_count) / float(max(1, union_count))
        pairwise.append(
            {
                "layout_a": layout_a,
                "seed_a": seed_a,
                "layout_b": layout_b,
                "seed_b": seed_b,
                "intersection_count": int(intersection_count),
                "union_count": int(union_count),
                "jaccard": float(jaccard),
            }
        )
    max_pairwise_jaccard = max((float(row["jaccard"]) for row in pairwise), default=0.0)
    mean_pairwise_jaccard = (
        sum(float(row["jaccard"]) for row in pairwise) / float(len(pairwise)) if pairwise else 0.0
    )
    max_pairwise_intersection = max((int(row["intersection_count"]) for row in pairwise), default=0)

    checks = {
        "manifest_index_exists": manifest_index_path.is_file(),
        "layout_count_ge_min": len(layouts) >= int(args.min_layout_count),
        "all_layouts_t32": all(int(layout.get("target_count") or 0) == 32 for layout in layouts),
        "no_duplicate_layout_hashes": len(duplicate_hashes) == 0,
        "max_pairwise_jaccard_ok": max_pairwise_jaccard <= float(args.max_pairwise_jaccard),
        "mean_pairwise_jaccard_ok": mean_pairwise_jaccard <= float(args.max_mean_pairwise_jaccard),
    }
    hard_failures = [key for key, value in checks.items() if not bool(value)]
    report = {
        "schema": "md_qd_swarm_t32_target_manifest_diversity_audit_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gate_status": "pass" if not hard_failures else "fail",
        "checks": checks,
        "hard_failures": hard_failures,
        "manifest_index": _rel(manifest_index_path),
        "layout_count": int(len(layouts)),
        "min_layout_count": int(args.min_layout_count),
        "duplicate_target_set_hashes": duplicate_hashes,
        "duplicate_target_set_hash_count": int(len(duplicate_hashes)),
        "max_pairwise_jaccard": float(max_pairwise_jaccard),
        "mean_pairwise_jaccard": float(mean_pairwise_jaccard),
        "max_pairwise_intersection_count": int(max_pairwise_intersection),
        "max_pairwise_jaccard_threshold": float(args.max_pairwise_jaccard),
        "mean_pairwise_jaccard_threshold": float(args.max_mean_pairwise_jaccard),
        "layouts": layouts,
        "highest_overlap_pairs": sorted(pairwise, key=lambda row: float(row["jaccard"]), reverse=True)[:16],
        "claim_boundary": [
            "This evaluator-only audit reads hidden target coordinates.",
            "Pass means the manifest is not a fake multi-seed layout under the configured overlap thresholds.",
            "It does not prove live policy performance or baseline advantage.",
        ],
    }
    _write_json(output_dir / "gate_decision.json", report)
    _write_json(output_dir / "target_manifest_diversity_report.json", report)
    return report


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-index", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-layout-count", type=int, default=10)
    parser.add_argument("--max-pairwise-jaccard", type=float, default=0.85)
    parser.add_argument("--max-mean-pairwise-jaccard", type=float, default=0.60)
    return parser


def main() -> int:
    report = audit(build_argparser().parse_args())
    print(
        json.dumps(
            {
                "gate_status": report["gate_status"],
                "layout_count": report["layout_count"],
                "duplicate_target_set_hash_count": report["duplicate_target_set_hash_count"],
                "max_pairwise_jaccard": report["max_pairwise_jaccard"],
                "mean_pairwise_jaccard": report["mean_pairwise_jaccard"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if report["gate_status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
