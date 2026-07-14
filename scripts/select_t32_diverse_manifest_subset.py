"""Select a diverse self-contained T32 manifest subset from candidate indexes.

Evaluator-only utility for Plan 02.  It reads hidden manifests to enforce
layout diversity, writes a new manifest_index.json that references copied
public/hidden/audit manifests, and must never be used by online policy code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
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


def _point3(value: Any) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        raise ValueError(f"Expected xyz point, got {value!r}")
    return (round(float(value[0]), 3), round(float(value[1]), 3), round(float(value[2]), 3))


def _target_set_hash(targets: set[tuple[float, float, float]]) -> str:
    data = json.dumps(sorted([list(point) for point in targets]), separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def _jaccard(a: set[tuple[float, float, float]], b: set[tuple[float, float, float]]) -> float:
    return float(len(a & b)) / float(max(1, len(a | b)))


def _load_candidates(index_paths: list[Path]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    template: dict[str, Any] | None = None
    candidates: list[dict[str, Any]] = []
    seen_seeds: set[int] = set()
    for index_path in index_paths:
        index = _read_json(index_path)
        if template is None:
            template = index
        for row in index.get("manifests") or []:
            if not isinstance(row, dict):
                continue
            seed = int(row.get("seed") or -1)
            if seed in seen_seeds:
                continue
            hidden_path = _resolve(str(row.get("hidden_manifest") or ""))
            hidden = _read_json(hidden_path)
            targets = {_point3(item) for item in hidden.get("targets") or []}
            if len(targets) != int(row.get("target_count") or 0):
                raise ValueError(f"Target count mismatch for seed {seed}: {hidden_path}")
            candidates.append(
                {
                    "seed": seed,
                    "layout_id": str(row.get("layout_id") or f"T32_seed{seed}"),
                    "row": row,
                    "source_index": _rel(index_path),
                    "target_set": targets,
                    "target_hash": _target_set_hash(targets),
                }
            )
            seen_seeds.add(seed)
    if template is None:
        raise ValueError("No manifest index loaded")
    sorted_candidates = sorted(candidates, key=lambda item: int(item["seed"]))
    for index, item in enumerate(sorted_candidates):
        item["candidate_index"] = index
    return template, sorted_candidates


def _score_subset(items: list[dict[str, Any]]) -> tuple[float, float]:
    if len(items) < 2:
        return (0.0, 0.0)
    values: list[float] = []
    for i, left in enumerate(items):
        for right in items[i + 1 :]:
            values.append(_jaccard(left["target_set"], right["target_set"]))
    return (max(values), sum(values) / float(len(values)))


def _build_jaccard_matrix(candidates: list[dict[str, Any]]) -> list[list[float]]:
    count = len(candidates)
    matrix = [[0.0 for _ in range(count)] for _ in range(count)]
    for i, left in enumerate(candidates):
        for j in range(i + 1, count):
            value = _jaccard(left["target_set"], candidates[j]["target_set"])
            matrix[i][j] = value
            matrix[j][i] = value
    return matrix


def _select(candidates: list[dict[str, Any]], target_count: int, max_pairwise_jaccard: float, max_mean_jaccard: float, restarts: int) -> list[dict[str, Any]]:
    by_seed = sorted(candidates, key=lambda item: int(item["seed"]))
    best: list[dict[str, Any]] = []
    jaccard_matrix = _build_jaccard_matrix(candidates)
    conflict_sets: list[set[int]] = []
    for i in range(len(candidates)):
        conflict_sets.append({j for j, value in enumerate(jaccard_matrix[i]) if i != j and value > max_pairwise_jaccard})

    def keep_best(chosen: list[dict[str, Any]]) -> None:
        nonlocal best
        if len(chosen) > len(best):
            best = chosen

    def greedy_dynamic_min_conflict() -> list[dict[str, Any]]:
        remaining = {int(item["candidate_index"]) for item in by_seed}
        by_index = {int(item["candidate_index"]): item for item in by_seed}
        chosen: list[dict[str, Any]] = []
        chosen_indices: list[int] = []
        hashes: set[str] = set()
        pair_sum = 0.0
        while remaining and len(chosen) < target_count:
            ranked = sorted(
                remaining,
                key=lambda idx: (
                    len(conflict_sets[idx] & remaining),
                    sum(jaccard_matrix[idx][prev_idx] for prev_idx in chosen_indices),
                    int(by_index[idx]["seed"]),
                ),
            )
            accepted = False
            for item_index in ranked:
                item = by_index[item_index]
                if item["target_hash"] in hashes:
                    remaining.remove(item_index)
                    accepted = True
                    break
                added_pair_sum = sum(jaccard_matrix[item_index][prev_index] for prev_index in chosen_indices)
                new_pair_count = (len(chosen) * (len(chosen) - 1)) // 2 + len(chosen)
                mean = (pair_sum + added_pair_sum) / float(new_pair_count) if new_pair_count > 0 else 0.0
                if mean > max_mean_jaccard:
                    remaining.remove(item_index)
                    accepted = True
                    break
                chosen.append(item)
                chosen_indices.append(item_index)
                hashes.add(str(item["target_hash"]))
                pair_sum += added_pair_sum
                remaining.discard(item_index)
                remaining.difference_update(conflict_sets[item_index])
                accepted = True
                break
            if not accepted:
                break
        return sorted(chosen, key=lambda item: int(item["seed"]))

    def greedy(order: list[dict[str, Any]]) -> list[dict[str, Any]]:
        chosen: list[dict[str, Any]] = []
        chosen_indices: list[int] = []
        hashes: set[str] = set()
        pair_sum = 0.0
        for item in order:
            item_index = int(item["candidate_index"])
            if item["target_hash"] in hashes:
                continue
            if any(jaccard_matrix[item_index][prev_index] > max_pairwise_jaccard for prev_index in chosen_indices):
                continue
            added_pair_sum = sum(jaccard_matrix[item_index][prev_index] for prev_index in chosen_indices)
            new_pair_count = (len(chosen) * (len(chosen) - 1)) // 2 + len(chosen)
            mean = (pair_sum + added_pair_sum) / float(new_pair_count) if new_pair_count > 0 else 0.0
            if mean <= max_mean_jaccard:
                chosen.append(item)
                chosen_indices.append(item_index)
                hashes.add(str(item["target_hash"]))
                pair_sum += added_pair_sum
            if len(chosen) >= target_count:
                return chosen[:target_count]
        return chosen

    keep_best(greedy_dynamic_min_conflict())
    if len(best) >= target_count:
        max_j, mean_j = _score_subset(best[:target_count])
        if max_j <= max_pairwise_jaccard and mean_j <= max_mean_jaccard:
            return sorted(best[:target_count], key=lambda item: int(item["seed"]))

    # Deterministic passes.
    degrees: dict[int, int] = {}
    for item in by_seed:
        item_index = int(item["candidate_index"])
        degree = len(conflict_sets[item_index])
        degrees[int(item["seed"])] = degree
    orders = [
        by_seed,
        sorted(by_seed, key=lambda item: (degrees[int(item["seed"])], int(item["seed"]))),
        sorted(by_seed, key=lambda item: (str(item["target_hash"]), int(item["seed"]))),
    ]
    rng = random.Random(20260707)
    for _ in range(max(0, int(restarts))):
        order = by_seed[:]
        rng.shuffle(order)
        orders.append(order)

    for order in orders:
        chosen = greedy(order)
        keep_best(chosen)
        if len(chosen) >= target_count:
            max_j, mean_j = _score_subset(chosen)
            if max_j <= max_pairwise_jaccard and mean_j <= max_mean_jaccard:
                return sorted(chosen, key=lambda item: int(item["seed"]))
    return sorted(best, key=lambda item: int(item["seed"]))


def _copy_layout(row: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    layout_id = str(row.get("layout_id") or "")
    if not layout_id:
        raise ValueError(f"Missing layout_id in row: {row}")
    src_public = _resolve(str(row.get("public_manifest") or ""))
    src_hidden = _resolve(str(row.get("hidden_manifest") or ""))
    src_audit = _resolve(str(row.get("audit_scene_manifest") or ""))
    src_dir = src_public.parent
    dst_dir = output_dir / layout_id
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    shutil.copytree(src_dir, dst_dir)
    new_row = dict(row)
    new_row["public_manifest"] = _rel(dst_dir / src_public.name)
    new_row["hidden_manifest"] = _rel(dst_dir / src_hidden.name)
    new_row["audit_scene_manifest"] = _rel(dst_dir / src_audit.name)
    return new_row


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-index", action="append", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--target-layout-count", type=int, default=32)
    parser.add_argument("--max-pairwise-jaccard", type=float, default=0.85)
    parser.add_argument("--max-mean-pairwise-jaccard", type=float, default=0.60)
    parser.add_argument("--random-restarts", type=int, default=512)
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    index_paths = [_resolve(path) for path in args.manifest_index]
    output_dir = _resolve(args.output_dir)
    template, candidates = _load_candidates(index_paths)
    selected = _select(
        candidates,
        target_count=int(args.target_layout_count),
        max_pairwise_jaccard=float(args.max_pairwise_jaccard),
        max_mean_jaccard=float(args.max_mean_pairwise_jaccard),
        restarts=int(args.random_restarts),
    )
    max_j, mean_j = _score_subset(selected)
    hard_failures: list[str] = []
    if len(selected) < int(args.target_layout_count):
        hard_failures.append("selected_layout_count")
    if max_j > float(args.max_pairwise_jaccard):
        hard_failures.append("max_pairwise_jaccard")
    if mean_j > float(args.max_mean_pairwise_jaccard):
        hard_failures.append("mean_pairwise_jaccard")
    if len({item["target_hash"] for item in selected}) != len(selected):
        hard_failures.append("duplicate_target_set_hash")
    if hard_failures:
        report = {
            "schema": "md_qd_swarm_t32_diverse_manifest_subset_selection_v1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "gate_status": "fail",
            "hard_failures": hard_failures,
            "candidate_count": len(candidates),
            "selected_count": len(selected),
            "selected_seeds": [int(item["seed"]) for item in selected],
            "max_pairwise_jaccard": max_j,
            "mean_pairwise_jaccard": mean_j,
        }
        _write_json(output_dir / "selection_report.json", report)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 1

    if output_dir.exists():
        # Keep old logs elsewhere; this directory is only the generated manifest artifact.
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    new_rows = [_copy_layout(item["row"], output_dir) for item in selected]
    payload = dict(template)
    payload["schema"] = str(template.get("schema") or "md_qd_swarm_s4_s5_e10_city_target_density_manifolds_v1")
    payload["created_utc"] = datetime.now(timezone.utc).isoformat()
    payload["gate_status"] = "pass_static_generation"
    payload["layout_count"] = len(new_rows)
    payload["layout_count_by_target_count"] = {"32": len(new_rows)}
    payload["seeds"] = [int(item["seed"]) for item in selected]
    payload["manifests"] = new_rows
    payload["selected_subset_contract"] = {
        "schema": "md_qd_swarm_t32_diverse_manifest_subset_selection_v1",
        "candidate_manifest_indexes": [_rel(path) for path in index_paths],
        "candidate_count": len(candidates),
        "selected_count": len(selected),
        "selected_seeds": [int(item["seed"]) for item in selected],
        "max_pairwise_jaccard": max_j,
        "mean_pairwise_jaccard": mean_j,
        "max_pairwise_jaccard_threshold": float(args.max_pairwise_jaccard),
        "mean_pairwise_jaccard_threshold": float(args.max_mean_pairwise_jaccard),
        "evaluator_only_hidden_coordinates_used": True,
        "policy_may_load_this_selection_report": False,
    }
    _write_json(output_dir / "manifest_index.json", payload)
    report = {
        "schema": "md_qd_swarm_t32_diverse_manifest_subset_selection_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gate_status": "pass",
        "candidate_count": len(candidates),
        "selected_count": len(selected),
        "selected_seeds": [int(item["seed"]) for item in selected],
        "output_manifest_index": _rel(output_dir / "manifest_index.json"),
        "max_pairwise_jaccard": max_j,
        "mean_pairwise_jaccard": mean_j,
    }
    _write_json(output_dir / "selection_report.json", report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
