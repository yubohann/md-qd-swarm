"""Analyze paired Method QxR interaction without pooling away map failures."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_no}: expected JSON object")
        rows.append(value)
    return rows


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as handle:
        handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def _quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return math.nan
    position = (len(ordered) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def _bootstrap_map_macro(
    effects: dict[str, list[float]], *, samples: int, seed: int
) -> tuple[float, float]:
    rng = random.Random(seed)
    layouts = sorted(effects)
    draws = []
    for _ in range(samples):
        sampled_layouts = [rng.choice(layouts) for _ in layouts]
        layout_means = []
        for layout_id in sampled_layouts:
            values = effects[layout_id]
            sampled = [rng.choice(values) for _ in values]
            layout_means.append(statistics.fmean(sampled))
        draws.append(statistics.fmean(layout_means))
    return _quantile(draws, 0.025), _quantile(draws, 0.975)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows-jsonl", type=Path, required=True)
    parser.add_argument("--metric", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--direction", choices=("higher", "lower"), default="higher")
    parser.add_argument("--required-layout-ids", nargs="+", required=True)
    parser.add_argument("--minimum-layout-blocks", type=int, default=8)
    parser.add_argument("--minimum-worst-layout-effect", type=float, default=0.0)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260712)
    args = parser.parse_args()
    rows = _read_jsonl(args.rows_jsonl.resolve())
    cells: dict[tuple[str, str], dict[tuple[int, int], float]] = defaultdict(dict)
    errors: list[str] = []
    duplicate_cells = []
    for row in rows:
        if str(row.get("metric")) != args.metric:
            continue
        layout_id = str(row.get("layout_id") or "")
        base_seed = str(row.get("base_seed", row.get("seed", "")))
        try:
            q = int(row["Q"])
            r = int(row["R"])
            value = float(row["value"])
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"invalid row for {layout_id}/{base_seed}: {exc}")
            continue
        if q not in (0, 1) or r not in (0, 1) or not math.isfinite(value):
            errors.append(f"invalid Q/R/value for {layout_id}/{base_seed}")
            continue
        key = (layout_id, base_seed)
        if (q, r) in cells[key]:
            duplicate_cells.append(f"{layout_id}/{base_seed}/Q{q}R{r}")
        cells[key][(q, r)] = value
    if duplicate_cells:
        errors.append(f"duplicate method cells: {sorted(duplicate_cells)}")
    required_cells = {(0, 0), (1, 0), (0, 1), (1, 1)}
    effects: dict[str, list[float]] = defaultdict(list)
    incomplete = []
    sign = 1.0 if args.direction == "higher" else -1.0
    for (layout_id, base_seed), values in sorted(cells.items()):
        if set(values) != required_cells:
            incomplete.append(f"{layout_id}/{base_seed}")
            continue
        raw = (values[(1, 1)] - values[(1, 0)]) - (values[(0, 1)] - values[(0, 0)])
        effects[layout_id].append(sign * raw)
    if incomplete:
        errors.append(f"incomplete QxR blocks: {incomplete}")
    required_layouts = list(args.required_layout_ids)
    if set(effects) != set(required_layouts):
        errors.append(f"observed layouts {sorted(effects)} differ from required {sorted(required_layouts)}")
    for layout_id in required_layouts:
        if len(effects.get(layout_id, [])) < int(args.minimum_layout_blocks):
            errors.append(
                f"{layout_id}: complete block count {len(effects.get(layout_id, []))} "
                f"below {int(args.minimum_layout_blocks)}"
            )
    per_layout = {
        layout_id: {
            "complete_block_count": len(effects.get(layout_id, [])),
            "mean_oriented_interaction": statistics.fmean(effects[layout_id]) if effects.get(layout_id) else None,
            "median_oriented_interaction": statistics.median(effects[layout_id]) if effects.get(layout_id) else None,
            "positive_block_fraction": (
                sum(value > 0.0 for value in effects[layout_id]) / len(effects[layout_id])
                if effects.get(layout_id) else None
            ),
        }
        for layout_id in required_layouts
    }
    layout_means = [row["mean_oriented_interaction"] for row in per_layout.values() if row["mean_oriented_interaction"] is not None]
    macro = statistics.fmean(layout_means) if layout_means else None
    worst = min(layout_means) if layout_means else None
    ci = (None, None)
    if not errors and effects:
        ci = _bootstrap_map_macro(effects, samples=max(1000, args.bootstrap_samples), seed=args.bootstrap_seed)
    scientific_pass = (
        not errors
        and macro is not None
        and ci[0] is not None
        and ci[0] > 0.0
        and worst is not None
        and worst >= float(args.minimum_worst_layout_effect)
    )
    payload = {
        "schema": "md_qd_swarm_t32_cross_map_qdrl_interaction_v1",
        "input": str(args.rows_jsonl.resolve()),
        "input_sha256": hashlib.sha256(args.rows_jsonl.resolve().read_bytes()).hexdigest(),
        "metric": args.metric,
        "direction": args.direction,
        "estimand": "map_macro_paired_difference_in_differences_QxR",
        "block_unit": "layout_id_plus_base_seed",
        "per_layout": per_layout,
        "map_macro_mean_oriented_interaction": macro,
        "cluster_bootstrap_95ci": list(ci),
        "worst_layout_mean_oriented_interaction": worst,
        "minimum_worst_layout_effect": float(args.minimum_worst_layout_effect),
        "pooled_row_micro_average_permitted_as_primary": False,
        "errors": errors,
        "gate_status": "pass_cross_map_qdrl_interaction" if scientific_pass else "fail_or_not_ready_cross_map_qdrl_interaction",
    }
    _write_json(args.output.resolve(), payload)
    print(json.dumps({"gate_status": payload["gate_status"], "errors": errors}, indent=2))
    return 0 if scientific_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
