"""Assemble the current target-free P03/P04/P05 HM3D evidence chain.

This command refuses legacy target, depth, and partial-collider evidence.  It
only joins immutable P01/P02/P06 artifacts with real per-scene flight-space,
PhysX collision-replay, and sparse-range vertical-counterfactual witnesses.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aerocity_method.contracts.io import read_json_object
from aerocity_method.evaluation.hm3d_exploration_admission import (
    assemble_target_free_p03_p04_p05,
)


def _write_new(path: Path, payload: dict[str, object]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite formal evidence: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _load_many(paths: list[Path], label: str) -> tuple[dict[str, Any], ...]:
    if not paths:
        raise ValueError(f"{label} needs at least one input")
    return tuple(read_json_object(path.expanduser().resolve()) for path in paths)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p01", type=Path, required=True)
    parser.add_argument("--p02", type=Path, required=True)
    parser.add_argument("--p06", type=Path, required=True)
    parser.add_argument("--flight-space-audit", type=Path, action="append", required=True)
    parser.add_argument("--collision-replay", type=Path, action="append", required=True)
    parser.add_argument("--vertical-counterfactual", type=Path, action="append", required=True)
    parser.add_argument("--p03-output", type=Path, required=True)
    parser.add_argument("--p04-output", type=Path, required=True)
    parser.add_argument("--p05-output", type=Path, required=True)
    parser.add_argument("--global-seed", type=int, default=20260802)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    outputs = tuple(
        path.expanduser().resolve()
        for path in (args.p03_output, args.p04_output, args.p05_output)
    )
    if len(set(outputs)) != len(outputs):
        raise ValueError("P03, P04, and P05 output paths must differ")
    p03, p04, p05 = assemble_target_free_p03_p04_p05(
        read_json_object(args.p01.expanduser().resolve()),
        read_json_object(args.p02.expanduser().resolve()),
        read_json_object(args.p06.expanduser().resolve()),
        _load_many(args.flight_space_audit, "flight-space audits"),
        _load_many(args.collision_replay, "collision replays"),
        _load_many(args.vertical_counterfactual, "vertical counterfactuals"),
        global_seed=args.global_seed,
    )
    for path, payload in zip(outputs, (p03, p04, p05), strict=True):
        _write_new(path, payload)
    print(
        "P03_P04_P05_TARGET_FREE_CONTRACTS_READY "
        f"p03={outputs[0]} p04={outputs[1]} p05={outputs[2]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
