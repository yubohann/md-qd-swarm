"""Assemble the target-free P04/P05 contracts from immutable P01/P06 evidence."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aerocity_method.contracts.io import read_json_object
from aerocity_method.evaluation.hm3d_exploration_admission import (
    assemble_p04_public_contract,
    assemble_p05_freeze,
)


def _write_new(path: Path, payload: dict[str, object]) -> None:
    import json

    if path.exists():
        raise FileExistsError(f"refusing to overwrite evidence: {path}")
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p01", required=True, type=Path)
    parser.add_argument("--p06", required=True, type=Path)
    parser.add_argument("--p04-output", required=True, type=Path)
    parser.add_argument("--p05-output", required=True, type=Path)
    parser.add_argument("--global-seed", type=int, default=20260802)
    args = parser.parse_args()
    p01 = read_json_object(args.p01.expanduser().resolve())
    p06 = read_json_object(args.p06.expanduser().resolve())
    p04 = assemble_p04_public_contract(p01, p06)
    p05 = assemble_p05_freeze(p01, p04, global_seed=args.global_seed)
    p04_output = args.p04_output.expanduser().resolve()
    p05_output = args.p05_output.expanduser().resolve()
    if p04_output == p05_output:
        raise ValueError("P04 and P05 outputs must differ")
    _write_new(p04_output, p04)
    _write_new(p05_output, p05)
    print(f"P04_P05_EXPLORATION_CONTRACTS_READY p04={p04_output} p05={p05_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
