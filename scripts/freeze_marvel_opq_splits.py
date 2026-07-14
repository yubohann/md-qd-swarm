"""Freeze train/dev/heldout/official_test map splits for MARVEL O/P/Q.

This script only reads map filenames and writes manifests.  It does not copy
maps, start TestWorker, run rollouts, or train any policy.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--marvel-root", default="external/public_benchmarks/MARVEL")
    parser.add_argument("--output-dir", default="paper_notes/marvel_opq_20260626_splits")
    parser.add_argument("--train-count", type=int, default=3000)
    parser.add_argument("--dev-count", type=int, default=450)
    parser.add_argument("--heldout-count", type=int, default=450)
    parser.add_argument("--source-dir", default="maps_medium")
    parser.add_argument("--official-test-dir", default="maps_test")
    parser.add_argument("--exclude-official-test-ids-from-train", action="store_true", default=True)
    return parser


def _map_id(path: Path) -> str:
    stem = path.stem
    match = re.search(r"(\d+)", stem)
    return match.group(1) if match else stem


def _stable_key(path: Path) -> str:
    return hashlib.sha256(path.name.encode("utf-8")).hexdigest()


def _list_maps(path: Path) -> list[Path]:
    return sorted(path.glob("*.png"), key=lambda item: int(_map_id(item)) if _map_id(item).isdigit() else item.name)


def _row(path: Path, split: str, source_dir: str) -> dict[str, Any]:
    mid = _map_id(path)
    return {
        "split_id": split,
        "map_id": mid,
        "map_id_original": mid,
        "map_rotation_id": "original",
        "filename": path.name,
        "relative_path": f"{source_dir}/{path.name}",
        "source_dir": source_dir,
        "hash_key": _stable_key(path),
    }


def _assert_no_leakage(rows: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    seen: dict[str, str] = {}
    for row in rows:
        original = str(row["map_id_original"])
        split = str(row["split_id"])
        if original in seen and seen[original] != split:
            errors.append(f"map_id_original {original} appears in both {seen[original]} and {split}")
        seen.setdefault(original, split)
    return errors


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    marvel_root = Path(args.marvel_root)
    if not marvel_root.is_absolute():
        marvel_root = root / marvel_root
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    source_dir = marvel_root / args.source_dir
    official_dir = marvel_root / args.official_test_dir
    official_maps = _list_maps(official_dir) if official_dir.is_dir() else []
    official_ids = {_map_id(path) for path in official_maps}
    source_maps_all = _list_maps(source_dir) if source_dir.is_dir() else []
    source_maps = [
        path
        for path in source_maps_all
        if not args.exclude_official_test_ids_from_train or _map_id(path) not in official_ids
    ]
    required = args.train_count + args.dev_count + args.heldout_count
    if len(source_maps) < required:
        raise SystemExit(f"not enough source maps in {source_dir}: {len(source_maps)} < {required}")

    train = source_maps[: args.train_count]
    dev = source_maps[args.train_count : args.train_count + args.dev_count]
    heldout = source_maps[args.train_count + args.dev_count : required]
    rows = (
        [_row(path, "train", args.source_dir) for path in train]
        + [_row(path, "dev", args.source_dir) for path in dev]
        + [_row(path, "heldout", args.source_dir) for path in heldout]
        + [_row(path, "official_test", args.official_test_dir) for path in official_maps]
    )
    leakage_errors = _assert_no_leakage(rows)
    manifest = {
        "schema": "md_qd_swarm_marvel_opq_frozen_splits_v1",
        "experiments_started": False,
        "training_started": False,
        "official_rollouts_started": False,
        "split_by_original_map_id": True,
        "source_dir": str(source_dir),
        "official_test_dir": str(official_dir),
        "excluded_official_test_ids_from_train": bool(args.exclude_official_test_ids_from_train),
        "source_maps_total": len(source_maps_all),
        "source_maps_after_exclusion": len(source_maps),
        "counts": {
            "train": len(train),
            "dev": len(dev),
            "heldout": len(heldout),
            "official_test": len(official_maps),
        },
        "no_original_id_cross_split_leakage": len(leakage_errors) == 0,
        "leakage_errors": leakage_errors,
        "row_count": len(rows),
        "rows_sha256": hashlib.sha256(
            "\n".join(f"{row['split_id']},{row['map_id_original']},{row['relative_path']}" for row in rows).encode("utf-8")
        ).hexdigest(),
        "boundary": (
            "This manifest freezes filenames and original map ids only. "
            "It does not authorize training or official evaluation."
        ),
    }
    _write_csv(output_dir / "marvel_opq_frozen_splits.csv", rows)
    (output_dir / "marvel_opq_frozen_splits.json").write_text(
        json.dumps({"manifest": manifest, "rows": rows}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    md = [
        "# MARVEL OPQ Frozen Splits",
        "",
        f"train: `{len(train)}`",
        f"dev: `{len(dev)}`",
        f"heldout: `{len(heldout)}`",
        f"official_test: `{len(official_maps)}`",
        f"no original-id leakage: `{manifest['no_original_id_cross_split_leakage']}`",
        f"experiments_started: `{manifest['experiments_started']}`",
        "",
        "Official test maps remain sourced from `maps_test` and are not mixed into train/dev/heldout.",
    ]
    (output_dir / "marvel_opq_frozen_splits.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "counts": manifest["counts"], "ok": manifest["no_original_id_cross_split_leakage"]}, indent=2, ensure_ascii=False))
    return 0 if manifest["no_original_id_cross_split_leakage"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
