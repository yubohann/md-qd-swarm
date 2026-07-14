"""Smoke the cross-map QxR analyzer on positive and incomplete fixtures."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ANALYZER = ROOT / "scripts" / "analyze_t32_cross_map_qdrl_interaction.py"


def _rows() -> list[dict[str, object]]:
    rows = []
    for layout_id in ("L6", "L7"):
        for seed in range(8):
            for q, r, value in ((0, 0, 10.0), (1, 0, 10.2), (0, 1, 10.3), (1, 1, 11.0)):
                rows.append({
                    "layout_id": layout_id,
                    "base_seed": seed,
                    "Q": q,
                    "R": r,
                    "metric": "confirmed_targets",
                    "value": value,
                })
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _run(input_path: Path, output_path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable, str(ANALYZER),
            "--rows-jsonl", str(input_path),
            "--metric", "confirmed_targets",
            "--output", str(output_path),
            "--required-layout-ids", "L6", "L7",
            "--minimum-layout-blocks", "8",
            "--minimum-worst-layout-effect", "0.1",
            "--bootstrap-samples", "1000",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )


def main() -> int:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        good_rows = _rows()
        good_input, good_output = root / "good.jsonl", root / "good_result.json"
        _write_jsonl(good_input, good_rows)
        good = _run(good_input, good_output)
        if good.returncode != 0:
            raise RuntimeError(good.stdout + good.stderr)
        good_result = json.loads(good_output.read_text(encoding="utf-8"))
        if good_result.get("gate_status") != "pass_cross_map_qdrl_interaction":
            raise AssertionError(good_result)
        bad_input, bad_output = root / "bad.jsonl", root / "bad_result.json"
        _write_jsonl(bad_input, good_rows[:-1])
        bad = _run(bad_input, bad_output)
        if bad.returncode == 0:
            raise AssertionError("incomplete QxR block unexpectedly passed")
        bad_result = json.loads(bad_output.read_text(encoding="utf-8"))
        if bad_result.get("gate_status") != "fail_or_not_ready_cross_map_qdrl_interaction":
            raise AssertionError(bad_result)
    print(json.dumps({"gate_status": "pass_cross_map_qdrl_interaction_smoke"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
