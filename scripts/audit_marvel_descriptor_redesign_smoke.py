"""Audit candidate redesigned descriptors from tiny official smoke telemetry."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _add_project_path() -> None:
    root = project_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke-json",
        nargs="+",
        default=[
            "paper_notes/marvel_opq_20260626_lite_descriptor_causality_smoke_m3_o_directional_features/marvel_opq_lite_no_degrade_smoke.json",
            "paper_notes/marvel_opq_20260626_lite_descriptor_causality_smoke_m3_o_directional_features_h16/marvel_opq_lite_no_degrade_smoke.json",
        ],
    )
    parser.add_argument("--output-dir", default="paper_notes/marvel_opq_20260626_descriptor_redesign_smoke_audit")
    parser.add_argument("--min-std", type=float, default=1.0e-3)
    return parser


def _resolve(path: str | Path) -> Path:
    out = Path(path)
    return out if out.is_absolute() else project_root() / out


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    try:
        return float(value)
    except Exception:
        return str(value)


def _load_rows(path: Path) -> tuple[list[Mapping[str, Any]], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("episodes", [])
    return [row for row in rows if isinstance(row, Mapping)], payload if isinstance(payload, dict) else {}


def _write_markdown(path: Path, report: Mapping[str, Any]) -> None:
    lines = [
        "# MARVEL Descriptor Redesign Smoke Audit",
        "",
        f"G0 redesign pass: `{report.get('g0_redesign_pass')}`",
        f"candidate controllability checked: `{report.get('candidate_controllability_checked')}`",
        f"record count: `{report.get('record_count')}`",
        "",
        "| Axis | Mean | Std | Min | Max | Nondegenerate |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in report.get("dimensions", []):
        lines.append(
            "| "
            f"`{row.get('name')}` | "
            f"{float(row.get('mean', 0.0)):.4f} | "
            f"{float(row.get('std', 0.0)):.4f} | "
            f"{float(row.get('minimum', 0.0)):.4f} | "
            f"{float(row.get('maximum', 0.0)):.4f} | "
            f"`{row.get('non_degenerate')}` |"
        )
    lines.extend(
        [
            "",
            "Boundary: this only freezes and checks candidate replacement descriptor measurability/nondegeneracy from smoke telemetry. It is not a full G0 pass because candidate controllability has not been proven.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    _add_project_path()
    from method.marvel_descriptor_redesign import audit_redesigned_descriptor_records

    args = build_argparser().parse_args()
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[Mapping[str, Any]] = []
    sources = []
    for item in args.smoke_json:
        path = _resolve(item)
        loaded_rows, payload = _load_rows(path)
        rows.extend(loaded_rows)
        sources.append(
            {
                "path": str(path),
                "episode_count": len(loaded_rows),
                "ok": bool(payload.get("ok", False)),
                "max_episode_step": (payload.get("config") or {}).get("max_episode_step"),
            }
        )
    report = audit_redesigned_descriptor_records(rows, min_std=float(args.min_std))
    report.update(
        {
            "sources": sources,
            "training_started": False,
            "official_rollouts_started": False,
            "weak_gate_started": False,
            "paper_table_eligible": False,
            "candidate_descriptor_formula_frozen": True,
            "next_action": "run candidate-feature controllability G0-redesign audit before returning to OPQ-lite training",
        }
    )
    (output_dir / "marvel_descriptor_redesign_smoke_audit.json").write_text(
        json.dumps(_jsonable(report), indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_dir / "marvel_descriptor_redesign_smoke_audit.md", _jsonable(report))
    print(json.dumps({"output_dir": str(output_dir), "nondegenerate_count": report.get("nondegenerate_count"), "g0_redesign_pass": False}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
