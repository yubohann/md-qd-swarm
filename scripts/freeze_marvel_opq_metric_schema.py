"""Freeze the MARVEL O/P/Q metric schema without running experiments."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _add_project_path() -> None:
    root = project_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="paper_notes/marvel_opq_20260626_metric_schema")
    parser.add_argument("--strict", action="store_true")
    return parser


def _write_markdown(path: Path, schema: dict, validation: dict) -> None:
    lines = [
        "# MARVEL OPQ Metric Schema",
        "",
        f"schema: `{schema['schema']}`",
        f"ok: `{validation['ok']}`",
        f"experiments_running: `{schema['status']['experiments_running']}`",
        f"training_started: `{schema['status']['training_started']}`",
        f"official_rollouts_started: `{schema['status']['official_rollouts_started']}`",
        "",
        "## Official Primary Metrics",
        "",
    ]
    for name in schema["official_primary_fields"]:
        lines.append(f"- `{name}`")
    lines.extend(["", "## Proxy Diagnostics", ""])
    for name in schema["proxy_diagnostic_fields"]:
        lines.append(f"- `{name}`")
    lines.extend(["", "## Descriptor Axes", ""])
    lines.append(f"- OPQ behavior: `{', '.join(schema['opq_behavior_descriptor_axes'])}`")
    lines.append(f"- official archive: `{', '.join(schema['official_archive_descriptor_axes'])}`")
    lines.extend(["", "## Paper Table Rules", ""])
    for key, value in schema["paper_table_rules"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.extend(["", "## Claim Boundaries", ""])
    for item in schema["claim_boundaries"]:
        lines.append(f"- {item}")
    if validation["errors"]:
        lines.extend(["", "## Validation Errors", ""])
        for error in validation["errors"]:
            lines.append(f"- `{error}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    _add_project_path()
    from method.marvel_opq_metric_schema import build_metric_schema, validate_metric_schema

    args = build_argparser().parse_args()
    root = project_root()
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    schema = build_metric_schema()
    validation = validate_metric_schema(schema)
    payload = {"metric_schema": schema, "validation": validation}
    (output_dir / "marvel_opq_metric_schema.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output_dir / "marvel_opq_metric_schema.md", schema, validation)
    print(json.dumps({"output_dir": str(output_dir), "ok": validation["ok"]}, indent=2, ensure_ascii=False))
    return 0 if validation["ok"] or not args.strict else 1


if __name__ == "__main__":
    raise SystemExit(main())
