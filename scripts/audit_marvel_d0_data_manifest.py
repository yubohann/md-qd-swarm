"""Audit MARVEL D0 manifest discipline for diagnostic data sources.

D0 is a data-governance gate. It does not decide MARVEL success. It checks
whether newly collected diagnostic sources are reproducible, source-holdout
tagged, and tied to the plan/config hashes required before more data scaling.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "md_qd_swarm_marvel_d0_data_manifest_audit_v1"


def _resolve(path: str | Path) -> Path:
    item = Path(path)
    return item if item.is_absolute() else ROOT / item


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _json_hash(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _file_hash(path: Path | None) -> str | None:
    if path is None or not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _line_count(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for _ in handle)


def _load_optional_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return _read_json(path)


def _collection_map_files(smoke: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for report in smoke.get("candidate_reports") or []:
        if not isinstance(report, dict):
            continue
        for row in report.get("collection_rows") or []:
            if isinstance(row, dict) and row.get("map_file") is not None:
                out.append(str(row.get("map_file")))
        policy_rows = report.get("policy_rows") if isinstance(report.get("policy_rows"), dict) else {}
        for rows in policy_rows.values():
            if not isinstance(rows, list):
                continue
            for row in rows:
                if isinstance(row, dict) and row.get("map_file") is not None:
                    out.append(str(row.get("map_file")))
    return sorted(set(out))


def _episode_replay_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                rows.append(payload)
    return rows


def _episode_map_files(path: Path) -> list[str]:
    out = []
    for row in _episode_replay_rows(path):
        if row.get("map_file") is not None:
            out.append(str(row.get("map_file")))
    return sorted(set(out))


def _a8_metadata_from_episode_replay(path: Path) -> tuple[list[str], list[Any], list[Any]]:
    rotation_ids: list[str] = []
    heading_transforms: list[Any] = []
    inverse_descriptor_transforms: list[Any] = []
    for row in _episode_replay_rows(path):
        metadata = row.get("map_metadata") if isinstance(row.get("map_metadata"), dict) else {}
        if metadata.get("rotation_id") is not None:
            rotation_ids.append(str(metadata.get("rotation_id")))
        if metadata.get("heading_transform") is not None:
            heading_transforms.append(metadata.get("heading_transform"))
        if metadata.get("inverse_descriptor_transform") is not None:
            inverse_descriptor_transforms.append(metadata.get("inverse_descriptor_transform"))
    return sorted(set(rotation_ids)), heading_transforms, inverse_descriptor_transforms


def _a8_metadata_from_smoke(smoke: dict[str, Any], map_files: list[str] | None = None) -> tuple[list[str], list[Any], list[Any]]:
    contract = smoke.get("a8_rotation_contract") if isinstance(smoke.get("a8_rotation_contract"), dict) else {}
    metadata_by_file = contract.get("metadata_by_file") if isinstance(contract.get("metadata_by_file"), dict) else {}
    map_files = list(map_files or _collection_map_files(smoke))
    rotation_ids: list[str] = []
    heading_transforms: list[Any] = []
    inverse_descriptor_transforms: list[Any] = []
    for map_file in map_files:
        metadata = metadata_by_file.get(map_file)
        if not isinstance(metadata, dict):
            continue
        if metadata.get("rotation_id") is not None:
            rotation_ids.append(str(metadata.get("rotation_id")))
        if metadata.get("heading_transform") is not None:
            heading_transforms.append(metadata.get("heading_transform"))
        if metadata.get("inverse_descriptor_transform") is not None:
            inverse_descriptor_transforms.append(metadata.get("inverse_descriptor_transform"))
    return sorted(set(rotation_ids)), heading_transforms, inverse_descriptor_transforms


def _source_run_hash(source_run: Path) -> str | None:
    for name in ("run_config.json", "archive.json", "summary_compact.json", "run_summary.json"):
        h = _file_hash(source_run / name)
        if h:
            return h
    return None


def build_manifest(plan_path: Path) -> dict[str, Any]:
    plan = _read_json(plan_path)
    plan_hash = _file_hash(plan_path)
    source_run = _resolve(plan.get("source_run", ""))
    checkpoint_hash = _source_run_hash(source_run)

    rows: list[dict[str, Any]] = []
    collection_dirs = list(plan.get("collection_dirs") or [])
    index_dirs = list(plan.get("index_dirs") or [])
    configs = list(plan.get("configs") or [])

    for i, config in enumerate(configs):
        tag = str(config.get("tag") or f"source_{i:03d}")
        collection_dir = _resolve(collection_dirs[i]) if i < len(collection_dirs) else ROOT / "missing"
        index_dir = _resolve(index_dirs[i]) if i < len(index_dirs) else ROOT / "missing"
        smoke_path = collection_dir / "marvel_descriptor_residual_policy_smoke.json"
        transition_path = collection_dir / "marvel_abc_replay_transitions.jsonl"
        episode_path = collection_dir / "marvel_abc_replay_episodes.jsonl"
        index_report_path = index_dir / "marvel_a2_transition_no_degrade_index_report.json"

        smoke = _load_optional_json(smoke_path)
        index_report = _load_optional_json(index_report_path)
        smoke_config = smoke.get("config") if isinstance(smoke.get("config"), dict) else {}
        index_summary = index_report.get("summary") if isinstance(index_report.get("summary"), dict) else {}
        map_files = sorted(set(_collection_map_files(smoke) + _episode_map_files(episode_path)))
        smoke_rotation_ids, smoke_heading_transforms, smoke_inverse_descriptor_transforms = _a8_metadata_from_smoke(
            smoke,
            map_files,
        )
        episode_rotation_ids, episode_heading_transforms, episode_inverse_descriptor_transforms = (
            _a8_metadata_from_episode_replay(episode_path)
        )

        explicit_rotation_id = config.get("rotation_id") or smoke_config.get("rotation_id")
        heading_transform = config.get("heading_transform") or smoke_config.get("heading_transform")
        inverse_descriptor_transform = config.get("inverse_descriptor_transform") or smoke_config.get(
            "inverse_descriptor_transform"
        )
        if explicit_rotation_id is None and smoke_rotation_ids:
            explicit_rotation_id = smoke_rotation_ids
        if explicit_rotation_id is None and episode_rotation_ids:
            explicit_rotation_id = episode_rotation_ids
        if heading_transform is None and smoke_heading_transforms:
            heading_transform = smoke_heading_transforms
        if heading_transform is None and episode_heading_transforms:
            heading_transform = episode_heading_transforms
        if inverse_descriptor_transform is None and smoke_inverse_descriptor_transforms:
            inverse_descriptor_transform = smoke_inverse_descriptor_transforms
        if inverse_descriptor_transform is None and episode_inverse_descriptor_transforms:
            inverse_descriptor_transform = episode_inverse_descriptor_transforms

        row = {
            "schema": "md_qd_swarm_marvel_d0_source_manifest_v1",
            "source_id": tag,
            "source_tag": tag,
            "source_run": str(source_run),
            "split": str(config.get("split") or ""),
            "train_or_holdout_source_tag": str(config.get("split") or ""),
            "map_id": list(config.get("maps") or []),
            "map_files": map_files,
            "rotation_id": explicit_rotation_id,
            "rotation_metadata_explicit": bool(explicit_rotation_id),
            "heading_transform": heading_transform,
            "inverse_descriptor_transform": inverse_descriptor_transform,
            "seed": config.get("seed"),
            "z_budget": config.get("z_budget"),
            "snd_desired": config.get("snd_desired"),
            "config_hash": _json_hash(config),
            "smoke_config_hash": _json_hash(smoke_config) if smoke_config else None,
            "checkpoint_hash": checkpoint_hash,
            "plan_hash": plan_hash,
            "official_metric_schema_version": smoke.get("schema"),
            "local_metric_schema_version": index_report.get("schema"),
            "collection_dir": str(collection_dir),
            "index_dir": str(index_dir),
            "smoke_report": str(smoke_path),
            "index_report": str(index_report_path),
            "transition_replay": str(transition_path),
            "episode_replay": str(episode_path),
            "has_smoke_report": smoke_path.exists(),
            "has_index_report": index_report_path.exists(),
            "has_transition_replay": transition_path.exists(),
            "has_episode_replay": episode_path.exists(),
            "raw_transition_count": _line_count(transition_path),
            "episode_count": _line_count(episode_path),
            "indexed_transition_count": index_summary.get("indexed_transition_count"),
            "indexed_episode_count": index_summary.get("episode_count"),
            "archive_candidate_count": index_summary.get("candidate_count"),
            "no_degrade_positive_rate": index_summary.get("no_degrade_positive_rate"),
            "quality_delta_mean": index_summary.get("quality_delta_mean"),
            "landing_l2_mean": index_summary.get("landing_l2_mean"),
        }
        rows.append(row)

    required_fields = [
        "source_id",
        "map_id",
        "seed",
        "z_budget",
        "checkpoint_hash",
        "config_hash",
        "official_metric_schema_version",
        "local_metric_schema_version",
        "train_or_holdout_source_tag",
        "raw_transition_count",
        "episode_count",
        "archive_candidate_count",
    ]
    rotation_fields = ["rotation_id", "heading_transform", "inverse_descriptor_transform"]

    missing_by_source: dict[str, list[str]] = {}
    missing_rotation_by_source: dict[str, list[str]] = {}
    file_failures: dict[str, list[str]] = {}
    for row in rows:
        missing = []
        for field in required_fields:
            value = row.get(field)
            if value is None or value == "" or value == []:
                missing.append(field)
            if field in {"raw_transition_count", "episode_count", "archive_candidate_count"} and not value:
                if field not in missing:
                    missing.append(field)
        if missing:
            missing_by_source[str(row["source_id"])] = missing

        missing_rotation = [field for field in rotation_fields if not row.get(field)]
        if missing_rotation:
            missing_rotation_by_source[str(row["source_id"])] = missing_rotation

        absent_files = []
        for field in ("has_smoke_report", "has_index_report", "has_transition_replay", "has_episode_replay"):
            if not row.get(field):
                absent_files.append(field)
        if absent_files:
            file_failures[str(row["source_id"])] = absent_files

    source_count = len(rows)
    manifest_core_passed = bool(source_count and not missing_by_source and not file_failures)
    a8_rotation_metadata_passed = bool(source_count and not missing_rotation_by_source)
    d0_passed_for_more_collection = bool(manifest_core_passed)
    a8_passed_for_rotation_claim = bool(manifest_core_passed and a8_rotation_metadata_passed)

    return {
        "schema": SCHEMA,
        "plan": str(plan_path),
        "plan_hash": plan_hash,
        "source_count": source_count,
        "manifest_core_passed": manifest_core_passed,
        "d0_passed_for_more_diagnostic_collection": d0_passed_for_more_collection,
        "a8_rotation_metadata_passed": a8_rotation_metadata_passed,
        "a8_passed_for_rotation_claim": a8_passed_for_rotation_claim,
        "missing_required_fields_by_source": missing_by_source,
        "missing_rotation_fields_by_source": missing_rotation_by_source,
        "file_failures_by_source": file_failures,
        "required_fields": required_fields,
        "rotation_fields": rotation_fields,
        "sources": rows,
        "decision": (
            "d0_manifest_core_passed_but_a8_rotation_metadata_missing"
            if manifest_core_passed and not a8_rotation_metadata_passed
            else "d0_manifest_passed"
            if manifest_core_passed
            else "d0_manifest_failed"
        ),
        "boundary": (
            "D0 verifies source traceability only. It does not pass MARVEL P0, "
            "does not authorize official scale-up, and does not prove rotation "
            "equivariance unless A8 rotation metadata is explicit."
        ),
    }


def write_outputs(report: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "marvel_d0_data_manifest_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with (output_dir / "marvel_d0_source_manifest.jsonl").open("w", encoding="utf-8") as handle:
        for row in report["sources"]:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    lines = [
        "# MARVEL D0 Data Manifest Audit",
        "",
        f"Decision: `{report['decision']}`",
        f"Manifest core passed: `{report['manifest_core_passed']}`",
        f"D0 passed for more diagnostic collection: `{report['d0_passed_for_more_diagnostic_collection']}`",
        f"A8 rotation metadata passed: `{report['a8_rotation_metadata_passed']}`",
        f"A8 passed for rotation claim: `{report['a8_passed_for_rotation_claim']}`",
        f"Source count: `{report['source_count']}`",
        "",
        "## Boundary",
        "",
        "```text",
        report["boundary"],
        "```",
        "",
        "## Missing Required Fields",
        "",
        "```json",
        json.dumps(report["missing_required_fields_by_source"], indent=2, ensure_ascii=False),
        "```",
        "",
        "## Missing A8 Rotation Fields",
        "",
        "```json",
        json.dumps(report["missing_rotation_fields_by_source"], indent=2, ensure_ascii=False),
        "```",
        "",
        "## Sources",
        "",
        "| Source | Split | Maps | z | Transitions | Episodes | Candidates | Pos rate | Rotation explicit |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in report["sources"]:
        lines.append(
            "| {source} | {split} | {maps} | {z} | {transitions} | {episodes} | {cands} | {pos} | {rot} |".format(
                source=row["source_id"],
                split=row["split"],
                maps=",".join(str(item) for item in row["map_id"]),
                z=row["z_budget"],
                transitions=row["raw_transition_count"],
                episodes=row["episode_count"],
                cands=row["archive_candidate_count"],
                pos=row["no_degrade_positive_rate"],
                rot=row["rotation_metadata_explicit"],
            )
        )
    lines.append("")
    (output_dir / "marvel_d0_data_manifest_audit.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--plan",
        default="paper_notes/abc_exec_20260626_A5_rotating_map_collection_plan/marvel_a5_rotating_map_collection_plan.json",
    )
    parser.add_argument("--output-dir", default="paper_notes/abc_exec_20260626_D0_manifest_audit_after_A5")
    args = parser.parse_args()

    report = build_manifest(_resolve(args.plan))
    output_dir = _resolve(args.output_dir)
    write_outputs(report, output_dir)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "decision": report["decision"],
                "manifest_core_passed": report["manifest_core_passed"],
                "a8_rotation_metadata_passed": report["a8_rotation_metadata_passed"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
