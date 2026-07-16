"""Build a privacy-safe, streaming inventory of historical project failures.

The audit covers the complete MD-QD-Swarm project and related T32/C3/City-Lite
artifacts elsewhere in the parent repository, including ignored debug outputs.
Large logs are scanned line by line instead of being skipped.  The output keeps
only paths, headings, categories, counts, and sample line numbers; it never
copies target coordinates, hidden manifests, telemetry payloads, or raw logs.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any, Iterable


PROJECT = Path(__file__).resolve().parents[1]
REPOSITORY = PROJECT.parents[1]
TEXT_SUFFIXES = {
    ".csv", ".err", ".json", ".jsonl", ".log", ".md", ".out",
    ".py", ".toml", ".txt", ".yaml", ".yml",
}
LARGE_TEXT_BYTES = 8 * 1024 * 1024
RELATED_PATH = re.compile(r"(?:t32|c3|md[_-]?qd|city[_-]?lite|rivermark)", re.IGNORECASE)
HISTORICAL_FILE = re.compile(
    r"(?:fail|bug|audit|result|status|finding|hypoth|eliminat|diagnos|stage|"
    r"smoke|verif|completion|cancel|reconcil|registry|plan|ledger|retir|"
    r"quarantine|preflight)",
    re.IGNORECASE,
)
CANONICAL_DEBUG_FILE = re.compile(
    r"^(?:findings|hypotheses|eliminated|failure_cases|failure_ledger|debug_findings)"
    r"\.(?:md|json|ya?ml)$",
    re.IGNORECASE,
)
FAILURE_SIGNAL = re.compile(
    r"(?:\bfail(?:ed|ure)?\b|\berror\b|\bbug\b|root[_ -]?cause|\bpartial\b|"
    r"cancel(?:led|lation)?|retir(?:ed|ement)|quarantine|mismatch|invalid|"
    r"reject(?:ed|ion)?|leak(?:age)?|drift|regress(?:ion|ed)?|crash|hang|"
    r"timeout|blocked|missing|unknown|non[-_ ]?finite|\bnan\b|失败|错误|"
    r"漏洞|根因|证伪|取消|退役|隔离|回退|不一致|缺失|阻塞|崩溃|超时)",
    re.IGNORECASE,
)
HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*$")
CATEGORIES: dict[str, re.Pattern[str]] = {
    "route_execution_semantics": re.compile(
        r"route|handoff|endpoint|rejoin|path[_ -]?planner|trajectory|路线|接回|端点",
        re.IGNORECASE,
    ),
    "counterfactual_scoring": re.compile(
        r"counterfactual|regret|gain|opportunity[_ -]?cost|coverage|overlap|workload|"
        r"反事实|遗憾|覆盖|重叠|工作量",
        re.IGNORECASE,
    ),
    "target_geometry_sampling": re.compile(
        r"target|manifest|geometry|sampler|distribution|目标|点位|采样|分布",
        re.IGNORECASE,
    ),
    "sensor_detection_confirmation": re.compile(
        r"lidar|radar|sensor|visibility|visible|fov|line[_ -]?of[_ -]?sight|\blos\b|"
        r"confirm|detect|found|传感|雷达|可见|确认|发现",
        re.IGNORECASE,
    ),
    "runtime_completion_process": re.compile(
        r"runtime|process|completion|partial|cancel|crash|timeout|exit|hang|isaac|\bkit\b|"
        r"运行|进程|完成|崩溃|超时",
        re.IGNORECASE,
    ),
    "parser_command_authorization_hash": re.compile(
        r"parser|\bcli\b|command|authorization|dispatch|hash|binding|\babi\b|"
        r"命令|授权|绑定|哈希",
        re.IGNORECASE,
    ),
    "seed_cohort_split_preregistration": re.compile(
        r"seed|cohort|split|fresh|retired|consumed|prereg|种子|队列|划分|预注册|退役",
        re.IGNORECASE,
    ),
    "metric_curve_gate": re.compile(
        r"u(?:10|20|30|40|50|120|150|220|440|490|500)|auc|aurc|curve|metric|gate|"
        r"non[-_ ]?regression|曲线|指标|门槛",
        re.IGNORECASE,
    ),
    "hidden_leakage_oracle": re.compile(
        r"hidden|leak|oracle|teacher|coordinate|隐藏|泄露|坐标|神谕",
        re.IGNORECASE,
    ),
    "multiagent_allocation_duplicates": re.compile(
        r"duplicate|overlap|workload|cluster|assignment|allocation|multi[-_ ]?agent|swarm|"
        r"重复|聚集|分配|多机|无人机群",
        re.IGNORECASE,
    ),
    "candidate_slate_source_lineage": re.compile(
        r"candidate|source|lineage|slate|family|\bf9\b|descriptor|diffusion|"
        r"候选|来源|谱系|动作族",
        re.IGNORECASE,
    ),
    "controller_safety_physics": re.compile(
        r"controller|collision|safety|guard|thrust|physics|clearance|控制器|碰撞|安全|物理",
        re.IGNORECASE,
    ),
    "training_checkpoint_feature_abi": re.compile(
        r"train(?:ing)?|checkpoint|gradient|loss|feature|c1b|selector|actor|critic|"
        r"训练|检查点|梯度|特征",
        re.IGNORECASE,
    ),
    "scene_asset_reference": re.compile(
        r"scene|usd|asset|reference|city|场景|资产|引用",
        re.IGNORECASE,
    ),
    "authority_git_documentation": re.compile(
        r"status|registry|plan|authority|git|commit|push|状态|注册表|计划|权限|提交",
        re.IGNORECASE,
    ),
    "numeric_missing_unknown_integrity": re.compile(
        r"nan|finite|missing|null|none|unknown|zero|numeric|schema|缺失|未知|零|数值|模式",
        re.IGNORECASE,
    ),
}
CATEGORY_UNION = re.compile(
    "|".join(f"(?P<{name}>{pattern.pattern})" for name, pattern in CATEGORIES.items()),
    re.IGNORECASE,
)


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise ValueError(f"refusing to overwrite historical inventory: {path}")
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _is_related(path: Path) -> bool:
    try:
        path.relative_to(PROJECT)
        return True
    except ValueError:
        return bool(RELATED_PATH.search(str(path)))


def _artifact_kind(path: Path) -> str:
    lowered = {part.lower() for part in path.parts}
    if "debug" in lowered or "paper_notes" in lowered:
        return "historical_evidence"
    if path.suffix.lower() == ".py":
        return "code_guard_or_diagnostic"
    if any(token in path.name.lower() for token in (
        "status", "registry", "plan", "finding", "failure", "result", "audit"
    )):
        return "authority_or_evidence"
    return "other_text_record"


def _candidate_paths(*, output: Path) -> tuple[list[Path], int]:
    listed = subprocess.run(
        ["rg", "--files", "-uu", str(REPOSITORY)],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    output = output.resolve()
    all_text_paths: list[Path] = []
    for raw in listed.stdout.splitlines():
        path = Path(raw)
        if path.suffix.lower() not in TEXT_SUFFIXES or not _is_related(path):
            continue
        resolved = path.resolve()
        if resolved == output or resolved.name.startswith("historical_failure_inventory"):
            continue
        all_text_paths.append(resolved)
    candidates = sorted(
        path
        for path in all_text_paths
        if HISTORICAL_FILE.search(path.name)
        or path.name in {"CURRENT_STATUS.json", "CURRENT_STATUS.md", "EXPERIMENT_REGISTRY.yaml"}
        or (
            path.suffix.lower() in {".md", ".yaml", ".yml"}
            and any("plan" in part.lower() for part in path.parts)
        )
        or CANONICAL_DEBUG_FILE.match(path.name)
    )
    return candidates, len(all_text_paths)


def _categories_in_text(value: str) -> set[str]:
    return {
        str(match.lastgroup)
        for match in CATEGORY_UNION.finditer(value)
        if match.lastgroup
    }


def _scan_large_with_rg(path: Path) -> tuple[int, list[int], set[str], list[str]]:
    """Scan a large log once with ripgrep instead of Python regex per line."""

    count_result = subprocess.run(
        ["rg", "-c", "--no-filename", "--color", "never", FAILURE_SIGNAL.pattern, path.name],
        cwd=path.parent,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if count_result.returncode not in {0, 1}:
        raise OSError(f"ripgrep failed for {path}")
    failure_count = int(count_result.stdout.strip() or "0")
    sample_result = subprocess.run(
        ["rg", "-n", "-m", "24", "--no-filename", "--color", "never", FAILURE_SIGNAL.pattern, path.name],
        cwd=path.parent,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if sample_result.returncode not in {0, 1}:
        raise OSError(f"ripgrep sample failed for {path}")
    sample_lines: list[int] = []
    sample_text: list[str] = []
    for line in sample_result.stdout.splitlines():
        number, separator, content = line.partition(":")
        if separator and number.isdigit():
            sample_lines.append(int(number))
            sample_text.append(content)
    categories = _categories_in_text(str(path)) | _categories_in_text("\n".join(sample_text))
    return failure_count, sample_lines[:24], categories, []


def _scan_lines(path: Path) -> tuple[int, list[int], set[str], list[str]]:
    if path.stat().st_size > LARGE_TEXT_BYTES:
        return _scan_large_with_rg(path)
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    lines = text.splitlines()
    failure_lines = [
        line_number
        for line_number, line in enumerate(lines, start=1)
        if FAILURE_SIGNAL.search(line)
    ]
    categories = {
        name for name, pattern in CATEGORIES.items() if pattern.search(text)
    }
    headings: list[str] = []
    if CANONICAL_DEBUG_FILE.match(path.name):
        for line in lines:
            match = HEADING.match(line)
            if match and len(headings) < 160:
                headings.append(match.group(1).strip())
    return len(failure_lines), failure_lines[:24], categories, headings


def _sum_category_signals(records: Iterable[dict[str, Any]]) -> Counter[str]:
    result: Counter[str] = Counter()
    for row in records:
        for category in row["categories"]:
            result[category] += int(row["failure_signal_count"])
    return result


def scan(*, output: Path) -> dict[str, Any]:
    candidates, scanned_text_files = _candidate_paths(output=output)
    records: list[dict[str, Any]] = []
    canonical_documents: list[dict[str, Any]] = []
    large_file_records: list[dict[str, Any]] = []
    read_errors = 0
    for path in candidates:
        try:
            size = path.stat().st_size
            failure_count, sample_lines, categories, headings = _scan_lines(path)
        except OSError:
            read_errors += 1
            continue
        category_names = sorted(categories or {"unclassified_failure_record"})
        if CANONICAL_DEBUG_FILE.match(path.name):
            canonical_documents.append({
                "path": str(path),
                "relative_to_repository": str(path.relative_to(REPOSITORY.resolve())),
                "size_bytes": size,
                "headings": headings,
                "failure_signal_count": failure_count,
                "categories": category_names,
            })
        if failure_count <= 0:
            continue
        record = {
            "path": str(path),
            "relative_to_repository": str(path.relative_to(REPOSITORY.resolve())),
            "artifact_kind": _artifact_kind(path),
            "size_bytes": size,
            "failure_signal_count": failure_count,
            "sample_line_numbers": sample_lines,
            "categories": category_names,
        }
        records.append(record)
        if size > LARGE_TEXT_BYTES:
            large_file_records.append(dict(record))

    records.sort(key=lambda row: (-int(row["failure_signal_count"]), str(row["path"])))
    canonical_documents.sort(key=lambda row: str(row["path"]))
    large_file_records.sort(key=lambda row: (-int(row["size_bytes"]), str(row["path"])))
    category_files = Counter(category for row in records for category in row["categories"])
    category_signals = _sum_category_signals(records)
    artifact_kinds = Counter(str(row["artifact_kind"]) for row in records)
    findings_count = sum(Path(row["path"]).name.lower() == "findings.md" for row in canonical_documents)
    return {
        "schema": "md_qd_swarm_t32_historical_failure_inventory_v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scan_roots": [str(PROJECT), str(REPOSITORY)],
        "privacy_contract": (
            "Paths, headings, categories, counts and line numbers only; no raw text, "
            "target coordinates, hidden manifests, or telemetry payloads."
        ),
        "summary": {
            "scanned_text_files": scanned_text_files,
            "historical_candidate_files": len(candidates),
            "failure_record_files": len(records),
            "failure_signal_occurrences": sum(int(row["failure_signal_count"]) for row in records),
            "large_text_files_scanned": len(large_file_records),
            "large_text_bytes_scanned": sum(int(row["size_bytes"]) for row in large_file_records),
            "skipped_large_text_files": 0,
            "canonical_debug_documents": len(canonical_documents),
            "findings_files": findings_count,
            "read_errors": read_errors,
            "artifact_kind_counts": dict(sorted(artifact_kinds.items())),
            "category_file_counts": dict(sorted(category_files.items())),
            "category_failure_signal_counts": dict(sorted(category_signals.items())),
        },
        "large_file_records": large_file_records,
        "canonical_debug_documents": canonical_documents,
        "records": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(PROJECT):
        parser.error("output must be project-local")
    payload = scan(output=output)
    _atomic_json(output, payload)
    print(json.dumps(payload["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
