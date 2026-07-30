from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from urllib.parse import unquote

from aerocity_method.contracts.io import read_json_object, write_json_atomic
from aerocity_method.contracts.models import ABI_VERSION
from aerocity_method.contracts.registry import (
    ExperimentRegistry,
    SplitRegistry,
    ThirdPartyRegistry,
    load_json_yaml,
)
from aerocity_method.contracts.snapshot import build_source_snapshot

LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
TEXT_SUFFIXES = {".json", ".md", ".mmd", ".py", ".toml", ".yaml"}
OWNED_DIRECTORY_NAMES = ("src", "scripts", "configs", "manifests", "docs", "reason", "tests")
OWNED_ROOT_FILES = ("README.md", "LOCAL_ONLY.md", "pyproject.toml")


def _local_link(document: Path, raw_target: str) -> Path | None:
    target = raw_target.strip().strip("<>").split("#", 1)[0]
    if not target or "://" in target or target.startswith(("mailto:", "#")):
        return None
    target = unquote(target)
    if re.match(r"^/[A-Za-z]:/", target):
        return Path(target[1:])
    if re.match(r"^[A-Za-z]:[/\\]", target):
        return Path(target)
    return (document.parent / target).resolve()


def validate_reuse_manifest(root: Path, payload: dict[str, object]) -> list[str]:
    """Validate local successors while retaining dirty legacy hashes as evidence.

    The original import came from an intentionally dirty, now-retired local
    worktree.  Its hashes cannot be revalidated by requiring old paths to stay
    in the active repository.  Instead, every preserved legacy hash must name
    a present clean-room successor and at least one migrated verification test.
    """

    errors: list[str] = []
    if payload.get("schema_version") != "aerocity-method-reuse-v2":
        return ["schema_version"]
    source = payload.get("legacy_source")
    if not isinstance(source, dict) or set(source) != {
        "repository",
        "head",
        "worktree_was_dirty",
        "distribution_status",
    }:
        errors.append("legacy_source")
    entries = payload.get("entries")
    if not isinstance(entries, list) or not entries:
        return [*errors, "entries"]
    seen_legacy_paths: set[str] = set()
    for index, entry in enumerate(entries):
        prefix = f"entry[{index}]"
        if not isinstance(entry, dict) or set(entry) != {
            "legacy_path",
            "legacy_sha256",
            "decision",
            "successor_paths",
            "verification_tests",
        }:
            errors.append(f"{prefix}:fields")
            continue
        legacy_path = entry["legacy_path"]
        legacy_sha256 = entry["legacy_sha256"]
        successors = entry["successor_paths"]
        tests = entry["verification_tests"]
        if not isinstance(legacy_path, str) or not legacy_path or legacy_path in seen_legacy_paths:
            errors.append(f"{prefix}:legacy_path")
        else:
            seen_legacy_paths.add(legacy_path)
        if not isinstance(legacy_sha256, str) or SHA256_RE.fullmatch(legacy_sha256) is None:
            errors.append(f"{prefix}:legacy_sha256")
        if entry["decision"] not in {
            "semantic_rewrite",
            "golden_test_migration",
            "rewrite_later",
        }:
            errors.append(f"{prefix}:decision")
        for field_name, paths in (("successor", successors), ("test", tests)):
            if not isinstance(paths, list) or not paths or any(
                not isinstance(path, str) or not path for path in paths
            ):
                errors.append(f"{prefix}:{field_name}_paths")
                continue
            for relative in paths:
                candidate = (root / relative).resolve()
                if root not in candidate.parents or not candidate.is_file():
                    errors.append(f"{prefix}:missing_{field_name}:{relative}")
    return errors


def validate_repository(root: Path) -> dict[str, object]:
    root = root.resolve()
    decode_errors: list[str] = []
    json_errors: list[str] = []
    link_errors: list[str] = []
    # Third-party checkouts, virtual environments and build trees are intentionally
    # outside this scan.  They have their own licenses, encodings and manifest
    # formats and are verified by audit_external_baselines.py.  Recursively
    # scanning ``root`` would silently turn an upstream file into a project error
    # (or, worse, make validation depend on whether an optional environment exists).
    candidates = [
        path
        for directory in OWNED_DIRECTORY_NAMES
        for path in (root / directory).rglob("*")
        if (root / directory).is_dir()
    ]
    candidates.extend(root / name for name in OWNED_ROOT_FILES)
    text_files = sorted(
        {
            path.resolve()
            for path in candidates
            if path.is_file()
            and path.suffix.casefold() in TEXT_SUFFIXES
            and ".pytest_cache" not in path.parts
            and "__pycache__" not in path.parts
        }
    )
    decoded: dict[Path, str] = {}
    for path in text_files:
        try:
            decoded[path] = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            decode_errors.append(f"{path.relative_to(root)}: {exc}")
    structured = [
        path
        for path in text_files
        if path.suffix.casefold() in {".json", ".yaml"}
    ]
    for path in structured:
        try:
            json.loads(decoded[path])
        except (KeyError, json.JSONDecodeError) as exc:
            json_errors.append(f"{path.relative_to(root)}: {exc}")
    for document, content in decoded.items():
        if document.suffix.casefold() != ".md":
            continue
        for raw_target in LINK_RE.findall(content):
            target = _local_link(document, raw_target)
            if target is not None and not target.exists():
                link_errors.append(
                    f"{document.relative_to(root)} -> {raw_target}"
                )

    third = ThirdPartyRegistry(load_json_yaml(root / "manifests" / "third_party_manifest.yaml"))
    ExperimentRegistry(load_json_yaml(root / "manifests" / "experiment_registry.yaml"), third)
    SplitRegistry(load_json_yaml(root / "manifests" / "split_registry.yaml"))
    reuse = read_json_object(root / "manifests" / "reuse_manifest.json")
    reuse_mismatches = validate_reuse_manifest(root, reuse)
    snapshot_paths = [
        path.relative_to(root).as_posix()
        for base in ("src", "scripts", "configs", "manifests")
        for path in (root / base).rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    ]
    snapshot = build_source_snapshot(root, snapshot_paths)
    passed = not any((decode_errors, json_errors, link_errors, reuse_mismatches))
    return {
        "schema_version": ABI_VERSION,
        "status": "PASS" if passed else "FAIL",
        "utf8_files_checked": len(text_files),
        "structured_files_checked": len(structured),
        "markdown_files_checked": sum(path.suffix.casefold() == ".md" for path in text_files),
        "decode_errors": decode_errors,
        "json_errors": json_errors,
        "link_errors": link_errors,
        "reuse_mismatches": reuse_mismatches,
        "source_snapshot_hash": snapshot["snapshot_hash"],
        "source_snapshot_files": len(snapshot["files"]),
        "scope": {
            "owned_directories": list(OWNED_DIRECTORY_NAMES),
            "owned_root_files": list(OWNED_ROOT_FILES),
            "external_tree_validator": "scripts/audit_external_baselines.py",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate repository UTF-8, links and manifests")
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = validate_repository(args.root)
    write_json_atomic(args.output, report)
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    return 0 if report["status"] == "PASS" else 8


if __name__ == "__main__":
    raise SystemExit(main())
