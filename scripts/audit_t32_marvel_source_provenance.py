"""Fail-closed provenance audit for the local MARVEL source mirror.

The audit compares a local MARVEL mirror with an already-cloned, clean official
checkout.  It never clones, fetches, imports a model, starts Isaac, or changes
either source tree.  A matching source mirror is still not an executable T32
adapter, native reproduction, or a formal external-baseline result.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOCAL_ROOT = ROOT / "external" / "public_benchmarks" / "MARVEL"
DEFAULT_OFFICIAL_CHECKOUT = ROOT / "debug" / "marvel_source_provenance_20260713" / "official_checkout"
DEFAULT_OUTPUT = ROOT / "debug" / "marvel_source_provenance_20260713" / "marvel_source_provenance_audit.json"
DEFAULT_EXPECTED_ORIGIN = "https://github.com/marmotlab/MARVEL.git"

SCHEMA = "md_qd_swarm_t32_marvel_source_provenance_audit_v1"
IGNORED_TOP_LEVEL = {"load_model"}
IGNORED_PARTS = {"__pycache__"}
TEXT_NORMALIZED_SUFFIXES = {".py", ".md", ".txt", ".yml", ".yaml", ".cfg", ".ini"}
TEXT_NORMALIZED_NAMES = {"LICENSE"}
EXECUTION_CRITICAL_PATHS = (
    "driver.py",
    "parameter.py",
    "test_driver.py",
    "test_parameter.py",
    "utils/agent.py",
    "utils/env.py",
    "utils/env_test.py",
    "utils/model.py",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_line_ending_normalized_text(relative: str) -> bool:
    path = PurePosixPath(relative)
    return path.name in TEXT_NORMALIZED_NAMES or path.suffix.lower() in TEXT_NORMALIZED_SUFFIXES


def _normalized_text_sha256(path: Path) -> str | None:
    raw = path.read_bytes()
    if b"\0" in raw:
        return None
    return hashlib.sha256(raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")).hexdigest()


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def _relative(path: Path) -> str:
    return path.as_posix()


def _is_ignored(relative: str) -> bool:
    parts = PurePosixPath(relative).parts
    return bool(parts and parts[0] in IGNORED_TOP_LEVEL) or any(
        part in IGNORED_PARTS for part in parts
    ) or relative.endswith(".pyc")


def _rooted(value: Path) -> Path:
    path = value if value.is_absolute() else ROOT / value
    resolved = path.resolve()
    try:
        resolved.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise ValueError(f"Path escapes project root: {value}") from exc
    return resolved


def _git(checkout: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(checkout), *arguments],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(arguments)} failed ({result.returncode}): {result.stderr.strip()}"
        )
    return result.stdout


def _git_checkout_metadata(checkout: Path, expected_origin: str) -> dict[str, Any]:
    inside = _git(checkout, "rev-parse", "--is-inside-work-tree").strip() == "true"
    origin = _git(checkout, "config", "--get", "remote.origin.url").strip()
    commit = _git(checkout, "rev-parse", "HEAD").strip()
    dirty = _git(checkout, "status", "--porcelain=v1")
    return {
        "path": _relative(checkout.relative_to(ROOT)),
        "git_work_tree": inside,
        "origin": origin,
        "origin_matches_expected": origin.lower().rstrip("/") == expected_origin.lower().rstrip("/"),
        "commit": commit,
        "worktree_clean": not bool(dirty.strip()),
    }


def _tracked_paths(checkout: Path) -> list[str]:
    raw = _git(checkout, "ls-files", "-z")
    paths = [item.replace("\\", "/") for item in raw.split("\0") if item]
    return sorted(path for path in paths if not _is_ignored(path))


def _local_source_paths(local_root: Path) -> list[str]:
    paths: list[str] = []
    for path in local_root.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(local_root).as_posix()
        if not _is_ignored(relative):
            paths.append(relative)
    return sorted(paths)


def _file_row(path: str, official_root: Path, local_root: Path) -> dict[str, Any]:
    official = official_root / path
    local = local_root / path
    official_present = official.is_file()
    local_present = local.is_file()
    official_hash = _sha256(official) if official_present else None
    local_hash = _sha256(local) if local_present else None
    normalization_allowed = _is_line_ending_normalized_text(path)
    official_normalized_hash = (
        _normalized_text_sha256(official) if official_present and normalization_allowed else None
    )
    local_normalized_hash = (
        _normalized_text_sha256(local) if local_present and normalization_allowed else None
    )
    raw_match = official_present and local_present and official_hash == local_hash
    line_ending_only = bool(
        not raw_match
        and normalization_allowed
        and official_normalized_hash is not None
        and official_normalized_hash == local_normalized_hash
    )
    return {
        "path": path,
        "official_present": official_present,
        "local_present": local_present,
        "raw_byte_comparison": {
            "official_sha256": official_hash,
            "local_sha256": local_hash,
            "match": raw_match,
        },
        "line_ending_normalization": {
            "allowed": normalization_allowed,
            "official_sha256": official_normalized_hash,
            "local_sha256": local_normalized_hash,
            "line_ending_only_difference": line_ending_only,
        },
        "source_content_match": raw_match or line_ending_only,
    }


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _self_test() -> dict[str, bool]:
    return {
        "ignores_python_cache": _is_ignored("utils/__pycache__/model.cpython-312.pyc"),
        "ignores_model_checkpoint_directory": _is_ignored("load_model/MARVEL/checkpoint.pth"),
        "keeps_execution_source": not _is_ignored("utils/agent.py"),
        "normalizes_only_declared_text_paths": _is_line_ending_normalized_text("utils/model.py")
        and not _is_line_ending_normalized_text("maps_medium/1.png"),
        "canonical_signature_order_invariant": _canonical_sha256([{"path": "a"}, {"path": "b"}])
        == _canonical_sha256([{"path": "a"}, {"path": "b"}]),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-root", type=Path, default=DEFAULT_LOCAL_ROOT)
    parser.add_argument("--official-checkout", type=Path, default=DEFAULT_OFFICIAL_CHECKOUT)
    parser.add_argument("--expected-origin", default=DEFAULT_EXPECTED_ORIGIN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test:
        checks = _self_test()
        print(json.dumps({"checks": checks, "passed": all(checks.values())}, indent=2, sort_keys=True))
        return 0 if all(checks.values()) else 1

    local_root = _rooted(args.local_root)
    official_checkout = _rooted(args.official_checkout)
    output = _rooted(args.output)
    if not local_root.is_dir():
        raise FileNotFoundError(f"Local MARVEL root is missing: {local_root}")
    if not official_checkout.is_dir():
        raise FileNotFoundError(f"Official MARVEL checkout is missing: {official_checkout}")

    checkout = _git_checkout_metadata(official_checkout, str(args.expected_origin))
    tracked = _tracked_paths(official_checkout)
    local_paths = _local_source_paths(local_root)
    rows = [_file_row(path, official_checkout, local_root) for path in tracked]
    mismatches = [row for row in rows if row["source_content_match"] is not True]
    line_ending_only_differences = [
        row
        for row in rows
        if (row["line_ending_normalization"] or {}).get("line_ending_only_difference") is True
    ]
    extras = sorted(set(local_paths) - set(tracked))
    critical_rows = [_file_row(path, official_checkout, local_root) for path in EXECUTION_CRITICAL_PATHS]
    raw_official_signature_rows = [
        {
            "path": row["path"],
            "sha256": (row["raw_byte_comparison"] or {}).get("official_sha256"),
        }
        for row in rows
        if row["official_present"]
    ]
    raw_local_signature_rows = [
        {
            "path": row["path"],
            "sha256": (row["raw_byte_comparison"] or {}).get("local_sha256"),
        }
        for row in rows
        if row["local_present"]
    ]
    content_official_signature_rows = [
        {
            "path": row["path"],
            "sha256": (row["line_ending_normalization"] or {}).get("official_sha256")
            or (row["raw_byte_comparison"] or {}).get("official_sha256"),
        }
        for row in rows
        if row["official_present"]
    ]
    content_local_signature_rows = [
        {
            "path": row["path"],
            "sha256": (row["line_ending_normalization"] or {}).get("local_sha256")
            or (row["raw_byte_comparison"] or {}).get("local_sha256"),
        }
        for row in rows
        if row["local_present"]
    ]
    checks = {
        "official_checkout_is_git_worktree": checkout["git_work_tree"] is True,
        "official_origin_matches_expected": checkout["origin_matches_expected"] is True,
        "official_checkout_clean": checkout["worktree_clean"] is True,
        "official_tracked_source_nonempty": bool(tracked),
        "all_official_source_content_matches_local": not mismatches,
        "local_source_has_no_untracked_nonmodel_files": not extras,
        "execution_critical_files_all_match": all(
            row["source_content_match"] is True for row in critical_rows
        ),
    }
    exact_source_bound = all(checks.values())
    report = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "CPU-only source-provenance audit; no model import, inference, Isaac, Brax, external environment, training, rollout, or T32 row.",
        "execution_guard": {
            "network_access_by_audit": False,
            "model_inference_executed": False,
            "isaac_started": False,
            "brax_episode_started": False,
            "external_environment_episode_started": False,
            "training_started": False,
            "t32_rollout_started": False,
            "formal_row_generated": False,
        },
        "audit_source": {
            "path": _relative(Path(__file__).resolve().relative_to(ROOT)),
            "sha256": _sha256(Path(__file__).resolve()),
        },
        "inputs": {
            "local_root": _relative(local_root.relative_to(ROOT)),
            "official_checkout": checkout,
            "ignored_paths": {
                "top_level_directories": sorted(IGNORED_TOP_LEVEL),
                "path_components": sorted(IGNORED_PARTS),
                "suffixes": [".pyc"],
                "rationale": "Generated bytecode and the separately-audited model checkpoint are not source-provenance inputs.",
            },
            "line_ending_policy": {
                "normalized_extensions": sorted(TEXT_NORMALIZED_SUFFIXES),
                "normalized_filenames": sorted(TEXT_NORMALIZED_NAMES),
                "normalization": "CRLF and CR are normalized to LF only for declared text files without NUL bytes; binary files remain byte-exact.",
            },
        },
        "comparison": {
            "official_tracked_source_file_count": len(tracked),
            "local_comparable_source_file_count": len(local_paths),
            "raw_official_source_signature_sha256": _canonical_sha256(raw_official_signature_rows),
            "raw_local_source_signature_sha256": _canonical_sha256(raw_local_signature_rows),
            "content_official_source_signature_sha256": _canonical_sha256(content_official_signature_rows),
            "content_local_source_signature_sha256": _canonical_sha256(content_local_signature_rows),
            "source_content_mismatch_count": len(mismatches),
            "source_content_mismatches": mismatches,
            "line_ending_only_difference_count": len(line_ending_only_differences),
            "line_ending_only_differences": line_ending_only_differences,
            "local_extra_file_count": len(extras),
            "local_extra_files": extras,
            "execution_critical_files": critical_rows,
        },
        "checks": checks,
        "gate": {
            "status": (
                "pass_marvel_local_source_exactly_matches_official_checkout"
                if exact_source_bound
                else "fail_marvel_local_source_diverges_from_official_checkout"
            ),
            "passed": exact_source_bound,
            "source_authenticity_ready": exact_source_bound,
            "formal_external_baseline_ready": False,
            "reason": (
                "The local mirror exactly matches the clean, versioned official checkout."
                if exact_source_bound
                else "The local mirror differs from the clean official checkout or lacks a required provenance condition."
            ),
        },
        "claim_boundary": [
            "A source-provenance pass authenticates source content only; it does not prove checkpoint provenance, native MARVEL reproduction, a T32 bridge, safety lineage, an executable adapter smoke, or formal readiness.",
            "A source-provenance failure must keep the mirror classified as a local modified source mirror; it is not an algorithmic negative result.",
            "This audit never modifies the local mirror, official checkout, C3 artifacts, registry, CURRENT_STATUS, or sealed splits.",
        ],
    }
    _write_json_atomic(output, report)
    print(
        json.dumps(
            {
                "output": _relative(output.relative_to(ROOT)),
                "gate": report["gate"]["status"],
                "source_content_mismatch_count": len(mismatches),
                "line_ending_only_difference_count": len(line_ending_only_differences),
                "local_extra_file_count": len(extras),
                "execution_critical_match": checks["execution_critical_files_all_match"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if exact_source_bound else 1


if __name__ == "__main__":
    raise SystemExit(main())
