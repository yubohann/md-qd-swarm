"""Fail-closed checks for the reviewed repository surface."""

from __future__ import annotations

import ast
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_TOP = {
    ".gitattributes",
    ".gitignore",
    ".github",
    "CHANGELOG.md",
    "CONTRIBUTING.md",
    "LICENSE",
    "README.md",
    "SECURITY.md",
    "docs",
    "examples",
    "pyproject.toml",
    "ship-log.md",
    "src",
    "tests",
    "tools",
}
FORBIDDEN_TERMS = ("MARVEL", "Stage-E", "Stage-G", "T32_SPLIT_PLANS", "RUN_C3_UNTIL_TERMINAL")
ABSOLUTE_PATH = re.compile(r"(?:[A-Za-z]:\\|/home/|/Users/)")


def _python_files() -> list[Path]:
    files: list[Path] = []
    for root_name in ("src", "tests", "tools"):
        root = ROOT / root_name
        if root.exists():
            files.extend(root.rglob("*.py"))
    return files


def _tracked_existing() -> set[Path]:
    output = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    return {ROOT / item for item in output.decode().split("\0") if item and (ROOT / item).exists()}


def _local_module(path: Path, module: str, level: int) -> Path:
    current = path.parent
    for _ in range(max(0, level - 1)):
        current = current.parent
    if module:
        current = current.joinpath(*module.split("."))
    return current


def check() -> list[str]:
    failures: list[str] = []
    for path in _tracked_existing():
        relative = path.relative_to(ROOT)
        if relative.parts[0] not in ALLOWED_TOP:
            failures.append(f"unreviewed tracked path: {relative}")
    files = _python_files()
    for path in files:
        if path.resolve() == (ROOT / "tools" / "check_repository.py").resolve():
            continue
        text = path.read_text(encoding="utf-8")
        if ABSOLUTE_PATH.search(text):
            failures.append(f"absolute workstation path: {path.relative_to(ROOT)}")
        for term in FORBIDDEN_TERMS:
            if term in text:
                failures.append(f"retired term {term!r}: {path.relative_to(ROOT)}")
        try:
            tree = ast.parse(text, filename=str(path))
        except SyntaxError as exc:
            failures.append(f"syntax error {path.relative_to(ROOT)}: {exc}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level:
                candidate = _local_module(path, node.module or "", node.level)
                if (
                    candidate.with_suffix(".py") not in files
                    and (candidate / "__init__.py") not in files
                ):
                    failures.append(
                        f"missing local import {node.module!r}: {path.relative_to(ROOT)}"
                    )
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith(
                        ("method", "mdqd", "envs", "rl", "algorithms", "baselines")
                    ):
                        failures.append(
                            f"retired absolute import {alias.name!r}: {path.relative_to(ROOT)}"
                        )
    taskgen = ROOT / "src" / "md_qd_swarm" / "taskgen"
    if taskgen.exists():
        for path in taskgen.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)) and "method" in (
                    getattr(node, "module", "") or ""
                ):
                    failures.append(
                        f"task generation references method boundary: {path.relative_to(ROOT)}"
                    )
    return failures


def main() -> int:
    failures = check()
    if failures:
        print("REPOSITORY CHECK FAILED")
        print("\n".join(f"- {failure}" for failure in failures))
        return 1
    print(f"REPOSITORY CHECK PASSED ({len(_python_files())} Python files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
