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
    "reason",
    "ship-log.md",
    "src",
    "tests",
    "tools",
}
FORBIDDEN_TERMS = ("MARVEL", "Stage-E", "Stage-G", "T32_SPLIT_PLANS", "RUN_C3_UNTIL_TERMINAL")
ABSOLUTE_PATH = re.compile(r"(?:[A-Za-z]:\\|/home/|/Users/)")
METHOD_PUBLIC_CONTRACTS = {
    "MethodSpec",
    "PublicEpisodeSpec",
    "PublicScenarioSpec",
}
METHOD_PUBLIC_RUNTIME = {"ActionProposal", "PublicActionOutcome"}
METHOD_PUBLIC_MODULES = {"md_qd_swarm.public_progress"}
FORBIDDEN_RUNTIME_PACKAGES = {"rivermark_benchmark"}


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


def _resolved_import_from(path: Path, node: ast.ImportFrom) -> str:
    """Resolve one package-relative import to its absolute dotted module."""
    if node.level == 0:
        return node.module or ""
    try:
        src_index = path.parts.index("src")
    except ValueError:
        return node.module or ""
    package = list(path.parts[src_index + 1 : -1])
    parents_to_drop = node.level - 1
    if parents_to_drop > len(package):
        return node.module or ""
    if parents_to_drop:
        package = package[:-parents_to_drop]
    if node.module:
        package.extend(node.module.split("."))
    return ".".join(package)


def _method_boundary_failures(path: Path, tree: ast.AST) -> list[str]:
    """Reject every method-side route to evaluator-private project modules."""
    failures: list[str] = []
    relative = path if not path.is_absolute() else path.relative_to(ROOT)

    def is_private_module(module: str) -> bool:
        is_project_module = module == "md_qd_swarm" or module.startswith("md_qd_swarm.")
        is_method_module = module == "md_qd_swarm.method" or module.startswith(
            "md_qd_swarm.method."
        )
        return is_project_module and not is_method_module

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
            module = node.args[0].value
            function_name = (
                node.func.id
                if isinstance(node.func, ast.Name)
                else node.func.attr
                if isinstance(node.func, ast.Attribute)
                else ""
            )
            if (
                function_name in {"__import__", "import_module"}
                and isinstance(module, str)
                and is_private_module(module)
            ):
                failures.append(
                    f"method dynamically imports private project module {module!r}: {relative}"
                )
            continue
        if isinstance(node, ast.Import):
            for alias in node.names:
                module = alias.name
                if is_private_module(module):
                    failures.append(f"method imports private project module {module!r}: {relative}")
            continue
        if not isinstance(node, ast.ImportFrom):
            continue

        module = _resolved_import_from(path, node)
        imported = {alias.name for alias in node.names}
        if module == "md_qd_swarm":
            leaked = imported - METHOD_PUBLIC_CONTRACTS
            if leaked:
                failures.append(
                    f"method imports non-public package exports {sorted(leaked)}: {relative}"
                )
        elif module == "md_qd_swarm.contracts":
            leaked = imported - METHOD_PUBLIC_CONTRACTS
            if leaked:
                failures.append(
                    f"method imports evaluator-private contracts {sorted(leaked)}: {relative}"
                )
        elif module == "md_qd_swarm.runtime":
            failures.append(f"method imports runtime aggregation boundary: {relative}")
        elif module == "md_qd_swarm.runtime.receipts":
            leaked = imported - METHOD_PUBLIC_RUNTIME
            if leaked:
                failures.append(
                    f"method imports runtime-private evidence {sorted(leaked)}: {relative}"
                )
        elif module in METHOD_PUBLIC_MODULES:
            continue
        elif is_private_module(module):
            failures.append(f"method imports private project module {module!r}: {relative}")
    return failures


def _external_runtime_import_failures(path: Path, tree: ast.AST) -> list[str]:
    """Keep reference repositories out of this project's runtime graph."""

    failures: list[str] = []
    relative = path if not path.is_absolute() else path.relative_to(ROOT)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            modules = [node.module or ""]
        elif (
            isinstance(node, ast.Call)
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            function_name = (
                node.func.id
                if isinstance(node.func, ast.Name)
                else node.func.attr
                if isinstance(node.func, ast.Attribute)
                else ""
            )
            modules = (
                [node.args[0].value] if function_name in {"__import__", "import_module"} else []
            )
        else:
            modules = []
        for module in modules:
            if any(
                module == package or module.startswith(package + ".")
                for package in FORBIDDEN_RUNTIME_PACKAGES
            ):
                failures.append(
                    f"external reference package imported at runtime {module!r}: {relative}"
                )
    return failures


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
        failures.extend(_external_runtime_import_failures(path, tree))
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
    method_root = ROOT / "src" / "md_qd_swarm" / "method"
    if method_root.exists():
        for path in method_root.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            failures.extend(_method_boundary_failures(path, tree))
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
