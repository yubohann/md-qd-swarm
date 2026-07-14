"""Check official public benchmark availability for MD-QD-Swarm."""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from mdqd.io import load_structured_config, write_json


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/public_benchmarks.yaml")
    parser.add_argument("--output-dir", default="results/public_benchmarks")
    parser.add_argument("--remote-timeout", type=int, default=20)
    parser.add_argument("--skip-remote", action="store_true", default=True)
    parser.add_argument("--check-remote", dest="skip_remote", action="store_false")
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _import_candidates(names: list[str]) -> list[dict[str, Any]]:
    rows = []
    for name in names:
        spec = importlib.util.find_spec(name)
        rows.append({"name": name, "available": bool(spec), "origin": getattr(spec, "origin", None) if spec else None})
    return rows


def _repo_status(root: Path, rel: str, expected_files: list[str]) -> dict[str, Any]:
    path = root / rel
    exists = path.exists()
    expected = {item: (path / item).exists() for item in expected_files}
    git_dir = path / ".git"
    return {
        "path": str(path),
        "exists": exists,
        "is_git_repo": git_dir.exists(),
        "expected_files": expected,
        "complete_enough": bool(exists and all(expected.values())),
    }


def _remote_status(url: str, timeout: int) -> dict[str, Any]:
    try:
        result = subprocess.run(
            ["git", "ls-remote", "--heads", url],
            capture_output=True,
            text=True,
            timeout=max(3, timeout),
            check=False,
        )
        return {
            "url": url,
            "returncode": result.returncode,
            "reachable": result.returncode == 0 and bool(result.stdout.strip()),
            "stdout_head": result.stdout.splitlines()[:5],
            "stderr_head": result.stderr.splitlines()[:5],
        }
    except subprocess.TimeoutExpired:
        return {"url": url, "returncode": None, "reachable": False, "timeout_s": timeout, "error": "timeout"}
    except Exception as exc:
        return {"url": url, "returncode": None, "reachable": False, "error": f"{type(exc).__name__}: {exc}"}


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# Public Benchmark Availability",
        "",
        f"Generated: `{report['timestamp']}`",
        "",
        "| Benchmark | Import ready | Local repo complete | Remote reachable | Role |",
        "|---|---:|---:|---:|---|",
    ]
    for item in report["benchmarks"]:
        import_ready = any(row["available"] for row in item["imports"])
        repo_ready = bool(item["local_repo"]["complete_enough"])
        remote_ready = bool(item.get("remote", {}).get("reachable"))
        lines.append(
            f"| {item['name']} | {import_ready} | {repo_ready} | {remote_ready} | {item['role']} |"
        )
    lines.extend(["", "## Notes", ""])
    for item in report["benchmarks"]:
        lines.append(f"- `{item['name']}`: repo `{item['official_repo']}`, local `{item['local_repo']['path']}`.")
        if not any(row["available"] for row in item["imports"]):
            lines.append(f"  - Python import is not ready; adapter will use the local fallback contract.")
        if not item["local_repo"]["complete_enough"]:
            lines.append(f"  - Local repo is not complete enough for official replay.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    config = load_structured_config(root / args.config)
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, item in dict(config.get("benchmarks", {})).items():
        remote = {"url": item.get("official_repo"), "reachable": False, "skipped": True}
        if not args.skip_remote and item.get("official_repo"):
            remote = _remote_status(str(item["official_repo"]), args.remote_timeout)
        rows.append(
            {
                "name": name,
                "title": item.get("title", name),
                "role": item.get("role", ""),
                "official_repo": item.get("official_repo", ""),
                "paper_url": item.get("paper_url", ""),
                "doi": item.get("doi", ""),
                "imports": _import_candidates(list(item.get("import_candidates", []))),
                "local_repo": _repo_status(root, str(item.get("local_repo", "")), list(item.get("expected_files", []))),
                "remote": remote,
            }
        )
    report = {
        "schema": "md_qd_swarm_public_benchmark_availability_v1",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "config": str(root / args.config),
        "benchmarks": rows,
        "all_import_ready": all(any(row["available"] for row in item["imports"]) for item in rows),
        "all_local_ready": all(bool(item["local_repo"]["complete_enough"]) for item in rows),
        "any_remote_ready": any(bool(item.get("remote", {}).get("reachable")) for item in rows),
    }
    write_json(output_dir / "public_benchmark_availability.json", report)
    _write_markdown(report, output_dir / "public_benchmark_availability.md")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
