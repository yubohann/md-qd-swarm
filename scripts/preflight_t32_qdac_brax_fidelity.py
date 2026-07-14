"""CPU-only source and runtime-fidelity preflight for the local QDAC mirror.

This script does not launch a QDAC training run, a Brax episode, Isaac, or a
T32 row.  It checks whether a selected Python environment can import the local
QDAC algorithm stack under its declared dependency versions.  The result is
evidence about execution prerequisites and source/task fidelity only, never a
T32 external-baseline result.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
QDAC_ROOT = ROOT / "external" / "public_benchmarks" / "QDAC"
DEFAULT_PYTHON = Path.home() / "anaconda3" / "envs" / "qdax_brax_py311" / "python.exe"
DEFAULT_OUTPUT = ROOT / "T32_SPLIT_PLANS_2026-07-07" / "T32_QDAC_BRAX_FIDELITY_PREFLIGHT_2026-07-11.json"

SCHEMA = "md_qd_swarm_t32_qdac_brax_fidelity_preflight_v1"
EXACT_RUNTIME_PACKAGES = {
    "jax": "0.4.19",
    "brax": "0.9.1",
    "flax": "0.7.5",
    "optax": "0.1.9",
    "mujoco": "2.3.7",
    "hydra": "1.3.2",
    "wandb": "0.16.4",
}
CRITICAL_FILES = (
    QDAC_ROOT / "README.md",
    QDAC_ROOT / "requirements.txt",
    QDAC_ROOT / "main.py",
    QDAC_ROOT / "main_qdac.py",
    QDAC_ROOT / "baselines" / "qdax" / "environments" / "__init__.py",
    QDAC_ROOT / "baselines" / "qdax" / "baselines" / "scopa.py",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path.resolve())


def _strict_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"


def _atomic_write(path: Path, text: str) -> None:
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
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _git_provenance(path: Path) -> dict[str, Any]:
    def run(*arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(path), *arguments],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )

    revision = run("rev-parse", "HEAD")
    if revision.returncode != 0:
        return {
            "git_revision_available": False,
            "commit": None,
            "origin": None,
            "worktree_clean": None,
        }
    status = run("status", "--porcelain=v1")
    origin = run("config", "--get", "remote.origin.url")
    return {
        "git_revision_available": True,
        "commit": revision.stdout.strip() or None,
        "origin": origin.stdout.strip() or None,
        "worktree_clean": status.returncode == 0 and not status.stdout.strip(),
    }


def _source_inventory() -> dict[str, Any]:
    rows = []
    for path in CRITICAL_FILES:
        rows.append(
            {
                "path": _rel(path),
                "present": path.is_file(),
                "sha256": _sha256(path) if path.is_file() else None,
                "size_bytes": path.stat().st_size if path.is_file() else None,
            }
        )
    signature = hashlib.sha256(
        json.dumps(
            [{"path": row["path"], "sha256": row["sha256"]} for row in rows],
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return {
        "path": _rel(QDAC_ROOT),
        "present": QDAC_ROOT.is_dir(),
        "claimed_upstream": "https://github.com/adaptive-intelligent-robotics/QDAC.git",
        "revision": _git_provenance(QDAC_ROOT),
        "critical_files": rows,
        "content_signature_sha256": signature,
    }


def _run_probe(python_executable: Path, timeout_seconds: int) -> dict[str, Any]:
    code = r'''
import importlib.metadata
import importlib.util
import json
import os
import sys

os.environ["JAX_PLATFORM_NAME"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
modules = {
    "jax": "jax",
    "brax": "brax",
    "flax": "flax",
    "optax": "optax",
    "mujoco": "mujoco",
    "hydra": "hydra-core",
    "wandb": "wandb",
}
rows = {}
for module, distribution in modules.items():
    present = importlib.util.find_spec(module) is not None
    version = None
    if present:
        try:
            version = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            pass
    rows[module] = {"present": present, "version": version}

result = {
    "python_version": sys.version,
    "python_major_minor": f"{sys.version_info.major}.{sys.version_info.minor}",
    "cpu_only_request": {
        "JAX_PLATFORM_NAME": os.environ["JAX_PLATFORM_NAME"],
        "CUDA_VISIBLE_DEVICES": os.environ["CUDA_VISIBLE_DEVICES"],
    },
    "modules": rows,
    "local_qdac_imported": False,
    "scopa_imported": False,
    "import_error": None,
}
try:
    from baselines.qdax import environments
    from baselines.qdax.baselines.scopa import SCOPA
    result["local_qdac_imported"] = environments is not None
    result["scopa_imported"] = SCOPA is not None
except Exception as exc:
    result["import_error"] = f"{type(exc).__name__}: {exc}"
print(json.dumps(result, sort_keys=True))
'''
    environment = dict(os.environ)
    environment["JAX_PLATFORM_NAME"] = "cpu"
    environment["CUDA_VISIBLE_DEVICES"] = "-1"
    try:
        result = subprocess.run(
            [str(python_executable), "-c", code],
            cwd=str(QDAC_ROOT),
            env=environment,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "executed": False,
            "passed": False,
            "return_code": None,
            "stdout": "",
            "stderr": repr(exc),
            "details": {},
        }
    details: dict[str, Any] = {}
    if result.returncode == 0:
        try:
            loaded: Any = None
            for line in reversed(result.stdout.splitlines()):
                line = line.strip()
                if not line:
                    continue
                try:
                    candidate = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(candidate, dict):
                    loaded = candidate
                    break
            if loaded is None:
                raise ValueError("probe emitted no JSON object line")
            details = loaded
        except ValueError as exc:
            return {
                "executed": True,
                "passed": False,
                "return_code": result.returncode,
                "stdout": result.stdout.strip()[-8000:],
                "stderr": f"probe did not emit strict JSON: {exc!r}",
                "details": {},
            }
    return {
        "executed": True,
        "passed": result.returncode == 0,
        "return_code": result.returncode,
        "stdout": result.stdout.strip()[-8000:],
        "stderr": result.stderr.strip()[-8000:],
        "details": details,
    }


def _compatibility(details: dict[str, Any]) -> dict[str, Any]:
    modules = details.get("modules") if isinstance(details.get("modules"), dict) else {}
    packages: dict[str, Any] = {}
    for module, expected_version in EXACT_RUNTIME_PACKAGES.items():
        row = modules.get(module) if isinstance(modules.get(module), dict) else {}
        actual_version = row.get("version")
        packages[module] = {
            "expected_version": expected_version,
            "present": row.get("present") is True,
            "actual_version": actual_version,
            "exact_version_match": actual_version == expected_version,
        }
    python_version = str(details.get("python_major_minor") or "")
    return {
        "expected_python_major_minor": "3.10",
        "actual_python_major_minor": python_version or None,
        "python_version_match": python_version == "3.10",
        "packages": packages,
        "exact_declared_runtime_ready": bool(
            python_version == "3.10"
            and all(row["exact_version_match"] for row in packages.values())
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--timeout-seconds", type=int, default=60)
    parser.add_argument(
        "--require-source-import",
        action="store_true",
        help="Return nonzero unless the local QDAC source import completes.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.timeout_seconds <= 0:
        raise ValueError("--timeout-seconds must be positive")
    python_executable = args.python
    if not python_executable.is_file():
        raise FileNotFoundError(f"Python executable does not exist: {python_executable}")
    source = _source_inventory()
    probe = _run_probe(python_executable, args.timeout_seconds)
    details = probe.get("details") if isinstance(probe.get("details"), dict) else {}
    compatibility = _compatibility(details)
    source_import_ready = bool(
        probe.get("passed")
        and details.get("local_qdac_imported") is True
        and details.get("scopa_imported") is True
    )
    exact_runtime_ready = bool(compatibility["exact_declared_runtime_ready"])
    if source_import_ready and exact_runtime_ready:
        runtime_status = "pass_cpu_source_import_declared_runtime"
        failure_class = None
    elif not probe.get("executed"):
        runtime_status = "not_ready_python_execution_failure"
        failure_class = "execution_prerequisite_missing"
    else:
        runtime_status = "not_ready_runtime_or_import_incompatible"
        failure_class = "execution_prerequisite_missing"
    report = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "preflight_python": str(python_executable),
        "scope": "cpu_only_qdac_source_import_and_declared_brax_runtime_fidelity",
        "execution_guard": {
            "cpu_only_requested": True,
            "training_started": False,
            "brax_episode_started": False,
            "isaac_started": False,
            "t32_environment_episode_started": False,
            "formal_row_generated": False,
        },
        "source": source,
        "declared_algorithm_interface": {
            "algorithm": "QDAC/SCOPA quality-diversity actor-critic with MAP-Elites repertoire and successor-feature critics",
            "native_task_family": ["humanoid", "ant", "walker2d"],
            "native_backend": "Brax locomotion environments",
            "native_action": "continuous locomotion actuator action",
            "native_descriptor_examples": ["feet_contact", "velocity", "jump", "angle"],
            "t32_fidelity": "reference_only_task_action_state_mismatch",
        },
        "probe": probe,
        "declared_runtime_compatibility": compatibility,
        "readiness": {
            "source_authenticity_ready": bool(
                source["revision"].get("git_revision_available")
                and "adaptive-intelligent-robotics/qdac" in str(source["revision"].get("origin") or "").lower()
            ),
            "cpu_source_import_ready": source_import_ready,
            "exact_declared_brax_runtime_ready": exact_runtime_ready,
            "t32_bridge_ready": False,
            "formal_ready": False,
            "fidelity_class": "reference",
            "official_method": False,
            "status": runtime_status,
            "failure_class": failure_class,
        },
        "blockers": [
            "QDAC's declared Brax locomotion state/action/descriptor contract is not a T32 public-state CandidateSet bridge.",
            "No versioned T32 QDAC adapter, same-contract safety/lineage smoke, or fair multi-seed row exists.",
            "This preflight neither launches Brax nor demonstrates QDAC behavior; it only tests source import/runtime prerequisites.",
        ],
        "claim_boundary": [
            "A successful CPU import would establish local source/runtime compatibility only, not a QDAC reproduction or a T32 baseline.",
            "A failed import or version mismatch is an execution prerequisite, never a negative QDAC algorithm result.",
            "QDAC remains an algorithmic QD-RL reference until an independently audited T32 state/action bridge exists.",
        ],
    }
    output = args.output if args.output.is_absolute() else ROOT / args.output
    _atomic_write(output, _strict_json(report))
    print(
        json.dumps(
            {
                "output": _rel(output),
                "status": runtime_status,
                "cpu_source_import_ready": source_import_ready,
                "exact_declared_brax_runtime_ready": exact_runtime_ready,
                "formal_ready": False,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if (not args.require_source_import or source_import_ready) else 1


if __name__ == "__main__":
    raise SystemExit(main())
