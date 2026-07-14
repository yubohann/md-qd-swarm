"""Audit MARVEL/DARE interfaces without launching models or experiment rows."""

from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tomllib
from typing import Any
import zipfile


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl.experiment_protocol import load_t32_machine_contract  # noqa: E402


EXTERNAL_ROOT = ROOT / "external" / "public_benchmarks"
MARVEL_ROOT = EXTERNAL_ROOT / "MARVEL"
DARE_ROOT = EXTERNAL_ROOT / "DARE"
DEFAULT_OUTPUT = (
    ROOT
    / "T32_SPLIT_PLANS_2026-07-07"
    / "T32_EXTERNAL_BASELINE_INTERFACE_SMOKE_2026-07-11.json"
)
ISAACLAB_PYTHON = Path.home() / "anaconda3" / "envs" / "env_isaaclab" / "python.exe"


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path.resolve())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source(path: Path) -> dict[str, Any]:
    return {"path": _rel(path), "sha256": _sha256(path), "size_bytes": path.stat().st_size}


def _content_signature(paths: list[Path]) -> str:
    rows = [{"path": _rel(path), "sha256": _sha256(path)} for path in paths]
    return hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _compile_sources(paths: list[Path]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        try:
            source = path.read_text(encoding="utf-8-sig")
            ast.parse(source, filename=str(path))
            compile(source, str(path), "exec")
            rows.append({"path": _rel(path), "passed": True, "error": None})
        except (OSError, SyntaxError, UnicodeError) as exc:
            rows.append({"path": _rel(path), "passed": False, "error": repr(exc)})
    return {"passed": bool(rows) and all(row["passed"] for row in rows), "files": rows}


def _run_probe(
    python_executable: Path,
    code: str,
    *,
    cwd: Path,
    arguments: list[str] | None = None,
    timeout_seconds: int = 30,
) -> dict[str, Any]:
    command = [str(python_executable), "-c", code, *(arguments or [])]
    try:
        result = subprocess.run(
            command,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        return {
            "executed": True,
            "passed": result.returncode == 0,
            "return_code": result.returncode,
            "stdout": result.stdout.strip()[-4000:],
            "stderr": result.stderr.strip()[-4000:],
        }
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "executed": False,
            "passed": False,
            "return_code": None,
            "stdout": "",
            "stderr": repr(exc),
        }


def _dependency_probe(python_executable: Path, modules: dict[str, str]) -> dict[str, Any]:
    code = r'''
import importlib.metadata
import importlib.util
import json
import sys
modules = json.loads(sys.argv[1])
rows = {}
for module, distribution in modules.items():
    present = importlib.util.find_spec(module) is not None
    version = None
    if present:
        try:
            version = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            pass
    rows[module] = {"present": present, "version": version, "distribution": distribution}
print(json.dumps({"python": sys.version, "modules": rows}, sort_keys=True))
'''
    probe = _run_probe(
        python_executable,
        code,
        cwd=ROOT,
        arguments=[json.dumps(modules, sort_keys=True)],
    )
    payload: dict[str, Any] = {}
    if probe["passed"]:
        try:
            payload = json.loads(probe["stdout"])
        except json.JSONDecodeError:
            probe["passed"] = False
            probe["stderr"] = "dependency probe returned invalid JSON"
    return {
        "python_executable": str(python_executable),
        "probe": probe,
        "python": payload.get("python"),
        "modules": payload.get("modules") or {},
    }


def _yaml_probe(python_executable: Path, path: Path, required_paths: list[str]) -> dict[str, Any]:
    code = r'''
import json
import pathlib
import sys
import yaml
payload = yaml.safe_load(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8-sig"))
missing = []
for dotted in json.loads(sys.argv[2]):
    value = payload
    for token in dotted.split("."):
        if not isinstance(value, dict) or token not in value:
            missing.append(dotted)
            break
        value = value[token]
print(json.dumps({"missing": missing, "top_level_type": type(payload).__name__}, sort_keys=True))
raise SystemExit(0 if not missing else 2)
'''
    probe = _run_probe(
        python_executable,
        code,
        cwd=ROOT,
        arguments=[str(path), json.dumps(required_paths)],
    )
    return {
        "path": _rel(path),
        "required_paths": required_paths,
        "passed": bool(probe["passed"]),
        "probe": probe,
    }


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
            "reason": "local source copy has no readable Git metadata; use content signature only",
        }
    status = run("status", "--porcelain=v1")
    origin = run("config", "--get", "remote.origin.url")
    return {
        "git_revision_available": True,
        "commit": revision.stdout.strip(),
        "origin": origin.stdout.strip() or None,
        "worktree_clean": status.returncode == 0 and not status.stdout.strip(),
        "reason": None,
    }


def _checkpoint_archive(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"path": _rel(path), "present": False, "archive_readable": False}
    archive_readable = zipfile.is_zipfile(path)
    member_count = 0
    required_markers: list[str] = []
    if archive_readable:
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
        member_count = len(names)
        for marker in ("checkpoint/data.pkl", "checkpoint/version", "checkpoint/byteorder"):
            if marker in names:
                required_markers.append(marker)
    return {
        **_source(path),
        "present": True,
        "archive_readable": archive_readable,
        "archive_member_count": member_count,
        "archive_markers": required_markers,
        "unpickled": False,
        "model_inference_executed": False,
    }


def _environment_candidates(modules: dict[str, str]) -> list[dict[str, Any]]:
    candidates = [Path(sys.executable)]
    if ISAACLAB_PYTHON.is_file() and ISAACLAB_PYTHON.resolve() not in {
        path.resolve() for path in candidates
    }:
        candidates.append(ISAACLAB_PYTHON)
    return [_dependency_probe(path, modules) for path in candidates]


def _marvel_report() -> dict[str, Any]:
    critical = [
        MARVEL_ROOT / "README.md",
        MARVEL_ROOT / "LICENSE",
        MARVEL_ROOT / "marvel.yml",
        MARVEL_ROOT / "test_parameter.py",
        MARVEL_ROOT / "test_driver.py",
        MARVEL_ROOT / "utils" / "model.py",
        MARVEL_ROOT / "utils" / "agent.py",
        MARVEL_ROOT / "utils" / "test_worker.py",
    ]
    python_sources = [path for path in critical if path.suffix == ".py"]
    dependencies = {
        "torch": "torch",
        "numpy": "numpy",
        "ray": "ray",
        "wandb": "wandb",
        "yaml": "PyYAML",
    }
    environments = _environment_candidates(dependencies)
    probe_python = ISAACLAB_PYTHON if ISAACLAB_PYTHON.is_file() else Path(sys.executable)
    config = _yaml_probe(probe_python, MARVEL_ROOT / "marvel.yml", ["name", "dependencies"])
    import_probe = _run_probe(
        probe_python,
        "import utils.model as model; assert hasattr(model, 'PolicyNet'); assert hasattr(model, 'QNet'); print('PolicyNet,QNet')",
        cwd=MARVEL_ROOT,
    )
    checkpoint = _checkpoint_archive(MARVEL_ROOT / "load_model" / "MARVEL" / "checkpoint.pth")
    syntax = _compile_sources(python_sources)
    interface_ready = bool(syntax["passed"] and config["passed"] and import_probe["passed"])
    revision = _git_provenance(MARVEL_ROOT)
    return {
        "method": "MARVEL",
        "source": {
            "path": _rel(MARVEL_ROOT),
            "present": MARVEL_ROOT.is_dir(),
            "claimed_upstream": "https://github.com/marmotlab/MARVEL",
            "revision": revision,
            "content_signature_sha256": _content_signature(critical),
            "critical_files": [_source(path) for path in critical],
            "license": "MIT",
        },
        "official_interface": {
            "observation": [
                "padded public graph nodes with relative xy, utility, guidepost, occupancy and highest-utility angle",
                "graph edge/padding masks and current/neighbor indices",
                "36-bin frontier distribution, heading-visited mask and neighbor heading candidates",
            ],
            "action": "neighbor frontier node x one of three constrained-FoV heading candidates",
            "model_mechanism": "graph encoder plus frontier/orientation fusion and attention pointer policy",
            "checkpoint": checkpoint,
        },
        "source_smoke": {
            "syntax": syntax,
            "config": config,
            "safe_model_definition_import": import_probe,
            "environment_candidates": environments,
        },
        "t32_public_interface_specification": {
            "state_mapping": [
                "build nodes only from T32 public frontier/candidate cells and public route graph",
                "derive utility/occupancy/guidepost/frontier-angle features only from public explored/unknown/LoS state",
                "represent each agent pose, heading history and public teammate state without hidden targets",
            ],
            "action_mapping": (
                "map selected neighbor-heading pair to a public T32 candidate route endpoint and yaw; retain the frozen planner/safety executor"
            ),
            "forbidden_inputs": [
                "hidden target coordinates",
                "evaluator-only reachability labels",
                "proposed-method scores or validation/blind outcomes",
            ],
            "task_mismatch": [
                "official environment is 2D occupancy exploration, while T32 is 3D target confirmation",
                "official objective is explored area/travel distance, while T32 includes confirmations, AURC and safety",
                "graph construction and 36-bin FoV semantics need a versioned T32 implementation",
            ],
            "implementation_status": "specification_only",
        },
        "command_only_templates": [
            {
                "cwd": _rel(MARVEL_ROOT),
                "argv": [str(probe_python), "test_driver.py"],
                "executed": False,
                "launch_allowed": False,
                "reason": "would launch Ray workers and official environment episodes",
            }
        ],
        "readiness": {
            "fidelity_class": "style",
            "fidelity_class_scope": "current_t32_integration_not_source_authenticity",
            "official_method": False,
            "implementation_id": "t32.external.marvel.interface_specification_v1",
            "interface_smoke_ready": interface_ready,
            "executable_model_smoke_ready": False,
            "adapter_implementation_present": False,
            "formal_ready": False,
            "layers": {
                "source_authenticity": {
                    "ready": bool(revision["git_revision_available"] and revision.get("origin")),
                    "evidence": "current critical-file hashes plus Git origin/revision",
                },
                "native_reproduction": {
                    "ready": False,
                    "evidence": "official checkpoint inference and native-task metric reproduction not run",
                },
                "t32_bridge": {
                    "ready": False,
                    "evidence": "public interface is specification-only",
                },
                "formal": {
                    "ready": False,
                    "evidence": "same-contract T32 evidence absent",
                },
            },
            "blockers": [
                "no implemented T32 state/action bridge",
                "checkpoint was not loaded and official inference was not executed",
                "no same-contract T32 row, lineage, safety or reproduction artifact",
                "local source revision is not Git-verifiable" if not revision["git_revision_available"] else "",
            ],
        },
    }


def _dare_report() -> dict[str, Any]:
    critical = [
        DARE_ROOT / "README.md",
        DARE_ROOT / "LICENSE",
        DARE_ROOT / "pyproject.toml",
        DARE_ROOT / "train.py",
        DARE_ROOT / "test_parameter.py",
        DARE_ROOT / "test_driver.py",
        DARE_ROOT / "test_worker.py",
        DARE_ROOT / "train_exploration_transformer_node_discrete.yaml",
        DARE_ROOT / "diffusion_policy" / "config" / "task" / "exploration_node.yaml",
        DARE_ROOT / "diffusion_policy" / "policy" / "diffusion_transformer_node_discrete_policy.py",
        DARE_ROOT / "diffusion_policy" / "model" / "encoder" / "exploration_node_encoder.py",
    ]
    python_sources = [path for path in critical if path.suffix == ".py"]
    project = tomllib.loads((DARE_ROOT / "pyproject.toml").read_text(encoding="utf-8-sig"))
    requirements = list((project.get("project") or {}).get("dependencies") or [])
    dependencies = {
        "torch": "torch",
        "numpy": "numpy",
        "ray": "ray",
        "hydra": "hydra-core",
        "omegaconf": "omegaconf",
        "diffusers": "diffusers",
        "einops": "einops",
        "zarr": "zarr",
        "dill": "dill",
        "ortools": "ortools",
        "yaml": "PyYAML",
    }
    environments = _environment_candidates(dependencies)
    probe_python = ISAACLAB_PYTHON if ISAACLAB_PYTHON.is_file() else Path(sys.executable)
    config = _yaml_probe(
        probe_python,
        DARE_ROOT / "train_exploration_transformer_node_discrete.yaml",
        [
            "_target_",
            "horizon",
            "n_obs_steps",
            "n_action_steps",
            "policy._target_",
            "policy.noise_scheduler._target_",
            "policy.num_inference_steps",
        ],
    )
    task_config = _yaml_probe(
        probe_python,
        DARE_ROOT / "diffusion_policy" / "config" / "task" / "exploration_node.yaml",
        [
            "node_dim",
            "obs_padding",
            "k_nearest_neighbours",
            "shape_meta.obs.node_resolution",
            "shape_meta.action.shape",
        ],
    )
    import_probe = _run_probe(
        probe_python,
        (
            "from diffusion_policy.policy.diffusion_transformer_node_discrete_policy "
            "import DiffusionTransformerNodeDiscretePolicy; print(DiffusionTransformerNodeDiscretePolicy.__name__)"
        ),
        cwd=DARE_ROOT,
    )
    checkpoints = sorted(
        path
        for path in DARE_ROOT.rglob("*")
        if path.is_file() and path.suffix.lower() in {".ckpt", ".pth", ".pt"}
    )
    syntax = _compile_sources(python_sources)
    interface_ready = bool(syntax["passed"] and config["passed"] and task_config["passed"])
    revision = _git_provenance(DARE_ROOT)
    return {
        "method": "DARE",
        "source": {
            "path": _rel(DARE_ROOT),
            "present": DARE_ROOT.is_dir(),
            "claimed_upstream": "https://github.com/marmotlab/DARE.git",
            "revision": revision,
            "content_signature_sha256": _content_signature(critical),
            "critical_files": [_source(path) for path in critical],
            "license": "MIT",
        },
        "official_interface": {
            "observation": [
                "two-step history of padded 360-node public graph state",
                "five-dimensional node features plus graph/current/neighbor masks",
            ],
            "action": "eight-step diffusion proposal of discretized 2D delta positions; one step executed by default",
            "model_mechanism": "graph observation encoder conditioned transformer diffusion with 100 denoising steps",
            "declared_requirements": requirements,
            "checkpoint": {
                "present": bool(checkpoints),
                "count": len(checkpoints),
                "paths": [_rel(path) for path in checkpoints],
                "expected_from_test_parameter": "runs/2025.03.02/17.54.33_train_diffusion_transformer_node_exploration_node/checkpoints/epoch=0130-val_loss=0.059.ckpt",
                "model_inference_executed": False,
            },
        },
        "source_smoke": {
            "syntax": syntax,
            "pyproject_parsed": True,
            "config": config,
            "task_config": task_config,
            "safe_policy_definition_import": import_probe,
            "environment_candidates": environments,
        },
        "t32_public_interface_specification": {
            "state_mapping": [
                "construct the two-step graph history from T32 public frontier/candidate cells and route masks",
                "derive all five node features from public occupancy/exploration geometry only",
                "freeze normalization, node resolution and padding behavior before any method comparison",
            ],
            "action_mapping": (
                "convert each 2D public delta proposal into a public route endpoint sequence; execute through the frozen T32 planner/safety layer"
            ),
            "forbidden_inputs": [
                "hidden target coordinates",
                "evaluator-only candidate labels",
                "proposed-method scores or validation/blind outcomes",
            ],
            "task_mismatch": [
                "official evaluation is single-agent 2D exploration; T32 is multi-UAV 3D target confirmation",
                "official output is a planar delta path rather than a T32 candidate identity or executable 3D route",
                "no official checkpoint is present in the local source tree",
            ],
            "implementation_status": "specification_only",
        },
        "command_only_templates": [
            {
                "cwd": _rel(DARE_ROOT),
                "argv": [str(probe_python), "test_driver.py"],
                "executed": False,
                "launch_allowed": False,
                "reason": "checkpoint and dependencies are missing; command would launch Ray evaluation",
            },
            {
                "cwd": _rel(DARE_ROOT),
                "argv": [
                    str(probe_python),
                    "train.py",
                    "--config-dir=.",
                    "--config-name=train_exploration_transformer_node_discrete.yaml",
                ],
                "executed": False,
                "launch_allowed": False,
                "reason": "training is outside Phase03 interface smoke scope",
            },
        ],
        "readiness": {
            "fidelity_class": "style",
            "fidelity_class_scope": "current_t32_integration_not_source_authenticity",
            "official_method": False,
            "implementation_id": "t32.external.dare.interface_specification_v1",
            "interface_smoke_ready": interface_ready,
            "executable_model_smoke_ready": False,
            "adapter_implementation_present": False,
            "formal_ready": False,
            "layers": {
                "source_authenticity": {
                    "ready": bool(revision["git_revision_available"] and revision.get("origin")),
                    "evidence": "current critical-file hashes plus Git origin/revision",
                },
                "native_reproduction": {
                    "ready": False,
                    "evidence": "official checkpoint inference and native-task metric reproduction not run",
                },
                "t32_bridge": {
                    "ready": False,
                    "evidence": "public interface is specification-only",
                },
                "formal": {
                    "ready": False,
                    "evidence": "same-contract T32 evidence absent",
                },
            },
            "blockers": [
                "no implemented T32 state/action bridge",
                "no local official checkpoint",
                "safe policy-definition import fails until declared diffusion dependencies are installed",
                "no official inference or same-contract T32 reproduction artifact",
            ],
        },
    }


def build_report() -> dict[str, Any]:
    contract = load_t32_machine_contract()
    methods = [_marvel_report(), _dare_report()]
    for method in methods:
        method["readiness"]["blockers"] = [
            blocker for blocker in method["readiness"]["blockers"] if blocker
        ]
    return {
        "schema": "md_qd_swarm_t32_external_baseline_interface_smoke_v2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "machine_contract_sha256": str(contract["_contract_sha256"]),
        "scope": "command_only_source_import_config_smoke_no_model_inference",
        "execution_guard": {
            "training_started": False,
            "isaac_started": False,
            "official_environment_episode_started": False,
            "model_inference_executed": False,
            "formal_row_generated": False,
        },
        "readiness_semantics": {
            "fidelity_class": "official/reduced/style classifies the current T32 integration, not merely the source repository",
            "interface_smoke_ready": "source syntax, config schema and public T32 mapping specification are auditable",
            "executable_model_smoke_ready": "official weights load and one non-training inference completes through an implemented T32 bridge",
            "formal_ready": "same-contract multi-seed rows, fidelity/reproduction, safety, leakage and lineage gates pass",
            "four_layers": [
                "source_authenticity",
                "native_reproduction",
                "t32_bridge",
                "formal",
            ],
            "rule": "Each layer is necessary but never implies the next layer.",
        },
        "methods": methods,
        "counts": {
            "interface_smoke_ready": sum(
                bool(method["readiness"]["interface_smoke_ready"]) for method in methods
            ),
            "executable_model_smoke_ready": sum(
                bool(method["readiness"]["executable_model_smoke_ready"]) for method in methods
            ),
            "adapter_implementation_present": sum(
                bool(method["readiness"]["adapter_implementation_present"]) for method in methods
            ),
            "formal_ready": sum(bool(method["readiness"]["formal_ready"]) for method in methods),
        },
        "claim_boundary": [
            "A source/config import smoke is not official-model execution.",
            "A mapping specification is not an adapter implementation.",
            "No MARVEL/DARE result-table claim is allowed from this artifact.",
        ],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = build_report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": _rel(args.output), **report["counts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
