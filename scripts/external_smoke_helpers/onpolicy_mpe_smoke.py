"""Run one real MAPPO and RMAPPO update without patching the upstream checkout."""

from __future__ import annotations

import argparse
import hashlib
import importlib.machinery
import importlib.util
import json
import shutil
import sys
import tempfile
import types
from pathlib import Path


def _install_imp_compatibility() -> None:
    """Provide only the removed imp.load_source API used by upstream MPE."""
    if "imp" in sys.modules:
        return
    compatibility = types.ModuleType("imp")

    def load_source(name: str, pathname: str):
        source = str(Path(pathname).resolve())
        module_name = name or f"_legacy_mpe_{hashlib.sha256(source.encode()).hexdigest()[:16]}"
        loader = importlib.machinery.SourceFileLoader(module_name, source)
        spec = importlib.util.spec_from_loader(module_name, loader)
        if spec is None:
            raise ImportError(f"cannot create module spec for {source}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        loader.exec_module(module)
        return module

    compatibility.load_source = load_source  # type: ignore[attr-defined]
    sys.modules["imp"] = compatibility


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _run_algorithm(train_mpe, algorithm: str, output: Path) -> dict[str, object]:
    experiment = f"aerocity_smoke_{algorithm}"
    with tempfile.TemporaryDirectory(prefix=f"onpolicy-{algorithm}-") as raw_temp:
        temp = Path(raw_temp)
        fake_script = temp / "train" / "train_mpe.py"
        train_mpe.__file__ = str(fake_script)
        train_mpe.main(
            [
                "--algorithm_name",
                algorithm,
                "--env_name",
                "MPE",
                "--scenario_name",
                "simple_spread",
                "--num_agents",
                "3",
                "--num_landmarks",
                "3",
                "--experiment_name",
                experiment,
                "--seed",
                "7",
                "--cuda",
                "--use_wandb",
                "--n_training_threads",
                "1",
                "--n_rollout_threads",
                "1",
                "--episode_length",
                "10",
                "--num_env_steps",
                "10",
                "--ppo_epoch",
                "1",
                "--num_mini_batch",
                "1",
                "--data_chunk_length",
                "5",
                "--hidden_size",
                "32",
                "--log_interval",
                "1",
                "--save_interval",
                "1",
            ]
        )
        run_dir = temp / "results" / "MPE" / "simple_spread" / algorithm / experiment / "run1"
        source_files = {
            "actor": run_dir / "models" / "actor.pt",
            "critic": run_dir / "models" / "critic.pt",
            "summary": run_dir / "logs" / "summary.json",
        }
        missing = [name for name, path in source_files.items() if not path.is_file()]
        if missing:
            raise RuntimeError(f"{algorithm} smoke did not produce {missing}")
        destination = output / algorithm
        destination.mkdir(parents=True, exist_ok=True)
        artifacts: dict[str, dict[str, object]] = {}
        for name, source in source_files.items():
            target = destination / source.name
            shutil.copy2(source, target)
            artifacts[name] = {
                "path": target.relative_to(output.parent.parent.parent).as_posix(),
                "bytes": target.stat().st_size,
                "sha256": _sha256(target),
            }
        summary_payload = json.loads((destination / "summary.json").read_text(encoding="utf-8"))
        return {
            "algorithm": algorithm,
            "environment": "MPE/simple_spread",
            "agents": 3,
            "episode_length": 10,
            "environment_steps": 10,
            "ppo_epochs": 1,
            "recurrent": algorithm == "rmappo",
            "summary_keys": sorted(summary_payload),
            "artifacts": artifacts,
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkout", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    checkout = args.checkout.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(checkout))
    _install_imp_compatibility()

    import gym
    import numpy
    import torch
    from onpolicy.scripts.train import train_mpe

    results = [_run_algorithm(train_mpe, name, output) for name in ("mappo", "rmappo")]
    payload = {
        "schema_version": "onpolicy-mpe-compatibility-smoke-v1",
        "status": "PASS",
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "numpy_version": numpy.__version__,
        "gym_version": gym.__version__,
        "results": results,
        "claim_limit": (
            "One CPU PPO update per algorithm in upstream MPE. This is not paper-scale "
            "reproduction and not a MARVEL or AeroCity adapter."
        ),
        "compatibility_note": (
            "Python 3.12 imp.load_source compatibility is injected by this helper; "
            "the upstream checkout is not modified."
        ),
    }
    summary = output / "summary.json"
    summary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "algorithms": ["mappo", "rmappo"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
