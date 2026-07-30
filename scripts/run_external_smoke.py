from __future__ import annotations

import argparse
import json
from pathlib import Path

from aerocity_method.adapters.external import ExternalBaselineRegistry
from aerocity_method.adapters.runner import artifact_records, run_step
from aerocity_method.contracts.io import write_json_atomic


def _sdlw(root: Path) -> tuple[list[dict[str, object]], list[Path], dict[str, object]]:
    checkout = root / "external" / "baselines" / "sdlw"
    python = root / "external" / "envs" / "sdlw" / "Scripts" / "python.exe"
    output = root / "external" / "smoke" / "sdlw-runner"
    output.mkdir(parents=True, exist_ok=True)
    steps = [
        run_step(
            "dependency-check",
            ("uv", "pip", "check", "--python", str(python)),
            root,
            60,
        ),
        run_step("upstream-tests", (str(python), "-m", "pytest", "tests", "-q"), checkout, 180),
        run_step(
            "two-robot-headless-simulation",
            (
                str(python),
                "run_simulation.py",
                "--arena",
                "open",
                "--team-size",
                "2",
                "--mode",
                "reactive_levy",
                "--seed",
                "0",
                "--max-time",
                "2",
                "--no-save-animation",
                "--output",
                str(output),
            ),
            checkout,
            180,
        ),
    ]
    artifacts = [output / "summary.json", output / "coverage.csv"]
    limits = {
        "environment_claim": "Windows Python 3.12 compatibility smoke",
        "not_claimed": "Exact upstream Python 3.11.15/Linux reproduction or paper-scale result",
    }
    return steps, artifacts, limits


def _marvel(root: Path) -> tuple[list[dict[str, object]], list[Path], dict[str, object]]:
    checkout = root / "external" / "baselines" / "marvel"
    python = root / "external" / "envs" / "marvel" / "Scripts" / "python.exe"
    output = root / "external" / "smoke" / "marvel" / "episode-0.json"
    helper = root / "scripts" / "external_smoke_helpers" / "marvel_one_episode.py"
    native_output = root / "external" / "smoke" / "marvel" / "native-baselines.json"
    native_helper = root / "scripts" / "external_smoke_helpers" / "marvel_native_baselines.py"
    steps = [
        run_step(
            "dependency-check",
            ("uv", "pip", "check", "--python", str(python)),
            root,
            60,
        ),
        run_step(
            "checkpoint-and-environment-import",
            (
                str(python),
                "-B",
                "-c",
                "import torch,ray,skimage,shapely; from utils.model import PolicyNet; "
                "print(torch.__version__, ray.__version__)",
            ),
            checkout,
            60,
        ),
        run_step(
            "one-checkpoint-episode",
            (
                str(python),
                "-B",
                str(helper),
                "--checkout",
                str(checkout),
                "--output",
                str(output),
                "--agents",
                "2",
                "--episode",
                "0",
            ),
            checkout,
            600,
        ),
        run_step(
            "task-native-diagnostic-baselines",
            (
                str(python),
                "-B",
                str(native_helper),
                "--project-root",
                str(root),
                "--checkout",
                str(checkout),
                "--output",
                str(native_output),
                "--agents",
                "2",
                "--episode",
                "0",
            ),
            checkout,
            600,
        ),
    ]
    limits = {
        "environment_claim": "Windows Python 3.12 CPU compatibility smoke",
        "not_claimed": "Exact Linux Python 3.11/CUDA environment or 100-map paper reproduction",
        "benchmark_role": "Primary low-cost 2D constrained-FoV development benchmark",
        "claim_boundary": "Cannot establish 3D aerial-search performance",
    }
    return steps, [output, native_output], limits


def _qdax(root: Path) -> tuple[list[dict[str, object]], list[Path], dict[str, object]]:
    checkout = root / "external" / "baselines" / "qdax"
    python = root / "external" / "envs" / "qdax" / "Scripts" / "python.exe"
    output = root / "external" / "smoke" / "qdax" / "environment.json"
    helper = root / "scripts" / "external_smoke_helpers" / "record_qdax_environment.py"
    steps = [
        run_step(
            "dependency-check",
            ("uv", "pip", "check", "--python", str(python)),
            root,
            60,
        ),
        run_step(
            "environment-record",
            (str(python), str(helper), "--output", str(output)),
            root,
            60,
        ),
        run_step(
            "map-elites-tests",
            (
                str(python),
                "-m",
                "pytest",
                "tests/core_test/map_elites_test.py",
                "-q",
            ),
            checkout,
            300,
        ),
        run_step(
            "dcrl-me-test",
            (
                str(python),
                "-m",
                "pytest",
                "tests/baselines_test/dcrlme_test.py",
                "-q",
            ),
            checkout,
            300,
        ),
    ]
    limits = {
        "environment_claim": "Windows Python 3.12 CPU official unit-smoke",
        "not_claimed": "Paper-scale QD score or an AeroCity/MARVEL task adapter",
        "dependency_note": "JAX pinned to upstream-lock 0.8.0 after 0.11.0 broke DCRL-ME clip API",
    }
    return steps, [output], limits


def _on_policy(root: Path) -> tuple[list[dict[str, object]], list[Path], dict[str, object]]:
    checkout = root / "external" / "baselines" / "on-policy"
    python = root / "external" / "envs" / "marvel" / "Scripts" / "python.exe"
    output = root / "external" / "smoke" / "on-policy"
    helper = root / "scripts" / "external_smoke_helpers" / "onpolicy_mpe_smoke.py"
    steps = [
        run_step(
            "dependency-check",
            ("uv", "pip", "check", "--python", str(python)),
            root,
            60,
        ),
        run_step(
            "mappo-and-rmappo-one-update",
            (
                str(python),
                "-B",
                str(helper),
                "--checkout",
                str(checkout),
                "--output",
                str(output),
            ),
            root,
            300,
        ),
    ]
    artifacts = [
        output / "summary.json",
        output / "mappo" / "actor.pt",
        output / "mappo" / "critic.pt",
        output / "mappo" / "summary.json",
        output / "rmappo" / "actor.pt",
        output / "rmappo" / "critic.pt",
        output / "rmappo" / "summary.json",
    ]
    limits = {
        "environment_claim": "Windows Python 3.12 CPU compatibility smoke",
        "not_claimed": "Paper-scale MPE reproduction or MARVEL/AeroCity task integration",
        "compatibility_note": "Uses isolated imp.load_source shim without editing upstream source",
        "environment_note": (
            "Shares the locked MARVEL CPU environment to avoid a duplicate PyTorch install"
        ),
    }
    return steps, artifacts, limits


def _wsl_path(path: Path) -> str:
    value = path.resolve().as_posix()
    drive, remainder = value.split(":", 1)
    return f"/mnt/{drive.casefold()}{remainder}"


def _4dplanning(root: Path) -> tuple[list[dict[str, object]], list[Path], dict[str, object]]:
    checkout = root / "external" / "baselines" / "4dplanning"
    build = root / "external" / "build" / "4dplanning-wsl"
    output = root / "external" / "smoke" / "4dplanning-runner"
    output.mkdir(parents=True, exist_ok=True)
    source_wsl = _wsl_path(checkout)
    build_wsl = _wsl_path(build)
    output_wsl = _wsl_path(output)
    map_path = f"{source_wsl}/demo/LiUSmall_Data/StreamingAssets/NfzToUse.3dmap"
    scenario = f"{source_wsl}/demo/LiUSmall_Data/StreamingAssets/ScenarioToLoad.3dscen"
    variants = {
        "dtapp-iicr": "--initLNS 1 --enablePruning 1",
        "dtapp-pp": "--initLNS 0 --enablePruning 1",
        "uav-cbs": "--solver UAV-CBS",
        "uav-ecbs": "--solver UAV-ECBS --suboptimalityBound 1.5 --focalSearch 1",
    }
    steps: list[dict[str, object]] = []
    for name, extra in variants.items():
        command = (
            f"cd {build_wsl} && ./preflight_plan -m {map_path} -a {scenario} "
            f"-k 1 -t 45 -o {output_wsl}/{name} --outputPaths {output_wsl}/{name}-paths "
            f"--roundTrip 0 --deliveryWaitTime 0 --screen 1 --seed 0 {extra}"
        )
        steps.append(
            run_step(
                name,
                ("wsl.exe", "-d", "Ubuntu-22.04", "--", "bash", "-lc", command),
                root,
                60,
            )
        )
    artifacts = [path for path in output.rglob("*") if path.is_file()]
    limits = {
        "environment_claim": "WSL2 Ubuntu 22.04 Release-build upstream-map smoke",
        "not_claimed": "Exploration quality, large-fleet scalability or code-reuse permission",
        "license_guard": "run-only because the checkout has no root LICENSE file",
    }
    return steps, artifacts, limits


PROFILES = {
    "marvel": _marvel,
    "sdlw": _sdlw,
    "qdax": _qdax,
    "on-policy": _on_policy,
    "4dplanning": _4dplanning,
}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run reproducible isolated upstream smoke profiles"
    )
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--baseline", required=True, choices=tuple(PROFILES))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    registry = ExternalBaselineRegistry.load(
        root / "manifests" / "external_baseline_deployments.yaml"
    )
    entry = registry.get(args.baseline)
    steps, artifacts, limits = PROFILES[args.baseline](root)
    artifact_rows = artifact_records(root, artifacts)
    passed = bool(steps) and all(step["status"] == "PASS" for step in steps)
    passed = passed and bool(artifact_rows) and all(row["exists"] for row in artifact_rows)
    report = {
        "schema_version": "external-smoke-report-v1",
        "baseline_id": entry.baseline_id,
        "source_commit": entry.commit,
        "status": "PASS" if passed else "FAIL",
        "steps": steps,
        "artifacts": artifact_rows,
        "claim_limits": limits,
    }
    write_json_atomic(args.output, report)
    print(json.dumps({"baseline": entry.baseline_id, "status": report["status"]}))
    return 0 if passed else 8


if __name__ == "__main__":
    raise SystemExit(main())
