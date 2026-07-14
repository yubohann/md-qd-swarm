"""DSSE subprocess adapter.

DSSE is a search-and-rescue themed PettingZoo environment, but its dependency
pins conflict with the IsaacLab Python stack.  This adapter keeps the main
process clean by invoking a small standalone runner inside ``external/dsse_venv``.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from envs.mission_spec import MissionSpec


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _runner_paths() -> tuple[Path, Path]:
    root = project_root()
    python_exe = root / "external" / "dsse_venv" / "Scripts" / "python.exe"
    runner = root / "scripts" / "run_dsse_subprocess_eval.py"
    return python_exe, runner


def evaluate(
    mission: MissionSpec,
    candidate_id: str,
    values: dict[str, object],
    *,
    fidelity: str,
) -> dict[str, float]:
    """Evaluate a candidate with DSSE through the isolated venv."""

    python_exe, runner = _runner_paths()
    if not python_exe.exists():
        raise RuntimeError(f"DSSE venv python not found: {python_exe}")
    if not runner.exists():
        raise RuntimeError(f"DSSE subprocess runner not found: {runner}")
    payload = {
        "mission_id": mission.mission_id,
        "task_type": mission.task_type,
        "candidate_id": candidate_id,
        "values": values,
        "fidelity": fidelity,
    }
    completed = subprocess.run(
        [str(python_exe), str(runner), "--payload", "-"],
        input=json.dumps(payload, ensure_ascii=True),
        text=True,
        capture_output=True,
        cwd=str(project_root()),
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "DSSE subprocess evaluation failed "
            f"(returncode={completed.returncode}): {completed.stderr.strip() or completed.stdout.strip()}"
        )
    try:
        payload_out = json.loads(completed.stdout.strip().splitlines()[-1])
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"DSSE subprocess returned invalid JSON: {completed.stdout!r}") from exc
    return {str(key): float(value) for key, value in payload_out.items()}
