"""Atomically regenerate the City-only C3 run ledger from immutable artifacts.

Workers never append to the ledger.  After a discovery or forced action they
invoke this renderer, which scans the dispatch tree and atomically replaces a
single Markdown view.  The JSON artifacts remain the source of record.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _project_path(path: Path) -> bool:
    try:
        return path.resolve().is_relative_to(ROOT.resolve()) and path.resolve().drive.upper() != "F:"
    except (OSError, ValueError):
        return False


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _metric(metrics: dict[str, Any], label: dict[str, Any], name: str) -> str:
    values = dict(metrics.get("confirmed_by_budget") or {})
    if not values:
        values = dict(label.get("confirmed_by_budget") or {})
    value = values.get(name)
    return "-" if value is None else str(value)


def _line(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _render_locked(dispatch_path: Path, output: Path) -> dict[str, Any]:
    dispatch_path, output = dispatch_path.resolve(), output.resolve()
    if not _project_path(dispatch_path) or not _project_path(output):
        raise ValueError("dispatch and ledger must be project-local and outside F:")
    dispatch = _read(dispatch_path)
    dispatch_root = dispatch_path.parent
    if output.parent != dispatch_root:
        raise ValueError("ledger must be written directly inside its dispatch root")

    jobs = sorted(
        [dict(row) for row in dispatch.get("jobs") or []],
        key=lambda row: (int(row.get("base_seed", -1)), str(row.get("scenario_cell_id", ""))),
    )
    rows: list[str] = []
    completed_actions = 0
    discovered = 0
    for job in jobs:
        job_root = Path(str(job.get("output_dir") or "")).resolve()
        if not _project_path(job_root):
            raise ValueError(f"unsafe job output: {job_root}")
        discovery_path = job_root / "c3_candidate_discovery_result.json"
        if not discovery_path.is_file():
            rows.append(
                "| {seed} | {cell} | - | discovery_pending | - | - | - | - | - | - | - | - |".format(
                    seed=job.get("base_seed"), cell=job.get("scenario_cell_id")
                )
            )
            continue
        discovery = _read(discovery_path)
        discovered += 1
        selected = [dict(row) for row in discovery.get("selected_actions") or []]
        for index, chosen in enumerate(selected):
            action = dict(chosen.get("action") or {})
            action_root = job_root / "forced_returns" / f"action_{index:02d}"
            result_path, label_path = action_root / "c3_forced_return_result.json", action_root / "c3_closed_loop_label.json"
            if not result_path.is_file() or not label_path.is_file():
                rows.append(
                    "| {seed} | {cell} | {index:02d} | {role} | {action} | pending | - | - | - | - | - | - |".format(
                        seed=job.get("base_seed"),
                        cell=job.get("scenario_cell_id"),
                        index=index,
                        role=_line(chosen.get("role", "other")),
                        action=_line(action.get("action_id", "")),
                    )
                )
                continue
            result, label = _read(result_path), _read(label_path)
            completed_actions += 1
            metrics = dict(result.get("rollout_metrics") or {})
            safety = not bool(metrics.get("safety_fail", True))
            rows.append(
                "| {seed} | {cell} | {index:02d} | {role} | {action} | {status} | {u120} | {u220} | {u440} | {u500} | {aurc} | {ret} |".format(
                    seed=job.get("base_seed"),
                    cell=job.get("scenario_cell_id"),
                    index=index,
                    role=_line(chosen.get("role", "other")),
                    action=_line(action.get("action_id", "")),
                    status="strict-pass" if result.get("status") == "pass_c3_forced_return" and label.get("closed_loop_label_training_eligible") is True and safety else "strict-fail",
                    u120=_metric(metrics, label, "U120"),
                    u220=_metric(metrics, label, "U220"),
                    u440=_metric(metrics, label, "U440"),
                    u500=_metric(metrics, label, "U500"),
                    aurc=_line(metrics.get("aurc_confirmed", "-")),
                    ret=_line(label.get("score", "-")),
                )
            )

    markdown = "\n".join([
        "# C3 City-Only Run Ledger",
        "",
        f"Generated UTC: {datetime.now(timezone.utc).isoformat()}",
        f"Dispatch: `{dispatch_path}`",
        f"Dispatch SHA-256: `{_sha(dispatch_path)}`",
        f"Discovered blocks: {discovered}/{len(jobs)}; completed strict actions: {completed_actions}/{len(jobs) * 4}",
        "",
        "This ledger is regenerated from immutable JSON artifacts. It is an operational view, not the scientific source of record.",
        "",
        "| Seed | G/T | Action | Role | Action ID | Status | U120 | U220 | U440 | U500 | AURC | Strict return |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        *rows,
        "",
    ])
    _atomic_text(output, markdown)
    return {
        "dispatch": str(dispatch_path),
        "dispatch_sha256": _sha(dispatch_path),
        "output": str(output),
        "job_count": len(jobs),
        "discovered_blocks": discovered,
        "completed_strict_actions": completed_actions,
    }


def _acquire_render_lock(lock: Path, *, timeout_seconds: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_seconds
    while True:
        try:
            lock.mkdir()
            (lock / "owner.json").write_text(
                json.dumps({"pid": os.getpid(), "created_utc": datetime.now(timezone.utc).isoformat()}) + "\n",
                encoding="utf-8",
            )
            return
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"timed out waiting for C3 ledger render lock: {lock}")
            time.sleep(0.1)


def render(dispatch_path: Path, output: Path) -> dict[str, Any]:
    """Serialize a full scan-and-replace so concurrent blocks cannot publish stale rows."""

    dispatch_path, output = dispatch_path.resolve(), output.resolve()
    if not _project_path(dispatch_path) or not _project_path(output):
        raise ValueError("dispatch and ledger must be project-local and outside F:")
    lock = output.parent / f".{output.name}.render.lock"
    _acquire_render_lock(lock)
    try:
        return _render_locked(dispatch_path, output)
    finally:
        try:
            owner = lock / "owner.json"
            if owner.is_file():
                owner.unlink()
            lock.rmdir()
        except OSError:
            # A retained lock is safer than deleting a directory another renderer owns.
            if lock.exists():
                raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispatch", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.dispatch.resolve().parent / "C3_RUN_LEDGER.md"
    print(json.dumps(render(args.dispatch, output), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
