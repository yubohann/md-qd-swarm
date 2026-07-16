"""One-command, source-driven City-Lite C3 executor.

Run from the repository root:

    C:\\Users\\Administrator\\anaconda3\\envs\\env_isaaclab\\python.exe RUN_C3_UNTIL_TERMINAL.py

This file intentionally does not read plans, handoffs, registries, or copied
commands. It accepts only the exact paired-input bundle that CURRENT_STATUS
marks as live-authorized, then derives every runnable command from that bundle
and its dispatch manifests. It executes independent actions in waves of at
most four processes and records immutable evidence before opening a later
gate. A valid family-headroom failure is a terminal scientific result, not a
reason to delete a loss, reuse a seed, or silently try another cohort.

The executor may be rerun.  Completed immutable action results are inspected,
never overwritten; only missing, authorized actions are started.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Iterable


SCENE = "RIVERMARK_CITY_LITE_v1"
FAMILIES = ("diffusion_opportunity", "descriptor_opportunity")
ROLES = ("heuristic_default", *FAMILIES, "f9_hard_negative")
PRIMARY_DELTA_METRIC = "delta_aurc_confirmed_u220_vs_same_seed_default"
PRIMARY_HORIZON_UPDATES = 220
RETURN_CONTRACT = "t32_c3_primary_early_efficiency_u220_return_v1"
FAMILY_SCREEN_SCHEMA = "md_qd_swarm_t32_city_lite_paired_opportunity_family_screen_v1"
MAX_LIVE_PROCESSES = 4
EXIT_C3_COMPLETE = 0
EXIT_SCIENTIFIC_FAILURE = 20
EXIT_INTEGRITY_FAILURE = 21
EXIT_SOURCE_GAP = 22


class C3Error(RuntimeError):
    """A source, binding, or execution failure that must stop the pipeline."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _binding(path: Path) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise C3Error(f"missing bound file: {path}")
    return {"path": str(path), "sha256": _sha(path), "size_bytes": path.stat().st_size}


def _read(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise C3Error(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise C3Error(f"expected JSON object: {path}")
    return value


def _atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise C3Error(f"immutable output already exists: {path}")
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _latest_bundle(root: Path) -> Path:
    """Return the single bundle explicitly authorized by current dynamic state.

    Filesystem modification time is not an execution authority: after a failed
    cohort it would select a retired bundle and could consume seeds belonging to
    a diagnostic history. A builder must publish both this binding and the
    `g0_live` permission before this one-command executor can start Isaac.
    """

    status_path = root / "T32_SPLIT_PLANS_2026-07-07" / "CURRENT_STATUS.json"
    if not status_path.is_file():
        raise C3Error("CURRENT_STATUS.json is required to authorize a C3 paired bundle")
    status = _read(status_path)
    active = dict(status.get("active_c3_execution") or {})
    permissions = dict(active.get("permissions") or {})
    binding = dict(active.get("paired_input_bundle") or {})
    if permissions.get("g0_live") is not True or not str(binding.get("path") or ""):
        raise C3Error(
            "CURRENT_STATUS does not authorize a fresh C3 G0 paired bundle; "
            "retired or source-revision cohorts must not be selected by timestamp"
        )
    candidate = Path(str(binding["path"]))
    if not candidate.is_absolute():
        candidate = root / candidate
    candidate = candidate.resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise C3Error("authorized paired bundle is outside the project root") from exc
    if not candidate.is_file():
        raise C3Error(f"authorized paired bundle is missing: {candidate}")
    expected_sha = str(binding.get("sha256") or "")
    if not expected_sha or _sha(candidate) != expected_sha:
        raise C3Error("authorized paired bundle no longer matches its CURRENT_STATUS binding")
    return candidate


def _require_current_bundle(bundle_path: Path) -> dict[str, Any]:
    bundle = _read(bundle_path)
    if bundle.get("schema") != "md_qd_swarm_t32_city_lite_paired_input_bundle_v1":
        raise C3Error("latest bundle has an unexpected schema")
    if bundle.get("scene_id") != SCENE:
        raise C3Error("latest bundle is not bound to RIVERMARK_CITY_LITE_v1")
    seeds = [int(seed) for seed in bundle.get("paired_gate_seeds") or []]
    if not seeds or len(seeds) != len(set(seeds)):
        raise C3Error("paired gate seeds are absent or non-unique")
    protocol = dict(bundle.get("c3_protocol") or {})
    if (
        protocol.get("primary_delta_metric") != PRIMARY_DELTA_METRIC
        or int(protocol.get("primary_horizon_updates", -1)) != PRIMARY_HORIZON_UPDATES
        or protocol.get("terminal_u500_policy") != "hard_non_regression_only"
        or len(seeds) < int(protocol.get("minimum_paired_gate_seeds", 0))
    ):
        raise C3Error("latest paired bundle is not the frozen early-efficiency C3 protocol")
    return bundle


def _bundle_jobs(bundle: dict[str, Any], cell: str) -> list[dict[str, Any]]:
    jobs = [dict(row) for row in bundle.get("command_only_dispatch_plan") or [] if isinstance(row, dict) and row.get("scenario_cell") == cell]
    if not jobs:
        raise C3Error(f"bundle has no {cell} dispatch plans")
    expected = [int(seed) for seed in bundle["paired_gate_seeds"]]
    if sorted(int(job.get("seed", -1)) for job in jobs) != sorted(expected):
        raise C3Error(f"{cell} dispatch plans do not exactly cover locked paired seeds")
    return jobs


def _check_no_old_runtime(root: Path) -> None:
    # This is intentionally narrow: it rejects only active Isaac/Kit or this
    # project Python process, not unrelated Python work on the workstation.
    script = (
        "$me=$PID; Get-CimInstance Win32_Process | Where-Object { $_.ProcessId -ne $me -and "
        "(($_.Name -match 'kit|isaac') -or ($_.CommandLine -match 'md_qd_swarm.*(run_t32_c3|run_s4_s5_e8g)')) } | "
        "Select-Object ProcessId,Name,CommandLine | ConvertTo-Json -Compress"
    )
    result = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise C3Error(f"cannot inspect active runtime processes: {result.stderr.strip()}")
    if result.stdout.strip() not in ("", "null", "[]"):
        raise C3Error(f"active C3/Isaac process detected; refusing overlap: {result.stdout.strip()}")


def _run(command: list[str], *, label: str, cwd: Path) -> None:
    completed = subprocess.run(command, cwd=str(cwd), capture_output=True, text=True, check=False)
    if completed.returncode:
        detail = (completed.stderr or completed.stdout).strip()
        raise C3Error(f"{label} failed with exit={completed.returncode}: {detail[-2000:]}")


def _run_parallel(commands: Iterable[tuple[str, list[str]]], *, cwd: Path) -> None:
    jobs = list(commands)
    if not jobs:
        return
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=MAX_LIVE_PROCESSES) as pool:
        futures = {pool.submit(subprocess.run, command, cwd=str(cwd), capture_output=True, text=True, check=False): label for label, command in jobs}
        for future in as_completed(futures):
            completed = future.result()
            if completed.returncode:
                label = futures[future]
                detail = (completed.stderr or completed.stdout).strip()
                failures.append(f"{label}: exit={completed.returncode}: {detail[-1000:]}")
    if failures:
        raise C3Error("parallel action wave failed; no next wave started:\n" + "\n".join(failures))


def _dispatch(job: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    root = Path(str(job["output_root"])).resolve()
    manifest_path = root / "city_lite_c3_paired_dispatch_manifest.json"
    if not manifest_path.is_file():
        raise C3Error(f"dispatch was not constructed: {manifest_path}")
    manifest = _read(manifest_path)
    contract = dict(manifest.get("return_contract") or {})
    if (
        manifest.get("schema") != "md_qd_swarm_t32_city_lite_c3_paired_dispatch_v1"
        or manifest.get("scene_id") != SCENE
        or contract.get("name") != RETURN_CONTRACT
        or contract.get("primary_metric") != "auc_confirmed_u220"
        or int(contract.get("primary_horizon_updates", -1)) != PRIMARY_HORIZON_UPDATES
    ):
        raise C3Error(f"invalid City-Lite dispatch: {manifest_path}")
    return manifest_path, manifest


def _job_spec(manifest: dict[str, Any]) -> dict[str, Any]:
    jobs = manifest.get("jobs") or []
    if not isinstance(jobs, list) or len(jobs) != 1 or not isinstance(jobs[0], dict):
        raise C3Error("dispatch must contain exactly one job object")
    return dict(jobs[0])


def _launch_plan(manifest: dict[str, Any], key: str, action_index: int | None = None) -> list[str]:
    command_plan = dict(manifest.get("command_plan") or {})
    if key == "discovery":
        command = list(command_plan.get("discovery_command_only") or [])
    else:
        rows = [dict(row) for row in command_plan.get("forced_action_order") or [] if int(row.get("action_index", -1)) == action_index]
        command = list(rows[0].get("command_only") or []) if len(rows) == 1 else []
    if not command:
        raise C3Error(f"dispatch lacks current command-only plan: {key} {action_index}")
    return [str(value) for value in command]


def _live_from_command_only(command: list[str], authorization: Path) -> list[str]:
    live = [token for token in command if token != "--command-only"]
    if "--action-authorization" in live:
        raise C3Error("immutable command-only plan unexpectedly carries live authorization")
    return [*live, "--action-authorization", str(authorization)]


def _action_paths(manifest: dict[str, Any], action_index: int | None) -> tuple[Path, Path, Path]:
    job = _job_spec(manifest)
    output = Path(str(job.get("output_dir") or "")).resolve()
    if action_index is None:
        return output, output / "c3_one_action_authorization.json", output / "c3_candidate_discovery_result.json"
    action_dir = output / "forced_returns" / f"action_{action_index:02d}"
    return action_dir, action_dir / "c3_one_action_authorization.json", action_dir / "c3_forced_return_result.json"


def _authorize(root: Path, bundle: dict[str, Any], manifest_path: Path, manifest: dict[str, Any], action_index: int | None) -> Path:
    action_dir, authorization, _ = _action_paths(manifest, action_index)
    if authorization.is_file():
        return authorization
    runtime = dict(manifest.get("runtime") or {})
    builder = Path(str(dict(runtime.get("dispatch_builder") or {}).get("path") or "")).resolve()
    isaac_python = Path(str(dict(runtime.get("isaac_python") or {}).get("path") or "")).resolve()
    smoke_binding = dict(bundle.get("physical_smoke_stage") or {})
    smoke = Path(str(smoke_binding.get("path") or "")).resolve()
    current_status = root / "T32_SPLIT_PLANS_2026-07-07" / "CURRENT_STATUS.json"
    if (
        not builder.is_file()
        or not isaac_python.is_file()
        or not smoke.is_file()
        or smoke_binding != _binding(smoke)
        or not current_status.is_file()
    ):
        raise C3Error("current source lacks an authorization prerequisite")
    job_id = str(_job_spec(manifest).get("job_id") or "")
    if not job_id:
        raise C3Error("dispatch has no job_id")
    command = [str(isaac_python), str(builder), "authorize-action", "--output", str(authorization), "--dispatch", str(manifest_path), "--job-id", job_id]
    if action_index is None:
        command.extend(["--action-kind", "candidate_discovery"])
    else:
        command.extend(["--action-kind", "forced_return", "--action-index", str(action_index)])
    command.extend(["--action-output", str(action_dir), "--physical-smoke", str(smoke), "--current-status", str(current_status)])
    _run(command, label=f"authorize {job_id} action={action_index}", cwd=root)
    if not authorization.is_file():
        raise C3Error("authorization command did not create authorization")
    return authorization


def _result_is_valid(result: dict[str, Any], *, expected_role: str | None) -> bool:
    if result.get("status") != "pass_c3_forced_return" or result.get("execution_returncode") != 0:
        return False
    if expected_role is not None and result.get("action_role") != expected_role:
        return False
    if result.get("hidden_leakage") is not False:
        return False
    metrics = dict(result.get("rollout_metrics") or {})
    if metrics.get("route_executed") is not True or metrics.get("safety_fail") is not False or metrics.get("hidden_leakage") is not False:
        return False
    return all(value is True for value in dict(result.get("activation_checks") or {}).values())


def _require_wave_results(
    wave: Iterable[tuple[Path, dict[str, Any], int | None, str | None]],
) -> None:
    """Fail closed before the orchestrator can dispatch a later live wave."""
    invalid: list[str] = []
    for manifest_path, manifest, action_index, expected_role in wave:
        _, _, result_path = _action_paths(manifest, action_index)
        if not result_path.is_file():
            invalid.append(f"missing result: {manifest_path.parent.name} action={action_index}")
            continue
        result = _read(result_path)
        if action_index is None:
            valid = result.get("status") == "pass_c3_candidate_discovery"
        else:
            valid = _result_is_valid(result, expected_role=expected_role)
        if not valid:
            invalid.append(
                f"invalid result: {result_path} status={result.get('status')!r}"
            )
    if invalid:
        raise C3Error("completed live wave contains invalid evidence; no next wave started:\n" + "\n".join(invalid))


def _run_forced_role(
    root: Path,
    bundle: dict[str, Any],
    dispatches: list[tuple[Path, dict[str, Any]]],
    *,
    action_index: int,
    role: str,
) -> None:
    """Run one locked role for every seed, never pre-opening a later role."""

    live: list[tuple[str, list[str], Path, dict[str, Any]]] = []
    for manifest_path, manifest in dispatches:
        _, _, result_path = _action_paths(manifest, action_index)
        if result_path.is_file():
            if not _result_is_valid(_read(result_path), expected_role=role):
                raise C3Error(f"immutable {role} result is not valid: {result_path}")
            continue
        command_only = _launch_plan(manifest, "forced", action_index)
        _run(command_only, label=f"{role} preflight {manifest_path.parent.name}", cwd=root)
        authorization = _authorize(root, bundle, manifest_path, manifest, action_index)
        live.append((
            f"live {role} {manifest_path.parent.name}",
            _live_from_command_only(command_only, authorization),
            manifest_path,
            manifest,
        ))
    for start in range(0, len(live), MAX_LIVE_PROCESSES):
        wave = live[start:start + MAX_LIVE_PROCESSES]
        _run_parallel([(label, command) for label, command, _, _ in wave], cwd=root)
        _require_wave_results([
            (manifest_path, manifest, action_index, role)
            for _, _, manifest_path, manifest in wave
        ])


def _cohort_row(manifest_path: Path, manifest: dict[str, Any], *, action_index: int, role: str) -> dict[str, Any]:
    """Read one complete action into either a staged or complete audit envelope."""

    spec = _job_spec(manifest)
    seed = int(spec.get("base_seed", -1))
    if seed < 0:
        raise C3Error(f"dispatch has no seed: {manifest_path}")
    action_dir, _, result_path = _action_paths(manifest, action_index)
    label_path = action_dir / "c3_closed_loop_label.json"
    if not result_path.is_file() or not label_path.is_file():
        raise C3Error(f"missing complete forced-return label: {action_dir}")
    result, label = _read(result_path), _read(label_path)
    if not _result_is_valid(result, expected_role=role):
        raise C3Error(f"invalid forced-return result cannot enter cohort: {result_path}")
    confirmed = dict(label.get("confirmed_by_budget") or {}).get("U500")
    if isinstance(confirmed, bool) or not isinstance(confirmed, (int, float)):
        raise C3Error(f"label has no numeric U500 return: {label_path}")
    c3_return_delta = label.get("score")
    if isinstance(c3_return_delta, bool) or not isinstance(c3_return_delta, (int, float)):
        raise C3Error(f"label has no numeric C3 return diagnostic: {label_path}")
    auc_u220 = label.get("aurc_confirmed_u220")
    if isinstance(auc_u220, bool) or not isinstance(auc_u220, (int, float)):
        raise C3Error(f"label has no numeric U220 AUC return: {label_path}")
    row: dict[str, Any] = {
        "base_seed": seed,
        "role": role,
        "confirmed_u500": float(confirmed),
        "aurc_confirmed_u220": float(auc_u220),
        "c3_return_delta_vs_default": float(c3_return_delta),
        "execution_valid": bool(label.get("route_executed") is True and label.get("safety_fail") is False and label.get("hidden_leakage") is False),
        "hidden_leakage": False,
        "result": _binding(result_path),
        "closed_loop_label": _binding(label_path),
        "candidate_set_hash": result.get("candidate_set_hash"),
        "public_state_hash": result.get("public_state_hash"),
        "dispatch": _binding(manifest_path),
        "observation_contract": label.get("observation_contract"),
        "confirmed_return_curve": dict(label.get("confirmed_return_curve") or {}),
        "baseline_confirmed_return_curve": dict(label.get("baseline_confirmed_return_curve") or {}),
        "delta_confirmed_return_curve": dict(label.get("delta_confirmed_return_curve") or {}),
        "confirmed_return_curve_contract": dict(label.get("confirmed_return_curve_contract") or {}),
        "baseline_confirmed_return_curve_contract": dict(
            label.get("baseline_confirmed_return_curve_contract") or {}
        ),
        "confirmed_return_curve_sha256": label.get("confirmed_return_curve_sha256"),
        "baseline_confirmed_return_curve_sha256": label.get(
            "baseline_confirmed_return_curve_sha256"
        ),
    }
    if role in FAMILIES:
        delta = label.get("delta_aurc_confirmed_u220")
        if isinstance(delta, bool) or not isinstance(delta, (int, float)):
            raise C3Error(f"opportunity label has no numeric U220 AUC delta: {label_path}")
        row["delta_aurc_confirmed_u220"] = float(delta)
    return row


def _family_screen_envelope(
    root: Path,
    bundle: dict[str, Any],
    jobs: list[dict[str, Any]],
    cell: str,
    family: str,
) -> tuple[Path, Path]:
    """Build an immutable default-vs-one-family gate before releasing later roles."""

    if family not in FAMILIES:
        raise C3Error(f"cannot screen an unknown opportunity family: {family}")
    manifests = [_dispatch(job) for job in jobs]
    first_path, first = manifests[0]
    output_dir = Path(str(_job_spec(first).get("output_dir") or "")).resolve()
    stem = family.replace("_opportunity", "")
    envelope_path = output_dir / f"paired_{stem}_family_screen_envelope.json"
    audit_path = output_dir / f"paired_{stem}_family_screen_audit.json"
    if envelope_path.is_file():
        return envelope_path, audit_path
    rows: list[dict[str, Any]] = []
    action_index = ROLES.index(family)
    for manifest_path, manifest in manifests:
        rows.append(_cohort_row(manifest_path, manifest, action_index=0, role="heuristic_default"))
        rows.append(_cohort_row(manifest_path, manifest, action_index=action_index, role=family))
    _atomic(envelope_path, {
        "schema": FAMILY_SCREEN_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "cohort_id": str(bundle["paired_cohort_id"]),
        "scenario_cell_id": cell,
        "screen_family": family,
        "expected_seeds": [int(seed) for seed in bundle["paired_gate_seeds"]],
        "families": [family],
        "primary_delta_metric": PRIMARY_DELTA_METRIC,
        "primary_horizon_updates": PRIMARY_HORIZON_UPDATES,
        "dispatch": _binding(first_path),
        "rows": rows,
        "source": {"executor": _binding(Path(__file__).resolve()), "bundle": _binding(_latest_bundle(root))},
        "individual_loss_policy": "retain_and_diagnose",
        "seed_selection_allowed": False,
        "claim_boundary": "Staged City-Lite opportunity-family screen only. It retains every same-seed default and named opportunity result, cannot release collection or training, and cannot replace the complete paired-slate audit.",
    })
    return envelope_path, audit_path


def _family_screen(
    root: Path,
    bundle: dict[str, Any],
    jobs: list[dict[str, Any]],
    cell: str,
    family: str,
) -> dict[str, Any]:
    """Run the source-bound family gate; an exit 1 is a valid scientific loss."""

    envelope, audit_path = _family_screen_envelope(root, bundle, jobs, cell, family)
    if audit_path.is_file():
        audit = _read(audit_path)
    else:
        manifest_path, manifest = _dispatch(jobs[0])
        runtime = dict(manifest.get("runtime") or {})
        auditor = Path(str(dict(runtime.get("paired_cohort_auditor") or {}).get("path") or "")).resolve()
        python = Path(str(dict(runtime.get("isaac_python") or {}).get("path") or "")).resolve()
        if not auditor.is_file() or not python.is_file():
            raise C3Error("current source lacks paired-cohort auditor for family screen")
        completed = subprocess.run(
            [str(python), str(auditor), "--input", str(envelope), "--output", str(audit_path), "--screen-family", family],
            cwd=str(root), capture_output=True, text=True, check=False,
        )
        if not audit_path.is_file():
            detail = (completed.stderr or completed.stdout).strip()
            raise C3Error(f"{family} screen failed to emit immutable output: {detail[-2000:]}")
        if completed.returncode not in (0, 1):
            raise C3Error(f"{family} screen failed unexpectedly: {(completed.stderr or completed.stdout).strip()[-2000:]}")
        audit = _read(audit_path)
    if audit.get("screen_family") != family or audit.get("families") != [family]:
        raise C3Error(f"{family} screen is not bound to the requested family")
    return audit


def _run_staged_action_families(
    root: Path,
    bundle: dict[str, Any],
    jobs: list[dict[str, Any]],
    dispatches: list[tuple[Path, dict[str, Any]]],
    cell: str,
) -> tuple[str, dict[str, Any]] | None:
    """Retain every execution-valid family label, including scientific losses."""

    for family in FAMILIES:
        _run_forced_role(root, bundle, dispatches, action_index=ROLES.index(family), role=family)
        screen = _family_screen(root, bundle, jobs, cell, family)
        if screen.get("label_collection_allowed") is not True:
            return family, screen
    _run_forced_role(root, bundle, dispatches, action_index=ROLES.index("f9_hard_negative"), role="f9_hard_negative")
    return None


def _discover_or_replay(
    root: Path,
    bundle: dict[str, Any],
    jobs: list[dict[str, Any]],
    cell: str,
) -> tuple[str, dict[str, Any]] | None:
    """Complete one cell; only label-integrity failure closes later roles."""

    dispatches = [_dispatch(job) for job in jobs]
    discovery_live: list[tuple[str, list[str]]] = []
    for manifest_path, manifest in dispatches:
        output, _, result_path = _action_paths(manifest, None)
        if result_path.is_file():
            discovery = _read(result_path)
            if discovery.get("status") != "pass_c3_candidate_discovery":
                raise C3Error(f"immutable discovery is not valid: {result_path}")
            continue
        command_only = _launch_plan(manifest, "discovery")
        _run(command_only, label=f"discovery preflight {manifest_path.parent.name}", cwd=root)
        authorization = _authorize(root, bundle, manifest_path, manifest, None)
        discovery_live.append((f"live discovery {manifest_path.parent.name}", _live_from_command_only(command_only, authorization)))
    _run_parallel(discovery_live, cwd=root)
    _require_wave_results(
        [(manifest_path, manifest, None, None) for manifest_path, manifest in dispatches]
    )

    _run_forced_role(root, bundle, dispatches, action_index=0, role="heuristic_default")
    return _run_staged_action_families(root, bundle, jobs, dispatches, cell)


def _cohort_envelope(root: Path, bundle: dict[str, Any], jobs: list[dict[str, Any]], cell: str) -> tuple[Path, Path]:
    """Create the exact input accepted by the current source-bound auditor."""
    manifests = [_dispatch(job) for job in jobs]
    first_path, first = manifests[0]
    job_spec = _job_spec(first)
    output_dir = Path(str(job_spec.get("output_dir") or "")).resolve()
    envelope_path = output_dir / "paired_cohort_result_envelope.json"
    audit_path = output_dir / "paired_cohort_gate_audit.json"
    if envelope_path.is_file():
        return envelope_path, audit_path
    rows: list[dict[str, Any]] = []
    for manifest_path, manifest in manifests:
        for action_index, role in enumerate(ROLES):
            rows.append(_cohort_row(manifest_path, manifest, action_index=action_index, role=role))
    payload = {
        "schema": "md_qd_swarm_t32_city_lite_paired_opportunity_cohort_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "cohort_id": str(bundle["paired_cohort_id"]),
        "scenario_cell_id": cell,
        "expected_seeds": [int(seed) for seed in bundle["paired_gate_seeds"]],
        "families": list(FAMILIES),
        "primary_delta_metric": PRIMARY_DELTA_METRIC,
        "primary_horizon_updates": PRIMARY_HORIZON_UPDATES,
        "dispatch": _binding(first_path),
        "rows": rows,
        "source": {"executor": _binding(Path(__file__).resolve()), "bundle": _binding(_latest_bundle(root))},
        "individual_loss_policy": "retain_and_diagnose",
        "seed_selection_allowed": False,
        "claim_boundary": "City-Lite paired family-headroom input only; no C3 training, C4, C5, validation, sealed-final, or full-City claim.",
    }
    _atomic(envelope_path, payload)
    return envelope_path, audit_path


def _audit(root: Path, bundle: dict[str, Any], jobs: list[dict[str, Any]], cell: str) -> dict[str, Any]:
    envelope, audit_path = _cohort_envelope(root, bundle, jobs, cell)
    if audit_path.is_file():
        return _read(audit_path)
    manifest_path, manifest = _dispatch(jobs[0])
    runtime = dict(manifest.get("runtime") or {})
    auditor = Path(str(dict(runtime.get("paired_cohort_auditor") or {}).get("path") or "")).resolve()
    python = Path(str(dict(runtime.get("isaac_python") or {}).get("path") or "")).resolve()
    if not auditor.is_file() or not python.is_file():
        raise C3Error("current source lacks paired-cohort auditor")
    completed = subprocess.run([str(python), str(auditor), "--input", str(envelope), "--output", str(audit_path)], cwd=str(root), capture_output=True, text=True, check=False)
    if not audit_path.is_file():
        detail = (completed.stderr or completed.stdout).strip()
        raise C3Error(f"paired auditor failed to emit immutable output: {detail[-2000:]}")
    audit = _read(audit_path)
    # The auditor uses exit 1 for the meaningful, valid negative outcome.
    if completed.returncode not in (0, 1):
        raise C3Error(f"paired auditor failed unexpectedly: {(completed.stderr or completed.stdout).strip()[-2000:]}")
    return audit


def _terminal_record(root: Path, *, bundle_path: Path, g0_audit: dict[str, Any], outcome: str, detail: str) -> Path:
    directory = root / "debug" / "t32_c3_single_command_terminal"
    path = directory / f"c3_terminal_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json"
    _atomic(path, {
        "schema": "md_qd_swarm_t32_c3_single_command_terminal_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "outcome": outcome,
        "detail": detail,
        "bundle": _binding(bundle_path),
        "g0_audit": _binding(Path(str(dict(g0_audit.get("input") or {}).get("path") or "")).resolve()) if g0_audit.get("input") else None,
        "family_results": g0_audit.get("family_results"),
        "individual_losses": g0_audit.get("individual_losses"),
        "claim_boundary": "No C3 PASS claim unless all source-bound gates, collection, selector training, reload verification, and development comparison have completed.",
    })
    return path


def execute(root: Path) -> int:
    root = root.resolve()
    if not (root / "scripts").is_dir():
        raise C3Error(f"not an MD-QD-Swarm source root: {root}")
    _check_no_old_runtime(root)
    bundle_path = _latest_bundle(root)
    bundle = _require_current_bundle(bundle_path)
    g0_jobs = _bundle_jobs(bundle, "G0T1")
    g0_screen_failure = _discover_or_replay(root, bundle, g0_jobs, "G0T1")
    if g0_screen_failure is not None:
        family, screen = g0_screen_failure
        record = _terminal_record(
            root,
            bundle_path=bundle_path,
            g0_audit=screen,
            outcome=f"invalid_g0_{family}_label_integrity",
            detail=f"G0 {family} did not produce an execution-valid complete label; later roles remain closed.",
        )
        print(json.dumps({"c3_status": "blocked_g0_label_integrity", "terminal_record": str(record), "family": family, "g0_screen": screen.get("gate_status")}, sort_keys=True))
        return EXIT_INTEGRITY_FAILURE
    g0_audit = _audit(root, bundle, g0_jobs, "G0T1")
    if g0_audit.get("fresh_train_collection_release") is not True:
        raise C3Error("execution-valid complete G0 slate did not release fresh train-side collection")

    # G1 needs complete G0 labels, not a paired-family victory.  The paired
    # gate remains non-gradient evidence and method headroom is reported after
    # both cells, without censoring a split-disjoint train collection release.
    g1_jobs = _bundle_jobs(bundle, "G1T1")
    g1_screen_failure = _discover_or_replay(root, bundle, g1_jobs, "G1T1")
    if g1_screen_failure is not None:
        family, screen = g1_screen_failure
        record = _terminal_record(
            root,
            bundle_path=bundle_path,
            g0_audit=screen,
            outcome=f"invalid_g1_{family}_label_integrity",
            detail=f"G1 {family} did not produce an execution-valid complete label; later roles remain closed.",
        )
        print(json.dumps({"c3_status": "blocked_g1_label_integrity", "terminal_record": str(record), "family": family, "g1_screen": screen.get("gate_status")}, sort_keys=True))
        return EXIT_INTEGRITY_FAILURE
    g1_audit = _audit(root, bundle, g1_jobs, "G1T1")
    if g1_audit.get("fresh_train_collection_release") is not True:
        raise C3Error("execution-valid complete G1 slate did not release fresh train-side collection")

    # Current source has no City-Lite collection/training orchestrator.  Do
    # not borrow City-only scripts or fabricate a C3 PASS claim.
    record = _terminal_record(root, bundle_path=bundle_path, g0_audit=g1_audit, outcome="current_source_gap_after_execution_valid_pairs", detail="G0/G1 each produced a complete execution-valid non-gradient paired slate, so a split-disjoint fresh train-side collection is eligible regardless of paired headroom. No current City-Lite collection-to-selector-training pipeline is available in source; no legacy City-only adapter was invoked.")
    print(json.dumps({"c3_status": "blocked_current_source_gap", "terminal_record": str(record), "g0_method_promotion": g0_audit.get("promotion_allowed"), "g1_method_promotion": g1_audit.get("promotion_allowed"), "fresh_train_collection_release": True}, sort_keys=True))
    return EXIT_SOURCE_GAP


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--audit-only", action="store_true", help="Build/audit the current G0 evidence without starting any missing action.")
    args = parser.parse_args()
    root = args.project_root.resolve()
    try:
        if args.audit_only:
            bundle_path = _latest_bundle(root)
            bundle = _require_current_bundle(bundle_path)
            audit = _audit(root, bundle, _bundle_jobs(bundle, "G0T1"), "G0T1")
            print(json.dumps({
                "gate_status": audit.get("gate_status"),
                "label_collection_allowed": audit.get("label_collection_allowed"),
                "fresh_train_collection_release": audit.get("fresh_train_collection_release"),
                "promotion_allowed": audit.get("promotion_allowed"),
            }, sort_keys=True))
            if audit.get("fresh_train_collection_release") is not True:
                return EXIT_INTEGRITY_FAILURE
            return 0
        return execute(root)
    except (C3Error, ValueError, TypeError) as exc:
        print(json.dumps({"c3_status": "blocked_integrity_or_execution", "error": str(exc)}, sort_keys=True), file=sys.stderr)
        return EXIT_INTEGRITY_FAILURE


if __name__ == "__main__":
    raise SystemExit(main())
