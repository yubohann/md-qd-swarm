"""Run the formal T32-v2 train256/validation64/blind128 static split.

This is the paper-scale successor to the split112 debug pipeline.  It creates
oversampled candidate layouts, selects diverse evaluator-only subsets, then
runs the same obstacle / visibility / leakage / diversity / aggregate gates on
the selected manifests.

The first formal448_v2a setting was intentionally strict
(pool=2/window=0.03) but train256 selection stalled at 166/256 from 1024
candidates.  The current v2b setting keeps the same safety/leakage/diversity
gates and broadens only the legal target-candidate sampling pool.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ISAACLAB_BAT = Path(r"C:\Users\Administrator\IsaacLab\isaaclab.bat")
DEFAULT_GEOMETRY_DIR = ROOT / "paper_notes" / "opening_aware_city_geometry_20260704_seed0108_liveartifact_v2"
DEFAULT_VERSION_TAG = "formal448_v2b_pool6_window012_20260708"
DEFAULT_FAMILY_STEM_LABEL = "selected_f1_f3_f6"
DEFAULT_SELECTED_COMPOSITE_PROFILE = "v2b_selected_f1_f3_f6_diagnostic_f2_f4_f5"


@dataclass(frozen=True)
class RoleSpec:
    name: str
    selected_count: int
    candidate_count: int
    seed_start: int


ROLE_SPECS = {
    "train": RoleSpec("train", selected_count=256, candidate_count=1024, seed_start=2026079000),
    "validation": RoleSpec("validation", selected_count=64, candidate_count=256, seed_start=2026080000),
    "blind": RoleSpec("blind", selected_count=128, candidate_count=768, seed_start=2026081000),
}


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True, ensure_ascii=False)


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path)


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return ROOT / p


def _seed_list(start: int, count: int) -> list[int]:
    return list(range(int(start), int(start) + int(count)))


def _chunks(items: list[int], chunk_size: int) -> list[list[int]]:
    return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]


def _candidate_dir(role: str, shard_index: int, *, version_tag: str, family_stem_label: str) -> Path:
    stem = f"T32_{family_stem_label}_{version_tag}_{role}_candidate_shard{shard_index:02d}_openingaware_route_los"
    return ROOT / "paper_notes" / f"s4_s5_e10_target_density_{stem}"


def _selected_dir(role: str, count: int, *, version_tag: str, family_stem_label: str) -> Path:
    stem = f"T32_{family_stem_label}_{version_tag}_{role}{count}_openingaware_route_los"
    return ROOT / "paper_notes" / f"s4_s5_e10_target_density_{stem}"


def _role_batch_dir(role: str, count: int, *, version_tag: str) -> Path:
    return ROOT / "paper_notes" / f"plan02_selected_family_batch_{version_tag}_{role}{count}"


def _role_audit_dirs(role: str, count: int, *, version_tag: str, family_stem_label: str) -> dict[str, Path]:
    stem = f"T32_{family_stem_label}_{version_tag}_{role}{count}_openingaware_route_los"
    return {
        "obstacle": ROOT / "paper_notes" / f"s4_s5_e10_target_obstacle_{stem}_indexaudit",
        "visibility": ROOT / "paper_notes" / f"s4_s5_e10_target_visibility_{stem}_indexaudit",
        "leakage": ROOT / "paper_notes" / f"s4_s5_e10_target_leakage_{stem}_indexaudit",
        "aggregate": ROOT / "paper_notes" / f"t32_target_manifest_plan02_selected_family_audit_{version_tag}_{role}{count}",
        "diversity": ROOT / "paper_notes" / f"t32_target_manifest_plan02_selected_family_diversity_{version_tag}_{role}{count}",
    }


def _candidate_generation_command(
    *,
    isaaclab_bat: Path,
    geometry_dir: Path,
    seeds: list[int],
    output_dir: Path,
    selected_composite_profile: str,
    target_candidate_xy_step_m: float,
    max_selection_attempts: int,
    selection_pool_size: int,
    selection_score_window: float,
) -> list[str]:
    return [
        "cmd.exe",
        "/c",
        str(isaaclab_bat),
        "-p",
        "scripts\\generate_s4_s5_city_target_density_manifolds.py",
        "--output-dir",
        _rel(output_dir),
        "--target-counts",
        "32",
        "--seeds",
        ",".join(str(seed) for seed in seeds),
        "--target-distribution-mode",
        "nearest_challenge",
        "--challenge-family",
        "f1_f6_composite",
        "--selected-composite-profile",
        str(selected_composite_profile),
        "--target-candidate-grid-mode",
        "dense",
        "--target-candidate-xy-step-m",
        str(float(target_candidate_xy_step_m)),
        "--max-selection-attempts",
        str(int(max_selection_attempts)),
        "--nearest-challenge-selection-pool-size",
        str(int(selection_pool_size)),
        "--nearest-challenge-selection-score-window",
        str(float(selection_score_window)),
        "--target-altitude-mode",
        "density_bins",
        "--allow-repeated-target-altitudes",
        "--target-ground-mode",
        "local_drivable_surface",
        "--enforce-target-placement-audit-filter",
        "--geometry-source",
        "opening_aware",
        "--opening-aware-geometry-dir",
        _rel(geometry_dir),
    ]


FAILURE_MARKERS = (
    "Traceback (most recent call last):",
    "JSONDecodeError",
    "ModuleNotFoundError",
    "FileNotFoundError",
    "MemoryError",
    "[Fatal]",
    "backtrace follows",
    "Breakpad failed to save crash minidump",
)


def _output_dir_from_command(command: list[str]) -> Path | None:
    try:
        index = command.index("--output-dir")
    except ValueError:
        return None
    if index + 1 >= len(command):
        return None
    return _resolve(command[index + 1])


def _candidate_manifest_failure_reason(name: str, command: list[str]) -> str | None:
    if "_candidate_shard" not in name:
        return None
    output_dir = _output_dir_from_command(command)
    if output_dir is None:
        return "missing_output_dir_argument"
    manifest_index = output_dir / "manifest_index.json"
    if not manifest_index.is_file():
        return f"missing_manifest_index:{_rel(manifest_index)}"
    try:
        _require_generation_gate(manifest_index)
    except Exception as exc:
        return f"bad_manifest_index:{exc}"
    return None


def _finalize_run_result(
    *,
    name: str,
    raw_returncode: int,
    command: list[str],
    log_path: Path,
    duration_s: float,
) -> dict[str, Any]:
    log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    returncode = int(raw_returncode)
    failure_reason = ""
    if returncode == 0:
        for marker in FAILURE_MARKERS:
            if marker in log_text:
                returncode = 97
                failure_reason = f"log_failure_marker:{marker}"
                break
    if returncode == 0:
        manifest_reason = _candidate_manifest_failure_reason(name, command)
        if manifest_reason:
            returncode = 98
            failure_reason = manifest_reason
    return {
        "name": name,
        "returncode": returncode,
        "raw_returncode": int(raw_returncode),
        "duration_s": float(duration_s),
        "log_path": _rel(log_path),
        "command": command,
        "failure_reason": failure_reason,
    }


def _run_logged(name: str, command: list[str], log_path: Path, *, dry_run: bool = False) -> dict[str, Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if dry_run:
        return {"name": name, "returncode": 0, "dry_run": True, "log_path": _rel(log_path), "command": command}
    started = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        log.write(f"$ {' '.join(command)}\n")
        log.write(f"started_utc={datetime.now(timezone.utc).isoformat()}\n\n")
        log.flush()
        proc = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, text=True)
    duration_s = time.perf_counter() - started
    return _finalize_run_result(
        name=name,
        raw_returncode=int(proc.returncode),
        command=command,
        log_path=log_path,
        duration_s=float(duration_s),
    )


def _run_parallel(commands: list[tuple[str, list[str], Path]], parallelism: int, *, dry_run: bool) -> list[dict[str, Any]]:
    if dry_run:
        return [_run_logged(name, command, log_path, dry_run=True) for name, command, log_path in commands]
    pending = list(commands)
    running: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    while pending or running:
        while pending and len(running) < max(1, int(parallelism)):
            name, command, log_path = pending.pop(0)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log = log_path.open("w", encoding="utf-8", errors="replace")
            log.write(f"$ {' '.join(command)}\n")
            log.write(f"started_utc={datetime.now(timezone.utc).isoformat()}\n\n")
            log.flush()
            proc = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, text=True)
            running.append({"name": name, "command": command, "log_path": log_path, "log": log, "proc": proc, "started": time.perf_counter()})
            print(f"[formal448] launched {name} pid={proc.pid} log={_rel(log_path)}", flush=True)
        time.sleep(5.0)
        still: list[dict[str, Any]] = []
        for item in running:
            proc: subprocess.Popen[str] = item["proc"]
            code = proc.poll()
            if code is None:
                still.append(item)
                continue
            item["log"].close()
            duration_s = time.perf_counter() - float(item["started"])
            log_path = Path(item["log_path"])
            result = _finalize_run_result(
                name=str(item["name"]),
                raw_returncode=int(code),
                command=item["command"],
                log_path=log_path,
                duration_s=float(duration_s),
            )
            results.append(result)
            print(
                f"[formal448] finished {item['name']} returncode={result['returncode']} "
                f"duration_s={duration_s:.1f} reason={result.get('failure_reason', '')}",
                flush=True,
            )
        running = still
        if any(int(result["returncode"]) != 0 for result in results):
            for item in running:
                proc = item["proc"]
                proc.terminate()
                item["log"].close()
            break
    return results


def _require_generation_gate(manifest_index: Path) -> dict[str, Any]:
    if not manifest_index.is_file():
        raise FileNotFoundError(f"Missing manifest index: {manifest_index}")
    payload = _read_json(manifest_index)
    if str(payload.get("gate_status")) != "pass_static_generation":
        raise RuntimeError(f"Generation gate failed: {manifest_index}")
    return payload


def _require_gate(path: Path, expected: str = "pass") -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing gate: {path}")
    payload = _read_json(path)
    if str(payload.get("gate_status")) != expected:
        raise RuntimeError(f"Gate {path} is {payload.get('gate_status')!r}, expected {expected!r}")
    return payload


def stage_candidates(args: argparse.Namespace, roles: list[str]) -> int:
    isaaclab_bat = _resolve(args.isaaclab_bat)
    geometry_dir = _resolve(args.opening_aware_geometry_dir)
    version_tag = str(args.version_tag)
    family_stem_label = str(args.family_stem_label)
    selected_composite_profile = str(args.selected_composite_profile)
    commands: list[tuple[str, list[str], Path]] = []
    for role in roles:
        spec = ROLE_SPECS[role]
        seeds = _seed_list(spec.seed_start, spec.candidate_count)
        for shard_index, shard_seeds in enumerate(_chunks(seeds, int(args.candidate_shard_size))):
            out_dir = _candidate_dir(role, shard_index, version_tag=version_tag, family_stem_label=family_stem_label)
            manifest_index = out_dir / "manifest_index.json"
            if bool(args.skip_existing) and manifest_index.is_file():
                try:
                    _require_generation_gate(manifest_index)
                    continue
                except Exception:
                    pass
            name = f"{role}_candidate_shard{shard_index:02d}"
            command = _candidate_generation_command(
                isaaclab_bat=isaaclab_bat,
                geometry_dir=geometry_dir,
                seeds=shard_seeds,
                output_dir=out_dir,
                selected_composite_profile=selected_composite_profile,
                target_candidate_xy_step_m=float(args.target_candidate_xy_step_m),
                max_selection_attempts=int(args.max_selection_attempts),
                selection_pool_size=int(args.nearest_challenge_selection_pool_size),
                selection_score_window=float(args.nearest_challenge_selection_score_window),
            )
            log_path = ROOT / "paper_notes" / f"formal448_{version_tag}_candidate_logs" / f"{name}.log"
            commands.append((name, command, log_path))
    if args.max_shards is not None:
        commands = commands[: int(args.max_shards)]
    results = _run_parallel(commands, int(args.parallelism), dry_run=bool(args.dry_run))
    summary = {
        "schema": "md_qd_swarm_t32_formal448_candidate_generation_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "version_tag": version_tag,
        "family_stem_label": family_stem_label,
        "selected_composite_profile": selected_composite_profile,
        "roles": roles,
        "parallelism": int(args.parallelism),
        "dry_run": bool(args.dry_run),
        "results": results,
    }
    _write_json(ROOT / "paper_notes" / f"formal448_{version_tag}_candidate_generation_summary.json", summary)
    return 0 if all(int(item.get("returncode", 1)) == 0 for item in results) else 1


def stage_select(args: argparse.Namespace, roles: list[str]) -> int:
    version_tag = str(args.version_tag)
    family_stem_label = str(args.family_stem_label)
    results: list[dict[str, Any]] = []
    for role in roles:
        spec = ROLE_SPECS[role]
        shard_count = len(_chunks(_seed_list(spec.seed_start, spec.candidate_count), int(args.candidate_shard_size)))
        manifest_indexes: list[Path] = []
        candidate_layout_count = 0
        for shard_index in range(shard_count):
            manifest_index = _candidate_dir(
                role,
                shard_index,
                version_tag=version_tag,
                family_stem_label=family_stem_label,
            ) / "manifest_index.json"
            try:
                payload = _require_generation_gate(manifest_index)
            except Exception:
                if bool(args.allow_partial_candidates):
                    continue
                raise
            manifest_indexes.append(manifest_index)
            candidate_layout_count += int(payload.get("layout_count") or 0)
        required_candidate_layouts = max(int(spec.selected_count), int(args.min_candidate_layouts))
        if candidate_layout_count < required_candidate_layouts:
            raise RuntimeError(
                f"{role} has only {candidate_layout_count} completed candidate layouts, "
                f"requires at least {required_candidate_layouts}; "
                f"allow_partial_candidates={bool(args.allow_partial_candidates)}"
            )
        selected_dir = _selected_dir(role, spec.selected_count, version_tag=version_tag, family_stem_label=family_stem_label)
        command = [sys.executable, "scripts\\select_t32_diverse_manifest_subset.py"]
        for manifest_index in manifest_indexes:
            command.extend(["--manifest-index", _rel(manifest_index)])
        command.extend(
            [
                "--output-dir",
                _rel(selected_dir),
                "--target-layout-count",
                str(spec.selected_count),
                "--max-pairwise-jaccard",
                str(float(args.max_diversity_pairwise_jaccard)),
                "--max-mean-pairwise-jaccard",
                str(float(args.max_diversity_mean_jaccard)),
                "--random-restarts",
                str(int(args.random_restarts)),
            ]
        )
        result = _run_logged(
            f"{role}_select{spec.selected_count}",
            command,
            ROOT / "paper_notes" / f"formal448_{version_tag}_select_logs" / f"{role}.log",
            dry_run=bool(args.dry_run),
        )
        results.append(result)
        if int(result["returncode"]) != 0:
            break
    _write_json(
        ROOT / "paper_notes" / f"formal448_{version_tag}_selection_summary.json",
        {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "version_tag": version_tag,
            "family_stem_label": family_stem_label,
            "results": results,
        },
    )
    return 0 if all(int(item.get("returncode", 1)) == 0 for item in results) else 1


def _audit_selected_role(args: argparse.Namespace, role: str) -> dict[str, Any]:
    spec = ROLE_SPECS[role]
    selected_dir = _selected_dir(
        role,
        spec.selected_count,
        version_tag=str(args.version_tag),
        family_stem_label=str(args.family_stem_label),
    )
    manifest_index = selected_dir / "manifest_index.json"
    _require_generation_gate(manifest_index)
    isaaclab_bat = _resolve(args.isaaclab_bat)
    geometry_dir = _resolve(args.opening_aware_geometry_dir)
    dirs = _role_audit_dirs(
        role,
        spec.selected_count,
        version_tag=str(args.version_tag),
        family_stem_label=str(args.family_stem_label),
    )
    batch_dir = _role_batch_dir(role, spec.selected_count, version_tag=str(args.version_tag))
    logs_dir = batch_dir / "logs"
    runs: list[dict[str, Any]] = []
    commands = [
        (
            "obstacle",
            [
                "cmd.exe",
                "/c",
                str(isaaclab_bat),
                "-p",
                "scripts\\audit_s4_s5_e8_city_target_obstacle_overlap.py",
                "--manifest-index",
                _rel(manifest_index),
                "--output-dir",
                _rel(dirs["obstacle"]),
            ],
        ),
        (
            "visibility",
            [
                "cmd.exe",
                "/c",
                str(isaaclab_bat),
                "-p",
                "scripts\\audit_s4_s5_e10_target_visibility_reachability.py",
                "--manifest-index",
                _rel(manifest_index),
                "--output-dir",
                _rel(dirs["visibility"]),
                "--geometry-source",
                "opening_aware",
                "--opening-aware-geometry-dir",
                _rel(geometry_dir),
            ],
        ),
        (
            "leakage",
            [
                sys.executable,
                "scripts\\audit_s4_s5_e8_city_manifest_leakage.py",
                "--manifest-index",
                _rel(manifest_index),
                "--output-dir",
                _rel(dirs["leakage"]),
            ],
        ),
        (
            "diversity",
            [
                sys.executable,
                "scripts\\audit_t32_target_manifest_diversity.py",
                "--manifest-index",
                _rel(manifest_index),
                "--output-dir",
                _rel(dirs["diversity"]),
                "--min-layout-count",
                str(spec.selected_count),
                "--max-pairwise-jaccard",
                str(float(args.max_diversity_pairwise_jaccard)),
                "--max-mean-pairwise-jaccard",
                str(float(args.max_diversity_mean_jaccard)),
            ],
        ),
        (
            "aggregate",
            [
                sys.executable,
                "scripts\\audit_t32_target_manifest_plan02.py",
                "--manifest-index",
                _rel(manifest_index),
                "--obstacle-gate",
                _rel(dirs["obstacle"] / "gate_decision.json"),
                "--visibility-gate",
                _rel(dirs["visibility"] / "gate_decision.json"),
                "--leakage-gate",
                _rel(dirs["leakage"] / "gate_decision.json"),
                "--diversity-gate",
                _rel(dirs["diversity"] / "gate_decision.json"),
                "--output-dir",
                _rel(dirs["aggregate"]),
            ],
        ),
    ]
    for name, command in commands:
        result = _run_logged(f"{role}_{name}", command, logs_dir / f"{name}.log", dry_run=bool(args.dry_run))
        runs.append(result)
        if int(result["returncode"]) != 0:
            raise RuntimeError(f"{role} {name} failed; see {result['log_path']}")
    manifest = _require_generation_gate(manifest_index)
    obstacle = _require_gate(dirs["obstacle"] / "gate_decision.json")
    visibility = _require_gate(dirs["visibility"] / "gate_decision.json")
    leakage = _require_gate(dirs["leakage"] / "gate_decision.json")
    diversity = _require_gate(dirs["diversity"] / "gate_decision.json")
    aggregate = _require_gate(dirs["aggregate"] / "gate_decision.json", expected="pass_selected_family_static_audits")
    summary = {
        "schema": "md_qd_swarm_plan02_selected_family_batch_runner_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "tag": f"{args.version_tag}_{role}{spec.selected_count}",
        "seeds": [int(seed) for seed in manifest.get("seeds") or []],
        "seed_count": int(manifest.get("layout_count") or 0),
        "target_counts": manifest.get("target_counts"),
        "manifest_index": _rel(manifest_index),
        "obstacle_gate": _rel(dirs["obstacle"] / "gate_decision.json"),
        "visibility_gate": _rel(dirs["visibility"] / "gate_decision.json"),
        "leakage_gate": _rel(dirs["leakage"] / "gate_decision.json"),
        "aggregate_gate": _rel(dirs["aggregate"] / "gate_decision.json"),
        "diversity_gate": _rel(dirs["diversity"] / "gate_decision.json"),
        "runs": runs,
        "gate_status": "pass",
        "manifest_gate_status": manifest.get("gate_status"),
        "aggregate_gate_status": aggregate.get("gate_status"),
        "component_totals": (manifest.get("constraints") or {}).get("challenge_family_component_totals"),
        "obstacle_summary": {
            "layout_count": obstacle.get("layout_count"),
            "obstacle_overlap_failure_count": obstacle.get("obstacle_overlap_failure_count"),
            "visual_obstacle_overlap_failure_count": obstacle.get("visual_obstacle_overlap_failure_count"),
            "ground_alignment_failure_count": obstacle.get("ground_alignment_failure_count"),
            "recommended_clearance_warning_count": obstacle.get("recommended_clearance_warning_count"),
        },
        "visibility_summary": {
            "layout_count": visibility.get("layout_count"),
            "public_frontier_contract_failure_count": visibility.get("public_frontier_contract_failure_count"),
            "public_frontier_executor_contract_required": visibility.get("public_frontier_executor_contract_required"),
        },
        "leakage_summary": {
            "layout_count": leakage.get("layout_count"),
            "forbidden_key_hit_count": leakage.get("forbidden_key_hit_count"),
            "forbidden_policy_field_hit_count": leakage.get("forbidden_policy_field_hit_count"),
            "hidden_target_coordinate_hit_count": leakage.get("hidden_target_coordinate_hit_count"),
        },
        "diversity_summary": {
            "layout_count": diversity.get("layout_count"),
            "duplicate_target_set_hash_count": diversity.get("duplicate_target_set_hash_count"),
            "max_pairwise_jaccard": diversity.get("max_pairwise_jaccard"),
            "mean_pairwise_jaccard": diversity.get("mean_pairwise_jaccard"),
            "max_pairwise_intersection_count": diversity.get("max_pairwise_intersection_count"),
        },
    }
    _write_json(batch_dir / "batch_summary.json", summary)
    return summary


def stage_audit(args: argparse.Namespace, roles: list[str]) -> int:
    summaries: list[dict[str, Any]] = []
    for role in roles:
        summaries.append(_audit_selected_role(args, role))
    _write_json(
        ROOT / "paper_notes" / f"formal448_{args.version_tag}_selected_audit_summary.json",
        {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "version_tag": str(args.version_tag),
            "family_stem_label": str(args.family_stem_label),
            "selected_composite_profile": str(args.selected_composite_profile),
            "role_summaries": summaries,
        },
    )
    return 0


def stage_split_gate(args: argparse.Namespace) -> int:
    version_tag = str(args.version_tag)
    command = [
        sys.executable,
        "scripts\\audit_t32_plan02_split_shards.py",
        "--train-summary",
        _rel(_role_batch_dir("train", ROLE_SPECS["train"].selected_count, version_tag=version_tag) / "batch_summary.json"),
        "--validation-summary",
        _rel(_role_batch_dir("validation", ROLE_SPECS["validation"].selected_count, version_tag=version_tag) / "batch_summary.json"),
        "--blind-summary",
        _rel(_role_batch_dir("blind", ROLE_SPECS["blind"].selected_count, version_tag=version_tag) / "batch_summary.json"),
        "--expected-train-count",
        str(ROLE_SPECS["train"].selected_count),
        "--expected-validation-count",
        str(ROLE_SPECS["validation"].selected_count),
        "--expected-blind-count",
        str(ROLE_SPECS["blind"].selected_count),
        "--allow-selected-seeds",
        "--output-dir",
        f"paper_notes/t32_target_manifest_plan02_{version_tag}_split448_gate",
    ]
    result = _run_logged(
        "formal448_split_gate",
        command,
        ROOT / "paper_notes" / f"formal448_{version_tag}_split_gate.log",
        dry_run=bool(args.dry_run),
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return int(result["returncode"])


def _parse_roles(value: str) -> list[str]:
    roles: list[str] = []
    for raw in value.split(","):
        item = raw.strip().lower()
        if not item:
            continue
        if item == "all":
            return ["train", "validation", "blind"]
        if item not in ROLE_SPECS:
            raise ValueError(f"Unknown role {item!r}")
        roles.append(item)
    return sorted(dict.fromkeys(roles)) or ["train", "validation", "blind"]


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["candidates", "select", "audit", "split_gate", "all"], default="candidates")
    parser.add_argument("--roles", default="all")
    parser.add_argument("--parallelism", type=int, default=8)
    parser.add_argument("--candidate-shard-size", type=int, default=8)
    parser.add_argument("--max-shards", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--allow-partial-candidates", action="store_true")
    parser.add_argument("--isaaclab-bat", default=str(DEFAULT_ISAACLAB_BAT))
    parser.add_argument("--opening-aware-geometry-dir", default=str(DEFAULT_GEOMETRY_DIR))
    parser.add_argument("--version-tag", default=DEFAULT_VERSION_TAG)
    parser.add_argument("--family-stem-label", default=DEFAULT_FAMILY_STEM_LABEL)
    parser.add_argument("--selected-composite-profile", default=DEFAULT_SELECTED_COMPOSITE_PROFILE)
    parser.add_argument("--target-candidate-xy-step-m", type=float, default=4.0)
    parser.add_argument("--max-selection-attempts", type=int, default=96)
    parser.add_argument("--nearest-challenge-selection-pool-size", type=int, default=6)
    parser.add_argument("--nearest-challenge-selection-score-window", type=float, default=0.12)
    parser.add_argument("--max-diversity-pairwise-jaccard", type=float, default=0.85)
    parser.add_argument("--max-diversity-mean-jaccard", type=float, default=0.60)
    parser.add_argument("--min-candidate-layouts", type=int, default=0)
    parser.add_argument("--random-restarts", type=int, default=256)
    return parser


def main() -> int:
    args = build_argparser().parse_args()
    if not str(args.version_tag).strip():
        raise ValueError("--version-tag must be non-empty")
    if not str(args.family_stem_label).strip():
        raise ValueError("--family-stem-label must be non-empty")
    if not str(args.selected_composite_profile).strip():
        raise ValueError("--selected-composite-profile must be non-empty")
    roles = _parse_roles(str(args.roles))
    if not _resolve(args.isaaclab_bat).is_file():
        raise FileNotFoundError(f"isaaclab.bat missing: {args.isaaclab_bat}")
    if not _resolve(args.opening_aware_geometry_dir).is_dir():
        raise FileNotFoundError(f"opening-aware geometry dir missing: {args.opening_aware_geometry_dir}")
    if int(args.candidate_shard_size) <= 0:
        raise ValueError("--candidate-shard-size must be positive")
    print(
        json.dumps(
            {
                "version_tag": str(args.version_tag),
                "family_stem_label": str(args.family_stem_label),
                "selected_composite_profile": str(args.selected_composite_profile),
                "stage": args.stage,
                "roles": roles,
                "role_specs": {name: ROLE_SPECS[name].__dict__ for name in roles},
                "parallelism": int(args.parallelism),
                "candidate_shard_size": int(args.candidate_shard_size),
                "dry_run": bool(args.dry_run),
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )
    stages = ["candidates", "select", "audit", "split_gate"] if args.stage == "all" else [str(args.stage)]
    for stage in stages:
        if stage == "candidates":
            code = stage_candidates(args, roles)
        elif stage == "select":
            code = stage_select(args, roles)
        elif stage == "audit":
            code = stage_audit(args, roles)
        elif stage == "split_gate":
            code = stage_split_gate(args)
        else:
            raise AssertionError(stage)
        if int(code) != 0:
            return int(code)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
