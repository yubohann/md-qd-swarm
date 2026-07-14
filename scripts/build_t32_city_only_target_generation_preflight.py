"""Build the CPU-only preflight manifest for fresh City target realization.

This separates immutable City source/seed binding from the later live target
generation process. It never starts Isaac, generates targets, or changes the
City USD. The live runner consumes exactly one job from this manifest.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import build_t32_city_only_c3_collection_dispatch as dispatch


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = ROOT / "paper_notes" / "t32_city_only_c3_target_generation_preflight_20260713"
SCHEMA = "md_qd_swarm_t32_city_only_c3_target_generation_preflight_v1"
STATUS = "city_only_target_generation_preflight_cpu_ready"
V5_AUTHORIZATION = ROOT / "T32_SPLIT_PLANS_2026-07-07" / "T32_CITY_ONLY_LIVE_TARGET_GENERATION_AUTHORIZATION_V5_2026-07-13.json"
LIVE_AUTHORIZATION = ROOT / "T32_SPLIT_PLANS_2026-07-07" / "T32_CITY_ONLY_PERSISTENT_SCENE_SESSION_AUTHORIZATION_V6_2026-07-13.json"
PERSISTENT_SESSION_RUNNER = ROOT / "scripts" / "run_t32_city_only_target_generation_job.py"


class PreflightError(ValueError):
    """Raised when a live City target-generation job is not safely bound."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write(path: Path, payload: dict[str, Any]) -> None:
    dispatch._atomic_json(path, payload)


def _live_command(*, owner: str, seed: int, output_dir: Path, authorization: dict[str, Any]) -> list[str]:
    command = dispatch._generator_command(
        owner=owner,
        seeds=[seed],
        output_dir=output_dir,
        authorization=authorization,
    )
    command = [value for value in command if value != "--no-simulation-app"]
    if "--no-simulation-app" in command:
        raise PreflightError("live City target-generation command retained --no-simulation-app")
    required = {
        "--target-counts": "32",
        "--target-distribution-mode": "nearest_challenge",
        "--target-ground-mode": "local_drivable_surface",
        "--geometry-source": "opening_aware",
    }
    for flag, expected in required.items():
        try:
            actual = command[command.index(flag) + 1]
        except (ValueError, IndexError) as exc:
            raise PreflightError(f"live City command is missing {flag}") from exc
        if actual != expected:
            raise PreflightError(f"live City command {flag}={actual!r}, expected {expected!r}")
    return command


def build(output_root: Path) -> dict[str, Any]:
    output_root = output_root.resolve()
    dispatch._reject_forbidden_path(output_root, "City target-generation preflight output")
    if output_root.exists():
        raise PreflightError(f"refusing to overwrite preflight root: {output_root}")

    contract, review, authorization = dispatch._contract_inputs(dispatch.CONTRACT, dispatch.REVIEW)
    live_authorization = dispatch._read(LIVE_AUTHORIZATION)
    base_authorization = dict(live_authorization.get("base_authorization") or {})
    superseded_v5 = dict(live_authorization.get("superseded_v5_authorization") or {})
    if (
        live_authorization.get("schema") != "md_qd_swarm_t32_city_only_persistent_scene_session_authorization_v1"
        or not dispatch._same(base_authorization, dispatch.AUTHORIZATION)
        or not dispatch._same(superseded_v5, V5_AUTHORIZATION)
        or dict(live_authorization.get("allowed_after_cpu_jobmanifest_and_long_budget_preflight") or {}).get("persistent_city_scene_session_required") is not True
    ):
        raise PreflightError("City persistent target-generation authorization is stale or does not bind V4/V5")
    partition = dict(contract["seed_partition"])
    all_seeds = [int(seed) for seed in partition["all_city_seeds"]]
    train_seeds = {int(seed) for seed in partition["train_city_seeds"]}
    development_seeds = {int(seed) for seed in partition["development_city_seeds"]}
    expected_all = list(range(2026079700, 2026079720))
    if all_seeds != expected_all or train_seeds & development_seeds or train_seeds | development_seeds != set(all_seeds):
        raise PreflightError("City seed partition is not the authorized fresh train/development partition")
    if 2026079601 in all_seeds:
        raise PreflightError("V10 bounded-pilot seed is forbidden from City collection target realization")

    city = dict(authorization.get("city_inputs") or {})
    runtime = dict(authorization.get("runtime_inputs") or {})
    required_paths = {
        "authorization": dispatch.AUTHORIZATION,
        "live_target_generation_authorization": LIVE_AUTHORIZATION,
        "machine_contract": dispatch.MACHINE,
        "city_only_contract": dispatch.CONTRACT,
        "city_only_scale_review": dispatch.REVIEW,
        "generator": dispatch.GENERATOR,
        "persistent_session_runner": PERSISTENT_SESSION_RUNNER,
        "city_usd": dispatch._resolve_from_root(str(dict(city["city_usd"]).get("path") or "")),
        "city_scene_manifest": dispatch._resolve_from_root(str(dict(city["city_scene_manifest"]).get("path") or "")),
        "c1b_warm_start": dispatch._resolve_from_root(str(dict(runtime["c1b_checkpoint"]).get("path") or "")),
    }
    for label, path in required_paths.items():
        if not Path(path).is_file():
            raise PreflightError(f"required City preflight input is missing: {label}={path}")

    jobs: list[dict[str, Any]] = []
    for seed in all_seeds:
        role = "fresh_city_train" if seed in train_seeds else "fresh_city_development_no_gradient"
        for owner, cell in (("G0", "G0T1"), ("G1", "G1T1")):
            target_output = output_root / "realized_targets" / f"seed{seed}" / owner
            dispatch._reject_forbidden_path(target_output, "City target-generation output")
            jobs.append(
                {
                    "job_id": f"city_only_target_generation_seed{seed}_{owner.lower()}",
                    "layout_id": "RIVERMARK_CITY",
                    "layout_split_role": role,
                    "within_city_only": True,
                    "map_disjoint": False,
                    "base_seed": seed,
                    "geometry_owner": owner,
                    "scenario_cell_id": cell,
                    "runtime_overlay": "T1_F4_F5",
                    "target_manifest_pairing": f"{owner}T0={owner}T1 must reuse the generated target manifest exactly",
                    "target_output_dir": str(target_output),
                    "command": _live_command(owner=owner, seed=seed, output_dir=target_output, authorization=authorization),
                }
            )

    source_contract = {
        "authorization": dispatch._binding(dispatch.AUTHORIZATION),
        "live_target_generation_authorization": dispatch._binding(LIVE_AUTHORIZATION),
        "machine_contract": dispatch._binding(dispatch.MACHINE),
        "city_only_contract": dispatch._binding(dispatch.CONTRACT),
        "city_only_scale_review": dispatch._binding(dispatch.REVIEW),
        "city_usd": dispatch._binding(required_paths["city_usd"]),
        "city_scene_manifest": dispatch._binding(required_paths["city_scene_manifest"]),
        "generator": dispatch._binding(dispatch.GENERATOR),
        "persistent_session_runner": dispatch._binding(PERSISTENT_SESSION_RUNNER),
        "c1b_warm_start": dispatch._binding(required_paths["c1b_warm_start"]),
        "generator_configuration": dict(authorization["target_generation"]),
        "scene_asset_mutation_allowed": False,
        "f_drive_write_allowed": False,
    }
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "status": STATUS,
        "created_utc": _utc_now(),
        "claim_boundary": "CPU-only JobManifest/preflight construction only. No Isaac process, target generation, C3 rollout, training, RL, QD, validation, or blind result.",
        "isaac_started": False,
        "long_rollout_started": False,
        "source_contract": source_contract,
        "source_contract_sha256": dispatch._canonical(source_contract),
        "seed_partition": partition,
        "jobs": jobs,
        "first_live_job_id": "city_only_target_generation_seed2026079700_g0",
        "live_execution_order": [
            "create one persistent RIVERMARK_CITY stage and realize fresh G0 targets for seed 2026079700 in that stage",
            "keep the City stage alive while target artifacts receive CPU/source/split audit",
            "construct the seed-2026079700 C3 pilot dispatch and its CPU gates without closing the session",
            "run a same-session G0T1 discovery only after a separate source-bound authorization and long-budget preflight",
        ],
        "permissions": {
            "live_target_generation_after_long_budget_preflight": True,
            "collection_rollout": False,
            "c3_training": False,
            "c4": False,
            "c5": False,
            "validation64": False,
            "blind128": False,
        },
        "execution_boundary": {
            "scene": "RIVERMARK_CITY",
            "source_scene_asset_immutable": True,
            "within_city_only": True,
            "map_disjoint_claim": False,
            "cross_map_claim": False,
            "generalization_claim": False,
            "canonical_l0_reused": False,
            "v10_seed_2026079601_reused": False,
            "f6_return_weight": 0.0,
            "qd_score_weight": 0.0,
            "f9_actor_or_ranker_input": False,
            "persistent_city_scene_session_required": True,
            "target_generation_after_stage_creation_required": True,
        },
    }
    payload["payload_sha256"] = dispatch._payload_sha256(payload)
    output_root.mkdir(parents=True)
    _write(output_root / "city_only_target_generation_preflight.json", payload)
    _write(
        output_root / "city_only_target_generation_preflight_receipt.json",
        {
            "schema": "md_qd_swarm_t32_city_only_target_generation_preflight_receipt_v1",
            "created_utc": _utc_now(),
            "isaac_started": False,
            "long_rollout_started": False,
            "preflight": dispatch._binding(output_root / "city_only_target_generation_preflight.json"),
            "claim_boundary": "Receipt for CPU-only City target-generation preflight; no targets or rollouts were generated.",
        },
    )
    return payload


def validate(path: Path) -> dict[str, Any]:
    path = path.resolve()
    payload = dispatch._read(path)
    if payload.get("schema") != SCHEMA or payload.get("status") != STATUS:
        raise PreflightError("wrong City target-generation preflight schema or status")
    stored = str(payload.get("payload_sha256") or "")
    if stored != dispatch._payload_sha256({key: value for key, value in payload.items() if key != "payload_sha256"}):
        raise PreflightError("City target-generation preflight payload hash is stale")
    if payload.get("isaac_started") is not False or payload.get("long_rollout_started") is not False:
        raise PreflightError("CPU preflight incorrectly claims a live execution state")
    source_contract = dict(payload.get("source_contract") or {})
    expected = {
        "authorization": dispatch.AUTHORIZATION,
        "live_target_generation_authorization": LIVE_AUTHORIZATION,
        "machine_contract": dispatch.MACHINE,
        "city_only_contract": dispatch.CONTRACT,
        "city_only_scale_review": dispatch.REVIEW,
        "generator": dispatch.GENERATOR,
        "persistent_session_runner": PERSISTENT_SESSION_RUNNER,
    }
    for label, target in expected.items():
        if not dispatch._same(dict(source_contract.get(label) or {}), target):
            raise PreflightError(f"stale preflight source binding: {label}")
    for label in ("city_usd", "city_scene_manifest", "c1b_warm_start"):
        binding = dict(source_contract.get(label) or {})
        if not dispatch._same(binding, Path(str(binding.get("path") or ""))):
            raise PreflightError(f"stale preflight asset binding: {label}")
    jobs = [dict(job) for job in payload.get("jobs") or []]
    if len(jobs) != 40 or len({str(job.get("target_output_dir") or "") for job in jobs}) != 40:
        raise PreflightError("City preflight requires 40 isolated G0/G1 target-generation jobs")
    if {int(job.get("base_seed", -1)) for job in jobs} != set(range(2026079700, 2026079720)):
        raise PreflightError("City preflight fresh seed block is incorrect")
    for job in jobs:
        command = [str(value) for value in job.get("command") or []]
        if "--no-simulation-app" in command or "--target-ground-mode" not in command:
            raise PreflightError(f"City live target command is stale: {job.get('job_id')}")
        if command[command.index("--target-ground-mode") + 1] != "local_drivable_surface":
            raise PreflightError(f"City target-ground mode drift: {job.get('job_id')}")
        if job.get("layout_id") != "RIVERMARK_CITY" or job.get("map_disjoint") is not False:
            raise PreflightError(f"City layout claim drift: {job.get('job_id')}")
    boundary = dict(payload.get("execution_boundary") or {})
    if (
        boundary.get("persistent_city_scene_session_required") is not True
        or boundary.get("target_generation_after_stage_creation_required") is not True
    ):
        raise PreflightError("City target preflight does not require a retained live scene session")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    build_parser = subparsers.add_parser("build")
    build_parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    validate_parser = subparsers.add_parser("validate")
    validate_parser.add_argument("--preflight", type=Path, required=True)
    args = parser.parse_args()
    try:
        payload = build(args.output_root) if args.command == "build" else validate(args.preflight)
    except (PreflightError, dispatch.CityContractError) as exc:
        parser.error(str(exc))
    print(json.dumps({"schema": payload["schema"], "status": payload["status"], "job_count": len(payload["jobs"]), "payload_sha256": payload["payload_sha256"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
