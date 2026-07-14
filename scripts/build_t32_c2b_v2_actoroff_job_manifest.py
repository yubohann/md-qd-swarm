"""Build/validate the C2b-v2 overlay for a validated actor-off JobManifest.

The legacy actor-off manifest remains the source of scientific parameters.
This overlay changes only the shared execution shell: the preregistered
external-collider safety predicate and visual-safe runner.  Validation always
re-validates the base manifest and every bound artifact hash.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
BASE_VALIDATOR = ROOT / "scripts" / "build_t32_actoroff_micro_job_manifest.py"
PREREG = ROOT / "T32_SPLIT_PLANS_2026-07-07" / "T32_C2B_V2_PREREGISTRATION_2026-07-11.json"
C2D_V2_PREREG = ROOT / "T32_SPLIT_PLANS_2026-07-07" / "T32_C2D_RACING_ORACLE_PREREGISTRATION_V2_2026-07-11.json"
ALLOWED_STUDY_PREREGS = {PREREG.resolve(), C2D_V2_PREREG.resolve()}
VISUAL_CONTRACT = ROOT / "T32_SPLIT_PLANS_2026-07-07" / "T32_VISUAL_INTEGRITY_CONTRACT_2026-07-11.json"
RUNTIME_RUNNER = ROOT / "scripts" / "run_t32_c2b_v2_external_contact_live.py"
REPAIR_RUNTIME_RUNNER = ROOT / "scripts" / "run_t32_c2d_visual_guard_repair_external_contact_live.py"
ROW_RUNNER = ROOT / "scripts" / "run_t32_c2b_v2_actoroff_row.py"
PARALLEL_RUNNER = ROOT / "scripts" / "run_t32_c2b_v2_actoroff_parallel.py"
VISUAL_AUDITOR = ROOT / "scripts" / "audit_t32_visual_integrity.py"
VISUAL_PARENT = ROOT / "scripts" / "generated" / "run_s4_s5_e8g_live_cf2x_city_policy_visual_safe_v1.py"
REPAIR_VISUAL_PARENT = ROOT / "scripts" / "generated" / "run_s4_s5_e8g_live_cf2x_city_policy_visual_safe_v3.py"
ALLOWED_RUNTIME_RUNNERS = {RUNTIME_RUNNER.resolve(), REPAIR_RUNTIME_RUNNER.resolve()}
ALLOWED_VISUAL_PARENTS = {VISUAL_PARENT.resolve(), REPAIR_VISUAL_PARENT.resolve()}
FROZEN_E8G = ROOT / "scripts" / "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py"
FROZEN_E8G_SHA256 = "c0c2bc5b5fa2eb9e7a44cc326c47a89ea44c288025f46a962b2958c251509dd5"
SCHEMA = "md_qd_swarm_t32_c2b_v2_actoroff_overlay_job_v1"
STATUS = "ready_preregistered_c2b_v2_actoroff_external_contact_visual_safe"


class ContractError(ValueError):
    pass


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ContractError(f"JSON root must be an object: {path}")
    return value


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


def validate_base(path: Path) -> dict[str, Any]:
    result = subprocess.run(
        [sys.executable, str(BASE_VALIDATOR), "validate", "--job-manifest", str(path)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=180,
    )
    if result.returncode:
        raise ContractError("base actor-off JobManifest failed validation: " + result.stderr.strip())
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise ContractError(f"base validator emitted invalid JSON: {exc}") from exc


def validate_static_audit(path: Path, base: dict[str, Any]) -> dict[str, Any]:
    artifact = read(path)
    if str(artifact.get("gate_status")) != "pass":
        raise ContractError("fresh static batch did not pass")
    if str(artifact.get("aggregate_gate_status")) != "pass_selected_family_static_audits":
        raise ContractError("fresh aggregate static gate did not pass")
    if [int(value) for value in artifact.get("seeds") or []] != [
        int(value) for value in base["train_side"]["seeds"]
    ]:
        raise ContractError("fresh static audit seeds differ from the base actor-off manifest")
    if str(artifact.get("manifest_index")) != str(
        Path(base["target_manifest"]["index_path"]).resolve().relative_to(ROOT).as_posix()
    ):
        raise ContractError("fresh static audit does not bind the base target manifest")
    if int(artifact.get("seed_count", 0)) != 4:
        raise ContractError("C2b-v2 micro requires exactly four fresh seeds per scenario")
    return artifact


def scenario_for(base: dict[str, Any]) -> str:
    combination = str(base.get("combination", {}).get("id", ""))
    mapping = {"rl_hypothesis": "G0T1", "hybrid_hypothesis": "G1T1"}
    if combination not in mapping:
        raise ContractError(f"C2b-v2 actor-off does not allow combination {combination!r}")
    return mapping[combination]


def study_seed_block(prereg: dict[str, Any]) -> list[int]:
    schema = str(prereg.get("schema", ""))
    if schema == "md_qd_swarm_t32_c2b_v2_preregistration_v1":
        values = prereg.get("base_seed_block") or []
    elif schema == "md_qd_swarm_t32_c2d_racing_oracle_preregistration_v2":
        values = (prereg.get("seed_allocation") or {}).get("fresh_c2d_confirmation") or []
    else:
        raise ContractError(f"unsupported study preregistration schema {schema!r}")
    return [int(value) for value in values]


def validate_study_preregistration(path: Path, base: dict[str, Any]) -> dict[str, Any]:
    resolved = path.resolve()
    if resolved not in ALLOWED_STUDY_PREREGS:
        raise ContractError(f"study preregistration is not allowlisted: {resolved}")
    prereg = read(resolved)
    if [int(value) for value in base["train_side"]["seeds"]] != study_seed_block(prereg):
        raise ContractError("base manifest seeds differ from the study preregistration")
    scenario = scenario_for(base)
    if str(prereg.get("schema")) == "md_qd_swarm_t32_c2d_racing_oracle_preregistration_v2":
        if str(prereg.get("scenario_cell_id")) != scenario:
            raise ContractError("C2d scenario cell differs from the base manifest")
        if str(prereg.get("combination_id")) != str(base["combination"]["id"]):
            raise ContractError("C2d combination differs from the base manifest")
        permissions = dict(prereg.get("permissions") or {})
        if permissions.get("actoroff_candidate_set_collection") is not True:
            raise ContractError("C2d preregistration does not permit actor-off collection")
    else:
        cell = dict(prereg.get("scenario_cells", {}).get(scenario) or {})
        if str(cell.get("combination_id")) != str(base["combination"]["id"]):
            raise ContractError("scenario/combination binding differs from the preregistration")
    return prereg


def build(
    base_path: Path,
    static_path: Path,
    output_root: Path,
    study_prereg_path: Path = PREREG,
    runtime_runner_path: Path = RUNTIME_RUNNER,
    visual_parent_path: Path = VISUAL_PARENT,
) -> dict[str, Any]:
    base_path = base_path.resolve()
    static_path = static_path.resolve()
    base = validate_base(base_path)
    static = validate_static_audit(static_path, base)
    shell_prereg = read(PREREG)
    study_prereg_path = study_prereg_path.resolve()
    prereg = validate_study_preregistration(study_prereg_path, base)
    runtime_runner_path = runtime_runner_path.resolve()
    visual_parent_path = visual_parent_path.resolve()
    if runtime_runner_path not in ALLOWED_RUNTIME_RUNNERS:
        raise ContractError(f"runtime runner is not allowlisted: {runtime_runner_path}")
    if visual_parent_path not in ALLOWED_VISUAL_PARENTS:
        raise ContractError(f"visual parent is not allowlisted: {visual_parent_path}")
    repair_pair = (
        runtime_runner_path == REPAIR_RUNTIME_RUNNER.resolve()
        and visual_parent_path == REPAIR_VISUAL_PARENT.resolve()
    )
    legacy_pair = (
        runtime_runner_path == RUNTIME_RUNNER.resolve()
        and visual_parent_path == VISUAL_PARENT.resolve()
    )
    if not (repair_pair or legacy_pair):
        raise ContractError("runtime runner and visual parent must use a matched allowlisted pair")
    scenario = scenario_for(base)
    if _sha := sha(FROZEN_E8G):
        if _sha != FROZEN_E8G_SHA256:
            raise ContractError("frozen E8g runner changed")
    payload = {
        "schema": SCHEMA,
        "status": STATUS,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        # The C2b-v2 preregistration owns the method-neutral visual/contact
        # execution shell, but the base JobManifest owns the scientific study.
        # Keeping the old C2b study id here silently mislabels later, separately
        # preregistered studies (for example C2d) that reuse this shell.
        "study_id": str(base["study_id"]),
        "execution_shell_authority_study_id": str(shell_prereg["study_id"]),
        "scenario_cell_id": scenario,
        "base_actoroff_job_manifest": {
            "path": str(base_path),
            "sha256": sha(base_path),
            "payload_sha256": str(base["payload_sha256"]),
        },
        "fresh_static_eligibility": {
            "path": str(static_path),
            "sha256": sha(static_path),
            "gate_status": str(static["gate_status"]),
            "aggregate_gate_status": str(static["aggregate_gate_status"]),
        },
        "contracts": {
            "c2b_v2_preregistration": {"path": str(PREREG), "sha256": sha(PREREG)},
            "study_preregistration": {
                "path": str(study_prereg_path),
                "sha256": sha(study_prereg_path),
                "schema": str(prereg.get("schema", "")),
            },
            "visual_integrity": {"path": str(VISUAL_CONTRACT), "sha256": sha(VISUAL_CONTRACT)},
        },
        "runtime": {
            "isaac_python": dict(base["runtime"]["isaac_python"]),
            "c2b_v2_runner": {"path": str(runtime_runner_path), "sha256": sha(runtime_runner_path)},
            "row_runner": {"path": str(ROW_RUNNER), "sha256": sha(ROW_RUNNER)},
            "parallel_runner": {"path": str(PARALLEL_RUNNER), "sha256": sha(PARALLEL_RUNNER)},
            "visual_auditor": {"path": str(VISUAL_AUDITOR), "sha256": sha(VISUAL_AUDITOR)},
            "visual_safe_parent": {"path": str(visual_parent_path), "sha256": sha(visual_parent_path)},
            "frozen_e8g_reference": {"path": str(FROZEN_E8G), "sha256": sha(FROZEN_E8G)},
        },
        "execution": {
            "output_root": str(output_root.resolve()),
            "parallel_shards": 4,
            "maximum_retries_per_row": 1,
        },
        "permissions": {
            "actoroff_collection": True,
            "forced_oracle": False,
            "training": False,
            "validation64": False,
            "blind128": False,
        },
        "claim_boundary": [
            "The base JobManifest remains the sole scientific-parameter source.",
            "This overlay changes only the method-neutral external-contact and visual safety shell.",
            "A completed actor-off collection grants no forced-oracle or training permission.",
        ],
    }
    unhashed = dict(payload)
    payload["payload_sha256"] = canonical(unhashed)
    return validate(payload)


def validate(job: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if job.get("schema") != SCHEMA:
        errors.append("wrong schema")
    if job.get("status") != STATUS:
        errors.append("wrong status")
    unhashed = dict(job)
    stored = str(unhashed.pop("payload_sha256", ""))
    if stored != canonical(unhashed):
        errors.append("payload_sha256 mismatch")
    try:
        base_binding = dict(job["base_actoroff_job_manifest"])
        base_path = Path(str(base_binding["path"])).resolve()
        if sha(base_path) != str(base_binding["sha256"]):
            errors.append("base JobManifest file hash mismatch")
        base = validate_base(base_path)
        if str(base["payload_sha256"]) != str(base_binding["payload_sha256"]):
            errors.append("base JobManifest payload hash mismatch")
        if scenario_for(base) != str(job.get("scenario_cell_id")):
            errors.append("scenario cell mismatch")
        static_binding = dict(job["fresh_static_eligibility"])
        static_path = Path(str(static_binding["path"])).resolve()
        if sha(static_path) != str(static_binding["sha256"]):
            errors.append("fresh static artifact hash mismatch")
        validate_static_audit(static_path, base)
        study_binding = dict(job.get("contracts", {}).get("study_preregistration") or {})
        if study_binding:
            study_path = Path(str(study_binding["path"])).resolve()
            if study_path not in ALLOWED_STUDY_PREREGS:
                errors.append("study preregistration path is not allowlisted")
            elif sha(study_path) != str(study_binding["sha256"]):
                errors.append("study preregistration hash mismatch")
            else:
                validate_study_preregistration(study_path, base)
        else:
            # Backward compatibility for already-created C2b-v2 overlays.
            validate_study_preregistration(PREREG, base)
    except (KeyError, OSError, ValueError, ContractError) as exc:
        errors.append(str(exc))

    expected_files = {
        "contracts.c2b_v2_preregistration": PREREG,
        "contracts.visual_integrity": VISUAL_CONTRACT,
        "runtime.row_runner": ROW_RUNNER,
        "runtime.parallel_runner": PARALLEL_RUNNER,
        "runtime.visual_auditor": VISUAL_AUDITOR,
        "runtime.frozen_e8g_reference": FROZEN_E8G,
    }
    for label, expected in expected_files.items():
        first, second = label.split(".")
        try:
            binding = dict(job[first][second])
            if Path(str(binding["path"])).resolve() != expected.resolve():
                errors.append(f"{label} path mismatch")
            elif sha(expected) != str(binding["sha256"]):
                errors.append(f"{label} hash mismatch")
        except (KeyError, OSError, ValueError) as exc:
            errors.append(f"{label}: {exc}")
    try:
        runtime_binding = dict(job["runtime"]["c2b_v2_runner"])
        visual_binding = dict(job["runtime"]["visual_safe_parent"])
        runtime_path = Path(str(runtime_binding["path"])).resolve()
        visual_path = Path(str(visual_binding["path"])).resolve()
        if runtime_path not in ALLOWED_RUNTIME_RUNNERS:
            errors.append("runtime.c2b_v2_runner path is not allowlisted")
        elif sha(runtime_path) != str(runtime_binding["sha256"]):
            errors.append("runtime.c2b_v2_runner hash mismatch")
        if visual_path not in ALLOWED_VISUAL_PARENTS:
            errors.append("runtime.visual_safe_parent path is not allowlisted")
        elif sha(visual_path) != str(visual_binding["sha256"]):
            errors.append("runtime.visual_safe_parent hash mismatch")
        if (runtime_path, visual_path) not in {
            (RUNTIME_RUNNER.resolve(), VISUAL_PARENT.resolve()),
            (REPAIR_RUNTIME_RUNNER.resolve(), REPAIR_VISUAL_PARENT.resolve()),
        }:
            errors.append("runtime runner and visual parent are not a matched allowlisted pair")
    except (KeyError, OSError, ValueError) as exc:
        errors.append(f"dynamic visual runtime binding: {exc}")
    permissions = dict(job.get("permissions") or {})
    if permissions != {
        "actoroff_collection": True,
        "forced_oracle": False,
        "training": False,
        "validation64": False,
        "blind128": False,
    }:
        errors.append("permission boundary mismatch")
    if int(job.get("execution", {}).get("parallel_shards", 0)) != 4:
        errors.append("parallel_shards must equal four")
    if errors:
        raise ContractError("invalid C2b-v2 actor-off overlay: " + "; ".join(errors))
    return job


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--base-job-manifest", required=True)
    b.add_argument("--fresh-static-audit", required=True)
    b.add_argument("--output-root", required=True)
    b.add_argument("--output", required=True)
    b.add_argument("--study-preregistration", default=str(PREREG))
    b.add_argument("--runtime-runner", default=str(RUNTIME_RUNNER))
    b.add_argument("--visual-parent", default=str(VISUAL_PARENT))
    v = sub.add_parser("validate")
    v.add_argument("--job-manifest", required=True)
    v.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "build":
            payload = build(
                Path(args.base_job_manifest),
                Path(args.fresh_static_audit),
                Path(args.output_root),
                Path(args.study_preregistration),
                Path(args.runtime_runner),
                Path(args.visual_parent),
            )
            output = Path(args.output).resolve()
            _write = json.dumps(payload, indent=2, sort_keys=True) + "\n"
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(_write, encoding="utf-8")
            print(json.dumps({"status": "written", "job_manifest": str(output), "payload_sha256": payload["payload_sha256"]}))
            return 0
        payload = validate(read(Path(args.job_manifest).resolve()))
        if not args.quiet:
            print(json.dumps(payload, sort_keys=True, separators=(",", ":")))
        return 0
    except (ContractError, OSError, ValueError, KeyError) as exc:
        print(f"[c2b-v2-actoroff-overlay] ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
