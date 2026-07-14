"""Build/validate the immutable fresh G0 static JobManifest for C2d."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
PREREG = PLAN / "T32_C2D_RACING_ORACLE_PREREGISTRATION_V2_2026-07-11.json"
PREREG_BUILDER = ROOT / "scripts/build_t32_c2d_racing_oracle_preregistration.py"
BATCH_RUNNER = ROOT / "scripts/run_t32_plan02_selected_family_audit_batch.py"
HOST_PYTHON = Path.home() / "anaconda3/envs/env_isaaclab/python.exe"
ISAACLAB_BAT = Path(r"C:\Users\Administrator\IsaacLab\isaaclab.bat")
GEOMETRY = ROOT / "paper_notes/opening_aware_city_geometry_20260704_seed0108_liveartifact_v2"
PROFILE = "v4_g0_generator_neutral_base_diag_f1_f2_f3_f4_f5_f6"
TAG = "t32_c2d_racing_oracle_v2_g0_static_train_innerdev9241_9247_20260711"
OUTPUT_DIR = ROOT / "paper_notes" / TAG
OUTPUT = OUTPUT_DIR / "c2d_g0_static_job_manifest.json"
SCHEMA = "md_qd_swarm_t32_c2d_g0_static_job_manifest_v1"


def read(path: Path) -> dict[str, Any]: return json.loads(path.read_text(encoding="utf-8-sig"))
def sha(path: Path) -> str: return hashlib.sha256(path.read_bytes()).hexdigest()
def canonical(value: Any) -> str: return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


def expected() -> dict[str, str]:
    stem = f"T32_g0_generator_neutral_base_{TAG}_openingaware_route_los"
    root = f"paper_notes/s4_s5_e10_target_density_{stem}"
    return {
        "target_manifest_root": root,
        "target_manifest_index": f"{root}/manifest_index.json",
        "batch_summary": f"paper_notes/plan02_selected_family_batch_{TAG}/batch_summary.json",
        "aggregate_gate": f"paper_notes/t32_target_manifest_plan02_selected_family_audit_{TAG}/gate_decision.json",
        "diversity_gate": f"paper_notes/t32_target_manifest_plan02_selected_family_diversity_{TAG}/gate_decision.json",
    }


def build() -> dict[str, Any]:
    for path in (PREREG, PREREG_BUILDER, BATCH_RUNNER, HOST_PYTHON, ISAACLAB_BAT):
        if not path.is_file(): raise ValueError(f"required file missing: {path}")
    if not GEOMETRY.is_dir(): raise ValueError("geometry directory missing")
    prereg = read(PREREG)
    seeds = list(prereg["seed_allocation"]["fresh_c2d_confirmation"])
    if seeds != [2026079241, 2026079242, 2026079245, 2026079247]: raise ValueError("C2d static seed block mismatch")
    command = [
        str(HOST_PYTHON), str(BATCH_RUNNER),
        "--host-python", str(HOST_PYTHON), "--isaaclab-bat", str(ISAACLAB_BAT),
        "--opening-aware-geometry-dir", str(GEOMETRY), "--seeds", ",".join(str(seed) for seed in seeds),
        "--tag", TAG, "--family-stem-label", "g0_generator_neutral_base", "--selected-composite-profile", PROFILE,
        "--target-counts", "32", "--target-candidate-xy-step-m", "4.0", "--max-selection-attempts", "8",
        "--nearest-challenge-selection-pool-size", "6", "--nearest-challenge-selection-score-window", "0.12",
        "--min-diversity-layout-count", "4", "--max-diversity-pairwise-jaccard", "0.85", "--max-diversity-mean-jaccard", "0.60",
    ]
    payload = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "study_id": TAG,
        "preregistration": {"path": str(PREREG.relative_to(ROOT)).replace("\\", "/"), "sha256": sha(PREREG), "payload_sha256": prereg["payload_sha256"]},
        "seeds": seeds,
        "scenario_cell_id": "G0T1",
        "geometry_owner_profile_id": PROFILE,
        "command": command,
        "bound_code": {"preregistration_builder_sha256": sha(PREREG_BUILDER), "batch_runner_sha256": sha(BATCH_RUNNER), "host_python_sha256": sha(HOST_PYTHON), "isaaclab_bat_sha256": sha(ISAACLAB_BAT)},
        "expected_artifacts": expected(),
        "permissions": {"runtime": False, "training": False, "paper_main_table": False},
        "claim_boundary": "Fresh C2d G0 target legality/static binding only; no runtime or headroom claim.",
    }
    payload["payload_sha256"] = canonical(payload)
    return payload


def validate(path: Path, require_outputs: bool) -> list[str]:
    errors: list[str] = []
    try: payload = read(path)
    except Exception as exc: return [str(exc)]
    if payload.get("schema") != SCHEMA: errors.append("wrong schema")
    copy = dict(payload); stored = str(copy.pop("payload_sha256", ""))
    if stored != canonical(copy): errors.append("payload sha mismatch")
    if dict(payload.get("preregistration") or {}).get("sha256") != sha(PREREG): errors.append("stale preregistration")
    if require_outputs:
        for name, relative in dict(payload.get("expected_artifacts") or {}).items():
            if not (ROOT / relative).exists(): errors.append(f"missing output: {name}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__); sub = parser.add_subparsers(dest="command", required=True)
    build_parser = sub.add_parser("build"); build_parser.add_argument("--output", default=str(OUTPUT))
    validate_parser = sub.add_parser("validate"); validate_parser.add_argument("--job-manifest", default=str(OUTPUT)); validate_parser.add_argument("--require-outputs", action="store_true")
    args = parser.parse_args()
    if args.command == "build":
        output = Path(args.output).resolve()
        if output.exists() or (output.parent.exists() and any(output.parent.iterdir())): raise SystemExit("refusing to reuse C2d static directory")
        payload = build(); output.parent.mkdir(parents=True, exist_ok=False); output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"status": "pass_c2d_g0_static_job_manifest", "path": str(output), "payload_sha256": payload["payload_sha256"]}, sort_keys=True)); return 0
    errors = validate(Path(args.job_manifest).resolve(), bool(args.require_outputs)); print(json.dumps({"status": "pass" if not errors else "fail", "errors": errors}, sort_keys=True)); return 0 if not errors else 1


if __name__ == "__main__": raise SystemExit(main())
