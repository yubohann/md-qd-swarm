"""Build/validate the immutable fresh G0 static JobManifest for C2c."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
PREREG = PLAN / "T32_C2C_VALUE_STUDY_PREREGISTRATION_2026-07-11.json"
PREREG_BUILDER = ROOT / "scripts" / "build_t32_c2c_value_study_preregistration.py"
BATCH_RUNNER = ROOT / "scripts" / "run_t32_plan02_selected_family_audit_batch.py"
HOST_PYTHON = Path.home() / "anaconda3" / "envs" / "env_isaaclab" / "python.exe"
ISAACLAB_BAT = Path(r"C:\Users\Administrator\IsaacLab\isaaclab.bat")
GEOMETRY = ROOT / "paper_notes" / "opening_aware_city_geometry_20260704_seed0108_liveartifact_v2"
SCHEMA = "md_qd_swarm_t32_c2c_g0_static_job_manifest_v1"
PROFILE = "v4_g0_generator_neutral_base_diag_f1_f2_f3_f4_f5_f6"
TAG = "t32_c2c_value_g0_static_train_innerdev9264_9269_20260711"
DEFAULT_OUTPUT_DIR = ROOT / "paper_notes" / TAG
DEFAULT_MANIFEST = DEFAULT_OUTPUT_DIR / "c2c_g0_static_job_manifest.json"


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


def _expected() -> dict[str, str]:
    stem = f"T32_g0_generator_neutral_base_{TAG}_openingaware_route_los"
    root = f"paper_notes/s4_s5_e10_target_density_{stem}"
    return {
        "target_manifest_root": root,
        "target_manifest_index": f"{root}/manifest_index.json",
        "batch_summary": f"paper_notes/plan02_selected_family_batch_{TAG}/batch_summary.json",
        "aggregate_gate": f"paper_notes/t32_target_manifest_plan02_selected_family_audit_{TAG}/gate_decision.json",
        "diversity_gate": f"paper_notes/t32_target_manifest_plan02_selected_family_diversity_{TAG}/gate_decision.json",
    }


def build(output: Path) -> dict[str, Any]:
    if output.exists() or (output.parent.exists() and any(output.parent.iterdir())):
        raise ValueError(f"refusing to reuse immutable C2c static directory: {output.parent}")
    for path in (PREREG, PREREG_BUILDER, BATCH_RUNNER, HOST_PYTHON, ISAACLAB_BAT):
        if not path.is_file():
            raise ValueError(f"required file missing: {path}")
    if not GEOMETRY.is_dir():
        raise ValueError(f"geometry directory missing: {GEOMETRY}")
    prereg = _read(PREREG)
    seeds = list(dict(prereg.get("seed_allocation") or {}).get("fresh_development_race") or []) + list(
        dict(prereg.get("seed_allocation") or {}).get("fresh_confirmation") or []
    )
    if seeds != [2026079264, 2026079265, 2026079266, 2026079267, 2026079268, 2026079269]:
        raise ValueError("C2c static seed block differs from preregistration")
    command = [
        str(HOST_PYTHON),
        str(BATCH_RUNNER),
        "--host-python", str(HOST_PYTHON),
        "--isaaclab-bat", str(ISAACLAB_BAT),
        "--opening-aware-geometry-dir", str(GEOMETRY),
        "--seeds", ",".join(str(seed) for seed in seeds),
        "--tag", TAG,
        "--family-stem-label", "g0_generator_neutral_base",
        "--selected-composite-profile", PROFILE,
        "--target-counts", "32",
        "--target-candidate-xy-step-m", "4.0",
        "--max-selection-attempts", "8",
        "--nearest-challenge-selection-pool-size", "6",
        "--nearest-challenge-selection-score-window", "0.12",
        "--min-diversity-layout-count", "4",
        "--max-diversity-pairwise-jaccard", "0.85",
        "--max-diversity-mean-jaccard", "0.60",
    ]
    payload: dict[str, Any] = {
        "schema": SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "study_id": TAG,
        "preregistration": {"path": str(PREREG.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha(PREREG)},
        "seeds": seeds,
        "scenario_cell_id": "G0T1",
        "geometry_owner_profile_id": PROFILE,
        "command": command,
        "bound_code": {
            "preregistration_builder_sha256": _sha(PREREG_BUILDER),
            "batch_runner_sha256": _sha(BATCH_RUNNER),
            "host_python_sha256": _sha(HOST_PYTHON),
            "isaaclab_bat_sha256": _sha(ISAACLAB_BAT),
        },
        "expected_artifacts": _expected(),
        "permissions": {"runtime": False, "training": False, "paper_main_table": False},
        "claim_boundary": "Fresh G0 target legality/static binding only; no profile selection or runtime headroom claim.",
    }
    payload["payload_sha256"] = _canonical_sha(payload)
    return payload


def validate(path: Path, *, require_outputs: bool) -> list[str]:
    errors: list[str] = []
    try:
        payload = _read(path)
    except Exception as exc:
        return [f"cannot read manifest: {exc}"]
    if payload.get("schema") != SCHEMA:
        errors.append("wrong schema")
    copy = dict(payload); declared = str(copy.pop("payload_sha256", ""))
    if declared != _canonical_sha(copy):
        errors.append("payload sha mismatch")
    prereg = dict(payload.get("preregistration") or {})
    if not PREREG.is_file() or prereg.get("sha256") != _sha(PREREG):
        errors.append("preregistration binding stale")
    code = dict(payload.get("bound_code") or {})
    for key, source in (
        ("preregistration_builder_sha256", PREREG_BUILDER),
        ("batch_runner_sha256", BATCH_RUNNER),
        ("host_python_sha256", HOST_PYTHON),
        ("isaaclab_bat_sha256", ISAACLAB_BAT),
    ):
        if not source.is_file() or code.get(key) != _sha(source):
            errors.append(f"stale binding: {key}")
    if require_outputs:
        for name, relative in dict(payload.get("expected_artifacts") or {}).items():
            artifact = ROOT / str(relative)
            if not artifact.exists():
                errors.append(f"missing output: {name}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p_build = sub.add_parser("build"); p_build.add_argument("--output", default=str(DEFAULT_MANIFEST))
    p_val = sub.add_parser("validate"); p_val.add_argument("--job-manifest", default=str(DEFAULT_MANIFEST)); p_val.add_argument("--require-outputs", action="store_true")
    args = parser.parse_args()
    if args.command == "build":
        output = Path(args.output).resolve(); payload = build(output)
        output.parent.mkdir(parents=True, exist_ok=False)
        output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"status": "pass_c2c_g0_static_job_manifest", "path": str(output), "payload_sha256": payload["payload_sha256"]}, sort_keys=True))
        return 0
    path = Path(args.job_manifest).resolve(); errors = validate(path, require_outputs=bool(args.require_outputs))
    print(json.dumps({"status": "pass" if not errors else "fail", "errors": errors, "path": str(path)}, sort_keys=True))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
