"""Archive non-main historical experiment scripts outside md_qd_swarm.

The classifier is intentionally narrow. It only selects known obsolete S4/S5,
patch, MPE, and standalone QD experiment families that have no reference in
the active authority documents. T32, layout-family, SAREnv, MARVEL/DARE, and
current shared utilities are retained. ``--execute`` moves the reviewed set
and creates a zip plus a hash ledger outside the project tree.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
PLAN = ROOT / "T32_SPLIT_PLANS_2026-07-07"
ARCHIVE_PARENT = ROOT.parents[2] / "legacy_archives"
ARCHIVE_ROOT = ARCHIVE_PARENT / "md_qd_swarm_scripts_legacy_20260712"
DEFAULT_REPORT = PLAN / "T32_LEGACY_SCRIPT_ARCHIVE_PLAN_2026-07-12.json"

LEGACY_RE = re.compile(
    r"^(?:"
    r"(?:audit|build|check|debug|diagnose|generate|launch|plan|plot|record|summarize|train)_patch\d+"
    r"|run_patch\d+"
    r"|(?:audit|debug|diagnose|run|train)_s4_s5_(?!e8g_live_cf2x_city_policy_smoke)"
    r"|(?:run|train|build|collect|export)_mpe_"
    r"|(?:run|train)_vmas_"
    r"|(?:run|train)_qdax_"
    r"|run_(?:pymoo|pyribs|mdqd|adaptive_portfolio|portfolio|official_outer|inner_rl|isaaclab_eval|isaacsim_inference|isaacsim_dynamic|isaacsim_scene|ablation_matrix|config_variant_matrix|paper_experiment_suite|parallel_gpu_train)"
    r"|(?:build|train)_(?:cf2x_tracker|learned_descriptor|surrogate_ensemble)"
    r"|(?:capture|open|export)_high_fidelity_"
    r"|probe_(?:gt_hsfp|s4_s5)"
    r"|harden_official_scene_rule_metadata_patch"
    r"|extract_patch\d+"
    r")",
    re.IGNORECASE,
)
ALWAYS_KEEP = {
    "run_s4_s5_e8g_live_cf2x_city_policy_smoke.py",
    "s4_s5_city_rescue_sensor_mounts.py",
    "generate_s4_s5_city_target_density_manifolds.py",
    "build_high_fidelity_search_rescue_scenes.py",
}
ACTIVE_AUTHORITY_FILES = (
    PLAN / "CURRENT_STATUS.json",
    PLAN / "T32_MACHINE_CONTRACT_2026-07-11.json",
    PLAN / "T32_BEHAVIOR_PRESSURE_CONTRACT_2026-07-11.json",
    PLAN / "T32_LAYOUT_SPLIT_AND_BUDGET_CONTRACT_2026-07-12.json",
    PLAN / "00_INDEX_AND_GLOBAL_RULES_2026-07-07.md",
    PLAN / "03_RL_RECOVERY_AND_AUTHORITY_PLAN_2026-07-07.md",
    PLAN / "09_QD_RL_CLOSURE_AND_CAUSALITY_PLAN_2026-07-09.md",
    PLAN / "16_RESEARCH_DIRECTION_AND_DECISION_TREE_2026-07-11.md",
    PLAN / "18_RIVERMARK_LAYOUT_FAMILY_AND_C3_DEVELOPMENT_2026-07-12.md",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent) as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True) + "\n")
        temporary = Path(stream.name)
    temporary.replace(path)


def _active_authority_text() -> str:
    pieces = []
    for path in ACTIVE_AUTHORITY_FILES:
        if path.is_file():
            pieces.append(path.read_text(encoding="utf-8-sig"))
    return "\n".join(pieces)


def _candidate_paths() -> tuple[list[Path], list[dict[str, str]]]:
    authority_text = _active_authority_text()
    candidates: list[Path] = []
    protected: list[dict[str, str]] = []
    for path in sorted(SCRIPTS.iterdir()):
        if not path.is_file() or path.name in ALWAYS_KEEP or not LEGACY_RE.match(path.stem):
            continue
        if path.name in authority_text or f"scripts/{path.name}" in authority_text:
            protected.append({"path": path.name, "reason": "referenced_by_active_authority"})
            continue
        candidates.append(path)
    return candidates, protected


def _archive(candidates: list[Path]) -> list[dict[str, str]]:
    if ARCHIVE_ROOT.exists():
        raise RuntimeError(f"archive destination already exists: {ARCHIVE_ROOT}")
    if not candidates:
        raise RuntimeError("archive candidate set is empty")
    if not ARCHIVE_PARENT.resolve().is_relative_to(ROOT.parents[2].resolve()):
        raise RuntimeError("archive destination escaped the approved IsaacLab parent")
    archived: list[dict[str, str]] = []
    ARCHIVE_ROOT.mkdir(parents=True, exist_ok=False)
    for source in candidates:
        destination = ARCHIVE_ROOT / source.name
        digest = _sha256(source)
        shutil.move(str(source), str(destination))
        if _sha256(destination) != digest:
            raise RuntimeError(f"hash mismatch after move: {source.name}")
        archived.append({"source": str(source), "archive": str(destination), "sha256": digest})
    zip_path = shutil.make_archive(str(ARCHIVE_ROOT), "zip", root_dir=ARCHIVE_ROOT)
    return [{**row, "zip": zip_path} for row in archived]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    candidates, protected = _candidate_paths()
    payload: dict[str, Any] = {
        "schema": "md_qd_swarm_t32_legacy_script_archive_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "narrow legacy script families outside current T32 main experiment",
        "source_scripts_dir": str(SCRIPTS),
        "archive_root": str(ARCHIVE_ROOT),
        "execute_requested": bool(args.execute),
        "candidate_count": len(candidates),
        "candidates": [{"path": path.name, "sha256": _sha256(path)} for path in candidates],
        "protected_count": len(protected),
        "protected": protected,
        "gate_status": "dry_run_ready" if not args.execute else "archive_pending",
    }
    if args.execute:
        archived = _archive(candidates)
        payload["archived"] = archived
        payload["gate_status"] = "pass_legacy_scripts_archived_outside_project"
    _write(args.report.resolve(), payload)
    print(json.dumps({
        "gate_status": payload["gate_status"],
        "candidate_count": len(candidates),
        "protected_count": len(protected),
        "archive_root": str(ARCHIVE_ROOT),
        "report": str(args.report.resolve()),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
