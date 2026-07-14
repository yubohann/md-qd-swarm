"""Resume one frozen C2d U220 row with the versioned visual-guard repair shell."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys

import run_t32_c2c_value_race_live as parent


ROOT = Path(__file__).resolve().parents[1]
VALIDATOR = ROOT / "scripts" / "build_t32_c2d_race_manifest.py"
REPAIR_RUNTIME = ROOT / "scripts" / "run_t32_c2d_visual_guard_repair_external_contact_live.py"
REPAIR_RUNTIME_SHA256 = "3080234db918eececaa9f792d7cedf7bcb084605bc1e36209140d3e2765d26ab"
VISUAL_PARENT = ROOT / "scripts" / "generated" / "run_s4_s5_e8g_live_cf2x_city_policy_visual_safe_v3.py"
VISUAL_PARENT_SHA256 = "210f8a88957fab371d47cdd6cd11708c31bf579040980e8e72412761076ea933"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _arg(name: str) -> str | None:
    try:
        return sys.argv[sys.argv.index(name) + 1]
    except (ValueError, IndexError):
        return None


def main() -> int:
    if _sha(REPAIR_RUNTIME) != REPAIR_RUNTIME_SHA256:
        raise RuntimeError("C2d visual-repair runtime hash changed")
    if _sha(VISUAL_PARENT) != VISUAL_PARENT_SHA256:
        raise RuntimeError("C2d visual-safe v3 parent hash changed")
    manifest_value = _arg("--job-manifest")
    if not manifest_value:
        raise RuntimeError("--job-manifest is required")
    manifest_path = Path(manifest_value).resolve()
    original_read = parent._read

    def repair_read(path: Path):
        payload = original_read(path)
        if Path(path).resolve() == manifest_path:
            payload = copy.deepcopy(payload)
            for job in payload.get("jobs") or []:
                command = list((job.get("episode_input") or {}).get("command") or [])
                if len(command) < 2:
                    raise RuntimeError("frozen C2d episode command is incomplete")
                command[1] = str(REPAIR_RUNTIME)
                job["episode_input"]["command"] = command
        return payload

    parent._read = repair_read
    parent.VALIDATOR = VALIDATOR
    code = int(parent.main())
    output_value = _arg("--output-dir")
    if output_value:
        output = Path(output_value).resolve()
        repair_binding = {
            "scope": "execution_only_visual_guard_state_acceptance_fix",
            "runtime": {"path": str(REPAIR_RUNTIME), "sha256": _sha(REPAIR_RUNTIME)},
            "visual_parent": {"path": str(VISUAL_PARENT), "sha256": _sha(VISUAL_PARENT)},
            "visual_clearance_m": 0.75,
            "visual_guard_buffer_m": 0.02,
            "scientific_manifest_unchanged": True,
            "candidate_seed_horizon_unchanged": True,
        }
        for name, schema in (
            ("c2c_value_race_live_plan.json", None),
            ("c2c_value_race_live_result.json", "md_qd_swarm_t32_c2c_value_race_live_result_v1"),
        ):
            path = output / name
            if path.is_file():
                payload = json.loads(path.read_text(encoding="utf-8-sig"))
                payload["execution_repair"] = repair_binding
                if schema:
                    payload["schema"] = schema
                path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        source = output / "c2c_value_race_live_result.json"
        if source.is_file():
            payload = json.loads(source.read_text(encoding="utf-8-sig"))
            payload["schema"] = "md_qd_swarm_t32_c2d_race_live_result_v1"
            payload["study_role"] = "c2d_u220_forced_action_screen_only"
            payload["u440_permission"] = False
            payload["training_permission"] = False
            (output / "c2d_race_live_result.json").write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
