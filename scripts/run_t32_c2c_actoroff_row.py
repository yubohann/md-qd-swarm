"""Execute one C2c actor-off row using the proven C2b visual-safe shell.

The inherited executor still writes its immutable C2b-v2 compatibility files;
this wrapper adds explicitly named C2c aliases so downstream studies cannot
mistake actor-off construction for a C2b oracle result.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import run_t32_c2b_v2_actoroff_row as parent


ROOT = Path(__file__).resolve().parents[1]
parent.VALIDATOR = ROOT / "scripts" / "build_t32_c2c_actoroff_overlay.py"


def _arg(name: str) -> str | None:
    try:
        return sys.argv[sys.argv.index(name) + 1]
    except (ValueError, IndexError):
        return None


def _alias(output: Path, source_name: str, target_name: str, schema: str) -> None:
    source = output / source_name
    if not source.is_file():
        return
    payload = json.loads(source.read_text(encoding="utf-8-sig"))
    payload["schema"] = schema
    payload["c2c_study_role"] = "actoroff_candidate_set_construction_only"
    payload["inherited_visual_safe_executor_artifact"] = source_name
    payload["forced_oracle_permission"] = False
    payload["training_permission"] = False
    (output / target_name).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    code = parent.main()
    output_value = _arg("--output-dir")
    if output_value:
        output = Path(output_value).resolve()
        _alias(output, "c2b_v2_actoroff_row_plan.json", "c2c_actoroff_row_plan.json", "md_qd_swarm_t32_c2c_actoroff_row_plan_v1")
        _alias(output, "c2b_v2_actoroff_row_result.json", "c2c_actoroff_row_result.json", "md_qd_swarm_t32_c2c_actoroff_row_result_v1")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
