"""Run a C2c actor-off overlay in up to four isolated visual-safe shards."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import run_t32_c2b_v2_actoroff_parallel as parent


ROOT = Path(__file__).resolve().parents[1]
parent.VALIDATOR = ROOT / "scripts" / "build_t32_c2c_actoroff_overlay.py"
parent.ROW_RUNNER = ROOT / "scripts" / "run_t32_c2c_actoroff_row.py"


def _arg(name: str) -> str | None:
    try:
        return sys.argv[sys.argv.index(name) + 1]
    except (ValueError, IndexError):
        return None


def main() -> int:
    overlay_value = _arg("--job-manifest")
    code = parent.main()
    if overlay_value:
        overlay = json.loads(Path(overlay_value).resolve().read_text(encoding="utf-8-sig"))
        output = Path(str(overlay["execution"]["output_root"])).resolve()
        source = output / "c2b_v2_actoroff_parallel_summary.json"
        if source.is_file():
            payload = json.loads(source.read_text(encoding="utf-8-sig"))
            payload["schema"] = "md_qd_swarm_t32_c2c_actoroff_parallel_summary_v1"
            payload["gate_status"] = "pass_c2c_actoroff_candidate_set_collection" if code == 0 else "fail_c2c_actoroff_candidate_set_collection"
            payload["c2c_study_role"] = "actoroff_candidate_set_construction_only"
            payload["forced_oracle_permission"] = False
            payload["training_permission"] = False
            (output / "c2c_actoroff_parallel_summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
