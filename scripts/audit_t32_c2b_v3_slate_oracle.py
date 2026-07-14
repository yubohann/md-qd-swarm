"""Audit the C2b-v3 visual-buffer execution amendment under frozen thresholds."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import audit_t32_c2b_slate_oracle as parent  # noqa: E402


def main() -> int:
    parent.BUILDER = ROOT / "scripts" / "build_t32_c2b_v3_slate_job_manifest.py"
    parent.LIVE_RUNNER = ROOT / "scripts" / "run_t32_c2b_v3_slate_oracle_live.py"
    parent.PARALLEL_RUNNER = ROOT / "scripts" / "run_t32_c2b_v3_slate_oracle_parallel.py"
    parent.MANIFEST_SCHEMA = "md_qd_swarm_t32_c2b_v3_slate_job_manifest_v1"
    return int(parent.main())


if __name__ == "__main__":
    raise SystemExit(main())
