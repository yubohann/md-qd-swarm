"""Four-way C2b-v2 forced-slate executor using the validated v2 manifest."""

from __future__ import annotations

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_t32_c2b_slate_oracle_parallel as parent  # noqa: E402


def main() -> int:
    parent.BUILDER = ROOT / "scripts" / "build_t32_c2b_v2_slate_job_manifest.py"
    parent.RUNNER = ROOT / "scripts" / "run_t32_c2b_v2_slate_oracle_live.py"
    parent.__file__ = str(Path(__file__).resolve())
    return int(parent.main())


if __name__ == "__main__":
    raise SystemExit(main())
