"""C2b-v3 live forced-slate wrapper for the visual-buffer execution amendment."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import run_t32_c2b_v2_slate_oracle_live as parent  # noqa: E402


def main() -> int:
    parent.BUILDER = ROOT / "scripts" / "build_t32_c2b_v3_slate_job_manifest.py"
    parent.PARENT_PATH = ROOT / "scripts" / "run_t32_c2b_slate_oracle_live.py"
    parent.__file__ = str(Path(__file__).resolve())
    return int(parent.main())


if __name__ == "__main__":
    raise SystemExit(main())
