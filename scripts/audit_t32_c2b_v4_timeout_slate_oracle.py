"""Audit C2b-v4 timeout-amended execution under unchanged science."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import audit_t32_c2b_slate_oracle as parent  # noqa: E402


def main() -> int:
    manifest_path = None
    for index, value in enumerate(sys.argv[:-1]):
        if value == "--job-manifest":
            manifest_path = Path(sys.argv[index + 1]).resolve()
            break
    if manifest_path is None:
        raise SystemExit("--job-manifest is required")
    deep = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "build_t32_c2b_v4_timeout_slate_job_manifest.py"),
            "validate",
            "--job-manifest",
            str(manifest_path),
            "--deep",
            "--quiet",
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    if deep.returncode:
        raise SystemExit("C2b-v4 deep manifest validation failed: " + deep.stderr.strip())
    parent.BUILDER = ROOT / "scripts" / "build_t32_c2b_v4_timeout_slate_job_manifest.py"
    parent.LIVE_RUNNER = ROOT / "scripts" / "run_t32_c2b_v4_timeout_slate_oracle_live.py"
    parent.PARALLEL_RUNNER = ROOT / "scripts" / "run_t32_c2b_v4_timeout_slate_oracle_parallel.py"
    parent.MANIFEST_SCHEMA = "md_qd_swarm_t32_c2b_v4_timeout_slate_job_manifest_v1"
    return int(parent.main())


if __name__ == "__main__":
    raise SystemExit(main())
