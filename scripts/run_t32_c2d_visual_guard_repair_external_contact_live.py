"""C2d execution-only repair shell for the visual pre-render guard.

The C2b-v2 external-contact implementation remains unchanged.  This wrapper
only selects the versioned visual-safe v3 parent, whose sole behavioral change
is that a possibly violating state is no longer recorded as the last accepted
state before the inter-agent clearance check.  The 0.20 N contact threshold
and 0.75 m rendered-state clearance gate are unchanged.
"""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VISUAL_SAFE_V3 = (
    ROOT / "scripts" / "generated" / "run_s4_s5_e8g_live_cf2x_city_policy_visual_safe_v3.py"
)
VISUAL_SAFE_V3_SHA256 = "210f8a88957fab371d47cdd6cd11708c31bf579040980e8e72412761076ea933"
BASE_SHELL = ROOT / "scripts" / "run_t32_c2b_v2_external_contact_live.py"


def _load_base_shell():
    spec = importlib.util.spec_from_file_location("t32_c2d_visual_repair_base_shell", BASE_SHELL)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to import base external-contact shell: {BASE_SHELL}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    observed = hashlib.sha256(VISUAL_SAFE_V3.read_bytes()).hexdigest()
    if observed != VISUAL_SAFE_V3_SHA256:
        raise RuntimeError(
            f"visual-safe v3 hash mismatch: expected {VISUAL_SAFE_V3_SHA256}, observed {observed}"
        )
    shell = _load_base_shell()
    shell.VISUAL_SAFE_RUNNER = VISUAL_SAFE_V3
    shell.VISUAL_SAFE_RUNNER_SHA256 = VISUAL_SAFE_V3_SHA256
    return int(shell.main())


if __name__ == "__main__":
    raise SystemExit(main())
