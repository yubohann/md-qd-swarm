"""Run the C2 public observation-interface audit."""

# ruff: noqa: E402, I001

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aerocity_method.adapters.c2_observation_schema import main


if __name__ == "__main__":
    raise SystemExit(main())
