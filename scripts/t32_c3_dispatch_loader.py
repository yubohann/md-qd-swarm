"""Fail-closed loader for the current City-Lite v1 paired dispatch only."""

from __future__ import annotations

import json
from pathlib import Path

import build_t32_city_lite_c3_dispatch as city_lite


class DispatchSchemaError(ValueError):
    """Raised when a retired or unknown dispatch schema is supplied."""


def validate(path: Path) -> dict:
    raw = json.loads(path.resolve().read_text(encoding="utf-8-sig"))
    schema = str(raw.get("schema") or "")
    if schema != city_lite.SCHEMA:
        raise DispatchSchemaError(
            f"dispatch schema is retired or unknown; current loader accepts only {city_lite.SCHEMA}: {schema or '<missing>'}"
        )
    return city_lite.validate(path)
