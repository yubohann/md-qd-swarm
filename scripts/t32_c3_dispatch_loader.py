"""Fail-closed loader for current City-Lite paired and isolated-canary dispatches."""

from __future__ import annotations

import json
from pathlib import Path

import build_t32_city_lite_c3_dispatch as city_lite
import build_t32_city_lite_c3_forced_diffusion_canary_dispatch as canary


class DispatchSchemaError(ValueError):
    """Raised when a retired or unknown dispatch schema is supplied."""


def validate(path: Path) -> dict:
    raw = json.loads(path.resolve().read_text(encoding="utf-8-sig"))
    schema = str(raw.get("schema") or "")
    if schema == city_lite.SCHEMA:
        return city_lite.validate(path)
    if schema == canary.SCHEMA:
        return canary.validate(path)
    if schema not in {city_lite.SCHEMA, canary.SCHEMA}:
        raise DispatchSchemaError(
            "dispatch schema is retired or unknown; current loader accepts only "
            f"{city_lite.SCHEMA} or {canary.SCHEMA}: {schema or '<missing>'}"
        )
    raise DispatchSchemaError("unreachable dispatch schema branch")


def validate_action_authorization(*args, **kwargs) -> dict:
    """Delegate strict one-action authorization validation to the City-Lite contract."""

    return city_lite.validate_action_authorization(*args, **kwargs)


def consume_action_authorization(*args, **kwargs) -> dict:
    """Consume a validated authorization once, immediately before Isaac launch."""

    return city_lite.consume_action_authorization(*args, **kwargs)
