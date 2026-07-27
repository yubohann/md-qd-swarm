"""Small public-only serialization helpers for isolated method workers."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def canonical_sha256(payload: Any) -> str:
    encoded = (
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def validate_finite_diagnostics(
    payload: Any, *, label: str = "public method update diagnostics"
) -> dict[str, float]:
    """Return a normalized diagnostic map or reject non-finite training evidence."""
    if not isinstance(payload, Mapping):
        raise ValueError(f"{label} must be an object")
    diagnostics: dict[str, float] = {}
    for key, value in payload.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"{label} keys must be non-empty strings")
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError(f"{label}.{key} must be numeric")
        resolved = float(value)
        if not math.isfinite(resolved):
            raise ValueError(f"{label}.{key} must be finite")
        diagnostics[key] = resolved
    return diagnostics


def write_json_atomic(path: str | Path, payload: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    encoded = (
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
            ensure_ascii=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    with temporary.open("wb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(destination)
