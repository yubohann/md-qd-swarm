"""CPU-only regression smoke for paired default-to-opportunity sequencing."""

from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for path in (ROOT, SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import run_t32_c3_u150_paired_diagnostic as diagnostic  # noqa: E402


def _actions() -> list[dict[str, object]]:
    return [
        {"role": diagnostic.DEFAULT_ROLE, "action_id": "default"},
        {"role": diagnostic.OPPORTUNITY_ROLE, "action_id": "opportunity"},
    ]


def main() -> int:
    executor = diagnostic._executor_binding()
    assert executor["path"] == str(Path(diagnostic.__file__).resolve())
    assert len(str(executor["sha256"])) == 64

    calls: list[str] = []

    def invalid_default(_plan: dict[str, object], action: dict[str, object]) -> dict[str, object]:
        calls.append(str(action["role"]))
        return {"role": action["role"], "execution_valid": False}

    default, opportunity = diagnostic._run_actions_sequentially({}, _actions(), action_runner=invalid_default)
    assert default["execution_valid"] is False
    assert opportunity is None
    assert calls == [diagnostic.DEFAULT_ROLE]

    calls.clear()

    def valid_pair(_plan: dict[str, object], action: dict[str, object]) -> dict[str, object]:
        calls.append(str(action["role"]))
        return {"role": action["role"], "execution_valid": True}

    default, opportunity = diagnostic._run_actions_sequentially({}, _actions(), action_runner=valid_pair)
    assert default["execution_valid"] is True
    assert opportunity is not None and opportunity["execution_valid"] is True
    assert calls == [diagnostic.DEFAULT_ROLE, diagnostic.OPPORTUNITY_ROLE]
    print(json.dumps({"status": "pass", "checks": 3}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
