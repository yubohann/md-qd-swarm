"""CPU-only lossless persistence smoke for MinimalQDArchive."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from method.t32_qd_rl.contracts import hash_json
from method.t32_qd_rl.qd_archive import MinimalQDArchive, QDEmitterConfig


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    archive = MinimalQDArchive(
        QDEmitterConfig(seed=20260711, mutation_sigma=0.05, random_sample_probability=0.2)
    )
    first_ask = archive.sample_desc_prime()
    archive.update(
        desc_prime=first_ask,
        realized_descriptor=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8),
        quality=3.0,
        rollout_id="rollout_0",
    )
    second_ask = archive.sample_desc_prime()
    archive.update(
        desc_prime=second_ask,
        realized_descriptor=(0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0),
        quality=4.0,
        rollout_id="rollout_1",
    )
    state = archive.state_dict()
    restored = MinimalQDArchive.from_dict(state)
    if restored.state_dict() != state:
        raise SystemExit("in-memory QD archive round-trip is not lossless")
    if restored.sample_desc_prime() != archive.sample_desc_prime():
        raise SystemExit("restored QD emitter RNG continuation differs")

    with tempfile.TemporaryDirectory(prefix="t32_qd_archive_state_") as temporary:
        state_path = Path(temporary) / "archive_state.json"
        archive.save_state(state_path)
        loaded = MinimalQDArchive.load_state(state_path)
        if loaded.state_dict() != archive.state_dict():
            raise SystemExit("file QD archive round-trip is not lossless")

    tampered = copy.deepcopy(state)
    first_cell = next(iter(tampered["cells"]))
    tampered["cells"][first_cell][0]["quality"] += 1.0
    tamper_rejected = False
    try:
        MinimalQDArchive.from_dict(tampered)
    except ValueError:
        tamper_rejected = True
    if not tamper_rejected:
        raise SystemExit("QD archive state hash tampering was accepted")

    structural = copy.deepcopy(state)
    old_cell = next(iter(structural["cells"]))
    bucket = structural["cells"].pop(old_cell)
    bad_cell = "000000000000"
    bucket[0]["cell_id"] = bad_cell
    structural["cells"][bad_cell] = bucket
    unsigned = dict(structural)
    unsigned.pop("state_payload_sha256", None)
    structural["state_payload_sha256"] = hash_json(unsigned, length=64)
    structural_rejected = False
    try:
        MinimalQDArchive.from_dict(structural)
    except ValueError:
        structural_rejected = True
    if not structural_rejected:
        raise SystemExit("QD archive cell-binding corruption was accepted")

    report = {
        "schema": "md_qd_swarm_t32_qd_archive_persistence_smoke_v1",
        "checks": {
            "lossless_in_memory_roundtrip": True,
            "lossless_file_roundtrip": True,
            "rng_continuation_exact": True,
            "payload_tamper_rejected": True,
            "cell_binding_corruption_rejected": True,
        },
        "gate_status": "pass_qd_archive_persistence_smoke",
        "c5_online_closure_established": False,
        "claim_boundary": "Persistence primitive only; no live ask-rollout-tell-next-ask or formal QD-score is evaluated.",
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
