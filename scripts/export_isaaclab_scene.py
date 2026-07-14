"""Export MissionSpec as an IsaacLab-ready 3D scene payload."""

from __future__ import annotations

import argparse
from pathlib import Path

from envs.isaaclab_adapter.scene_builder import build_scene_payload
from envs.mission_spec import MissionSpec
from mdqd.io import load_structured_config, write_json


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mission", default="configs/missions/rescue_search_3d.yaml")
    parser.add_argument("--output-dir", default="results/isaaclab_scenes")
    return parser


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def main() -> int:
    args = build_argparser().parse_args()
    root = project_root()
    mission_path = Path(args.mission)
    if not mission_path.is_absolute():
        mission_path = root / mission_path
    mission = MissionSpec.from_dict(load_structured_config(mission_path))
    payload = build_scene_payload(mission)
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{mission.mission_id}_scene_payload.json"
    write_json(output, payload)
    print({"output": str(output), "uavs": len(payload["uavs"]), "obstacles": len(payload["obstacles"]), "targets": len(payload["targets"])})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
