"""Audit local IsaacLab aerial assets and scene anchors for Patch143.

The goal is not to prove a new method result.  This script records which
IsaacLab-native assets, tasks, and multirotor support modules are available
locally, so the revised paper plan can avoid relying on imagined scenes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def isaaclab_root() -> Path:
    return project_root().parents[2]


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _check(path: Path, required_text: list[str] | None = None) -> dict[str, Any]:
    text = _read_text(path) if path.is_file() else ""
    required_text = required_text or []
    return {
        "path": str(path),
        "exists": path.exists(),
        "is_file": path.is_file(),
        "required_text": required_text,
        "required_text_present": {
            item: (item in text) for item in required_text
        },
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# Patch143 IsaacLab Aerial Scene Asset Audit",
        "",
        "This audit checks local IsaacLab assets and task templates that can anchor the revised MD-QD-Swarm plan.",
        "It is an implementation-planning artifact, not a performance result.",
        "",
        "## Local Checks",
        "",
        "| Item | Exists | Evidence | Role |",
        "|---|---:|---|---|",
    ]
    for item in payload["local_assets"]:
        evidence = []
        for key, ok in item.get("required_text_present", {}).items():
            evidence.append(f"{key}: {'yes' if ok else 'no'}")
        lines.append(
            f"| {item['name']} | {'yes' if item['exists'] else 'no'} | "
            f"`{item['path']}`; {', '.join(evidence) or 'path check'} | {item['role']} |"
        )
    lines.extend(
        [
            "",
            "## External References",
            "",
            "| Reference | Immediate use | Caveat | URL |",
            "|---|---|---|---|",
        ]
    )
    for item in payload["external_references"]:
        lines.append(
            f"| {item['name']} | {item['immediate_use']} | {item['caveat']} | {item['url']} |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            payload["decision"],
            "",
            "## Next Implementation Steps",
            "",
        ]
    )
    for step in payload["next_steps"]:
        lines.append(f"- {step}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_report() -> dict[str, Any]:
    proj = project_root()
    lab = isaaclab_root()
    user_cf2x = lab / "isaac_drone_racer/assets/new/cf2x.usd"
    local_assets: list[dict[str, Any]] = []

    checks = [
        (
            "IsaacLab direct Crazyflie task",
            lab / "source/isaaclab_tasks/isaaclab_tasks/direct/quadcopter/quadcopter_env.py",
            ["QuadcopterEnvCfg", "CRAZYFLIE_CFG", "action_space = 4", "scene: InteractiveSceneCfg"],
            "official single-drone dynamics/control anchor",
        ),
        (
            "IsaacLab direct Crazyflie Gym registration",
            lab / "source/isaaclab_tasks/isaaclab_tasks/direct/quadcopter/__init__.py",
            ["Isaac-Quadcopter-Direct-v0", "rl_games", "rsl_rl", "skrl"],
            "registered training/evaluation entry point",
        ),
        (
            "IsaacLab Crazyflie asset config",
            lab / "source/isaaclab_assets/isaaclab_assets/robots/quadcopter.py",
            ["CRAZYFLIE_CFG", "Robots/Bitcraze/Crazyflie/cf2x.usd", "m1_joint", "m4_joint"],
            "official cf2x/Crazyflie asset configuration",
        ),
        (
            "IsaacLab contrib multirotor docs",
            lab / "source/isaaclab_contrib/docs/README.md",
            ["Multirotor", "Thruster", "ThrustAction", "quadcopter.py"],
            "more defensible multirotor actuator/action interface",
        ),
        (
            "IsaacLab contrib multirotor asset",
            lab / "source/isaaclab_contrib/isaaclab_contrib/assets/multirotor/multirotor_cfg.py",
            ["MultirotorCfg", "allocation_matrix", "rotor_directions"],
            "rotor allocation and multirotor state support",
        ),
        (
            "IsaacLab contrib thrust action",
            lab / "source/isaaclab_contrib/isaaclab_contrib/mdp/actions/thrust_actions_cfg.py",
            ["ThrustActionCfg", "use_default_offset", "clip"],
            "manager-based direct thrust action term",
        ),
        (
            "IsaacLab manager-based drone ARL task",
            lab
            / "source/isaaclab_tasks/isaaclab_tasks/manager_based/drone_arl/"
            "track_position_state_based/config/arl_robot_1/track_position_state_based_env_cfg.py",
            ["ManagerBasedRLEnvCfg", "DroneUniformPoseCommandCfg", "ThrustActionCfg"],
            "manager-based drone pose tracking template",
        ),
        (
            "User-provided cf2x USD",
            user_cf2x,
            [],
            "local asset requested by the user",
        ),
        (
            "Current MD-QD-Swarm cf2x bridge scripts",
            proj / "scripts/run_cf2x_multirotor_smoke.py",
            ["cf2x", "Multirotor", "policy", "trajectory"],
            "existing private bridge to preserve as validation layer",
        ),
    ]
    for name, path, required_text, role in checks:
        item = _check(path, required_text)
        item["name"] = name
        item["role"] = role
        local_assets.append(item)

    external_references = [
        {
            "name": "IsaacLab available environments",
            "url": "https://isaac-sim.github.io/IsaacLab/main/source/overview/environments.html",
            "immediate_use": "official proof that Isaac-Quadcopter-Direct-v0 exists and supports PPO stacks",
            "caveat": "single-drone goal-hover, not a multi-agent QD benchmark by itself",
        },
        {
            "name": "OmniDrones",
            "url": "https://github.com/btx0424/OmniDrones",
            "immediate_use": "task-family reference for aerial RL: formation, transport, fly-through, forest, etc.",
            "caveat": "repository states Windows is unsupported; use as design reference unless Linux run is available",
        },
        {
            "name": "Aerial Gym Simulator",
            "url": "https://github.com/ntnu-arl/aerial_gym_simulator",
            "immediate_use": "reference for cluttered MAV navigation, GPU controllers, sensors, and benchmark style",
            "caveat": "Isaac Gym based; IsaacLab/Isaac Sim support is stated as under development",
        },
        {
            "name": "IsaacLab-Arena",
            "url": "https://github.com/isaac-sim/IsaacLab-Arena",
            "immediate_use": "benchmark architecture reference: composable scene/task/robot evaluation",
            "caveat": "mostly manipulation/loco-manipulation today, not aerial swarm",
        },
        {
            "name": "NavBench",
            "url": "https://arxiv.org/html/2505.14526v1",
            "immediate_use": "benchmark protocol reference for IsaacLab navigation task standardization",
            "caveat": "not a QD or drone-swarm benchmark",
        },
    ]

    present_required = [
        item for item in local_assets if item["exists"]
    ]
    decision = (
        "Patch143 should upgrade the FINAL_PAPER_PLAN cf2x scenario into an IsaacLab-native "
        "Crazyflie/multirotor task family.  The first implementation should extend the official "
        "`Isaac-Quadcopter-Direct-v0` / `CRAZYFLIE_CFG` / `drone_arl` stack and keep the existing "
        "private cf2x bridge only as a visual/validation layer.  SAREnv should remain a low-diversity "
        "boundary evaluator, not the main QD proof environment."
    )
    next_steps = [
        "Create a single-drone IsaacLab QD smoke adapter using `Isaac-Quadcopter-Direct-v0` and record descriptor/quality outputs.",
        "Add a six-Crazyflie vectorized formation-reconfiguration task only after the single-drone smoke is stable.",
        "Add cluttered corridor/gate and coverage-grid variants before any b200 x 10 seed claim.",
        "Run a task-diversity audit before adopting the benchmark: archive entropy, gene-descriptor mutual information, descriptor spread, quality-descriptor tradeoff, and ranking reversal.",
        "Use OmniDrones and Aerial Gym as task-design references and cite them honestly; do not claim direct baseline execution on Windows unless actually run.",
    ]
    return {
        "schema": "md_qd_swarm_patch143_isaaclab_aerial_scene_asset_audit_v1",
        "project_root": str(proj),
        "isaaclab_root": str(lab),
        "local_assets": local_assets,
        "local_assets_present": len(present_required),
        "external_references": external_references,
        "decision": decision,
        "next_steps": next_steps,
    }


def main() -> int:
    root = project_root()
    out_dir = root / "paper_notes/patch143_isaaclab_aerial_scene_search"
    report = build_report()
    _write_json(out_dir / "patch143_isaaclab_aerial_scene_asset_audit.json", report)
    _write_markdown(out_dir / "patch143_isaaclab_aerial_scene_asset_audit.md", report)
    print({"output_dir": str(out_dir), "local_assets_present": report["local_assets_present"]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
