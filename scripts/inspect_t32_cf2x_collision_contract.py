"""Inspect the cf2x USD collision/self-filter contract in an Isaac runtime."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_USD = ROOT.parents[1] / "assets" / "new" / "cf2x.usd"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drone-usd", default=str(DEFAULT_USD))
    parser.add_argument("--output", required=True)
    parser.add_argument("--headless", action="store_true", default=True)
    args = parser.parse_args()

    from isaaclab.app import AppLauncher

    simulation_app = AppLauncher(headless=bool(args.headless)).app
    try:
        from pxr import Usd, UsdPhysics

        usd_path = Path(args.drone_usd).resolve()
        stage = Usd.Stage.Open(str(usd_path))
        if stage is None:
            raise RuntimeError(f"unable to open USD: {usd_path}")
        rows: list[dict] = []
        collision_groups: list[dict] = []
        for prim in stage.Traverse():
            path = str(prim.GetPath())
            has_collision = prim.HasAPI(UsdPhysics.CollisionAPI)
            has_rigid = prim.HasAPI(UsdPhysics.RigidBodyAPI)
            has_articulation = prim.HasAPI(UsdPhysics.ArticulationRootAPI)
            has_filtered_pairs = prim.HasAPI(UsdPhysics.FilteredPairsAPI)
            filtered_targets: list[str] = []
            if has_filtered_pairs:
                filtered_targets = [
                    str(item) for item in UsdPhysics.FilteredPairsAPI(prim).GetFilteredPairsRel().GetTargets()
                ]
            if prim.GetTypeName() == "PhysicsCollisionGroup":
                group = UsdPhysics.CollisionGroup(prim)
                collection = group.GetCollidersCollectionAPI()
                collision_groups.append(
                    {
                        "prim_path": path,
                        "filtered_group_targets": [
                            str(item) for item in group.GetFilteredGroupsRel().GetTargets()
                        ],
                        "collider_include_targets": [
                            str(item) for item in collection.GetIncludesRel().GetTargets()
                        ],
                        "collider_exclude_targets": [
                            str(item) for item in collection.GetExcludesRel().GetTargets()
                        ],
                    }
                )
            if has_collision or has_rigid or has_articulation or has_filtered_pairs or "prop" in path.lower() or path.endswith("/body"):
                collision_enabled = None
                if has_collision:
                    attr = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr()
                    collision_enabled = attr.Get() if attr else None
                rows.append(
                    {
                        "prim_path": path,
                        "type_name": prim.GetTypeName(),
                        "collision_api": has_collision,
                        "collision_enabled": collision_enabled,
                        "rigid_body_api": has_rigid,
                        "articulation_root_api": has_articulation,
                        "filtered_pair_targets": filtered_targets,
                    }
                )
        body_colliders = [row for row in rows if row["collision_api"] and row["collision_enabled"] is not False]
        body = [row for row in body_colliders if row["prim_path"].endswith("/body")]
        prop = [row for row in body_colliders if "prop" in row["prim_path"].lower()]
        self_collision_risk = bool(body and prop) and not any(row["filtered_pair_targets"] for row in rows) and not collision_groups
        payload = {
            "schema": "md_qd_swarm_t32_cf2x_collision_contract_inspection_v1",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "drone_usd": str(usd_path),
            "drone_usd_sha256": _sha256(usd_path),
            "prim_rows": rows,
            "collision_groups": collision_groups,
            "enabled_collision_prim_count": len(body_colliders),
            "enabled_body_collision_prim_count": len(body),
            "enabled_prop_collision_prim_count": len(prop),
            "unfiltered_body_prop_self_collision_risk": self_collision_risk,
            "diagnostic_only": True,
            "c2b_gate_changed": False,
            "retrain_permission": False,
        }
        _write(Path(args.output).resolve(), payload)
        print(json.dumps({
            "enabled_collision_prim_count": len(body_colliders),
            "enabled_body_collision_prim_count": len(body),
            "enabled_prop_collision_prim_count": len(prop),
            "unfiltered_body_prop_self_collision_risk": self_collision_risk,
        }, sort_keys=True))
        return 0
    finally:
        try:
            simulation_app.close(wait_for_replicator=False, skip_cleanup=True)
        except TypeError:
            simulation_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
