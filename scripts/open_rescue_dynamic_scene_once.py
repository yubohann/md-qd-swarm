from __future__ import annotations

import asyncio

import omni.kit.app
import omni.usd


SCENE = (
    "C:/Users/Administrator/IsaacLab/isaac_drone_racer/experiments/md_qd_swarm/"
    "results/isaacsim_dynamic_replay/continuation_gpu_long_20260619_rescue_s43/"
    "rescue_search_3d_lite_dynamic_replay.usda"
)


async def _open_scene() -> None:
    app = omni.kit.app.get_app()
    for _ in range(60):
        await app.next_update_async()
    await omni.usd.get_context().open_stage_async(SCENE)


asyncio.ensure_future(_open_scene())
