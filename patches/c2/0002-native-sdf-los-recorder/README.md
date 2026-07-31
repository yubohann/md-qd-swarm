# C2 Native SDF LOS Recorder

This directory is a source-level compatibility patch for a clean C2-Explorer
checkout. It supplies evaluator-only LOS evidence for the C2b validity gate.
It is **not** copied into the currently dirty `c2-rfg-overlay` worktree.

## What the recorder does

For each accepted C2 `PointCloud2` update it uses a same-header `sensor_pose`,
waits until the C2 callback has inserted the cloud into the live `SDFMap` and
inflated its local obstacle layer, then queries LOS from that sensor position
to every evaluator-private target. It writes one private verdict per
`(target_id, cloud-header-key)` pair.

The output schema is `c2-native-sdf-los-evidence-v1`, consumed only by
`src/aerocity_method/adapters/c2_native_sdf_los.py`. It contains target IDs
and source keys, so both the target CSV and output ledger must remain under
`private_eval/` or another evaluator-only directory. Neither is a Git artifact.

## Security and validity boundaries

- The recorder is linked into `plan_env`, where C2 performs the map update. It
  does not use a separately scheduled manager subscriber, so it cannot call a
  potentially stale map and label it as same-cloud evidence. When active, it
  uses a strict cloud/odometry/`sensor_pose` synchronization path and checks
  their full headers before querying the map; missing or non-finite poses fail
  the ledger closed.
- Private paths and hashes are read from per-process environment variables,
  never from ROS parameters, topics, services, selector snapshots or receipts.
- `C2_EVAL_NATIVE_SDF_LOS_AGENT_ID` is an evaluator-owned positive integer and
  must equal the existing C2 `exploration/drone_id` launch value. It is checked
  before a recorder is created, so a mislabelled ledger cannot mix UAV evidence.
- `C2_EVAL_NATIVE_SDF_LOS_OUTPUT_TEMPLATE` must contain exactly one
  `{agent_id}` token. This prevents two UAV processes from racing over a single
  ledger file.
- The recorder never publishes target positions, LOS results, a planner service
  or trajectories. It never changes map, planner or controller state.
- `CLEAR` only says the live map ray contains no C2-inflated obstacle or unknown
  voxel. Python evaluation still separately enforces range, FoV, surface
  facing, dwell, observation lineage and receipt semantics.

## Exact integration target

Apply `apply-to-clean-c2.patch` only to a clean compatibility clone of the
C2 checkout used for the C2b smoke. Do not apply it to the existing
`external/overlays/c2-rfg-overlay` worktree, which has unrelated user changes.

The patch adds the recorder to `plan_env`, initializes it in `MapROS::init`,
and invokes it at the end of `MapROS::cloudOdomSensorCallback`, after both
`inputPointCloud` and `clearAndInflateLocalMap`. This is the native C2 map
update transaction that supplies the evidence.

## Evaluator-only launch environment

Set these variables only for each C2 `exploration_node` process in an
evaluator-owned launch wrapper:

```text
C2_EVAL_NATIVE_SDF_LOS_ENABLE=1
C2_EVAL_NATIVE_SDF_LOS_SCENE_ID=cubicle_office
C2_EVAL_NATIVE_SDF_LOS_MANIFEST_SHA256=<64-lowercase-hex>
C2_EVAL_NATIVE_SDF_LOS_TARGET_CSV=<absolute private target CSV>
C2_EVAL_NATIVE_SDF_LOS_OUTPUT_TEMPLATE=<absolute private directory>/native-los-agent-{agent_id}.json
C2_EVAL_NATIVE_SDF_LOS_AGENT_ID=<matching C2 exploration/drone_id>
```

The CSV has no header and exactly four comma-separated fields per line:
`target_id,x,y,z`. It must use the same world frame as the C2 point cloud and
sensor pose consumed by `MapROS`. Invalid rows, duplicate target IDs, unreadable
files, missing/non-finite same-header sensor poses, duplicate cloud headers, or
resolution changes are recorded as `input_errors`; downstream C2b auditing
fails closed.

## Evidence completion

After the smoke, merge per-agent private ledgers with the evaluator-only merge
tool and run:

```powershell
python scripts/audit_c2_runtime_opportunities.py `
  --private-witness <private-observation-witness.json> `
  --native-sdf-los <merged-private-native-sdf-los.json> `
  --output <target-free-aggregate.json>
```

The C2b gate stays `VALIDITY_NOT_READY` unless every runtime witness has one
matching native verdict for every private target and all other opportunity
conditions pass.
