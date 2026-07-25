# Native City-Lite Asset Audit

Date: 2026-07-25
Audit baseline: `6ea1a9e`
Authority: `RIVERMARK_CITY_LITE_v1` / `pass_city_lite_static_construction`

This is a provenance and claim-boundary record for the native Isaac asset. It
is not a formal benchmark admission and contains no target manifest, capture
frames, private evaluator data, or machine-specific runtime output.

## Reproducible authority

The approved local asset directory is the ignored runtime directory
`isaaclab_high_fidelity_scenes/hi_fi_search_rescue_rivermark_city_lite_v1_r2`.
The files are intentionally not tracked because they are generated/native
assets; the following hashes are the portable identity of the authority:

| Artifact | SHA-256 |
| --- | --- |
| `hi_fi_search_rescue_rivermark_city_lite_v1.usda` | `c8ec943618322c07f1ce8799e366b5fb984d3b302566b4404892fb50bfa86567` |
| `rivermark_city_lite_base_v1.usda` | `162dfcf12e1a3f48257fab8c06e1de6b063e63559d3953fca22330750c63c6ad` |
| `rivermark_city_lite_structural_props_v1.usda` | `a30874dc3ca4e3919ad0d6281879092cd4146b2a21b71bce269a8c20a5d76f5e` |
| `rivermark_city_lite_scene_contract_v1.json` | `f7837d248b4797592c66d4b8b8bd48380de444eca305b8ef03d297dcf32051ea` |

The canonical contract payload hash is
`1d5838d90c9920a849fd68d4051c81ad519ce0b79fb3cb3ffa2bcb643ac8544d`.
The external `rivermark-benchmark` authority resolver validated these hashes
without starting Isaac:

```powershell
$env:PYTHONPATH = 'C:\path\to\rivermark-benchmark\src'
python -c "from rivermark_benchmark.citylite_scene import resolve_city_lite_authority; resolve_city_lite_authority('...\\rivermark_city_lite_scene_contract_v1.json')"
```

The command must be run with the actual local asset path. Paths are omitted
from this repository so the record remains portable.

## What is established

- Static City-Lite composition gate passed.
- The final stage, base layer, and filtered structural-prop layer have stable
  content hashes.
- The contract records 4,811 native collision entries: 4,807 drivable
  surfaces, 4 task obstacles, and 0 structural-prop collision entries.
- The public flight volume is `[-46,-48,8.9]` to `[46,44,15]` m; the command
  volume is `[-46,-48,9.0]` to `[46,44,14.25]` m.
- The public route clearance contract is `0.85 m`, with eight target-free
  starts/routes available for later runtime checks.

## What is explicitly not established

The source contract sets `scene_runtime_admission=false` and
`formal_collection=false`. It does not establish:

- target support domains or a method-independent native target generator;
- mesh/voxel occupancy measurements or legal ViewPose convergence;
- Isaac runtime physics, multi-UAV execution, guard behavior, or communication;
- rendered RGB/depth/semantic N1-N5 evidence;
- a private manifest, formal episode, blind test, training result, or method
  ranking.

The CPU cylinder catalogue remains a contract fixture only. It cannot be used
to fill native target capacity, and changing route width, recognition range,
or a VLA does not close this missing evidence.

## Required next falsification

Before any training or ranking, add two public native structural support-domain
classes, generate an 8-target private manifest independently of routes, and
run a resolution sweep over legal native ViewPoses. The experiment must save
per-target candidate, rendered-positive, rejected, and unchecked witness IDs,
visible-area and occlusion statistics, and an explicit `formal=false` receipt.
Raycast is a candidate filter; rendered depth/semantic is the acceptance stage.
Systematic disagreement must be investigated as a geometry/calibration issue,
not silently converted into an N1 pass.
