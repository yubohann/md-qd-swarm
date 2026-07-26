# Terminal validity audit (2026-07-27)

This is a tracked audit of failure modes that can invalidate the formal
experiment. It does not admit any native result and does not change package
version `0.1.0`, the freeze, or the queue.

## Baseline and checks

- Revision: `fc6df130176ea1ccf757a613b1286f05606dd9c3` (`main`)
- Python: `C:/Users/Administrator/anaconda3/envs/env_isaaclab/python.exe`
- `pytest -q`: passed (269 tests)
- repository checker: passed (73 Python files)
- Ruff: passed
- build: passed (`md_qd_swarm-0.1.0`)
- formal native queue: not started

These passing checks are CPU contract/build evidence only. They do not prove
native N1-N5, bounded N2, a native baseline, or a blind test.

## Confirmed blockers

| ID | Severity | Reproduction / evidence | Consequence |
| --- | --- | --- | --- |
| H-1 | fatal | `git ls-files` contains no backend implementing the declared `--batch-json`, `--job-json`, `--result-json` protocol. `tools/run_experiment_queue.py` only invokes an externally supplied command. | The frozen 534-job queue cannot produce project-owned native N3-N5 evidence from this checkout. |
| H-2 | fatal | `validate_native_result()` accepts a schema-valid result with wrong scenario/episode/method hashes and marker-only evidence. It only checks `queue_sha256`, `job_id`, JSON shape, and nested ID set arithmetic. | A result for one target can be presented as a successful 32-target job; native frame/token/receipt identity is not verified. |
| H-3 | fatal | A fake backend wrote the schema-valid result and returned exit code `7`; state became `status=succeeded` with reason `valid_result_adopted_despite_backend_exit_7`. | Backend failure can enter the success set. |
| H-4 | high | `QueueState` validates only the hash of the `jobs` list. It does not validate queue `freeze_sha256`; `run_ready_jobs()` receives admissions without a freeze/report hash. | A recomputed queue or manually supplied admissions can run under a different freeze than the documented one. |
| H-5 | fatal | Current native N1 report has `26/32 = 0.8125` visible from one height and `formal=false`; it also lacks full ViewPose/yaw/pitch/area/occlusion closure. | The centre task is still effectively dominated by one height and cannot support a formal 3-D claim. |
| H-6 | high | Eight-frame native probe is only one near-distance target. Smoke contrast is `0.0354..0.0602`, while the frozen threshold is `0.10`; the required four-target-per-distance-bin pilot is absent. | The visual-limited condition is not calibrated for nonzero headroom across the task. |
| H-7 | fatal | Available `capacity-proxy-v1`, `exact-single-agent-v1`, and `exact-two-agent-partition-v1` artifacts declare `formal=false`; no native joint solver/certificate is tracked. | `N5/N2` has no formal denominator. |
| H-8 | fatal | `debug/qd_richness_native_current_20260726.json` declares `formal=false` and requires native realised descriptors plus N4/N5 receipts. | Planned archive occupancy is not evidence that QD diversity survives controller/guard/physics. |
| H-9 | high | No native receipt-backed two-episode artifact exists. | Online RL causality and episode-2 action change are unproven. |
| H-10 | fatal | `strong_baseline_ids()` returns `()`; all primary baseline definitions are `planned-candidate-generator-only` and `native_claim_eligible=false`. | There is no executable native strong comparator for a method win. |
| H-11 | fatal | Two `QueueState` objects for the same test queue but different state paths both set `blind_test_started=true` and start jobs. | The one-shot blind-test rule is resettable by replacing the state file. |
| H-12 | high | The 60 train jobs are 30 independent episode-1/episode-2 pairs (`fresh` then `pair-previous`); no cross-scenario checkpoint SHA or lineage is recorded. | The declared training process is not a cumulative arm checkpoint across training scenarios. |
| H-13 | high | A missing backend raises `FileNotFoundError` after the job is marked `running`; no failure receipt is written and the state remains `running`. | A missing executable can strand the queue and lose a classified failure. |
| H-14 | fatal | Native 32-target manifest has minimum local occupancy `0.0556 < 0.08`, only `facade` and `rubble_edge`, and uses provisional native overlay `sar-overlay-provisional-v1`; CPU freeze catalogue hash is different. | CPU and native N0 are not one benchmark identity; target legality and structure coverage are not admitted. |
| H-15 | fatal | Native manifest has z range `8.928..14.956 m`, but a fresh CPU centre generation produced 24/32 targets below the native flight lower bound `8.9 m`; native mixed/clustered capacity probes also fail for some requested radii. | The frozen CPU generator cannot be assumed to populate the native flight domain or support every matrix row. |
| H-16 | high | A `failed` result is accepted when `evidence` contains only an empty `{}` `failure_record`; failure payload shape and backend stderr digest are not required. | Failure accounting can be incomplete and cannot support reliable root-cause stratification. |

## Open, not yet confirmed

- H-17: method/evaluator process isolation has not been proven because the
  project-owned native backend is absent. Static import checks are not a
  process sandbox.
- H-18: native cross-factor N0 invariance cannot be tested until the native
  manifest and backend exist. CPU contract tests alone are insufficient.
- H-19: the 534-job critical path has not been timed with persistent Isaac
  batching, rendering, checkpointing, and failure recovery.

## Stop decision

The formal queue remains **blocked**. The minimum repair order is:

1. Track and conformance-test one native backend.
2. Bind every result to the frozen job identity, request digest, scenario,
   episode, method, token, frame, and receipt hashes; reject non-zero backend
   exits and incomplete failure records.
3. Bind queue/admissions/state to the freeze and add a non-resettable blind
   seal; define checkpoint lineage before training.
4. Reconcile CPU and native City-Lite N0, then rerun native capacity, strict
   3-D N1, and multi-distance visibility calibration.
5. Implement bounded native N2 and one complete native N3-N5 episode before
   any matrix expansion or method ranking.

Until these conditions pass, any QD/RL, fleet-scaling, baseline, or blind-test
number is diagnostic only and must not enter a paper claim.
