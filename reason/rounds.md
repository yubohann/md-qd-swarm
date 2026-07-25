# Five-day architecture and innovation review

Question: under a fixed five-day deadline, which architecture and claim can complete the
required experiments without repeating historical validity failures?

## Round 1 - Positions

- `ARG-63CD`: finish every A-F benchmark detail and contract before building the runtime.
- `ARG-ACEF`: freeze N0-N5, splits, budgets, arms, baselines and endpoints now; complete one
  queue-to-native-receipt slice; then fan out a persistent, resumable queue whose layers are
  invalidated only by their input hashes.
- `ARG-5F80`: run all currently available experiments now, then repair inconsistencies and
  missing evidence after seeing results.

## Round 1 - Critiques

- `ARG-63CD` assumes benchmark completeness can be achieved before execution reveals any
  controller/camera mismatch. Its weakest link is serialising B-F before G-H. A counterexample
  is a perfect N1 catalogue whose ActionToken cannot drive CF2X, leaving no N4/N5 in five days.
  Logical strength: 5/10.
- `ARG-ACEF` assumes a native vertical slice can expose all blocking interface failures and
  that downstream artifacts are cleanly hash-addressed. It fails if the slice uses toy targets
  or a different controller from the formal queue. Falsifier: the 1-UAV slice passes but the
  same token semantics cannot replay for 8 UAVs. Logical strength: 8/10.
- `ARG-5F80` assumes post-hoc repair preserves comparability. The history already supplies a
  counterexample: route-conditioned targets and distance-based found counts produced runnable
  but invalid evidence. Logical strength: 2/10.

## Round 1 - Rebuttals

- `ARG-63CD` narrows its claim: geometry and target independence must precede training, but it
  concedes that full benchmark completion need not precede one runtime slice.
- `ARG-ACEF` accepts the falsifier and adds two required smokes using the identical frozen
  schema: 1 UAV/8 targets and 8 UAV/8 targets. The slice must use the same CF2X controller,
  camera, ActionToken and result schema as the queue. A CPU or toy backend cannot close it.
- `ARG-5F80` cannot answer how test leakage, changed denominators or overwritten receipts would
  be repaired without invalidating all comparisons.

## Round 1 - Judgment

| Judge | ARG-63CD | ARG-ACEF | ARG-5F80 | Strongest |
| --- | ---: | ---: | ---: | --- |
| A: logic | 6 | 9 | 2 | ARG-ACEF |
| B: evidence/falsifiability | 6 | 9 | 1 | ARG-ACEF |
| C: practical applicability | 3 | 8 | 4 | ARG-ACEF |

Not converged: `ARG-ACEF` still had an unanswered wall-clock and innovation objection.

## Round 2 - Critiques

- `ARG-63CD` still cannot explain how a serial contract-first process finishes 522 physical
  jobs after the native runtime is finally built. Score: 4/10.
- `ARG-ACEF` has two remaining risks. First, 522 jobs at 300 seconds plus an Isaac restart per
  job cannot finish. Second, combining QD and RL may be incremental rather than novel. Concrete
  falsifiers are a queue requiring per-job app startup, QD routes related by rigid transforms,
  an archive updated from intended descriptors, or episode-1 learning that leaves episode-2
  token unchanged. Score before rebuttal: 7/10.
- `ARG-5F80` makes throughput possible only by dropping evidence, which contradicts the research
  question rather than solving it. Score: 1/10.

## Round 2 - Rebuttals

- `ARG-63CD` concedes that it is a diagnostic programme, not a five-day execution plan.
- `ARG-ACEF` makes persistent Isaac execution a hard engineering requirement: one scene load,
  reset between episodes, atomic result per job, existing-valid-result adoption, and no rerun
  for optional missing logs. It narrows novelty to a falsifiable combined mechanism: complete
  cooperative route archives conditioned on public context, updated only by realised native
  descriptors/N4-N5 receipts, with constrained TD selection among N3-admitted candidates. QDAC,
  RefQD, CARIC, FlightBench, MARVEL, Realm and recent frontier work cover subsets, not evidence
  for this complete mechanism. Four balanced arms and two-episode action deltas must establish
  the claim; otherwise it is reported as a failed hypothesis.
- `ARG-5F80` offers no valid answer to the denominator and blind-test objections.

## Round 2 - Judgment

| Judge | ARG-63CD | ARG-ACEF | ARG-5F80 | Strongest |
| --- | ---: | ---: | ---: | --- |
| A: logic | 5 | 9 | 1 | ARG-ACEF |
| B: evidence/falsifiability | 5 | 9 | 1 | ARG-ACEF |
| C: practical applicability | 3 | 9 | 3 | ARG-ACEF |

Converged: every judge rated `ARG-ACEF` at least 9/10 and all material objections have explicit
falsifiers or execution requirements.
