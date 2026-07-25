# Post-C Scientific Decision Record

Date: 2026-07-20

This record changes only the forward work after Stage C. Stage A, Stage B, and
the final Stage-C bundle remain immutable.

## Decision questions

1. Can a QD archive and a high-level actor-critic have a positive interaction
   without assuming that Q1R1 wins?
2. Is U100 an adequate confirmatory horizon, and what is the empirical
   long-horizon ceiling of each method?
3. Does the frozen task provide causal 3-D observability rather than merely
   four height labels inside one camera footprint?
4. Are training, validation, IID test, and distribution-shift test artifacts
   disjoint and target-independent on the decision side?

## Falsifiable hypotheses

- H1: The pre-registered interaction
  `(Q1R1-Q1R0)-(Q0R1-Q0R0)` is positive on normalized confirmed AUC. The
  experiment is still valid if H1 is false; the conclusion then reports a null
  or negative coupling effect.
- H2: One common endpoint selected from `{U100,U200,U300,U400}` has measurable
  headroom on a retired, method-agnostic calibration set. The complete U400
  prefix curve will show whether methods continue to find targets; it selects
  the endpoint before formal testing but cannot be tuned after H1 is measured.
- H3: Route altitude behavior changes realized visibility/return under the
  frozen camera. If it does not, the paper claim is narrowed to 3-D route
  behavior, not 3-D target-search superiority.
- H4: A checkpoint selected on disjoint validation manifests retains its
  ranking on paired test manifests and on a held-out distribution family.

## Evidence cap and stop rule

There are three compact post-C evidence checkpoints: (D) execution/descriptor
continuity, (E) horizon/headroom calibration, and (F) split/3-D protocol audit.
They replace a chain of per-field ceremonial gates. A failed checkpoint writes a
diagnostic artifact and stops the affected scientific claim; it does not cause
seed shopping, target movement, camera changes, or automatic retries.

The reusable QD/RL transaction remains the existing 100-update resource ABI.
An independent calibration selects one common formal horizon from
`{100,200,300,400}` before the first paired test. The long-horizon ceiling uses
one uninterrupted U400 action per method/seed and reports all prefixes; it is
not pooled with the selected-H interaction test and does not update training
state.

## Literature evidence and compatible borrowings

- Faldor et al., “Synergizing Quality-Diversity with Descriptor-Conditioned
  Reinforcement Learning,” arXiv:2401.08632 (updated 2024), official
  implementation `github.com/adaptive-intelligent-robotics/DCRL-MAP-Elites`.
  Borrowed boundary: archive/actor coupling and descriptor-conditioned policy
  evidence, not their continuous-control benchmark.
- Wan et al., “Diversifying Policy Behaviors with Extrinsic Behavioral
  Curiosity,” ICML 2025, arXiv:2410.06151. Borrowed boundary: behavior novelty
  is a live learning signal only when it changes behavior; no imitation or
  curiosity module is added here.
- Li et al., “Multi-robot search in 3D environments using submodularity with
  matroid intersection constraints,” IJRR, DOI
  `10.1177/02783649251379517` (online 2025, print 2026). Used as a public-input
  strong planner baseline; target coordinates never enter its adapter.
- Asgharivaskasi et al., “Riemannian Optimization for Active Mapping with
  Robot Teams,” T-RO 2025, DOI `10.1109/TRO.2025.3526295`, official
  `github.com/ExistentialRobotics/ROAM`. Related-work/compatibility evidence
  only because the current task deliberately excludes online mapping.
- Cao et al., “DARE: Diffusion Policy to Autonomous Robotics Exploration,”
  ICRA 2025, DOI `10.1109/ICRA55743.2025.11128196`, official
  `github.com/marmotlab/DARE`. Related work only; its demonstration-trained
  diffusion stack is outside this frozen experiment.
- Qian et al., “QD-MAPPER,” arXiv:2409.06888, official evaluation idea. Its
  compatible borrowing is a held-out map/distribution stress report, not an
  evaluator that searches for favorable maps.
- Li et al., “MAGICIAN,” CVPR 2026 Oral, arXiv:2603.22650, official
  `github.com/shiyao-li/MAGICIAN`. Used only as the already-defined lite
  public-input baseline and as motivation for an anytime ceiling curve; the
  original Gaussian reconstruction stack is excluded.
- Vashisth et al., “Scalable Multi-Robot Informative Path Planning for Target
  Mapping via Deep Reinforcement Learning,” arXiv:2409.16967, official
  `github.com/AccGen99/marl_ipp`. Related-work/possible external comparison;
  no unverified full-stack reproduction is claimed.
- Dolan et al., “Asynchronous Cooperative Multi-Agent Reinforcement Learning
  with Limited Communication,” AAMAS 2025, arXiv:2502.00558. It motivates
  future communication stress tests; the current public actor has no hidden
  communication channel.

The raw arXiv Atom response and Crossref response used for this record were
queried on 2026-07-20. Local PDF and repository copies under
`E:/md_qd_swarm_文献包_20260710` and `E:/github_repos` were inspected for
method boundaries and official code URLs. These references do not substitute
for local execution evidence.

## Consequence

The main claim is deliberately narrowed to a causal, return-coupled
QD+RL high-level route-selection result under the frozen City-Lite contract.
Winning is not assumed. If Q1R1 loses to QD-only, RL-only, weak, or strong
baselines, the report remains a valid negative mechanism result and falls back
to the descriptor/interaction-surface analysis without rerunning the task.
