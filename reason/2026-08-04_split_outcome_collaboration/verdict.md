# Verdict: HM3D cohort and outcome experiment design

Rounds completed: 2
Convergence: yes

## Winning Argument

ID: ARG-FC9A (revealed: role-separated cohorts with a reduced representative matrix)
Score: 9.0/10

The disjoint cohorts are scientifically useful, but the current seven-method representative matrix is unnecessarily expensive. Each cohort should answer one question, and outcome/QD causal comparisons should be completed and frozen before broad external-validity runs.

Key evidence:

- Train outcomes, dev tuning, mechanism ablations, and representative generalization require different data-access rules.
- High/low opportunity interaction is needed to test the conditional QD hypothesis.
- Outcome benefit is identifiable only through matched planned-versus-realised and gated-versus-ungated comparisons.
- The current collector lacks a scene-balanced 145-scene scheduling guarantee.

## Minority Positions

- ARG-DEF4: credible in coverage but wastes compute and delays falsification.
- ARG-8F3C: simpler, but a representative mean cannot isolate a conditional QD mechanism.

## Synthesis

Retain the 145/12/10/10/36/32 partition, but do not run the same full method matrix in every partition. Use train and dev for all redesign, the 20 mechanism holdouts for the primary causal claim, and the 36 representative holdouts for a smaller final-method comparison. Reserves are not an evaluation cohort and remain untouched unless a preregistered qualification or holdout-reset rule is triggered.

Before large collection, add a deterministic scene-balanced schedule and audit the contribution of every scene and behavior policy to the outcome dataset. Otherwise a nominal 145-scene pool can silently become training on a few easy scenes.

## Confidence

High on the experimental-role separation; medium on final episode counts until multi-cluster end-to-end throughput and scene qualification rates are measured.
