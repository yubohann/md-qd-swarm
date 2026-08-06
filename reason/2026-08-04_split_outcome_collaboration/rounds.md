# Question

How should the HM3D train/dev/mechanism/representative/reserve cohorts be used to test outcome-grounded QD + RL credibly under the available compute budget?

## Round 1 - Positions

Position ARG-DEF4: Keep the current full design: 145 train candidates, 12 dev scenes, 20 mechanism holdouts, and seven methods on all 36 representative holdouts.

Position ARG-8F3C: Remove mechanism-specific cohorts and evaluate every claim only on one representative validation cohort.

Position ARG-FC9A: Keep disjoint cohorts but give each exactly one role: train-only outcome collection, dev-only tuning, high/low mechanism holdouts for causal ablations, a reduced final-method matrix on representative holdouts, and reserves only for predeclared replacement.

## Round 1 - Critiques

ARG-DEF4 assumes the full matrix buys proportional credibility. It does not: seven methods on 36 representative scenes repeats expensive comparisons that do not identify the outcome/QD mechanism. It also delays falsification until after large compute expenditure. Logical strength: 6/10.

ARG-8F3C avoids selective benchmarking but assumes an average over heterogeneous scenes can identify a conditional mechanism. It can wash out QD effects in low-opportunity scenes and cannot test the predicted high/low opportunity interaction. Logical strength: 5/10.

ARG-FC9A assumes opportunity cohorts can be selected without outcome leakage and that fewer representative methods are sufficient. This holds only if qualification uses frozen geometry/candidate-structure variables and the representative table retains the final method plus credible strong comparators. Logical strength: 8/10.

## Round 1 - Rebuttals

ARG-DEF4 narrows its claim: the full representative matrix is useful for broad ranking, but it cannot be justified before the mechanism survives train/dev canaries.

ARG-8F3C concedes that representative-only evaluation cannot distinguish a failed mechanism from dilution across inapplicable environments.

ARG-FC9A adds two safeguards: no method outcome may affect holdout membership, and all three outcome comparisons must share candidate pools, physical transitions, optimization budgets, and seeds.

## Round 1 - Judgment

Judge A (logic): ARG-DEF4 6, ARG-8F3C 5, ARG-FC9A 9. Strongest ARG-FC9A.

Judge B (evidence): ARG-DEF4 7, ARG-8F3C 6, ARG-FC9A 8. Strongest ARG-FC9A.

Judge C (practicality): ARG-DEF4 4, ARG-8F3C 8, ARG-FC9A 9. Strongest ARG-FC9A.

Unanswered issue: ARG-FC9A must specify how outcome benefit and harm are measured without using holdout outcomes for redesign.

## Round 2 - Critiques

ARG-DEF4 still confounds external validity with mechanism identification and spends 756 representative episodes before proving the learned selectors work. A checkpoint failure or weak QD signal would invalidate a large downstream matrix. Logical strength: 5/10.

ARG-8F3C still lacks a falsifiable prediction for where QD should help. A null mean result is uninterpretable because the cohort mixes high- and low-opportunity scenes. Logical strength: 5/10.

ARG-FC9A can measure outcome value on train/dev without holdout leakage: build planned and realised archives from the same outcomes; compare cell mismatch and deployment outcomes; compare no-reuse, ungated reuse, and outcome-gated reuse under matched budgets; freeze before high/low holdouts. Its remaining risk is insufficient scene-balanced outcome collection. Logical strength: 9/10.

## Round 2 - Rebuttals

ARG-DEF4 concedes that a full seven-method representative table should be conditional on mechanism success and available compute, not mandatory upfront.

ARG-8F3C concedes that it needs at least a preregistered interaction analysis, which recreates a mechanism cohort or stratum.

ARG-FC9A adds a scene-balanced train scheduler: minimum scene coverage first, then stratified allocation across floor/area/complexity and policy source. No single easy scene or behavior policy may dominate the 3000-5000 transitions.

## Round 2 - Judgment

Judge A (logic): ARG-DEF4 5, ARG-8F3C 5, ARG-FC9A 9. Strongest ARG-FC9A.

Judge B (evidence): ARG-DEF4 6, ARG-8F3C 6, ARG-FC9A 9. Strongest ARG-FC9A.

Judge C (practicality): ARG-DEF4 4, ARG-8F3C 8, ARG-FC9A 9. Strongest ARG-FC9A.

Convergence reached: all judges score ARG-FC9A at least 8/10 and no rebuttal remains unanswered.
